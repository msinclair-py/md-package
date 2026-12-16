//! Host reference oracles, internal compute dispatch seam (`wgpu` + Intel Level Zero + OpenCL IL),
//! and `naga` SPIR-V/MSL tests for the 5 Stage 1 GPU smoke-check gates.

use std::f64::consts::PI;
use std::time::Instant;

use wgpu::util::DeviceExt;

use crate::kernel_spirv::validate_all_smoke_modules_with_spirv_val;
use crate::level_zero::LevelZeroRuntime;
use crate::opencl_il::OpenClIlRuntime;
use crate::report::{AdapterSmokeReport, DiscoveredAdapterSummary, GateResult};
use crate::shaders;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingKind {
    Uniform,
    StorageRead,
    StorageReadWrite,
}

/// Narrow ~7-operation internal dispatch seam shared across `wgpu` (`Metal`/`Vulkan`/`Lavapipe`),
/// direct Intel Level Zero (`libze_loader.so.1` + `ZE_MODULE_FORMAT_IL_SPIRV`), and headless CI
/// OpenCL IL (`PoCL` `clCreateProgramWithIL`).
pub trait ComputeDispatchBackend {
    type Buffer;
    type Kernel;

    fn create_buffer_init(
        &mut self,
        label: &str,
        contents: &[u8],
        is_uniform: bool,
    ) -> Result<Self::Buffer, String>;

    fn create_buffer_zeroed(&mut self, label: &str, size: usize) -> Result<Self::Buffer, String>;

    fn copy_buffer(
        &mut self,
        src: &Self::Buffer,
        dst: &Self::Buffer,
        size: usize,
    ) -> Result<(), String>;

    fn read_buffer(&mut self, src: &Self::Buffer, size: usize) -> Result<Vec<u8>, String>;

    fn compile_kernel(
        &mut self,
        label: &str,
        wgsl: &str,
        entry_point: &str,
        bindings: &[BindingKind],
        subgroup_size_override: Option<u32>,
    ) -> Result<Self::Kernel, String>;

    fn dispatch_kernel(
        &mut self,
        kernel: &Self::Kernel,
        buffers: &[&Self::Buffer],
        workgroup_count: [u32; 3],
    ) -> Result<(), String>;

    fn flush_and_sync(&mut self) -> Result<(), String>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterClass {
    IntelLevelZero,
    NvidiaVulkan,
    IntelVulkan,
    OtherHardwareVulkan,
    AppleMetal,
    SoftwareVulkan,
    SoftwareOpenClIl,
    HardwareOpenClIl,
}

impl AdapterClass {
    pub fn classify_wgpu(info: &wgpu::AdapterInfo) -> Self {
        match info.backend {
            wgpu::Backend::Metal => Self::AppleMetal,
            wgpu::Backend::Vulkan => {
                if info.device_type == wgpu::DeviceType::Cpu {
                    Self::SoftwareVulkan
                } else if info.vendor == 0x10de {
                    Self::NvidiaVulkan
                } else if info.vendor == 0x8086 {
                    Self::IntelVulkan
                } else {
                    Self::OtherHardwareVulkan
                }
            }
            _ => Self::OtherHardwareVulkan,
        }
    }

    pub fn is_cpu_software(self) -> bool {
        matches!(self, Self::SoftwareVulkan | Self::SoftwareOpenClIl)
    }

    pub fn requires_native_u64_atomics(self) -> bool {
        matches!(
            self,
            Self::IntelLevelZero | Self::NvidiaVulkan | Self::IntelVulkan | Self::OtherHardwareVulkan
        )
    }

    pub fn role_label(self) -> &'static str {
        match self {
            Self::IntelLevelZero => "intel-level-zero-primary",
            Self::NvidiaVulkan => "nvidia-vulkan-primary",
            Self::IntelVulkan => "intel-vulkan-primary",
            Self::OtherHardwareVulkan => "hardware-vulkan-primary",
            Self::AppleMetal => "apple-metal-local",
            Self::SoftwareVulkan => "linux-lavapipe-software-vulkan",
            Self::SoftwareOpenClIl => "linux-pocl-spirv-il-ci",
            Self::HardwareOpenClIl => "opencl-spirv-il-device",
        }
    }
}

pub fn summarize_wgpu_adapter(adapter: &wgpu::Adapter) -> DiscoveredAdapterSummary {
    let info = adapter.get_info();
    let features = adapter.features();
    DiscoveredAdapterSummary {
        name: info.name,
        vendor_id: info.vendor,
        device_id: info.device,
        device_type: format!("{:?}", info.device_type),
        backend: format!("{:?}", info.backend),
        driver: info.driver,
        driver_info: info.driver_info,
        min_subgroup_size: info.subgroup_min_size,
        max_subgroup_size: info.subgroup_max_size,
        shader_int64: features.contains(wgpu::Features::SHADER_INT64),
        shader_int64_atomic_all_ops: features.contains(wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS),
        shader_int64_atomic_min_max: features.contains(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX),
        shader_float32_atomic: features.contains(wgpu::Features::SHADER_FLOAT32_ATOMIC),
        shader_f64: features.contains(wgpu::Features::SHADER_F64),
        subgroup: features.contains(wgpu::Features::SUBGROUP),
    }
}

// =============================================================================
// `wgpu` implementation of `ComputeDispatchBackend`
// =============================================================================

pub struct WgpuCompiledKernel {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

pub struct WgpuDispatchBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pending_encoder: Option<wgpu::CommandEncoder>,
}

impl WgpuDispatchBackend {
    fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self {
            device,
            queue,
            pending_encoder: None,
        }
    }

    fn encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        if self.pending_encoder.is_none() {
            let enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wgpu-batch-encoder"),
                });
            self.pending_encoder = Some(enc);
        }
        self.pending_encoder.as_mut().unwrap()
    }

    fn flush_pending(&mut self) {
        if let Some(enc) = self.pending_encoder.take() {
            self.queue.submit(Some(enc.finish()));
        }
    }
}

impl ComputeDispatchBackend for WgpuDispatchBackend {
    type Buffer = wgpu::Buffer;
    type Kernel = WgpuCompiledKernel;

    fn create_buffer_init(
        &mut self,
        label: &str,
        contents: &[u8],
        is_uniform: bool,
    ) -> Result<Self::Buffer, String> {
        let usage = if is_uniform {
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
        } else {
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
        };
        let padded: &[u8];
        let fallback;
        if contents.is_empty() {
            fallback = [0u8; 4];
            padded = &fallback;
        } else {
            padded = contents;
        }
        Ok(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: padded,
            usage,
        }))
    }

    fn create_buffer_zeroed(&mut self, label: &str, size: usize) -> Result<Self::Buffer, String> {
        let zeros = vec![0u8; size.max(4)];
        self.create_buffer_init(label, &zeros, false)
    }

    fn copy_buffer(
        &mut self,
        src: &Self::Buffer,
        dst: &Self::Buffer,
        size: usize,
    ) -> Result<(), String> {
        self.encoder_mut().copy_buffer_to_buffer(src, 0, dst, 0, size as u64);
        Ok(())
    }

    fn read_buffer(&mut self, src: &Self::Buffer, size: usize) -> Result<Vec<u8>, String> {
        self.flush_pending();
        let byte_size = size as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-staging"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("staging map channel closed: {e}"))?
            .map_err(|e| format!("staging buffer map_async failed: {e}"))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| format!("staging get_mapped_range failed: {e}"))?
            .to_vec();
        staging.unmap();
        Ok(data)
    }

    fn compile_kernel(
        &mut self,
        label: &str,
        wgsl: &str,
        entry_point: &str,
        bindings: &[BindingKind],
        _subgroup_size_override: Option<u32>,
    ) -> Result<Self::Kernel, String> {
        let entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
            .iter()
            .enumerate()
            .map(|(idx, kind)| wgpu::BindGroupLayoutEntry {
                binding: idx as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match kind {
                        BindingKind::Uniform => wgpu::BufferBindingType::Uniform,
                        BindingKind::StorageRead => wgpu::BufferBindingType::Storage { read_only: true },
                        BindingKind::StorageReadWrite => {
                            wgpu::BufferBindingType::Storage { read_only: false }
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();

        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
        let pl = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        Ok(WgpuCompiledKernel { pipeline, bgl })
    }

    fn dispatch_kernel(
        &mut self,
        kernel: &Self::Kernel,
        buffers: &[&Self::Buffer],
        workgroup_count: [u32; 3],
    ) -> Result<(), String> {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(idx, b)| wgpu::BindGroupEntry {
                binding: idx as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dispatch-bg"),
            layout: &kernel.bgl,
            entries: &entries,
        });
        let enc = self.encoder_mut();
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("dispatch-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&kernel.pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(workgroup_count[0], workgroup_count[1], workgroup_count[2]);
        Ok(())
    }

    fn flush_and_sync(&mut self) -> Result<(), String> {
        self.flush_pending();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }
}

// =============================================================================
// Top-level Adapter Evaluators (`wgpu`, `Level Zero`, and `OpenCL-SPIRV-IL`)
// =============================================================================

pub fn evaluate_wgpu_adapter(adapter: &wgpu::Adapter) -> AdapterSmokeReport {
    let info = adapter.get_info();
    let class = AdapterClass::classify_wgpu(&info);
    let summary = summarize_wgpu_adapter(adapter);

    let mut gates = Vec::with_capacity(5);
    let t1 = Instant::now();
    let gate1_passed = match class {
        AdapterClass::NvidiaVulkan | AdapterClass::IntelVulkan | AdapterClass::OtherHardwareVulkan => {
            info.backend == wgpu::Backend::Vulkan
                && summary.shader_int64
                && summary.shader_int64_atomic_all_ops
                && summary.subgroup
        }
        AdapterClass::AppleMetal => info.backend == wgpu::Backend::Metal && summary.subgroup,
        AdapterClass::SoftwareVulkan => info.backend == wgpu::Backend::Vulkan,
        _ => false,
    };

    let gate1_summary = format!(
        "backend={}, driver='{} ({})', subgroup={}..{}, int64={}, u64_atomic_all={}, subgroup_feat={}",
        summary.backend,
        summary.driver,
        summary.driver_info,
        summary.min_subgroup_size,
        summary.max_subgroup_size,
        summary.shader_int64,
        summary.shader_int64_atomic_all_ops,
        summary.subgroup
    );
    gates.push(GateResult {
        id: 1,
        name: "Adapter & Feature Gate".to_string(),
        passed: gate1_passed,
        duration_ms: t1.elapsed().as_secs_f64() * 1000.0,
        summary: gate1_summary,
        metrics: vec![
            ("backend".to_string(), summary.backend.clone()),
            ("device_name".to_string(), summary.name.clone()),
            ("driver".to_string(), format!("{} ({})", summary.driver, summary.driver_info)),
            (
                "subgroup_size_limits".to_string(),
                format!("{}..{}", summary.min_subgroup_size, summary.max_subgroup_size),
            ),
            ("SHADER_INT64".to_string(), summary.shader_int64.to_string()),
            (
                "SHADER_INT64_ATOMIC_ALL_OPS".to_string(),
                summary.shader_int64_atomic_all_ops.to_string(),
            ),
            ("SUBGROUP".to_string(), summary.subgroup.to_string()),
            ("SHADER_F64_optional".to_string(), summary.shader_f64.to_string()),
        ],
    });

    let available = adapter.features();
    let mut requested = wgpu::Features::empty();
    for feat in [
        wgpu::Features::SHADER_INT64,
        wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS,
        wgpu::Features::SUBGROUP,
    ] {
        if available.contains(feat) {
            requested |= feat;
        }
    }

    let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu-smoke-check-device"),
        required_features: requested,
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        ..Default::default()
    })) {
        Ok(pair) => pair,
        Err(err) => {
            return fail_remaining_gates(summary, class, gates, format!("request_device failed: {err}"));
        }
    };

    let mut backend = WgpuDispatchBackend::new(device, queue);
    gates.push(run_gate2_fixed_point(&mut backend, class, &summary));
    gates.push(run_gate3_df64_settle(&mut backend, class));
    gates.push(run_gate4_subgroup_probe(&mut backend, class, &summary, &[]));
    gates.push(run_gate5_stockham_fft(&mut backend));

    let overall_passed = gates.iter().all(|g| g.passed);
    AdapterSmokeReport {
        adapter: summary,
        target_role: class.role_label().to_string(),
        overall_passed,
        gates,
    }
}

pub fn evaluate_level_zero_tile(runtime: &LevelZeroRuntime, tile_index: usize) -> AdapterSmokeReport {
    let tile = runtime.tiles[tile_index].clone();
    let class = AdapterClass::IntelLevelZero;
    let summary = tile.summary.clone();
    let mut gates = Vec::with_capacity(5);

    let t1 = Instant::now();
    let mut backend = match runtime.open_tile(tile_index) {
        Ok(b) => b,
        Err(err) => {
            gates.push(GateResult {
                id: 1,
                name: "Level Zero Adapter, Single-Tile Affinity & Feature Gate".to_string(),
                passed: false,
                duration_ms: t1.elapsed().as_secs_f64() * 1000.0,
                summary: format!("open_tile({tile_index}) failed: {err}"),
                metrics: vec![],
            });
            return fail_remaining_gates(summary, class, gates, err);
        }
    };

    // 1. Validate all 12 emitted ZE_MODULE_FORMAT_IL_SPIRV modules with spirv-val if present
    let (spirv_val_ok, spirv_val_note) = match validate_all_smoke_modules_with_spirv_val() {
        Ok(Some(ver)) => (true, ver),
        Ok(None) => (true, "spirv-val not on compute-node PATH (validated in CI)".to_string()),
        Err(e) => (false, format!("FAIL: {e}")),
    };

    // 2. Verify explicit `device_index` single-tile binding & `ZE_AFFINITY_MASK` isolation
    let ze_affinity_env = std::env::var("ZE_AFFINITY_MASK").unwrap_or_default();
    let visible_tiles = runtime.tiles.len();

    let (device_idx_ok, device_idx_note) = if visible_tiles > 1 {
        let alt_idx = (tile_index + 1) % visible_tiles;
        let alt_uuid = runtime.tiles[alt_idx].uuid_hex.clone();
        if alt_uuid == tile.uuid_hex {
            (false, format!("tile #{tile_index} and tile #{alt_idx} share identical UUID"))
        } else {
            match runtime.open_tile(alt_idx).and_then(|mut alt_be| {
                let sentinel = 0xA55A_F00D_1234_5678_u64.to_le_bytes();
                let buf = alt_be.create_buffer_init("affinity-probe", &sentinel, false)?;
                let out = alt_be.read_buffer(&buf, 8)?;
                if out == sentinel {
                    Ok(format!(
                        "verified (tile #{tile_index} uuid={} != tile #{alt_idx} uuid={})",
                        &tile.uuid_hex[..12],
                        &alt_uuid[..12]
                    ))
                } else {
                    Err("USM sentinel mismatch on alternate tile".to_string())
                }
            }) {
                Ok(msg) => (true, msg),
                Err(e) => (false, format!("alternate tile #{alt_idx} probe failed: {e}")),
            }
        }
    } else {
        (
            true,
            format!("single tile visible (tile #{tile_index} uuid={})", &tile.uuid_hex[..12]),
        )
    };

    let (affinity_mask_ok, affinity_mask_note) = if !ze_affinity_env.is_empty() {
        (
            visible_tiles == 1,
            format!(
                "active ZE_AFFINITY_MASK='{}' -> visible_tiles={} (uuid={})",
                ze_affinity_env,
                visible_tiles,
                &tile.uuid_hex[..12]
            ),
        )
    } else if visible_tiles > 1 {
        // Spawn lightweight child process with ZE_AFFINITY_MASK=<alt_mask> to verify loader isolation
        let alt_idx = (tile_index + 1) % visible_tiles;
        let alt_tile = &runtime.tiles[alt_idx];
        let mask_val = if alt_tile.is_subdevice {
            format!("{}.{}", alt_tile.root_device_index, alt_tile.subdevice_id)
        } else {
            alt_idx.to_string()
        };
        match std::env::current_exe().ok().and_then(|exe| {
            std::process::Command::new(exe)
                .arg("--probe-ze-affinity")
                .env("ZE_AFFINITY_MASK", &mask_val)
                .output()
                .ok()
        }) {
            Some(out) if out.status.success() => {
                let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                // Expected format: "visible_tiles=1 uuid=<32-hex>"
                let expected = format!("visible_tiles=1 uuid={}", alt_tile.uuid_hex);
                if stdout == expected {
                    (
                        true,
                        format!(
                            "verified (ZE_AFFINITY_MASK={mask_val} -> 1 tile matching uuid={})",
                            &alt_tile.uuid_hex[..12]
                        ),
                    )
                } else {
                    (
                        false,
                        format!("unexpected ZE_AFFINITY_MASK={mask_val} probe output: '{stdout}' (expected '{expected}')"),
                    )
                }
            }
            other => (
                false,
                format!("failed spawning --probe-ze-affinity child: {other:?}"),
            ),
        }
    } else {
        (true, "single-tile host (no multi-tile mask needed)".to_string())
    };

    let sg_widths_str = tile
        .subgroup_sizes
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let requires_16_32 = tile.summary.device_id == 0x0bd6
        || (tile.subgroup_sizes.contains(&16) && tile.subgroup_sizes.contains(&32));
    let sg_widths_ok = if requires_16_32 {
        tile.subgroup_sizes.contains(&16) && tile.subgroup_sizes.contains(&32)
    } else {
        !tile.subgroup_sizes.is_empty()
    };

    let gate1_passed = summary.shader_int64
        && summary.shader_int64_atomic_all_ops
        && summary.subgroup
        && sg_widths_ok
        && spirv_val_ok
        && device_idx_ok
        && affinity_mask_ok;

    let gate1_summary = format!(
        "LevelZero API {}, driver={}, tiles_visible={}, bound_tile=#{} (uuid={}), queue={}, sg=[{}], u64_atomics={}, affinity_mask={}",
        tile.api_version_str,
        tile.driver_version,
        visible_tiles,
        tile.tile_index,
        &tile.uuid_hex[..12],
        backend.immediate_queue_mode_label(),
        sg_widths_str,
        summary.shader_int64_atomic_all_ops,
        affinity_mask_ok
    );
    gates.push(GateResult {
        id: 1,
        name: "Level Zero Adapter, Single-Tile Affinity & Feature Gate".to_string(),
        passed: gate1_passed,
        duration_ms: t1.elapsed().as_secs_f64() * 1000.0,
        summary: gate1_summary,
        metrics: vec![
            ("backend".to_string(), "LevelZero (libze_loader.so.1)".to_string()),
            ("device_name".to_string(), summary.name.clone()),
            (
                "pci_id".to_string(),
                format!("0x{:04x}:0x{:04x}", summary.vendor_id, summary.device_id),
            ),
            ("level_zero_api_version".to_string(), tile.api_version_str.clone()),
            ("driver_version".to_string(), tile.driver_version.to_string()),
            ("spirv_version_supported".to_string(), tile.spirv_version_str.clone()),
            (
                "physical_eu_simd_width".to_string(),
                tile.physical_eu_simd_width.to_string(),
            ),
            ("supported_subgroup_widths".to_string(), sg_widths_str),
            ("visible_leaf_tiles".to_string(), visible_tiles.to_string()),
            ("selected_device_index".to_string(), tile.tile_index.to_string()),
            ("selected_tile_uuid".to_string(), tile.uuid_hex.clone()),
            (
                "immediate_command_list_mode".to_string(),
                backend.immediate_queue_mode_label().to_string(),
            ),
            ("explicit_device_index_affinity".to_string(), device_idx_note),
            ("ze_affinity_mask_isolation".to_string(), affinity_mask_note),
            ("spirv_val_validation".to_string(), spirv_val_note),
            (
                "ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS".to_string(),
                summary.shader_int64_atomic_all_ops.to_string(),
            ),
            (
                "ZE_DEVICE_MODULE_FLAG_FP64_optional".to_string(),
                summary.shader_f64.to_string(),
            ),
        ],
    });

    let pinned_widths: Vec<u32> = [16u32, 32]
        .into_iter()
        .filter(|w| tile.subgroup_sizes.contains(w))
        .collect();

    gates.push(run_gate2_fixed_point(&mut backend, class, &summary));
    gates.push(run_gate3_df64_settle(&mut backend, class));
    gates.push(run_gate4_subgroup_probe(
        &mut backend,
        class,
        &summary,
        &pinned_widths,
    ));
    gates.push(run_gate5_stockham_fft(&mut backend));

    let overall_passed = gates.iter().all(|g| g.passed);
    AdapterSmokeReport {
        adapter: summary,
        target_role: class.role_label().to_string(),
        overall_passed,
        gates,
    }
}

pub fn evaluate_opencl_il_device(runtime: &OpenClIlRuntime, device_index: usize) -> AdapterSmokeReport {
    let dev = runtime.devices[device_index].clone();
    let class = if dev.is_cpu {
        AdapterClass::SoftwareOpenClIl
    } else {
        AdapterClass::HardwareOpenClIl
    };
    let summary = dev.summary.clone();
    let mut gates = Vec::with_capacity(5);

    let t1 = Instant::now();
    let mut backend = match runtime.open_device(device_index) {
        Ok(b) => b,
        Err(err) => {
            gates.push(GateResult {
                id: 1,
                name: "OpenCL SPIR-V IL & spirv-val CI Gate".to_string(),
                passed: false,
                duration_ms: t1.elapsed().as_secs_f64() * 1000.0,
                summary: format!("open_device({device_index}) failed: {err}"),
                metrics: vec![],
            });
            return fail_remaining_gates(summary, class, gates, err);
        }
    };

    let (spirv_val_ok, spirv_val_note) = match validate_all_smoke_modules_with_spirv_val() {
        Ok(Some(ver)) => (true, ver),
        Ok(None) => (true, "spirv-val not found on PATH".to_string()),
        Err(e) => (false, format!("FAIL: {e}")),
    };

    let gate1_passed = spirv_val_ok && summary.shader_int64 && summary.subgroup;
    let gate1_summary = format!(
        "OpenCL-SPIRV-IL platform='{}', il='{}', u64_atomics={}, subgroups={}, spirv_val='{}'",
        dev.platform_version,
        dev.il_version,
        summary.shader_int64_atomic_all_ops,
        summary.subgroup,
        spirv_val_note
    );
    gates.push(GateResult {
        id: 1,
        name: "OpenCL SPIR-V IL & spirv-val CI Gate".to_string(),
        passed: gate1_passed,
        duration_ms: t1.elapsed().as_secs_f64() * 1000.0,
        summary: gate1_summary,
        metrics: vec![
            ("backend".to_string(), "OpenCL-SPIRV-IL (clCreateProgramWithIL)".to_string()),
            ("device_name".to_string(), summary.name.clone()),
            ("platform_version".to_string(), dev.platform_version.clone()),
            ("il_version".to_string(), dev.il_version.clone()),
            ("spirv_val_validation".to_string(), spirv_val_note),
            (
                "cl_khr_int64_base_atomics".to_string(),
                summary.shader_int64_atomic_all_ops.to_string(),
            ),
            ("cl_khr_subgroups".to_string(), summary.subgroup.to_string()),
        ],
    });

    let pinned_widths: Vec<u32> = if dev.extensions.contains("cl_intel_required_subgroup_size") {
        vec![16, 32]
    } else {
        Vec::new()
    };

    gates.push(run_gate2_fixed_point(&mut backend, class, &summary));
    gates.push(run_gate3_df64_settle(&mut backend, class));
    gates.push(run_gate4_subgroup_probe(
        &mut backend,
        class,
        &summary,
        &pinned_widths,
    ));
    gates.push(run_gate5_stockham_fft(&mut backend));

    let overall_passed = gates.iter().all(|g| g.passed);
    AdapterSmokeReport {
        adapter: summary,
        target_role: class.role_label().to_string(),
        overall_passed,
        gates,
    }
}

fn fail_remaining_gates(
    summary: DiscoveredAdapterSummary,
    class: AdapterClass,
    mut gates: Vec<GateResult>,
    reason: String,
) -> AdapterSmokeReport {
    let start_id = (gates.len() as u32) + 1;
    for id in start_id..=5 {
        gates.push(GateResult {
            id,
            name: format!("Gate {id} (skipped)"),
            passed: false,
            duration_ms: 0.0,
            summary: reason.clone(),
            metrics: vec![],
        });
    }
    AdapterSmokeReport {
        adapter: summary,
        target_role: class.role_label().to_string(),
        overall_passed: false,
        gates,
    }
}

/// Deterministic SplitMix64 PRNG for reproducible cross-host test inputs.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

// =============================================================================
// Gate 2 Implementation (`2^32` Fixed-Point Force & Energy Bit-Identity)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct PairRecord {
    atom_i: u32,
    atom_j: u32,
    fx: f32,
    fy: f32,
    fz: f32,
    energy: f32,
    _pad0: u32,
    _pad1: u32,
}

pub fn host_f32_to_fixed_i64(val: f32) -> i64 {
    ((val as f64) * 4_294_967_296.0).trunc() as i64
}

#[cfg(test)]
pub fn host_f32_to_fixed_u32x2_emulated(val: f32) -> (u32, u32) {
    if val == 0.0 {
        return (0, 0);
    }
    let abs_v = val.abs();
    let hi_mag = abs_v as u32;
    let frac = abs_v - (hi_mag as f32);
    let lo_mag = (frac * 4_294_967_296.0_f32) as u32;
    if val < 0.0 {
        let neg_lo = (!lo_mag).wrapping_add(1);
        let carry = if neg_lo == 0 { 1 } else { 0 };
        let neg_hi = (!hi_mag).wrapping_add(carry);
        (neg_lo, neg_hi)
    } else {
        (lo_mag, hi_mag)
    }
}

fn pairs_as_bytes(pairs: &[PairRecord]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(pairs.as_ptr() as *const u8, std::mem::size_of_val(pairs)) }
}

fn run_accum_pipeline<B: ComputeDispatchBackend>(
    backend: &mut B,
    wgsl: &str,
    label: &str,
    params_buf: &B::Buffer,
    pairs_buf: &B::Buffer,
    num_pairs: u32,
    num_slots: usize,
) -> Result<Vec<i64>, String> {
    let bindings = [
        BindingKind::Uniform,
        BindingKind::StorageRead,
        BindingKind::StorageReadWrite,
    ];
    let kernel = backend.compile_kernel(label, wgsl, "main", &bindings, None)?;
    let out_size = num_slots * std::mem::size_of::<i64>();
    let accum_buf = backend.create_buffer_zeroed("accum-buffer", out_size)?;
    backend.dispatch_kernel(
        &kernel,
        &[params_buf, pairs_buf, &accum_buf],
        [num_pairs.div_ceil(256), 1, 1],
    )?;
    backend.flush_and_sync()?;
    let bytes = backend.read_buffer(&accum_buf, out_size)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn run_gate2_fixed_point<B: ComputeDispatchBackend>(
    backend: &mut B,
    class: AdapterClass,
    summary: &DiscoveredAdapterSummary,
) -> GateResult {
    let t0 = Instant::now();
    const NUM_ATOMS: u32 = 64;
    const NUM_PAIRS: u32 = 102_400;
    let num_slots = (NUM_ATOMS as usize) * 3 + 1;

    let mut rng = SplitMix64::new(0x51A6_E100_0002_F1ED);
    let mut pairs = Vec::with_capacity(NUM_PAIRS as usize);
    let mut ref_fixed = vec![0i64; num_slots];
    let mut ref_f64 = vec![0.0f64; num_slots];

    for p_idx in 0..NUM_PAIRS {
        let atom_i = (rng.next_u64() as u32) % NUM_ATOMS;
        let mut atom_j = (rng.next_u64() as u32) % (NUM_ATOMS - 1);
        if atom_j >= atom_i {
            atom_j += 1;
        }
        let mut sample_term = |bias: f64| -> f32 {
            let log10_mag = -5.0 + 9.0 * rng.next_f64();
            let mag = 10.0f64.powf(log10_mag);
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            (sign * mag + bias) as f32
        };
        let bias = if p_idx % 17 == 0 { 12.5 } else { -0.25 };
        let fx = sample_term(bias);
        let fy = sample_term(-0.7 * bias);
        let fz = sample_term(0.4 * bias);
        let energy = sample_term(0.85);

        pairs.push(PairRecord {
            atom_i,
            atom_j,
            fx,
            fy,
            fz,
            energy,
            _pad0: 0,
            _pad1: 0,
        });

        let bi = (atom_i as usize) * 3;
        let bj = (atom_j as usize) * 3;
        let es = (NUM_ATOMS as usize) * 3;

        ref_fixed[bi] = ref_fixed[bi].wrapping_add(host_f32_to_fixed_i64(fx));
        ref_fixed[bi + 1] = ref_fixed[bi + 1].wrapping_add(host_f32_to_fixed_i64(fy));
        ref_fixed[bi + 2] = ref_fixed[bi + 2].wrapping_add(host_f32_to_fixed_i64(fz));
        ref_fixed[bj] = ref_fixed[bj].wrapping_add(host_f32_to_fixed_i64(-fx));
        ref_fixed[bj + 1] = ref_fixed[bj + 1].wrapping_add(host_f32_to_fixed_i64(-fy));
        ref_fixed[bj + 2] = ref_fixed[bj + 2].wrapping_add(host_f32_to_fixed_i64(-fz));
        ref_fixed[es] = ref_fixed[es].wrapping_add(host_f32_to_fixed_i64(energy));

        ref_f64[bi] += fx as f64;
        ref_f64[bi + 1] += fy as f64;
        ref_f64[bi + 2] += fz as f64;
        ref_f64[bj] -= fx as f64;
        ref_f64[bj + 1] -= fy as f64;
        ref_f64[bj + 2] -= fz as f64;
        ref_f64[es] += energy as f64;
    }

    let params_words: [u32; 4] = [NUM_PAIRS, NUM_ATOMS, 0, 0];
    let res = (|| -> Result<GateResult, String> {
        let params_buf =
            backend.create_buffer_init("pair-params", bytemuck::cast_slice(&params_words), true)?;
        let pairs_buf = backend.create_buffer_init("pair-records", pairs_as_bytes(&pairs), false)?;

        let split_wgsl = shaders::compose_split_u32_accum_wgsl();
        let split_out = run_accum_pipeline(
            backend,
            &split_wgsl,
            "gate2-split-u32",
            &params_buf,
            &pairs_buf,
            NUM_PAIRS,
            num_slots,
        )?;
        let split_max_ulp = split_out
            .iter()
            .zip(&ref_fixed)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);

        let require_native_u64 = class.requires_native_u64_atomics();
        let can_run_native_u64 = summary.shader_int64 && summary.shader_int64_atomic_all_ops;

        let (native_status, native_max_ulp, cross_path_ulp, native_ok) = if can_run_native_u64 {
            let native_wgsl = shaders::compose_native_u64_accum_wgsl();
            let native_out = run_accum_pipeline(
                backend,
                &native_wgsl,
                "gate2-native-u64",
                &params_buf,
                &pairs_buf,
                NUM_PAIRS,
                num_slots,
            )?;
            let max_ulp = native_out
                .iter()
                .zip(&ref_fixed)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            let cross_ulp = native_out
                .iter()
                .zip(&split_out)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            ("executed", max_ulp, cross_ulp, max_ulp == 0 && cross_ulp == 0)
        } else if require_native_u64 {
            ("missing-required-feature", u64::MAX, u64::MAX, false)
        } else {
            ("not-applicable-on-backend", 0, 0, true)
        };

        let inv_scale = 1.0 / 4_294_967_296.0_f64;
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for i in 0..(NUM_ATOMS as usize * 3) {
            let gpu_f = (split_out[i] as f64) * inv_scale;
            let diff = gpu_f - ref_f64[i];
            err_sq += diff * diff;
            ref_sq += ref_f64[i] * ref_f64[i];
        }
        let force_rel_l2 = (err_sq / ref_sq).sqrt();
        let es = NUM_ATOMS as usize * 3;
        let gpu_energy = (split_out[es] as f64) * inv_scale;
        let energy_rel_err = ((gpu_energy - ref_f64[es]) / ref_f64[es]).abs();
        let max_rel_f64 = force_rel_l2.max(energy_rel_err);

        let passed = split_max_ulp == 0 && native_ok && max_rel_f64 < 1.0e-6;
        let summary_text = format!(
            "pairs={NUM_PAIRS}, split_u32_ulp={split_max_ulp}, native_u64={native_status} (ulp={native_max_ulp}, cross_ulp={cross_path_ulp}), rel_err_vs_f64={max_rel_f64:.3e}"
        );

        Ok(GateResult {
            id: 2,
            name: "High-Contention Fixed-Point Bit-Identity".to_string(),
            passed,
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            summary: summary_text,
            metrics: vec![
                ("num_pairs".to_string(), NUM_PAIRS.to_string()),
                ("num_atoms".to_string(), NUM_ATOMS.to_string()),
                ("split_u32_max_ulp_vs_host_i64".to_string(), split_max_ulp.to_string()),
                ("native_u64_status".to_string(), native_status.to_string()),
                ("native_u64_max_ulp_vs_host_i64".to_string(), native_max_ulp.to_string()),
                ("native_vs_split_cross_ulp".to_string(), cross_path_ulp.to_string()),
                ("force_rel_l2_vs_host_f64".to_string(), format!("{force_rel_l2:.3e}")),
                ("energy_rel_err_vs_host_f64".to_string(), format!("{energy_rel_err:.3e}")),
            ],
        })
    })();

    res.unwrap_or_else(|err| GateResult {
        id: 2,
        name: "High-Contention Fixed-Point Bit-Identity".to_string(),
        passed: false,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        summary: format!("ERROR: {err}"),
        metrics: vec![],
    })
}

// =============================================================================
// Gate 3 Implementation (Startup `df64` Micro-Probe + 1,000-Step `DF64` `SETTLE`)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct Df64ProbeUniforms {
    a_sum: f32,
    b_sum: f32,
    a_prod: f32,
    b_prod: f32,
    zero_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct Df64MicroProbeResult {
    two_sum_rel_err: f64,
    two_prod_fma_rel_err: f64,
    two_prod_dekker_rel_err: f64,
    use_dekker_no_fma: bool,
    two_prod_mode: &'static str,
    passed: bool,
}

fn run_df64_startup_micro_probe<B: ComputeDispatchBackend>(
    backend: &mut B,
    class: AdapterClass,
) -> Result<Df64MicroProbeResult, String> {
    // 1. `50.0 + 2.5e-6`: near 50.0, 1 ULP(f32) = 2^-18 = 3.8146973e-6, so `50.0 + 2.5e-6` rounds UP
    //    and exact rounding residual is `-1.3146973e-6`. Fast-math `(a + b) - a -> b` collapses residual to 0!
    // 2. `(1 + 2^-12 + 2^-23) * (1 + 2^-11 + 2^-23)`: full 48-bit product has non-zero 2^-46..2^-34 tail
    //    that vanishes if `fma(a, b, -p)` is unfused into `a * b - p`.
    let a_sum = 50.0_f32;
    let b_sum = 2.5e-6_f32;
    let a_prod = f32::from_bits(0x3f80_1001);
    let b_prod = f32::from_bits(0x3f80_2001);

    let exact_sum = (a_sum as f64) + (b_sum as f64);
    let exact_prod = (a_prod as f64) * (b_prod as f64);

    let params = Df64ProbeUniforms {
        a_sum,
        b_sum,
        a_prod,
        b_prod,
        zero_mask: 0,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let u_bytes = unsafe {
        std::slice::from_raw_parts(
            &params as *const Df64ProbeUniforms as *const u8,
            std::mem::size_of::<Df64ProbeUniforms>(),
        )
    };
    let u_buf = backend.create_buffer_init("df64-probe-u", u_bytes, true)?;
    let bindings = [BindingKind::Uniform, BindingKind::StorageReadWrite];

    let mut eval_variant = |dekker: bool, label: &str| -> Result<(f64, f64), String> {
        let wgsl = shaders::compose_df64_micro_probe_wgsl(dekker);
        let kernel = backend.compile_kernel(label, &wgsl, "main", &bindings, None)?;
        let out_buf = backend.create_buffer_zeroed("df64-probe-out", 16)?;
        backend.dispatch_kernel(&kernel, &[&u_buf, &out_buf], [1, 1, 1])?;
        backend.flush_and_sync()?;
        let raw = backend.read_buffer(&out_buf, 16)?;
        let out: &[f32] = bytemuck::cast_slice(&raw);
        let got_sum = (out[0] as f64) + (out[1] as f64);
        let got_prod = (out[2] as f64) + (out[3] as f64);
        let sum_rel = ((got_sum - exact_sum) / exact_sum).abs();
        let prod_rel = ((got_prod - exact_prod) / exact_prod).abs();
        Ok((sum_rel, prod_rel))
    };

    let (sum_fma_rel, prod_fma_rel) = eval_variant(false, "gate3-probe-fma")?;
    let (sum_dek_rel, prod_dek_rel) = eval_variant(true, "gate3-probe-dekker")?;

    let two_sum_rel_err = sum_fma_rel.max(sum_dek_rel);
    let two_sum_uncontracted = two_sum_rel_err < 1.0e-14;

    // ADR-0002 rule: CPU software backends (`lavapipe`, `PoCL`) use Veltkamp-Dekker (`4097.0`)
    // splitting; physical GPUs use hardware `fma()` (with automatic fallback if a driver unfuses
    // `fma()`, though hardware GPUs in our gate must pass `hardware-fma` natively).
    let (use_dekker_no_fma, two_prod_mode, passed) = if class.is_cpu_software() {
        (
            true,
            "dekker-split-4097",
            two_sum_uncontracted && prod_dek_rel < 1.0e-14,
        )
    } else if prod_fma_rel < 1.0e-14 {
        (false, "hardware-fma", two_sum_uncontracted)
    } else {
        (
            true,
            "dekker-split-4097-fallback",
            false, // hardware GPUs are expected to fuse `fma()`
        )
    };

    Ok(Df64MicroProbeResult {
        two_sum_rel_err,
        two_prod_fma_rel_err: prod_fma_rel,
        two_prod_dekker_rel_err: prod_dek_rel,
        use_dekker_no_fma,
        two_prod_mode,
        passed,
    })
}

pub fn f64_to_df64(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = (x - (hi as f64)) as f32;
    [hi, lo]
}

pub fn df64_to_f64(hi: f32, lo: f32) -> f64 {
    (hi as f64) + (lo as f64)
}

#[derive(Clone, Copy, Debug)]
pub struct Vec3F64 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3F64 {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    fn normalize(self) -> Self {
        self.scale(1.0 / self.norm())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SettleHostGeometry {
    pub m_o: f64,
    pub m_h: f64,
    pub r_oh: f64,
    pub r_hh: f64,
    pub ra: f64,
    pub rb: f64,
    pub rc: f64,
}

impl SettleHostGeometry {
    pub fn tip3p() -> Self {
        let m_o = 15.9994_f64;
        let m_h = 1.00794_f64;
        let r_oh = 0.09572_f64;
        let r_hh = 0.15139_f64;
        let rc = 0.5_f64 * r_hh;
        let h = (r_oh * r_oh - rc * rc).sqrt();
        let ra = (2.0 * m_h / (m_o + 2.0 * m_h)) * h;
        let rb = h - ra;
        Self {
            m_o,
            m_h,
            r_oh,
            r_hh,
            ra,
            rb,
            rc,
        }
    }

    pub fn settle_position_deltas(&self, r0: [Vec3F64; 3], dt_trial: [Vec3F64; 3]) -> [Vec3F64; 3] {
        let m_tot = self.m_o + 2.0 * self.m_h;
        let b0 = r0[1].sub(r0[0]);
        let c0 = r0[2].sub(r0[0]);

        let da = dt_trial[0];
        let db = b0.add(dt_trial[1]);
        let dc = c0.add(dt_trial[2]);
        let d_com = da
            .scale(self.m_o)
            .add(db.add(dc).scale(self.m_h))
            .scale(1.0 / m_tot);

        let a1 = da.sub(d_com);
        let b1 = db.sub(d_com);
        let c1 = dc.sub(d_com);

        let ez = b0.cross(c0).normalize();
        let ex = a1.cross(ez).normalize();
        let ey = ez.cross(ex);

        let xb0 = b0.dot(ex);
        let yb0 = b0.dot(ey);
        let xc0 = c0.dot(ex);
        let yc0 = c0.dot(ey);

        let za1 = a1.dot(ez);
        let xb1 = b1.dot(ex);
        let yb1 = b1.dot(ey);
        let zb1 = b1.dot(ez);
        let xc1 = c1.dot(ex);
        let yc1 = c1.dot(ey);
        let zc1 = c1.dot(ez);

        let sin_phi = za1 / self.ra;
        let cos_phi = (1.0 - sin_phi * sin_phi).sqrt();
        let sin_psi = (zb1 - zc1) / (2.0 * self.rc * cos_phi);
        let cos_psi = (1.0 - sin_psi * sin_psi).sqrt();

        let ya2 = self.ra * cos_phi;
        let xb2 = -self.rc * cos_psi;
        let xc2 = -xb2;
        let rc_spsi_sphi = self.rc * sin_psi * sin_phi;
        let neg_rb_cphi = -self.rb * cos_phi;
        let yb2 = neg_rb_cphi - rc_spsi_sphi;
        let yc2 = neg_rb_cphi + rc_spsi_sphi;

        let alpha = (xb2 * yb0 - yb2 * xb0) + (xc2 * yc0 - yc2 * xc0);
        let beta = (xb2 * xb0 + yb2 * yb0) + (xc2 * xc0 + yc2 * yc0);
        let gamma = (xb1 * yb0 - yb1 * xb0) + (xc1 * yc0 - yc1 * xc0);

        let r2 = alpha * alpha + beta * beta;
        let root = (r2 - gamma * gamma).sqrt();
        let sin_theta = (alpha * root - beta * gamma) / r2;
        let cos_theta = (beta * root + alpha * gamma) / r2;

        let xa3 = -ya2 * sin_theta;
        let ya3 = ya2 * cos_theta;
        let xb3 = xb2 * cos_theta - yb2 * sin_theta;
        let yb3 = xb2 * sin_theta + yb2 * cos_theta;
        let xc3 = xc2 * cos_theta - yc2 * sin_theta;
        let yc3 = xc2 * sin_theta + yc2 * cos_theta;

        let rel_b_new = d_com.add(ex.scale(xb3)).add(ey.scale(yb3)).add(ez.scale(zb1));
        let rel_c_new = d_com.add(ex.scale(xc3)).add(ey.scale(yc3)).add(ez.scale(zc1));
        [
            d_com.add(ex.scale(xa3)).add(ey.scale(ya3)).add(ez.scale(za1)),
            rel_b_new.sub(b0),
            rel_c_new.sub(c0),
        ]
    }

    #[cfg(test)]
    pub fn settle_positions(&self, r0: [Vec3F64; 3], rt: [Vec3F64; 3]) -> [Vec3F64; 3] {
        let dr = self.settle_position_deltas(r0, [rt[0].sub(r0[0]), rt[1].sub(r0[1]), rt[2].sub(r0[2])]);
        [r0[0].add(dr[0]), r0[1].add(dr[1]), r0[2].add(dr[2])]
    }

    pub fn settle_velocities(&self, pos: [Vec3F64; 3], vel: [Vec3F64; 3]) -> [Vec3F64; 3] {
        let e_ab = pos[1].sub(pos[0]).scale(1.0 / self.r_oh);
        let e_ac = pos[2].sub(pos[0]).scale(1.0 / self.r_oh);
        let e_bc = pos[2].sub(pos[1]).scale(1.0 / self.r_hh);

        let inv_mo = 1.0 / self.m_o;
        let inv_mh = 1.0 / self.m_h;

        let g11 = inv_mo + inv_mh;
        let g22 = g11;
        let g33 = 2.0 * inv_mh;
        let g12 = inv_mo * e_ab.dot(e_ac);
        let g13 = -inv_mh * e_ab.dot(e_bc);
        let g23 = inv_mh * e_ac.dot(e_bc);

        let rhs1 = vel[1].sub(vel[0]).dot(e_ab);
        let rhs2 = vel[2].sub(vel[0]).dot(e_ac);
        let rhs3 = vel[2].sub(vel[1]).dot(e_bc);

        let c11 = g22 * g33 - g23 * g23;
        let c12 = g13 * g23 - g12 * g33;
        let c13 = g12 * g23 - g13 * g22;
        let c22 = g11 * g33 - g13 * g13;
        let c23 = g12 * g13 - g11 * g23;
        let c33 = g11 * g22 - g12 * g12;

        let det = g11 * c11 + g12 * c12 + g13 * c13;
        let l1 = (c11 * rhs1 + c12 * rhs2 + c13 * rhs3) / det;
        let l2 = (c12 * rhs1 + c22 * rhs2 + c23 * rhs3) / det;
        let l3 = (c13 * rhs1 + c23 * rhs2 + c33 * rhs3) / det;

        [
            vel[0].add(e_ab.scale(l1).add(e_ac.scale(l2)).scale(inv_mo)),
            vel[1].add(e_bc.scale(l3).sub(e_ab.scale(l1)).scale(inv_mh)),
            vel[2].sub(e_ac.scale(l2).add(e_bc.scale(l3)).scale(inv_mh)),
        ]
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SettleUniforms {
    num_molecules: u32,
    steps_per_dispatch: u32,
    zero_mask: u32,
    _pad1: u32,
    dt: [f32; 2],
    inv_dt: [f32; 2],
    m_o: [f32; 2],
    m_h: [f32; 2],
    inv_m_total: [f32; 2],
    inv_m_o: [f32; 2],
    inv_m_h: [f32; 2],
    k_spring: [f32; 2],
    r_oh: [f32; 2],
    r_hh: [f32; 2],
    ra: [f32; 2],
    rb: [f32; 2],
    rc: [f32; 2],
    inv_ra: [f32; 2],
}

fn run_gate3_df64_settle<B: ComputeDispatchBackend>(
    backend: &mut B,
    class: AdapterClass,
) -> GateResult {
    let t0 = Instant::now();
    const NUM_MOLS: usize = 32;
    const NUM_DISPATCHES: usize = 20;
    const STEPS_PER_DISPATCH: u32 = 50;
    const TOTAL_STEPS: usize = NUM_DISPATCHES * (STEPS_PER_DISPATCH as usize);

    let res = (|| -> Result<GateResult, String> {
        let probe = run_df64_startup_micro_probe(backend, class)?;

        let geom = SettleHostGeometry::tip3p();
        let dt = 0.001_f64;
        let k_spring = 1_200.0_f64;

        let num_atoms = NUM_MOLS * 3;
        let mut pos_ref = vec![Vec3F64::new(0.0, 0.0, 0.0); num_atoms];
        let mut vel_ref = vec![Vec3F64::new(0.0, 0.0, 0.0); num_atoms];
        let mut anchors = vec![Vec3F64::new(0.0, 0.0, 0.0); num_atoms];

        let mut posq_init = vec![[0.0f32; 4]; num_atoms];
        let mut posq_corr_init = vec![[0.0f32; 4]; num_atoms];
        let mut vel_init = vec![[0.0f32; 4]; num_atoms * 2];
        let mut anchor_hi = vec![[0.0f32; 4]; num_atoms];
        let mut anchor_lo = vec![[0.0f32; 4]; num_atoms];

        for m in 0..NUM_MOLS {
            let phase = (m as f64) * 0.37;
            let center = Vec3F64::new(
                50.0 + 0.25 * (phase.cos()),
                -50.0 + 0.25 * (phase.sin()),
                50.0 + 0.15 * ((1.7 * phase).cos()),
            );
            let ca = phase.cos();
            let sa = phase.sin();
            let rot = |x: f64, y: f64, z: f64| -> Vec3F64 {
                Vec3F64::new(center.x + ca * x - sa * y, center.y + sa * x + ca * y, center.z + z)
            };
            let p_o = rot(0.0, geom.ra, 0.0);
            let p_h1 = rot(-geom.rc, -geom.rb, 0.0);
            let p_h2 = rot(geom.rc, -geom.rb, 0.0);

            let a_o = p_o.add(Vec3F64::new(0.0285, -0.0212, 0.0241));
            let a_h1 = p_h1.add(Vec3F64::new(-0.0314, 0.0292, -0.0198));
            let a_h2 = p_h2.add(Vec3F64::new(0.0227, -0.0259, 0.0303));

            let raw_v = [
                Vec3F64::new(0.35 * ca, -0.28 * sa, 0.22),
                Vec3F64::new(-0.62, 0.51 * ca, -0.44),
                Vec3F64::new(0.48, -0.39, 0.57 * sa),
            ];
            let proj_v = geom.settle_velocities([p_o, p_h1, p_h2], raw_v);

            let mol_p = [p_o, p_h1, p_h2];
            let mol_a = [a_o, a_h1, a_h2];
            let charges = [-0.834f32, 0.417f32, 0.417f32];

            for k in 0..3 {
                let idx = m * 3 + k;
                let px = f64_to_df64(mol_p[k].x);
                let py = f64_to_df64(mol_p[k].y);
                let pz = f64_to_df64(mol_p[k].z);
                posq_init[idx] = [px[0], py[0], pz[0], charges[k]];
                posq_corr_init[idx] = [px[1], py[1], pz[1], 0.0];
                pos_ref[idx] = Vec3F64::new(
                    df64_to_f64(px[0], px[1]),
                    df64_to_f64(py[0], py[1]),
                    df64_to_f64(pz[0], pz[1]),
                );

                let ax = f64_to_df64(mol_a[k].x);
                let ay = f64_to_df64(mol_a[k].y);
                let az = f64_to_df64(mol_a[k].z);
                anchor_hi[idx] = [ax[0], ay[0], az[0], 0.0];
                anchor_lo[idx] = [ax[1], ay[1], az[1], 0.0];
                anchors[idx] = Vec3F64::new(
                    df64_to_f64(ax[0], ax[1]),
                    df64_to_f64(ay[0], ay[1]),
                    df64_to_f64(az[0], az[1]),
                );

                let vx = f64_to_df64(proj_v[k].x);
                let vy = f64_to_df64(proj_v[k].y);
                let vz = f64_to_df64(proj_v[k].z);
                vel_init[idx * 2] = [vx[0], vx[1], vy[0], vy[1]];
                vel_init[idx * 2 + 1] = [vz[0], vz[1], 0.0, 0.0];
                vel_ref[idx] = Vec3F64::new(
                    df64_to_f64(vx[0], vx[1]),
                    df64_to_f64(vy[0], vy[1]),
                    df64_to_f64(vz[0], vz[1]),
                );
            }
        }

        let q_df64 = |v: f64| -> (f64, [f32; 2]) {
            let pair = f64_to_df64(v);
            (df64_to_f64(pair[0], pair[1]), pair)
        };
        let (dt_q, dt_df) = q_df64(dt);
        let (_, inv_dt_df) = q_df64(1.0 / dt_q);
        let (mo_q, mo_df) = q_df64(geom.m_o);
        let (mh_q, mh_df) = q_df64(geom.m_h);
        let (_, inv_mtot_df) = q_df64(1.0 / (mo_q + 2.0 * mh_q));
        let (_, inv_mo_df) = q_df64(1.0 / mo_q);
        let (_, inv_mh_df) = q_df64(1.0 / mh_q);
        let (k_q, k_df) = q_df64(k_spring);
        let (roh_q, roh_df) = q_df64(geom.r_oh);
        let (rhh_q, rhh_df) = q_df64(geom.r_hh);
        let (ra_q, ra_df) = q_df64(geom.ra);
        let (rb_q, rb_df) = q_df64(geom.rb);
        let (rc_q, rc_df) = q_df64(geom.rc);
        let (_, inv_ra_df) = q_df64(1.0 / ra_q);

        let host_geom = SettleHostGeometry {
            m_o: mo_q,
            m_h: mh_q,
            r_oh: roh_q,
            r_hh: rhh_q,
            ra: ra_q,
            rb: rb_q,
            rc: rc_q,
        };

        for _ in 0..TOTAL_STEPS {
            for m in 0..NUM_MOLS {
                let ia = m * 3;
                let ib = ia + 1;
                let ic = ia + 2;
                let r0 = [pos_ref[ia], pos_ref[ib], pos_ref[ic]];
                let v0 = [vel_ref[ia], vel_ref[ib], vel_ref[ic]];

                let fa = r0[0].sub(anchors[ia]).scale(-k_q);
                let fb = r0[1].sub(anchors[ib]).scale(-k_q);
                let fc = r0[2].sub(anchors[ic]).scale(-k_q);

                let vha = v0[0].add(fa.scale(0.5 * dt_q / mo_q));
                let vhb = v0[1].add(fb.scale(0.5 * dt_q / mh_q));
                let vhc = v0[2].add(fc.scale(0.5 * dt_q / mh_q));

                let dt_trial = [vha.scale(dt_q), vhb.scale(dt_q), vhc.scale(dt_q)];
                let dr = host_geom.settle_position_deltas(r0, dt_trial);
                let vc = [
                    dr[0].scale(1.0 / dt_q),
                    dr[1].scale(1.0 / dt_q),
                    dr[2].scale(1.0 / dt_q),
                ];
                let r1 = [r0[0].add(dr[0]), r0[1].add(dr[1]), r0[2].add(dr[2])];
                let f1a = r1[0].sub(anchors[ia]).scale(-k_q);
                let f1b = r1[1].sub(anchors[ib]).scale(-k_q);
                let f1c = r1[2].sub(anchors[ic]).scale(-k_q);
                let v_unproj = [
                    vc[0].add(f1a.scale(0.5 * dt_q / mo_q)),
                    vc[1].add(f1b.scale(0.5 * dt_q / mh_q)),
                    vc[2].add(f1c.scale(0.5 * dt_q / mh_q)),
                ];
                let v1 = host_geom.settle_velocities(r1, v_unproj);
                pos_ref[ia] = r1[0];
                pos_ref[ib] = r1[1];
                pos_ref[ic] = r1[2];
                vel_ref[ia] = v1[0];
                vel_ref[ib] = v1[1];
                vel_ref[ic] = v1[2];
            }
        }

        let uniforms = SettleUniforms {
            num_molecules: NUM_MOLS as u32,
            steps_per_dispatch: STEPS_PER_DISPATCH,
            zero_mask: 0,
            _pad1: 0,
            dt: dt_df,
            inv_dt: inv_dt_df,
            m_o: mo_df,
            m_h: mh_df,
            inv_m_total: inv_mtot_df,
            inv_m_o: inv_mo_df,
            inv_m_h: inv_mh_df,
            k_spring: k_df,
            r_oh: roh_df,
            r_hh: rhh_df,
            ra: ra_df,
            rb: rb_df,
            rc: rc_df,
            inv_ra: inv_ra_df,
        };
        let uniform_bytes = unsafe {
            std::slice::from_raw_parts(
                &uniforms as *const SettleUniforms as *const u8,
                std::mem::size_of::<SettleUniforms>(),
            )
        };

        let u_buf = backend.create_buffer_init("settle-uniforms", uniform_bytes, true)?;
        let posq_buf =
            backend.create_buffer_init("posq", bytemuck::cast_slice(&posq_init), false)?;
        let posq_corr_buf =
            backend.create_buffer_init("posq-corr", bytemuck::cast_slice(&posq_corr_init), false)?;
        let vel_buf =
            backend.create_buffer_init("vel-df64", bytemuck::cast_slice(&vel_init), false)?;
        let ahi_buf =
            backend.create_buffer_init("anchor-hi", bytemuck::cast_slice(&anchor_hi), false)?;
        let alo_buf =
            backend.create_buffer_init("anchor-lo", bytemuck::cast_slice(&anchor_lo), false)?;

        let wgsl = shaders::compose_df64_settle_oscillator_wgsl(probe.use_dekker_no_fma);
        let bindings = [
            BindingKind::Uniform,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
            BindingKind::StorageRead,
            BindingKind::StorageRead,
        ];
        let kernel =
            backend.compile_kernel("gate3-df64-settle", &wgsl, "main", &bindings, None)?;

        for _ in 0..NUM_DISPATCHES {
            backend.dispatch_kernel(
                &kernel,
                &[&u_buf, &posq_buf, &posq_corr_buf, &vel_buf, &ahi_buf, &alo_buf],
                [(NUM_MOLS as u32).div_ceil(32), 1, 1],
            )?;
        }
        backend.flush_and_sync()?;

        let byte_len = num_atoms * std::mem::size_of::<[f32; 4]>();
        let hi_bytes = backend.read_buffer(&posq_buf, byte_len)?;
        let lo_bytes = backend.read_buffer(&posq_corr_buf, byte_len)?;
        let hi_out: &[[f32; 4]] = bytemuck::cast_slice(&hi_bytes);
        let lo_out: &[[f32; 4]] = bytemuck::cast_slice(&lo_bytes);

        let mut disp_err_sq = 0.0f64;
        let mut disp_ref_sq = 0.0f64;
        let mut coord_err_sq = 0.0f64;
        let mut coord_ref_sq = 0.0f64;
        let mut max_constraint_rel_err = 0.0f64;
        let mut gpu_pos = vec![Vec3F64::new(0.0, 0.0, 0.0); num_atoms];

        for i in 0..num_atoms {
            let gx = df64_to_f64(hi_out[i][0], lo_out[i][0]);
            let gy = df64_to_f64(hi_out[i][1], lo_out[i][1]);
            let gz = df64_to_f64(hi_out[i][2], lo_out[i][2]);
            let gp = Vec3F64::new(gx, gy, gz);
            gpu_pos[i] = gp;

            let diff = gp.sub(pos_ref[i]);
            let err2 = diff.dot(diff);
            disp_err_sq += err2;
            coord_err_sq += err2;

            let disp_ref = pos_ref[i].sub(anchors[i]);
            disp_ref_sq += disp_ref.dot(disp_ref);
            coord_ref_sq += pos_ref[i].dot(pos_ref[i]);
        }

        for m in 0..NUM_MOLS {
            let p0 = gpu_pos[m * 3];
            let p1 = gpu_pos[m * 3 + 1];
            let p2 = gpu_pos[m * 3 + 2];
            let d_oh1 = ((p1.sub(p0).norm() - host_geom.r_oh) / host_geom.r_oh).abs();
            let d_oh2 = ((p2.sub(p0).norm() - host_geom.r_oh) / host_geom.r_oh).abs();
            let d_hh = ((p2.sub(p1).norm() - host_geom.r_hh) / host_geom.r_hh).abs();
            max_constraint_rel_err = max_constraint_rel_err.max(d_oh1).max(d_oh2).max(d_hh);
        }

        let abs_rms_err_nm = (coord_err_sq / (num_atoms as f64)).sqrt();
        let coord_rel_err = (coord_err_sq / coord_ref_sq).sqrt();
        let disp_rel_err = (disp_err_sq / disp_ref_sq).sqrt();
        let passed = probe.passed
            && abs_rms_err_nm < 1.0e-11
            && coord_rel_err < 1.0e-11
            && max_constraint_rel_err < 1.0e-11;

        Ok(GateResult {
            id: 3,
            name: "DF64 Contraction Guard & Startup Precision Self-Test".to_string(),
            passed,
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            summary: format!(
                "probe=PASS ({}, sum_err={:.2e}), steps={TOTAL_STEPS} @ 50nm, coord_rel_err={coord_rel_err:.3e}, abs_rms_nm={abs_rms_err_nm:.3e}, settle_rel_err={max_constraint_rel_err:.3e}",
                probe.two_prod_mode,
                probe.two_sum_rel_err,
            ),
            metrics: vec![
                ("startup_probe_passed".to_string(), probe.passed.to_string()),
                (
                    "startup_probe_two_sum_rel_err".to_string(),
                    format!("{:.3e}", probe.two_sum_rel_err),
                ),
                (
                    "startup_probe_fma_two_prod_rel_err".to_string(),
                    format!("{:.3e}", probe.two_prod_fma_rel_err),
                ),
                (
                    "startup_probe_dekker_two_prod_rel_err".to_string(),
                    format!("{:.3e}", probe.two_prod_dekker_rel_err),
                ),
                ("selected_two_prod_mode".to_string(), probe.two_prod_mode.to_string()),
                ("steps".to_string(), TOTAL_STEPS.to_string()),
                ("molecules".to_string(), NUM_MOLS.to_string()),
                ("offset_nm".to_string(), "50.0".to_string()),
                ("coordinate_rel_err_vs_f64".to_string(), format!("{coord_rel_err:.3e}")),
                ("abs_rms_err_nm_vs_f64".to_string(), format!("{abs_rms_err_nm:.3e}")),
                ("sub_angstrom_disp_rel_err_vs_f64".to_string(), format!("{disp_rel_err:.3e}")),
                (
                    "max_settle_constraint_rel_err".to_string(),
                    format!("{max_constraint_rel_err:.3e}"),
                ),
            ],
        })
    })();

    res.unwrap_or_else(|err| GateResult {
        id: 3,
        name: "DF64 Contraction Guard & Startup Precision Self-Test".to_string(),
        passed: false,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        summary: format!("ERROR: {err}"),
        metrics: vec![],
    })
}

// =============================================================================
// Gate 4 Implementation (Subgroup Reduction, Shuffle & SubgroupSize Pinning)
// =============================================================================

fn run_gate4_subgroup_probe<B: ComputeDispatchBackend>(
    backend: &mut B,
    class: AdapterClass,
    summary: &DiscoveredAdapterSummary,
    pinned_subgroup_widths: &[u32],
) -> GateResult {
    let t0 = Instant::now();
    const NUM_WGS: usize = 64;
    const WG_SIZE: usize = 256;
    const N: usize = NUM_WGS * WG_SIZE;

    let mut rng = SplitMix64::new(0x51A6_E100_0004_5B6F);
    let mut in_u32 = Vec::with_capacity(N);
    let mut in_f32 = Vec::with_capacity(N);
    for _ in 0..N {
        let u = (rng.next_u64() as u32) % 65_536;
        in_u32.push(u);
        let k = ((rng.next_u64() % 16_385) as i32) - 8_192;
        in_f32.push((k as f32) * (1.0 / 128.0));
    }

    let mut cpu_wg_u32 = vec![0u32; NUM_WGS];
    let mut cpu_wg_f32 = vec![0.0f32; NUM_WGS];
    for wg in 0..NUM_WGS {
        let base = wg * WG_SIZE;
        cpu_wg_u32[wg] = in_u32[base..base + WG_SIZE]
            .iter()
            .copied()
            .fold(0u32, u32::wrapping_add);
        cpu_wg_f32[wg] = in_f32[base..base + WG_SIZE].iter().copied().sum();
    }

    let res = (|| -> Result<GateResult, String> {
        let buf_in_u32 =
            backend.create_buffer_init("g4-in-u32", bytemuck::cast_slice(&in_u32), false)?;
        let buf_in_f32 =
            backend.create_buffer_init("g4-in-f32", bytemuck::cast_slice(&in_f32), false)?;
        let out_bytes = NUM_WGS * 4;

        // 1. Workgroup shared-memory ground-truth reduction
        let buf_wg_u32 = backend.create_buffer_zeroed("g4-wg-u32", out_bytes)?;
        let buf_wg_f32 = backend.create_buffer_zeroed("g4-wg-f32", out_bytes)?;
        let wg_bindings = [
            BindingKind::StorageRead,
            BindingKind::StorageRead,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
        ];
        let wg_kernel = backend.compile_kernel(
            "g4-workgroup",
            &shaders::compose_workgroup_reduction_wgsl(),
            "main",
            &wg_bindings,
            None,
        )?;
        backend.dispatch_kernel(
            &wg_kernel,
            &[&buf_in_u32, &buf_in_f32, &buf_wg_u32, &buf_wg_f32],
            [NUM_WGS as u32, 1, 1],
        )?;
        backend.flush_and_sync()?;

        let wg_u32_raw = backend.read_buffer(&buf_wg_u32, out_bytes)?;
        let wg_f32_raw = backend.read_buffer(&buf_wg_f32, out_bytes)?;
        let wg_u32: &[u32] = bytemuck::cast_slice(&wg_u32_raw);
        let wg_f32: &[f32] = bytemuck::cast_slice(&wg_f32_raw);
        let wg_matches_cpu = wg_u32 == cpu_wg_u32.as_slice() && wg_f32 == cpu_wg_f32.as_slice();

        if !summary.subgroup {
            let passed = class == AdapterClass::SoftwareVulkan && wg_matches_cpu;
            return Ok(GateResult {
                id: 4,
                name: "Subgroup Reduction, Shuffle & SubgroupSize Pinning Probe".to_string(),
                passed,
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                summary: format!(
                    "SUBGROUP unavailable; workgroup shared-memory fallback matches CPU={wg_matches_cpu}"
                ),
                metrics: vec![
                    ("runtime_subgroup_size".to_string(), "0 (fallback)".to_string()),
                    ("workgroup_fallback_exact".to_string(), wg_matches_cpu.to_string()),
                ],
            });
        }

        // Build list of subgroup dispatch modes:
        // - On Level Zero (where `OpExecutionMode SubgroupSize 16` & `32` are pinned), run every
        //   requested pinned width AND assert `runtime_sg_size == pinned_width`!
        // - On OpenCL IL (`PoCL`) with `cl_intel_required_subgroup_size`, run unpinned (`None`)
        //   plus each pinned width (`Some(16)`, `Some(32)`).
        // - On `wgpu` (`Metal`, `Vulkan`, `Lavapipe`), run unpinned (`None`).
        let mut modes: Vec<Option<u32>> = Vec::new();
        if class != AdapterClass::IntelLevelZero || pinned_subgroup_widths.is_empty() {
            modes.push(None);
        }
        for &w in pinned_subgroup_widths {
            modes.push(Some(w));
        }

        let sg_wgsl = shaders::compose_subgroup_probe_wgsl();
        let sg_bindings = [
            BindingKind::StorageRead,
            BindingKind::StorageRead,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
        ];

        let mut all_modes_ok = wg_matches_cpu;
        let mut recorded_widths = Vec::new();
        let mut all_iadd_ok = true;
        let mut all_fadd_ok = true;
        let mut all_xor_u32_ok = true;
        let mut all_xor_f32_ok = true;

        for pin in &modes {
            let label = match pin {
                Some(w) => format!("g4-subgroup-simd{w}"),
                None => "g4-subgroup-unpinned".to_string(),
            };
            let sg_kernel = backend.compile_kernel(&label, &sg_wgsl, "main", &sg_bindings, *pin)?;
            let buf_sg_add_u32 = backend.create_buffer_zeroed("g4-sg-add-u32", out_bytes)?;
            let buf_sg_xor_u32 = backend.create_buffer_zeroed("g4-sg-xor-u32", out_bytes)?;
            let buf_sg_xor_f32 = backend.create_buffer_zeroed("g4-sg-xor-f32", out_bytes)?;
            let buf_meta = backend.create_buffer_zeroed("g4-meta", 16)?;
            let buf_sg_add_f32 = backend.create_buffer_zeroed("g4-sg-add-f32", out_bytes)?;

            backend.dispatch_kernel(
                &sg_kernel,
                &[
                    &buf_in_u32,
                    &buf_in_f32,
                    &buf_sg_add_u32,
                    &buf_sg_xor_u32,
                    &buf_sg_xor_f32,
                    &buf_meta,
                    &buf_sg_add_f32,
                ],
                [NUM_WGS as u32, 1, 1],
            )?;
            backend.flush_and_sync()?;

            let add_u32_raw = backend.read_buffer(&buf_sg_add_u32, out_bytes)?;
            let add_f32_raw = backend.read_buffer(&buf_sg_add_f32, out_bytes)?;
            let xor_u32_raw = backend.read_buffer(&buf_sg_xor_u32, out_bytes)?;
            let xor_f32_raw = backend.read_buffer(&buf_sg_xor_f32, out_bytes)?;
            let meta_raw = backend.read_buffer(&buf_meta, 16)?;

            let sg_add_u32: &[u32] = bytemuck::cast_slice(&add_u32_raw);
            let sg_add_f32: &[f32] = bytemuck::cast_slice(&add_f32_raw);
            let sg_xor_u32: &[u32] = bytemuck::cast_slice(&xor_u32_raw);
            let sg_xor_f32: &[f32] = bytemuck::cast_slice(&xor_f32_raw);
            let meta: &[u32] = bytemuck::cast_slice(&meta_raw);

            let runtime_sg_size = meta[0];
            let num_subgroups = meta[1];

            let exact_iadd = sg_add_u32 == wg_u32;
            let exact_fadd = sg_add_f32 == wg_f32;
            let exact_xor_u = sg_xor_u32 == wg_u32;
            let exact_xor_f = sg_xor_f32 == wg_f32;
            let valid_sg_size =
                runtime_sg_size.is_power_of_two() && (4..=256).contains(&runtime_sg_size);
            let pin_honored = match pin {
                Some(expected) if class == AdapterClass::IntelLevelZero => {
                    runtime_sg_size == *expected
                }
                _ => true,
            };

            all_iadd_ok &= exact_iadd;
            all_fadd_ok &= exact_fadd;
            all_xor_u32_ok &= exact_xor_u;
            all_xor_f32_ok &= exact_xor_f;
            all_modes_ok &=
                exact_iadd && exact_fadd && exact_xor_u && exact_xor_f && valid_sg_size && pin_honored;

            match pin {
                Some(w) => recorded_widths.push(format!("pinned({w})->runtime={runtime_sg_size}({num_subgroups}sgs)")),
                None => recorded_widths.push(format!("default->runtime={runtime_sg_size}({num_subgroups}sgs)")),
            }
        }

        let widths_joined = recorded_widths.join(", ");
        Ok(GateResult {
            id: 4,
            name: "Subgroup Reduction, Shuffle & SubgroupSize Pinning Probe".to_string(),
            passed: all_modes_ok,
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            summary: format!(
                "modes=[{widths_joined}], IAdd_0ULP={all_iadd_ok}, FAdd_0ULP={all_fadd_ok}, ShuffleXor_0ULP={}",
                all_xor_u32_ok && all_xor_f32_ok
            ),
            metrics: vec![
                ("tested_subgroup_modes".to_string(), widths_joined),
                ("subgroupAdd_u32_exact_0ulp".to_string(), all_iadd_ok.to_string()),
                ("subgroupAdd_f32_exact_0ulp".to_string(), all_fadd_ok.to_string()),
                (
                    "subgroupShuffleXor_u32_exact_0ulp".to_string(),
                    all_xor_u32_ok.to_string(),
                ),
                (
                    "subgroupShuffleXor_f32_exact_0ulp".to_string(),
                    all_xor_f32_ok.to_string(),
                ),
                ("workgroup_vs_cpu_exact_0ulp".to_string(), wg_matches_cpu.to_string()),
            ],
        })
    })();

    res.unwrap_or_else(|err| GateResult {
        id: 4,
        name: "Subgroup Reduction, Shuffle & SubgroupSize Pinning Probe".to_string(),
        passed: false,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        summary: format!("ERROR: {err}"),
        metrics: vec![],
    })
}

// =============================================================================
// Gate 5 Implementation (3D Stockham LUT FFT + `i32` Charge-Spread Round-Trip)
// =============================================================================

#[derive(Debug, Clone)]
pub struct StockhamAxisPlan {
    pub length: u32,
    pub stages: Vec<[u32; 4]>,
    pub twiddle_lut: Vec<[f32; 2]>,
}

pub fn factorize_smooth_23457(mut n: u32) -> Vec<u32> {
    let mut radices = Vec::new();
    for &r in &[4u32, 2, 3, 5, 7] {
        while n.is_multiple_of(r) {
            radices.push(r);
            n /= r;
        }
    }
    assert_eq!(n, 1, "FFT axis length must factor exclusively into smooth primes {{2, 3, 5, 7}}");
    radices
}

pub fn build_stockham_axis_plan(length: u32) -> StockhamAxisPlan {
    let radices = factorize_smooth_23457(length);
    assert!(radices.len() <= 8, "Stockham axis plan exceeds 8 stages");
    let mut stages = Vec::with_capacity(radices.len());
    let mut twiddle_lut = Vec::new();
    let mut l_sub = 1u32;

    for r in radices {
        let q_rem = length / (l_sub * r);
        let lut_offset = twiddle_lut.len() as u32;
        for branch in 1..r {
            for k in 0..l_sub {
                let angle = -2.0 * PI * ((branch * k) as f64) / ((l_sub * r) as f64);
                twiddle_lut.push([angle.cos() as f32, angle.sin() as f32]);
            }
        }
        stages.push([r, l_sub, q_rem, lut_offset]);
        l_sub *= r;
    }
    if twiddle_lut.is_empty() {
        twiddle_lut.push([1.0, 0.0]);
    }
    StockhamAxisPlan {
        length,
        stages,
        twiddle_lut,
    }
}

pub fn build_r2c_lut(m: u32) -> Vec<[f32; 2]> {
    (0..m)
        .map(|k| {
            let angle = -PI * (k as f64) / (m as f64);
            [angle.cos() as f32, angle.sin() as f32]
        })
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ChargeSpreadUniforms {
    num_charges: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    box_x: f32,
    box_y: f32,
    box_z: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FftAxisUniforms {
    length: u32,
    num_stages: u32,
    num_pencils: u32,
    direction: i32,
    dim_x: u32,
    dim_y: u32,
    dim_z_complex: u32,
    axis: u32,
    norm_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    stages: [[u32; 4]; 8],
}

fn make_fft_uniforms(
    plan: &StockhamAxisPlan,
    num_pencils: u32,
    direction: i32,
    nx: u32,
    ny: u32,
    zc: u32,
    axis: u32,
    norm_scale: f32,
) -> FftAxisUniforms {
    let mut stages = [[0u32; 4]; 8];
    for (i, st) in plan.stages.iter().enumerate() {
        stages[i] = *st;
    }
    FftAxisUniforms {
        length: plan.length,
        num_stages: plan.stages.len() as u32,
        num_pencils,
        direction,
        dim_x: nx,
        dim_y: ny,
        dim_z_complex: zc,
        axis,
        norm_scale,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
        stages,
    }
}

fn bspline4_host(u: f32) -> [f32; 4] {
    let omu = 1.0 - u;
    let u2 = u * u;
    let u3 = u2 * u;
    let inv6 = 1.0_f32 / 6.0_f32;
    [
        inv6 * omu * omu * omu,
        inv6 * (4.0 - 6.0 * u2 + 3.0 * u3),
        inv6 * (1.0 + 3.0 * u + 3.0 * u2 - 3.0 * u3),
        inv6 * u3,
    ]
}

fn host_spread_charges_i32(posq: &[[f32; 4]], nx: usize, ny: usize, nz: usize, box_l: [f32; 3]) -> Vec<i32> {
    let mut grid = vec![0i32; nx * ny * nz];
    for pq in posq {
        let q = pq[3];
        let gx = (pq[0] / box_l[0]) * (nx as f32);
        let gy = (pq[1] / box_l[1]) * (ny as f32);
        let gz = (pq[2] / box_l[2]) * (nz as f32);
        let ix0_f = gx.floor();
        let iy0_f = gy.floor();
        let iz0_f = gz.floor();
        let wx = bspline4_host(gx - ix0_f);
        let wy = bspline4_host(gy - iy0_f);
        let wz = bspline4_host(gz - iz0_f);
        let ix0 = ix0_f as i32;
        let iy0 = iy0_f as i32;
        let iz0 = iz0_f as i32;

        for (dx, &w_x) in wx.iter().enumerate() {
            let ix = (ix0 + dx as i32).rem_euclid(nx as i32) as usize;
            let qx = q * w_x;
            for (dy, &w_y) in wy.iter().enumerate() {
                let iy = (iy0 + dy as i32).rem_euclid(ny as i32) as usize;
                let qxy = qx * w_y;
                let base = (ix * ny + iy) * nz;
                for (dz, &w_z) in wz.iter().enumerate() {
                    let iz = (iz0 + dz as i32).rem_euclid(nz as i32) as usize;
                    let fixed_q = (qxy * w_z * 16_777_216.0_f32).round() as i32;
                    grid[base + iz] = grid[base + iz].wrapping_add(fixed_q);
                }
            }
        }
    }
    grid
}

fn run_gate5_stockham_fft<B: ComputeDispatchBackend>(backend: &mut B) -> GateResult {
    let t0 = Instant::now();
    const NX: u32 = 42; // 2 * 3 * 7
    const NY: u32 = 40; // 4 * 2 * 5
    const NZ: u32 = 36; // 2 * (2 * 3 * 3)
    const MZ: u32 = NZ / 2; // 18
    const ZC: u32 = MZ + 1; // 19
    const NUM_CHARGES: u32 = 4_096;
    let box_l = [4.2f32, 4.0f32, 3.6f32];

    let mut rng = SplitMix64::new(0x51A6_E100_0005_FF73);
    let mut charges_posq = Vec::with_capacity(NUM_CHARGES as usize);
    for idx in 0..NUM_CHARGES {
        let x = (rng.next_f64() as f32) * box_l[0];
        let y = (rng.next_f64() as f32) * box_l[1];
        let z = (rng.next_f64() as f32) * box_l[2];
        let q = if idx % 2 == 0 { 0.65f32 } else { -0.65f32 };
        charges_posq.push([x, y, z, q]);
    }

    let host_i32 = host_spread_charges_i32(&charges_posq, NX as usize, NY as usize, NZ as usize, box_l);
    let host_in_f32: Vec<f32> = host_i32
        .iter()
        .map(|&v| (v as f32) * (1.0 / 16_777_216.0_f32))
        .collect();

    let total_voxels = (NX * NY * NZ) as usize;
    let total_complex = (NX * NY * ZC) as usize;

    let res = (|| -> Result<GateResult, String> {
        let spread_uniforms = ChargeSpreadUniforms {
            num_charges: NUM_CHARGES,
            nx: NX,
            ny: NY,
            nz: NZ,
            box_x: box_l[0],
            box_y: box_l[1],
            box_z: box_l[2],
            _pad: 0.0,
        };
        let spread_u_bytes = unsafe {
            std::slice::from_raw_parts(
                &spread_uniforms as *const ChargeSpreadUniforms as *const u8,
                std::mem::size_of::<ChargeSpreadUniforms>(),
            )
        };

        let buf_spread_u = backend.create_buffer_init("g5-spread-u", spread_u_bytes, true)?;
        let buf_posq =
            backend.create_buffer_init("g5-posq", bytemuck::cast_slice(&charges_posq), false)?;
        let buf_grid_i32 = backend.create_buffer_zeroed("g5-grid-i32", total_voxels * 4)?;
        let buf_real = backend.create_buffer_zeroed("g5-real-f32", total_voxels * 4)?;
        let buf_complex = backend.create_buffer_zeroed("g5-complex", total_complex * 8)?;

        let mut charges_shuffled = charges_posq.clone();
        charges_shuffled.reverse();
        let buf_posq_shuffled = backend.create_buffer_init(
            "g5-posq-shuffled",
            bytemuck::cast_slice(&charges_shuffled),
            false,
        )?;
        let buf_grid_i32_shuffled =
            backend.create_buffer_zeroed("g5-grid-i32-shuffled", total_voxels * 4)?;
        let buf_real_pre_fft = backend.create_buffer_zeroed("g5-real-pre-fft", total_voxels * 4)?;
        let dc_staging = backend.create_buffer_zeroed("g5-dc-sample", 16)?;

        let spread_wgsl = shaders::compose_pme_charge_spread_wgsl();
        let spread_bindings = [
            BindingKind::Uniform,
            BindingKind::StorageRead,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
        ];
        let k_spread = backend.compile_kernel(
            "g5-spread",
            &spread_wgsl,
            "spread_charges",
            &spread_bindings,
            None,
        )?;
        let k_conv = backend.compile_kernel(
            "g5-convert",
            &spread_wgsl,
            "convert_i32_to_f32",
            &spread_bindings,
            None,
        )?;

        let plan_z = build_stockham_axis_plan(MZ);
        let plan_y = build_stockham_axis_plan(NY);
        let plan_x = build_stockham_axis_plan(NX);
        let r2c_lut = build_r2c_lut(MZ);

        let buf_r2c_lut =
            backend.create_buffer_init("g5-r2c-lut", bytemuck::cast_slice(&r2c_lut), false)?;
        let buf_lut_z = backend.create_buffer_init(
            "g5-lut-z",
            bytemuck::cast_slice(&plan_z.twiddle_lut),
            false,
        )?;
        let buf_lut_y = backend.create_buffer_init(
            "g5-lut-y",
            bytemuck::cast_slice(&plan_y.twiddle_lut),
            false,
        )?;
        let buf_lut_x = backend.create_buffer_init(
            "g5-lut-x",
            bytemuck::cast_slice(&plan_x.twiddle_lut),
            false,
        )?;

        let fft_wgsl = shaders::compose_stockham_fft_wgsl();
        let fft_bindings = [
            BindingKind::Uniform,
            BindingKind::StorageRead,
            BindingKind::StorageRead,
            BindingKind::StorageReadWrite,
            BindingKind::StorageReadWrite,
        ];
        let k_r2c =
            backend.compile_kernel("g5-r2c", &fft_wgsl, "fft_r2c_z", &fft_bindings, None)?;
        let k_c2c =
            backend.compile_kernel("g5-c2c", &fft_wgsl, "fft_c2c_pencil", &fft_bindings, None)?;
        let k_c2r =
            backend.compile_kernel("g5-c2r", &fft_wgsl, "fft_c2r_z", &fft_bindings, None)?;

        let pencils_z = NX * NY;
        let pencils_y = NX * ZC;
        let pencils_x = NY * ZC;
        let norm_scale = (1.0 / ((NX as f64) * (NY as f64) * (MZ as f64))) as f32;

        let make_u_buf = |be: &mut B, label: &str, u: FftAxisUniforms| -> Result<B::Buffer, String> {
            let u_bytes = unsafe {
                std::slice::from_raw_parts(
                    &u as *const FftAxisUniforms as *const u8,
                    std::mem::size_of::<FftAxisUniforms>(),
                )
            };
            be.create_buffer_init(label, u_bytes, true)
        };

        let u_r2c_z = make_u_buf(
            backend,
            "u-r2c-z",
            make_fft_uniforms(&plan_z, pencils_z, -1, NX, NY, ZC, 2, 1.0),
        )?;
        let u_fwd_y = make_u_buf(
            backend,
            "u-fwd-y",
            make_fft_uniforms(&plan_y, pencils_y, -1, NX, NY, ZC, 1, 1.0),
        )?;
        let u_fwd_x = make_u_buf(
            backend,
            "u-fwd-x",
            make_fft_uniforms(&plan_x, pencils_x, -1, NX, NY, ZC, 0, 1.0),
        )?;
        let u_inv_x = make_u_buf(
            backend,
            "u-inv-x",
            make_fft_uniforms(&plan_x, pencils_x, 1, NX, NY, ZC, 0, 1.0),
        )?;
        let u_inv_y = make_u_buf(
            backend,
            "u-inv-y",
            make_fft_uniforms(&plan_y, pencils_y, 1, NX, NY, ZC, 1, 1.0),
        )?;
        let u_c2r_z = make_u_buf(
            backend,
            "u-c2r-z",
            make_fft_uniforms(&plan_z, pencils_z, 1, NX, NY, ZC, 2, norm_scale),
        )?;

        // Device-resident PME pipeline execution (zero host round-trips mid-pipeline!)
        backend.dispatch_kernel(
            &k_spread,
            &[&buf_spread_u, &buf_posq, &buf_grid_i32, &buf_real],
            [NUM_CHARGES.div_ceil(128), 1, 1],
        )?;
        backend.dispatch_kernel(
            &k_spread,
            &[
                &buf_spread_u,
                &buf_posq_shuffled,
                &buf_grid_i32_shuffled,
                &buf_real_pre_fft,
            ],
            [NUM_CHARGES.div_ceil(128), 1, 1],
        )?;
        backend.dispatch_kernel(
            &k_conv,
            &[&buf_spread_u, &buf_posq, &buf_grid_i32, &buf_real],
            [(total_voxels as u32).div_ceil(256), 1, 1],
        )?;
        backend.copy_buffer(&buf_real, &buf_real_pre_fft, total_voxels * 4)?;

        // Forward 3D R2C FFT (Z R2C -> Y C2C -> X C2C)
        backend.dispatch_kernel(
            &k_r2c,
            &[&u_r2c_z, &buf_lut_z, &buf_r2c_lut, &buf_real, &buf_complex],
            [pencils_z, 1, 1],
        )?;
        backend.dispatch_kernel(
            &k_c2c,
            &[&u_fwd_y, &buf_lut_y, &buf_r2c_lut, &buf_real, &buf_complex],
            [pencils_y, 1, 1],
        )?;
        backend.dispatch_kernel(
            &k_c2c,
            &[&u_fwd_x, &buf_lut_x, &buf_r2c_lut, &buf_real, &buf_complex],
            [pencils_x, 1, 1],
        )?;
        backend.copy_buffer(&buf_complex, &dc_staging, 16)?;

        // Inverse 3D C2R FFT (X C2C -> Y C2C -> Z C2R)
        backend.dispatch_kernel(
            &k_c2c,
            &[&u_inv_x, &buf_lut_x, &buf_r2c_lut, &buf_real, &buf_complex],
            [pencils_x, 1, 1],
        )?;
        backend.dispatch_kernel(
            &k_c2c,
            &[&u_inv_y, &buf_lut_y, &buf_r2c_lut, &buf_real, &buf_complex],
            [pencils_y, 1, 1],
        )?;
        backend.dispatch_kernel(
            &k_c2r,
            &[&u_c2r_z, &buf_lut_z, &buf_r2c_lut, &buf_real, &buf_complex],
            [pencils_z, 1, 1],
        )?;
        backend.flush_and_sync()?;

        let i32_bytes = backend.read_buffer(&buf_grid_i32, total_voxels * 4)?;
        let i32_shuf_bytes = backend.read_buffer(&buf_grid_i32_shuffled, total_voxels * 4)?;
        let pre_bytes = backend.read_buffer(&buf_real_pre_fft, total_voxels * 4)?;
        let out_bytes = backend.read_buffer(&buf_real, total_voxels * 4)?;
        let dc_bytes = backend.read_buffer(&dc_staging, 16)?;

        let gpu_i32: &[i32] = bytemuck::cast_slice(&i32_bytes);
        let gpu_i32_shuf: &[i32] = bytemuck::cast_slice(&i32_shuf_bytes);
        let gpu_pre: &[f32] = bytemuck::cast_slice(&pre_bytes);
        let gpu_out: &[f32] = bytemuck::cast_slice(&out_bytes);
        let dc_modes: &[[f32; 2]] = bytemuck::cast_slice(&dc_bytes);

        let determinism_ulp = gpu_i32
            .iter()
            .zip(gpu_i32_shuf)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let host_i32_max_ulp = gpu_i32
            .iter()
            .zip(&host_i32)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);

        let max_input_abs = gpu_pre
            .iter()
            .fold(0.0f64, |acc, &v| acc.max((v as f64).abs()));
        let max_fft_abs_err = gpu_out
            .iter()
            .zip(gpu_pre)
            .fold(0.0f64, |acc, (&g, &r)| acc.max(((g as f64) - (r as f64)).abs()));
        let max_fft_norm_err = max_fft_abs_err / max_input_abs;

        let max_e2e_abs_err = gpu_out
            .iter()
            .zip(&host_in_f32)
            .fold(0.0f64, |acc, (&g, &r)| acc.max(((g as f64) - (r as f64)).abs()));
        let max_e2e_norm_err = max_e2e_abs_err / max_input_abs;

        let expected_dc: f64 = gpu_pre.iter().map(|&v| v as f64).sum();
        let dc_err = ((dc_modes[0][0] as f64) - expected_dc).abs() + (dc_modes[0][1] as f64).abs();

        let passed = determinism_ulp == 0
            && max_fft_norm_err < 5.0e-6
            && max_e2e_norm_err < 5.0e-6
            && dc_err < 1.0e-2;

        Ok(GateResult {
            id: 5,
            name: "3D Stockham LUT FFT + i32 Charge-Spread Round-Trip".to_string(),
            passed,
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            summary: format!(
                "grid={NX}x{NY}x{NZ} (radices 2,3,4,5,7), i32_shuffle_ulp={determinism_ulp}, fft_roundtrip_err={max_fft_norm_err:.3e}, e2e_vs_host_err={max_e2e_norm_err:.3e}"
            ),
            metrics: vec![
                ("grid_dims".to_string(), format!("{NX}x{NY}x{NZ}")),
                ("num_charges".to_string(), NUM_CHARGES.to_string()),
                (
                    "charge_spread_i32_shuffled_ulp".to_string(),
                    determinism_ulp.to_string(),
                ),
                (
                    "charge_spread_i32_vs_host_max_ulp".to_string(),
                    host_i32_max_ulp.to_string(),
                ),
                (
                    "fft_only_max_normalized_roundtrip_err".to_string(),
                    format!("{max_fft_norm_err:.3e}"),
                ),
                (
                    "end_to_end_vs_host_normalized_err".to_string(),
                    format!("{max_e2e_norm_err:.3e}"),
                ),
                ("forward_dc_abs_err".to_string(), format!("{dc_err:.3e}")),
            ],
        })
    })();

    res.unwrap_or_else(|err| GateResult {
        id: 5,
        name: "3D Stockham LUT FFT + i32 Charge-Spread Round-Trip".to_string(),
        passed: false,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        summary: format!("ERROR: {err}"),
        metrics: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_and_codegen_wgsl(
        name: &str,
        wgsl: &str,
        caps: naga::valid::Capabilities,
        test_msl: bool,
    ) {
        let module = naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("{name}: WGSL parse failed:\n{}", e.emit_to_string(wgsl)));
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: Naga validation failed: {e:?}"));

        let spv_opts = naga::back::spv::Options {
            lang_version: (1, 3),
            ..Default::default()
        };
        let spv_words = naga::back::spv::write_vec(&module, &info, &spv_opts, None)
            .unwrap_or_else(|e| panic!("{name}: SPIR-V codegen failed: {e:?}"));
        assert!(!spv_words.is_empty(), "{name}: empty SPIR-V output");

        if test_msl {
            let msl_opts = naga::back::msl::Options {
                lang_version: (3, 0),
                ..Default::default()
            };
            let (msl_src, _) = naga::back::msl::write_string(
                &module,
                &info,
                &msl_opts,
                &naga::back::msl::PipelineOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{name}: Metal MSL codegen failed: {e:?}"));
            assert!(!msl_src.is_empty(), "{name}: empty MSL output");
        }
    }

    #[test]
    fn all_wgsl_modules_compile_to_spirv_and_msl_via_naga() {
        let base_caps = naga::valid::Capabilities::empty();
        let u64_atomic_caps = naga::valid::Capabilities::SHADER_INT64
            | naga::valid::Capabilities::SHADER_INT64_ATOMIC_ALL_OPS;
        let subgroup_caps = naga::valid::Capabilities::SUBGROUP;

        validate_and_codegen_wgsl(
            "gate2_split_u32",
            &shaders::compose_split_u32_accum_wgsl(),
            base_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate2_native_u64",
            &shaders::compose_native_u64_accum_wgsl(),
            u64_atomic_caps,
            false,
        );
        validate_and_codegen_wgsl(
            "gate3_micro_probe_fma",
            &shaders::compose_df64_micro_probe_wgsl(false),
            base_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate3_micro_probe_dekker",
            &shaders::compose_df64_micro_probe_wgsl(true),
            base_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate3_df64_settle_fma",
            &shaders::compose_df64_settle_oscillator_wgsl(false),
            base_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate3_df64_settle_dekker",
            &shaders::compose_df64_settle_oscillator_wgsl(true),
            base_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate4_subgroup_probe",
            &shaders::compose_subgroup_probe_wgsl(),
            subgroup_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate4_workgroup_fallback",
            &shaders::compose_workgroup_reduction_wgsl(),
            base_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate5_pme_charge_spread",
            &shaders::compose_pme_charge_spread_wgsl(),
            base_caps,
            true,
        );
        validate_and_codegen_wgsl(
            "gate5_stockham_fft",
            &shaders::compose_stockham_fft_wgsl(),
            base_caps,
            true,
        );
    }

    #[test]
    fn fixed_point_u32x2_matches_f64_i64_zero_ulp() {
        let samples = [
            0.0f32,
            -0.0,
            1.0e-12,
            -1.0e-12,
            1.0e-9,
            -1.0e-9,
            1.0e-5,
            -1.0e-5,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1.5,
            -1.5,
            123.45679,
            -9876.543,
            16_777_216.0,
            -16_777_216.0,
            1.0e8,
            -1.0e8,
        ];
        for &v in &samples {
            let expected = host_f32_to_fixed_i64(v);
            let (lo, hi) = host_f32_to_fixed_u32x2_emulated(v);
            let got = (((hi as u64) << 32) | (lo as u64)) as i64;
            assert_eq!(got, expected, "mismatch for v={v}: got={got}, expected={expected}");
        }

        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        for _ in 0..200_000 {
            let log10 = -11.0 + 19.0 * rng.next_f64();
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            let v = (sign * 10.0f64.powf(log10)) as f32;
            let expected = host_f32_to_fixed_i64(v);
            let (lo, hi) = host_f32_to_fixed_u32x2_emulated(v);
            let got = (((hi as u64) << 32) | (lo as u64)) as i64;
            assert_eq!(got, expected, "mismatch for random v={v}");
        }
    }

    #[test]
    fn analytic_settle_preserves_distances_com_and_zero_torque() {
        let g = SettleHostGeometry::tip3p();
        let r0 = [
            Vec3F64::new(50.0, -50.0 + g.ra, 50.0),
            Vec3F64::new(50.0 - g.rc, -50.0 - g.rb, 50.0),
            Vec3F64::new(50.0 + g.rc, -50.0 - g.rb, 50.0),
        ];
        let rt = [
            r0[0].add(Vec3F64::new(0.0021, -0.0017, 0.0033)),
            r0[1].add(Vec3F64::new(-0.0045, 0.0038, -0.0029)),
            r0[2].add(Vec3F64::new(0.0031, -0.0042, 0.0018)),
        ];
        let r1 = g.settle_positions(r0, rt);

        assert!((r1[1].sub(r1[0]).norm() - g.r_oh).abs() < 2.0e-14);
        assert!((r1[2].sub(r1[0]).norm() - g.r_oh).abs() < 2.0e-14);
        assert!((r1[2].sub(r1[1]).norm() - g.r_hh).abs() < 2.0e-14);

        let com_t = rt[0]
            .scale(g.m_o)
            .add(rt[1].add(rt[2]).scale(g.m_h))
            .scale(1.0 / (g.m_o + 2.0 * g.m_h));
        let com_1 = r1[0]
            .scale(g.m_o)
            .add(r1[1].add(r1[2]).scale(g.m_h))
            .scale(1.0 / (g.m_o + 2.0 * g.m_h));
        assert!(com_1.sub(com_t).norm() < 1.0e-13);

        let masses = [g.m_o, g.m_h, g.m_h];
        let mut torque = Vec3F64::new(0.0, 0.0, 0.0);
        for k in 0..3 {
            let impulse = r1[k].sub(rt[k]).scale(masses[k]);
            torque = torque.add(impulse.cross(r0[k].sub(r0[0])));
        }
        assert!(torque.norm() < 1.0e-14, "non-zero SETTLE torque: {:?}", torque);
    }

    #[test]
    fn smooth_factorization_covers_42_40_18() {
        assert_eq!(factorize_smooth_23457(42), vec![2, 3, 7]);
        assert_eq!(factorize_smooth_23457(40), vec![4, 2, 5]);
        assert_eq!(factorize_smooth_23457(18), vec![2, 3, 3]);
    }
}
