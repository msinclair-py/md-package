//! Host reference oracles, `wgpu` execution pipelines, and `naga` SPIR-V/MSL tests
//! for the 5 Stage 1 GPU smoke-check gates.

use std::f64::consts::PI;
use std::time::Instant;

use wgpu::util::DeviceExt;

use crate::report::{AdapterSmokeReport, DiscoveredAdapterSummary, GateResult};
use crate::shaders;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterClass {
    NvidiaVulkan,
    IntelVulkan,
    OtherHardwareVulkan,
    AppleMetal,
    SoftwareVulkan,
}

impl AdapterClass {
    pub fn classify(info: &wgpu::AdapterInfo) -> Self {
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

    pub fn role_label(self) -> &'static str {
        match self {
            Self::NvidiaVulkan => "nvidia-vulkan-primary",
            Self::IntelVulkan => "intel-vulkan-primary",
            Self::OtherHardwareVulkan => "hardware-vulkan-primary",
            Self::AppleMetal => "apple-metal-local",
            Self::SoftwareVulkan => "linux-lavapipe-software-vulkan",
        }
    }
}

pub fn summarize_adapter(adapter: &wgpu::Adapter) -> DiscoveredAdapterSummary {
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

    /// Uniform in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn read_buffer_bytes(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback-staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback-encoder"),
    });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .expect("staging map channel closed")
        .expect("staging buffer map_async failed");
    let data = slice
        .get_mapped_range()
        .expect("staging get_mapped_range failed")
        .to_vec();
    staging.unmap();
    data
}

pub fn evaluate_adapter(adapter: &wgpu::Adapter) -> AdapterSmokeReport {
    let info = adapter.get_info();
    let class = AdapterClass::classify(&info);
    let summary = summarize_adapter(adapter);

    let mut gates = Vec::with_capacity(5);

    // -------------------------------------------------------------------------
    // Gate 1: Adapter & Feature Gate
    // -------------------------------------------------------------------------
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

    // Request `wgpu::Device` with the supported subset of Stage 1 native features.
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
            for id in 2..=5 {
                gates.push(GateResult {
                    id,
                    name: format!("Gate {id} (skipped due to request_device failure)"),
                    passed: false,
                    duration_ms: 0.0,
                    summary: format!("request_device failed: {err}"),
                    metrics: vec![],
                });
            }
            return AdapterSmokeReport {
                adapter: summary,
                target_role: class.role_label().to_string(),
                overall_passed: false,
                gates,
            };
        }
    };

    // -------------------------------------------------------------------------
    // Gate 2: High-Contention Fixed-Point Bit-Identity
    // -------------------------------------------------------------------------
    gates.push(run_gate2_fixed_point(&device, &queue, class, &summary));

    // -------------------------------------------------------------------------
    // Gate 3: DF64 + Split-Coordinate FMA Contraction Guard
    // -------------------------------------------------------------------------
    gates.push(run_gate3_df64_settle(&device, &queue, class));

    // -------------------------------------------------------------------------
    // Gate 4: Subgroup Reduction & Shuffle Probe
    // -------------------------------------------------------------------------
    gates.push(run_gate4_subgroup_probe(&device, &queue, class, &summary));

    // -------------------------------------------------------------------------
    // Gate 5: 3D Stockham LUT FFT + i32 Charge-Spread Round-Trip
    // -------------------------------------------------------------------------
    gates.push(run_gate5_stockham_fft(&device, &queue));

    let overall_passed = gates.iter().all(|g| g.passed);
    AdapterSmokeReport {
        adapter: summary,
        target_role: class.role_label().to_string(),
        overall_passed,
        gates,
    }
}

// =============================================================================
// Gate 2 Implementation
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
    // SAFETY: PairRecord is #[repr(C)] of eight 32-bit primitives (32 bytes, zero padding holes).
    unsafe { std::slice::from_raw_parts(pairs.as_ptr() as *const u8, std::mem::size_of_val(pairs)) }
}

fn run_accum_pipeline(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wgsl: &str,
    label: &str,
    params_buf: &wgpu::Buffer,
    pairs_buf: &wgpu::Buffer,
    num_pairs: u32,
    num_slots: usize,
) -> Vec<i64> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let out_size = (num_slots * std::mem::size_of::<i64>()) as u64;
    let zero_init = vec![0u8; out_size as usize];
    let accum_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("accum-buffer"),
        contents: &zero_init,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pairs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: accum_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(num_pairs.div_ceil(256), 1, 1);
    }
    queue.submit(Some(encoder.finish()));

    let bytes = read_buffer_bytes(device, queue, &accum_buf, out_size);
    bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn run_gate2_fixed_point(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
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
        // Log-uniform magnitudes spanning 1e-5 to 1e4 kJ/(mol*nm) with heavy sign cancellation,
        // plus systematic per-atom bias so net forces & total energy remain well-conditioned.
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
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pair-params"),
        contents: bytemuck::cast_slice(&params_words),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let pairs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pair-records"),
        contents: pairs_as_bytes(&pairs),
        usage: wgpu::BufferUsages::STORAGE,
    });

    // 1. Always run SplitU32CarryAtomic (supported on Vulkan + Metal + Lavapipe)
    let split_wgsl = shaders::compose_split_u32_accum_wgsl();
    let split_out = run_accum_pipeline(
        device,
        queue,
        &split_wgsl,
        "gate2-split-u32",
        &params_buf,
        &pairs_buf,
        NUM_PAIRS,
        num_slots,
    );

    let split_max_ulp = split_out
        .iter()
        .zip(&ref_fixed)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);

    // 2. Run NativeU64Atomic whenever SHADER_INT64 + SHADER_INT64_ATOMIC_ALL_OPS are available
    let require_native_u64 = matches!(
        class,
        AdapterClass::NvidiaVulkan | AdapterClass::IntelVulkan | AdapterClass::OtherHardwareVulkan
    );
    let can_run_native_u64 = summary.shader_int64 && summary.shader_int64_atomic_all_ops;

    let (native_status, native_max_ulp, cross_path_ulp, native_ok) = if can_run_native_u64 {
        let native_wgsl = shaders::compose_native_u64_accum_wgsl();
        let native_out = run_accum_pipeline(
            device,
            queue,
            &native_wgsl,
            "gate2-native-u64",
            &params_buf,
            &pairs_buf,
            NUM_PAIRS,
            num_slots,
        );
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

    // Relative L2 force error & relative energy error vs host IEEE-754 f64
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

    GateResult {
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
    }
}

// =============================================================================
// Gate 3 Implementation (`DF64` + Split-Coordinate + Analytic `SETTLE`)
// =============================================================================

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
    _pad0: u32,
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

fn run_gate3_df64_settle(device: &wgpu::Device, queue: &wgpu::Queue, class: AdapterClass) -> GateResult {
    let t0 = Instant::now();
    const NUM_MOLS: usize = 32;
    const NUM_DISPATCHES: usize = 20;
    const STEPS_PER_DISPATCH: u32 = 50;
    const TOTAL_STEPS: usize = NUM_DISPATCHES * (STEPS_PER_DISPATCH as usize); // 1,000 steps

    let geom = SettleHostGeometry::tip3p();
    let dt = 0.001_f64; // 1 fs
    let k_spring = 1_200.0_f64; // stiff harmonic tether kJ/(mol*nm^2)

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
        // 50 nm coordinate offset in all 3 axes to break naive f32 subtraction!
        let center = Vec3F64::new(
            50.0 + 0.25 * (phase.cos()),
            -50.0 + 0.25 * (phase.sin()),
            50.0 + 0.15 * ((1.7 * phase).cos()),
        );
        // Initial exact rigid water geometry rotated by `phase`
        let ca = phase.cos();
        let sa = phase.sin();
        let rot = |x: f64, y: f64, z: f64| -> Vec3F64 {
            Vec3F64::new(center.x + ca * x - sa * y, center.y + sa * x + ca * y, center.z + z)
        };
        let p_o = rot(0.0, geom.ra, 0.0);
        let p_h1 = rot(-geom.rc, -geom.rb, 0.0);
        let p_h2 = rot(geom.rc, -geom.rb, 0.0);

        // Displaced harmonic anchors (~0.03 nm oscillation amplitude at 50 nm offset; in naive f32
        // at 50 nm where ulp=3.8e-6 nm, displacement error is ~1e-3, whereas 48-bit DF64 achieves <1e-11!)
        let a_o = p_o.add(Vec3F64::new(0.0285, -0.0212, 0.0241));
        let a_h1 = p_h1.add(Vec3F64::new(-0.0314, 0.0292, -0.0198));
        let a_h2 = p_h2.add(Vec3F64::new(0.0227, -0.0259, 0.0303));

        // Initial velocities projected onto rigid manifold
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
            // Quantize host initial state to exact 48-bit DF64 inputs so both host f64 and GPU DF64 start from identical bits
            pos_ref[idx] = Vec3F64::new(df64_to_f64(px[0], px[1]), df64_to_f64(py[0], py[1]), df64_to_f64(pz[0], pz[1]));

            let ax = f64_to_df64(mol_a[k].x);
            let ay = f64_to_df64(mol_a[k].y);
            let az = f64_to_df64(mol_a[k].z);
            anchor_hi[idx] = [ax[0], ay[0], az[0], 0.0];
            anchor_lo[idx] = [ax[1], ay[1], az[1], 0.0];
            anchors[idx] = Vec3F64::new(df64_to_f64(ax[0], ax[1]), df64_to_f64(ay[0], ay[1]), df64_to_f64(az[0], az[1]));

            let vx = f64_to_df64(proj_v[k].x);
            let vy = f64_to_df64(proj_v[k].y);
            let vz = f64_to_df64(proj_v[k].z);
            vel_init[idx * 2] = [vx[0], vx[1], vy[0], vy[1]];
            vel_init[idx * 2 + 1] = [vz[0], vz[1], 0.0, 0.0];
            vel_ref[idx] = Vec3F64::new(df64_to_f64(vx[0], vx[1]), df64_to_f64(vy[0], vy[1]), df64_to_f64(vz[0], vz[1]));
        }
    }

    // Quantize uniform constants to their DF64 representation so we strictly measure 1,000-step
    // DF64 arithmetic & FMA fidelity rather than parameter conversion truncation.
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

    // Run 1,000 steps of pure-Rust IEEE-754 f64 reference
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
        _pad0: 0,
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
        std::slice::from_raw_parts(&uniforms as *const SettleUniforms as *const u8, std::mem::size_of::<SettleUniforms>())
    };
    let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("settle-uniforms"),
        contents: uniform_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let posq_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("posq"),
        contents: bytemuck::cast_slice(&posq_init),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let posq_corr_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("posq-corr"),
        contents: bytemuck::cast_slice(&posq_corr_init),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vel-df64"),
        contents: bytemuck::cast_slice(&vel_init),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let ahi_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor-hi"),
        contents: bytemuck::cast_slice(&anchor_hi),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let alo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("anchor-lo"),
        contents: bytemuck::cast_slice(&anchor_lo),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let use_dekker_no_fma = class == AdapterClass::SoftwareVulkan;
    let two_prod_mode = if use_dekker_no_fma { "dekker-split-4097" } else { "hardware-fma" };
    let wgsl = shaders::compose_df64_settle_oscillator_wgsl(use_dekker_no_fma);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gate3-df64-settle"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gate3-df64-settle"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gate3-bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: posq_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: posq_corr_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: vel_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: ahi_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: alo_buf.as_entire_binding() },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gate3-encoder"),
    });
    for _ in 0..NUM_DISPATCHES {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gate3-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups((NUM_MOLS as u32).div_ceil(32), 1, 1);
    }
    queue.submit(Some(encoder.finish()));

    let byte_len = (num_atoms * std::mem::size_of::<[f32; 4]>()) as u64;
    let hi_bytes = read_buffer_bytes(device, queue, &posq_buf, byte_len);
    let lo_bytes = read_buffer_bytes(device, queue, &posq_corr_buf, byte_len);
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
    let passed = abs_rms_err_nm < 1.0e-11 && coord_rel_err < 1.0e-11 && max_constraint_rel_err < 1.0e-11;

    GateResult {
        id: 3,
        name: "DF64 + Split-Coordinate FMA Contraction Guard".to_string(),
        passed,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        summary: format!(
            "steps={TOTAL_STEPS} @ 50nm ({two_prod_mode}), coord_rel_err={coord_rel_err:.3e}, abs_rms_nm={abs_rms_err_nm:.3e}, settle_rel_err={max_constraint_rel_err:.3e}"
        ),
        metrics: vec![
            ("steps".to_string(), TOTAL_STEPS.to_string()),
            ("molecules".to_string(), NUM_MOLS.to_string()),
            ("offset_nm".to_string(), "50.0".to_string()),
            ("two_prod_mode".to_string(), two_prod_mode.to_string()),
            ("coordinate_rel_err_vs_f64".to_string(), format!("{coord_rel_err:.3e}")),
            ("abs_rms_err_nm_vs_f64".to_string(), format!("{abs_rms_err_nm:.3e}")),
            ("sub_angstrom_disp_rel_err_vs_f64".to_string(), format!("{disp_rel_err:.3e}")),
            ("max_settle_constraint_rel_err".to_string(), format!("{max_constraint_rel_err:.3e}")),
        ],
    }
}

// =============================================================================
// Gate 4 Implementation (Subgroup Reduction & Shuffle Probe)
// =============================================================================

fn run_gate4_subgroup_probe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    class: AdapterClass,
    summary: &DiscoveredAdapterSummary,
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
        // Exact dyadic f32 in [-64, +64] with denominator 128 so 256-element sum has zero rounding order dependence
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

    let buf_in_u32 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g4-in-u32"),
        contents: bytemuck::cast_slice(&in_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_in_f32 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g4-in-f32"),
        contents: bytemuck::cast_slice(&in_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let out_bytes = (NUM_WGS * 4) as u64;
    let make_out_buf = |label: &str, bytes: u64| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };

    // Always run shared-memory reference reduction
    let buf_wg_u32 = make_out_buf("g4-wg-u32", out_bytes);
    let buf_wg_f32 = make_out_buf("g4-wg-f32", out_bytes);
    let wg_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("g4-workgroup"),
        source: wgpu::ShaderSource::Wgsl(shaders::compose_workgroup_reduction_wgsl().into()),
    });
    let wg_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("g4-workgroup"),
        layout: None,
        module: &wg_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let wg_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("g4-wg-bg"),
        layout: &wg_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_in_u32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_in_f32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_wg_u32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_wg_f32.as_entire_binding() },
        ],
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4-wg-enc") });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g4-wg-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&wg_pipe);
        cpass.set_bind_group(0, &wg_bg, &[]);
        cpass.dispatch_workgroups(NUM_WGS as u32, 1, 1);
    }
    queue.submit(Some(enc.finish()));

    let wg_u32_raw = read_buffer_bytes(device, queue, &buf_wg_u32, out_bytes);
    let wg_f32_raw = read_buffer_bytes(device, queue, &buf_wg_f32, out_bytes);
    let wg_u32: &[u32] = bytemuck::cast_slice(&wg_u32_raw);
    let wg_f32: &[f32] = bytemuck::cast_slice(&wg_f32_raw);
    let wg_matches_cpu = wg_u32 == cpu_wg_u32.as_slice() && wg_f32 == cpu_wg_f32.as_slice();

    if !summary.subgroup {
        let passed = class == AdapterClass::SoftwareVulkan && wg_matches_cpu;
        return GateResult {
            id: 4,
            name: "Subgroup Reduction & Shuffle Probe".to_string(),
            passed,
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            summary: format!("SUBGROUP unavailable; workgroup shared-memory fallback matches CPU={wg_matches_cpu}"),
            metrics: vec![
                ("runtime_subgroup_size".to_string(), "0 (fallback)".to_string()),
                ("workgroup_fallback_exact".to_string(), wg_matches_cpu.to_string()),
            ],
        };
    }

    let buf_sg_add_u32 = make_out_buf("g4-sg-add-u32", out_bytes);
    let buf_sg_xor_u32 = make_out_buf("g4-sg-xor-u32", out_bytes);
    let buf_sg_xor_f32 = make_out_buf("g4-sg-xor-f32", out_bytes);
    let buf_meta = make_out_buf("g4-meta", 16);

    let sg_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("g4-subgroup"),
        source: wgpu::ShaderSource::Wgsl(shaders::compose_subgroup_probe_wgsl().into()),
    });
    let sg_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("g4-subgroup"),
        layout: None,
        module: &sg_shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let sg_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("g4-sg-bg"),
        layout: &sg_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_in_u32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_in_f32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_sg_add_u32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_sg_xor_u32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_sg_xor_f32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_meta.as_entire_binding() },
        ],
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g4-sg-enc") });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g4-sg-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&sg_pipe);
        cpass.set_bind_group(0, &sg_bg, &[]);
        cpass.dispatch_workgroups(NUM_WGS as u32, 1, 1);
    }
    queue.submit(Some(enc.finish()));

    let add_u32_raw = read_buffer_bytes(device, queue, &buf_sg_add_u32, out_bytes);
    let xor_u32_raw = read_buffer_bytes(device, queue, &buf_sg_xor_u32, out_bytes);
    let xor_f32_raw = read_buffer_bytes(device, queue, &buf_sg_xor_f32, out_bytes);
    let meta_raw = read_buffer_bytes(device, queue, &buf_meta, 16);

    let sg_add_u32: &[u32] = bytemuck::cast_slice(&add_u32_raw);
    let sg_xor_u32: &[u32] = bytemuck::cast_slice(&xor_u32_raw);
    let sg_xor_f32: &[f32] = bytemuck::cast_slice(&xor_f32_raw);
    let meta: &[u32] = bytemuck::cast_slice(&meta_raw);

    let runtime_sg_size = meta[0];
    let num_subgroups = meta[1];

    let exact_add_u32 = sg_add_u32 == wg_u32;
    let exact_xor_u32 = sg_xor_u32 == wg_u32;
    let exact_xor_f32 = sg_xor_f32 == wg_f32;
    let valid_sg_size = runtime_sg_size.is_power_of_two() && (4..=64).contains(&runtime_sg_size);
    let passed = wg_matches_cpu && exact_add_u32 && exact_xor_u32 && exact_xor_f32 && valid_sg_size;

    GateResult {
        id: 4,
        name: "Subgroup Reduction & Shuffle Probe".to_string(),
        passed,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        summary: format!(
            "runtime_subgroup_size={runtime_sg_size} ({num_subgroups} sgs/wg), subgroupAdd_exact={exact_add_u32}, subgroupShuffleXor_exact={}",
            exact_xor_u32 && exact_xor_f32
        ),
        metrics: vec![
            ("runtime_subgroup_size".to_string(), runtime_sg_size.to_string()),
            ("subgroups_per_256_workgroup".to_string(), num_subgroups.to_string()),
            ("subgroupAdd_u32_exact_match".to_string(), exact_add_u32.to_string()),
            ("subgroupShuffleXor_u32_exact_match".to_string(), exact_xor_u32.to_string()),
            ("subgroupShuffleXor_f32_exact_match".to_string(), exact_xor_f32.to_string()),
            ("workgroup_vs_cpu_exact_match".to_string(), wg_matches_cpu.to_string()),
        ],
    }
}

// =============================================================================
// Gate 5 Implementation (3D Stockham LUT FFT + `i32` Charge-Spread Round-Trip)
// =============================================================================

#[derive(Debug, Clone)]
pub struct StockhamAxisPlan {
    pub length: u32,
    pub stages: Vec<[u32; 4]>, // [radix, l_sub, q_rem, lut_offset]
    pub twiddle_lut: Vec<[f32; 2]>,
}

pub fn factorize_smooth_23457(mut n: u32) -> Vec<u32> {
    let mut radices = Vec::new();
    // Prefer radix 4 over pairs of 2 to exercise radix-4 butterflies cleanly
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

fn run_gate5_stockham_fft(device: &wgpu::Device, queue: &wgpu::Queue) -> GateResult {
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
        // Neutralized water/ion-like partial charges in [-0.85, +0.85] e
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

    let buf_spread_u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-spread-u"),
        contents: spread_u_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let buf_posq = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-posq"),
        contents: bytemuck::cast_slice(&charges_posq),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_grid_i32 = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-grid-i32"),
        contents: &vec![0u8; total_voxels * 4],
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let buf_real = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("g5-real-f32"),
        size: (total_voxels * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_complex = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("g5-complex"),
        size: (total_complex * 8) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let spread_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("g5-spread-shader"),
        source: wgpu::ShaderSource::Wgsl(shaders::compose_pme_charge_spread_wgsl().into()),
    });
    // Explicit shared bind group layout so both entry points bind all 4 buffers cleanly
    let spread_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("g5-spread-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let spread_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("g5-spread-pl"),
        bind_group_layouts: &[Some(&spread_bgl)],
        immediate_size: 0,
    });
    let pipe_spread = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("g5-spread"),
        layout: Some(&spread_pl),
        module: &spread_shader,
        entry_point: Some("spread_charges"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let pipe_conv = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("g5-convert"),
        layout: Some(&spread_pl),
        module: &spread_shader,
        entry_point: Some("convert_i32_to_f32"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bg_spread = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("g5-spread-bg"),
        layout: &spread_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_spread_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_posq.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_grid_i32.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_real.as_entire_binding() },
        ],
    });

    // Build Stockham plans & host-precomputed f64->f32 twiddle LUTs for Z (18), Y (40), X (42)
    let plan_z = build_stockham_axis_plan(MZ);
    let plan_y = build_stockham_axis_plan(NY);
    let plan_x = build_stockham_axis_plan(NX);
    let r2c_lut = build_r2c_lut(MZ);

    let buf_r2c_lut = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-r2c-lut"),
        contents: bytemuck::cast_slice(&r2c_lut),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_lut_z = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-lut-z"),
        contents: bytemuck::cast_slice(&plan_z.twiddle_lut),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_lut_y = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-lut-y"),
        contents: bytemuck::cast_slice(&plan_y.twiddle_lut),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_lut_x = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-lut-x"),
        contents: bytemuck::cast_slice(&plan_x.twiddle_lut),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let fft_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("g5-fft-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let fft_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("g5-fft-pl"),
        bind_group_layouts: &[Some(&fft_bgl)],
        immediate_size: 0,
    });
    let fft_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("g5-fft-shader"),
        source: wgpu::ShaderSource::Wgsl(shaders::compose_stockham_fft_wgsl().into()),
    });
    let pipe_r2c = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("g5-r2c"),
        layout: Some(&fft_pl),
        module: &fft_shader,
        entry_point: Some("fft_r2c_z"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let pipe_c2c = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("g5-c2c"),
        layout: Some(&fft_pl),
        module: &fft_shader,
        entry_point: Some("fft_c2c_pencil"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let pipe_c2r = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("g5-c2r"),
        layout: Some(&fft_pl),
        module: &fft_shader,
        entry_point: Some("fft_c2r_z"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let pencils_z = NX * NY; // 1,680
    let pencils_y = NX * ZC; // 798
    let pencils_x = NY * ZC; // 760
    let norm_scale = (1.0 / ((NX as f64) * (NY as f64) * (MZ as f64))) as f32;

    let make_fft_bg = |label: &str, u: FftAxisUniforms, lut: &wgpu::Buffer| -> wgpu::BindGroup {
        let u_bytes = unsafe {
            std::slice::from_raw_parts(&u as *const FftAxisUniforms as *const u8, std::mem::size_of::<FftAxisUniforms>())
        };
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: u_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &fft_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_r2c_lut.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: buf_real.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: buf_complex.as_entire_binding() },
            ],
        })
    };

    let bg_r2c_z = make_fft_bg("r2c-z", make_fft_uniforms(&plan_z, pencils_z, -1, NX, NY, ZC, 2, 1.0), &buf_lut_z);
    let bg_fwd_y = make_fft_bg("fwd-y", make_fft_uniforms(&plan_y, pencils_y, -1, NX, NY, ZC, 1, 1.0), &buf_lut_y);
    let bg_fwd_x = make_fft_bg("fwd-x", make_fft_uniforms(&plan_x, pencils_x, -1, NX, NY, ZC, 0, 1.0), &buf_lut_x);
    let bg_inv_x = make_fft_bg("inv-x", make_fft_uniforms(&plan_x, pencils_x, 1, NX, NY, ZC, 0, 1.0), &buf_lut_x);
    let bg_inv_y = make_fft_bg("inv-y", make_fft_uniforms(&plan_y, pencils_y, 1, NX, NY, ZC, 1, 1.0), &buf_lut_y);
    let bg_c2r_z = make_fft_bg("c2r-z", make_fft_uniforms(&plan_z, pencils_z, 1, NX, NY, ZC, 2, norm_scale), &buf_lut_z);

    // Also dispatch shuffled-atom i32 charge spread into a second buffer to assert 0-ULP
    // order-independent determinism on the GPU, and snapshot the GPU's pre-FFT f32 grid
    // so pure FFT round-trip error is measured alongside end-to-end host comparison.
    let mut charges_shuffled = charges_posq.clone();
    charges_shuffled.reverse();
    let buf_posq_shuffled = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-posq-shuffled"),
        contents: bytemuck::cast_slice(&charges_shuffled),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_grid_i32_shuffled = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("g5-grid-i32-shuffled"),
        contents: &vec![0u8; total_voxels * 4],
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let buf_real_pre_fft = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("g5-real-pre-fft"),
        size: (total_voxels * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let bg_spread_shuffled = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("g5-spread-shuffled-bg"),
        layout: &spread_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_spread_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_posq_shuffled.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_grid_i32_shuffled.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_real_pre_fft.as_entire_binding() },
        ],
    });

    // Execute full device-resident PME pipeline in ONE command submission (zero PCIe transfers mid-pipeline!)
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("g5-pme-enc") });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g5-pme-spread-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipe_spread);
        cpass.set_bind_group(0, &bg_spread, &[]);
        cpass.dispatch_workgroups(NUM_CHARGES.div_ceil(128), 1, 1);

        cpass.set_pipeline(&pipe_spread);
        cpass.set_bind_group(0, &bg_spread_shuffled, &[]);
        cpass.dispatch_workgroups(NUM_CHARGES.div_ceil(128), 1, 1);

        cpass.set_pipeline(&pipe_conv);
        cpass.set_bind_group(0, &bg_spread, &[]);
        cpass.dispatch_workgroups((total_voxels as u32).div_ceil(256), 1, 1);
    }
    enc.copy_buffer_to_buffer(&buf_real, 0, &buf_real_pre_fft, 0, (total_voxels * 4) as u64);
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g5-pme-fwd-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipe_r2c);
        cpass.set_bind_group(0, &bg_r2c_z, &[]);
        cpass.dispatch_workgroups(pencils_z, 1, 1);

        cpass.set_pipeline(&pipe_c2c);
        cpass.set_bind_group(0, &bg_fwd_y, &[]);
        cpass.dispatch_workgroups(pencils_y, 1, 1);

        cpass.set_pipeline(&pipe_c2c);
        cpass.set_bind_group(0, &bg_fwd_x, &[]);
        cpass.dispatch_workgroups(pencils_x, 1, 1);
    }
    let dc_staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("g5-dc-sample"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&buf_complex, 0, &dc_staging, 0, 16);
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g5-pme-inv-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipe_c2c);
        cpass.set_bind_group(0, &bg_inv_x, &[]);
        cpass.dispatch_workgroups(pencils_x, 1, 1);

        cpass.set_pipeline(&pipe_c2c);
        cpass.set_bind_group(0, &bg_inv_y, &[]);
        cpass.dispatch_workgroups(pencils_y, 1, 1);

        cpass.set_pipeline(&pipe_c2r);
        cpass.set_bind_group(0, &bg_c2r_z, &[]);
        cpass.dispatch_workgroups(pencils_z, 1, 1);
    }
    queue.submit(Some(enc.finish()));

    let i32_bytes = read_buffer_bytes(device, queue, &buf_grid_i32, (total_voxels * 4) as u64);
    let i32_shuf_bytes = read_buffer_bytes(device, queue, &buf_grid_i32_shuffled, (total_voxels * 4) as u64);
    let pre_bytes = read_buffer_bytes(device, queue, &buf_real_pre_fft, (total_voxels * 4) as u64);
    let out_bytes = read_buffer_bytes(device, queue, &buf_real, (total_voxels * 4) as u64);
    let dc_bytes = read_buffer_bytes(device, queue, &dc_staging, 16);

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

    // Non-triviality guard: verify forward R2C DC mode X(0,0,0) matches sum of input grid!
    let expected_dc: f64 = gpu_pre.iter().map(|&v| v as f64).sum();
    let dc_err = ((dc_modes[0][0] as f64) - expected_dc).abs() + (dc_modes[0][1] as f64).abs();

    let passed = determinism_ulp == 0 && max_fft_norm_err < 5.0e-6 && max_e2e_norm_err < 5.0e-6 && dc_err < 1.0e-2;

    GateResult {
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
            ("charge_spread_i32_shuffled_ulp".to_string(), determinism_ulp.to_string()),
            ("fft_only_max_normalized_roundtrip_err".to_string(), format!("{max_fft_norm_err:.3e}")),
            ("end_to_end_vs_host_normalized_err".to_string(), format!("{max_e2e_norm_err:.3e}")),
            ("forward_dc_abs_err".to_string(), format!("{dc_err:.3e}")),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_and_codegen_wgsl(name: &str, wgsl: &str, caps: naga::valid::Capabilities, test_msl: bool) {
        let module = naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("{name}: WGSL parse failed:\n{}", e.emit_to_string(wgsl)));
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: Naga validation failed: {e:?}"));

        // Compile to Vulkan SPIR-V 1.3 (exercising the exact codegen path used on NVIDIA & Intel Vulkan!)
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
        let u64_atomic_caps =
            naga::valid::Capabilities::SHADER_INT64 | naga::valid::Capabilities::SHADER_INT64_ATOMIC_ALL_OPS;
        let subgroup_caps = naga::valid::Capabilities::SUBGROUP;

        validate_and_codegen_wgsl("gate2_split_u32", &shaders::compose_split_u32_accum_wgsl(), base_caps, true);
        validate_and_codegen_wgsl(
            "gate2_native_u64",
            &shaders::compose_native_u64_accum_wgsl(),
            u64_atomic_caps,
            false, // Metal intentionally uses SplitU32CarryAtomic (no u64 atomic add in wgpu Metal)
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

        // At 50.0 nm offset, 1 ULP of IEEE-754 f64 is 2^-47 ~= 7.1e-15 nm
        assert!((r1[1].sub(r1[0]).norm() - g.r_oh).abs() < 2.0e-14);
        assert!((r1[2].sub(r1[0]).norm() - g.r_oh).abs() < 2.0e-14);
        assert!((r1[2].sub(r1[1]).norm() - g.r_hh).abs() < 2.0e-14);

        // Verify COM conservation
        let com_t = rt[0]
            .scale(g.m_o)
            .add(rt[1].add(rt[2]).scale(g.m_h))
            .scale(1.0 / (g.m_o + 2.0 * g.m_h));
        let com_1 = r1[0]
            .scale(g.m_o)
            .add(r1[1].add(r1[2]).scale(g.m_h))
            .scale(1.0 / (g.m_o + 2.0 * g.m_h));
        assert!(com_1.sub(com_t).norm() < 1.0e-13);

        // Verify zero constraint torque around r0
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
