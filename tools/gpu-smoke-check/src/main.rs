//! Standalone zero-Python cross-vendor GPU compute & precision smoke-check binary (`gpu-smoke-check`).
//!
//! Verifies all 5 Stage 1 hardware and numerical gates across:
//! - Intel Level Zero (`libze_loader.so.1` + `naga::Module` -> `ZE_MODULE_FORMAT_IL_SPIRV` on Intel `Xe-HPC` / Arc)
//! - `wgpu 31.0.1` (`Metal` on Apple Silicon, `Vulkan` on NVIDIA Volta+ & Vulkan GPUs, `lavapipe` CI)
//! - Headless CI `PoCL` (`libOpenCL.so.1` `clCreateProgramWithIL` + `spirv-val`)

mod gates;
mod kernel_spirv;
mod level_zero;
mod opencl_il;
mod report;
mod shaders;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use gates::{
    AdapterClass, evaluate_level_zero_tile, evaluate_opencl_il_device, evaluate_wgpu_adapter,
    summarize_wgpu_adapter,
};
use level_zero::LevelZeroRuntime;
use opencl_il::OpenClIlRuntime;
use report::{AdapterSmokeReport, DiscoveredAdapterSummary, FullSmokeReport};

#[derive(Debug, Default)]
struct CliOptions {
    backend: Option<String>,
    adapter_filter: Option<String>,
    device_index: Option<usize>,
    json_out: Option<PathBuf>,
    md_out: Option<PathBuf>,
    skip_software: bool,
    json_stdout: bool,
    probe_ze_affinity: bool,
    dump_spirv_dir: Option<PathBuf>,
}

fn print_help() {
    println!(
        "gpu-smoke-check — Stage 1 cross-vendor Level Zero + wgpu + PoCL SPIR-V verification\n\n\
        USAGE:\n\
        \x20 gpu-smoke-check [OPTIONS]\n\n\
        OPTIONS:\n\
        \x20 --backend <auto|level-zero|opencl|vulkan|metal>\n\
        \x20                                 Select compute backend (default: auto — prefers Level Zero for Intel GPUs,\n\
        \x20                                 hardware wgpu Metal/Vulkan for Apple/NVIDIA, never silently falling back to CPU)\n\
        \x20 --device-index <N>              Explicit 0-based GPU / Ponte Vecchio tile index (default: 0)\n\
        \x20 --adapter <SUBSTRING>           Case-insensitive substring filter on adapter/driver name\n\
        \x20 --json-out <PATH>               Write full JSON report to PATH\n\
        \x20 --md-out <PATH>                 Write Markdown summary report to PATH\n\
        \x20 --json                          Also print full JSON report to stdout after Markdown\n\
        \x20 --no-software                   Skip secondary lavapipe software Vulkan run\n\
        \x20 -h, --help                      Print this help message"
    );
}

fn parse_cli() -> Result<Option<CliOptions>, String> {
    let mut opts = CliOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--backend" => {
                opts.backend = Some(args.next().ok_or("--backend requires a value")?);
            }
            "--device-index" => {
                let raw = args.next().ok_or("--device-index requires an integer")?;
                opts.device_index = Some(
                    raw.parse::<usize>()
                        .map_err(|_| format!("invalid --device-index '{raw}'"))?,
                );
            }
            "--adapter" => {
                opts.adapter_filter = Some(args.next().ok_or("--adapter requires a value")?);
            }
            "--json-out" => {
                opts.json_out = Some(PathBuf::from(args.next().ok_or("--json-out requires a path")?));
            }
            "--md-out" => {
                opts.md_out = Some(PathBuf::from(args.next().ok_or("--md-out requires a path")?));
            }
            "--no-software" => {
                opts.skip_software = true;
            }
            "--json" => {
                opts.json_stdout = true;
            }
            "--probe-ze-affinity" => {
                opts.probe_ze_affinity = true;
            }
            "--dump-spirv" => {
                opts.dump_spirv_dir = Some(PathBuf::from(args.next().ok_or("--dump-spirv requires a directory")?));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(opts))
}

fn detect_hostname() -> String {
    if let Ok(h) = std::env::var("HOSTNAME")
        && !h.trim().is_empty()
    {
        return h;
    }
    std::process::Command::new("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown-host".to_string())
}

fn adapter_rank(adapter: &wgpu::Adapter) -> u32 {
    let info = adapter.get_info();
    let vendor_bonus = if info.vendor == 0x10de || info.vendor == 0x8086 {
        0
    } else {
        10
    };
    let type_score = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 100,
    };
    type_score * 20 + vendor_bonus
}

fn emit_linux_loader_diagnostics() {
    if std::env::consts::OS != "linux" {
        return;
    }
    let ze_ok = unsafe { libloading::Library::new("libze_loader.so.1") }.is_ok();
    let vk_ok = unsafe { libloading::Library::new("libvulkan.so.1") }.is_ok();
    let usr_icd = Path::new("/usr/share/vulkan/icd.d").exists();
    let etc_icd = Path::new("/etc/vulkan/icd.d").exists();
    let has_dri = std::fs::read_dir("/dev/dri")
        .ok()
        .map(|it| {
            it.flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with("renderD"))
        })
        .unwrap_or(false);
    let has_nvidia = Path::new("/dev/nvidia0").exists();

    eprintln!(
        "Linux GPU pre-flight diagnostics:\n\
        \x20 - libze_loader.so.1 loadable: {ze_ok}\n\
        \x20 - libvulkan.so.1 loadable:    {vk_ok}\n\
        \x20 - Vulkan ICD dirs present:    /usr/share/vulkan/icd.d={usr_icd}, /etc/vulkan/icd.d={etc_icd}\n\
        \x20 - Device nodes present:       /dev/dri/renderD*={has_dri}, /dev/nvidia0={has_nvidia}\n\
        \x20 Remediation: install Intel Level Zero (`level-zero` / `intel-level-zero-gpu`) for Intel GPUs,\n\
        \x20 or `libvulkan1` (or rootless `conda`/`mamba`/`pixi` `libvulkan-loader` + `LD_LIBRARY_PATH`) for Vulkan GPUs."
    );
}

fn matches_filter(summary: &DiscoveredAdapterSummary, filter: &Option<String>) -> bool {
    let Some(f) = filter else {
        return true;
    };
    let needle = f.to_lowercase();
    summary.name.to_lowercase().contains(&needle)
        || summary.driver.to_lowercase().contains(&needle)
        || summary.driver_info.to_lowercase().contains(&needle)
        || summary.backend.to_lowercase().contains(&needle)
}

fn main() -> ExitCode {
    let opts = match parse_cli() {
        Ok(Some(o)) => o,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            print_help();
            return ExitCode::from(2);
        }
    };

    if let Some(ref dump_dir) = opts.dump_spirv_dir {
        if let Err(e) = kernel_spirv::dump_all_smoke_modules_to_dir(dump_dir) {
            eprintln!("error dumping SPIR-V modules: {e}");
            return ExitCode::from(1);
        }
        println!("Dumped all 12 Kernel SPIR-V modules to {}", dump_dir.display());
        return ExitCode::SUCCESS;
    }

    // Fast internal child-process probe for Gate 1's `ZE_AFFINITY_MASK` single-tile verification.
    if opts.probe_ze_affinity {
        match LevelZeroRuntime::discover() {
            Ok(rt) if !rt.tiles.is_empty() => {
                println!("visible_tiles={} uuid={}", rt.tiles.len(), rt.tiles[0].uuid_hex);
                return ExitCode::SUCCESS;
            }
            Ok(_) => {
                eprintln!("probe-ze-affinity: 0 tiles discovered");
                return ExitCode::from(1);
            }
            Err(e) => {
                eprintln!("probe-ze-affinity error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    let backend_choice = opts.backend.as_deref().unwrap_or("auto");
    let dev_idx = opts.device_index.unwrap_or(0);

    let mut discovered_adapters: Vec<DiscoveredAdapterSummary> = Vec::new();
    let mut evaluated_adapters: Vec<AdapterSmokeReport> = Vec::new();

    match backend_choice {
        "level-zero" | "ze" => {
            let rt = match LevelZeroRuntime::discover() {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("error initializing Level Zero: {e}");
                    emit_linux_loader_diagnostics();
                    return ExitCode::from(1);
                }
            };
            for t in &rt.tiles {
                discovered_adapters.push(t.summary.clone());
            }
            let matching_indices: Vec<usize> = rt
                .tiles
                .iter()
                .enumerate()
                .filter(|(_, t)| matches_filter(&t.summary, &opts.adapter_filter))
                .map(|(i, _)| i)
                .collect();
            if matching_indices.is_empty() {
                eprintln!(
                    "error: no matching Level Zero GPU tiles discovered (total discovered={})",
                    rt.tiles.len()
                );
                emit_linux_loader_diagnostics();
                return ExitCode::from(1);
            }
            let Some(&chosen_tile) = matching_indices.get(dev_idx) else {
                eprintln!(
                    "error: --device-index {dev_idx} out of range (matching Level Zero tiles={})",
                    matching_indices.len()
                );
                return ExitCode::from(1);
            };
            evaluated_adapters.push(evaluate_level_zero_tile(&rt, chosen_tile));
        }
        "opencl" | "pocl" | "opencl-il" => {
            let rt = match OpenClIlRuntime::discover() {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("error initializing OpenCL SPIR-V IL runtime: {e}");
                    return ExitCode::from(1);
                }
            };
            for d in &rt.devices {
                discovered_adapters.push(d.summary.clone());
            }
            let matching_indices: Vec<usize> = rt
                .devices
                .iter()
                .enumerate()
                .filter(|(_, d)| matches_filter(&d.summary, &opts.adapter_filter))
                .map(|(i, _)| i)
                .collect();
            if matching_indices.is_empty() {
                eprintln!(
                    "error: no matching OpenCL SPIR-V IL devices discovered (total discovered={})",
                    rt.devices.len()
                );
                return ExitCode::from(1);
            }
            let Some(&chosen_dev) = matching_indices.get(dev_idx) else {
                eprintln!(
                    "error: --device-index {dev_idx} out of range (matching OpenCL IL devices={})",
                    matching_indices.len()
                );
                return ExitCode::from(1);
            };
            evaluated_adapters.push(evaluate_opencl_il_device(&rt, chosen_dev));
        }
        "auto" | "vulkan" | "metal" | "wgpu" => {
            // ADR-0002 auto-selection: prefer direct Intel Level Zero for Intel GPUs (`0x8086`)
            // when `--backend auto` is active and `libze_loader.so.1` exposes Intel GPUs.
            let mut ran_level_zero = false;
            if backend_choice == "auto"
                && let Ok(ze_rt) = LevelZeroRuntime::discover()
                && !ze_rt.tiles.is_empty()
            {
                for t in &ze_rt.tiles {
                    discovered_adapters.push(t.summary.clone());
                }
                let intel_indices: Vec<usize> = ze_rt
                    .tiles
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        t.summary.vendor_id == 0x8086 && matches_filter(&t.summary, &opts.adapter_filter)
                    })
                    .map(|(i, _)| i)
                    .collect();
                if !intel_indices.is_empty() {
                    let Some(&chosen_tile) = intel_indices.get(dev_idx) else {
                        eprintln!(
                            "error: --device-index {dev_idx} out of range (Intel Level Zero tiles={})",
                            intel_indices.len()
                        );
                        return ExitCode::from(1);
                    };
                    evaluated_adapters.push(evaluate_level_zero_tile(&ze_rt, chosen_tile));
                    ran_level_zero = true;
                }
            }

            if !ran_level_zero {
                let backends = match backend_choice {
                    "vulkan" => wgpu::Backends::VULKAN,
                    "metal" => wgpu::Backends::METAL,
                    _ => wgpu::Backends::VULKAN | wgpu::Backends::METAL,
                };
                let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends,
                    ..wgpu::InstanceDescriptor::new_without_display_handle()
                });
                let mut adapters = pollster::block_on(instance.enumerate_adapters(backends));
                adapters.sort_by_key(adapter_rank);

                for a in &adapters {
                    discovered_adapters.push(summarize_wgpu_adapter(a));
                }

                let filtered: Vec<&wgpu::Adapter> = adapters
                    .iter()
                    .filter(|a| {
                        let s = summarize_wgpu_adapter(a);
                        // In `auto` mode without an explicit `--adapter` filter, never silently
                        // select a CPU software rasterizer (`lavapipe`) as the primary GPU!
                        let allow_cpu = backend_choice != "auto" || opts.adapter_filter.is_some();
                        let not_blocked_cpu = allow_cpu || a.get_info().device_type != wgpu::DeviceType::Cpu;
                        not_blocked_cpu && matches_filter(&s, &opts.adapter_filter)
                    })
                    .collect();

                if filtered.is_empty() {
                    eprintln!(
                        "error: no matching hardware GPU adapters discovered (total discovered={})",
                        discovered_adapters.len()
                    );
                    for d in &discovered_adapters {
                        eprintln!("  - {} ({}, {})", d.name, d.backend, d.device_type);
                    }
                    emit_linux_loader_diagnostics();
                    return ExitCode::from(1);
                }

                let Some(&primary) = filtered.get(dev_idx) else {
                    eprintln!(
                        "error: --device-index {dev_idx} out of range (matching wgpu adapters={})",
                        filtered.len()
                    );
                    return ExitCode::from(1);
                };

                let mut targets = vec![primary];
                if !opts.skip_software && opts.adapter_filter.is_none() && opts.device_index.is_none() {
                    let primary_class = AdapterClass::classify_wgpu(&primary.get_info());
                    if primary_class != AdapterClass::SoftwareVulkan
                        && let Some(sw) = adapters.iter().find(|a| {
                            AdapterClass::classify_wgpu(&a.get_info()) == AdapterClass::SoftwareVulkan
                        })
                    {
                        targets.push(sw);
                    }
                }

                for t in targets {
                    evaluated_adapters.push(evaluate_wgpu_adapter(t));
                }
            }
        }
        other => {
            eprintln!(
                "error: unsupported --backend '{other}' (expected auto, level-zero, opencl, vulkan, or metal)"
            );
            return ExitCode::from(2);
        }
    }

    let all_passed =
        !evaluated_adapters.is_empty() && evaluated_adapters.iter().all(|r| r.overall_passed);

    let report = FullSmokeReport {
        host_os: std::env::consts::OS.to_string(),
        host_arch: std::env::consts::ARCH.to_string(),
        hostname: detect_hostname(),
        wgpu_version: "31.0.1",
        discovered_adapters,
        evaluated_adapters,
        all_passed,
    };

    let md = report.to_markdown();
    let json = report.to_json();

    if let Some(ref path) = opts.md_out
        && let Err(e) = std::fs::write(path, &md)
    {
        eprintln!("error writing Markdown report to {}: {e}", path.display());
        return ExitCode::from(1);
    }
    if let Some(ref path) = opts.json_out
        && let Err(e) = std::fs::write(path, &json)
    {
        eprintln!("error writing JSON report to {}: {e}", path.display());
        return ExitCode::from(1);
    }

    print!("{md}");
    if opts.json_stdout {
        println!("```json\n{json}```");
    }

    if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
