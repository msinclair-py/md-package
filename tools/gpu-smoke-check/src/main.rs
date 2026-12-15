//! Standalone zero-Python `wgpu` compute & precision smoke-check binary (`gpu-smoke-check`).
//!
//! Verifies all 5 Stage 1 hardware and numerical gates across Apple Silicon Metal,
//! Linux `lavapipe` software Vulkan (when present), NVIDIA Vulkan GPUs, and Intel Vulkan GPUs.

mod gates;
mod report;
mod shaders;

use std::path::PathBuf;
use std::process::ExitCode;

use gates::{AdapterClass, evaluate_adapter, summarize_adapter};
use report::FullSmokeReport;

#[derive(Debug, Default)]
struct CliOptions {
    backend: Option<String>,
    adapter_filter: Option<String>,
    json_out: Option<PathBuf>,
    md_out: Option<PathBuf>,
    skip_software: bool,
    json_stdout: bool,
}

fn print_help() {
    println!(
        "gpu-smoke-check — Stage 1 cross-vendor wgpu compute & precision verification\n\n\
        USAGE:\n\
        \x20 gpu-smoke-check [OPTIONS]\n\n\
        OPTIONS:\n\
        \x20 --backend <auto|vulkan|metal>   Restrict wgpu backend enumeration (default: auto)\n\
        \x20 --adapter <SUBSTRING>           Case-insensitive substring filter on adapter name\n\
        \x20 --json-out <PATH>               Write full JSON report to PATH\n\
        \x20 --md-out <PATH>                 Write Markdown summary report to PATH\n\
        \x20 --json                          Also print full JSON report to stdout after Markdown\n\
        \x20 --no-software                   Skip secondary lavapipe/llvmpipe software Vulkan run\n\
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

    let backends = match opts.backend.as_deref().unwrap_or("auto") {
        "vulkan" => wgpu::Backends::VULKAN,
        "metal" => wgpu::Backends::METAL,
        "auto" => wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        other => {
            eprintln!("error: unsupported --backend '{other}' (expected auto, vulkan, or metal)");
            return ExitCode::from(2);
        }
    };

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let mut adapters = pollster::block_on(instance.enumerate_adapters(backends));
    adapters.sort_by_key(adapter_rank);

    let discovered_adapters: Vec<_> = adapters.iter().map(summarize_adapter).collect();

    let filtered: Vec<&wgpu::Adapter> = adapters
        .iter()
        .filter(|a| {
            if let Some(ref f) = opts.adapter_filter {
                let needle = f.to_lowercase();
                let info = a.get_info();
                info.name.to_lowercase().contains(&needle) || info.driver.to_lowercase().contains(&needle)
            } else {
                true
            }
        })
        .collect();

    if filtered.is_empty() {
        eprintln!(
            "error: no matching wgpu adapters discovered (total discovered={})",
            discovered_adapters.len()
        );
        for d in &discovered_adapters {
            eprintln!("  - {} ({}, {})", d.name, d.backend, d.device_type);
        }
        return ExitCode::from(1);
    }

    let mut targets: Vec<&wgpu::Adapter> = Vec::new();
    // Primary hardware GPU (or first matching adapter if only software Vulkan is available)
    targets.push(filtered[0]);

    // If a Linux software Vulkan (`lavapipe` / `llvmpipe`) adapter was also discovered alongside
    // a hardware GPU and `--no-software` wasn't passed, evaluate it in the same batched run!
    if !opts.skip_software && opts.adapter_filter.is_none() {
        let primary_class = AdapterClass::classify(&filtered[0].get_info());
        if primary_class != AdapterClass::SoftwareVulkan
            && let Some(sw) = filtered
                .iter()
                .copied()
                .find(|a| AdapterClass::classify(&a.get_info()) == AdapterClass::SoftwareVulkan)
        {
            targets.push(sw);
        }
    }

    let evaluated_adapters: Vec<_> = targets.into_iter().map(evaluate_adapter).collect();
    let all_passed = !evaluated_adapters.is_empty() && evaluated_adapters.iter().all(|r| r.overall_passed);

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
