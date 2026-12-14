# Survey of Rust GPU Compute Stacks Across NVIDIA, Intel, and macOS for Molecular Dynamics Kernels

## 1. Executive Summary

This report evaluates four cross-vendor Rust GPU compute stacks against primary specifications, compiler/driver source code, and hardware documentation for running molecular dynamics (MD) kernels—covering **Condensed-Phase Systems** (periodic short-range cutoffs + PME long-range electrostatics) and **Implicit Solvent** (Generalized Born + nonpolar surface area)—across **NVIDIA GPUs** (GeForce RTX & A100/H100/B200), **Intel GPUs** (Arc Alchemist/Battlemage, integrated Xe, & Data Center GPU Max), and **local macOS development** (Apple Silicon Metal & CPU TDD).

### High-Level Stack Verdict

| Evaluation Axis | 1. `cubecl` (`v0.11.4`) | 2. `wgpu` / `naga` (`v28`–`v31`) | 3. Raw Vulkan (`ash` + Slang / `rust-gpu` / GLSL) | 4. OpenCL (`opencl3` `v0.12.4`) |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA (RTX & Data Center)** | **First-class**: `cubecl-cuda` (NVRTC/PTX) or `cubecl-wgpu` (`spirv` Vulkan) | **Strong**: Vulkan backend (`wgpu-hal`) | **Strong**: Native Vulkan 1.3 (`ash` `v0.38`) | **Degraded**: OpenCL 3.0 ICD **omits `cl_khr_subgroups`** (even R535–R570) |
| **Intel (Arc, Integrated Xe, Max)** | **Strong**: `cubecl-wgpu` compiles directly to **SPIR-V** over Vulkan | **Strong**: Vulkan backend (Mesa `anv` / Intel Windows Vulkan) | **First-class**: Full Vulkan 1.3 (`VK_EXT_subgroup_size_control`) | **First-class on Intel only**: `intel/compute-runtime` (NEO) OpenCL 3.0 |
| **macOS Local Dev (Apple Silicon + CPU TDD)** | **First-class**: Native `cubecl-metal` / `msl` **and** `cubecl-cpu` (LLVM SIMD) | **Strong**: Native Metal backend; Linux CI software Vulkan (`lavapipe`) | **Friction via MoltenVK**: Disables `shaderBufferInt64Atomics` & `f64`; **Slang** can emit native MSL separately | **Dead on macOS GPU**: Deprecated in macOS 10.14 (frozen at OpenCL 1.2); CPU only via PoCL |
| **64-bit Int Atomics (`u64` add)** | CUDA (`u64`), Vulkan SPIR-V (`u64` storage); Metal M1/M2 requires 2×`u32` split | `SHADER_INT64_ATOMIC_ALL_OPS` on Vulkan (storage buffers); **not supported on Metal** | `VK_KHR_shader_atomic_int64` (`shaderBufferInt64Atomics` on NV + Intel Arc/Max; **false** on MoltenVK & Intel SLM) | `cl_khr_int64_base_atomics` on NV + Intel NEO; broken/absent on macOS GPU |
| **32-bit Float Atomics (`f32` add)** | Supported on CUDA, SPIR-V (`EXT`), and Metal 3.0+ | `SHADER_FLOAT32_ATOMIC` on Vulkan (`VK_EXT_shader_atomic_float`) & Metal 3.0+ (M1+) | `VK_EXT_shader_atomic_float` on NV + Intel Arc/Xe-LPG/Xe2/Max (**absent** on Gen12.0 Xe-LP) | `cl_ext_float_atomics` on Intel NEO; PTX inline asm needed on older NV OpenCL |
| **Precision (`f32`, Mixed, `f64`)** | `f32` everywhere; `f64` on CUDA, CPU, & SPIR-V (where HW supports `shaderFloat64`) | `f32` everywhere; `SHADER_F64` on **Vulkan only** (no `double` in Metal MSL) | `shaderFloat64` on NV (1:64 RTX, 1:2 DC), Intel Max (1:1–1:2), Battlemage (~1:16); **false** on Alchemist & MoltenVK | `cl_khr_fp64` on NV, Intel Max, Battlemage; **hidden on Alchemist** unless emulated (~1:160) |
| **Subgroups / Shuffles** | `plane_sum`, `plane_shuffle`, `plane_shuffle_xor`, `PLANE_DIM` across CUDA/SPIR-V/Metal/CPU | `Features::SUBGROUP` (`enable subgroups;`) on Vulkan + Metal; **no** pipeline size pinning | `VK_KHR_shader_subgroup` + `VK_EXT_subgroup_size_control` (pins SIMD16/32 on Intel) | `cl_khr_subgroups` on Intel NEO; **missing on NVIDIA OpenCL** & macOS |
| **3D PME FFT Story** | Custom `#[cube]` Stockham R2C/C2R kernels (portable to all 4 backends) | Custom WGSL Stockham FFT, or `wgpu::hal` handle extraction into `VkFFT` | Direct C FFI to **`VkFFT`** (`VkDevice`/`VkBuffer`) or custom Stockham SPIR-V | `VkFFT` (`VKFFT_BACKEND=3`); `clFFT` is abandoned (last release 2016) |
| **Primary Risk** | Pre-1.0 API churn (`0.11.x` tied to `burn` cadence); young `cubecl-cpu` LLVM build dep | Naga WGSL native extensions (`u64` atomics, `f64`) are non-standard; Metal needs 2×`u32` split | Boilerplate (`ash`); `rust-gpu` requires pinned nightly `rustc` & lacks Metal; MoltenVK gaps | Dead on macOS; missing subgroups on NVIDIA forces maintaining a second backend |

### Key Cross-Cutting Hardware Findings That Shape Kernel Architecture

1. **64-bit integer atomics are NOT universally available—even in raw Vulkan or native Metal:**
   - **Apple Silicon Metal**: Per Apple's *Metal Feature Set Tables*, **Apple7 (M1)** has zero 64-bit integer atomics; **Apple8 (M2)** supports only non-returning 64-bit `ulong` `min`/`max` on macOS; only **Apple9+ (M3/M4)** supports full 64-bit integer atomic RMW in MSL 3.1+. Neither `wgpu`/`naga` (`SHADER_INT64_ATOMIC_ALL_OPS`) nor `MoltenVK` (`Issue #1692`) exposes 64-bit atomic add on Metal today.
   - **Intel Arc & Xe2 Shared Memory**: Intel Arc Alchemist (DG2), Battlemage (BMG), and Lunar Lake support 64-bit integer atomics on **global storage buffers** (`shaderBufferInt64Atomics = true`), but report **`shaderSharedInt64Atomics = false`** for workgroup Shared Local Memory (SLM). Older integrated **Gen12.0 Xe-LP (Tiger Lake / Alder Lake Iris Xe)** lacks native LSC 64-bit and `f32` buffer atomics in Windows drivers.
   - **Consequence**: Any stack targeting NVIDIA + Intel + macOS **must** abstract force accumulation behind a compile-time/specialization primitive that uses native `u64` global buffer atomic add where available and falls back to **lock-free 2×32-bit `atomic<u32>` carry-propagated fixed-point addition** (which is bit-for-bit exact at kernel barriers and works on 100% of Vulkan, Metal M1–M4, and core WebGPU targets).
2. **`mixed` precision MUST NOT depend on hardware `f64` (`shaderFloat64`)**:
   - **Intel Arc Alchemist (Xe-HPG)** and **integrated Xe-LP/Xe-LPG** have **no native hardware FP64 units** (`shaderFloat64 = false`), and **Apple Metal MSL** omits `double` entirely.
   - Upstream OpenMM's native Metal platform (`platforms/metal`) solves this by representing mixed-precision state/integration coordinates and velocities with **DF64** (a pair of `f32` values yielding ~48 bits of mantissa via double-float arithmetic) or split `posq` (`f32`) + `posqCorrection` (`f32`) / 64-bit fixed-point integration. Adopting DF64 or 64-bit integer/split-float integration unlocks full `mixed`-precision energy conservation across **all** Intel Arc, Apple Silicon, and NVIDIA GPUs without requiring `shaderFloat64`.
3. **Subgroup width MUST be parametric (16 vs. 32), never hardcoded to 32**:
   - NVIDIA warps and Apple Silicon SIMD-groups are fixed at **32** lanes, whereas Intel Xe-LP/Alchemist uses **8, 16, or 32** lanes and Intel Data Center GPU Max (Xe-HPC) / Battlemage (Xe2) uses **16 or 32** lanes (512-bit vector register = 16 `f32` lanes). Kernels must query subgroup width dynamically (`@builtin(subgroup_size)` / `PLANE_DIM`) or specialize interaction tiles for 16-lane and 32-lane execution.

---

## 2. Baseline Reference: Upstream OpenMM's GPU Precision, Atomics, and FFT Model

Understanding how upstream OpenMM (`openmm/openmm`) structures its GPU platforms clarifies what an MD engine actually requires from hardware versus what is an artifact of CUDA-era C++ design:

1. **`platforms/common` Architecture**:
   - OpenMM shares ~90% of its GPU kernel logic across `platforms/cuda`, `platforms/opencl`, `platforms/hip`, and (in OpenMM 8.x+) `platforms/metal` via `platforms/common` ([OpenMM Developer Guide – The Common Platform](https://docs.openmm.org/latest/developerguide/developer.html#the-common-platform); [`platforms/common/src/kernels/`](https://github.com/openmm/openmm/tree/master/platforms/common/src/kernels)).
   - Kernels are written as C++-like source templates with platform macros (`GLOBAL`, `LOCAL`, `SYNC_WARPS`, `ATOMIC_ADD`, `real`, `mixed`, `mm_ulong`) and JIT-compiled at runtime via NVRTC (CUDA), `clBuildProgram` (OpenCL), HIPRTC (HIP), or Metal's runtime MSL compiler.
2. **64-Bit Fixed-Point Force Accumulation (`0x100000000` = $2^{32}$)**:
   - Concurrent nonbonded tiles, bonded terms, PME reciprocal forces, and Generalized Born (Implicit Solvent) kernels accumulate per-atom force components into global `forceBuffers` as 64-bit integers (`mm_ulong` / `unsigned long long`), scaling `f32`/`f64` forces in $\text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$ by $2^{32}$ (`0x100000000`):
     ```c
     // OpenMM fixed-point conversion convention (platforms/common)
     mm_ulong fixed_f = (mm_ulong) ((mm_long) (f * 0x100000000));
     atomicAdd(&forceBuffers[atomIndex], fixed_f);
     ```
   - Because integer addition modulo $2^{64}$ is **strictly associative and commutative**, parallel force accumulation has **zero thread-scheduling rounding drift** (unlike `f32` `atomicAdd`) and supports forces up to $\pm 2^{31}\ \text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$ ($\approx \pm 2.14 \times 10^9$) with $2^{-32}\ \text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$ ($\approx 2.3 \times 10^{-10}$) resolution ([OpenMM Developer Guide – Numerical Precision](https://docs.openmm.org/latest/developerguide/developer.html)).
3. **What `single`, `mixed`, and `double` Modes Actually Require**:
   - **`single`**: All force evaluations, PME grids/FFTs, Generalized Born radii/forces, and integration arithmetic run in `f32`, while force accumulation still uses **64-bit integer fixed-point** (`mm_ulong`). Zero `f64` instructions are executed.
   - **`mixed`**: All force evaluations and PME FFTs run in **`f32`** (storing positions as `float4 posq` plus a residual `float4 posqCorrection` tail for high-precision coordinate differences), force accumulation uses **64-bit integer fixed-point**, and **only integration / constraints / barostat state updates** ($O(N_{\text{atoms}})$ work per step) run in higher precision (`double` on CUDA/HIP/OpenCL-fp64, or **DF64** two-`f32` double-float with $\ge 48$-bit mantissa on OpenMM's Metal platform where hardware `double` does not exist) ([OpenMM Developer Guide – The Metal Platform](https://docs.openmm.org/latest/developerguide/developer.html#the-metal-platform)).
   - **`double`**: All forces, FFTs, and integration run in IEEE-754 `f64` (primarily used for energy/gradient finite-difference validation and reference testing rather than production throughput).

---

## 3. Evaluation of the Four Rust GPU Compute Stacks

### 3.1 `cubecl` (`tracel-ai/cubecl`, `v0.11.4`)

*Primary sources*: [`tracel-ai/cubecl` repository](https://github.com/tracel-ai/cubecl), [`cubecl-core` 0.11.4 docs](https://docs.rs/cubecl-core/0.11.4/cubecl_core/), [`cubecl-wgpu` 0.11.4 docs](https://docs.rs/cubecl-wgpu/0.11.4/cubecl_wgpu/), [`cubecl-cuda` 0.11.4 docs](https://docs.rs/cubecl-cuda/0.11.4/cubecl_cuda/), [`cubecl-spirv` 0.11.4 docs](https://docs.rs/cubecl-spirv/0.11.4/cubecl_spirv/), [`cubecl-metal` 0.11.4 docs](https://docs.rs/cubecl-metal/0.11.4/cubecl_metal/), [`cubecl-cpu` 0.11.4 docs](https://docs.rs/cubecl-cpu/0.11.4/cubecl_cpu/).

- **Architecture**:
  - Kernels are authored in idiomatic Rust annotated with `#[cube]` / `#[cube(launch)]`. The procedural macro lowers Rust AST into a typed intermediate representation (`cubecl-ir`) supporting compile-time specialization (`#[comptime]` booleans/constants—ideal for cutoff schemes, periodic boundary variants, and 16- vs. 32-lane subgroup specialization, playing the exact role of OpenMM's string-templated C++ macros but type-checked in Rust).
  - At runtime, `cubecl-ir` JIT-compiles directly to native target backends:
    1. **`cubecl-cuda`**: Emits CUDA C++ compiled via NVRTC / `cudarc` directly to PTX on NVIDIA consumer and data-center GPUs.
    2. **`cubecl-wgpu` + `cubecl-spirv`**: On Vulkan (Linux/Windows NVIDIA & Intel), enabling the `spirv` feature compiles `cubecl-ir` **directly to SPIR-V** rather than WGSL, bypassing standard WebGPU/WGSL limitations while reusing `wgpu` device/buffer management.
    3. **`cubecl-metal` & `cubecl-wgpu` (`msl` / `wgsl`)**: Compiles `cubecl-ir` to Metal Shading Language (`cubecl-cpp` MSL dialect) or WGSL for native Apple Silicon execution.
    4. **`cubecl-cpu`**: Compiles the exact same `#[cube]` kernels via MLIR/LLVM (`cubecl-llvm`) to native CPU SIMD instructions on macOS (ARM64) and Linux (x86_64/ARM64), enabling fast, deterministic unit-testing of GPU kernels without GPU hardware.
- **Fit & Trade-offs for MD**:
  - **Strengths**: Single pure-Rust kernel codebase with `#[comptime]` specialization; native CUDA path on NVIDIA avoids any graphics-API overhead on A100/H100/B200 clusters; direct SPIR-V emission on Intel Arc/Max; native Metal + CPU backends on macOS. First-class `plane_*` subgroup intrinsics and `Atomic<T>` frontend types (`cubecl_core::frontend::Atomic`).
  - **Risks / Weaknesses**: Pre-1.0 API stability (`v0.11.4`), evolving alongside the `burn` deep-learning framework; `cubecl-cpu` pulls an LLVM/MLIR toolchain dependency; integrating an external C library like `VkFFT` requires dropping down to raw backend handles or implementing a native `#[cube]` Stockham FFT.

---

### 3.2 `wgpu` / `naga` (`gfx-rs/wgpu`, `v28.0`–`v31.0`)

*Primary sources*: [`gfx-rs/wgpu` repository](https://github.com/gfx-rs/wgpu), [`wgpu` crate docs](https://docs.rs/wgpu/latest/wgpu/), [`wgpu_types::Features` docs](https://docs.rs/wgpu-types/latest/wgpu_types/struct.Features.html), [`wgpu_types::Limits` docs](https://docs.rs/wgpu-types/latest/wgpu_types/struct.Limits.html), [W3C WGSL Specification](https://www.w3.org/TR/WGSL/).

- **Architecture**:
  - Pure-Rust host API implementing the W3C WebGPU standard plus a rich set of **native-only device features** (`FeaturesWGPU`) over `wgpu-hal` backends: **Vulkan** on Linux/Windows (covering NVIDIA and Intel GPUs, plus Mesa `lavapipe` CPU software Vulkan for headless CI) and **Metal** on macOS.
  - Shaders are typically authored in WGSL (parsed and validated by `naga`, then translated to SPIR-V for Vulkan and MSL for Metal), or passed directly as raw SPIR-V/MSL when using `Features::EXPERIMENTAL_PASSTHROUGH_SHADERS`.
- **Standard WebGPU vs. Native `wgpu` Extensions**:
  - Strict W3C WGSL only supports 32-bit integer atomics (`atomic<u32>`, `atomic<i32>`), `f32`/`f16` floats, and `enable subgroups;`.
  - Native `wgpu` unlocks `Features::SHADER_INT64`, `SHADER_INT64_ATOMIC_ALL_OPS` (Vulkan/DX12 storage buffers), `SHADER_INT64_ATOMIC_MIN_MAX` (Vulkan/DX12/Metal 2.4+), `SHADER_FLOAT32_ATOMIC` (Vulkan/Metal 3.0+), `SHADER_F64` (Vulkan), and `SUBGROUP` / `SUBGROUP_BARRIER` (Vulkan/Metal/DX12/WebGPU).
- **Fit & Trade-offs for MD**:
  - **Strengths**: Most mature, zero-C-toolchain Rust GPU host runtime; `cargo test` works out-of-the-box on macOS (Metal) and Linux (Vulkan / Lavapipe); `unsafe { device.as_hal::<wgpu::hal::api::Vulkan, _, _>(...) }` (and `hal::api::Metal`) exposes raw `VkDevice`/`VkBuffer`/`MTLDevice` handles if FFI to `VkFFT` is desired.
  - **Risks / Weaknesses**: WGSL lacks generics, templates, and macros—forcing string templating/preprocessor generation (like OpenMM) or use of **Slang $\rightarrow$ WGSL/SPIR-V/MSL**; `SHADER_INT64_ATOMIC_ALL_OPS` and `SHADER_F64` are **not** available on the Metal backend (requiring 2×`u32` split atomics and DF64 on macOS); `wgpu` exposes `min_subgroup_size`/`max_subgroup_size` limits but cannot pin `requiredSubgroupSize` per pipeline on Intel.

---

### 3.3 Raw Vulkan Compute in Rust (`ash` `v0.38` / `vulkano` `v0.35` + SPIR-V via Slang, `rust-gpu`, or GLSL)

*Primary sources*: [`ash-rs/ash`](https://github.com/ash-rs/ash) (`0.38.0+1.3.281`), [`vulkano-rs/vulkano`](https://github.com/vulkano-rs/vulkano) (`0.35.2`), [`shader-slang/slang`](https://github.com/shader-slang/slang) & [`shader-slang` crate](https://crates.io/crates/shader-slang), [`Rust-GPU/rust-gpu`](https://github.com/Rust-GPU/rust-gpu), [`KhronosGroup/MoltenVK`](https://github.com/KhronosGroup/MoltenVK), [LunarG KosmicKrisp announcement](https://www.lunarg.com/lunarg-releases-kosmickrisp-a-vulkan-on-metal-driver-for-macos/).

- **Host Layer (`ash` vs. `vulkano`)**:
  - `ash` provides thin, zero-overhead 1:1 bindings to Vulkan 1.3+ C headers and extension structs (`VkPhysicalDeviceShaderAtomicInt64Features`, `VkPhysicalDeviceShaderAtomicFloatFeaturesEXT`, `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), making direct C FFI integration with `VkFFT` seamless.
  - `vulkano` wraps Vulkan in safe Rust ownership tracking, but lags behind raw extension combinations and complicates external `VkCommandBuffer` sharing with C libraries like `VkFFT`.
- **Shader / Kernel Languages Targeting SPIR-V**:
  1. **Slang (`shader-slang/slang`, now stewarded under Khronos Group)**: Supports generics, interfaces, modules, explicit 64-bit integer and `f32` atomics, `Wave*` subgroup intrinsics, and compiles from a single source to **SPIR-V (Vulkan)**, **MSL (Metal)**, **CUDA C++**, and **WGSL** via official Rust bindings (`shader-slang` / `slang-hal`).
  2. **`rust-gpu` (`Rust-GPU/rust-gpu`)**: Compiles `no_std` Rust via `rustc_codegen_spirv` + `spirv-std` (`spirv_std::arch::atomic_i_add`, subgroup intrinsics) to SPIR-V. Embark Studios transferred the project to community/VectorWare maintenance (`Rust-GPU/rust-gpu`) and archived `EmbarkStudios/rust-gpu` in late 2025. Requires pinning a specific **nightly `rustc`** toolchain and outputs SPIR-V only.
  3. **GLSL / HLSL (`shaderc` / `hassle-rs`)**: Rock-solid SPIR-V output for all Vulkan extensions (`GL_EXT_shader_atomic_int64`, `GL_EXT_shader_atomic_float`, `GL_KHR_shader_subgroup`), but relies on C preprocessor macros for kernel specialization.
- **macOS Local Development Caveat (MoltenVK / KosmicKrisp)**:
  - Running raw Vulkan on macOS requires a Vulkan-on-Metal translation layer (**MoltenVK** via SPIRV-Cross, or LunarG's Mesa-based **KosmicKrisp**).
  - In `KhronosGroup/MoltenVK` (`MVKDevice.mm`, [MoltenVK Issue #1692](https://github.com/KhronosGroup/MoltenVK/issues/1692)), **`shaderBufferInt64Atomics = false`**, **`shaderSharedInt64Atomics = false`**, and **`shaderFloat64 = false`**. Thus, raw Vulkan on macOS **still requires** the exact same 2×`u32` split-atomic and DF64/single-precision fallbacks as `wgpu`, while requiring developers to install the Vulkan SDK / MoltenVK ICD locally.

---

### 3.4 OpenCL in Rust (`opencl3` `v0.12.4` / `ocl`, vs. Upstream OpenMM)

*Primary sources*: [`kenba/opencl3`](https://github.com/kenba/opencl3) ([`docs.rs/opencl3/0.12.4`](https://docs.rs/opencl3/0.12.4/opencl3/)), [Khronos OpenCL 3.0 Specification](https://registry.khronos.org/OpenCL/specs/3.0-unified/html/OpenCL_API.html), [`intel/compute-runtime` (NEO)](https://github.com/intel/compute-runtime), [Apple OpenCL Deprecation Notice (macOS 10.14 Release Notes)](https://developer.apple.com/documentation/macos-release-notes/macos-mojave-10_14-release-notes), [NVIDIA OpenCL 3.0 Conformance Notice](https://developer.nvidia.com/opencl).

- **Rust Crate Status**: `opencl3` (`v0.12.4`) is actively maintained and wraps the full OpenCL 3.0 C API (`cl3`), whereas `ocl` (`cogciprocate/ocl`) is unmaintained (last release `0.19.7` in 2023 targeting OpenCL 1.2/2.0).
- **Why OpenCL Diverges Today from OpenMM's Historical Design**:
  - OpenMM NEVER relied on OpenCL alone: it maintains a dedicated `platforms/cuda` backend for NVIDIA, `platforms/hip` for AMD, `platforms/metal` for Apple Silicon, and uses `platforms/opencl` primarily as a fallback and for Intel GPUs.
  - Attempting to use **OpenCL alone** as a single unified Rust backend across NVIDIA, Intel, and macOS hits two severe vendor blocks:
    1. **macOS**: Apple officially deprecated OpenCL in macOS 10.14 (2018), freezing its implementation at **OpenCL 1.2** without subgroups, modern 64-bit atomics stability, or Apple Silicon optimizations. Only CPU execution via Homebrew **PoCL** (`portablecl.org`) is viable on macOS.
    2. **NVIDIA**: Although NVIDIA's driver (R465 through R570+) is **OpenCL 3.0 conformant** (because OpenCL 3.0 made all 2.x/3.0 features optional), NVIDIA's OpenCL ICD **still does not expose `cl_khr_subgroups`**. Utilizing warp shuffles on NVIDIA OpenCL requires vendor-specific inline PTX assembly (`asm("shfl.sync.bfly.b32 ...")`), breaking portable OpenCL C kernel code.
    3. **Intel**: Intel's open-source `intel/compute-runtime` (NEO) provides full OpenCL 3.0 support on Linux/Windows across Arc Alchemist, Battlemage, integrated Xe, and Data Center Max, including `cl_khr_int64_base_atomics`, `cl_ext_float_atomics`, `cl_khr_subgroups`, and `cl_intel_required_subgroup_size`.

---

## 4. Requirement 1: 64-Bit Integer Atomics & 32-Bit Float Atomics

### 4.1 Verified Hardware, Driver, and Stack Capability Matrix

| Target Hardware / Runtime | 64-Bit Int Global Buffer Atomic Add | 64-Bit Int Shared/Workgroup Atomic Add | 32-Bit Float (`f32`) Atomic Add | Primary Source Citation |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA GeForce RTX (20–50) & Data Center (A100/H100/B200)** | **Yes** (`shaderBufferInt64Atomics = true`, CUDA `atomicAdd(ull*)`, `cl_khr_int64_base_atomics`) | **Yes** (`shaderSharedInt64Atomics = true`, CUDA SM 6.0+ shared `atomicAdd`) | **Yes** (`VK_EXT_shader_atomic_float` buffer & shared; CUDA `atomicAdd(float*)`) | [Khronos `VK_KHR_shader_atomic_int64`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_shader_atomic_int64.html); [CUDA C++ Programming Guide – Atomic Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#atomic-functions) |
| **Intel Data Center GPU Max (Xe-HPC / Ponte Vecchio)** | **Yes** (`shaderBufferInt64Atomics = true`, `cl_khr_int64_base_atomics`) | **Yes** (Xe-HPC SLM 64-bit atomics) | **Yes** (`shaderBufferFloat32AtomicAdd = true`, `cl_ext_float_atomics`, plus native `f64` atomic add) | [Intel oneAPI GPU Optimization Guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/overview.html); [`intel/compute-runtime`](https://github.com/intel/compute-runtime) |
| **Intel Arc Alchemist (DG2 / Xe-HPG), Battlemage (BMG / Xe2), & Xe-LPG / Xe2-LPG** | **Yes** (`shaderBufferInt64Atomics = true` via LSC; `cl_khr_int64_base_atomics`) | **No in Vulkan** (`shaderSharedInt64Atomics = false` on client Arc/Xe2 drivers) | **Yes** (`shaderBufferFloat32AtomicAdd = true` & `shaderSharedFloat32AtomicAdd = true` via LSC) | [Mesa `anv` driver (`src/intel/vulkan/`)](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/intel/vulkan); [Vulkan Hardware Database (`gpuinfo.org`)](https://vulkan.gpuinfo.org/) |
| **Intel Integrated Gen12.0 Xe-LP (Tiger Lake / Alder Lake Iris Xe)** | **Limited / Emulated** (`false` on Windows Vulkan; software-lowered in Mesa `anv` via `nir_lower_int64_atomics`) | **No** (`false`) | **No native buffer `f32` add** (lacks LSC; requires CAS loop or split-`u32`) | [Mesa `src/intel/dev/` & `nir_lower_int64_atomics`](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/intel/dev) |
| **Apple Silicon M1 (`Apple7`) & M2 (`Apple8`) – Native Metal** | **No** (M1 has no `atomic_ulong`; M2 macOS has `atomic_min`/`max` **only**, no `fetch_add`) | **No** | **Yes** (Metal 3.0+ `atomic_float` `atomic_fetch_add_explicit` on `Apple7`+/M1+) | [Apple Metal Feature Set Tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf); [Metal Shading Language Spec §6.15](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) |
| **Apple Silicon M3 / M4 (`Apple9`+) – Native Metal 3.1+** | **Yes in raw MSL 3.1+** (`Apple9` adds full 64-bit `atomic_ulong` ops); **NOT exposed in `wgpu` or `MoltenVK`** | **Device-only / restricted** in MSL; **not exposed** in `wgpu` or `MoltenVK` | **Yes** (Metal 3.0+ `atomic_float` `atomic_fetch_add_explicit`) | [Apple Metal Feature Set Tables (`MTLGPUFamilyApple9`)](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf); [MoltenVK Issue #1692](https://github.com/KhronosGroup/MoltenVK/issues/1692) |
| **`wgpu` / `naga` (`v28`–`v31`) Feature Mapping** | `Features::SHADER_INT64_ATOMIC_ALL_OPS` on **Vulkan** (`shader_buffer_int64_atomics`) & DX12; **absent on Metal** | **Disallowed by Naga validator** (`atomic<u64>`/`i64` restricted to `var<storage, read_write>`) | `Features::SHADER_FLOAT32_ATOMIC` on **Vulkan** & **Metal 3.0+ (`Apple7`+)** | [`wgpu_types::Features` docs](https://docs.rs/wgpu-types/latest/wgpu_types/struct.Features.html) |

> **Critical Alignment Detail**: Because `wgpu`'s `Features::SHADER_INT64_ATOMIC_ALL_OPS` only requires Vulkan's `shaderBufferInt64Atomics` (and restricts WGSL `atomic<u64>` / `atomic<i64>` to `storage` buffers, never `workgroup` memory), **`SHADER_INT64_ATOMIC_ALL_OPS` works natively on Intel Arc Alchemist, Intel Arc Battlemage, Intel Data Center Max, and all NVIDIA GPUs**, even though Intel Arc reports `shaderSharedInt64Atomics = false`!

### 4.2 Verified Fallback Strategy Where `u64` Atomic Add Is Missing (macOS Metal M1/M2, MoltenVK, Gen12.0 Xe-LP)

1. **Lock-Free Split 2×32-Bit Unsigned Carry-Propagated Fixed-Point Addition (Recommended Fallback)**:
   - Represent each 64-bit signed two's-complement fixed-point force accumulator (modulo $2^{64}$) as two adjacent 32-bit unsigned atomic integers `(lo: atomic<u32>, hi: atomic<u32>)`:
     ```wgsl
     fn atomic_add_u64_split(
         lo_ptr: ptr<storage, atomic<u32>, read_write>,
         hi_ptr: ptr<storage, atomic<u32>, read_write>,
         delta_lo: u32,
         delta_hi: u32,
     ) {
         let old_lo = atomicAdd(lo_ptr, delta_lo);
         // Unsigned wraparound occurs iff (old_lo + delta_lo) mod 2^32 < old_lo
         let carry = select(0u, 1u, (old_lo + delta_lo) < old_lo);
         atomicAdd(hi_ptr, delta_hi + carry);
     }
     ```
   - **Mathematical Exactness**: Because `atomicAdd(lo_ptr, delta_lo)` establishes a total serialization order over all updates to the lower 32-bit word, a carry across $2^{32}$ occurs at step $k$ if and only if `old_lo_k + delta_lo_k >= 2^32`. Because modulo-$2^{32}$ addition on `hi_ptr` is commutative and associative, the final `(hi << 32) | lo` value read by the integration kernel **after the dispatch memory barrier** is **bit-for-bit identical** to a native hardware 64-bit `atomicAdd`—with zero CAS spin-loop starvation under high contention and using only baseline `atomic<u32>` supported on every GPU and shading language.
2. **Subgroup Shuffle Reduction Before Global Atomic Commit**:
   - In nonbonded tile kernels (e.g., $32 \times 32$ or $16 \times 16$ atom tiles) and Implicit Solvent Born-radii/force sums, accumulating forces in thread registers across the tile and reducing across lanes with `subgroupAdd` / `plane_sum` (or `subgroupShuffleXor`) reduces global atomic operations by $16\times$–$32\times$.
   - Avoid relying on 64-bit integer atomics in `workgroup` shared memory, since `shaderSharedInt64Atomics` is `false` on Intel Arc Alchemist and Battlemage; use subgroup shuffles, 2×`u32` shared atomics, or `f32` shared-memory reductions (`shaderSharedFloat32AtomicAdd = true` on NVIDIA, Intel Arc/Xe2, and Metal 3.0+) for PME B-spline charge spreading.
3. **Why `f32` Global Atomic Add Should Not Replace 64-Bit Fixed-Point Force Accumulation**:
   - Even where `VK_EXT_shader_atomic_float` / Metal 3.0 `atomic_float` is fast, summing repulsive Lennard-Jones/bonded terms ($10^3$–$10^4\ \text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$) and weak dispersion/electrostatic tails ($10^{-3}\ \text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$) in non-associative `f32` (24-bit significand) introduces non-deterministic trajectory divergence and secular energy drift. Reserve `f32` atomics for PME real-space grid charge spreading (in `single`/`mixed` mode where grid values are positive/bounded) if benchmarked faster than fixed-point grid spreading.

---

## 5. Requirement 2: Floating-Point Precision (`f32`, Mixed Precision, Optional `f64`)

### 5.1 Hardware & Driver `f64` Reality

| GPU Architecture | Native Hardware `FP64`? | `FP64` : `FP32` Throughput Ratio | Vulkan `shaderFloat64` / OpenCL `cl_khr_fp64` / Stack Status | Primary Source Citation |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Data Center (A100, H100, B200)** | **Yes** | **1 : 2** (plus 1:1 Tensor Core DMMA) | `shaderFloat64 = true`, `cl_khr_fp64`, `wgpu::Features::SHADER_F64`, CUDA `double` | [NVIDIA Hopper H100 / Ampere A100 Architecture Whitepapers](https://resources.nvidia.com/en-us-tensor-core) |
| **NVIDIA Consumer GeForce RTX (20/30/40/50-series)** | **Yes** | **1 : 64** | `shaderFloat64 = true`, `cl_khr_fp64`, `wgpu::Features::SHADER_F64`, CUDA `double` (64× slower than `f32`, ample for $O(N)$ integration) | [CUDA C++ Programming Guide – Arithmetic Instructions Throughput Table](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#arithmetic-instructions) |
| **Intel Data Center GPU Max (Xe-HPC / Ponte Vecchio)** | **Yes** | **1 : 1 to 1 : 2** | `has_64bit_float = true` in Mesa; `shaderFloat64 = true`; native `cl_khr_fp64` in NEO | [Intel Xe-HPC / oneAPI GPU Optimization Guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/xe-arch.html) |
| **Intel Arc Alchemist (DG2 / Xe-HPG) & Integrated Xe-LP / Xe-LPG** | **No** | **None** (~1 : 160 if software-emulated in OpenCL) | `has_64bit_float = false`; **`shaderFloat64 = false` in Vulkan** (`wgpu::Features::SHADER_F64` unavailable); OpenCL hides `cl_khr_fp64` unless `OverrideDefaultFP64Settings=1` & `IGC_EnableDPEmulation=1` | [`intel/compute-runtime` FP64 Emulation Docs](https://github.com/intel/compute-runtime); [Mesa `intel_device_info.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/intel/dev/intel_device_info.c) |
| **Intel Arc Battlemage (BMG / Xe2-HPG) & Lunar Lake (Xe2-LPG)** | **Yes** | **~1 : 16** | Xe2 vector engines restore native `FP64` execution in Mesa `anv` and `intel/compute-runtime` (`xe2_hpg_core`) | [`intel/compute-runtime` Xe2 / BMG device definitions](https://github.com/intel/compute-runtime) |
| **Apple Silicon (M1–M4) – Metal** | **No** | **None** (no `double` type in MSL) | MSL Spec §2.1: *"Metal does not support the `double`... data types"*; `wgpu::Features::SHADER_F64` and MoltenVK `shaderFloat64` are **`false`** | [Apple Metal Shading Language Spec §2.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf); [`wgpu_types::Features::SHADER_F64`](https://docs.rs/wgpu-types/latest/wgpu_types/struct.Features.html) |

### 5.2 Engineering Consequence for `md-package` Precision Modes

- **`single` precision**: Supported natively at full speed on **every** GPU and stack (`f32` force evaluation + `u64` or split-2×`u32` fixed-point accumulation + `f32` integration).
- **`mixed` precision**: Must **not** gate on `shaderFloat64`—otherwise `mixed` precision fails on **all Intel Arc Alchemist GPUs, Intel integrated Xe-LP/Xe-LPG laptops, and all Apple Silicon Macs**. Instead:
  1. Compute all forces and PME FFTs in `f32` (using split `posq: vec4<f32>` + `posq_correction: vec4<f32>` coordinate storage so minimum-image pair displacements $\Delta \mathbf{r}_{ij}$ retain full precision across large periodic boxes).
  2. Accumulate forces in 64-bit integer fixed-point (`u64` or 2×`u32`).
  3. Perform the lightweight $O(N_{\text{atoms}})$ integration and constraint updates using **DF64 (`float2` double-float arithmetic, ~48-bit significand using FMA error-free transformations `fma(a, b, -p)`—available in SPIR-V, WGSL, MSL, and CUDA)** on devices without `shaderFloat64`, and optionally native `f64` where `shaderFloat64` is present. Because integration is $<1\%$ of MD wall-clock time, DF64 adds negligible overhead while matching OpenMM Metal's mixed-precision energy conservation ([OpenMM Developer Guide – The Metal Platform](https://docs.openmm.org/latest/developerguide/developer.html#the-metal-platform)).
- **`double` precision (validation mode)**: Supported on CPU (macOS/Linux), NVIDIA (RTX & Data Center), Intel Data Center Max, and Intel Arc Battlemage via CUDA, Vulkan (`SHADER_F64`), or `cubecl-cpu`.

---

## 6. Requirement 3: Subgroup / Warp Shuffle Intrinsics

### 6.1 Hardware Execution Widths

| Vendor / Microarchitecture | Hardware Subgroup / Warp Widths | Notes & Primary Source |
| :--- | :--- | :--- |
| **NVIDIA (Turing, Ampere, Ada, Hopper, Blackwell)** | **32** (fixed) | All warps execute 32 lanes (`warpSize == 32`). ([CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#simt-architecture)) |
| **Intel Xe-LP (Gen12) & Arc Alchemist (Xe-HPG / DG2)** | **8, 16, or 32** (compiler-selected or pinned) | `minSubgroupSize = 8`, `maxSubgroupSize = 32`. IGC/Mesa selects SIMD8/16/32 based on register pressure unless pinned. ([Intel oneAPI GPU Optimization Guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/sub-groups-and-simd-vectorization.html)) |
| **Intel Data Center Max (Xe-HPC) & Arc Battlemage / Lunar Lake (Xe2)** | **16 or 32** (SIMD8 dropped) | 512-bit hardware vector registers natively hold **16 × 32-bit floats**; `minSubgroupSize = 16`, `maxSubgroupSize = 32`. ([Intel Xe-HPC Architecture Guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/xe-arch.html)) |
| **Apple Silicon (M1–M4, Apple7–Apple9+)** | **32** (fixed) | Metal `threadExecutionWidth == 32` across all Apple Silicon GPU families (`simd_*` intrinsics). ([Apple Metal Best Practices / MSL Spec §5.9](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)) |

### 6.2 Stack Support for Shuffles, Reductions, and Subgroup-Size Control

1. **`cubecl` (`cubecl_core::frontend::plane_*`)**:
   - Exposes `plane_sum`, `plane_max`, `plane_min`, `plane_prod`, `plane_all`, `plane_any`, `plane_elect`, `plane_broadcast`, `plane_shuffle`, `plane_shuffle_xor`, `plane_shuffle_up`, and `plane_shuffle_down`, parameterized by `PLANE_DIM` ([`cubecl_core::frontend` docs](https://docs.rs/cubecl-core/0.11.4/cubecl_core/frontend/index.html)).
   - Lowers directly to `__shfl_*_sync` on `cubecl-cuda`, `OpGroupNonUniform*` (`GroupNonUniformShuffle`, `GroupNonUniformShuffleXor`, `GroupNonUniformFAdd`) on `cubecl-spirv`, `simd_*` on `cubecl-metal`, WGSL `subgroup*` on `cubecl-wgpu`, and `PLANE_DIM = 1` scalar identity on `cubecl-cpu`.
2. **`wgpu` / `naga` (`Features::SUBGROUP` | `Features::SUBGROUP_BARRIER`)**:
   - Supported across **Vulkan, Metal, DX12, and WebGPU** ([`wgpu_types::Features::SUBGROUP`](https://docs.rs/wgpu-types/latest/wgpu_types/struct.Features.html)).
   - In WGSL (`enable subgroups;`), provides `@builtin(subgroup_size)`, `@builtin(subgroup_invocation_id)`, `subgroupAdd`, `subgroupShuffle`, `subgroupShuffleXor`, `subgroupBroadcast`, `subgroupBallot`, and `subgroupElect` ([W3C WGSL Subgroups Specification](https://www.w3.org/TR/WGSL/#subgroups-extension)).
   - **Limitation on Intel**: Standard WGSL and `wgpu` expose `Limits::min_subgroup_size` and `Limits::max_subgroup_size` for querying, but do **not** yet expose Vulkan 1.3's `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (`VK_EXT_subgroup_size_control`) to force SIMD16 or SIMD32 per compute pipeline. Kernels written in WGSL **must** either use `@builtin(subgroup_size)` dynamically or step in 16-lane sub-tiles (which divide evenly into both SIMD16 and SIMD32; on Alchemist, ensure register pressure does not drop IGC into SIMD8, or test `@builtin(subgroup_size) >= 16u` with a fallback loop).
3. **Raw Vulkan (`ash` + Slang / `rust-gpu` / GLSL)**:
   - Vulkan 1.1 core provides `VK_KHR_shader_subgroup` (`VkPhysicalDeviceSubgroupProperties::supportedOperations` includes `BASIC`, `VOTE`, `ARITHMETIC`, `BALLOT`, `SHUFFLE`, `SHUFFLE_RELATIVE` on all modern NVIDIA and Intel GPUs), and **Vulkan 1.3 core** promotes `VK_EXT_subgroup_size_control`, allowing host Rust code to explicitly pin `requiredSubgroupSize = 16` or `32` on Intel Arc and Data Center Max ([Khronos `VK_EXT_subgroup_size_control`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_EXT_subgroup_size_control.html)).
4. **OpenCL (`opencl3`)**:
   - Intel NEO fully supports `cl_khr_subgroups` and `__attribute__((intel_reqd_sub_group_size(16)))`.
   - **Blocker on NVIDIA**: NVIDIA's proprietary OpenCL 3.0 runtime omits `cl_khr_subgroups` even on current R535–R570 Linux/Windows drivers, breaking single-source portable subgroup kernels across Intel and NVIDIA.

> **MD Nonbonded Tile Design Rule**: OpenMM's historical CUDA nonbonded kernel hardcoded 32-atom tiles (`TILE_SIZE = 32`) matched to NVIDIA's 32-wide warp ring-shuffle. For cross-vendor NVIDIA (32) + Intel Xe2/Max (16/32) + Apple Silicon (32) execution, structure nonbonded pair tiles around **16-atom (`16×16`) or subgroup-parametric (`S×S`) tiles** using `subgroupShuffle` / `plane_shuffle_xor`, where a 32-wide warp processes two 16-wide half-warps (or a `32×16` tile) without wasted lanes or spills on Intel's 16-lane 512-bit vector engines.

---

## 7. Requirement 4: Cross-Vendor 3D FFT Options for PME Electrostatics

In **Condensed-Phase Systems**, Smooth Particle Mesh Ewald (PME) executes one 3D Real-to-Complex (`R2C`) and one 3D Complex-to-Real (`C2R`) `f32` (or `f64`) FFT every timestep on grid dimensions $N_x \times N_y \times N_z$ typically between $32^3$ and $256^3$ factored into small smooth primes ($2^a 3^b 5^c 7^d$). All grid buffers **must stay GPU-resident** (zero PCIe round-trips), with end-to-end transform latency in the $15$–$150\ \mu\text{s}$ range. (*Note*: **Implicit Solvent** Generalized Born simulations require zero FFTs.)

### Comparison of Viable 3D GPU FFT Approaches from Rust

| Option | Cross-Vendor Coverage | Radices & R2C/C2R Support | Rust Integration Effort & Dependencies | Assessment for `md-package` |
| :--- | :--- | :--- | :--- | :--- |
| **1. Built-in Custom Stockham 3D R2C/C2R Compute Kernels** *(OpenMM legacy `fftR2C.cc`/`fft.cc` & GROMACS style)* | **100% of backends** (`cubecl` CUDA/SPIR-V/Metal/CPU, `wgpu` Vulkan/Metal, raw Vulkan) | Smooth radices **$2, 3, 4, 5, 7$** (standard PME grid sizes); native device-resident R2C + C2R + reciprocal convolution | **Pure Rust / shader code** (~400–600 LOC); zero C/C++ build scripts or HAL extraction | **Best Phase-1 baseline**: Zero FFI, works on macOS CPU/Metal, Intel, & NVIDIA identically; competitive latency at $32^3$–$128^3$ when each 1D pencil fits in workgroup shared memory. |
| **2. `VkFFT` (`DTolm/VkFFT`, MIT) via Custom `vkfft-sys` FFI** | **Vulkan (`0`), CUDA (`1`), HIP (`2`), OpenCL (`3`), Level Zero (`4`), Metal (`5`)** | Arbitrary 1D/2D/3D R2C & C2R; Radix 2–13 + Rader/Bluestein; `f32` & `f64` | Header-only C/C++ (`cc` + `bindgen`); trivial with `ash` (`VkDevice`/`VkBuffer`), or via `unsafe { wgpu::Device::as_hal }` | **Best peak-throughput accelerator**: Upstream OpenMM's production FFT choice for OpenCL, HIP, and Metal. Existing Rust crates (`gpufft`) are minimal, so wrap `vkFFT.h` directly. |
| **3. Existing Pure-Rust GPU FFT Crates (`wgsl-fft`, `gpu-fft`)** | `wgsl-fft`: `wgpu` (Vulkan/Metal/DX12); `gpu-fft`: `cubecl` (`wgpu`/CUDA) | `wgsl-fft`: Stockham Radix-4/2 + Bluestein (1D/batched C2C); `gpu-fft`: Cooley-Tukey Radix-2 + zero-pad | Pure Cargo dependencies ([`wgsl-fft`](https://crates.io/crates/wgsl-fft), [`gpu-fft`](https://crates.io/crates/gpu-fft)) | **Reference only, not drop-in for PME**: Lack native 3D R2C/C2R smooth-radix ($3, 5, 7$) pencil-transpose specialization needed for PME grids. |
| **4. `clFFT` (`clMathLibraries/clFFT`)** | OpenCL only (dead on macOS) | 1D/2D/3D R2C/C2R, Radices 2, 3, 5, 7, 11, 13 | Unmaintained C library (last release `v2.12.2` in 2016) | **Eliminate**: Abandoned upstream for ~10 years; replaced by `VkFFT` in upstream OpenMM ([`clMathLibraries/clFFT`](https://github.com/clMathLibraries/clFFT)). |

> **Primary-Source Hardware Caveat on Intel GPUs with `VkFFT` / Custom FFTs**: Upstream OpenMM explicitly sets `config.useLUT = 1` (precomputed twiddle lookup tables in constant/global memory rather than hardware `sin`/`cos` SFU instructions) when initializing `VkFFT` on Intel GPUs to avoid precision degradation from lower-accuracy hardware transcendental approximations ([`openmm/openmm` `VkFFT` integration](https://github.com/openmm/openmm/search?q=VkFFT)). Whether writing custom Stockham kernels or wrapping `VkFFT`, precomputing or full-precision-evaluating FFT twiddle factors is essential on Intel Arc/Xe.

---

## 8. Synthesis & Architectural Trade-Offs for `md-package`

### Elimination of Weak Contenders
1. **Eliminate OpenCL (`opencl3`) as primary stack**: Dead on macOS GPUs (frozen at OpenCL 1.2 since 2018) and missing `cl_khr_subgroups` on NVIDIA's proprietary OpenCL 3.0 driver—forcing inline PTX hacks or a separate CUDA stack anyway.
2. **Eliminate Raw Vulkan + `rust-gpu` as primary stack**: Pins the project to a moving nightly `rustc` compiler internal ABI (`rustc_codegen_spirv`), requires maintaining ~1,500+ lines of raw `ash` descriptor/synchronization boilerplate, and still hits MoltenVK's missing 64-bit atomics and `f64` on macOS.

### The Three Viable Architectures Compared

| Architecture Candidate | Kernel Authoring Experience | NVIDIA & Intel Performance Ceiling | macOS Local TDD Experience | Engineering Risk & Maintenance |
| :--- | :--- | :--- | :--- | :--- |
| **Option A (Pragmatic Pure-Rust): `cubecl` (`cuda` + `wgpu/spirv` + `metal` + `cpu`) + Built-in `#[cube]` Stockham PME FFT** | **Highest**: Pure stable Rust `#[cube]` functions with `#[comptime]` specialization, `plane_*` shuffles, and generic precision/accumulator traits | **Very High**: Direct CUDA PTX on NVIDIA clusters (`cubecl-cuda`); direct SPIR-V over Vulkan on Intel Arc/Max (`cubecl-wgpu` `spirv`) | **Best**: Runs identical kernels on Apple Silicon (`cubecl-metal`) **and** native CPU (`cubecl-cpu`) in `cargo test` | **Medium**: `cubecl` is `0.11.x` (pre-1.0 API updates every few months); `VkFFT` interop requires custom handle plumbing if Stockham FFT ever becomes a bottleneck at $\ge 256^3$ |
| **Option B (Battle-Tested Host Runtime): `wgpu` (`v28`+) + Generated WGSL (or Slang $\rightarrow$ SPIR-V/MSL/WGSL) + Built-in Stockham FFT (with `as_hal` $\rightarrow$ `VkFFT` option)** | **Moderate**: WGSL lacks generics/macros (mitigated by authoring kernels in **Slang** or small Rust code-generators); explicit native feature flags | **High**: Vulkan backend supports `SHADER_INT64_ATOMIC_ALL_OPS`, `SHADER_FLOAT32_ATOMIC`, `SHADER_F64` (NV/Max/BMG), & `SUBGROUP`; no `requiredSubgroupSize` pinning on Intel | **Very Good**: Zero external SDKs on macOS (native Metal via `cargo test`); uses 2×`u32` split atomics & DF64 on Metal | **Low**: `wgpu` is the most widely deployed GPU crate in Rust; clean `wgpu::hal` escape hatch to Vulkan/Metal handles for `VkFFT` |
| **Option C (Maximum Low-Level Control): `Slang` Kernels + Thin Multi-Backend Runner (`ash` Vulkan + `cudarc` CUDA / `metal` macOS, or `slang-hal`) + `VkFFT`** | **High for GPU specialists**: Slang modules/generics rival C++ templates with explicit `Wave*` and 64-bit/float atomics across SPIR-V, CUDA, and MSL | **Maximum**: Full Vulkan 1.3 `requiredSubgroupSize(16)` control on Intel + native CUDA on NVIDIA + drop-in `VkFFT` across Vulkan/CUDA/Metal | **Good**: Slang compiles directly to native MSL on macOS (unlocking `Apple9` M3/M4 64-bit atomics directly if desired) | **Medium–High**: Requires C/C++ external compiler binary (`slangc` / `libslang` + `vkFFT.h`) in build/distribution pipeline and a thin custom multi-API dispatch layer |

### Core Design Invariants Recommended Regardless of Option A, B, or C

1. **Abstract `ForceAccumulator` behind two backend implementations**:
   - `NativeU64Atomic` (`atomicAdd` on `u64` storage buffers: NVIDIA CUDA/Vulkan, Intel Arc/Max Vulkan, Apple9 native MSL).
   - `SplitU32CarryAtomic` (lock-free 2×`atomic<u32>` carry propagation: Apple7/Apple8 Metal, MoltenVK, Gen12.0 Xe-LP, portable WebGPU). Because both implement exact modulo-$2^{64}$ $2^{32}$-scaled fixed-point addition, **regression tests can assert bit-for-bit identical force buffers across NVIDIA, Intel, and macOS**.
2. **Implement `mixed` precision via `f32` forces + 64-bit fixed-point forces + `DF64` (`float2`) / split-coordinate integration**:
   - Guarantees identical `mixed`-precision availability across Intel Arc Alchemist, Apple Silicon Metal, Intel Data Center Max, and NVIDIA without gating on `shaderFloat64`.
3. **Parameterize nonbonded tile kernels for 16-lane and 32-lane subgroups**:
   - Use $16 \times 16$ (or subgroup-width-specialized) atom interaction tiles with shuffle reductions so Intel Xe-HPC / Battlemage (SIMD16/32) and NVIDIA / Apple Silicon (SIMD32) achieve full occupancy without register spills.
4. **Ship a clean ~500-LOC device-native Stockham 3D R2C/C2R FFT (radices 2, 3, 4, 5, 7 with precomputed twiddle LUTs) first**, keeping PME grid APIs decoupled behind a `PmeFftPlan` trait so an optional `vkfft-sys` backend can be plugged in for large ($>128^3$) Condensed-Phase Systems without touching force kernels.

---

## 9. Primary Sources Cited

### Official Industry Specifications & Vendor Documentation
1. **Khronos Vulkan Specification**:
   - [`VK_KHR_shader_atomic_int64` (Promoted to Vulkan 1.2 Core)](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_shader_atomic_int64.html)
   - [`VK_EXT_shader_atomic_float`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_EXT_shader_atomic_float.html)
   - [`VK_EXT_subgroup_size_control` (Promoted to Vulkan 1.3 Core)](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_EXT_subgroup_size_control.html)
   - [Vulkan Hardware Capability Database (`vulkan.gpuinfo.org`)](https://vulkan.gpuinfo.org/)
2. **Khronos OpenCL 3.0 Unified Specification**:
   - [OpenCL 3.0 API & Extension Specification (`cl_khr_int64_base_atomics`, `cl_ext_float_atomics`, `cl_khr_subgroups`)](https://registry.khronos.org/OpenCL/specs/3.0-unified/html/OpenCL_API.html)
3. **W3C WebGPU Shading Language (WGSL)**:
   - [W3C WGSL Specification – Atomic Types & `subgroups` Extension](https://www.w3.org/TR/WGSL/)
4. **Apple Metal Documentation**:
   - [Apple Metal Shading Language Specification (§2.1 Scalar Data Types – absence of `double`; §5.9 SIMD-group Functions; §6.15 Atomic Functions)](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
   - [Apple Metal Feature Set Tables (`MTLGPUFamilyApple7`, `Apple8`, `Apple9` 64-bit & float atomic matrix)](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)
   - [macOS Mojave 10.14 Release Notes (Deprecation of OpenCL)](https://developer.apple.com/documentation/macos-release-notes/macos-mojave-10_14-release-notes)
5. **Intel GPU Architecture & Driver Sources**:
   - [Intel oneAPI GPU Optimization Guide (Xe-LP, Xe-HPG, Xe2, and Xe-HPC Architecture, Sub-Groups, and Atomics)](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/overview.html)
   - [Intel Compute Runtime (`intel/compute-runtime` NEO OpenCL & Level Zero Driver – `xe2_hpg_core`, `cl_khr_fp64`, and FP64 Emulation Flags)](https://github.com/intel/compute-runtime)
   - [Mesa 3D Intel `anv` Vulkan Driver & Device Info (`src/intel/vulkan/`, `src/intel/dev/intel_device_info.c`)](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/intel)
6. **NVIDIA GPU Compute Documentation**:
   - [CUDA C++ Programming Guide (SIMT Warp Size 32, Arithmetic Throughput Ratios 1:64 vs 1:2, 64-bit & Float Atomics)](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
   - [NVIDIA OpenCL Support Overview](https://developer.nvidia.com/opencl)

### Upstream MD, FFT, and Rust GPU Stack Repositories & API Docs
7. **OpenMM (`openmm/openmm`)**:
   - [OpenMM Developer Guide – The Common Platform & The Metal Platform (`DF64`, fixed-point `0x100000000` force accumulation)](https://docs.openmm.org/latest/developerguide/developer.html)
   - [`openmm/openmm` Shared Kernels (`platforms/common/src/kernels/`) & `VkFFT` Integration](https://github.com/openmm/openmm/tree/master/platforms/common)
8. **CubeCL (`tracel-ai/cubecl`, `v0.11.4`)**:
   - [`tracel-ai/cubecl` GitHub Repository](https://github.com/tracel-ai/cubecl)
   - [`cubecl_core` (`Atomic`, `plane_*` intrinsics)](https://docs.rs/cubecl-core/0.11.4/cubecl_core/) | [`cubecl_wgpu` (`spirv`, `msl`, `wgsl`)](https://docs.rs/cubecl-wgpu/0.11.4/cubecl_wgpu/) | [`cubecl_cuda`](https://docs.rs/cubecl-cuda/0.11.4/cubecl_cuda/) | [`cubecl_metal`](https://docs.rs/cubecl-metal/0.11.4/cubecl_metal/) | [`cubecl_cpu`](https://docs.rs/cubecl-cpu/0.11.4/cubecl_cpu/)
9. **`wgpu` & `naga` (`gfx-rs/wgpu`, `v28`–`v31`)**:
   - [`gfx-rs/wgpu` GitHub Repository](https://github.com/gfx-rs/wgpu)
   - [`wgpu` API Docs](https://docs.rs/wgpu/latest/wgpu/) | [`wgpu_types::Features` (`SHADER_INT64_ATOMIC_ALL_OPS`, `SHADER_INT64_ATOMIC_MIN_MAX`, `SHADER_FLOAT32_ATOMIC`, `SHADER_F64`, `SUBGROUP`)](https://docs.rs/wgpu-types/latest/wgpu_types/struct.Features.html) | [`wgpu_types::Limits` (`min_subgroup_size`, `max_subgroup_size`)](https://docs.rs/wgpu-types/latest/wgpu_types/struct.Limits.html)
10. **Raw Vulkan, Shader Toolchains, and OpenCL in Rust**:
    - [`ash` (`0.38.0+1.3.281`)](https://docs.rs/ash/latest/ash/) | [`vulkano` (`0.35.2`)](https://docs.rs/vulkano/latest/vulkano/)
    - [`shader-slang/slang` Repository](https://github.com/shader-slang/slang) | [`shader-slang` Rust Bindings](https://crates.io/crates/shader-slang) | [`slang-hal`](https://crates.io/crates/slang-hal)
    - [`Rust-GPU/rust-gpu` (`rustc_codegen_spirv` & `spirv-std`)](https://github.com/Rust-GPU/rust-gpu)
    - [`KhronosGroup/MoltenVK` Issue #1692 (`VK_KHR_shader_atomic_int64` unsupported on Metal)](https://github.com/KhronosGroup/MoltenVK/issues/1692)
    - [`opencl3` (`0.12.4`)](https://docs.rs/opencl3/0.12.4/opencl3/)
11. **GPU FFT Libraries**:
    - [`DTolm/VkFFT` (Multi-Backend Vulkan/CUDA/HIP/OpenCL/Level Zero/Metal FFT Library)](https://github.com/DTolm/VkFFT)
    - [`larsjoost/wgsl-fft` (`wgsl-fft` crate)](https://github.com/larsjoost/wgsl-fft) | [`eugenehp/gpu-fft` (`gpu-fft` CubeCL crate)](https://github.com/eugenehp/gpu-fft)
    - [`clMathLibraries/clFFT` (Legacy OpenCL FFT, last release v2.12.2 in 2016)](https://github.com/clMathLibraries/clFFT)
