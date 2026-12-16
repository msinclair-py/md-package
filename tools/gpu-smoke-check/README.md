# `gpu-smoke-check`

Standalone, zero-Python, zero-C/C++-toolchain Rust verification binary for [Run batched GPU smoke check on NVIDIA and Intel hardware via SSH](https://github.com/msinclair-py/md-package/issues/6) and [Run Level Zero Kernel-SPIR-V GPU smoke check on PoCL and ALCF Aurora via SSH](https://github.com/msinclair-py/md-package/issues/10).

Every kernel is authored once in modular WGSL (`naga 31.0.1`) and executed identically across three runtime backends behind a 7-method `ComputeDispatchBackend` seam (`src/gates.rs`):

- **Direct Intel Level Zero (`src/level_zero.rs` + `src/kernel_spirv.rs`)**: Runtime `dlopen("libze_loader.so.1")` backend driving leaf GPU tiles via in-order immediate command lists (`zeCommandListCreateImmediate`), Unified Shared Memory (`zeMemAllocDevice` / `zeMemAllocHost`), and pure-Rust `naga::Module` → Khronos `Kernel`-capability SPIR-V (`ZE_MODULE_FORMAT_IL_SPIRV`, `Physical64 OpenCL`, `OpenCL.std`, `OpDecorate FPFastMathMode None`, `OpExecutionMode SubgroupSize 16`/`32`).
- **OpenCL SPIR-V IL (`src/opencl_il.rs`)**: Runtime `dlopen("libOpenCL.so.1")` `clCreateProgramWithIL` backend executing the exact `ZE_MODULE_FORMAT_IL_SPIRV` bytecode in headless Linux CI (`PoCL 6.0` + `spirv-val`, `Intel OpenCL`).
- **`wgpu 31.0.1` (`Metal` / `Vulkan` / `Lavapipe`)**: Consumes the same WGSL modules directly across Apple Silicon `Metal`, NVIDIA `Vulkan`, and headless Linux `Lavapipe`.

## Five Verification Gates

1. **Adapter, Single-Tile Affinity & `spirv-val` Gate**: Enumerates leaf GPU tiles / adapters, verifies single-tile binding on multi-tile Intel nodes via both `--device-index <N>` and `ZE_AFFINITY_MASK`, logs driver/API versions and subgroup widths (`16`, `32`), and validates all 12 emitted `ZE_MODULE_FORMAT_IL_SPIRV` module variants with `spirv-val` (`opencl2.2`, `spv1.3`, `spv1.4`) when installed.
2. **High-Contention Fixed-Point Bit-Identity**: Accumulates `102,400` mixed-magnitude synthetic pair forces ($10^{-5}$ to $10^4\ \text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$) across `64` atoms plus a single global scalar potential-energy slot using $2^{32}$-scaled signed 64-bit fixed-point arithmetic; executes both `SplitU32CarryAtomic` (`2×u32` carry) and `NativeU64Atomic` (`OpCapability Int64Atomics` / `SHADER_INT64_ATOMIC_ALL_OPS`) and asserts `0-ULP` bit-for-bit `i64` equality against host `i64` and between both paths (`< 1e-6` relative error vs. host `f64`).
3. **`DF64` Contraction Guard & Startup Precision Self-Test**: Runs a 1-element device-initialization `df64` micro-probe verifying `two_sum` anti-contraction (`opaque_f32` + `FPFastMathMode None`) and `two_prod` FMA fusion (`hardware-fma` on physical GPUs; Veltkamp-Dekker `4097.0` 12-bit splitting on CPU software backends `Lavapipe` / `PoCL`), followed by `1,000` steps of `32` stiff 3D harmonic-tethered rigid water molecules with delta-form `SETTLE` position and velocity projection in `DF64` at a `50 nm` split-coordinate (`posq` + `posq_correction`) offset (`< 1e-11` relative error vs. CPU `f64`).
4. **Subgroup Reduction, Shuffle & `SubgroupSize` Pinning Probe**: Dispatches `OpGroupNonUniformIAdd`/`FAdd` (`subgroupAdd`) and uniform-control-flow `OpGroupNonUniformShuffleXor` (`subgroupShuffleXor`) reductions, verifying `OpExecutionMode SubgroupSize 16` and `32` pinning on Intel Level Zero / OpenCL IL, recording runtime subgroup width, and asserting `0-ULP` match against `var<workgroup>` shared-memory and host reductions.
5. **3D Stockham LUT FFT + `i32` Charge-Spread Round-Trip**: Spreads `4,096` synthetic charges via $2^{24}$-scaled `atomic<i32>` order-4 B-splines onto a smooth-radix `42 × 40 × 36` (`2, 3, 4, 5, 7`) grid (asserting `0-ULP` shuffled-atom order independence) and executes a device-resident Stockham `R2C -> C2R` 3D pencil FFT with host-precomputed `f64 -> f32` twiddle LUTs, asserting `< 5e-6` max normalized round-trip error.

## Usage

```bash
cargo test
cargo run --release -- --backend auto --json-out report.json --md-out report.md
cargo run --release -- --backend level-zero --device-index 7
ZE_AFFINITY_MASK=5 cargo run --release -- --backend level-zero
cargo run --release -- --backend opencl --json-out pocl.json --md-out pocl.md
cargo run --release -- --dump-spirv /tmp/kernel-spirv
```

## Recorded Hardware & CI Artifacts (`results/`)

- `results/aurora-level-zero-ponte-vecchio.{md,json}` & `results/aurora_level_zero_pbs.log` — ALCF Aurora compute node `x4111c7s3b0n0` (`6 × Intel Data Center GPU Max 1550` / 12 Ponte Vecchio tiles `0x8086:0x0bd6`, `Intel Level Zero 1.6` driver `17007402`, `libigc2 2.11.43`, PBS `debug` job `9217267`, `5/5 PASS` across `--backend auto`, `--device-index 7`, and `ZE_AFFINITY_MASK=5`, plus `12/12` `spirv-val` validation)
- `results/linux-pocl-spirv-il-ci.{md,json}` — Headless Linux `PoCL 6.0` (`LLVM 15.0.7`, `clCreateProgramWithIL` + `SPIRV-Tools 2026.4` `12/12` `spirv-val`, `5/5 PASS`)
- `results/linux-intel-opencl-spirv-il.{md,json}` — Headless Linux `Intel(R) OpenCL 2026.21.6` (`SPIR-V_1.0..1.4` `clCreateProgramWithIL` + `12/12` `spirv-val`, `5/5 PASS`)
- `results/linux-nvidia-v100-and-lavapipe-lambda1.{md,json}` — NVIDIA `Tesla V100-SXM2-32GB` (`Vulkan 550.163.01`, `5/5 PASS`) + Linux `lavapipe` (`llvmpipe`, `Mesa 23.2.1`, `SIMD8`, `5/5 PASS`) on `lambda1`
- `results/macos-apple-m4-max-metal.{md,json}` — Apple M4 Max (`Metal`, `5/5 PASS`)
- `results/aurora-ponte-vecchio-compute-node.log` — Initial ALCF Aurora compute node `x4504c0s2b0n0` Vulkan-absence & Level Zero diagnostic log from [Run batched GPU smoke check on NVIDIA and Intel hardware via SSH](https://github.com/msinclair-py/md-package/issues/6)
