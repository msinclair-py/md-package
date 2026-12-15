# `gpu-smoke-check`

Standalone, zero-Python Rust (`wgpu 31.0.1` / `naga 31.0.1`) verification binary for [Run batched GPU smoke check on NVIDIA and Intel hardware via SSH](https://github.com/msinclair-py/md-package/issues/6), exercising the five candidate Stage 1 GPU numerical and feature gates:

1. **Adapter & Feature Gate**: Enumerates `Vulkan` and `Metal` adapters, logs device/driver metadata and `AdapterInfo::subgroup_min_size..subgroup_max_size`, and checks `SHADER_INT64` + `SHADER_INT64_ATOMIC_ALL_OPS` + `SUBGROUP` on hardware Vulkan (`SUBGROUP` on Apple Silicon Metal).
2. **High-Contention Fixed-Point Bit-Identity**: Accumulates `102,400` mixed-magnitude synthetic pair forces ($10^{-5}$ to $10^4\ \text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$) across `64` atoms plus a single global scalar potential-energy slot using $2^{32}$-scaled signed 64-bit fixed-point arithmetic; asserts `0-ULP` bit-for-bit `i64` equality against host `i64` across `SplitU32CarryAtomic` (`Vulkan` + `Metal`) and `NativeU64Atomic` (`Vulkan`) and `< 1e-6` relative error vs. host `f64`.
3. **`DF64` + Split-Coordinate FMA Contraction Guard**: Runs `1,000` steps of `32` stiff 3D harmonic-tethered rigid water molecules with analytic `SETTLE` position and velocity projection in `DF64` (`vec2<f32>`) at a `50 nm` split-coordinate (`posq` + `posq_correction`) offset, asserting `< 1e-11` coordinate relative error, `< 1e-11 nm` RMS trajectory error, and `< 1e-11` `SETTLE` bond-length relative error vs. IEEE-754 `f64`. Uses a runtime-uniform `bitcast` barrier (`opaque_f32`) to defeat Metal default `-ffast-math` algebraic reassociation (`hardware-fma` on hardware GPUs, Veltkamp-Dekker `4097.0` 12-bit splitting on `lavapipe` CPU software Vulkan).
4. **Subgroup Reduction & Shuffle Probe**: Dispatches `Features::SUBGROUP` (`@builtin(subgroup_size)`, `subgroupAdd`, `subgroupShuffleXor`) workgroup reductions without `enable subgroups;` (rejected by `naga 31`) and asserts `0-ULP` agreement against `var<workgroup>` shared-memory and host reductions across `SIMD8` (`lavapipe`) and `SIMD32` (`NVIDIA` / `Apple Metal`).
5. **3D Stockham LUT FFT + `i32` Charge-Spread Round-Trip**: Spreads `4,096` synthetic charges via $2^{24}$-scaled `atomic<i32>` B-splines onto a `42 × 40 × 36` smooth-radix (`2, 3, 4, 5, 7`) grid (asserting `0-ULP` shuffled-atom order independence) and executes a device-resident pure-WGSL Stockham 3D `R2C -> C2R` pencil FFT with host-precomputed `f64 -> f32` twiddle LUTs, asserting `< 5e-6` max normalized round-trip error.

## Usage

```bash
cargo test
cargo run --release -- --json-out report.json --md-out report.md
```

## Recorded Hardware Artifacts (`results/`)

- `results/macos-apple-m4-max-metal.{md,json}` — Apple M4 Max (`Metal`, `5/5 PASS`)
- `results/linux-nvidia-v100-and-lavapipe-lambda1.{md,json}` — NVIDIA `Tesla V100-SXM2-32GB` (`Vulkan 550.163.01`, `5/5 PASS`) + Linux `lavapipe` (`llvmpipe`, `Mesa 23.2.1`, `SIMD8`, `5/5 PASS`) on `lambda1`
- `results/aurora-ponte-vecchio-compute-node.log` — ALCF Aurora compute node `x4504c0s2b0n0` (`6 × Intel Data Center GPU Max 1550` / 12 tiles Ponte Vecchio `0x8086:0x0bd6`, PBS `debug` job `9209432`), capturing absence of system Vulkan ICDs and `Mesa 26.3.2` `mesa-anv` rejection (`MESA: warning: Driver does not support the 0xbd6 PCI ID`) alongside full Level Zero (`1.6.33578+77`) and OpenCL (`25.18.33578.77`) enumeration
