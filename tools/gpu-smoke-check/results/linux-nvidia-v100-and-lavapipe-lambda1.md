# `gpu-smoke-check` Report (`PASS`)

- **Host**: `lambda1` (`linux/x86_64`)
- **`wgpu` version**: `31.0.1`
- **Discovered adapters**: 9

## PASS — `Tesla V100-SXM2-32GB` (`Vulkan`, `DiscreteGpu`)

- **Role**: `nvidia-vulkan-primary` | **Device**: `0x10de:0x1db5` (`DiscreteGpu`)
- **Driver**: `NVIDIA` (`550.163.01`)
- **Subgroup limits**: `min_subgroup_size = 32`, `max_subgroup_size = 32`
- **Features**: `SHADER_INT64=true`, `SHADER_INT64_ATOMIC_ALL_OPS=true`, `SUBGROUP=true`, `SHADER_FLOAT32_ATOMIC=true`, `SHADER_F64=true`

| Gate | Check | Verdict | Time (ms) | Summary |
| :--- | :--- | :---: | ---: | :--- |
| 1 | **Adapter & Feature Gate** | `PASS` | 0.00 | backend=Vulkan, driver='NVIDIA (550.163.01)', subgroup=32..32, int64=true, u64_atomic_all=true, subgroup_feat=true |
| 2 | **High-Contention Fixed-Point Bit-Identity** | `PASS` | 40.97 | pairs=102400, split_u32_ulp=0, native_u64=executed (ulp=0, cross_ulp=0), rel_err_vs_f64=1.700e-15 |
| 3 | **DF64 + Split-Coordinate FMA Contraction Guard** | `PASS` | 2108.99 | steps=1000 @ 50nm (hardware-fma), coord_rel_err=5.338e-14, abs_rms_nm=4.623e-12, settle_rel_err=1.962e-12 |
| 4 | **Subgroup Reduction & Shuffle Probe** | `PASS` | 2.98 | runtime_subgroup_size=32 (8 sgs/wg), subgroupAdd_exact=true, subgroupShuffleXor_exact=true |
| 5 | **3D Stockham LUT FFT + i32 Charge-Spread Round-Trip** | `PASS` | 7.43 | grid=42x40x36 (radices 2,3,4,5,7), i32_shuffle_ulp=0, fft_roundtrip_err=2.256e-7, e2e_vs_host_err=2.764e-6 |

## PASS — `llvmpipe (LLVM 15.0.7, 256 bits)` (`Vulkan`, `Cpu`)

- **Role**: `linux-lavapipe-software-vulkan` | **Device**: `0x10005:0x0000` (`Cpu`)
- **Driver**: `llvmpipe` (`Mesa 23.2.1-1ubuntu3.1~22.04.4 (LLVM 15.0.7)`)
- **Subgroup limits**: `min_subgroup_size = 8`, `max_subgroup_size = 8`
- **Features**: `SHADER_INT64=true`, `SHADER_INT64_ATOMIC_ALL_OPS=true`, `SUBGROUP=true`, `SHADER_FLOAT32_ATOMIC=true`, `SHADER_F64=true`

| Gate | Check | Verdict | Time (ms) | Summary |
| :--- | :--- | :---: | ---: | :--- |
| 1 | **Adapter & Feature Gate** | `PASS` | 0.00 | backend=Vulkan, driver='llvmpipe (Mesa 23.2.1-1ubuntu3.1~22.04.4 (LLVM 15.0.7))', subgroup=8..8, int64=true, u64_atomic_all=true, subgroup_feat=true |
| 2 | **High-Contention Fixed-Point Bit-Identity** | `PASS` | 42.73 | pairs=102400, split_u32_ulp=0, native_u64=executed (ulp=0, cross_ulp=0), rel_err_vs_f64=1.700e-15 |
| 3 | **DF64 + Split-Coordinate FMA Contraction Guard** | `PASS` | 2343.69 | steps=1000 @ 50nm (dekker-split-4097), coord_rel_err=4.878e-14, abs_rms_nm=4.225e-12, settle_rel_err=1.469e-12 |
| 4 | **Subgroup Reduction & Shuffle Probe** | `PASS` | 10.95 | runtime_subgroup_size=8 (32 sgs/wg), subgroupAdd_exact=true, subgroupShuffleXor_exact=true |
| 5 | **3D Stockham LUT FFT + i32 Charge-Spread Round-Trip** | `PASS` | 82.89 | grid=42x40x36 (radices 2,3,4,5,7), i32_shuffle_ulp=0, fft_roundtrip_err=2.256e-7, e2e_vs_host_err=3.760e-7 |

