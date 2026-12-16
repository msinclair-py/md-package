# `gpu-smoke-check` Report (`PASS`)

- **Host**: `Matts-MacBook-Pro-4.local` (`macos/aarch64`)
- **`wgpu` version**: `31.0.1`
- **Discovered adapters**: 1

## PASS — `Apple M4 Max` (`Metal`, `IntegratedGpu`)

- **Role**: `apple-metal-local` | **Device**: `0x0000:0x0000` (`IntegratedGpu`)
- **Driver**: `` (``)
- **Subgroup limits**: `min_subgroup_size = 4`, `max_subgroup_size = 64`
- **Features**: `SHADER_INT64=true`, `SHADER_INT64_ATOMIC_ALL_OPS=false`, `SUBGROUP=true`, `SHADER_FLOAT32_ATOMIC=true`, `SHADER_F64=false`

| Gate | Check | Verdict | Time (ms) | Summary |
| :--- | :--- | :---: | ---: | :--- |
| 1 | **Adapter & Feature Gate** | `PASS` | 0.02 | backend=Metal, driver=' ()', subgroup=4..64, int64=true, u64_atomic_all=false, subgroup_feat=true |
| 2 | **High-Contention Fixed-Point Bit-Identity** | `PASS` | 10.21 | pairs=102400, split_u32_ulp=0, native_u64=not-applicable-on-backend (ulp=0, cross_ulp=0), rel_err_vs_f64=1.700e-15 |
| 3 | **DF64 Contraction Guard & Startup Precision Self-Test** | `PASS` | 63.79 | probe=PASS (hardware-fma, sum_err=0.00e0), steps=1000 @ 50nm, coord_rel_err=4.324e-14, abs_rms_nm=3.744e-12, settle_rel_err=2.003e-12 |
| 4 | **Subgroup Reduction, Shuffle & SubgroupSize Pinning Probe** | `PASS` | 3.16 | modes=[default->runtime=32(8sgs)], IAdd_0ULP=true, FAdd_0ULP=true, ShuffleXor_0ULP=true |
| 5 | **3D Stockham LUT FFT + i32 Charge-Spread Round-Trip** | `PASS` | 327.90 | grid=42x40x36 (radices 2,3,4,5,7), i32_shuffle_ulp=0, fft_roundtrip_err=1.504e-7, e2e_vs_host_err=3.911e-6 |

