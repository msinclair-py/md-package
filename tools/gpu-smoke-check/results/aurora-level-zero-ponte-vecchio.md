# `gpu-smoke-check` Report (`PASS`)

- **Host**: `x4111c7s3b0n0` (`linux/x86_64`)
- **`wgpu` version**: `31.0.1`
- **Discovered adapters**: 12

## PASS — `Intel(R) Data Center GPU Max 1550` (`LevelZero`, `DiscreteGpu`)

- **Role**: `intel-level-zero-primary` | **Device**: `0x8086:0x0bd6` (`DiscreteGpu`)
- **Driver**: `Intel Level Zero 17007402` (`API 1.6, SPIR-V 1.3, tile #0 (uuid=213074ac31c2)`)
- **Subgroup limits**: `min_subgroup_size = 16`, `max_subgroup_size = 32`
- **Features**: `SHADER_INT64=true`, `SHADER_INT64_ATOMIC_ALL_OPS=true`, `SUBGROUP=true`, `SHADER_FLOAT32_ATOMIC=false`, `SHADER_F64=true`

| Gate | Check | Verdict | Time (ms) | Summary |
| :--- | :--- | :---: | ---: | :--- |
| 1 | **Level Zero Adapter, Single-Tile Affinity & Feature Gate** | `PASS` | 241.39 | LevelZero API 1.6, driver=17007402, tiles_visible=12, bound_tile=#0 (uuid=213074ac31c2), queue=immediate-in-order-async, sg=[16,32], u64_atomics=true, affinity_mask=true |
| 2 | **High-Contention Fixed-Point Bit-Identity** | `PASS` | 116.37 | pairs=102400, split_u32_ulp=0, native_u64=executed (ulp=0, cross_ulp=0), rel_err_vs_f64=1.700e-15 |
| 3 | **DF64 Contraction Guard & Startup Precision Self-Test** | `PASS` | 2455.68 | probe=PASS (hardware-fma, sum_err=0.00e0), steps=1000 @ 50nm, coord_rel_err=3.676e-14, abs_rms_nm=3.183e-12, settle_rel_err=1.906e-12 |
| 4 | **Subgroup Reduction, Shuffle & SubgroupSize Pinning Probe** | `PASS` | 139.96 | modes=[pinned(16)->runtime=16(16sgs), pinned(32)->runtime=32(8sgs)], IAdd_0ULP=true, FAdd_0ULP=true, ShuffleXor_0ULP=true |
| 5 | **3D Stockham LUT FFT + i32 Charge-Spread Round-Trip** | `PASS` | 779.67 | grid=42x40x36 (radices 2,3,4,5,7), i32_shuffle_ulp=0, fft_roundtrip_err=1.504e-7, e2e_vs_host_err=2.689e-6 |

