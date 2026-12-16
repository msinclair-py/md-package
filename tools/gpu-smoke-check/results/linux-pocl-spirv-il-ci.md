# `gpu-smoke-check` Report (`PASS`)

- **Host**: `aurora-uan-0009` (`linux/x86_64`)
- **`wgpu` version**: `31.0.1`
- **Discovered adapters**: 1

## PASS — `cpu-skylake-avx512-Intel(R) Xeon(R) Gold 5320 CPU @ 2.20GHz` (`OpenCL-SPIRV-IL`, `Cpu`)

- **Role**: `linux-pocl-spirv-il-ci` | **Device**: `0x10006:0x0000` (`Cpu`)
- **Driver**: `Portable Computing Language 6.0` (`OpenCL 3.0 PoCL HSTR: cpu-x86_64-conda-linux-gnu-skylake-avx512 | IL: SPIR-V_1.2 SPIR-V_1.1 SPIR-V_1.0`)
- **Subgroup limits**: `min_subgroup_size = 8`, `max_subgroup_size = 64`
- **Features**: `SHADER_INT64=true`, `SHADER_INT64_ATOMIC_ALL_OPS=true`, `SUBGROUP=true`, `SHADER_FLOAT32_ATOMIC=true`, `SHADER_F64=true`

| Gate | Check | Verdict | Time (ms) | Summary |
| :--- | :--- | :---: | ---: | :--- |
| 1 | **OpenCL SPIR-V IL & spirv-val CI Gate** | `PASS` | 1745.37 | OpenCL-SPIRV-IL platform='OpenCL 3.0 PoCL 6.0  Linux, Release, RELOC, SPIR-V, LLVM 15.0.7, SLEEF, DISTRO, REMOTE, CUDA, POCL_DEBUG', il='SPIR-V_1.2 SPIR-V_1.1 SPIR-V_1.0', u64_atomics=true, subgroups=true, spirv_val='SPIRV-Tools 2026.4 2026.4, 2 (12/12 modules valid)' |
| 2 | **High-Contention Fixed-Point Bit-Identity** | `PASS` | 879.26 | pairs=102400, split_u32_ulp=0, native_u64=executed (ulp=0, cross_ulp=0), rel_err_vs_f64=1.700e-15 |
| 3 | **DF64 Contraction Guard & Startup Precision Self-Test** | `PASS` | 362.07 | probe=PASS (dekker-split-4097, sum_err=0.00e0), steps=1000 @ 50nm, coord_rel_err=4.878e-14, abs_rms_nm=4.225e-12, settle_rel_err=1.469e-12 |
| 4 | **Subgroup Reduction, Shuffle & SubgroupSize Pinning Probe** | `PASS` | 1591.14 | modes=[default->runtime=256(1sgs), pinned(16)->runtime=16(16sgs), pinned(32)->runtime=32(8sgs)], IAdd_0ULP=true, FAdd_0ULP=true, ShuffleXor_0ULP=true |
| 5 | **3D Stockham LUT FFT + i32 Charge-Spread Round-Trip** | `PASS` | 2884.06 | grid=42x40x36 (radices 2,3,4,5,7), i32_shuffle_ulp=0, fft_roundtrip_err=2.256e-7, e2e_vs_host_err=3.760e-7 |

