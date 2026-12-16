//! Pure-Rust runtime-`dlopen`ed OpenCL 2.1+/3.0 `clCreateProgramWithIL` compute backend.
//!
//! Used exclusively in headless Linux CI (`PoCL`) to compile and execute the exact
//! `ZE_MODULE_FORMAT_IL_SPIRV` (`OpCapability Kernel`, `Physical64 OpenCL`, `OpenCL.std`)
//! bytecode emitted by `crate::kernel_spirv` without requiring physical Intel GPU silicon.

use std::ffi::{CString, c_char, c_void};
use std::ptr::{null, null_mut};
use std::rc::Rc;

use libloading::Library;

use crate::gates::{BindingKind, ComputeDispatchBackend};
use crate::kernel_spirv::{KernelSpirvOptions, compile_wgsl_to_kernel_spirv};
use crate::report::DiscoveredAdapterSummary;

type ClInt = i32;
type ClUint = u32;
type ClUlong = u64;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClMem = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClEvent = *mut c_void;

const CL_SUCCESS: ClInt = 0;
const CL_TRUE: ClUint = 1;
const CL_DEVICE_TYPE_CPU: ClUlong = 1 << 1;
const CL_DEVICE_TYPE_GPU: ClUlong = 1 << 2;
const CL_DEVICE_TYPE_ALL: ClUlong = 0xFFFF_FFFF;

const CL_PLATFORM_VERSION: ClUint = 0x0901;
const CL_PLATFORM_NAME: ClUint = 0x0902;

const CL_DEVICE_TYPE: ClUint = 0x1000;
const CL_DEVICE_VENDOR_ID: ClUint = 0x1001;
const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DRIVER_VERSION: ClUint = 0x102D;
const CL_DEVICE_VERSION: ClUint = 0x102F;
const CL_DEVICE_EXTENSIONS: ClUint = 0x1030;
const CL_DEVICE_IL_VERSION: ClUint = 0x105B;

const CL_MEM_READ_WRITE: ClUlong = 1 << 0;
const CL_MEM_COPY_HOST_PTR: ClUlong = 1 << 5;
const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

struct ClApi {
    _lib: Library,
    cl_get_platform_ids: unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    cl_get_platform_info:
        unsafe extern "C" fn(ClPlatformId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    cl_get_device_ids:
        unsafe extern "C" fn(ClPlatformId, ClUlong, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    cl_get_device_info:
        unsafe extern "C" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    cl_create_context: unsafe extern "C" fn(
        *const isize,
        ClUint,
        *const ClDeviceId,
        *const c_void,
        *mut c_void,
        *mut ClInt,
    ) -> ClContext,
    cl_release_context: unsafe extern "C" fn(ClContext) -> ClInt,
    cl_create_command_queue:
        unsafe extern "C" fn(ClContext, ClDeviceId, ClUlong, *mut ClInt) -> ClCommandQueue,
    cl_release_command_queue: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
    cl_create_buffer:
        unsafe extern "C" fn(ClContext, ClUlong, usize, *mut c_void, *mut ClInt) -> ClMem,
    cl_release_mem_object: unsafe extern "C" fn(ClMem) -> ClInt,
    cl_enqueue_read_buffer: unsafe extern "C" fn(
        ClCommandQueue,
        ClMem,
        ClUint,
        usize,
        usize,
        *mut c_void,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    cl_enqueue_copy_buffer: unsafe extern "C" fn(
        ClCommandQueue,
        ClMem,
        ClMem,
        usize,
        usize,
        usize,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    cl_create_program_with_il:
        unsafe extern "C" fn(ClContext, *const c_void, usize, *mut ClInt) -> ClProgram,
    cl_build_program: unsafe extern "C" fn(
        ClProgram,
        ClUint,
        *const ClDeviceId,
        *const c_char,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    cl_get_program_build_info:
        unsafe extern "C" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    cl_release_program: unsafe extern "C" fn(ClProgram) -> ClInt,
    cl_create_kernel: unsafe extern "C" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    cl_release_kernel: unsafe extern "C" fn(ClKernel) -> ClInt,
    cl_set_kernel_arg: unsafe extern "C" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    cl_enqueue_nd_range_kernel: unsafe extern "C" fn(
        ClCommandQueue,
        ClKernel,
        ClUint,
        *const usize,
        *const usize,
        *const usize,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    cl_finish: unsafe extern "C" fn(ClCommandQueue) -> ClInt,
}

impl ClApi {
    fn load() -> Result<Self, String> {
        let candidates = ["libOpenCL.so.1", "libOpenCL.so"];
        let mut last_err = String::new();
        let mut loaded = None;
        for name in candidates {
            match unsafe { Library::new(name) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = format!("{name}: {e}"),
            }
        }
        let lib = loaded.ok_or_else(|| format!("OpenCL ICD loader not available ({last_err})"))?;

        macro_rules! sym {
            ($name:literal) => {
                unsafe {
                    *lib.get($name).map_err(|e| {
                        format!(
                            "missing OpenCL 2.1+ symbol {}: {e}",
                            String::from_utf8_lossy($name)
                        )
                    })?
                }
            };
        }

        Ok(Self {
            cl_get_platform_ids: sym!(b"clGetPlatformIDs\0"),
            cl_get_platform_info: sym!(b"clGetPlatformInfo\0"),
            cl_get_device_ids: sym!(b"clGetDeviceIDs\0"),
            cl_get_device_info: sym!(b"clGetDeviceInfo\0"),
            cl_create_context: sym!(b"clCreateContext\0"),
            cl_release_context: sym!(b"clReleaseContext\0"),
            cl_create_command_queue: sym!(b"clCreateCommandQueue\0"),
            cl_release_command_queue: sym!(b"clReleaseCommandQueue\0"),
            cl_create_buffer: sym!(b"clCreateBuffer\0"),
            cl_release_mem_object: sym!(b"clReleaseMemObject\0"),
            cl_enqueue_read_buffer: sym!(b"clEnqueueReadBuffer\0"),
            cl_enqueue_copy_buffer: sym!(b"clEnqueueCopyBuffer\0"),
            cl_create_program_with_il: sym!(b"clCreateProgramWithIL\0"),
            cl_build_program: sym!(b"clBuildProgram\0"),
            cl_get_program_build_info: sym!(b"clGetProgramBuildInfo\0"),
            cl_release_program: sym!(b"clReleaseProgram\0"),
            cl_create_kernel: sym!(b"clCreateKernel\0"),
            cl_release_kernel: sym!(b"clReleaseKernel\0"),
            cl_set_kernel_arg: sym!(b"clSetKernelArg\0"),
            cl_enqueue_nd_range_kernel: sym!(b"clEnqueueNDRangeKernel\0"),
            cl_finish: sym!(b"clFinish\0"),
            _lib: lib,
        })
    }

    fn platform_info_string(&self, plat: ClPlatformId, param: ClUint) -> String {
        let mut sz = 0usize;
        if unsafe { (self.cl_get_platform_info)(plat, param, 0, null_mut(), &mut sz) } != CL_SUCCESS
            || sz == 0
        {
            return String::new();
        }
        let mut buf = vec![0u8; sz];
        let _ = unsafe {
            (self.cl_get_platform_info)(plat, param, sz, buf.as_mut_ptr() as *mut c_void, null_mut())
        };
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .trim()
            .to_string()
    }

    fn device_info_string(&self, dev: ClDeviceId, param: ClUint) -> String {
        let mut sz = 0usize;
        if unsafe { (self.cl_get_device_info)(dev, param, 0, null_mut(), &mut sz) } != CL_SUCCESS
            || sz == 0
        {
            return String::new();
        }
        let mut buf = vec![0u8; sz];
        let _ =
            unsafe { (self.cl_get_device_info)(dev, param, sz, buf.as_mut_ptr() as *mut c_void, null_mut()) };
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .trim()
            .to_string()
    }
}

fn check_cl(op: &str, rc: ClInt) -> Result<(), String> {
    if rc == CL_SUCCESS {
        Ok(())
    } else {
        Err(format!("{op} failed with cl_int={rc}"))
    }
}

#[derive(Debug, Clone)]
pub struct OpenClIlDeviceInfo {
    pub device: ClDeviceId,
    pub platform_version: String,
    pub il_version: String,
    pub extensions: String,
    pub is_cpu: bool,
    pub summary: DiscoveredAdapterSummary,
}

pub struct OpenClIlRuntime {
    api: Rc<ClApi>,
    pub devices: Vec<OpenClIlDeviceInfo>,
}

impl OpenClIlRuntime {
    pub fn discover() -> Result<Self, String> {
        let api = Rc::new(ClApi::load()?);
        let mut num_plats = 0u32;
        if unsafe { (api.cl_get_platform_ids)(0, null_mut(), &mut num_plats) } != CL_SUCCESS
            || num_plats == 0
        {
            return Ok(Self {
                api,
                devices: Vec::new(),
            });
        }
        let mut plats = vec![null_mut(); num_plats as usize];
        check_cl("clGetPlatformIDs", unsafe {
            (api.cl_get_platform_ids)(num_plats, plats.as_mut_ptr(), null_mut())
        })?;

        let mut devices = Vec::new();
        for plat in plats {
            let platform_name = api.platform_info_string(plat, CL_PLATFORM_NAME);
            let platform_version = api.platform_info_string(plat, CL_PLATFORM_VERSION);

            let mut num_devs = 0u32;
            if unsafe { (api.cl_get_device_ids)(plat, CL_DEVICE_TYPE_ALL, 0, null_mut(), &mut num_devs) }
                != CL_SUCCESS
                || num_devs == 0
            {
                continue;
            }
            let mut devs = vec![null_mut(); num_devs as usize];
            if unsafe {
                (api.cl_get_device_ids)(plat, CL_DEVICE_TYPE_ALL, num_devs, devs.as_mut_ptr(), null_mut())
            } != CL_SUCCESS
            {
                continue;
            }

            for dev in devs {
                let name = api.device_info_string(dev, CL_DEVICE_NAME);
                let driver_ver = api.device_info_string(dev, CL_DRIVER_VERSION);
                let dev_ver = api.device_info_string(dev, CL_DEVICE_VERSION);
                let exts = api.device_info_string(dev, CL_DEVICE_EXTENSIONS);
                let il_ver = api.device_info_string(dev, CL_DEVICE_IL_VERSION);

                let mut dev_type: ClUlong = 0;
                let _ = unsafe {
                    (api.cl_get_device_info)(
                        dev,
                        CL_DEVICE_TYPE,
                        std::mem::size_of::<ClUlong>(),
                        &mut dev_type as *mut ClUlong as *mut c_void,
                        null_mut(),
                    )
                };
                let mut vendor_id: ClUint = 0;
                let _ = unsafe {
                    (api.cl_get_device_info)(
                        dev,
                        CL_DEVICE_VENDOR_ID,
                        std::mem::size_of::<ClUint>(),
                        &mut vendor_id as *mut ClUint as *mut c_void,
                        null_mut(),
                    )
                };

                let supports_spirv_il = il_ver.contains("SPIR-V") || exts.contains("cl_khr_il_program");
                if !supports_spirv_il {
                    continue;
                }

                let is_cpu = (dev_type & CL_DEVICE_TYPE_CPU) != 0;
                let is_gpu = (dev_type & CL_DEVICE_TYPE_GPU) != 0;
                let has_u64_atomics = exts.contains("cl_khr_int64_base_atomics");
                let has_subgroups = exts.contains("cl_khr_subgroups") || exts.contains("cl_intel_subgroups");
                let has_fp64 = exts.contains("cl_khr_fp64");

                let summary = DiscoveredAdapterSummary {
                    name,
                    vendor_id,
                    device_id: 0,
                    device_type: if is_cpu {
                        "Cpu".to_string()
                    } else if is_gpu {
                        "DiscreteGpu".to_string()
                    } else {
                        "Other".to_string()
                    },
                    backend: "OpenCL-SPIRV-IL".to_string(),
                    driver: format!("{platform_name} {driver_ver}"),
                    driver_info: format!("{dev_ver} | IL: {il_ver}"),
                    min_subgroup_size: if has_subgroups { 8 } else { 1 },
                    max_subgroup_size: if has_subgroups { 64 } else { 1 },
                    shader_int64: true,
                    shader_int64_atomic_all_ops: has_u64_atomics,
                    shader_int64_atomic_min_max: exts.contains("cl_khr_int64_extended_atomics"),
                    shader_float32_atomic: exts.contains("cl_ext_float_atomics"),
                    shader_f64: has_fp64,
                    subgroup: has_subgroups,
                };

                devices.push(OpenClIlDeviceInfo {
                    device: dev,
                    platform_version: platform_version.clone(),
                    il_version: il_ver,
                    extensions: exts,
                    is_cpu,
                    summary,
                });
            }
        }

        Ok(Self { api, devices })
    }

    pub fn open_device(&self, device_index: usize) -> Result<OpenClIlDispatchBackend, String> {
        let dev = self.devices.get(device_index).ok_or_else(|| {
            format!(
                "OpenCL-IL device_index {device_index} out of range (discovered={})",
                self.devices.len()
            )
        })?;
        OpenClIlDispatchBackend::new(Rc::clone(&self.api), dev.clone())
    }
}

pub struct ClBufferObj {
    api: Rc<ClApi>,
    mem: ClMem,
    size: usize,
}

impl Drop for ClBufferObj {
    fn drop(&mut self) {
        if !self.mem.is_null() {
            let _ = unsafe { (self.api.cl_release_mem_object)(self.mem) };
        }
    }
}

pub struct ClCompiledKernel {
    api: Rc<ClApi>,
    program: ClProgram,
    kernel: ClKernel,
    workgroup_size: [u32; 3],
}

impl Drop for ClCompiledKernel {
    fn drop(&mut self) {
        if !self.kernel.is_null() {
            let _ = unsafe { (self.api.cl_release_kernel)(self.kernel) };
        }
        if !self.program.is_null() {
            let _ = unsafe { (self.api.cl_release_program)(self.program) };
        }
    }
}

pub struct OpenClIlDispatchBackend {
    api: Rc<ClApi>,
    pub dev: OpenClIlDeviceInfo,
    context: ClContext,
    queue: ClCommandQueue,
}

impl OpenClIlDispatchBackend {
    fn new(api: Rc<ClApi>, dev: OpenClIlDeviceInfo) -> Result<Self, String> {
        let mut err = 0;
        let dev_handle = dev.device;
        let context = unsafe {
            (api.cl_create_context)(null(), 1, &dev_handle, null(), null_mut(), &mut err)
        };
        check_cl("clCreateContext", err)?;
        if context.is_null() {
            return Err("clCreateContext returned null".to_string());
        }

        let queue = unsafe { (api.cl_create_command_queue)(context, dev_handle, 0, &mut err) };
        if let Err(e) = check_cl("clCreateCommandQueue", err) {
            let _ = unsafe { (api.cl_release_context)(context) };
            return Err(e);
        }

        Ok(Self {
            api,
            dev,
            context,
            queue,
        })
    }

    fn build_program_from_spirv(&self, label: &str, spv_bytes: &[u8]) -> Result<ClProgram, String> {
        let mut err = 0;
        let program = unsafe {
            (self.api.cl_create_program_with_il)(
                self.context,
                spv_bytes.as_ptr() as *const c_void,
                spv_bytes.len(),
                &mut err,
            )
        };
        check_cl(&format!("{label}: clCreateProgramWithIL"), err)?;

        let dev_handle = self.dev.device;
        let empty_opts = CString::new("").unwrap();
        let build_rc = unsafe {
            (self.api.cl_build_program)(
                program,
                1,
                &dev_handle,
                empty_opts.as_ptr(),
                null(),
                null_mut(),
            )
        };
        if build_rc != CL_SUCCESS {
            let mut log_sz = 0usize;
            let _ = unsafe {
                (self.api.cl_get_program_build_info)(
                    program,
                    dev_handle,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    null_mut(),
                    &mut log_sz,
                )
            };
            let mut log_buf = vec![0u8; log_sz.max(1)];
            let _ = unsafe {
                (self.api.cl_get_program_build_info)(
                    program,
                    dev_handle,
                    CL_PROGRAM_BUILD_LOG,
                    log_buf.len(),
                    log_buf.as_mut_ptr() as *mut c_void,
                    null_mut(),
                )
            };
            let _ = unsafe { (self.api.cl_release_program)(program) };
            let log_str = String::from_utf8_lossy(&log_buf).trim_end_matches('\0').to_string();
            return Err(format!("{label}: clBuildProgram failed ({build_rc}):\n{log_str}"));
        }
        Ok(program)
    }
}

impl Drop for OpenClIlDispatchBackend {
    fn drop(&mut self) {
        if !self.queue.is_null() {
            let _ = unsafe { (self.api.cl_finish)(self.queue) };
            let _ = unsafe { (self.api.cl_release_command_queue)(self.queue) };
        }
        if !self.context.is_null() {
            let _ = unsafe { (self.api.cl_release_context)(self.context) };
        }
    }
}

impl ComputeDispatchBackend for OpenClIlDispatchBackend {
    type Buffer = ClBufferObj;
    type Kernel = ClCompiledKernel;

    fn create_buffer_init(
        &mut self,
        _label: &str,
        contents: &[u8],
        _is_uniform: bool,
    ) -> Result<Self::Buffer, String> {
        let size = contents.len().max(4);
        let mut padded = vec![0u8; size];
        padded[..contents.len()].copy_from_slice(contents);
        let mut err = 0;
        let mem = unsafe {
            (self.api.cl_create_buffer)(
                self.context,
                CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                size,
                padded.as_mut_ptr() as *mut c_void,
                &mut err,
            )
        };
        check_cl("clCreateBuffer(init)", err)?;
        Ok(ClBufferObj {
            api: Rc::clone(&self.api),
            mem,
            size,
        })
    }

    fn create_buffer_zeroed(&mut self, label: &str, size: usize) -> Result<Self::Buffer, String> {
        let zeros = vec![0u8; size.max(4)];
        self.create_buffer_init(label, &zeros, false)
    }

    fn copy_buffer(&mut self, src: &Self::Buffer, dst: &Self::Buffer, size: usize) -> Result<(), String> {
        if size > src.size || size > dst.size {
            return Err(format!("copy_buffer size {size} exceeds cl_mem allocation"));
        }
        check_cl("clEnqueueCopyBuffer", unsafe {
            (self.api.cl_enqueue_copy_buffer)(
                self.queue,
                src.mem,
                dst.mem,
                0,
                0,
                size,
                0,
                null(),
                null_mut(),
            )
        })
    }

    fn read_buffer(&mut self, src: &Self::Buffer, size: usize) -> Result<Vec<u8>, String> {
        if size > src.size {
            return Err(format!("read_buffer size {size} exceeds cl_mem allocation"));
        }
        let mut out = vec![0u8; size];
        check_cl("clEnqueueReadBuffer", unsafe {
            (self.api.cl_enqueue_read_buffer)(
                self.queue,
                src.mem,
                CL_TRUE,
                0,
                size,
                out.as_mut_ptr() as *mut c_void,
                0,
                null(),
                null_mut(),
            )
        })?;
        Ok(out)
    }

    fn compile_kernel(
        &mut self,
        label: &str,
        wgsl: &str,
        entry_point: &str,
        bindings: &[BindingKind],
        subgroup_size_override: Option<u32>,
    ) -> Result<Self::Kernel, String> {
        let expected_bindings = bindings.len();
        let spv = compile_wgsl_to_kernel_spirv(
            label,
            wgsl,
            KernelSpirvOptions {
                subgroup_size: subgroup_size_override,
                uniform_group_reduce: false,
            },
        )?;
        let ep_meta = spv
            .entry_points
            .iter()
            .find(|e| e.name == entry_point)
            .ok_or_else(|| format!("{label}: entry point '{entry_point}' not found"))?
            .clone();
        if ep_meta.num_bindings != expected_bindings {
            return Err(format!(
                "{label}: expected {expected_bindings} bindings, found {}",
                ep_meta.num_bindings
            ));
        }

        let program = match self.build_program_from_spirv(label, spv.as_bytes()) {
            Ok(p) => p,
            Err(e)
                if spv.uses_subgroups && e.contains("sub_group_non_uniform_reduce_") =>
            {
                // PoCL 6.0 (LLVM 15, SPIR-V 1.2) exports uniform `cl_khr_subgroups`
                // `sub_group_reduce_add` (`OpGroupIAdd`/`OpGroupFAdd`) rather than OpenCL 3.0
                // `sub_group_non_uniform_reduce_add` (`OpGroupNonUniformIAdd`/`FAdd`).
                let fallback_spv = compile_wgsl_to_kernel_spirv(
                    label,
                    wgsl,
                    KernelSpirvOptions {
                        subgroup_size: subgroup_size_override,
                        uniform_group_reduce: true,
                    },
                )?;
                self.build_program_from_spirv(label, fallback_spv.as_bytes())?
            }
            Err(e) => return Err(e),
        };

        let mut err = 0;
        let c_entry = CString::new(entry_point).map_err(|e| e.to_string())?;
        let kernel = unsafe { (self.api.cl_create_kernel)(program, c_entry.as_ptr(), &mut err) };
        if let Err(e) = check_cl(&format!("{label}: clCreateKernel"), err) {
            let _ = unsafe { (self.api.cl_release_program)(program) };
            return Err(e);
        }

        Ok(ClCompiledKernel {
            api: Rc::clone(&self.api),
            program,
            kernel,
            workgroup_size: ep_meta.workgroup_size,
        })
    }

    fn dispatch_kernel(
        &mut self,
        kernel: &Self::Kernel,
        buffers: &[&Self::Buffer],
        workgroup_count: [u32; 3],
    ) -> Result<(), String> {
        for (idx, buf) in buffers.iter().enumerate() {
            let mem_handle = buf.mem;
            check_cl("clSetKernelArg", unsafe {
                (self.api.cl_set_kernel_arg)(
                    kernel.kernel,
                    idx as u32,
                    std::mem::size_of::<ClMem>(),
                    &mem_handle as *const ClMem as *const c_void,
                )
            })?;
        }
        let local: [usize; 3] = [
            kernel.workgroup_size[0] as usize,
            kernel.workgroup_size[1] as usize,
            kernel.workgroup_size[2] as usize,
        ];
        let global: [usize; 3] = [
            (workgroup_count[0] as usize) * local[0],
            (workgroup_count[1] as usize) * local[1],
            (workgroup_count[2] as usize) * local[2],
        ];
        check_cl("clEnqueueNDRangeKernel", unsafe {
            (self.api.cl_enqueue_nd_range_kernel)(
                self.queue,
                kernel.kernel,
                3,
                null(),
                global.as_ptr(),
                local.as_ptr(),
                0,
                null(),
                null_mut(),
            )
        })?;
        // Synchronize before returning so subsequent `clSetKernelArg` calls reusing the same
        // `cl_kernel` handle (e.g. Gate 5's 4 C2C FFT pencil passes) never race `PoCL`'s async worker queue.
        check_cl("clFinish(dispatch)", unsafe { (self.api.cl_finish)(self.queue) })
    }

    fn flush_and_sync(&mut self) -> Result<(), String> {
        check_cl("clFinish", unsafe { (self.api.cl_finish)(self.queue) })
    }
}
