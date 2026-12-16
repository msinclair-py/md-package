//! Pure-Rust runtime-`dlopen`ed Intel Level Zero (`libze_loader.so.1`) compute backend.
//!
//! Zero build-time C/C++/SYCL/`icpx` headers or link dependencies: loads `libze_loader.so.1` via
//! `libloading` at runtime, enumerates leaf GPU tiles across both `FLAT` and `COMPOSITE`
//! `ZE_FLAT_DEVICE_HIERARCHY` modes, binds an in-order immediate command list
//! (`zeCommandListCreateImmediate`) + USM device/host memory (`zeMemAllocDevice` / `zeMemAllocHost`),
//! and compiles `naga::Module` -> `ZE_MODULE_FORMAT_IL_SPIRV` (`Kernel` SPIR-V) modules directly
//! through Intel `IGC` (`zeModuleCreate`).

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr::{null, null_mut};
use std::rc::Rc;

use libloading::Library;

use crate::gates::{BindingKind, ComputeDispatchBackend};
use crate::kernel_spirv::{KernelSpirvOptions, compile_wgsl_to_kernel_spirv};
use crate::report::DiscoveredAdapterSummary;

type ZeResult = u32;
type ZeDriverHandle = *mut c_void;
type ZeDeviceHandle = *mut c_void;
type ZeContextHandle = *mut c_void;
type ZeCommandListHandle = *mut c_void;
type ZeModuleHandle = *mut c_void;
type ZeModuleBuildLogHandle = *mut c_void;
type ZeKernelHandle = *mut c_void;
type ZeEventHandle = *mut c_void;

const ZE_RESULT_SUCCESS: ZeResult = 0;
const ZE_INIT_FLAG_GPU_ONLY: u32 = 1 << 0;
const ZE_DEVICE_TYPE_GPU: u32 = 1;
const ZE_DEVICE_PROPERTY_FLAG_INTEGRATED: u32 = 1 << 0;
const ZE_DEVICE_PROPERTY_FLAG_SUBDEVICE: u32 = 1 << 1;

const ZE_DEVICE_MODULE_FLAG_FP64: u32 = 1 << 1;
const ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS: u32 = 1 << 2;

const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1 << 0;
const ZE_COMMAND_QUEUE_FLAG_IN_ORDER: u32 = 1 << 1;
const ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS: u32 = 1;
const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: u32 = 0;
const ZE_MODULE_FORMAT_IL_SPIRV: u32 = 0;

const ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES: u32 = 0x1;
const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
const ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES: u32 = 0x4;
const ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES: u32 = 0x5;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x1b;
const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x1d;
const ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES: u32 = 0x1e;

#[repr(C)]
struct ZeDriverProperties {
    stype: u32,
    p_next: *mut c_void,
    uuid: [u8; 16],
    driver_version: u32,
}

#[repr(C)]
struct ZeDeviceProperties {
    stype: u32,
    p_next: *mut c_void,
    device_type: u32,
    vendor_id: u32,
    device_id: u32,
    flags: u32,
    subdevice_id: u32,
    core_clock_rate: u32,
    max_mem_alloc_size: u64,
    max_hardware_contexts: u32,
    max_command_queue_priority: u32,
    num_threads_per_eu: u32,
    physical_eu_simd_width: u32,
    num_eus_per_subslice: u32,
    num_subslices_per_slice: u32,
    num_slices: u32,
    timer_resolution: u64,
    timestamp_valid_bits: u32,
    kernel_timestamp_valid_bits: u32,
    uuid: [u8; 16],
    name: [u8; 256],
}

#[repr(C)]
struct ZeDeviceComputeProperties {
    stype: u32,
    p_next: *mut c_void,
    max_total_group_size: u32,
    max_group_size_x: u32,
    max_group_size_y: u32,
    max_group_size_z: u32,
    max_group_count_x: u32,
    max_group_count_y: u32,
    max_group_count_z: u32,
    max_shared_local_memory: u32,
    num_sub_group_sizes: u32,
    sub_group_sizes: [u32; 8],
}

#[repr(C)]
struct ZeDeviceModuleProperties {
    stype: u32,
    p_next: *mut c_void,
    spirv_version_supported: u32,
    flags: u32,
    fp16_flags: u32,
    fp32_flags: u32,
    fp64_flags: u32,
    max_arguments_size: u32,
    printf_buffer_size: u32,
    native_kernel_supported: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZeCommandQueueGroupProperties {
    stype: u32,
    p_next: *mut c_void,
    flags: u32,
    max_memory_fill_pattern_size: usize,
    num_queues: u32,
}

#[repr(C)]
struct ZeContextDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct ZeCommandQueueDesc {
    stype: u32,
    p_next: *const c_void,
    ordinal: u32,
    index: u32,
    flags: u32,
    mode: u32,
    priority: u32,
}

#[repr(C)]
struct ZeDeviceMemAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    ordinal: u32,
}

#[repr(C)]
struct ZeHostMemAllocDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct ZeModuleDesc {
    stype: u32,
    p_next: *const c_void,
    format: u32,
    input_size: usize,
    p_input_module: *const u8,
    p_build_flags: *const c_char,
    p_constants: *const c_void,
}

#[repr(C)]
struct ZeKernelDesc {
    stype: u32,
    p_next: *const c_void,
    flags: u32,
    p_kernel_name: *const c_char,
}

#[repr(C)]
struct ZeKernelProperties {
    stype: u32,
    p_next: *mut c_void,
    num_kernel_args: u32,
    required_group_size_x: u32,
    required_group_size_y: u32,
    required_group_size_z: u32,
    required_num_sub_groups: u32,
    required_subgroup_size: u32,
    max_subgroup_size: u32,
    max_num_subgroups: u32,
    local_mem_size: u32,
    private_mem_size: u32,
    spill_mem_size: u32,
    uuid: [u8; 16],
}

#[repr(C)]
struct ZeGroupCount {
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
}

struct ZeApi {
    _lib: Library,
    ze_init: unsafe extern "C" fn(u32) -> ZeResult,
    ze_driver_get: unsafe extern "C" fn(*mut u32, *mut ZeDriverHandle) -> ZeResult,
    ze_driver_get_api_version: unsafe extern "C" fn(ZeDriverHandle, *mut u32) -> ZeResult,
    ze_driver_get_properties: unsafe extern "C" fn(ZeDriverHandle, *mut ZeDriverProperties) -> ZeResult,
    ze_device_get: unsafe extern "C" fn(ZeDriverHandle, *mut u32, *mut ZeDeviceHandle) -> ZeResult,
    ze_device_get_sub_devices: unsafe extern "C" fn(ZeDeviceHandle, *mut u32, *mut ZeDeviceHandle) -> ZeResult,
    ze_device_get_properties: unsafe extern "C" fn(ZeDeviceHandle, *mut ZeDeviceProperties) -> ZeResult,
    ze_device_get_compute_properties:
        unsafe extern "C" fn(ZeDeviceHandle, *mut ZeDeviceComputeProperties) -> ZeResult,
    ze_device_get_module_properties:
        unsafe extern "C" fn(ZeDeviceHandle, *mut ZeDeviceModuleProperties) -> ZeResult,
    ze_device_get_command_queue_group_properties:
        unsafe extern "C" fn(ZeDeviceHandle, *mut u32, *mut ZeCommandQueueGroupProperties) -> ZeResult,
    ze_context_create:
        unsafe extern "C" fn(ZeDriverHandle, *const ZeContextDesc, *mut ZeContextHandle) -> ZeResult,
    ze_context_destroy: unsafe extern "C" fn(ZeContextHandle) -> ZeResult,
    ze_command_list_create_immediate: unsafe extern "C" fn(
        ZeContextHandle,
        ZeDeviceHandle,
        *const ZeCommandQueueDesc,
        *mut ZeCommandListHandle,
    ) -> ZeResult,
    ze_command_list_destroy: unsafe extern "C" fn(ZeCommandListHandle) -> ZeResult,
    ze_command_list_host_synchronize: unsafe extern "C" fn(ZeCommandListHandle, u64) -> ZeResult,
    ze_command_list_append_barrier:
        unsafe extern "C" fn(ZeCommandListHandle, ZeEventHandle, u32, *mut ZeEventHandle) -> ZeResult,
    ze_command_list_append_memory_copy: unsafe extern "C" fn(
        ZeCommandListHandle,
        *mut c_void,
        *const c_void,
        usize,
        ZeEventHandle,
        u32,
        *mut ZeEventHandle,
    ) -> ZeResult,
    ze_command_list_append_launch_kernel: unsafe extern "C" fn(
        ZeCommandListHandle,
        ZeKernelHandle,
        *const ZeGroupCount,
        ZeEventHandle,
        u32,
        *mut ZeEventHandle,
    ) -> ZeResult,
    ze_mem_alloc_device: unsafe extern "C" fn(
        ZeContextHandle,
        *const ZeDeviceMemAllocDesc,
        usize,
        usize,
        ZeDeviceHandle,
        *mut *mut c_void,
    ) -> ZeResult,
    ze_mem_alloc_host: unsafe extern "C" fn(
        ZeContextHandle,
        *const ZeHostMemAllocDesc,
        usize,
        usize,
        *mut *mut c_void,
    ) -> ZeResult,
    ze_mem_free: unsafe extern "C" fn(ZeContextHandle, *mut c_void) -> ZeResult,
    ze_module_create: unsafe extern "C" fn(
        ZeContextHandle,
        ZeDeviceHandle,
        *const ZeModuleDesc,
        *mut ZeModuleHandle,
        *mut ZeModuleBuildLogHandle,
    ) -> ZeResult,
    ze_module_destroy: unsafe extern "C" fn(ZeModuleHandle) -> ZeResult,
    ze_module_build_log_get_string:
        unsafe extern "C" fn(ZeModuleBuildLogHandle, *mut usize, *mut c_char) -> ZeResult,
    ze_module_build_log_destroy: unsafe extern "C" fn(ZeModuleBuildLogHandle) -> ZeResult,
    ze_kernel_create:
        unsafe extern "C" fn(ZeModuleHandle, *const ZeKernelDesc, *mut ZeKernelHandle) -> ZeResult,
    ze_kernel_destroy: unsafe extern "C" fn(ZeKernelHandle) -> ZeResult,
    ze_kernel_set_group_size: unsafe extern "C" fn(ZeKernelHandle, u32, u32, u32) -> ZeResult,
    ze_kernel_set_argument_value:
        unsafe extern "C" fn(ZeKernelHandle, u32, usize, *const c_void) -> ZeResult,
    ze_kernel_get_properties: unsafe extern "C" fn(ZeKernelHandle, *mut ZeKernelProperties) -> ZeResult,
}

impl ZeApi {
    fn load() -> Result<Self, String> {
        let candidates = ["libze_loader.so.1", "libze_loader.so"];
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
        let lib = loaded.ok_or_else(|| format!("Level Zero loader not available ({last_err})"))?;

        macro_rules! sym {
            ($name:literal) => {
                unsafe {
                    *lib.get($name)
                        .map_err(|e| format!("missing Level Zero symbol {}: {e}", String::from_utf8_lossy($name)))?
                }
            };
        }

        Ok(Self {
            ze_init: sym!(b"zeInit\0"),
            ze_driver_get: sym!(b"zeDriverGet\0"),
            ze_driver_get_api_version: sym!(b"zeDriverGetApiVersion\0"),
            ze_driver_get_properties: sym!(b"zeDriverGetProperties\0"),
            ze_device_get: sym!(b"zeDeviceGet\0"),
            ze_device_get_sub_devices: sym!(b"zeDeviceGetSubDevices\0"),
            ze_device_get_properties: sym!(b"zeDeviceGetProperties\0"),
            ze_device_get_compute_properties: sym!(b"zeDeviceGetComputeProperties\0"),
            ze_device_get_module_properties: sym!(b"zeDeviceGetModuleProperties\0"),
            ze_device_get_command_queue_group_properties: sym!(b"zeDeviceGetCommandQueueGroupProperties\0"),
            ze_context_create: sym!(b"zeContextCreate\0"),
            ze_context_destroy: sym!(b"zeContextDestroy\0"),
            ze_command_list_create_immediate: sym!(b"zeCommandListCreateImmediate\0"),
            ze_command_list_destroy: sym!(b"zeCommandListDestroy\0"),
            ze_command_list_host_synchronize: sym!(b"zeCommandListHostSynchronize\0"),
            ze_command_list_append_barrier: sym!(b"zeCommandListAppendBarrier\0"),
            ze_command_list_append_memory_copy: sym!(b"zeCommandListAppendMemoryCopy\0"),
            ze_command_list_append_launch_kernel: sym!(b"zeCommandListAppendLaunchKernel\0"),
            ze_mem_alloc_device: sym!(b"zeMemAllocDevice\0"),
            ze_mem_alloc_host: sym!(b"zeMemAllocHost\0"),
            ze_mem_free: sym!(b"zeMemFree\0"),
            ze_module_create: sym!(b"zeModuleCreate\0"),
            ze_module_destroy: sym!(b"zeModuleDestroy\0"),
            ze_module_build_log_get_string: sym!(b"zeModuleBuildLogGetString\0"),
            ze_module_build_log_destroy: sym!(b"zeModuleBuildLogDestroy\0"),
            ze_kernel_create: sym!(b"zeKernelCreate\0"),
            ze_kernel_destroy: sym!(b"zeKernelDestroy\0"),
            ze_kernel_set_group_size: sym!(b"zeKernelSetGroupSize\0"),
            ze_kernel_set_argument_value: sym!(b"zeKernelSetArgumentValue\0"),
            ze_kernel_get_properties: sym!(b"zeKernelGetProperties\0"),
            _lib: lib,
        })
    }
}

fn check_ze(op: &str, rc: ZeResult) -> Result<(), String> {
    if rc == ZE_RESULT_SUCCESS {
        Ok(())
    } else {
        Err(format!("{op} failed with ze_result_t=0x{rc:08x}"))
    }
}

fn format_uuid(uuid: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in uuid {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[derive(Debug, Clone)]
pub struct LevelZeroTileInfo {
    pub tile_index: usize,
    pub root_device_index: usize,
    pub is_subdevice: bool,
    pub subdevice_id: u32,
    pub driver: ZeDriverHandle,
    pub device: ZeDeviceHandle,
    pub uuid_hex: String,
    pub api_version_str: String,
    pub driver_version: u32,
    pub spirv_version_str: String,
    pub physical_eu_simd_width: u32,
    pub subgroup_sizes: Vec<u32>,
    pub summary: DiscoveredAdapterSummary,
}

pub struct LevelZeroRuntime {
    api: Rc<ZeApi>,
    pub tiles: Vec<LevelZeroTileInfo>,
}

impl LevelZeroRuntime {
    pub fn discover() -> Result<Self, String> {
        let api = Rc::new(ZeApi::load()?);
        let rc = unsafe { (api.ze_init)(ZE_INIT_FLAG_GPU_ONLY) };
        if rc != ZE_RESULT_SUCCESS {
            // Fall back to flags=0 if a driver rejects GPU_ONLY
            check_ze("zeInit(0)", unsafe { (api.ze_init)(0) })?;
        }

        let mut driver_count = 0u32;
        check_ze("zeDriverGet(count)", unsafe {
            (api.ze_driver_get)(&mut driver_count, null_mut())
        })?;
        if driver_count == 0 {
            return Ok(Self {
                api,
                tiles: Vec::new(),
            });
        }
        let mut drivers = vec![null_mut(); driver_count as usize];
        check_ze("zeDriverGet(handles)", unsafe {
            (api.ze_driver_get)(&mut driver_count, drivers.as_mut_ptr())
        })?;

        let mut tiles = Vec::new();
        let mut root_counter = 0usize;

        for drv in drivers {
            let mut api_ver = 0u32;
            let _ = unsafe { (api.ze_driver_get_api_version)(drv, &mut api_ver) };
            let api_version_str = format!("{}.{}", api_ver >> 16, api_ver & 0xFFFF);

            let mut drv_props = ZeDriverProperties {
                stype: ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES,
                p_next: null_mut(),
                uuid: [0; 16],
                driver_version: 0,
            };
            let _ = unsafe { (api.ze_driver_get_properties)(drv, &mut drv_props) };

            let mut dev_count = 0u32;
            if unsafe { (api.ze_device_get)(drv, &mut dev_count, null_mut()) } != ZE_RESULT_SUCCESS
                || dev_count == 0
            {
                continue;
            }
            let mut devs = vec![null_mut(); dev_count as usize];
            check_ze("zeDeviceGet(handles)", unsafe {
                (api.ze_device_get)(drv, &mut dev_count, devs.as_mut_ptr())
            })?;

            for root_dev in devs {
                let mut root_props: ZeDeviceProperties = unsafe { std::mem::zeroed() };
                root_props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                check_ze("zeDeviceGetProperties", unsafe {
                    (api.ze_device_get_properties)(root_dev, &mut root_props)
                })?;
                if root_props.device_type != ZE_DEVICE_TYPE_GPU {
                    continue;
                }

                let mut sub_count = 0u32;
                let _ = unsafe { (api.ze_device_get_sub_devices)(root_dev, &mut sub_count, null_mut()) };
                let leaf_handles: Vec<ZeDeviceHandle> = if sub_count > 0 {
                    let mut subs = vec![null_mut(); sub_count as usize];
                    check_ze("zeDeviceGetSubDevices", unsafe {
                        (api.ze_device_get_sub_devices)(root_dev, &mut sub_count, subs.as_mut_ptr())
                    })?;
                    subs
                } else {
                    vec![root_dev]
                };

                for leaf in leaf_handles {
                    let mut props: ZeDeviceProperties = unsafe { std::mem::zeroed() };
                    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                    check_ze("zeDeviceGetProperties(leaf)", unsafe {
                        (api.ze_device_get_properties)(leaf, &mut props)
                    })?;

                    let mut cprops: ZeDeviceComputeProperties = unsafe { std::mem::zeroed() };
                    cprops.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
                    check_ze("zeDeviceGetComputeProperties", unsafe {
                        (api.ze_device_get_compute_properties)(leaf, &mut cprops)
                    })?;

                    let mut mprops: ZeDeviceModuleProperties = unsafe { std::mem::zeroed() };
                    mprops.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
                    check_ze("zeDeviceGetModuleProperties", unsafe {
                        (api.ze_device_get_module_properties)(leaf, &mut mprops)
                    })?;

                    let raw_name = unsafe { CStr::from_ptr(props.name.as_ptr() as *const c_char) };
                    let name = raw_name.to_string_lossy().trim().to_string();
                    let sg_count = (cprops.num_sub_group_sizes as usize).min(8);
                    let mut sg_sizes: Vec<u32> = cprops.sub_group_sizes[..sg_count]
                        .iter()
                        .copied()
                        .filter(|&s| s > 0)
                        .collect();
                    sg_sizes.sort_unstable();

                    let min_sg = sg_sizes.first().copied().unwrap_or(props.physical_eu_simd_width);
                    let max_sg = sg_sizes.last().copied().unwrap_or(props.physical_eu_simd_width);
                    let spirv_ver = format!(
                        "{}.{}",
                        mprops.spirv_version_supported >> 16,
                        mprops.spirv_version_supported & 0xFFFF
                    );
                    let is_integrated = (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
                    let is_subdevice = (props.flags & ZE_DEVICE_PROPERTY_FLAG_SUBDEVICE) != 0;
                    let has_u64_atomics = (mprops.flags & ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS) != 0;
                    let has_fp64 = (mprops.flags & ZE_DEVICE_MODULE_FLAG_FP64) != 0;

                    let tile_index = tiles.len();
                    let uuid_hex = format_uuid(&props.uuid);
                    let summary = DiscoveredAdapterSummary {
                        name,
                        vendor_id: props.vendor_id,
                        device_id: props.device_id,
                        device_type: if is_integrated {
                            "IntegratedGpu".to_string()
                        } else {
                            "DiscreteGpu".to_string()
                        },
                        backend: "LevelZero".to_string(),
                        driver: format!("Intel Level Zero {}", drv_props.driver_version),
                        driver_info: format!(
                            "API {}, SPIR-V {}, tile #{tile_index} (uuid={})",
                            api_version_str,
                            spirv_ver,
                            &uuid_hex[..12]
                        ),
                        min_subgroup_size: min_sg,
                        max_subgroup_size: max_sg,
                        shader_int64: true,
                        shader_int64_atomic_all_ops: has_u64_atomics,
                        shader_int64_atomic_min_max: has_u64_atomics,
                        shader_float32_atomic: false,
                        shader_f64: has_fp64,
                        subgroup: !sg_sizes.is_empty(),
                    };

                    tiles.push(LevelZeroTileInfo {
                        tile_index,
                        root_device_index: root_counter,
                        is_subdevice,
                        subdevice_id: props.subdevice_id,
                        driver: drv,
                        device: leaf,
                        uuid_hex,
                        api_version_str: api_version_str.clone(),
                        driver_version: drv_props.driver_version,
                        spirv_version_str: spirv_ver,
                        physical_eu_simd_width: props.physical_eu_simd_width,
                        subgroup_sizes: sg_sizes,
                        summary,
                    });
                }
                root_counter += 1;
            }
        }

        Ok(Self { api, tiles })
    }

    pub fn open_tile(&self, tile_index: usize) -> Result<LevelZeroDispatchBackend, String> {
        let tile = self
            .tiles
            .get(tile_index)
            .ok_or_else(|| format!("Level Zero device_index {tile_index} out of range (visible tiles={})", self.tiles.len()))?;
        LevelZeroDispatchBackend::new(Rc::clone(&self.api), tile.clone())
    }
}

pub struct ZeUsmBuffer {
    api: Rc<ZeApi>,
    context: ZeContextHandle,
    dev_ptr: *mut c_void,
    size: usize,
}

impl Drop for ZeUsmBuffer {
    fn drop(&mut self) {
        if !self.dev_ptr.is_null() {
            let _ = unsafe { (self.api.ze_mem_free)(self.context, self.dev_ptr) };
        }
    }
}

pub struct ZeCompiledKernel {
    api: Rc<ZeApi>,
    module: ZeModuleHandle,
    kernel: ZeKernelHandle,
    workgroup_size: [u32; 3],
}

impl Drop for ZeCompiledKernel {
    fn drop(&mut self) {
        if !self.kernel.is_null() {
            let _ = unsafe { (self.api.ze_kernel_destroy)(self.kernel) };
        }
        if !self.module.is_null() {
            let _ = unsafe { (self.api.ze_module_destroy)(self.module) };
        }
    }
}

pub struct LevelZeroDispatchBackend {
    api: Rc<ZeApi>,
    pub tile: LevelZeroTileInfo,
    context: ZeContextHandle,
    cmd_list: ZeCommandListHandle,
    in_order_flag_active: bool,
}

impl LevelZeroDispatchBackend {
    fn new(api: Rc<ZeApi>, tile: LevelZeroTileInfo) -> Result<Self, String> {
        let ctx_desc = ZeContextDesc {
            stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
            p_next: null(),
            flags: 0,
        };
        let mut context: ZeContextHandle = null_mut();
        check_ze("zeContextCreate", unsafe {
            (api.ze_context_create)(tile.driver, &ctx_desc, &mut context)
        })?;

        // Find first compute-capable command queue group ordinal
        let mut qg_count = 0u32;
        check_ze("zeDeviceGetCommandQueueGroupProperties(count)", unsafe {
            (api.ze_device_get_command_queue_group_properties)(tile.device, &mut qg_count, null_mut())
        })?;
        let mut compute_ordinal = 0u32;
        if qg_count > 0 {
            let mut qgs = vec![
                ZeCommandQueueGroupProperties {
                    stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES,
                    p_next: null_mut(),
                    flags: 0,
                    max_memory_fill_pattern_size: 0,
                    num_queues: 0,
                };
                qg_count as usize
            ];
            check_ze("zeDeviceGetCommandQueueGroupProperties(list)", unsafe {
                (api.ze_device_get_command_queue_group_properties)(
                    tile.device,
                    &mut qg_count,
                    qgs.as_mut_ptr(),
                )
            })?;
            if let Some((ord, _)) = qgs
                .iter()
                .enumerate()
                .find(|(_, q)| (q.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0 && q.num_queues > 0)
            {
                compute_ordinal = ord as u32;
            }
        }

        // Prefer in-order asynchronous immediate command list (`ZE_COMMAND_QUEUE_FLAG_IN_ORDER`),
        // falling back cleanly to synchronous immediate mode if an older driver rejects IN_ORDER.
        let in_order_desc = ZeCommandQueueDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            p_next: null(),
            ordinal: compute_ordinal,
            index: 0,
            flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
            mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
        };
        let mut cmd_list: ZeCommandListHandle = null_mut();
        let rc_in_order = unsafe {
            (api.ze_command_list_create_immediate)(context, tile.device, &in_order_desc, &mut cmd_list)
        };
        let in_order_flag_active = if rc_in_order == ZE_RESULT_SUCCESS {
            true
        } else {
            let sync_desc = ZeCommandQueueDesc {
                stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                p_next: null(),
                ordinal: compute_ordinal,
                index: 0,
                flags: 0,
                mode: ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
                priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
            };
            if let Err(e) = check_ze("zeCommandListCreateImmediate", unsafe {
                (api.ze_command_list_create_immediate)(context, tile.device, &sync_desc, &mut cmd_list)
            }) {
                let _ = unsafe { (api.ze_context_destroy)(context) };
                return Err(e);
            }
            false
        };

        Ok(Self {
            api,
            tile,
            context,
            cmd_list,
            in_order_flag_active,
        })
    }

    pub fn immediate_queue_mode_label(&self) -> &'static str {
        if self.in_order_flag_active {
            "immediate-in-order-async"
        } else {
            "immediate-synchronous"
        }
    }

    fn alloc_host_staging(&self, size: usize) -> Result<*mut c_void, String> {
        let host_desc = ZeHostMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            p_next: null(),
            flags: 0,
        };
        let mut host_ptr: *mut c_void = null_mut();
        check_ze("zeMemAllocHost", unsafe {
            (self.api.ze_mem_alloc_host)(self.context, &host_desc, size.max(16), 64, &mut host_ptr)
        })?;
        Ok(host_ptr)
    }

    fn alloc_device_usm(&self, size: usize) -> Result<*mut c_void, String> {
        let dev_desc = ZeDeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: null(),
            flags: 0,
            ordinal: 0,
        };
        let mut dev_ptr: *mut c_void = null_mut();
        check_ze("zeMemAllocDevice", unsafe {
            (self.api.ze_mem_alloc_device)(
                self.context,
                &dev_desc,
                size.max(16),
                64,
                self.tile.device,
                &mut dev_ptr,
            )
        })?;
        Ok(dev_ptr)
    }
}

impl Drop for LevelZeroDispatchBackend {
    fn drop(&mut self) {
        if !self.cmd_list.is_null() {
            let _ = unsafe { (self.api.ze_command_list_host_synchronize)(self.cmd_list, u64::MAX) };
            let _ = unsafe { (self.api.ze_command_list_destroy)(self.cmd_list) };
        }
        if !self.context.is_null() {
            let _ = unsafe { (self.api.ze_context_destroy)(self.context) };
        }
    }
}

impl ComputeDispatchBackend for LevelZeroDispatchBackend {
    type Buffer = ZeUsmBuffer;
    type Kernel = ZeCompiledKernel;

    fn create_buffer_init(
        &mut self,
        _label: &str,
        contents: &[u8],
        _is_uniform: bool,
    ) -> Result<Self::Buffer, String> {
        let size = contents.len().max(4);
        let dev_ptr = self.alloc_device_usm(size)?;
        let host_ptr = match self.alloc_host_staging(size) {
            Ok(p) => p,
            Err(e) => {
                let _ = unsafe { (self.api.ze_mem_free)(self.context, dev_ptr) };
                return Err(e);
            }
        };
        unsafe {
            std::ptr::write_bytes(host_ptr as *mut u8, 0, size);
            if !contents.is_empty() {
                std::ptr::copy_nonoverlapping(contents.as_ptr(), host_ptr as *mut u8, contents.len());
            }
        }
        let copy_res = check_ze("zeCommandListAppendMemoryCopy(upload)", unsafe {
            (self.api.ze_command_list_append_memory_copy)(
                self.cmd_list,
                dev_ptr,
                host_ptr,
                size,
                null_mut(),
                0,
                null_mut(),
            )
        })
        .and_then(|_| {
            check_ze("zeCommandListHostSynchronize(upload)", unsafe {
                (self.api.ze_command_list_host_synchronize)(self.cmd_list, u64::MAX)
            })
        });
        let _ = unsafe { (self.api.ze_mem_free)(self.context, host_ptr) };
        copy_res?;

        Ok(ZeUsmBuffer {
            api: Rc::clone(&self.api),
            context: self.context,
            dev_ptr,
            size,
        })
    }

    fn create_buffer_zeroed(&mut self, label: &str, size: usize) -> Result<Self::Buffer, String> {
        let zeros = vec![0u8; size.max(4)];
        self.create_buffer_init(label, &zeros, false)
    }

    fn copy_buffer(&mut self, src: &Self::Buffer, dst: &Self::Buffer, size: usize) -> Result<(), String> {
        if size > src.size || size > dst.size {
            return Err(format!("copy_buffer size {size} exceeds USM allocation"));
        }
        if !self.in_order_flag_active {
            check_ze("zeCommandListAppendBarrier(pre-copy)", unsafe {
                (self.api.ze_command_list_append_barrier)(self.cmd_list, null_mut(), 0, null_mut())
            })?;
        }
        check_ze("zeCommandListAppendMemoryCopy(dev-to-dev)", unsafe {
            (self.api.ze_command_list_append_memory_copy)(
                self.cmd_list,
                dst.dev_ptr,
                src.dev_ptr,
                size,
                null_mut(),
                0,
                null_mut(),
            )
        })
    }

    fn read_buffer(&mut self, src: &Self::Buffer, size: usize) -> Result<Vec<u8>, String> {
        if size > src.size {
            return Err(format!("read_buffer size {size} exceeds USM allocation {}", src.size));
        }
        let host_ptr = self.alloc_host_staging(size.max(4))?;
        if !self.in_order_flag_active {
            let _ = unsafe { (self.api.ze_command_list_append_barrier)(self.cmd_list, null_mut(), 0, null_mut()) };
        }
        let res = check_ze("zeCommandListAppendMemoryCopy(readback)", unsafe {
            (self.api.ze_command_list_append_memory_copy)(
                self.cmd_list,
                host_ptr,
                src.dev_ptr,
                size,
                null_mut(),
                0,
                null_mut(),
            )
        })
        .and_then(|_| {
            check_ze("zeCommandListHostSynchronize(readback)", unsafe {
                (self.api.ze_command_list_host_synchronize)(self.cmd_list, u64::MAX)
            })
        });
        if let Err(e) = res {
            let _ = unsafe { (self.api.ze_mem_free)(self.context, host_ptr) };
            return Err(e);
        }
        let mut out = vec![0u8; size];
        unsafe {
            std::ptr::copy_nonoverlapping(host_ptr as *const u8, out.as_mut_ptr(), size);
            let _ = (self.api.ze_mem_free)(self.context, host_ptr);
        }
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
            .ok_or_else(|| format!("{label}: entry point '{entry_point}' not found"))?;
        if ep_meta.num_bindings != expected_bindings {
            return Err(format!(
                "{label}: expected {expected_bindings} bindings, found {}",
                ep_meta.num_bindings
            ));
        }

        let spv_bytes = spv.as_bytes();
        let mod_desc = ZeModuleDesc {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            p_next: null(),
            format: ZE_MODULE_FORMAT_IL_SPIRV,
            input_size: spv_bytes.len(),
            p_input_module: spv_bytes.as_ptr(),
            p_build_flags: null(),
            p_constants: null(),
        };
        let mut module: ZeModuleHandle = null_mut();
        let mut build_log: ZeModuleBuildLogHandle = null_mut();
        let rc = unsafe {
            (self.api.ze_module_create)(
                self.context,
                self.tile.device,
                &mod_desc,
                &mut module,
                &mut build_log,
            )
        };

        let mut log_str = String::new();
        if !build_log.is_null() {
            let mut log_sz = 0usize;
            if unsafe { (self.api.ze_module_build_log_get_string)(build_log, &mut log_sz, null_mut()) }
                == ZE_RESULT_SUCCESS
                && log_sz > 1
            {
                let mut buf = vec![0u8; log_sz];
                let _ = unsafe {
                    (self.api.ze_module_build_log_get_string)(
                        build_log,
                        &mut log_sz,
                        buf.as_mut_ptr() as *mut c_char,
                    )
                };
                log_str = String::from_utf8_lossy(&buf)
                    .trim_end_matches('\0')
                    .trim()
                    .to_string();
            }
            let _ = unsafe { (self.api.ze_module_build_log_destroy)(build_log) };
        }
        if rc != ZE_RESULT_SUCCESS {
            if !module.is_null() {
                let _ = unsafe { (self.api.ze_module_destroy)(module) };
            }
            return Err(format!(
                "{label}: zeModuleCreate(ZE_MODULE_FORMAT_IL_SPIRV) failed (0x{rc:08x}): {log_str}"
            ));
        }

        let c_entry = CString::new(entry_point).map_err(|e| e.to_string())?;
        let k_desc = ZeKernelDesc {
            stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
            p_next: null(),
            flags: 0,
            p_kernel_name: c_entry.as_ptr(),
        };
        let mut kernel: ZeKernelHandle = null_mut();
        if let Err(e) = check_ze("zeKernelCreate", unsafe {
            (self.api.ze_kernel_create)(module, &k_desc, &mut kernel)
        }) {
            let _ = unsafe { (self.api.ze_module_destroy)(module) };
            return Err(format!("{label}: {e}"));
        }

        let [wx, wy, wz] = ep_meta.workgroup_size;
        if let Err(e) = check_ze("zeKernelSetGroupSize", unsafe {
            (self.api.ze_kernel_set_group_size)(kernel, wx, wy, wz)
        }) {
            let _ = unsafe { (self.api.ze_kernel_destroy)(kernel) };
            let _ = unsafe { (self.api.ze_module_destroy)(module) };
            return Err(format!("{label}: {e}"));
        }

        let mut kprops: ZeKernelProperties = unsafe { std::mem::zeroed() };
        kprops.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        let _ = unsafe { (self.api.ze_kernel_get_properties)(kernel, &mut kprops) };
        if let Some(expected_sg) = subgroup_size_override
            && kprops.required_subgroup_size != 0
            && kprops.required_subgroup_size != expected_sg
        {
            let _ = unsafe { (self.api.ze_kernel_destroy)(kernel) };
            let _ = unsafe { (self.api.ze_module_destroy)(module) };
            return Err(format!(
                "{label}: IGC requiredSubgroupSize={} mismatches pinned SubgroupSize={expected_sg}",
                kprops.required_subgroup_size
            ));
        }

        Ok(ZeCompiledKernel {
            api: Rc::clone(&self.api),
            module,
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
        let _ = kernel.workgroup_size;
        for (idx, buf) in buffers.iter().enumerate() {
            let ptr_val = buf.dev_ptr;
            check_ze("zeKernelSetArgumentValue", unsafe {
                (self.api.ze_kernel_set_argument_value)(
                    kernel.kernel,
                    idx as u32,
                    std::mem::size_of::<*mut c_void>(),
                    &ptr_val as *const *mut c_void as *const c_void,
                )
            })?;
        }
        if !self.in_order_flag_active {
            check_ze("zeCommandListAppendBarrier(pre-launch)", unsafe {
                (self.api.ze_command_list_append_barrier)(self.cmd_list, null_mut(), 0, null_mut())
            })?;
        }
        let groups = ZeGroupCount {
            group_count_x: workgroup_count[0],
            group_count_y: workgroup_count[1],
            group_count_z: workgroup_count[2],
        };
        check_ze("zeCommandListAppendLaunchKernel", unsafe {
            (self.api.ze_command_list_append_launch_kernel)(
                self.cmd_list,
                kernel.kernel,
                &groups,
                null_mut(),
                0,
                null_mut(),
            )
        })?;
        // Level Zero spec prohibits calling `zeKernelSetArgumentValue` on a `ze_kernel_handle_t`
        // while a prior launch of that handle is still in-flight on an asynchronous command list.
        check_ze("zeCommandListHostSynchronize(dispatch)", unsafe {
            (self.api.ze_command_list_host_synchronize)(self.cmd_list, u64::MAX)
        })
    }

    fn flush_and_sync(&mut self) -> Result<(), String> {
        check_ze("zeCommandListHostSynchronize", unsafe {
            (self.api.ze_command_list_host_synchronize)(self.cmd_list, u64::MAX)
        })
    }
}
