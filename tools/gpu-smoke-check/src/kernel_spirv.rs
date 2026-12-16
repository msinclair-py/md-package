//! Pure-Rust `naga::Module` -> Khronos `Kernel`-capability SPIR-V (`ZE_MODULE_FORMAT_IL_SPIRV`)
//! compute-subset emitter for Intel Level Zero (`libze_loader.so.1`) and `PoCL` (`clCreateProgramWithIL`).
//!
//! Architectural rules (ADR-0002):
//! - Targets `OpCapability Kernel`, `OpCapability Addresses`, `OpCapability Int64` (plus conditional
//!   `Int64Atomics`, `GroupNonUniform`, `GroupNonUniformArithmetic`, `GroupNonUniformShuffle`, and
//!   `SubgroupDispatch` when subgroup ops or `OpExecutionMode SubgroupSize` pinning are active).
//! - Uses `OpMemoryModel Physical64 OpenCL` and `OpExtInstImport "OpenCL.std"`.
//! - Maps all integer types to signless `OpTypeInt <width> 0` (mandatory under `Capability::Kernel`)
//!   while selecting signed/unsigned opcodes from `naga`'s `ScalarKind`.
//! - Maps `@group(0) @binding(k)` buffers in binding order `0..B` to `CrossWorkgroup` pointer
//!   `OpFunctionParameter`s on every kernel entry point (`arg_index == binding`), threading bound
//!   pointers into internal helper functions that transitively touch globals.
//! - Translates `Physical64` `GlobalInvocationId`, `LocalInvocationId`, and `WorkgroupId` built-ins
//!   from `vec3<u64>` (`size_t`) to `vec3<u32>` via `OpUConvert`, and `SubgroupSize` /
//!   `SubgroupLocalInvocationId` directly as `u32`.
//! - Decorates every floating-point arithmetic result (`OpFAdd`, `OpFSub`, `OpFMul`, `OpFDiv`,
//!   `OpFNegate`, and `OpenCL.std::fma`) with `OpDecorate <id> FPFastMathMode None` (`0x0`), the
//!   `Kernel`-capability anti-contraction decoration complementing WGSL `opaque_f32`.

use std::collections::{BTreeMap, HashMap, HashSet};

use naga::Handle;
use spirv::{
    AddressingModel, BuiltIn as SpvBuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel,
    GroupOperation, MemoryModel, MemorySemantics, Op, OpenclStd100Op, Scope, StorageClass, Word,
};

#[derive(Debug, Clone, Copy, Default)]
pub struct KernelSpirvOptions {
    /// Optional `OpExecutionMode <entry> SubgroupSize <N>` (`16` or `32` on Intel `Xe-HPC`/`Xe2`).
    pub subgroup_size: Option<u32>,
    /// Emit SPIR-V 1.0 `OpCapability Groups` + `OpGroupIAdd`/`OpGroupFAdd` (`cl_khr_subgroups`
    /// `sub_group_reduce_add`) instead of SPIR-V 1.3 `OpGroupNonUniformIAdd`/`FAdd` for OpenCL
    /// SPIR-V 1.2 runtimes like `PoCL 6.0` whose CPU bitcode library lacks
    /// `sub_group_non_uniform_reduce_add`. Default `false` (`OpGroupNonUniformIAdd`/`FAdd`).
    pub uniform_group_reduce: bool,
}

#[derive(Debug, Clone)]
pub struct KernelEntryPointMeta {
    pub name: String,
    pub workgroup_size: [u32; 3],
    pub num_bindings: usize,
}

#[derive(Debug, Clone)]
pub struct CompiledKernelSpirv {
    pub words: Vec<u32>,
    pub entry_points: Vec<KernelEntryPointMeta>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub uses_int64_atomics: bool,
    pub uses_subgroups: bool,
    pub pinned_subgroup_size: Option<u32>,
}

impl CompiledKernelSpirv {
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.words)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Bool,
    Int(u32),   // bit width (always signedness = 0 in Kernel SPIR-V)
    Float(u32), // bit width
    Vector(Word, u32),
    Array(Word, Word), // (elem_ty, len_const_id)
    Struct(Handle<naga::Type>),
    Pointer(u32, Word), // (StorageClass as u32, pointee_ty)
    Function(Word, Vec<Word>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    Bits32(Word, u32),
    Bits64(Word, u64),
    Null(Word),
    Composite(Word, Vec<Word>),
}

#[derive(Debug, Clone)]
struct BoundGlobalInfo {
    handle: Handle<naga::GlobalVariable>,
    binding: u32,
    param_ptr_ty: Word,
    is_dynamic_array: bool,
}

fn push_inst(dst: &mut Vec<Word>, op: Op, operands: &[Word]) {
    let wc = ((operands.len() + 1) as u32) << 16;
    dst.push(wc | (op as u32));
    dst.extend_from_slice(operands);
}

fn encode_str_words(s: &str) -> Vec<Word> {
    let bytes = s.as_bytes();
    let padded_len = (bytes.len() + 1).div_ceil(4) * 4;
    let mut buf = vec![0u8; padded_len];
    buf[..bytes.len()].copy_from_slice(bytes);
    buf.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn compile_wgsl_to_kernel_spirv(
    label: &str,
    wgsl: &str,
    options: KernelSpirvOptions,
) -> Result<CompiledKernelSpirv, String> {
    let module = naga::front::wgsl::parse_str(wgsl)
        .map_err(|e| format!("{label}: WGSL parse failed:\n{}", e.emit_to_string(wgsl)))?;
    let caps = naga::valid::Capabilities::SHADER_INT64
        | naga::valid::Capabilities::SHADER_INT64_ATOMIC_ALL_OPS
        | naga::valid::Capabilities::SUBGROUP;
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    let info = validator
        .validate(&module)
        .map_err(|e| format!("{label}: Naga validation failed: {e:?}"))?;

    Emitter::new(&module, &info, options).emit(label)
}

struct Emitter<'a> {
    module: &'a naga::Module,
    info: &'a naga::valid::ModuleInfo,
    options: KernelSpirvOptions,
    next_id: Word,
    opencl_ext_id: Word,

    capabilities_sec: Vec<Word>,
    ext_inst_sec: Vec<Word>,
    memory_model_sec: Vec<Word>,
    entry_points_sec: Vec<Word>,
    exec_modes_sec: Vec<Word>,
    names_sec: Vec<Word>,
    annotations_sec: Vec<Word>,
    types_consts_globals_sec: Vec<Word>,
    functions_sec: Vec<Word>,

    type_cache: HashMap<TypeKey, Word>,
    const_cache: HashMap<ConstKey, Word>,
    builtin_inputs: BTreeMap<u32, (Word, bool)>, // SpvBuiltIn as u32 -> (var_id, is_vec3_u64)
    workgroup_globals: HashMap<Handle<naga::GlobalVariable>, Word>,
    bound_globals: Vec<BoundGlobalInfo>,
    bound_by_handle: HashMap<Handle<naga::GlobalVariable>, usize>,
    helper_fn_ids: HashMap<Handle<naga::Function>, (Word, Vec<Handle<naga::GlobalVariable>>)>,

    uses_int64_atomics: bool,
    uses_subgroups: bool,
}

impl<'a> Emitter<'a> {
    fn new(
        module: &'a naga::Module,
        info: &'a naga::valid::ModuleInfo,
        options: KernelSpirvOptions,
    ) -> Self {
        Self {
            module,
            info,
            options,
            next_id: 1,
            opencl_ext_id: 0,
            capabilities_sec: Vec::new(),
            ext_inst_sec: Vec::new(),
            memory_model_sec: Vec::new(),
            entry_points_sec: Vec::new(),
            exec_modes_sec: Vec::new(),
            names_sec: Vec::new(),
            annotations_sec: Vec::new(),
            types_consts_globals_sec: Vec::new(),
            functions_sec: Vec::new(),
            type_cache: HashMap::new(),
            const_cache: HashMap::new(),
            builtin_inputs: BTreeMap::new(),
            workgroup_globals: HashMap::new(),
            bound_globals: Vec::new(),
            bound_by_handle: HashMap::new(),
            helper_fn_ids: HashMap::new(),
            uses_int64_atomics: false,
            uses_subgroups: false,
        }
    }

    fn alloc_id(&mut self) -> Word {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn decorate_fp_no_fast_math(&mut self, target_id: Word) {
        // Under Capability::Kernel, FPFastMathMode = 0 (None) explicitly pins strict IEEE-754
        // evaluation (no contraction, no reassociation, no reciprocal approximation).
        push_inst(
            &mut self.annotations_sec,
            Op::Decorate,
            &[target_id, Decoration::FPFastMathMode as u32, 0],
        );
    }

    fn scan_module_features(&mut self) {
        for (_, ty) in self.module.types.iter() {
            if let naga::TypeInner::Atomic(scalar) = ty.inner
                && scalar.width == 8
            {
                self.uses_int64_atomics = true;
            }
        }
        let check_fn = |fun: &naga::Function| -> bool {
            for arg in &fun.arguments {
                if let Some(naga::Binding::BuiltIn(
                    naga::BuiltIn::SubgroupSize
                    | naga::BuiltIn::SubgroupInvocationId
                    | naga::BuiltIn::SubgroupId
                    | naga::BuiltIn::NumSubgroups,
                )) = arg.binding
                {
                    return true;
                }
            }
            Self::block_uses_subgroups(&fun.body)
        };
        for (_, fun) in self.module.functions.iter() {
            if check_fn(fun) {
                self.uses_subgroups = true;
            }
        }
        for ep in &self.module.entry_points {
            if check_fn(&ep.function) {
                self.uses_subgroups = true;
            }
        }
    }

    fn block_uses_subgroups(block: &naga::Block) -> bool {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::SubgroupBallot { .. }
                | naga::Statement::SubgroupGather { .. }
                | naga::Statement::SubgroupCollectiveOperation { .. }
                | naga::Statement::SubgroupBallotFindBit { .. } => return true,
                naga::Statement::Block(b) => {
                    if Self::block_uses_subgroups(b) {
                        return true;
                    }
                }
                naga::Statement::If { accept, reject, .. } => {
                    if Self::block_uses_subgroups(accept) || Self::block_uses_subgroups(reject) {
                        return true;
                    }
                }
                naga::Statement::Loop { body, continuing, .. } => {
                    if Self::block_uses_subgroups(body) || Self::block_uses_subgroups(continuing) {
                        return true;
                    }
                }
                naga::Statement::Switch { cases, .. } => {
                    if cases.iter().any(|c| Self::block_uses_subgroups(&c.body)) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn get_void_type(&mut self) -> Word {
        if let Some(&id) = self.type_cache.get(&TypeKey::Void) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals_sec, Op::TypeVoid, &[id]);
        self.type_cache.insert(TypeKey::Void, id);
        id
    }

    fn get_bool_type(&mut self) -> Word {
        if let Some(&id) = self.type_cache.get(&TypeKey::Bool) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals_sec, Op::TypeBool, &[id]);
        self.type_cache.insert(TypeKey::Bool, id);
        id
    }

    fn get_int_type(&mut self, bits: u32) -> Word {
        let key = TypeKey::Int(bits);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        // Signedness MUST be 0 under Capability::Kernel.
        push_inst(&mut self.types_consts_globals_sec, Op::TypeInt, &[id, bits, 0]);
        self.type_cache.insert(key, id);
        id
    }

    fn get_float_type(&mut self, bits: u32) -> Word {
        let key = TypeKey::Float(bits);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals_sec, Op::TypeFloat, &[id, bits]);
        self.type_cache.insert(key, id);
        id
    }

    fn get_scalar_type(&mut self, scalar: naga::Scalar) -> Result<Word, String> {
        match scalar.kind {
            naga::ScalarKind::Bool => Ok(self.get_bool_type()),
            naga::ScalarKind::Sint | naga::ScalarKind::Uint => Ok(self.get_int_type((scalar.width as u32) * 8)),
            naga::ScalarKind::Float => Ok(self.get_float_type((scalar.width as u32) * 8)),
            naga::ScalarKind::AbstractInt | naga::ScalarKind::AbstractFloat => {
                Err("abstract scalar encountered after validation".to_string())
            }
        }
    }

    fn get_vector_type(&mut self, elem_ty: Word, count: u32) -> Word {
        let key = TypeKey::Vector(elem_ty, count);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals_sec,
            Op::TypeVector,
            &[id, elem_ty, count],
        );
        self.type_cache.insert(key, id);
        id
    }

    fn get_ptr_type(&mut self, sc: StorageClass, pointee: Word) -> Word {
        let key = TypeKey::Pointer(sc as u32, pointee);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals_sec,
            Op::TypePointer,
            &[id, sc as u32, pointee],
        );
        self.type_cache.insert(key, id);
        id
    }

    fn get_fn_type(&mut self, ret_ty: Word, params: Vec<Word>) -> Word {
        let key = TypeKey::Function(ret_ty, params.clone());
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(2 + params.len());
        ops.push(id);
        ops.push(ret_ty);
        ops.extend_from_slice(&params);
        push_inst(&mut self.types_consts_globals_sec, Op::TypeFunction, &ops);
        self.type_cache.insert(key, id);
        id
    }

    fn map_address_space(space: naga::AddressSpace) -> Result<StorageClass, String> {
        match space {
            naga::AddressSpace::Function => Ok(StorageClass::Function),
            naga::AddressSpace::Private => Ok(StorageClass::Private),
            naga::AddressSpace::WorkGroup => Ok(StorageClass::Workgroup),
            naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. } => Ok(StorageClass::CrossWorkgroup),
            other => Err(format!("unsupported AddressSpace in Kernel SPIR-V: {other:?}")),
        }
    }

    fn get_const_u32(&mut self, val: u32) -> Word {
        let u32_ty = self.get_int_type(32);
        let key = ConstKey::Bits32(u32_ty, val);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals_sec, Op::Constant, &[u32_ty, id, val]);
        self.const_cache.insert(key, id);
        id
    }

    fn get_const_u64(&mut self, val: u64) -> Word {
        let u64_ty = self.get_int_type(64);
        let key = ConstKey::Bits64(u64_ty, val);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        push_inst(
            &mut self.types_consts_globals_sec,
            Op::Constant,
            &[u64_ty, id, lo, hi],
        );
        self.const_cache.insert(key, id);
        id
    }

    fn get_const_f32(&mut self, val: f32) -> Word {
        let f32_ty = self.get_float_type(32);
        let bits = val.to_bits();
        let key = ConstKey::Bits32(f32_ty, bits);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals_sec, Op::Constant, &[f32_ty, id, bits]);
        self.const_cache.insert(key, id);
        id
    }

    fn get_const_bool(&mut self, val: bool) -> Word {
        let b_ty = self.get_bool_type();
        let key = ConstKey::Bool(val);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        let op = if val { Op::ConstantTrue } else { Op::ConstantFalse };
        push_inst(&mut self.types_consts_globals_sec, op, &[b_ty, id]);
        self.const_cache.insert(key, id);
        id
    }

    fn get_const_null(&mut self, ty_id: Word) -> Word {
        let key = ConstKey::Null(ty_id);
        if let Some(&id) = self.const_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.types_consts_globals_sec, Op::ConstantNull, &[ty_id, id]);
        self.const_cache.insert(key, id);
        id
    }

    fn get_const_literal(&mut self, lit: naga::Literal) -> Result<Word, String> {
        match lit {
            naga::Literal::Bool(b) => Ok(self.get_const_bool(b)),
            naga::Literal::U32(u) => Ok(self.get_const_u32(u)),
            naga::Literal::I32(i) => Ok(self.get_const_u32(i as u32)),
            naga::Literal::U64(u) => Ok(self.get_const_u64(u)),
            naga::Literal::I64(i) => Ok(self.get_const_u64(i as u64)),
            naga::Literal::F32(f) => Ok(self.get_const_f32(f)),
            other => Err(format!("unsupported literal in Kernel SPIR-V: {other:?}")),
        }
    }

    fn get_type_handle_id(&mut self, ty_handle: Handle<naga::Type>) -> Result<Word, String> {
        let inner = self.module.types[ty_handle].inner.clone();
        match inner {
            naga::TypeInner::Struct { ref members, .. } => {
                let key = TypeKey::Struct(ty_handle);
                if let Some(&id) = self.type_cache.get(&key) {
                    return Ok(id);
                }
                let mut member_ids = Vec::with_capacity(members.len());
                for m in members {
                    member_ids.push(self.get_type_handle_id(m.ty)?);
                }
                let id = self.alloc_id();
                let mut ops = Vec::with_capacity(1 + member_ids.len());
                ops.push(id);
                ops.extend_from_slice(&member_ids);
                push_inst(&mut self.types_consts_globals_sec, Op::TypeStruct, &ops);
                if let Some(name) = self.module.types[ty_handle].name.clone() {
                    let mut n_ops = vec![id];
                    n_ops.extend(encode_str_words(&name));
                    push_inst(&mut self.names_sec, Op::Name, &n_ops);
                }
                self.type_cache.insert(key, id);
                Ok(id)
            }
            other => self.get_type_inner_id(&other),
        }
    }

    fn get_type_inner_id(&mut self, inner: &naga::TypeInner) -> Result<Word, String> {
        match *inner {
            naga::TypeInner::Scalar(scalar) | naga::TypeInner::Atomic(scalar) => self.get_scalar_type(scalar),
            naga::TypeInner::Vector { size, scalar } => {
                let elem = self.get_scalar_type(scalar)?;
                Ok(self.get_vector_type(elem, size as u32))
            }
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Constant(len),
                ..
            } => {
                let elem = self.get_type_handle_id(base)?;
                let len_id = self.get_const_u32(len.get());
                let key = TypeKey::Array(elem, len_id);
                if let Some(&id) = self.type_cache.get(&key) {
                    return Ok(id);
                }
                let id = self.alloc_id();
                push_inst(
                    &mut self.types_consts_globals_sec,
                    Op::TypeArray,
                    &[id, elem, len_id],
                );
                self.type_cache.insert(key, id);
                Ok(id)
            }
            naga::TypeInner::Pointer { base, space } => {
                let sc = Self::map_address_space(space)?;
                let pointee = self.get_type_handle_id(base)?;
                Ok(self.get_ptr_type(sc, pointee))
            }
            naga::TypeInner::ValuePointer { size, scalar, space } => {
                let sc = Self::map_address_space(space)?;
                let scalar_ty = self.get_scalar_type(scalar)?;
                let pointee = match size {
                    Some(vec_sz) => self.get_vector_type(scalar_ty, vec_sz as u32),
                    None => scalar_ty,
                };
                Ok(self.get_ptr_type(sc, pointee))
            }
            ref other => Err(format!("unsupported TypeInner in Kernel SPIR-V: {other:?}")),
        }
    }

    fn get_resolution_type_id(&mut self, res: &naga::proc::TypeResolution) -> Result<Word, String> {
        match *res {
            naga::proc::TypeResolution::Handle(h) => self.get_type_handle_id(h),
            naga::proc::TypeResolution::Value(ref inner) => self.get_type_inner_id(inner),
        }
    }

    fn eval_global_const_expr(&mut self, expr_handle: Handle<naga::Expression>) -> Result<Word, String> {
        let expr = self.module.global_expressions[expr_handle].clone();
        match expr {
            naga::Expression::Literal(lit) => self.get_const_literal(lit),
            naga::Expression::ZeroValue(ty) => {
                let ty_id = self.get_type_handle_id(ty)?;
                Ok(self.get_const_null(ty_id))
            }
            naga::Expression::Constant(c) => {
                let init = self.module.constants[c].init;
                self.eval_global_const_expr(init)
            }
            naga::Expression::Unary {
                op: naga::UnaryOperator::Negate,
                expr: inner,
            } => match self.module.global_expressions[inner] {
                naga::Expression::Literal(naga::Literal::F32(f)) => Ok(self.get_const_f32(-f)),
                naga::Expression::Literal(naga::Literal::I32(i)) => Ok(self.get_const_u32(i.wrapping_neg() as u32)),
                naga::Expression::Literal(naga::Literal::I64(i)) => Ok(self.get_const_u64(i.wrapping_neg() as u64)),
                ref other => Err(format!("unsupported global const negate operand: {other:?}")),
            },
            naga::Expression::Splat { size, value } => {
                let val_id = self.eval_global_const_expr(value)?;
                let ty_id = self.get_resolution_type_id(&self.info[expr_handle])?;
                let comps = vec![val_id; size as usize];
                let key = ConstKey::Composite(ty_id, comps.clone());
                if let Some(&id) = self.const_cache.get(&key) {
                    return Ok(id);
                }
                let id = self.alloc_id();
                let mut ops = vec![ty_id, id];
                ops.extend_from_slice(&comps);
                push_inst(&mut self.types_consts_globals_sec, Op::ConstantComposite, &ops);
                self.const_cache.insert(key, id);
                Ok(id)
            }
            naga::Expression::Compose { ty, ref components } => {
                let ty_id = self.get_type_handle_id(ty)?;
                let mut comps = Vec::with_capacity(components.len());
                for &c in components {
                    comps.push(self.eval_global_const_expr(c)?);
                }
                let key = ConstKey::Composite(ty_id, comps.clone());
                if let Some(&id) = self.const_cache.get(&key) {
                    return Ok(id);
                }
                let id = self.alloc_id();
                let mut ops = vec![ty_id, id];
                ops.extend_from_slice(&comps);
                push_inst(&mut self.types_consts_globals_sec, Op::ConstantComposite, &ops);
                self.const_cache.insert(key, id);
                Ok(id)
            }
            other => Err(format!("unsupported global constant expression: {other:?}")),
        }
    }

    fn get_or_create_builtin_input(&mut self, builtin: naga::BuiltIn) -> Result<(Word, bool), String> {
        let (spv_bi, is_vec3_u64) = match builtin {
            naga::BuiltIn::GlobalInvocationId => (SpvBuiltIn::GlobalInvocationId, true),
            naga::BuiltIn::LocalInvocationId => (SpvBuiltIn::LocalInvocationId, true),
            naga::BuiltIn::WorkGroupId => (SpvBuiltIn::WorkgroupId, true),
            naga::BuiltIn::SubgroupSize => (SpvBuiltIn::SubgroupSize, false),
            naga::BuiltIn::SubgroupInvocationId => (SpvBuiltIn::SubgroupLocalInvocationId, false),
            other => return Err(format!("unsupported compute BuiltIn in Kernel SPIR-V: {other:?}")),
        };
        let key = spv_bi as u32;
        if let Some(&entry) = self.builtin_inputs.get(&key) {
            return Ok(entry);
        }
        let val_ty = if is_vec3_u64 {
            let u64_ty = self.get_int_type(64);
            self.get_vector_type(u64_ty, 3)
        } else {
            self.get_int_type(32)
        };
        let ptr_ty = self.get_ptr_type(StorageClass::Input, val_ty);
        let var_id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals_sec,
            Op::Variable,
            &[ptr_ty, var_id, StorageClass::Input as u32],
        );
        push_inst(
            &mut self.annotations_sec,
            Op::Decorate,
            &[var_id, Decoration::BuiltIn as u32, key],
        );
        self.builtin_inputs.insert(key, (var_id, is_vec3_u64));
        Ok((var_id, is_vec3_u64))
    }

    fn prepare_globals_and_helpers(&mut self) -> Result<(), String> {
        let mut raw_bindings = Vec::new();
        for (gv_handle, gv) in self.module.global_variables.iter() {
            match gv.space {
                naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. } => {
                    let rb = gv
                        .binding
                        .ok_or_else(|| format!("Uniform/Storage global {:?} missing @binding", gv.name))?;
                    if rb.group != 0 {
                        return Err(format!("Kernel SPIR-V expects @group(0), got @group({})", rb.group));
                    }
                    let (elem_ty, is_dynamic_array) = match self.module.types[gv.ty].inner {
                        naga::TypeInner::Array {
                            base,
                            size: naga::ArraySize::Dynamic,
                            ..
                        } => (self.get_type_handle_id(base)?, true),
                        _ => (self.get_type_handle_id(gv.ty)?, false),
                    };
                    let param_ptr_ty = self.get_ptr_type(StorageClass::CrossWorkgroup, elem_ty);
                    raw_bindings.push(BoundGlobalInfo {
                        handle: gv_handle,
                        binding: rb.binding,
                        param_ptr_ty,
                        is_dynamic_array,
                    });
                }
                naga::AddressSpace::WorkGroup => {
                    let val_ty = self.get_type_handle_id(gv.ty)?;
                    let ptr_ty = self.get_ptr_type(StorageClass::Workgroup, val_ty);
                    let var_id = self.alloc_id();
                    push_inst(
                        &mut self.types_consts_globals_sec,
                        Op::Variable,
                        &[ptr_ty, var_id, StorageClass::Workgroup as u32],
                    );
                    if let Some(ref name) = gv.name {
                        let mut ops = vec![var_id];
                        ops.extend(encode_str_words(name));
                        push_inst(&mut self.names_sec, Op::Name, &ops);
                    }
                    self.workgroup_globals.insert(gv_handle, var_id);
                }
                naga::AddressSpace::Private => {
                    let val_ty = self.get_type_handle_id(gv.ty)?;
                    let ptr_ty = self.get_ptr_type(StorageClass::Private, val_ty);
                    let var_id = self.alloc_id();
                    if let Some(init) = gv.init {
                        let init_id = self.eval_global_const_expr(init)?;
                        push_inst(
                            &mut self.types_consts_globals_sec,
                            Op::Variable,
                            &[ptr_ty, var_id, StorageClass::Private as u32, init_id],
                        );
                    } else {
                        let null_id = self.get_const_null(val_ty);
                        push_inst(
                            &mut self.types_consts_globals_sec,
                            Op::Variable,
                            &[ptr_ty, var_id, StorageClass::Private as u32, null_id],
                        );
                    }
                    self.workgroup_globals.insert(gv_handle, var_id);
                }
                other => return Err(format!("unsupported global variable space: {other:?}")),
            }
        }

        raw_bindings.sort_by_key(|b| b.binding);
        for (expected, b) in raw_bindings.iter().enumerate() {
            if b.binding as usize != expected {
                return Err(format!(
                    "non-contiguous @group(0) @binding indices: expected {expected}, found {}",
                    b.binding
                ));
            }
            self.bound_by_handle.insert(b.handle, expected);
        }
        self.bound_globals = raw_bindings;

        // Pre-allocate function IDs and determine which bound buffer pointers each helper touches.
        for (fn_handle, _) in self.module.functions.iter() {
            let fn_info = &self.info[fn_handle];
            let mut extra_globals = Vec::new();
            for b in &self.bound_globals {
                if !fn_info[b.handle].is_empty() {
                    extra_globals.push(b.handle);
                }
            }
            let fn_id = self.alloc_id();
            self.helper_fn_ids.insert(fn_handle, (fn_id, extra_globals));
        }
        Ok(())
    }

    fn emit(mut self, label: &str) -> Result<CompiledKernelSpirv, String> {
        self.scan_module_features();

        // Capabilities
        for cap in [Capability::Addresses, Capability::Kernel, Capability::Int64] {
            push_inst(&mut self.capabilities_sec, Op::Capability, &[cap as u32]);
        }
        if self.uses_int64_atomics {
            push_inst(
                &mut self.capabilities_sec,
                Op::Capability,
                &[Capability::Int64Atomics as u32],
            );
        }
        if self.uses_subgroups {
            if self.options.uniform_group_reduce {
                for cap in [
                    Capability::Groups,
                    Capability::GroupNonUniform,
                    Capability::GroupNonUniformShuffle,
                ] {
                    push_inst(&mut self.capabilities_sec, Op::Capability, &[cap as u32]);
                }
            } else {
                for cap in [
                    Capability::GroupNonUniform,
                    Capability::GroupNonUniformArithmetic,
                    Capability::GroupNonUniformShuffle,
                ] {
                    push_inst(&mut self.capabilities_sec, Op::Capability, &[cap as u32]);
                }
            }
        }
        if self.options.subgroup_size.is_some() {
            push_inst(
                &mut self.capabilities_sec,
                Op::Capability,
                &[Capability::SubgroupDispatch as u32],
            );
        }

        // OpenCL.std extended instruction set
        self.opencl_ext_id = self.alloc_id();
        let mut ext_ops = vec![self.opencl_ext_id];
        ext_ops.extend(encode_str_words("OpenCL.std"));
        push_inst(&mut self.ext_inst_sec, Op::ExtInstImport, &ext_ops);

        // MemoryModel Physical64 OpenCL
        push_inst(
            &mut self.memory_model_sec,
            Op::MemoryModel,
            &[AddressingModel::Physical64 as u32, MemoryModel::OpenCL as u32],
        );

        self.prepare_globals_and_helpers()?;

        // Emit all helper functions first
        for (fn_handle, fun) in self.module.functions.iter() {
            let (fn_id, extra_globals) = self.helper_fn_ids[&fn_handle].clone();
            let fn_info = &self.info[fn_handle];
            self.emit_function(fn_id, fun, fn_info, None, &extra_globals)?;
        }

        // Emit all compute entry points
        let mut ep_metas = Vec::with_capacity(self.module.entry_points.len());
        for (ep_idx, ep) in self.module.entry_points.iter().enumerate() {
            if ep.stage != naga::ShaderStage::Compute {
                return Err(format!("{label}: non-compute entry point '{}'", ep.name));
            }
            let ep_fn_id = self.alloc_id();
            let ep_info = self.info.get_entry_point(ep_idx);

            // Collect built-in Input variables referenced by this entry point
            let mut ep_interface_vars = Vec::new();
            for arg in &ep.function.arguments {
                let Some(naga::Binding::BuiltIn(bi)) = arg.binding else {
                    return Err(format!(
                        "{label}: compute entry point '{}' argument missing @builtin",
                        ep.name
                    ));
                };
                let (var_id, _) = self.get_or_create_builtin_input(bi)?;
                if !ep_interface_vars.contains(&var_id) {
                    ep_interface_vars.push(var_id);
                }
            }

            let mut ep_ops = vec![ExecutionModel::Kernel as u32, ep_fn_id];
            ep_ops.extend(encode_str_words(&ep.name));
            ep_ops.extend_from_slice(&ep_interface_vars);
            push_inst(&mut self.entry_points_sec, Op::EntryPoint, &ep_ops);

            let [wx, wy, wz] = ep.workgroup_size;
            push_inst(
                &mut self.exec_modes_sec,
                Op::ExecutionMode,
                &[ep_fn_id, ExecutionMode::LocalSize as u32, wx, wy, wz],
            );
            if let Some(sg_sz) = self.options.subgroup_size {
                push_inst(
                    &mut self.exec_modes_sec,
                    Op::ExecutionMode,
                    &[ep_fn_id, ExecutionMode::SubgroupSize as u32, sg_sz],
                );
            }

            let all_bound_handles: Vec<_> = self.bound_globals.iter().map(|b| b.handle).collect();
            self.emit_function(ep_fn_id, &ep.function, ep_info, Some(&ep.name), &all_bound_handles)?;

            ep_metas.push(KernelEntryPointMeta {
                name: ep.name.clone(),
                workgroup_size: ep.workgroup_size,
                num_bindings: self.bound_globals.len(),
            });
        }

        // SPIR-V 1.3 when non-uniform subgroup ops or SubgroupSize execution modes are present;
        // SPIR-V 1.2 otherwise (passing both `spirv-val --target-env=opencl2.2` and `spv1.3`).
        let spirv_version = if self.uses_subgroups || self.options.subgroup_size.is_some() {
            (1, 3)
        } else {
            (1, 2)
        };
        let version_word = ((spirv_version.0 as u32) << 16) | ((spirv_version.1 as u32) << 8);

        let total_words = 5
            + self.capabilities_sec.len()
            + self.ext_inst_sec.len()
            + self.memory_model_sec.len()
            + self.entry_points_sec.len()
            + self.exec_modes_sec.len()
            + self.names_sec.len()
            + self.annotations_sec.len()
            + self.types_consts_globals_sec.len()
            + self.functions_sec.len();

        let mut words = Vec::with_capacity(total_words);
        words.push(spirv::MAGIC_NUMBER);
        words.push(version_word);
        words.push(0); // generator magic
        words.push(self.next_id);
        words.push(0); // schema
        words.extend_from_slice(&self.capabilities_sec);
        words.extend_from_slice(&self.ext_inst_sec);
        words.extend_from_slice(&self.memory_model_sec);
        words.extend_from_slice(&self.entry_points_sec);
        words.extend_from_slice(&self.exec_modes_sec);
        words.extend_from_slice(&self.names_sec);
        words.extend_from_slice(&self.annotations_sec);
        words.extend_from_slice(&self.types_consts_globals_sec);
        words.extend_from_slice(&self.functions_sec);

        Ok(CompiledKernelSpirv {
            words,
            entry_points: ep_metas,
            uses_int64_atomics: self.uses_int64_atomics,
            uses_subgroups: self.uses_subgroups,
            pinned_subgroup_size: self.options.subgroup_size,
        })
    }

    fn emit_function(
        &mut self,
        fn_id: Word,
        fun: &naga::Function,
        fn_info: &naga::valid::FunctionInfo,
        entry_name: Option<&str>,
        bound_params: &[Handle<naga::GlobalVariable>],
    ) -> Result<(), String> {
        let is_entry = entry_name.is_some();
        let ret_ty = match fun.result {
            Some(ref res) => self.get_type_handle_id(res.ty)?,
            None => self.get_void_type(),
        };

        let mut param_types = Vec::new();
        if !is_entry {
            for arg in &fun.arguments {
                param_types.push(self.get_type_handle_id(arg.ty)?);
            }
        }
        for &gv in bound_params {
            let b_idx = self.bound_by_handle[&gv];
            param_types.push(self.bound_globals[b_idx].param_ptr_ty);
        }

        let fn_ty = self.get_fn_type(ret_ty, param_types.clone());
        if let Some(name) = entry_name.or(fun.name.as_deref()) {
            let mut n_ops = vec![fn_id];
            n_ops.extend(encode_str_words(name));
            push_inst(&mut self.names_sec, Op::Name, &n_ops);
        }

        let mut fn_header = Vec::new();
        // Mark all non-entry helper functions `FunctionControl::INLINE` (`0x1` -> LLVM `alwaysinline`)
        // so workgroup barriers (`run_stockham_c2c`) and `__local` (`Workgroup`) accesses inside helpers
        // are always inlined into `__kernel` entry points before `PoCL`'s `WorkitemLoops` barrier pass.
        let fn_ctrl = if is_entry {
            spirv::FunctionControl::NONE.bits()
        } else {
            spirv::FunctionControl::INLINE.bits()
        };
        push_inst(&mut fn_header, Op::Function, &[ret_ty, fn_id, fn_ctrl, fn_ty]);

        let mut user_arg_ids = Vec::new();
        if !is_entry {
            for (idx, _) in fun.arguments.iter().enumerate() {
                let pid = self.alloc_id();
                push_inst(&mut fn_header, Op::FunctionParameter, &[param_types[idx], pid]);
                user_arg_ids.push(pid);
            }
        }
        let base_extra = if is_entry { 0 } else { fun.arguments.len() };
        let mut bound_param_ids = HashMap::new();
        for (i, &gv) in bound_params.iter().enumerate() {
            let pid = self.alloc_id();
            push_inst(
                &mut fn_header,
                Op::FunctionParameter,
                &[param_types[base_extra + i], pid],
            );
            bound_param_ids.insert(gv, pid);
        }

        // Pre-allocate entry basic block and separate `OpVariable` instructions so dynamic spills
        // can also insert `Function`-scope `OpVariable`s into the entry block header cleanly.
        let entry_label = self.alloc_id();
        let mut entry_vars_sec = Vec::new();
        let mut body_insts = Vec::new();

        let mut cached = vec![0u32; fun.expressions.len()];
        let mut dynamic_array_roots = HashSet::new();

        // Allocate local variables in Function storage class.
        // Scalar `bool` local variables are stored as 32-bit `uint` (`0` / `1`) in Function memory
        // (matching OpenCL C's integer representation of memory-stored `bool` and avoiding `PoCL 6.0`
        // AVX-512 `[N x i1]` bit-mask vs byte-stride context-array mis-indexing across barriers).
        let mut local_var_ids = HashMap::new();
        let mut bool_local_vars = HashSet::new();
        let mut local_inits = Vec::new();
        for (lv_handle, lv) in fun.local_variables.iter() {
            let is_scalar_bool = matches!(
                self.module.types[lv.ty].inner,
                naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Bool
            );
            let val_ty = if is_scalar_bool {
                bool_local_vars.insert(lv_handle);
                self.get_int_type(32)
            } else {
                self.get_type_handle_id(lv.ty)?
            };
            let ptr_ty = self.get_ptr_type(StorageClass::Function, val_ty);
            let var_id = self.alloc_id();
            push_inst(
                &mut entry_vars_sec,
                Op::Variable,
                &[ptr_ty, var_id, StorageClass::Function as u32],
            );
            local_var_ids.insert(lv_handle, var_id);
            if let Some(init_expr) = lv.init {
                local_inits.push((var_id, init_expr, is_scalar_bool));
            }
        }

        // Load entry-point built-in inputs in entry block (converting Physical64 v3ulong -> v3uint)
        let mut entry_builtin_vals = Vec::new();
        if is_entry {
            for arg in &fun.arguments {
                let Some(naga::Binding::BuiltIn(bi)) = arg.binding else {
                    return Err("entry argument missing @builtin".to_string());
                };
                let (var_id, is_vec3_u64) = self.get_or_create_builtin_input(bi)?;
                if is_vec3_u64 {
                    let u64_ty = self.get_int_type(64);
                    let v3_u64 = self.get_vector_type(u64_ty, 3);
                    let raw_id = self.alloc_id();
                    push_inst(&mut body_insts, Op::Load, &[v3_u64, raw_id, var_id]);

                    let u32_ty = self.get_int_type(32);
                    let v3_u32 = self.get_vector_type(u32_ty, 3);
                    let conv_id = self.alloc_id();
                    push_inst(&mut body_insts, Op::UConvert, &[v3_u32, conv_id, raw_id]);
                    entry_builtin_vals.push(conv_id);
                } else {
                    let u32_ty = self.get_int_type(32);
                    let val_id = self.alloc_id();
                    push_inst(&mut body_insts, Op::Load, &[u32_ty, val_id, var_id]);
                    entry_builtin_vals.push(val_id);
                }
            }
        }

        // Pre-populate function-wide expressions (Literal, Constant, ZeroValue, FunctionArgument,
        // GlobalVariable, LocalVariable) before emitting statements.
        for (expr_handle, expr) in fun.expressions.iter() {
            match *expr {
                naga::Expression::Literal(lit) => {
                    cached[expr_handle.index()] = self.get_const_literal(lit)?;
                }
                naga::Expression::ZeroValue(ty) => {
                    let ty_id = self.get_type_handle_id(ty)?;
                    cached[expr_handle.index()] = self.get_const_null(ty_id);
                }
                naga::Expression::Constant(c) => {
                    let init = self.module.constants[c].init;
                    cached[expr_handle.index()] = self.eval_global_const_expr(init)?;
                }
                naga::Expression::FunctionArgument(idx) => {
                    cached[expr_handle.index()] = if is_entry {
                        entry_builtin_vals[idx as usize]
                    } else {
                        user_arg_ids[idx as usize]
                    };
                }
                naga::Expression::LocalVariable(lv) => {
                    cached[expr_handle.index()] = local_var_ids[&lv];
                }
                naga::Expression::GlobalVariable(gv) => {
                    if let Some(&pid) = bound_param_ids.get(&gv) {
                        cached[expr_handle.index()] = pid;
                        let b_idx = self.bound_by_handle[&gv];
                        if self.bound_globals[b_idx].is_dynamic_array {
                            dynamic_array_roots.insert(expr_handle);
                        }
                    } else if let Some(&vid) = self.workgroup_globals.get(&gv) {
                        cached[expr_handle.index()] = vid;
                    }
                    // Unused globals in a helper remain 0 and are never referenced.
                }
                _ => {}
            }
        }

        let mut fctx = FnEmitCtx {
            fun,
            fn_info,
            bound_param_ids,
            dynamic_array_roots,
            bool_local_vars,
            cached,
            entry_vars_sec: &mut entry_vars_sec,
            body_insts: &mut body_insts,
            terminated: false,
            loop_stack: Vec::new(),
        };

        // Store any local variable initializers at top of entry block
        for (var_id, init_expr, is_bool_lv) in local_inits {
            let mut val_id = self.ensure_expr_evaluated(init_expr, &mut fctx)?;
            if is_bool_lv {
                let u32_ty = self.get_int_type(32);
                let c1 = self.get_const_u32(1);
                let c0 = self.get_const_u32(0);
                let conv = self.alloc_id();
                push_inst(fctx.body_insts, Op::Select, &[u32_ty, conv, val_id, c1, c0]);
                val_id = conv;
            }
            push_inst(fctx.body_insts, Op::Store, &[var_id, val_id]);
        }

        self.emit_block(&fun.body, &mut fctx)?;

        if !fctx.terminated {
            push_inst(fctx.body_insts, Op::Return, &[]);
        }

        self.functions_sec.extend_from_slice(&fn_header);
        push_inst(&mut self.functions_sec, Op::Label, &[entry_label]);
        self.functions_sec.extend_from_slice(&entry_vars_sec);
        self.functions_sec.extend_from_slice(&body_insts);
        push_inst(&mut self.functions_sec, Op::FunctionEnd, &[]);
        Ok(())
    }

    fn emit_block(&mut self, block: &naga::Block, fctx: &mut FnEmitCtx<'_>) -> Result<(), String> {
        for stmt in block.iter() {
            if fctx.terminated {
                break;
            }
            self.emit_statement(stmt, fctx)?;
        }
        Ok(())
    }

    fn start_block(label_id: Word, fctx: &mut FnEmitCtx<'_>) {
        push_inst(fctx.body_insts, Op::Label, &[label_id]);
        fctx.terminated = false;
    }

    fn emit_statement(&mut self, stmt: &naga::Statement, fctx: &mut FnEmitCtx<'_>) -> Result<(), String> {
        match *stmt {
            naga::Statement::Emit(ref range) => {
                for h in range.clone() {
                    self.ensure_expr_evaluated(h, fctx)?;
                }
            }
            naga::Statement::Block(ref inner) => {
                self.emit_block(inner, fctx)?;
            }
            naga::Statement::If {
                condition,
                ref accept,
                ref reject,
            } => {
                if accept.is_empty() && reject.is_empty() {
                    return Ok(());
                }
                let cond_id = self.ensure_expr_evaluated(condition, fctx)?;
                let merge_bb = self.alloc_id();
                if reject.is_empty() {
                    let then_bb = self.alloc_id();
                    push_inst(
                        fctx.body_insts,
                        Op::BranchConditional,
                        &[cond_id, then_bb, merge_bb],
                    );
                    Self::start_block(then_bb, fctx);
                    self.emit_block(accept, fctx)?;
                    if !fctx.terminated {
                        push_inst(fctx.body_insts, Op::Branch, &[merge_bb]);
                    }
                    Self::start_block(merge_bb, fctx);
                } else {
                    let then_bb = self.alloc_id();
                    let else_bb = self.alloc_id();
                    push_inst(
                        fctx.body_insts,
                        Op::BranchConditional,
                        &[cond_id, then_bb, else_bb],
                    );

                    Self::start_block(then_bb, fctx);
                    self.emit_block(accept, fctx)?;
                    let then_reaches_merge = !fctx.terminated;
                    if then_reaches_merge {
                        push_inst(fctx.body_insts, Op::Branch, &[merge_bb]);
                    }

                    Self::start_block(else_bb, fctx);
                    self.emit_block(reject, fctx)?;
                    let else_reaches_merge = !fctx.terminated;
                    if else_reaches_merge {
                        push_inst(fctx.body_insts, Op::Branch, &[merge_bb]);
                    }

                    if then_reaches_merge || else_reaches_merge {
                        Self::start_block(merge_bb, fctx);
                    } else {
                        fctx.terminated = true;
                    }
                }
            }
            naga::Statement::Loop {
                ref body,
                ref continuing,
                break_if,
            } => {
                let header_bb = self.alloc_id();
                let cont_bb = self.alloc_id();
                let after_bb = self.alloc_id();

                push_inst(fctx.body_insts, Op::Branch, &[header_bb]);
                Self::start_block(header_bb, fctx);

                fctx.loop_stack.push((cont_bb, after_bb));
                self.emit_block(body, fctx)?;
                fctx.loop_stack.pop();

                if !fctx.terminated {
                    push_inst(fctx.body_insts, Op::Branch, &[cont_bb]);
                }

                Self::start_block(cont_bb, fctx);
                self.emit_block(continuing, fctx)?;
                if !fctx.terminated {
                    if let Some(cond_expr) = break_if {
                        let cond_id = self.ensure_expr_evaluated(cond_expr, fctx)?;
                        push_inst(
                            fctx.body_insts,
                            Op::BranchConditional,
                            &[cond_id, after_bb, header_bb],
                        );
                    } else {
                        push_inst(fctx.body_insts, Op::Branch, &[header_bb]);
                    }
                }

                Self::start_block(after_bb, fctx);
            }
            naga::Statement::Break => {
                let &(_, after_bb) = fctx.loop_stack.last().ok_or("Break outside loop")?;
                push_inst(fctx.body_insts, Op::Branch, &[after_bb]);
                fctx.terminated = true;
            }
            naga::Statement::Continue => {
                let &(cont_bb, _) = fctx.loop_stack.last().ok_or("Continue outside loop")?;
                push_inst(fctx.body_insts, Op::Branch, &[cont_bb]);
                fctx.terminated = true;
            }
            naga::Statement::Return { value } => {
                if let Some(v) = value {
                    let vid = self.ensure_expr_evaluated(v, fctx)?;
                    push_inst(fctx.body_insts, Op::ReturnValue, &[vid]);
                } else {
                    push_inst(fctx.body_insts, Op::Return, &[]);
                }
                fctx.terminated = true;
            }
            naga::Statement::Store { pointer, value } => {
                let ptr_id = self.ensure_expr_evaluated(pointer, fctx)?;
                let mut val_id = self.ensure_expr_evaluated(value, fctx)?;
                if self.is_atomic_pointer(pointer, fctx.fn_info) {
                    let scope = self.pointer_atomic_scope(pointer, fctx.fn_info);
                    let sem = self.get_const_u32(MemorySemantics::RELAXED.bits());
                    push_inst(fctx.body_insts, Op::AtomicStore, &[ptr_id, scope, sem, val_id]);
                } else {
                    if let naga::Expression::LocalVariable(lv) = fctx.fun.expressions[pointer]
                        && fctx.bool_local_vars.contains(&lv)
                    {
                        let u32_ty = self.get_int_type(32);
                        let c1 = self.get_const_u32(1);
                        let c0 = self.get_const_u32(0);
                        let conv = self.alloc_id();
                        push_inst(fctx.body_insts, Op::Select, &[u32_ty, conv, val_id, c1, c0]);
                        val_id = conv;
                    }
                    push_inst(fctx.body_insts, Op::Store, &[ptr_id, val_id]);
                }
            }
            naga::Statement::ControlBarrier(barrier) => {
                let wg_scope = self.get_const_u32(Scope::Workgroup as u32);
                let mut sem_bits = MemorySemantics::SEQUENTIALLY_CONSISTENT;
                if barrier.contains(naga::Barrier::WORK_GROUP) {
                    sem_bits |= MemorySemantics::WORKGROUP_MEMORY;
                }
                if barrier.contains(naga::Barrier::STORAGE) {
                    sem_bits |= MemorySemantics::CROSS_WORKGROUP_MEMORY;
                }
                if sem_bits == MemorySemantics::SEQUENTIALLY_CONSISTENT {
                    sem_bits |= MemorySemantics::WORKGROUP_MEMORY;
                }
                let sem = self.get_const_u32(sem_bits.bits());
                push_inst(fctx.body_insts, Op::ControlBarrier, &[wg_scope, wg_scope, sem]);
            }
            naga::Statement::MemoryBarrier(barrier) => {
                let scope = self.get_const_u32(Scope::Device as u32);
                let mut sem_bits = MemorySemantics::SEQUENTIALLY_CONSISTENT;
                if barrier.contains(naga::Barrier::WORK_GROUP) {
                    sem_bits |= MemorySemantics::WORKGROUP_MEMORY;
                }
                if barrier.contains(naga::Barrier::STORAGE) {
                    sem_bits |= MemorySemantics::CROSS_WORKGROUP_MEMORY;
                }
                let sem = self.get_const_u32(sem_bits.bits());
                push_inst(fctx.body_insts, Op::MemoryBarrier, &[scope, sem]);
            }
            naga::Statement::Atomic {
                pointer,
                ref fun,
                value,
                result,
            } => {
                let ptr_id = self.ensure_expr_evaluated(pointer, fctx)?;
                let val_id = self.ensure_expr_evaluated(value, fctx)?;
                let val_inner = fctx.fn_info[value].ty.inner_with(&self.module.types);
                let scalar = match *val_inner {
                    naga::TypeInner::Scalar(s) => s,
                    ref other => return Err(format!("unexpected atomic value type: {other:?}")),
                };
                let res_ty = self.get_scalar_type(scalar)?;
                let scope = self.pointer_atomic_scope(pointer, fctx.fn_info);
                let sem = self.get_const_u32(MemorySemantics::RELAXED.bits());
                let op = match *fun {
                    naga::AtomicFunction::Add => Op::AtomicIAdd,
                    naga::AtomicFunction::Subtract => Op::AtomicISub,
                    naga::AtomicFunction::And => Op::AtomicAnd,
                    naga::AtomicFunction::ExclusiveOr => Op::AtomicXor,
                    naga::AtomicFunction::InclusiveOr => Op::AtomicOr,
                    naga::AtomicFunction::Min => {
                        if scalar.kind == naga::ScalarKind::Sint {
                            Op::AtomicSMin
                        } else {
                            Op::AtomicUMin
                        }
                    }
                    naga::AtomicFunction::Max => {
                        if scalar.kind == naga::ScalarKind::Sint {
                            Op::AtomicSMax
                        } else {
                            Op::AtomicUMax
                        }
                    }
                    naga::AtomicFunction::Exchange { compare: None } => Op::AtomicExchange,
                    ref other => return Err(format!("unsupported atomic function: {other:?}")),
                };
                let id = self.alloc_id();
                push_inst(fctx.body_insts, op, &[res_ty, id, ptr_id, scope, sem, val_id]);
                if let Some(res_expr) = result {
                    fctx.cached[res_expr.index()] = id;
                }
            }
            naga::Statement::Call {
                function,
                ref arguments,
                result,
            } => {
                let (callee_id, ref extra_globals) = self.helper_fn_ids[&function].clone();
                let ret_ty = match self.module.functions[function].result {
                    Some(ref r) => self.get_type_handle_id(r.ty)?,
                    None => self.get_void_type(),
                };
                let mut call_ops = Vec::with_capacity(3 + arguments.len() + extra_globals.len());
                let id = self.alloc_id();
                call_ops.push(ret_ty);
                call_ops.push(id);
                call_ops.push(callee_id);
                for &arg in arguments {
                    call_ops.push(self.ensure_expr_evaluated(arg, fctx)?);
                }
                for gv in extra_globals {
                    call_ops.push(fctx.bound_param_ids[gv]);
                }
                push_inst(fctx.body_insts, Op::FunctionCall, &call_ops);
                if let Some(res_expr) = result {
                    fctx.cached[res_expr.index()] = id;
                }
            }
            naga::Statement::SubgroupCollectiveOperation {
                op,
                collective_op,
                argument,
                result,
            } => {
                let arg_id = self.ensure_expr_evaluated(argument, fctx)?;
                let res_ty_res = &fctx.fn_info[result].ty;
                let res_ty = self.get_resolution_type_id(res_ty_res)?;
                let scalar_kind = match *res_ty_res.inner_with(&self.module.types) {
                    naga::TypeInner::Scalar(s) | naga::TypeInner::Vector { scalar: s, .. } => s.kind,
                    ref other => return Err(format!("unexpected subgroup op type: {other:?}")),
                };
                let spv_op = match (scalar_kind, op, self.options.uniform_group_reduce) {
                    (naga::ScalarKind::Sint | naga::ScalarKind::Uint, naga::SubgroupOperation::Add, false) => {
                        Op::GroupNonUniformIAdd
                    }
                    (naga::ScalarKind::Float, naga::SubgroupOperation::Add, false) => Op::GroupNonUniformFAdd,
                    (naga::ScalarKind::Sint | naga::ScalarKind::Uint, naga::SubgroupOperation::Add, true) => {
                        Op::GroupIAdd
                    }
                    (naga::ScalarKind::Float, naga::SubgroupOperation::Add, true) => Op::GroupFAdd,
                    (naga::ScalarKind::Sint | naga::ScalarKind::Uint, naga::SubgroupOperation::Mul, false) => {
                        Op::GroupNonUniformIMul
                    }
                    (naga::ScalarKind::Float, naga::SubgroupOperation::Mul, false) => Op::GroupNonUniformFMul,
                    other => return Err(format!("unsupported subgroup collective op: {other:?}")),
                };
                let grp_op = match collective_op {
                    naga::CollectiveOperation::Reduce => GroupOperation::Reduce as u32,
                    naga::CollectiveOperation::InclusiveScan => GroupOperation::InclusiveScan as u32,
                    naga::CollectiveOperation::ExclusiveScan => GroupOperation::ExclusiveScan as u32,
                };
                let sg_scope = self.get_const_u32(Scope::Subgroup as u32);
                let id = self.alloc_id();
                push_inst(
                    fctx.body_insts,
                    spv_op,
                    &[res_ty, id, sg_scope, grp_op, arg_id],
                );
                fctx.cached[result.index()] = id;
            }
            naga::Statement::SubgroupGather {
                mode,
                argument,
                result,
            } => {
                let arg_id = self.ensure_expr_evaluated(argument, fctx)?;
                let res_ty = self.get_resolution_type_id(&fctx.fn_info[result].ty)?;
                let sg_scope = self.get_const_u32(Scope::Subgroup as u32);
                let id = self.alloc_id();
                match mode {
                    naga::GatherMode::ShuffleXor(mask_expr) => {
                        let mask_id = self.ensure_expr_evaluated(mask_expr, fctx)?;
                        push_inst(
                            fctx.body_insts,
                            Op::GroupNonUniformShuffleXor,
                            &[res_ty, id, sg_scope, arg_id, mask_id],
                        );
                    }
                    naga::GatherMode::Shuffle(idx_expr) | naga::GatherMode::Broadcast(idx_expr) => {
                        let idx_id = self.ensure_expr_evaluated(idx_expr, fctx)?;
                        push_inst(
                            fctx.body_insts,
                            Op::GroupNonUniformShuffle,
                            &[res_ty, id, sg_scope, arg_id, idx_id],
                        );
                    }
                    other => return Err(format!("unsupported subgroup gather mode: {other:?}")),
                }
                fctx.cached[result.index()] = id;
            }
            ref other => return Err(format!("unsupported Statement in Kernel SPIR-V: {other:?}")),
        }
        Ok(())
    }

    fn is_atomic_pointer(
        &self,
        ptr_expr: Handle<naga::Expression>,
        fn_info: &naga::valid::FunctionInfo,
    ) -> bool {
        if let naga::TypeInner::Pointer { base, .. } = *fn_info[ptr_expr].ty.inner_with(&self.module.types) {
            matches!(self.module.types[base].inner, naga::TypeInner::Atomic(_))
        } else {
            false
        }
    }

    fn pointer_atomic_scope(
        &mut self,
        ptr_expr: Handle<naga::Expression>,
        fn_info: &naga::valid::FunctionInfo,
    ) -> Word {
        let space = match *fn_info[ptr_expr].ty.inner_with(&self.module.types) {
            naga::TypeInner::Pointer { space, .. } | naga::TypeInner::ValuePointer { space, .. } => space,
            _ => naga::AddressSpace::Storage {
                access: naga::StorageAccess::all(),
            },
        };
        let sc = match space {
            naga::AddressSpace::WorkGroup => Scope::Workgroup as u32,
            _ => Scope::Device as u32,
        };
        self.get_const_u32(sc)
    }

    fn ensure_expr_evaluated(
        &mut self,
        expr_handle: Handle<naga::Expression>,
        fctx: &mut FnEmitCtx<'_>,
    ) -> Result<Word, String> {
        let existing = fctx.cached[expr_handle.index()];
        if existing != 0 {
            return Ok(existing);
        }
        let id = self.eval_expr(expr_handle, fctx)?;
        fctx.cached[expr_handle.index()] = id;
        Ok(id)
    }

    fn emit_composite_insert_chain(
        &mut self,
        composite_ty: Word,
        components: &[Word],
        body_insts: &mut Vec<Word>,
    ) -> Word {
        // Build runtime composites via `OpConstantNull` + `OpCompositeInsert` chain (`insertelement` /
        // `insertvalue`), avoiding an upstream `SPIRV-LLVM-Translator 15` (`PoCL 6.0`) segfault in
        // `OpCompositeConstruct` -> `llvm::ConstantVector::get`.
        let mut cur = self.get_const_null(composite_ty);
        for (idx, &comp_id) in components.iter().enumerate() {
            let next = self.alloc_id();
            push_inst(
                body_insts,
                Op::CompositeInsert,
                &[composite_ty, next, comp_id, cur, idx as u32],
            );
            cur = next;
        }
        cur
    }

    fn eval_expr(
        &mut self,
        expr_handle: Handle<naga::Expression>,
        fctx: &mut FnEmitCtx<'_>,
    ) -> Result<Word, String> {
        let expr = fctx.fun.expressions[expr_handle].clone();
        let res_ty_res = &fctx.fn_info[expr_handle].ty;

        match expr {
            naga::Expression::Compose { ty, ref components } => {
                let ty_id = self.get_type_handle_id(ty)?;
                let mut comp_ids = Vec::with_capacity(components.len());
                for &c in components {
                    comp_ids.push(self.ensure_expr_evaluated(c, fctx)?);
                }
                Ok(self.emit_composite_insert_chain(ty_id, &comp_ids, fctx.body_insts))
            }
            naga::Expression::Splat { size, value } => {
                let ty_id = self.get_resolution_type_id(res_ty_res)?;
                let val_id = self.ensure_expr_evaluated(value, fctx)?;
                let comp_ids = vec![val_id; size as usize];
                Ok(self.emit_composite_insert_chain(ty_id, &comp_ids, fctx.body_insts))
            }
            naga::Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let ty_id = self.get_resolution_type_id(res_ty_res)?;
                let vec_id = self.ensure_expr_evaluated(vector, fctx)?;
                let id = self.alloc_id();
                let mut ops = vec![ty_id, id, vec_id, vec_id];
                for comp in pattern.iter().take(size as usize) {
                    ops.push(*comp as u32);
                }
                push_inst(fctx.body_insts, Op::VectorShuffle, &ops);
                Ok(id)
            }
            naga::Expression::AccessIndex { base, index } => {
                let base_id = self.ensure_expr_evaluated(base, fctx)?;
                let base_inner = fctx.fn_info[base].ty.inner_with(&self.module.types);
                match *base_inner {
                    naga::TypeInner::Pointer { .. } | naga::TypeInner::ValuePointer { .. } => {
                        let res_ptr_ty = self.get_resolution_type_id(res_ty_res)?;
                        let idx_id = self.get_const_u32(index);
                        let id = self.alloc_id();
                        let op = if fctx.dynamic_array_roots.contains(&base) {
                            Op::InBoundsPtrAccessChain
                        } else {
                            Op::InBoundsAccessChain
                        };
                        push_inst(fctx.body_insts, op, &[res_ptr_ty, id, base_id, idx_id]);
                        Ok(id)
                    }
                    _ => {
                        let res_ty = self.get_resolution_type_id(res_ty_res)?;
                        let id = self.alloc_id();
                        push_inst(
                            fctx.body_insts,
                            Op::CompositeExtract,
                            &[res_ty, id, base_id, index],
                        );
                        Ok(id)
                    }
                }
            }
            naga::Expression::Access { base, index } => {
                let base_id = self.ensure_expr_evaluated(base, fctx)?;
                let idx_id = self.ensure_expr_evaluated(index, fctx)?;
                let base_inner = fctx.fn_info[base].ty.inner_with(&self.module.types);
                let res_ty = self.get_resolution_type_id(res_ty_res)?;
                match *base_inner {
                    naga::TypeInner::Pointer { .. } | naga::TypeInner::ValuePointer { .. } => {
                        let id = self.alloc_id();
                        let op = if fctx.dynamic_array_roots.contains(&base) {
                            Op::InBoundsPtrAccessChain
                        } else {
                            Op::InBoundsAccessChain
                        };
                        push_inst(fctx.body_insts, op, &[res_ty, id, base_id, idx_id]);
                        Ok(id)
                    }
                    naga::TypeInner::Vector { .. } => {
                        let id = self.alloc_id();
                        push_inst(
                            fctx.body_insts,
                            Op::VectorExtractDynamic,
                            &[res_ty, id, base_id, idx_id],
                        );
                        Ok(id)
                    }
                    _ => {
                        // Dynamic index into by-value array: spill into Function-scope variable
                        let base_ty = self.get_resolution_type_id(&fctx.fn_info[base].ty)?;
                        let base_ptr_ty = self.get_ptr_type(StorageClass::Function, base_ty);
                        let spill_var = self.alloc_id();
                        push_inst(
                            fctx.entry_vars_sec,
                            Op::Variable,
                            &[base_ptr_ty, spill_var, StorageClass::Function as u32],
                        );
                        push_inst(fctx.body_insts, Op::Store, &[spill_var, base_id]);
                        let elem_ptr_ty = self.get_ptr_type(StorageClass::Function, res_ty);
                        let elem_ptr = self.alloc_id();
                        push_inst(
                            fctx.body_insts,
                            Op::InBoundsAccessChain,
                            &[elem_ptr_ty, elem_ptr, spill_var, idx_id],
                        );
                        let id = self.alloc_id();
                        push_inst(fctx.body_insts, Op::Load, &[res_ty, id, elem_ptr]);
                        Ok(id)
                    }
                }
            }
            naga::Expression::Load { pointer } => {
                let ptr_id = self.ensure_expr_evaluated(pointer, fctx)?;
                let res_ty = self.get_resolution_type_id(res_ty_res)?;
                if let naga::Expression::LocalVariable(lv) = fctx.fun.expressions[pointer]
                    && fctx.bool_local_vars.contains(&lv)
                {
                    let u32_ty = self.get_int_type(32);
                    let raw_id = self.alloc_id();
                    push_inst(fctx.body_insts, Op::Load, &[u32_ty, raw_id, ptr_id]);
                    let c0 = self.get_const_u32(0);
                    let id = self.alloc_id();
                    push_inst(fctx.body_insts, Op::INotEqual, &[res_ty, id, raw_id, c0]);
                    return Ok(id);
                }
                let id = self.alloc_id();
                if self.is_atomic_pointer(pointer, fctx.fn_info) {
                    let scope = self.pointer_atomic_scope(pointer, fctx.fn_info);
                    let sem = self.get_const_u32(MemorySemantics::RELAXED.bits());
                    push_inst(fctx.body_insts, Op::AtomicLoad, &[res_ty, id, ptr_id, scope, sem]);
                } else {
                    push_inst(fctx.body_insts, Op::Load, &[res_ty, id, ptr_id]);
                }
                Ok(id)
            }
            naga::Expression::Unary { op, expr: operand } => {
                let val_id = self.ensure_expr_evaluated(operand, fctx)?;
                let res_ty = self.get_resolution_type_id(res_ty_res)?;
                let scalar_kind = Self::leaf_scalar(res_ty_res.inner_with(&self.module.types))?.kind;
                let id = self.alloc_id();
                match op {
                    naga::UnaryOperator::Negate => {
                        if scalar_kind == naga::ScalarKind::Float {
                            push_inst(fctx.body_insts, Op::FNegate, &[res_ty, id, val_id]);
                            self.decorate_fp_no_fast_math(id);
                        } else {
                            push_inst(fctx.body_insts, Op::SNegate, &[res_ty, id, val_id]);
                        }
                    }
                    naga::UnaryOperator::LogicalNot => {
                        push_inst(fctx.body_insts, Op::LogicalNot, &[res_ty, id, val_id]);
                    }
                    naga::UnaryOperator::BitwiseNot => {
                        push_inst(fctx.body_insts, Op::Not, &[res_ty, id, val_id]);
                    }
                }
                Ok(id)
            }
            naga::Expression::Binary { op, left, right } => {
                let mut lhs_id = self.ensure_expr_evaluated(left, fctx)?;
                let mut rhs_id = self.ensure_expr_evaluated(right, fctx)?;
                let lhs_inner = fctx.fn_info[left].ty.inner_with(&self.module.types);
                let rhs_inner = fctx.fn_info[right].ty.inner_with(&self.module.types);
                let res_ty = self.get_resolution_type_id(res_ty_res)?;

                // Splat scalar operand in mixed Vector op Scalar / Scalar op Vector expressions
                match (lhs_inner, rhs_inner) {
                    (&naga::TypeInner::Vector { size, .. }, &naga::TypeInner::Scalar(_)) => {
                        let vec_ty = self.get_resolution_type_id(&fctx.fn_info[left].ty)?;
                        let comps = vec![rhs_id; size as usize];
                        rhs_id = self.emit_composite_insert_chain(vec_ty, &comps, fctx.body_insts);
                    }
                    (&naga::TypeInner::Scalar(_), &naga::TypeInner::Vector { size, .. }) => {
                        let vec_ty = self.get_resolution_type_id(&fctx.fn_info[right].ty)?;
                        let comps = vec![lhs_id; size as usize];
                        lhs_id = self.emit_composite_insert_chain(vec_ty, &comps, fctx.body_insts);
                    }
                    _ => {}
                }

                // Match shift-amount integer bit width to base integer bit width (e.g. `u64 << u32` -> `u64 << u64`)
                // so SPIRV-LLVM-Translator never emits mismatched-width LLVM bitcode `shl`/`lshr`/`ashr` records.
                if matches!(
                    op,
                    naga::BinaryOperator::ShiftLeft | naga::BinaryOperator::ShiftRight
                ) {
                    let lhs_sc = Self::leaf_scalar(lhs_inner)?;
                    let rhs_sc = Self::leaf_scalar(rhs_inner)?;
                    if lhs_sc.width != rhs_sc.width {
                        let conv_id = self.alloc_id();
                        push_inst(fctx.body_insts, Op::UConvert, &[res_ty, conv_id, rhs_id]);
                        rhs_id = conv_id;
                    }
                }

                let sk = Self::leaf_scalar(lhs_inner)?.kind;
                let (spv_op, is_fp_arith) = match op {
                    naga::BinaryOperator::Add => {
                        if sk == naga::ScalarKind::Float {
                            (Op::FAdd, true)
                        } else {
                            (Op::IAdd, false)
                        }
                    }
                    naga::BinaryOperator::Subtract => {
                        if sk == naga::ScalarKind::Float {
                            (Op::FSub, true)
                        } else {
                            (Op::ISub, false)
                        }
                    }
                    naga::BinaryOperator::Multiply => {
                        if sk == naga::ScalarKind::Float {
                            (Op::FMul, true)
                        } else {
                            (Op::IMul, false)
                        }
                    }
                    naga::BinaryOperator::Divide => match sk {
                        naga::ScalarKind::Float => (Op::FDiv, true),
                        naga::ScalarKind::Sint => (Op::SDiv, false),
                        _ => (Op::UDiv, false),
                    },
                    naga::BinaryOperator::Modulo => match sk {
                        naga::ScalarKind::Float => (Op::FRem, true),
                        naga::ScalarKind::Sint => (Op::SRem, false),
                        _ => (Op::UMod, false),
                    },
                    naga::BinaryOperator::And => {
                        if sk == naga::ScalarKind::Bool {
                            (Op::LogicalAnd, false)
                        } else {
                            (Op::BitwiseAnd, false)
                        }
                    }
                    naga::BinaryOperator::InclusiveOr => {
                        if sk == naga::ScalarKind::Bool {
                            (Op::LogicalOr, false)
                        } else {
                            (Op::BitwiseOr, false)
                        }
                    }
                    naga::BinaryOperator::ExclusiveOr => {
                        if sk == naga::ScalarKind::Bool {
                            (Op::LogicalNotEqual, false)
                        } else {
                            (Op::BitwiseXor, false)
                        }
                    }
                    naga::BinaryOperator::LogicalAnd => (Op::LogicalAnd, false),
                    naga::BinaryOperator::LogicalOr => (Op::LogicalOr, false),
                    naga::BinaryOperator::ShiftLeft => (Op::ShiftLeftLogical, false),
                    naga::BinaryOperator::ShiftRight => {
                        if sk == naga::ScalarKind::Sint {
                            (Op::ShiftRightArithmetic, false)
                        } else {
                            (Op::ShiftRightLogical, false)
                        }
                    }
                    naga::BinaryOperator::Equal => match sk {
                        naga::ScalarKind::Float => (Op::FOrdEqual, false),
                        naga::ScalarKind::Bool => (Op::LogicalEqual, false),
                        _ => (Op::IEqual, false),
                    },
                    naga::BinaryOperator::NotEqual => match sk {
                        naga::ScalarKind::Float => (Op::FUnordNotEqual, false),
                        naga::ScalarKind::Bool => (Op::LogicalNotEqual, false),
                        _ => (Op::INotEqual, false),
                    },
                    naga::BinaryOperator::Less => match sk {
                        naga::ScalarKind::Float => (Op::FOrdLessThan, false),
                        naga::ScalarKind::Sint => (Op::SLessThan, false),
                        _ => (Op::ULessThan, false),
                    },
                    naga::BinaryOperator::LessEqual => match sk {
                        naga::ScalarKind::Float => (Op::FOrdLessThanEqual, false),
                        naga::ScalarKind::Sint => (Op::SLessThanEqual, false),
                        _ => (Op::ULessThanEqual, false),
                    },
                    naga::BinaryOperator::Greater => match sk {
                        naga::ScalarKind::Float => (Op::FOrdGreaterThan, false),
                        naga::ScalarKind::Sint => (Op::SGreaterThan, false),
                        _ => (Op::UGreaterThan, false),
                    },
                    naga::BinaryOperator::GreaterEqual => match sk {
                        naga::ScalarKind::Float => (Op::FOrdGreaterThanEqual, false),
                        naga::ScalarKind::Sint => (Op::SGreaterThanEqual, false),
                        _ => (Op::UGreaterThanEqual, false),
                    },
                };

                let id = self.alloc_id();
                push_inst(fctx.body_insts, spv_op, &[res_ty, id, lhs_id, rhs_id]);
                if is_fp_arith {
                    self.decorate_fp_no_fast_math(id);
                }
                Ok(id)
            }
            naga::Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let mut cond_id = self.ensure_expr_evaluated(condition, fctx)?;
                let acc_id = self.ensure_expr_evaluated(accept, fctx)?;
                let rej_id = self.ensure_expr_evaluated(reject, fctx)?;
                let res_inner = res_ty_res.inner_with(&self.module.types);
                let cond_inner = fctx.fn_info[condition].ty.inner_with(&self.module.types);

                // SPIR-V < 1.4 requires OpSelect's condition to match vector arity
                if let (&naga::TypeInner::Vector { size, .. }, &naga::TypeInner::Scalar(_)) =
                    (res_inner, cond_inner)
                {
                    let b_ty = self.get_bool_type();
                    let vb_ty = self.get_vector_type(b_ty, size as u32);
                    let comps = vec![cond_id; size as usize];
                    cond_id = self.emit_composite_insert_chain(vb_ty, &comps, fctx.body_insts);
                }

                let res_ty = self.get_resolution_type_id(res_ty_res)?;
                let id = self.alloc_id();
                push_inst(
                    fctx.body_insts,
                    Op::Select,
                    &[res_ty, id, cond_id, acc_id, rej_id],
                );
                Ok(id)
            }
            naga::Expression::As {
                expr: src_expr,
                target,
            } => {
                let src_id = self.ensure_expr_evaluated(src_expr, fctx)?;
                let src_inner = fctx.fn_info[src_expr].ty.inner_with(&self.module.types);
                let src_scalar = Self::leaf_scalar(src_inner)?;
                let res_ty = self.get_resolution_type_id(res_ty_res)?;
                let src_ty = self.get_resolution_type_id(&fctx.fn_info[src_expr].ty)?;

                // Same-width integer casts (i32 <-> u32, i64 <-> u64) share identical signless
                // SPIR-V OpTypeInt under Capability::Kernel, so they are zero-op identities!
                if matches!(
                    (src_scalar.kind, target.kind),
                    (
                        naga::ScalarKind::Sint | naga::ScalarKind::Uint,
                        naga::ScalarKind::Sint | naga::ScalarKind::Uint
                    )
                ) && src_scalar.width == target.width
                {
                    debug_assert_eq!(src_ty, res_ty);
                    return Ok(src_id);
                }

                let op = match (src_scalar.kind, target.kind) {
                    (naga::ScalarKind::Float, naga::ScalarKind::Sint) => Op::ConvertFToS,
                    (naga::ScalarKind::Float, naga::ScalarKind::Uint) => Op::ConvertFToU,
                    (naga::ScalarKind::Sint, naga::ScalarKind::Float) => Op::ConvertSToF,
                    (naga::ScalarKind::Uint, naga::ScalarKind::Float) => Op::ConvertUToF,
                    (naga::ScalarKind::Float, naga::ScalarKind::Float) => Op::FConvert,
                    (naga::ScalarKind::Sint, naga::ScalarKind::Sint | naga::ScalarKind::Uint) => {
                        if target.width > src_scalar.width {
                            Op::SConvert
                        } else {
                            Op::UConvert
                        }
                    }
                    (naga::ScalarKind::Uint, naga::ScalarKind::Uint | naga::ScalarKind::Sint) => Op::UConvert,
                    other => return Err(format!("unsupported As conversion: {other:?}")),
                };
                let id = self.alloc_id();
                push_inst(fctx.body_insts, op, &[res_ty, id, src_id]);
                Ok(id)
            }
            naga::Expression::Bitcast { expr: src_expr, ty } => {
                let src_id = self.ensure_expr_evaluated(src_expr, fctx)?;
                let src_ty = self.get_resolution_type_id(&fctx.fn_info[src_expr].ty)?;
                let dst_ty = self.get_type_handle_id(ty)?;
                if src_ty == dst_ty {
                    return Ok(src_id);
                }
                let id = self.alloc_id();
                push_inst(fctx.body_insts, Op::Bitcast, &[dst_ty, id, src_id]);
                Ok(id)
            }
            naga::Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                let a0 = self.ensure_expr_evaluated(arg, fctx)?;
                let a1 = arg1.map(|h| self.ensure_expr_evaluated(h, fctx)).transpose()?;
                let a2 = arg2.map(|h| self.ensure_expr_evaluated(h, fctx)).transpose()?;
                let a3 = arg3.map(|h| self.ensure_expr_evaluated(h, fctx)).transpose()?;
                let arg_inner = fctx.fn_info[arg].ty.inner_with(&self.module.types);
                let sk = Self::leaf_scalar(arg_inner)?.kind;
                let res_ty = self.get_resolution_type_id(res_ty_res)?;

                if fun == naga::MathFunction::Abs && sk == naga::ScalarKind::Uint {
                    return Ok(a0);
                }
                if fun == naga::MathFunction::Dot {
                    let id = self.alloc_id();
                    let b0 = a1.ok_or("Dot missing second operand")?;
                    push_inst(fctx.body_insts, Op::Dot, &[res_ty, id, a0, b0]);
                    return Ok(id);
                }

                let cl_op = match fun {
                    naga::MathFunction::Abs => {
                        if sk == naga::ScalarKind::Float {
                            OpenclStd100Op::fabs
                        } else {
                            OpenclStd100Op::s_abs
                        }
                    }
                    naga::MathFunction::Fma => OpenclStd100Op::fma,
                    naga::MathFunction::Sqrt => OpenclStd100Op::sqrt,
                    naga::MathFunction::InverseSqrt => OpenclStd100Op::rsqrt,
                    naga::MathFunction::Floor => OpenclStd100Op::floor,
                    naga::MathFunction::Ceil => OpenclStd100Op::ceil,
                    naga::MathFunction::Trunc => OpenclStd100Op::trunc,
                    naga::MathFunction::Round => OpenclStd100Op::rint,
                    naga::MathFunction::Cos => OpenclStd100Op::cos,
                    naga::MathFunction::Sin => OpenclStd100Op::sin,
                    naga::MathFunction::Exp => OpenclStd100Op::exp,
                    naga::MathFunction::Log => OpenclStd100Op::log,
                    naga::MathFunction::Pow => OpenclStd100Op::pow,
                    naga::MathFunction::Min => match sk {
                        naga::ScalarKind::Float => OpenclStd100Op::fmin,
                        naga::ScalarKind::Sint => OpenclStd100Op::s_min,
                        _ => OpenclStd100Op::u_min,
                    },
                    naga::MathFunction::Max => match sk {
                        naga::ScalarKind::Float => OpenclStd100Op::fmax,
                        naga::ScalarKind::Sint => OpenclStd100Op::s_max,
                        _ => OpenclStd100Op::u_max,
                    },
                    naga::MathFunction::Clamp => match sk {
                        naga::ScalarKind::Float => OpenclStd100Op::fclamp,
                        naga::ScalarKind::Sint => OpenclStd100Op::s_clamp,
                        _ => OpenclStd100Op::u_clamp,
                    },
                    naga::MathFunction::Cross => OpenclStd100Op::cross,
                    naga::MathFunction::Length => OpenclStd100Op::length,
                    naga::MathFunction::Normalize => OpenclStd100Op::normalize,
                    naga::MathFunction::Distance => OpenclStd100Op::distance,
                    other => return Err(format!("unsupported MathFunction in Kernel SPIR-V: {other:?}")),
                };

                let id = self.alloc_id();
                let mut ops = vec![res_ty, id, self.opencl_ext_id, cl_op as u32, a0];
                if let Some(v) = a1 {
                    ops.push(v);
                }
                if let Some(v) = a2 {
                    ops.push(v);
                }
                if let Some(v) = a3 {
                    ops.push(v);
                }
                push_inst(fctx.body_insts, Op::ExtInst, &ops);
                if fun == naga::MathFunction::Fma {
                    self.decorate_fp_no_fast_math(id);
                }
                Ok(id)
            }
            ref other => Err(format!(
                "unexpected or uncached Expression in Kernel SPIR-V: {other:?}"
            )),
        }
    }

    fn leaf_scalar(inner: &naga::TypeInner) -> Result<naga::Scalar, String> {
        match *inner {
            naga::TypeInner::Scalar(s) | naga::TypeInner::Vector { scalar: s, .. } => Ok(s),
            ref other => Err(format!("expected scalar or vector type, got {other:?}")),
        }
    }
}

struct FnEmitCtx<'a> {
    fun: &'a naga::Function,
    fn_info: &'a naga::valid::FunctionInfo,
    bound_param_ids: HashMap<Handle<naga::GlobalVariable>, Word>,
    dynamic_array_roots: HashSet<Handle<naga::Expression>>,
    bool_local_vars: HashSet<Handle<naga::LocalVariable>>,
    cached: Vec<Word>,
    entry_vars_sec: &'a mut Vec<Word>,
    body_insts: &'a mut Vec<Word>,
    terminated: bool,
    loop_stack: Vec<(Word, Word)>, // (continue_bb, after_bb)
}

pub fn dump_all_smoke_modules_to_dir(dir: &std::path::Path) -> Result<(), String> {
    use crate::shaders;
    std::fs::create_dir_all(dir).map_err(|e| format!("failed creating {}: {e}", dir.display()))?;
    let specs: Vec<(&str, String, Option<u32>)> = vec![
        ("gate2_split_u32", shaders::compose_split_u32_accum_wgsl(), None),
        ("gate2_native_u64", shaders::compose_native_u64_accum_wgsl(), None),
        ("gate3_micro_probe_fma", shaders::compose_df64_micro_probe_wgsl(false), None),
        ("gate3_micro_probe_dekker", shaders::compose_df64_micro_probe_wgsl(true), None),
        ("gate3_df64_settle_fma", shaders::compose_df64_settle_oscillator_wgsl(false), None),
        ("gate3_df64_settle_dekker", shaders::compose_df64_settle_oscillator_wgsl(true), None),
        ("gate4_subgroup_unpinned", shaders::compose_subgroup_probe_wgsl(), None),
        ("gate4_subgroup_simd16", shaders::compose_subgroup_probe_wgsl(), Some(16)),
        ("gate4_subgroup_simd32", shaders::compose_subgroup_probe_wgsl(), Some(32)),
        ("gate4_workgroup_fallback", shaders::compose_workgroup_reduction_wgsl(), None),
        ("gate5_pme_charge_spread", shaders::compose_pme_charge_spread_wgsl(), None),
        ("gate5_stockham_fft", shaders::compose_stockham_fft_wgsl(), None),
    ];
    for (name, wgsl, sg) in specs {
        let compiled = compile_wgsl_to_kernel_spirv(
            name,
            &wgsl,
            KernelSpirvOptions {
                subgroup_size: sg,
                uniform_group_reduce: false,
            },
        )?;
        let path = dir.join(format!("{name}.spv"));
        std::fs::write(&path, compiled.as_bytes())
            .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Optional external `spirv-val` binary invocation when installed on the host / CI environment.
/// Returns `Ok(Some(version_line))` when `spirv-val` was found and validated all modules,
/// `Ok(None)` when `spirv-val` is not installed on `PATH`, or `Err(...)` on any validation failure.
pub fn validate_all_smoke_modules_with_spirv_val() -> Result<Option<String>, String> {
    use crate::shaders;

    let spirv_val_bin = std::env::var("SPIRV_VAL").unwrap_or_else(|_| "spirv-val".to_string());
    let ver_out = match std::process::Command::new(&spirv_val_bin).arg("--version").output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .lines()
            .next()
            .unwrap_or("spirv-val")
            .trim()
            .to_string(),
        _ => return Ok(None),
    };

    let specs: Vec<(&str, String, Option<u32>)> = vec![
        ("gate2_split_u32", shaders::compose_split_u32_accum_wgsl(), None),
        ("gate2_native_u64", shaders::compose_native_u64_accum_wgsl(), None),
        (
            "gate3_micro_probe_fma",
            shaders::compose_df64_micro_probe_wgsl(false),
            None,
        ),
        (
            "gate3_micro_probe_dekker",
            shaders::compose_df64_micro_probe_wgsl(true),
            None,
        ),
        (
            "gate3_df64_settle_fma",
            shaders::compose_df64_settle_oscillator_wgsl(false),
            None,
        ),
        (
            "gate3_df64_settle_dekker",
            shaders::compose_df64_settle_oscillator_wgsl(true),
            None,
        ),
        ("gate4_subgroup_unpinned", shaders::compose_subgroup_probe_wgsl(), None),
        ("gate4_subgroup_simd16", shaders::compose_subgroup_probe_wgsl(), Some(16)),
        ("gate4_subgroup_simd32", shaders::compose_subgroup_probe_wgsl(), Some(32)),
        (
            "gate4_workgroup_fallback",
            shaders::compose_workgroup_reduction_wgsl(),
            None,
        ),
        (
            "gate5_pme_charge_spread",
            shaders::compose_pme_charge_spread_wgsl(),
            None,
        ),
        ("gate5_stockham_fft", shaders::compose_stockham_fft_wgsl(), None),
    ];

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    for (name, wgsl, sg) in &specs {
        let compiled = compile_wgsl_to_kernel_spirv(
            name,
            wgsl,
            KernelSpirvOptions {
                subgroup_size: *sg,
                uniform_group_reduce: false,
            },
        )?;
        let spv_path = tmp_dir.join(format!("gpu_smoke_check_{pid}_{name}.spv"));
        std::fs::write(&spv_path, compiled.as_bytes())
            .map_err(|e| format!("failed writing {}: {e}", spv_path.display()))?;

        let envs: &[&str] = if compiled.uses_int64_atomics
            || compiled.uses_subgroups
            || compiled.pinned_subgroup_size.is_some()
        {
            &["spv1.3", "spv1.4"]
        } else {
            &["opencl2.2", "spv1.3", "spv1.4"]
        };
        for env in envs {
            let out = std::process::Command::new(&spirv_val_bin)
                .arg("--target-env")
                .arg(env)
                .arg(&spv_path)
                .output()
                .map_err(|e| format!("failed spawning {spirv_val_bin}: {e}"))?;
            if !out.status.success() {
                let _ = std::fs::remove_file(&spv_path);
                return Err(format!(
                    "spirv-val --target-env {env} failed for {name}:\n{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        let _ = std::fs::remove_file(&spv_path);
    }

    Ok(Some(format!("{ver_out} ({}/{} modules valid)", specs.len(), specs.len())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders;

    fn assert_kernel_spirv_invariants(
        name: &str,
        compiled: &CompiledKernelSpirv,
        expect_u64_atomics: bool,
        expect_subgroups: bool,
        expect_pinned_sg: Option<u32>,
    ) {
        assert_eq!(compiled.words[0], spirv::MAGIC_NUMBER, "{name}: bad magic");
        assert_eq!(compiled.uses_int64_atomics, expect_u64_atomics, "{name}: u64 atomics flag");
        assert_eq!(compiled.uses_subgroups, expect_subgroups, "{name}: subgroups flag");
        assert_eq!(compiled.pinned_subgroup_size, expect_pinned_sg, "{name}: pinned sg");

        // Scan instruction stream to verify Kernel capability, Physical64 OpenCL memory model,
        // OpenCL.std import, absence of Shader-only OpTypeInt signedness=1, and FPFastMathMode.
        let mut idx = 5;
        let mut saw_cap_kernel = false;
        let mut saw_cap_addr = false;
        let mut saw_mem_model = false;
        let mut saw_opencl_ext = false;
        let mut saw_pinned_sg = false;
        let mut fp_no_fast_math_count = 0usize;

        while idx < compiled.words.len() {
            let header = compiled.words[idx];
            let wc = (header >> 16) as usize;
            let op = header & 0xFFFF;
            assert!(wc >= 1 && idx + wc <= compiled.words.len(), "{name}: malformed inst");
            let args = &compiled.words[idx + 1..idx + wc];

            if op == (Op::Capability as u32) {
                if args[0] == (Capability::Kernel as u32) {
                    saw_cap_kernel = true;
                }
                if args[0] == (Capability::Addresses as u32) {
                    saw_cap_addr = true;
                }
            } else if op == (Op::ExtInstImport as u32) {
                saw_opencl_ext = true;
            } else if op == (Op::MemoryModel as u32) {
                assert_eq!(args[0], AddressingModel::Physical64 as u32);
                assert_eq!(args[1], MemoryModel::OpenCL as u32);
                saw_mem_model = true;
            } else if op == (Op::TypeInt as u32) {
                assert_eq!(args[2], 0, "{name}: Kernel SPIR-V requires OpTypeInt signedness == 0");
            } else if op == (Op::ExecutionMode as u32)
                && args[1] == (ExecutionMode::SubgroupSize as u32)
            {
                assert_eq!(Some(args[2]), expect_pinned_sg);
                saw_pinned_sg = true;
            } else if op == (Op::Decorate as u32) && args[1] == (Decoration::FPFastMathMode as u32) {
                assert_eq!(args[2], 0);
                fp_no_fast_math_count += 1;
            }
            idx += wc;
        }

        assert!(saw_cap_kernel && saw_cap_addr, "{name}: missing Kernel/Addresses caps");
        assert!(saw_mem_model, "{name}: missing Physical64 OpenCL MemoryModel");
        assert!(saw_opencl_ext, "{name}: missing OpenCL.std import");
        assert_eq!(saw_pinned_sg, expect_pinned_sg.is_some(), "{name}: SubgroupSize pinning mismatch");
        if name.contains("df64") || name.contains("micro_probe") {
            assert!(
                fp_no_fast_math_count > 5,
                "{name}: expected FPFastMathMode None decorations on DF64 operations"
            );
        }
    }

    #[test]
    fn all_smoke_wgsl_modules_compile_to_kernel_spirv() {
        let cases: Vec<(&str, String, bool, bool, Option<u32>)> = vec![
            ("gate2_split_u32", shaders::compose_split_u32_accum_wgsl(), false, false, None),
            ("gate2_native_u64", shaders::compose_native_u64_accum_wgsl(), true, false, None),
            ("gate3_micro_probe_fma", shaders::compose_df64_micro_probe_wgsl(false), false, false, None),
            ("gate3_micro_probe_dekker", shaders::compose_df64_micro_probe_wgsl(true), false, false, None),
            ("gate3_df64_settle_fma", shaders::compose_df64_settle_oscillator_wgsl(false), false, false, None),
            ("gate3_df64_settle_dekker", shaders::compose_df64_settle_oscillator_wgsl(true), false, false, None),
            ("gate4_subgroup_unpinned", shaders::compose_subgroup_probe_wgsl(), false, true, None),
            ("gate4_subgroup_simd16", shaders::compose_subgroup_probe_wgsl(), false, true, Some(16)),
            ("gate4_subgroup_simd32", shaders::compose_subgroup_probe_wgsl(), false, true, Some(32)),
            ("gate4_workgroup_fallback", shaders::compose_workgroup_reduction_wgsl(), false, false, None),
            ("gate5_pme_charge_spread", shaders::compose_pme_charge_spread_wgsl(), false, false, None),
            ("gate5_stockham_fft", shaders::compose_stockham_fft_wgsl(), false, false, None),
        ];

        for (name, wgsl, u64_atom, sg, pin) in cases {
            let compiled = compile_wgsl_to_kernel_spirv(
                name,
                &wgsl,
                KernelSpirvOptions {
                    subgroup_size: pin,
                    uniform_group_reduce: false,
                },
            )
            .unwrap_or_else(|e| panic!("{name}: Kernel SPIR-V compilation failed: {e}"));
            assert_kernel_spirv_invariants(name, &compiled, u64_atom, sg, pin);
        }

        // Also run external `spirv-val` automatically whenever available on PATH!
        if let Some(ver) = validate_all_smoke_modules_with_spirv_val().expect("spirv-val check failed") {
            eprintln!("Validated all Kernel SPIR-V modules with {ver}");
        }
    }

    #[test]
    fn bool_local_variables_lower_to_u32_function_storage() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    var flag: bool = false;
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        flag = !flag;
        workgroupBarrier();
    }
    out[lid.x] = select(0u, 1u, flag);
}
"#;
        let compiled = compile_wgsl_to_kernel_spirv("bool_lv_test", wgsl, KernelSpirvOptions::default())
            .expect("bool local var shader failed to compile");
        assert_kernel_spirv_invariants("bool_lv_test", &compiled, false, false, None);

        // Verify zero `OpTypePointer Function OpTypeBool` instructions exist in the module.
        let mut idx = 5;
        let mut bool_ty_id = None;
        let mut saw_ptr_fn_bool = false;
        while idx < compiled.words.len() {
            let wc = (compiled.words[idx] >> 16) as usize;
            let op = compiled.words[idx] & 0xFFFF;
            let args = &compiled.words[idx + 1..idx + wc];
            if op == (Op::TypeBool as u32) {
                bool_ty_id = Some(args[0]);
            } else if op == (Op::TypePointer as u32)
                && args[1] == (StorageClass::Function as u32)
                && Some(args[2]) == bool_ty_id
            {
                saw_ptr_fn_bool = true;
            }
            idx += wc;
        }
        assert!(
            !saw_ptr_fn_bool,
            "Function-scope bool local variable must lower to u32 storage rather than OpTypePointer Function Bool"
        );
    }
}
