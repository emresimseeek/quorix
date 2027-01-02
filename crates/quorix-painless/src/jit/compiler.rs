//! Direct TypedScript IR -> Cranelift IR lowering with zero hardware traps.
//!
//! Statically typed primitives stay in native `i32`/`i64`/`f32`/`f64`/`i8`
//! registers (unboxed fast path). Dynamic `def` operations, strings,
//! collections, globals, doc values, and allowlisted stdlib calls lower to
//! `DefValue` pairs plus indirect calls through the `ScriptHelperVtable`
//! function-pointer table loaded from `*mut ScriptVmCtx` (never external
//! PC-relative relocations).
//!
//! Loop back-edges, function entry, integer division/modulo, null
//! dereferences, and negative integer indices branch through cold `brif`
//! error blocks that return non-zero status codes; the module intentionally
//! emits zero Cranelift trap opcodes and zero `udiv`/`sdiv`/`urem`/`srem`
//! instructions.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::immediates::{Ieee32, Ieee64};
use cranelift_codegen::ir::{
    AbiParam, Block, ExtFuncData, ExternalName, FuncRef, Function, InstBuilder, MemFlagsData,
    Signature, StackSlotData, StackSlotKind, Type, UserExternalName, UserExternalNameRef, Value,
    types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use crate::allowlist;
use crate::ast::{AssignOp, BinaryOp, Literal, PostfixOp, UnaryOp};
use crate::bytecode::{CallSite, Constant};
use crate::error::{CompileError, CompileResult};
use crate::ir::{
    PainlessType, TypedBlock, TypedCatchClause, TypedExpr, TypedExprKind, TypedFunctionDecl,
    TypedScript, TypedStmt, TypedVarDecl,
};
use crate::runtime_error::{
    ERR_CALL_DEPTH_EXCEEDED, ERR_DIVISION_BY_ZERO, ERR_FUEL_EXHAUSTED, ERR_NULL_POINTER,
};
use crate::token::Span;
use crate::value::ValueTag;
use crate::vm_ctx::{CANCEL_CHECK_MASK, ScriptHelperVtable, ScriptVmCtx};

use super::runtime::{
    CMP_EQ, CMP_FULL_MATCH, CMP_GE, CMP_GT, CMP_LE, CMP_LT, CMP_MATCH, CMP_NE, CMP_REF_EQ,
    CMP_REF_NE, GLOBAL_CTX, GLOBAL_DOC, GLOBAL_PARAMS, GLOBAL_SCORE, GLOBAL_STATE, OP_ADD,
    OP_BITAND, OP_BITNOT, OP_BITOR, OP_BITXOR, OP_DIV, OP_MOD, OP_MUL, OP_NEG, OP_SHL, OP_SHR,
    OP_SUB, OP_USHR, UNBOX_BOOL, UNBOX_F32, UNBOX_F64, UNBOX_I32, UNBOX_I64,
};

const OFF_CTX_HELPERS: i32 = offset_of!(ScriptVmCtx, helpers) as i32;
const OFF_CTX_FUEL: i32 = offset_of!(ScriptVmCtx, fuel) as i32;
const OFF_CTX_CALL_DEPTH: i32 = offset_of!(ScriptVmCtx, call_depth) as i32;
const OFF_CTX_MAX_CALL_DEPTH: i32 = offset_of!(ScriptVmCtx, max_call_depth) as i32;
const OFF_CTX_RET_TAG: i32 = offset_of!(ScriptVmCtx, ret_val) as i32;
const OFF_CTX_RET_PAYLOAD: i32 = offset_of!(ScriptVmCtx, ret_val) as i32 + 8;

const OFF_ALLOC_LIST: i32 = offset_of!(ScriptHelperVtable, alloc_list) as i32;
const OFF_LIST_PUSH: i32 = offset_of!(ScriptHelperVtable, list_push) as i32;
const OFF_ALLOC_MAP: i32 = offset_of!(ScriptHelperVtable, alloc_map) as i32;
const OFF_MAP_INSERT: i32 = offset_of!(ScriptHelperVtable, map_insert) as i32;
const OFF_SET_ERROR: i32 = offset_of!(ScriptHelperVtable, set_error) as i32;
const OFF_CHECK_CANCEL: i32 = offset_of!(ScriptHelperVtable, check_cancel) as i32;
const OFF_LOAD_CONST: i32 = offset_of!(ScriptHelperVtable, load_const) as i32;
const OFF_LOAD_GLOBAL: i32 = offset_of!(ScriptHelperVtable, load_global) as i32;
const OFF_STATIC_FIELD: i32 = offset_of!(ScriptHelperVtable, static_field) as i32;
const OFF_UNARY_DYNAMIC: i32 = offset_of!(ScriptHelperVtable, unary_dynamic) as i32;
const OFF_BINARY_DYNAMIC: i32 = offset_of!(ScriptHelperVtable, binary_dynamic) as i32;
const OFF_CONCAT: i32 = offset_of!(ScriptHelperVtable, concat) as i32;
const OFF_COMPARE: i32 = offset_of!(ScriptHelperVtable, compare) as i32;
const OFF_TRUTHY: i32 = offset_of!(ScriptHelperVtable, truthy) as i32;
const OFF_UNBOX: i32 = offset_of!(ScriptHelperVtable, unbox) as i32;
const OFF_DIV_I64: i32 = offset_of!(ScriptHelperVtable, div_i64) as i32;
const OFF_GET_MEMBER: i32 = offset_of!(ScriptHelperVtable, get_member) as i32;
const OFF_SET_MEMBER: i32 = offset_of!(ScriptHelperVtable, set_member) as i32;
const OFF_GET_INDEX: i32 = offset_of!(ScriptHelperVtable, get_index) as i32;
const OFF_SET_INDEX: i32 = offset_of!(ScriptHelperVtable, set_index) as i32;
const OFF_ARRAY_LENGTH: i32 = offset_of!(ScriptHelperVtable, array_length) as i32;
const OFF_CALL_STATIC: i32 = offset_of!(ScriptHelperVtable, call_static) as i32;
const OFF_CALL_METHOD: i32 = offset_of!(ScriptHelperVtable, call_method) as i32;
const OFF_NEW_OBJECT: i32 = offset_of!(ScriptHelperVtable, new_object) as i32;
const OFF_NEW_ARRAY_SIZE: i32 = offset_of!(ScriptHelperVtable, new_array_size) as i32;
const OFF_INSTANCE_OF: i32 = offset_of!(ScriptHelperVtable, instance_of) as i32;
const OFF_ITER_LEN: i32 = offset_of!(ScriptHelperVtable, iter_len) as i32;
const OFF_ITER_GET: i32 = offset_of!(ScriptHelperVtable, iter_get) as i32;
const OFF_EMIT: i32 = offset_of!(ScriptHelperVtable, emit) as i32;
const OFF_THROW: i32 = offset_of!(ScriptHelperVtable, throw) as i32;
const OFF_CATCH_ERROR: i32 = offset_of!(ScriptHelperVtable, catch_error) as i32;

/// Lowered Cranelift module ready for JIT execution or object emission.
#[derive(Debug, Clone)]
pub struct CompiledClifModule {
    /// Functions in declaration order; index 0 is the exported main entry.
    pub functions: Vec<ClifFunction>,
    /// String/pattern constant pool.
    pub constants: Vec<Constant>,
    /// Resolved method call sites.
    pub call_sites: Vec<CallSite>,
    /// Script context.
    pub context: crate::context::ScriptContext,
    /// Inferred script result type.
    pub result_type: Option<PainlessType>,
}

impl CompiledClifModule {
    /// Returns the main function.
    #[must_use]
    pub fn main_function(&self) -> Option<&ClifFunction> {
        self.functions.first()
    }

    /// Returns all `(name, Function)` pairs for verifier passes and tests.
    #[must_use]
    pub fn function_refs(&self) -> Vec<(String, &Function)> {
        self.functions
            .iter()
            .map(|function| (function.name.clone(), &function.function))
            .collect()
    }
}

/// One lowered Cranelift function.
#[derive(Debug, Clone)]
pub struct ClifFunction {
    /// Symbolic function name (main is `quorix_script_main`).
    pub name: String,
    /// Lowered Cranelift function body and signature.
    pub function: Function,
    /// Whether this is the script main entry.
    pub is_main: bool,
    /// Declared parameter types (user functions only).
    pub param_types: Vec<PainlessType>,
    /// Declared return type.
    pub return_type: PainlessType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TyRepr {
    Void,
    I32,
    I64,
    F32,
    F64,
    Bool,
    Def,
}

impl TyRepr {
    fn of(ty: &PainlessType) -> Self {
        match ty {
            PainlessType::Int | PainlessType::Byte | PainlessType::Short | PainlessType::Char => {
                Self::I32
            }
            PainlessType::Long => Self::I64,
            PainlessType::Float => Self::F32,
            PainlessType::Double => Self::F64,
            PainlessType::Boolean => Self::Bool,
            PainlessType::Void => Self::Void,
            _ => Self::Def,
        }
    }

    fn clif_type(self) -> Type {
        match self {
            Self::Void | Self::Def => types::I64,
            Self::I32 => types::I32,
            Self::I64 => types::I64,
            Self::F32 => types::F32,
            Self::F64 => types::F64,
            Self::Bool => types::I8,
        }
    }

    fn abi_types(self) -> Vec<Type> {
        match self {
            Self::Void => Vec::new(),
            Self::Def => vec![types::I64, types::I64],
            other => vec![other.clif_type()],
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum TypedValue {
    Void,
    I32(Value),
    I64(Value),
    F32(Value),
    F64(Value),
    Bool(Value),
    Def { tag: Value, payload: Value },
}

impl TypedValue {
    fn repr(self) -> TyRepr {
        match self {
            Self::Void => TyRepr::Void,
            Self::I32(_) => TyRepr::I32,
            Self::I64(_) => TyRepr::I64,
            Self::F32(_) => TyRepr::F32,
            Self::F64(_) => TyRepr::F64,
            Self::Bool(_) => TyRepr::Bool,
            Self::Def { .. } => TyRepr::Def,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Slot {
    I32(Variable),
    I64(Variable),
    F32(Variable),
    F64(Variable),
    Bool(Variable),
    Def { tag: Variable, payload: Variable },
}

impl Slot {
    fn repr(self) -> TyRepr {
        match self {
            Self::I32(_) => TyRepr::I32,
            Self::I64(_) => TyRepr::I64,
            Self::F32(_) => TyRepr::F32,
            Self::F64(_) => TyRepr::F64,
            Self::Bool(_) => TyRepr::Bool,
            Self::Def { .. } => TyRepr::Def,
        }
    }
}

#[derive(Debug, Clone)]
struct UserFunctionInfo {
    index: usize,
    signature: Signature,
    param_types: Vec<PainlessType>,
    return_type: PainlessType,
}

#[derive(Debug, Clone, Copy)]
struct LoopContext {
    break_block: Block,
    continue_block: Block,
    update_used: bool,
}

#[derive(Debug, Clone, Copy)]
struct HandlerContext {
    target: Block,
    used: bool,
}

#[derive(Default)]
struct Pool {
    constants: Vec<Constant>,
    string_ids: HashMap<String, u32>,
    call_sites: Vec<CallSite>,
}

impl Pool {
    fn intern_str(&mut self, value: &str) -> u32 {
        if let Some(id) = self.string_ids.get(value) {
            return *id;
        }
        let id = u32::try_from(self.constants.len()).unwrap_or(u32::MAX);
        self.constants.push(Constant::Str(value.to_owned()));
        self.string_ids.insert(value.to_owned(), id);
        id
    }

    fn add_pattern(&mut self, source: String, flags: u32) -> u32 {
        let id = u32::try_from(self.constants.len()).unwrap_or(u32::MAX);
        self.constants.push(Constant::Pattern { source, flags });
        id
    }

    fn add_call(&mut self, site: CallSite) -> u32 {
        let id = u32::try_from(self.call_sites.len()).unwrap_or(u32::MAX);
        self.call_sites.push(site);
        id
    }
}

/// Lowers a type-checked script into a backend-independent Cranelift module.
pub fn compile_clif_module(
    ir: &TypedScript,
    target: TargetFrontendConfig,
) -> CompileResult<CompiledClifModule> {
    if ir.extended {
        return Err(CompileError::from_span(
            ir.span,
            "the script uses members that only the interpreter has",
            "<script>",
        ));
    }
    let module = Compiler::new(target).compile(ir)?;
    if let Some(member) = crate::jit::runtime::unknown_member(&module.call_sites) {
        return Err(CompileError::from_span(
            ir.span,
            format!("only the interpreter has {member}"),
            "<script>",
        ));
    }
    Ok(module)
}

/// Lowers a typed script using the host machine's Cranelift frontend config.
pub fn compile_clif_module_for_host(ir: &TypedScript) -> CompileResult<CompiledClifModule> {
    let builder =
        cranelift_jit::JITBuilder::with_flags(&[], cranelift_module::default_libcall_names())
            .map_err(|err| {
                CompileError::new(
                    1,
                    1,
                    0,
                    format!("failed to create host Cranelift target: {err}"),
                    "jit",
                )
            })?;
    let module = cranelift_jit::JITModule::new(builder);
    use cranelift_module::Module as _;
    compile_clif_module(ir, module.target_config())
}

struct Compiler {
    target: TargetFrontendConfig,
    pool: Pool,
    functions: Vec<UserFunctionInfo>,
    function_map: HashMap<(String, usize), UserFunctionInfo>,
}

impl Compiler {
    fn new(target: TargetFrontendConfig) -> Self {
        Self {
            target,
            pool: Pool::default(),
            functions: Vec::new(),
            function_map: HashMap::new(),
        }
    }

    fn compile(mut self, ir: &TypedScript) -> CompileResult<CompiledClifModule> {
        // Plan user functions (index 0 reserved for main).
        let mut planned: Vec<&TypedFunctionDecl> = Vec::new();
        for stmt in &ir.statements {
            if let TypedStmt::Function(function) = stmt {
                let index = 1 + planned.len();
                let param_types: Vec<PainlessType> =
                    function.parameters.iter().map(|p| p.ty.clone()).collect();
                let signature =
                    build_user_signature(&self.target, &param_types, &function.return_ty);
                let info = UserFunctionInfo {
                    index,
                    signature,
                    param_types,
                    return_type: function.return_ty.clone(),
                };
                self.function_map.insert(
                    (function.name.clone(), function.parameters.len()),
                    info.clone(),
                );
                self.functions.push(info);
                planned.push(function);
            }
        }

        let mut clif_functions = Vec::with_capacity(1 + planned.len());
        // Main entry function.
        let main_fn = {
            let mut func_ctx = FunctionBuilderContext::new();
            let mut func = Function::new();
            func.signature = build_main_signature(&self.target);
            func.name = cranelift_codegen::ir::UserFuncName::user(0, 0);
            let mut lower = LowerFunction::new(
                &mut func,
                &mut func_ctx,
                &self.target,
                &mut self.pool,
                &self.function_map,
                None,
                &ir.statements,
            )?;
            lower.lower_main()?;
            lower.finish()?;
            ClifFunction {
                name: "quorix_script_main".to_owned(),
                function: func,
                is_main: true,
                param_types: Vec::new(),
                return_type: ir.result_type.clone().unwrap_or(PainlessType::Def),
            }
        };
        clif_functions.push(main_fn);

        for (offset, decl) in planned.iter().enumerate() {
            let info = &self.functions[offset];
            let mut func_ctx = FunctionBuilderContext::new();
            let mut func = Function::new();
            func.signature = info.signature.clone();
            func.name = cranelift_codegen::ir::UserFuncName::user(0, info.index as u32);
            let mut lower = LowerFunction::new(
                &mut func,
                &mut func_ctx,
                &self.target,
                &mut self.pool,
                &self.function_map,
                Some((decl, info.clone())),
                &decl.body.statements,
            )?;
            lower.lower_user_function()?;
            lower.finish()?;
            clif_functions.push(ClifFunction {
                name: decl.name.clone(),
                function: func,
                is_main: false,
                param_types: info.param_types.clone(),
                return_type: info.return_type.clone(),
            });
        }

        Ok(CompiledClifModule {
            functions: clif_functions,
            constants: self.pool.constants,
            call_sites: self.pool.call_sites,
            context: ir.context,
            result_type: ir.result_type.clone(),
        })
    }
}

fn abi_params_for_repr(repr: TyRepr, params: &mut Vec<AbiParam>) {
    for ty in repr.abi_types() {
        params.push(AbiParam::new(ty));
    }
}

fn build_main_signature(target: &TargetFrontendConfig) -> Signature {
    let mut sig = Signature::new(target.default_call_conv);
    sig.params.push(AbiParam::new(target.pointer_type()));
    sig.returns.push(AbiParam::new(types::I32));
    sig
}

/// x86_64 returns at most two integers in registers, and one of them is the status code. A `def`
/// result needs two more, so the callee leaves it in the return slots of the script context and
/// the caller loads it right after the call.
fn returns_through_ctx(repr: TyRepr) -> bool {
    matches!(repr, TyRepr::Def)
}

fn build_user_signature(
    target: &TargetFrontendConfig,
    param_types: &[PainlessType],
    return_type: &PainlessType,
) -> Signature {
    let mut sig = Signature::new(CallConv::Fast);
    sig.params.push(AbiParam::new(target.pointer_type()));
    for ty in param_types {
        abi_params_for_repr(TyRepr::of(ty), &mut sig.params);
    }
    sig.returns.push(AbiParam::new(types::I32));
    let return_repr = TyRepr::of(return_type);
    if !returns_through_ctx(return_repr) {
        abi_params_for_repr(return_repr, &mut sig.returns);
    }
    sig
}

fn parse_regex_flags(flags: &str) -> u32 {
    let mut mask = 0_u32;
    for flag in flags.chars() {
        mask |= match flag {
            'd' => crate::regex_engine::UNIX_LINES,
            'i' => crate::regex_engine::CASE_INSENSITIVE,
            'x' => crate::regex_engine::COMMENTS,
            'm' => crate::regex_engine::MULTILINE,
            'l' => crate::regex_engine::LITERAL,
            's' => crate::regex_engine::DOTALL,
            'u' => crate::regex_engine::UNICODE_CASE,
            'U' => crate::regex_engine::UNICODE_CHARACTER_CLASS,
            _ => 0,
        };
    }
    mask
}

fn assign_to_binary(op: AssignOp) -> BinaryOp {
    match op {
        AssignOp::AddAssign => BinaryOp::Add,
        AssignOp::SubAssign => BinaryOp::Sub,
        AssignOp::MulAssign => BinaryOp::Mul,
        AssignOp::DivAssign => BinaryOp::Div,
        AssignOp::ModAssign => BinaryOp::Mod,
        AssignOp::BitAndAssign => BinaryOp::BitAnd,
        AssignOp::BitOrAssign => BinaryOp::BitOr,
        AssignOp::BitXorAssign => BinaryOp::BitXor,
        AssignOp::ShlAssign => BinaryOp::Shl,
        AssignOp::ShrAssign => BinaryOp::Shr,
        AssignOp::UShrAssign => BinaryOp::UShr,
        AssignOp::Assign => BinaryOp::Add,
    }
}

fn binary_op_code(op: BinaryOp) -> i32 {
    match op {
        BinaryOp::Add => OP_ADD,
        BinaryOp::Sub => OP_SUB,
        BinaryOp::Mul => OP_MUL,
        BinaryOp::Div => OP_DIV,
        BinaryOp::Mod => OP_MOD,
        BinaryOp::BitAnd => OP_BITAND,
        BinaryOp::BitOr => OP_BITOR,
        BinaryOp::BitXor => OP_BITXOR,
        BinaryOp::Shl => OP_SHL,
        BinaryOp::Shr => OP_SHR,
        BinaryOp::UShr => OP_USHR,
        _ => OP_ADD,
    }
}

fn compare_op_code(op: BinaryOp) -> i32 {
    match op {
        BinaryOp::Eq => CMP_EQ,
        BinaryOp::NotEq => CMP_NE,
        BinaryOp::RefEq => CMP_REF_EQ,
        BinaryOp::RefNotEq => CMP_REF_NE,
        BinaryOp::Lt => CMP_LT,
        BinaryOp::Le => CMP_LE,
        BinaryOp::Gt => CMP_GT,
        BinaryOp::Ge => CMP_GE,
        BinaryOp::Match => CMP_MATCH,
        BinaryOp::FullMatch => CMP_FULL_MATCH,
        _ => CMP_EQ,
    }
}

struct LowerFunction<'a, 'b> {
    builder: FunctionBuilder<'b>,
    target: TargetFrontendConfig,
    ctx_ptr: Value,
    helpers_ptr: Value,
    ptr_ty: Type,
    c_call_conv: CallConv,
    pool: &'a mut Pool,
    function_map: &'a HashMap<(String, usize), UserFunctionInfo>,
    user_name_refs: Vec<UserExternalNameRef>,
    user_func_refs: HashMap<usize, FuncRef>,
    is_main: bool,
    return_repr: TyRepr,
    return_block: Block,
    return_used: bool,
    error_block: Option<Block>,
    propagate_block: Option<Block>,
    scopes: Vec<HashMap<String, Slot>>,
    loops: Vec<LoopContext>,
    handlers: Vec<HandlerContext>,
    terminated: bool,
    statements: &'a [TypedStmt],
}

impl<'a, 'b> LowerFunction<'a, 'b> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        func: &'b mut Function,
        func_ctx: &'b mut FunctionBuilderContext,
        target: &TargetFrontendConfig,
        pool: &'a mut Pool,
        function_map: &'a HashMap<(String, usize), UserFunctionInfo>,
        user: Option<(&TypedFunctionDecl, UserFunctionInfo)>,
        statements: &'a [TypedStmt],
    ) -> CompileResult<Self> {
        let pointer_ty = target.pointer_type();
        let c_call_conv = target.default_call_conv;
        let function_count = function_map.len();
        let mut user_name_refs = Vec::with_capacity(function_count + 1);
        for index in 0..=function_count {
            user_name_refs
                .push(func.declare_imported_user_function(UserExternalName::new(0, index as u32)));
        }
        let return_repr = user
            .as_ref()
            .map_or(TyRepr::Void, |(_, info)| TyRepr::of(&info.return_type));
        let mut builder = FunctionBuilder::new(func, func_ctx);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let params = builder.block_params(entry).to_vec();
        let ctx_ptr = params[0];
        let helpers_ptr = builder.ins().load(
            pointer_ty,
            MemFlagsData::trusted(),
            ctx_ptr,
            OFF_CTX_HELPERS,
        );
        let return_block = builder.create_block();
        if user.is_none() {
            builder.append_block_param(return_block, types::I64);
            builder.append_block_param(return_block, types::I64);
        } else {
            for ty in return_repr.abi_types() {
                builder.append_block_param(return_block, ty);
            }
        }
        let mut lower = Self {
            builder,
            target: *target,
            ctx_ptr,
            helpers_ptr,
            ptr_ty: pointer_ty,
            c_call_conv,
            pool,
            function_map,
            user_name_refs,
            user_func_refs: HashMap::new(),
            is_main: user.is_none(),
            return_repr,
            return_block,
            return_used: false,
            error_block: None,
            propagate_block: None,
            scopes: vec![HashMap::new()],
            loops: Vec::new(),
            handlers: Vec::new(),
            terminated: false,
            statements,
        };
        if let Some((decl, info)) = user {
            // Bind parameters from entry block params.
            let mut param_index = 1usize;
            for (index, parameter) in decl.parameters.iter().enumerate() {
                let repr = TyRepr::of(&parameter.ty);
                let slot = match repr {
                    TyRepr::I32 => {
                        let var = lower.builder.declare_var(types::I32);
                        lower.builder.def_var(var, params[param_index]);
                        param_index += 1;
                        Slot::I32(var)
                    }
                    TyRepr::I64 => {
                        let var = lower.builder.declare_var(types::I64);
                        lower.builder.def_var(var, params[param_index]);
                        param_index += 1;
                        Slot::I64(var)
                    }
                    TyRepr::F32 => {
                        let var = lower.builder.declare_var(types::F32);
                        lower.builder.def_var(var, params[param_index]);
                        param_index += 1;
                        Slot::F32(var)
                    }
                    TyRepr::F64 => {
                        let var = lower.builder.declare_var(types::F64);
                        lower.builder.def_var(var, params[param_index]);
                        param_index += 1;
                        Slot::F64(var)
                    }
                    TyRepr::Bool => {
                        let var = lower.builder.declare_var(types::I8);
                        lower.builder.def_var(var, params[param_index]);
                        param_index += 1;
                        Slot::Bool(var)
                    }
                    TyRepr::Def => {
                        let tag_var = lower.builder.declare_var(types::I64);
                        let payload_var = lower.builder.declare_var(types::I64);
                        lower.builder.def_var(tag_var, params[param_index]);
                        lower.builder.def_var(payload_var, params[param_index + 1]);
                        param_index += 2;
                        Slot::Def {
                            tag: tag_var,
                            payload: payload_var,
                        }
                    }
                    TyRepr::Void => {
                        let _ = info;
                        return Err(CompileError::from_span(
                            parameter.span,
                            "void parameter is not supported",
                            parameter.name.as_str(),
                        ));
                    }
                };
                lower
                    .scopes
                    .last_mut()
                    .expect("root scope")
                    .insert(parameter.name.clone(), slot);
                let _ = index;
            }
            lower.emit_call_depth_check()?;
        }
        Ok(lower)
    }

    fn lower_main(&mut self) -> CompileResult<()> {
        let statements = self.statements;
        let last_index = statements.len().saturating_sub(1);
        for (index, stmt) in statements.iter().enumerate() {
            if self.terminated {
                break;
            }
            match stmt {
                TypedStmt::Function(_) => {}
                TypedStmt::Expr { expr, .. } if index == last_index => {
                    let value = self.compile_expr(expr)?;
                    let (tag, payload) = self.box_value(value)?;
                    self.jump_return(&[tag, payload]);
                }
                _ => self.compile_stmt(stmt)?,
            }
        }
        if !self.terminated {
            let tag = self.builder.ins().iconst(types::I64, 0);
            let payload = self.builder.ins().iconst(types::I64, 0);
            self.jump_return(&[tag, payload]);
        }
        Ok(())
    }

    fn lower_user_function(&mut self) -> CompileResult<()> {
        let statements = self.statements;
        for stmt in statements {
            if self.terminated {
                break;
            }
            self.compile_stmt(stmt)?;
        }
        if !self.terminated {
            let args = self.default_return_values();
            self.jump_return(&args);
        }
        Ok(())
    }

    fn default_return_values(&mut self) -> Vec<Value> {
        match self.return_repr {
            TyRepr::Void => Vec::new(),
            TyRepr::I32 => vec![self.builder.ins().iconst(types::I32, 0)],
            TyRepr::I64 => vec![self.builder.ins().iconst(types::I64, 0)],
            TyRepr::F32 => vec![self.builder.ins().f32const(Ieee32::with_bits(0))],
            TyRepr::F64 => vec![self.builder.ins().f64const(Ieee64::with_bits(0))],
            TyRepr::Bool => vec![self.builder.ins().iconst(types::I8, 0)],
            TyRepr::Def => vec![
                self.builder.ins().iconst(types::I64, 0),
                self.builder.ins().iconst(types::I64, 0),
            ],
        }
    }

    fn store_ctx_return(&mut self, tag: Value, payload: Value) {
        for (value, offset) in [(tag, OFF_CTX_RET_TAG), (payload, OFF_CTX_RET_PAYLOAD)] {
            self.builder
                .ins()
                .store(MemFlagsData::trusted(), value, self.ctx_ptr, offset);
        }
    }

    fn finish(mut self) -> CompileResult<()> {
        let propagate = self.propagate_block;
        if let Some(block) = propagate {
            self.builder.switch_to_block(block);
            let status = self.builder.block_params(block)[0];
            let mut returns = vec![status];
            if !returns_through_ctx(self.return_repr) {
                returns.extend(self.zero_abi_values(self.return_repr));
            }
            self.builder.ins().return_(&returns);
        }
        let error = self.error_block;
        if let Some(block) = error {
            self.builder.switch_to_block(block);
            let code = self.builder.block_params(block)[0];
            let status = self.call_helper_raw(
                OFF_SET_ERROR,
                &[self.ptr_ty, types::I32],
                &[self.ctx_ptr, code],
            );
            let mut returns = vec![status];
            if !returns_through_ctx(self.return_repr) {
                returns.extend(self.zero_abi_values(self.return_repr));
            }
            self.builder.ins().return_(&returns);
        }
        if self.return_used {
            self.builder.switch_to_block(self.return_block);
            if self.is_main {
                let params = self.builder.block_params(self.return_block).to_vec();
                self.store_ctx_return(params[0], params[1]);
                let ok = self.builder.ins().iconst(types::I32, 0);
                self.builder.ins().return_(&[ok]);
            } else {
                let params = self.builder.block_params(self.return_block).to_vec();
                let depth = self.builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    OFF_CTX_CALL_DEPTH,
                );
                let zero = self.builder.ins().iconst(types::I32, 0);
                let minus_one = self.builder.ins().iadd_imm_s(depth, -1);
                let positive = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, depth, zero);
                let next_depth = self.builder.ins().select(positive, minus_one, zero);
                self.builder.ins().store(
                    MemFlagsData::trusted(),
                    next_depth,
                    self.ctx_ptr,
                    OFF_CTX_CALL_DEPTH,
                );
                let ok = self.builder.ins().iconst(types::I32, 0);
                let mut returns = vec![ok];
                if returns_through_ctx(self.return_repr) {
                    self.store_ctx_return(params[0], params[1]);
                } else {
                    returns.extend(params);
                }
                self.builder.ins().return_(&returns);
            }
        }
        self.builder.seal_all_blocks();
        let target = self.target;
        self.builder.finalize(target);
        Ok(())
    }

    fn zero_abi_values(&mut self, repr: TyRepr) -> Vec<Value> {
        match repr {
            TyRepr::Void => Vec::new(),
            TyRepr::I32 => vec![self.builder.ins().iconst(types::I32, 0)],
            TyRepr::I64 => vec![self.builder.ins().iconst(types::I64, 0)],
            TyRepr::F32 => vec![self.builder.ins().f32const(Ieee32::with_bits(0))],
            TyRepr::F64 => vec![self.builder.ins().f64const(Ieee64::with_bits(0))],
            TyRepr::Bool => vec![self.builder.ins().iconst(types::I8, 0)],
            TyRepr::Def => vec![
                self.builder.ins().iconst(types::I64, 0),
                self.builder.ins().iconst(types::I64, 0),
            ],
        }
    }

    fn jump_return(&mut self, args: &[Value]) {
        self.return_used = true;
        self.builder.ins().jump(
            self.return_block,
            args.iter()
                .copied()
                .map(Into::into)
                .collect::<Vec<_>>()
                .as_slice(),
        );
        self.terminated = true;
    }

    fn ensure_error_block(&mut self) -> Block {
        if let Some(block) = self.error_block {
            return block;
        }
        let block = self.builder.create_block();
        self.builder.append_block_param(block, types::I32);
        self.builder.set_cold_block(block);
        self.error_block = Some(block);
        block
    }

    fn ensure_propagate_block(&mut self) -> Block {
        if let Some(block) = self.propagate_block {
            return block;
        }
        let block = self.builder.create_block();
        self.builder.append_block_param(block, types::I32);
        self.builder.set_cold_block(block);
        self.propagate_block = Some(block);
        block
    }

    fn emit_native_error_if(&mut self, cond: Value, code: i32) {
        let code_val = self.builder.ins().iconst(types::I32, i64::from(code));
        let cont = self.builder.create_block();
        if let Some(handler) = self.handlers.last_mut() {
            let target = handler.target;
            handler.used = true;
            self.builder
                .ins()
                .brif(cond, target, &[code_val.into()], cont, &[]);
        } else {
            let error_block = self.ensure_error_block();
            self.builder
                .ins()
                .brif(cond, error_block, &[code_val.into()], cont, &[]);
        }
        self.builder.switch_to_block(cont);
    }

    fn emit_call_depth_check(&mut self) -> CompileResult<()> {
        let max_depth = self.builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            OFF_CTX_MAX_CALL_DEPTH,
        );
        let depth = self.builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            OFF_CTX_CALL_DEPTH,
        );
        let exceeded = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, depth, max_depth);
        self.emit_native_error_if(exceeded, ERR_CALL_DEPTH_EXCEEDED);
        let next = self.builder.ins().iadd_imm_s(depth, 1);
        self.builder.ins().store(
            MemFlagsData::trusted(),
            next,
            self.ctx_ptr,
            OFF_CTX_CALL_DEPTH,
        );
        Ok(())
    }

    fn call_helper_raw(&mut self, field_offset: i32, arg_types: &[Type], args: &[Value]) -> Value {
        let callee = self.builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.helpers_ptr,
            field_offset,
        );
        let mut sig = Signature::new(self.c_call_conv);
        for ty in arg_types {
            sig.params.push(AbiParam::new(*ty));
        }
        sig.returns.push(AbiParam::new(types::I32));
        let sig_ref = self.builder.import_signature(sig);
        let call = self.builder.ins().call_indirect(sig_ref, callee, args);
        let results = self.builder.inst_results(call);
        results[0]
    }

    fn call_helper_checked(&mut self, field_offset: i32, arg_types: &[Type], args: &[Value]) {
        let status = self.call_helper_raw(field_offset, arg_types, args);
        self.branch_on_status(status);
    }

    fn branch_on_status(&mut self, status: Value) {
        let is_err = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
        let cont = self.builder.create_block();
        if let Some(handler) = self.handlers.last_mut() {
            let target = handler.target;
            handler.used = true;
            self.builder
                .ins()
                .brif(is_err, target, &[status.into()], cont, &[]);
        } else {
            let propagate = self.ensure_propagate_block();
            self.builder
                .ins()
                .brif(is_err, propagate, &[status.into()], cont, &[]);
        }
        self.builder.switch_to_block(cont);
    }

    fn load_ret_def(&mut self) -> (Value, Value) {
        let tag = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            OFF_CTX_RET_TAG,
        );
        let payload = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            OFF_CTX_RET_PAYLOAD,
        );
        (tag, payload)
    }

    fn load_ret_value(&mut self, repr: TyRepr) -> TypedValue {
        match repr {
            TyRepr::Void => TypedValue::Void,
            TyRepr::I32 => {
                let payload = self.builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    OFF_CTX_RET_PAYLOAD,
                );
                TypedValue::I32(self.builder.ins().ireduce(types::I32, payload))
            }
            TyRepr::I64 => {
                let payload = self.builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    OFF_CTX_RET_PAYLOAD,
                );
                TypedValue::I64(payload)
            }
            TyRepr::F32 => {
                let payload = self.builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    OFF_CTX_RET_PAYLOAD,
                );
                let value = self
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlagsData::new(), payload);
                TypedValue::F32(self.builder.ins().fdemote(types::F32, value))
            }
            TyRepr::F64 => {
                let payload = self.builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    OFF_CTX_RET_PAYLOAD,
                );
                let value = self
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlagsData::new(), payload);
                TypedValue::F64(value)
            }
            TyRepr::Bool => {
                let payload = self.builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    OFF_CTX_RET_PAYLOAD,
                );
                TypedValue::Bool(self.builder.ins().icmp_imm_s(IntCC::NotEqual, payload, 0))
            }
            TyRepr::Def => {
                let (tag, payload) = self.load_ret_def();
                TypedValue::Def { tag, payload }
            }
        }
    }

    fn box_value(&mut self, value: TypedValue) -> CompileResult<(Value, Value)> {
        Ok(match value {
            TypedValue::Void => (
                self.builder.ins().iconst(types::I64, 0),
                self.builder.ins().iconst(types::I64, 0),
            ),
            TypedValue::I32(v) => {
                let tag = self.builder.ins().iconst(types::I64, ValueTag::I32 as i64);
                let payload = self.builder.ins().sextend(types::I64, v);
                (tag, payload)
            }
            TypedValue::I64(v) => {
                let tag = self.builder.ins().iconst(types::I64, ValueTag::I64 as i64);
                (tag, v)
            }
            TypedValue::F32(v) => {
                let promoted = self.builder.ins().fpromote(types::F64, v);
                let bits = self
                    .builder
                    .ins()
                    .bitcast(types::I64, MemFlagsData::new(), promoted);
                let tag = self.builder.ins().iconst(types::I64, ValueTag::F64 as i64);
                (tag, bits)
            }
            TypedValue::F64(v) => {
                let bits = self
                    .builder
                    .ins()
                    .bitcast(types::I64, MemFlagsData::new(), v);
                let tag = self.builder.ins().iconst(types::I64, ValueTag::F64 as i64);
                (tag, bits)
            }
            TypedValue::Bool(v) => {
                let tag = self.builder.ins().iconst(types::I64, ValueTag::Bool as i64);
                let payload = self.builder.ins().uextend(types::I64, v);
                (tag, payload)
            }
            TypedValue::Def { tag, payload } => (tag, payload),
        })
    }

    fn coerce(&mut self, value: TypedValue, target: TyRepr) -> CompileResult<TypedValue> {
        if value.repr() == target {
            return Ok(value);
        }
        match target {
            TyRepr::Void => Ok(TypedValue::Void),
            TyRepr::Def => {
                let (tag, payload) = self.box_value(value)?;
                Ok(TypedValue::Def { tag, payload })
            }
            TyRepr::I32 => match value {
                TypedValue::I32(v) => Ok(TypedValue::I32(v)),
                TypedValue::I64(v) => {
                    Ok(TypedValue::I32(self.builder.ins().ireduce(types::I32, v)))
                }
                TypedValue::F32(v) => Ok(TypedValue::I32(
                    self.builder.ins().fcvt_to_sint_sat(types::I32, v),
                )),
                TypedValue::F64(v) => Ok(TypedValue::I32(
                    self.builder.ins().fcvt_to_sint_sat(types::I32, v),
                )),
                TypedValue::Def { tag, payload } => {
                    self.unbox_via_helper(UNBOX_I32, tag, payload, TyRepr::I32)
                }
                _ => Ok(value),
            },
            TyRepr::I64 => match value {
                TypedValue::I32(v) => {
                    Ok(TypedValue::I64(self.builder.ins().sextend(types::I64, v)))
                }
                TypedValue::I64(v) => Ok(TypedValue::I64(v)),
                TypedValue::F32(v) => Ok(TypedValue::I64(
                    self.builder.ins().fcvt_to_sint_sat(types::I64, v),
                )),
                TypedValue::F64(v) => Ok(TypedValue::I64(
                    self.builder.ins().fcvt_to_sint_sat(types::I64, v),
                )),
                TypedValue::Def { tag, payload } => {
                    self.unbox_via_helper(UNBOX_I64, tag, payload, TyRepr::I64)
                }
                _ => Ok(value),
            },
            TyRepr::F32 => match value {
                TypedValue::I32(v) => Ok(TypedValue::F32(
                    self.builder.ins().fcvt_from_sint(types::F32, v),
                )),
                TypedValue::I64(v) => Ok(TypedValue::F32(
                    self.builder.ins().fcvt_from_sint(types::F32, v),
                )),
                TypedValue::F32(v) => Ok(TypedValue::F32(v)),
                TypedValue::F64(v) => {
                    Ok(TypedValue::F32(self.builder.ins().fdemote(types::F32, v)))
                }
                TypedValue::Def { tag, payload } => {
                    self.unbox_via_helper(UNBOX_F32, tag, payload, TyRepr::F32)
                }
                _ => Ok(value),
            },
            TyRepr::F64 => match value {
                TypedValue::I32(v) => Ok(TypedValue::F64(
                    self.builder.ins().fcvt_from_sint(types::F64, v),
                )),
                TypedValue::I64(v) => Ok(TypedValue::F64(
                    self.builder.ins().fcvt_from_sint(types::F64, v),
                )),
                TypedValue::F32(v) => {
                    Ok(TypedValue::F64(self.builder.ins().fpromote(types::F64, v)))
                }
                TypedValue::F64(v) => Ok(TypedValue::F64(v)),
                TypedValue::Def { tag, payload } => {
                    self.unbox_via_helper(UNBOX_F64, tag, payload, TyRepr::F64)
                }
                _ => Ok(value),
            },
            TyRepr::Bool => match value {
                TypedValue::Bool(v) => Ok(TypedValue::Bool(v)),
                TypedValue::Def { tag, payload } => {
                    self.unbox_via_helper(UNBOX_BOOL, tag, payload, TyRepr::Bool)
                }
                _ => Ok(value),
            },
        }
    }

    fn unbox_via_helper(
        &mut self,
        kind: i32,
        tag: Value,
        payload: Value,
        target: TyRepr,
    ) -> CompileResult<TypedValue> {
        let kind_val = self.builder.ins().iconst(types::I32, i64::from(kind));
        self.call_helper_checked(
            OFF_UNBOX,
            &[self.ptr_ty, types::I32, types::I64, types::I64],
            &[self.ctx_ptr, kind_val, tag, payload],
        );
        Ok(self.load_ret_value(target))
    }

    fn truthy(&mut self, value: TypedValue) -> CompileResult<Value> {
        match value {
            TypedValue::Bool(v) => Ok(v),
            TypedValue::Def { tag, payload } => {
                self.call_helper_checked(
                    OFF_TRUTHY,
                    &[self.ptr_ty, types::I64, types::I64],
                    &[self.ctx_ptr, tag, payload],
                );
                match self.load_ret_value(TyRepr::Bool) {
                    TypedValue::Bool(v) => Ok(v),
                    _ => Ok(self.builder.ins().iconst(types::I8, 0)),
                }
            }
            _ => Err(CompileError::new(
                1,
                1,
                0,
                "condition must be boolean",
                "condition",
            )),
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn lookup_slot(&self, name: &str) -> Option<Slot> {
        for scope in self.scopes.iter().rev() {
            if let Some(slot) = scope.get(name) {
                return Some(*slot);
            }
        }
        None
    }

    fn define_slot(&mut self, name: &str, slot: Slot) {
        self.scopes
            .last_mut()
            .expect("scope exists")
            .insert(name.to_owned(), slot);
    }

    fn read_slot(&mut self, slot: Slot) -> TypedValue {
        match slot {
            Slot::I32(v) => TypedValue::I32(self.builder.use_var(v)),
            Slot::I64(v) => TypedValue::I64(self.builder.use_var(v)),
            Slot::F32(v) => TypedValue::F32(self.builder.use_var(v)),
            Slot::F64(v) => TypedValue::F64(self.builder.use_var(v)),
            Slot::Bool(v) => TypedValue::Bool(self.builder.use_var(v)),
            Slot::Def { tag, payload } => TypedValue::Def {
                tag: self.builder.use_var(tag),
                payload: self.builder.use_var(payload),
            },
        }
    }

    fn write_slot(&mut self, slot: Slot, value: TypedValue) -> CompileResult<()> {
        let coerced = self.coerce(value, slot.repr())?;
        match (slot, coerced) {
            (Slot::I32(v), TypedValue::I32(x)) => self.builder.def_var(v, x),
            (Slot::I64(v), TypedValue::I64(x)) => self.builder.def_var(v, x),
            (Slot::F32(v), TypedValue::F32(x)) => self.builder.def_var(v, x),
            (Slot::F64(v), TypedValue::F64(x)) => self.builder.def_var(v, x),
            (Slot::Bool(v), TypedValue::Bool(x)) => self.builder.def_var(v, x),
            (Slot::Def { tag, payload }, TypedValue::Def { tag: t, payload: p }) => {
                self.builder.def_var(tag, t);
                self.builder.def_var(payload, p);
            }
            _ => {
                return Err(CompileError::new(
                    1,
                    1,
                    0,
                    "internal coercion mismatch",
                    "coercion",
                ));
            }
        }
        Ok(())
    }

    fn allocate_slot(&mut self, repr: TyRepr) -> Slot {
        match repr {
            TyRepr::I32 => Slot::I32(self.builder.declare_var(types::I32)),
            TyRepr::I64 => Slot::I64(self.builder.declare_var(types::I64)),
            TyRepr::F32 => Slot::F32(self.builder.declare_var(types::F32)),
            TyRepr::F64 => Slot::F64(self.builder.declare_var(types::F64)),
            TyRepr::Bool => Slot::Bool(self.builder.declare_var(types::I8)),
            TyRepr::Def | TyRepr::Void => Slot::Def {
                tag: self.builder.declare_var(types::I64),
                payload: self.builder.declare_var(types::I64),
            },
        }
    }

    fn compile_stmt(&mut self, stmt: &TypedStmt) -> CompileResult<()> {
        if self.terminated {
            return Ok(());
        }
        match stmt {
            TypedStmt::Block(block) => self.compile_block(block),
            TypedStmt::VarDecl(decl) => self.compile_var_decl(decl),
            TypedStmt::Function(_) => Ok(()),
            TypedStmt::Expr { expr, .. } => {
                let _ = self.compile_expr(expr)?;
                Ok(())
            }
            TypedStmt::If {
                condition,
                then_branch,
                else_branch,
                ..
            } => self.compile_if(condition, then_branch, else_branch.as_deref()),
            TypedStmt::For {
                init,
                condition,
                update,
                body,
                ..
            } => self.compile_for(init.as_deref(), condition.as_ref(), update, body),
            TypedStmt::ForEach {
                var_ty,
                var_name,
                iterable,
                body,
                ..
            } => self.compile_foreach(var_ty, var_name, iterable, body),
            TypedStmt::While {
                condition, body, ..
            } => self.compile_while(condition, body),
            TypedStmt::DoWhile {
                body, condition, ..
            } => self.compile_do_while(body, condition),
            TypedStmt::Try {
                body,
                catches,
                finally,
                ..
            } => self.compile_try(body, catches, finally.as_ref()),
            TypedStmt::Return { value, ty, span } => {
                if self.is_main {
                    let def = match value {
                        Some(expr) => {
                            let val = self.compile_expr(expr)?;
                            self.box_value(val)?
                        }
                        None => (
                            self.builder.ins().iconst(types::I64, 0),
                            self.builder.ins().iconst(types::I64, 0),
                        ),
                    };
                    self.jump_return(&[def.0, def.1]);
                } else {
                    let target_repr = self.return_repr;
                    if target_repr == TyRepr::Void {
                        self.jump_return(&[]);
                    } else {
                        let value = match value {
                            Some(expr) => {
                                let val = self.compile_expr(expr)?;
                                self.coerce(val, target_repr)?
                            }
                            None => {
                                let _ = ty;
                                return Err(CompileError::from_span(
                                    *span,
                                    "missing return value",
                                    "return",
                                ));
                            }
                        };
                        let args = self.flatten_value(value);
                        self.jump_return(&args);
                    }
                }
                Ok(())
            }
            TypedStmt::Break { span } => {
                let Some(loop_ctx) = self.loops.last().copied() else {
                    return Err(CompileError::from_span(
                        *span,
                        "break statement is not inside a loop",
                        "break",
                    ));
                };
                let target = loop_ctx.break_block;
                self.builder.ins().jump(target, &[]);
                self.terminated = true;
                Ok(())
            }
            TypedStmt::Continue { span } => {
                let Some(last) = self.loops.last_mut() else {
                    return Err(CompileError::from_span(
                        *span,
                        "continue statement is not inside a loop",
                        "continue",
                    ));
                };
                let target = last.continue_block;
                last.update_used = true;
                self.builder.ins().jump(target, &[]);
                self.terminated = true;
                Ok(())
            }
            TypedStmt::Throw { value, .. } => {
                let val = self.compile_expr(value)?;
                let (tag, payload) = self.box_value(val)?;
                let status = self.call_helper_raw(
                    OFF_THROW,
                    &[self.ptr_ty, types::I64, types::I64],
                    &[self.ctx_ptr, tag, payload],
                );
                if let Some(handler) = self.handlers.last_mut() {
                    let target = handler.target;
                    handler.used = true;
                    self.builder.ins().jump(target, &[status.into()]);
                } else {
                    let propagate = self.ensure_propagate_block();
                    self.builder.ins().jump(propagate, &[status.into()]);
                }
                self.terminated = true;
                Ok(())
            }
            TypedStmt::Empty { .. } => Ok(()),
        }
    }

    fn flatten_value(&self, value: TypedValue) -> Vec<Value> {
        match value {
            TypedValue::Void => Vec::new(),
            TypedValue::I32(v)
            | TypedValue::I64(v)
            | TypedValue::F32(v)
            | TypedValue::F64(v)
            | TypedValue::Bool(v) => vec![v],
            TypedValue::Def { tag, payload } => vec![tag, payload],
        }
    }

    fn compile_block(&mut self, block: &TypedBlock) -> CompileResult<()> {
        self.push_scope();
        for stmt in &block.statements {
            if self.terminated {
                break;
            }
            self.compile_stmt(stmt)?;
        }
        self.pop_scope();
        Ok(())
    }

    fn compile_var_decl(&mut self, decl: &TypedVarDecl) -> CompileResult<()> {
        for declarator in &decl.declarators {
            let target = TyRepr::of(&declarator.ty);
            let value = match &declarator.init {
                Some(init) => {
                    let value = self.compile_expr(init)?;
                    self.coerce(value, target)?
                }
                None => self.default_value(target),
            };
            let slot = self.allocate_slot(target);
            self.write_slot(slot, value)?;
            self.define_slot(&declarator.name, slot);
        }
        Ok(())
    }

    fn default_value(&mut self, repr: TyRepr) -> TypedValue {
        match repr {
            TyRepr::Void => TypedValue::Void,
            TyRepr::I32 => TypedValue::I32(self.builder.ins().iconst(types::I32, 0)),
            TyRepr::I64 => TypedValue::I64(self.builder.ins().iconst(types::I64, 0)),
            TyRepr::F32 => TypedValue::F32(self.builder.ins().f32const(Ieee32::with_bits(0))),
            TyRepr::F64 => TypedValue::F64(self.builder.ins().f64const(Ieee64::with_bits(0))),
            TyRepr::Bool => TypedValue::Bool(self.builder.ins().iconst(types::I8, 0)),
            TyRepr::Def => {
                let tag = self.builder.ins().iconst(types::I64, 0);
                let payload = self.builder.ins().iconst(types::I64, 0);
                TypedValue::Def { tag, payload }
            }
        }
    }

    fn compile_try(
        &mut self,
        body: &TypedBlock,
        catches: &[TypedCatchClause],
        finally: Option<&TypedBlock>,
    ) -> CompileResult<()> {
        if catches.is_empty() && finally.is_none() {
            return self.compile_block(body);
        }
        // Native code has one handler for every exception.
        if let Some(catch) = catches.iter().find(|catch| {
            catches.len() > 1
                || catch
                    .exception_types
                    .iter()
                    .all(|class| class.name != "Exception")
        }) {
            return Err(CompileError::from_span(
                catch.span,
                "native code cannot choose a catch by its class",
                "catch",
            ));
        }
        let catch_clause = catches.first();
        let catch_block = catch_clause.map(|_| {
            let block = self.builder.create_block();
            self.builder.append_block_param(block, types::I32);
            block
        });
        let finally_error_handler = if catch_clause.is_none() && finally.is_some() {
            let block = self.builder.create_block();
            self.builder.append_block_param(block, types::I32);
            Some(block)
        } else {
            None
        };
        let handler_target = catch_block.or(finally_error_handler);
        if let Some(target) = handler_target {
            self.handlers.push(HandlerContext {
                target,
                used: false,
            });
        }
        self.compile_block(body)?;
        let handler = self.handlers.pop();
        let mut merge: Option<Block> = None;
        if !self.terminated {
            if let Some(fin) = finally {
                self.compile_block(fin)?;
            }
            if !self.terminated {
                let m = self.ensure_merge(&mut merge);
                self.builder.ins().jump(m, &[]);
                self.terminated = true;
            }
        }
        if let Some(clause) = catch_clause {
            if let Some(handler) = handler
                && handler.used
            {
                let block = handler.target;
                self.builder.switch_to_block(block);
                self.terminated = false;
                let status = self.builder.block_params(block)[0];
                let call_status = self.call_helper_raw(
                    OFF_CATCH_ERROR,
                    &[self.ptr_ty, types::I32],
                    &[self.ctx_ptr, status],
                );
                let is_err = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, call_status, 0);
                let propagate = self.ensure_propagate_block();
                let cont = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(is_err, propagate, &[call_status.into()], cont, &[]);
                self.builder.switch_to_block(cont);
                self.terminated = false;
                let (tag, payload) = self.load_ret_def();
                let catch_repr = TyRepr::of(&clause.ty);
                let catch_value = self.coerce(TypedValue::Def { tag, payload }, catch_repr)?;
                self.push_scope();
                let slot = self.allocate_slot(catch_repr);
                self.write_slot(slot, catch_value)?;
                self.define_slot(&clause.name, slot);
                for stmt in &clause.body.statements {
                    if self.terminated {
                        break;
                    }
                    self.compile_stmt(stmt)?;
                }
                self.pop_scope();
                if !self.terminated {
                    if let Some(fin) = finally {
                        self.compile_block(fin)?;
                    }
                    if !self.terminated {
                        let m = self.ensure_merge(&mut merge);
                        self.builder.ins().jump(m, &[]);
                        self.terminated = true;
                    }
                }
            }
        } else if let Some(fin) = finally {
            let _ = fin;
            if let Some(handler) = handler
                && handler.used
            {
                let block = handler.target;
                self.builder.switch_to_block(block);
                self.terminated = false;
                let status = self.builder.block_params(block)[0];
                let _ = self.call_helper_raw(
                    OFF_SET_ERROR,
                    &[self.ptr_ty, types::I32],
                    &[self.ctx_ptr, status],
                );
                if let Some(fin) = finally {
                    self.compile_block(fin)?;
                }
                if !self.terminated {
                    let propagate = self.ensure_propagate_block();
                    self.builder.ins().jump(propagate, &[status.into()]);
                    self.terminated = true;
                }
            }
        }
        match merge {
            Some(block) => {
                self.builder.switch_to_block(block);
                self.terminated = false;
            }
            None => {
                self.terminated = true;
            }
        }
        Ok(())
    }

    fn ensure_merge(&mut self, merge: &mut Option<Block>) -> Block {
        if let Some(block) = *merge {
            return block;
        }
        let block = self.builder.create_block();
        *merge = Some(block);
        block
    }

    fn compile_if(
        &mut self,
        condition: &TypedExpr,
        then_branch: &TypedStmt,
        else_branch: Option<&TypedStmt>,
    ) -> CompileResult<()> {
        let cond_val = self.compile_expr(condition)?;
        let cond = self.truthy(cond_val)?;
        let then_block = self.builder.create_block();
        let else_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(cond, then_block, &[], else_block, &[]);
        let mut merge: Option<Block> = None;
        self.builder.switch_to_block(then_block);
        self.terminated = false;
        self.compile_stmt(then_branch)?;
        if !self.terminated {
            let block = self.builder.create_block();
            self.builder.ins().jump(block, &[]);
            merge = Some(block);
        }
        self.builder.switch_to_block(else_block);
        self.terminated = false;
        if let Some(else_branch) = else_branch {
            self.compile_stmt(else_branch)?;
        }
        if !self.terminated {
            let block = match merge {
                Some(block) => block,
                None => {
                    let block = self.builder.create_block();
                    merge = Some(block);
                    block
                }
            };
            self.builder.ins().jump(block, &[]);
        }
        match merge {
            Some(block) => {
                self.builder.switch_to_block(block);
                self.terminated = false;
            }
            None => {
                self.terminated = true;
            }
        }
        Ok(())
    }

    fn emit_fuel_check_and_backedge(&mut self, header: Block) {
        let fuel = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            OFF_CTX_FUEL,
        );
        let positive = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThan, fuel, 0);
        let error_block = self.ensure_error_block();
        let code_val = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(ERR_FUEL_EXHAUSTED));
        let cont = self.builder.create_block();
        self.builder
            .ins()
            .brif(positive, cont, &[], error_block, &[code_val.into()]);
        self.builder.switch_to_block(cont);
        // Poll cooperative cancellation every 4,096 loop back-edges on a cold branch.
        // Jumps straight to `error_block` so `try/catch` cannot swallow cancellation.
        let mask = self.builder.ins().iconst(types::I64, CANCEL_CHECK_MASK);
        let masked = self.builder.ins().band(fuel, mask);
        let should_check = self.builder.ins().icmp_imm_s(IntCC::Equal, masked, 0);
        let cancel_block = self.builder.create_block();
        let dec_block = self.builder.create_block();
        self.builder.set_cold_block(cancel_block);
        self.builder
            .ins()
            .brif(should_check, cancel_block, &[], dec_block, &[]);
        self.builder.switch_to_block(cancel_block);
        let status = self.call_helper_raw(OFF_CHECK_CANCEL, &[self.ptr_ty], &[self.ctx_ptr]);
        let ok = self.builder.ins().icmp_imm_s(IntCC::Equal, status, 0);
        self.builder
            .ins()
            .brif(ok, dec_block, &[], error_block, &[status.into()]);
        self.builder.switch_to_block(dec_block);
        let next = self.builder.ins().iadd_imm_s(fuel, -1);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), next, self.ctx_ptr, OFF_CTX_FUEL);
        self.builder.ins().jump(header, &[]);
    }

    fn compile_while(&mut self, condition: &TypedExpr, body: &TypedStmt) -> CompileResult<()> {
        let header = self.builder.create_block();
        let body_block = self.builder.create_block();
        let exit = self.builder.create_block();
        let latch = self.builder.create_block();
        self.builder.ins().jump(header, &[]);
        self.builder.switch_to_block(header);
        self.terminated = false;
        let cond_val = self.compile_expr(condition)?;
        let cond = self.truthy(cond_val)?;
        self.builder.ins().brif(cond, body_block, &[], exit, &[]);
        self.builder.switch_to_block(body_block);
        self.terminated = false;
        self.loops.push(LoopContext {
            break_block: exit,
            continue_block: latch,
            update_used: false,
        });
        self.compile_stmt(body)?;
        let body_falls = !self.terminated;
        if body_falls {
            self.builder.ins().jump(latch, &[]);
        }
        let loop_ctx = self.loops.pop().expect("loop ctx");
        if body_falls || loop_ctx.update_used {
            self.builder.switch_to_block(latch);
            self.terminated = false;
            self.emit_fuel_check_and_backedge(header);
        }
        self.builder.switch_to_block(exit);
        self.terminated = false;
        Ok(())
    }

    fn compile_do_while(&mut self, body: &TypedStmt, condition: &TypedExpr) -> CompileResult<()> {
        let body_block = self.builder.create_block();
        let cond_block = self.builder.create_block();
        let latch = self.builder.create_block();
        let exit = self.builder.create_block();
        self.builder.ins().jump(body_block, &[]);
        self.builder.switch_to_block(body_block);
        self.terminated = false;
        self.loops.push(LoopContext {
            break_block: exit,
            continue_block: cond_block,
            update_used: false,
        });
        self.compile_stmt(body)?;
        let body_falls = !self.terminated;
        if body_falls {
            self.builder.ins().jump(cond_block, &[]);
        }
        let loop_ctx = self.loops.pop().expect("loop ctx");
        if body_falls || loop_ctx.update_used {
            self.builder.switch_to_block(cond_block);
            self.terminated = false;
            let cond_val = self.compile_expr(condition)?;
            let cond = self.truthy(cond_val)?;
            self.builder.ins().brif(cond, latch, &[], exit, &[]);
            self.builder.switch_to_block(latch);
            self.terminated = false;
            self.emit_fuel_check_and_backedge(body_block);
            self.builder.switch_to_block(exit);
            self.terminated = false;
        } else {
            self.terminated = true;
        }
        Ok(())
    }

    fn compile_for(
        &mut self,
        init: Option<&TypedStmt>,
        condition: Option<&TypedExpr>,
        update: &[TypedExpr],
        body: &TypedStmt,
    ) -> CompileResult<()> {
        self.push_scope();
        if let Some(init) = init {
            self.compile_stmt(init)?;
        }
        let header = self.builder.create_block();
        let body_block = self.builder.create_block();
        let update_block = self.builder.create_block();
        let latch = self.builder.create_block();
        let exit = self.builder.create_block();
        self.builder.ins().jump(header, &[]);
        self.builder.switch_to_block(header);
        self.terminated = false;
        let cond = match condition {
            Some(condition) => {
                let val = self.compile_expr(condition)?;
                self.truthy(val)?
            }
            None => self.builder.ins().iconst(types::I8, 1),
        };
        self.builder.ins().brif(cond, body_block, &[], exit, &[]);
        self.builder.switch_to_block(body_block);
        self.terminated = false;
        self.loops.push(LoopContext {
            break_block: exit,
            continue_block: update_block,
            update_used: false,
        });
        self.compile_stmt(body)?;
        let body_falls = !self.terminated;
        if body_falls {
            self.builder.ins().jump(update_block, &[]);
        }
        let loop_ctx = self.loops.pop().expect("loop ctx");
        if body_falls || loop_ctx.update_used {
            self.builder.switch_to_block(update_block);
            self.terminated = false;
            for expr in update {
                let _ = self.compile_expr(expr)?;
            }
            self.builder.ins().jump(latch, &[]);
            self.builder.switch_to_block(latch);
            self.terminated = false;
            self.emit_fuel_check_and_backedge(header);
        }
        self.builder.switch_to_block(exit);
        self.terminated = false;
        self.pop_scope();
        Ok(())
    }

    fn compile_foreach(
        &mut self,
        var_ty: &PainlessType,
        var_name: &str,
        iterable: &TypedExpr,
        body: &TypedStmt,
    ) -> CompileResult<()> {
        let source_val = self.compile_expr(iterable)?;
        let source = self.coerce(source_val, TyRepr::Def)?;
        let (source_tag, source_payload) = match source {
            TypedValue::Def { tag, payload } => (tag, payload),
            _ => unreachable!(),
        };
        self.call_helper_checked(
            OFF_ITER_LEN,
            &[self.ptr_ty, types::I64, types::I64],
            &[self.ctx_ptr, source_tag, source_payload],
        );
        let len_val = match self.load_ret_value(TyRepr::I32) {
            TypedValue::I32(v) => v,
            _ => self.builder.ins().iconst(types::I32, 0),
        };
        let idx_var = self.builder.declare_var(types::I32);
        let len_var = self.builder.declare_var(types::I32);
        let zero_idx = self.builder.ins().iconst(types::I32, 0);
        self.builder.def_var(idx_var, zero_idx);
        self.builder.def_var(len_var, len_val);
        let header = self.builder.create_block();
        let body_block = self.builder.create_block();
        let latch = self.builder.create_block();
        let exit = self.builder.create_block();
        self.builder.ins().jump(header, &[]);
        self.builder.switch_to_block(header);
        self.terminated = false;
        let idx = self.builder.use_var(idx_var);
        let len = self.builder.use_var(len_var);
        let has_next = self.builder.ins().icmp(IntCC::SignedLessThan, idx, len);
        self.builder
            .ins()
            .brif(has_next, body_block, &[], exit, &[]);
        self.builder.switch_to_block(body_block);
        self.terminated = false;
        self.call_helper_checked(
            OFF_ITER_GET,
            &[self.ptr_ty, types::I64, types::I64, types::I32],
            &[self.ctx_ptr, source_tag, source_payload, idx],
        );
        let element = self.load_ret_value(TyRepr::Def);
        let coerced = self.coerce(element, TyRepr::of(var_ty))?;
        self.push_scope();
        let var_slot = self.allocate_slot(TyRepr::of(var_ty));
        self.write_slot(var_slot, coerced)?;
        self.define_slot(var_name, var_slot);
        self.loops.push(LoopContext {
            break_block: exit,
            continue_block: latch,
            update_used: false,
        });
        self.compile_stmt(body)?;
        let body_falls = !self.terminated;
        if body_falls {
            self.builder.ins().jump(latch, &[]);
        }
        let loop_ctx = self.loops.pop().expect("loop ctx");
        self.pop_scope();
        if body_falls || loop_ctx.update_used {
            self.builder.switch_to_block(latch);
            self.terminated = false;
            let current = self.builder.use_var(idx_var);
            let next = self.builder.ins().iadd_imm_s(current, 1);
            self.builder.def_var(idx_var, next);
            self.emit_fuel_check_and_backedge(header);
        }
        self.builder.switch_to_block(exit);
        self.terminated = false;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Expressions
    // ------------------------------------------------------------------

    fn compile_expr(&mut self, expr: &TypedExpr) -> CompileResult<TypedValue> {
        match &expr.kind {
            TypedExprKind::Literal(literal) => self.compile_literal(literal, &expr.ty, expr.span),
            TypedExprKind::Ident { name } => self.compile_ident(name, &expr.ty, expr.span),
            TypedExprKind::This => Ok(TypedValue::Def {
                tag: self.builder.ins().iconst(types::I64, 0),
                payload: self.builder.ins().iconst(types::I64, 0),
            }),
            TypedExprKind::Super => Err(CompileError::from_span(
                expr.span,
                "super is not allowed",
                "super",
            )),
            TypedExprKind::ListLiteral { elements } => self.compile_list_literal(elements),
            TypedExprKind::MapLiteral { entries } => self.compile_map_literal(entries),
            TypedExprKind::Unary { op, operand } => self.compile_unary(*op, operand, &expr.ty),
            TypedExprKind::Postfix { op, operand } => self.compile_postfix(*op, operand, &expr.ty),
            TypedExprKind::Binary { op, left, right } => {
                self.compile_binary(*op, left, right, &expr.ty, expr.span)
            }
            TypedExprKind::Assignment { op, target, value } => {
                self.compile_assignment(*op, target, value, &expr.ty)
            }
            TypedExprKind::Ternary {
                condition,
                then_expr,
                else_expr,
            } => self.compile_ternary(condition, then_expr, else_expr, &expr.ty),
            TypedExprKind::Elvis { left, right } => self.compile_elvis(left, right, &expr.ty),
            TypedExprKind::Cast {
                target_type,
                expr: inner,
                ..
            } => {
                let value = self.compile_expr(inner)?;
                self.coerce(value, TyRepr::of(target_type))
            }
            TypedExprKind::InstanceOf {
                expr: inner,
                target_type,
                ..
            } => self.compile_instance_of(inner, target_type),
            TypedExprKind::Call {
                callee,
                arguments,
                resolved,
                null_safe,
            } => self.compile_call(callee, arguments, resolved.as_ref(), *null_safe, expr),
            TypedExprKind::Member {
                object,
                property,
                null_safe,
            } => self.compile_member(object, property, *null_safe, &expr.ty),
            TypedExprKind::Index {
                object,
                index,
                null_safe,
            } => self.compile_index(object, index, *null_safe, &expr.ty),
            TypedExprKind::MethodRef { .. } => Err(CompileError::from_span(
                expr.span,
                "method references are not supported by the Tier-1 compiler",
                "::",
            )),
            TypedExprKind::Lambda { .. } => Err(CompileError::from_span(
                expr.span,
                "lambdas are not supported by the Tier-1 compiler",
                "->",
            )),
            TypedExprKind::NewObject {
                type_ref,
                arguments,
            } => self.compile_new_object(&type_ref.name, arguments),
            TypedExprKind::NewArray {
                size,
                initializer,
                element_ty,
                ..
            } => self.compile_new_array(size.as_deref(), initializer.as_deref(), element_ty),
        }
    }

    fn compile_literal(
        &mut self,
        literal: &Literal,
        ty: &PainlessType,
        _span: Span,
    ) -> CompileResult<TypedValue> {
        match literal {
            Literal::Int(value) => match TyRepr::of(ty) {
                TyRepr::I64 => Ok(TypedValue::I64(
                    self.builder.ins().iconst(types::I64, *value),
                )),
                _ => Ok(TypedValue::I32(
                    self.builder.ins().iconst(types::I32, *value as i32 as i64),
                )),
            },
            Literal::Long(value) => Ok(TypedValue::I64(
                self.builder.ins().iconst(types::I64, *value),
            )),
            Literal::Float(value) => {
                let bits = (*value as f32).to_bits();
                Ok(TypedValue::F32(
                    self.builder.ins().f32const(Ieee32::with_bits(bits)),
                ))
            }
            Literal::Double(value) => Ok(TypedValue::F64(
                self.builder
                    .ins()
                    .f64const(Ieee64::with_bits(value.to_bits())),
            )),
            Literal::Bool(value) => Ok(TypedValue::Bool(
                self.builder.ins().iconst(types::I8, i64::from(*value)),
            )),
            Literal::Null => Ok(TypedValue::Def {
                tag: self.builder.ins().iconst(types::I64, 0),
                payload: self.builder.ins().iconst(types::I64, 0),
            }),
            Literal::String(value) => {
                let cid = self.pool.intern_str(value);
                self.load_const_helper(cid)
            }
            Literal::Regex(regex) => {
                let cid = self
                    .pool
                    .add_pattern(regex.pattern.clone(), parse_regex_flags(&regex.flags));
                self.load_const_helper(cid)
            }
        }
    }

    fn load_const_helper(&mut self, cid: u32) -> CompileResult<TypedValue> {
        let cid_val = self.builder.ins().iconst(types::I32, i64::from(cid));
        self.call_helper_checked(
            OFF_LOAD_CONST,
            &[self.ptr_ty, types::I32],
            &[self.ctx_ptr, cid_val],
        );
        let (tag, payload) = self.load_ret_def();
        Ok(TypedValue::Def { tag, payload })
    }

    fn compile_ident(
        &mut self,
        name: &str,
        ty: &PainlessType,
        span: Span,
    ) -> CompileResult<TypedValue> {
        if let Some(slot) = self.lookup_slot(name) {
            return Ok(self.read_slot(slot));
        }
        let global = match name {
            "params" => Some(GLOBAL_PARAMS),
            "doc" => Some(GLOBAL_DOC),
            "_score" => Some(GLOBAL_SCORE),
            "ctx" => Some(GLOBAL_CTX),
            "state" => Some(GLOBAL_STATE),
            _ => None,
        };
        if let Some(global) = global {
            let code = self.builder.ins().iconst(types::I32, i64::from(global));
            self.call_helper_checked(
                OFF_LOAD_GLOBAL,
                &[self.ptr_ty, types::I32],
                &[self.ctx_ptr, code],
            );
            if global == GLOBAL_SCORE {
                // The helper canonicalizes score as F64 bits; decode to Float/Double.
                let repr = TyRepr::of(ty);
                let target = if repr == TyRepr::F32 {
                    TyRepr::F32
                } else {
                    TyRepr::F64
                };
                return Ok(self.load_ret_value(target));
            }
            let (tag, payload) = self.load_ret_def();
            return Ok(TypedValue::Def { tag, payload });
        }
        Err(CompileError::from_span(
            span,
            format!("unknown identifier '{name}' in Tier-1 lowering"),
            name,
        ))
    }

    fn compile_list_literal(&mut self, elements: &[TypedExpr]) -> CompileResult<TypedValue> {
        self.call_helper_checked(OFF_ALLOC_LIST, &[self.ptr_ty], &[self.ctx_ptr]);
        let (list_tag, list_payload) = self.load_ret_def();
        for element in elements {
            let value = self.compile_expr(element)?;
            let (tag, payload) = self.box_value(value)?;
            self.call_helper_checked(
                OFF_LIST_PUSH,
                &[self.ptr_ty, types::I64, types::I64, types::I64, types::I64],
                &[self.ctx_ptr, list_tag, list_payload, tag, payload],
            );
        }
        Ok(TypedValue::Def {
            tag: list_tag,
            payload: list_payload,
        })
    }

    fn compile_map_literal(
        &mut self,
        entries: &[crate::ir::TypedMapEntry],
    ) -> CompileResult<TypedValue> {
        self.call_helper_checked(OFF_ALLOC_MAP, &[self.ptr_ty], &[self.ctx_ptr]);
        let (map_tag, map_payload) = self.load_ret_def();
        for entry in entries {
            let key = self.compile_expr(&entry.key)?;
            let value = self.compile_expr(&entry.value)?;
            let (key_tag, key_payload) = self.box_value(key)?;
            let (val_tag, val_payload) = self.box_value(value)?;
            self.call_helper_checked(
                OFF_MAP_INSERT,
                &[
                    self.ptr_ty,
                    types::I64,
                    types::I64,
                    types::I64,
                    types::I64,
                    types::I64,
                    types::I64,
                ],
                &[
                    self.ctx_ptr,
                    map_tag,
                    map_payload,
                    key_tag,
                    key_payload,
                    val_tag,
                    val_payload,
                ],
            );
        }
        Ok(TypedValue::Def {
            tag: map_tag,
            payload: map_payload,
        })
    }

    fn compile_instance_of(
        &mut self,
        inner: &TypedExpr,
        target_type: &PainlessType,
    ) -> CompileResult<TypedValue> {
        let value = self.compile_expr(inner)?;
        let (tag, payload) = self.box_value(value)?;
        let type_name = target_type.name().to_owned();
        let cid = self.pool.intern_str(&type_name);
        let cid_val = self.builder.ins().iconst(types::I32, i64::from(cid));
        self.call_helper_checked(
            OFF_INSTANCE_OF,
            &[self.ptr_ty, types::I64, types::I64, types::I32],
            &[self.ctx_ptr, tag, payload, cid_val],
        );
        Ok(self.load_ret_value(TyRepr::Bool))
    }

    fn compile_unary(
        &mut self,
        op: UnaryOp,
        operand: &TypedExpr,
        result_ty: &PainlessType,
    ) -> CompileResult<TypedValue> {
        match op {
            UnaryOp::PreIncrement | UnaryOp::PreDecrement => {
                let delta = if op == UnaryOp::PreIncrement { 1 } else { -1 };
                self.compile_inc_dec(operand, result_ty, delta, true)
            }
            UnaryOp::Not => {
                let val = self.compile_expr(operand)?;
                let bool_val = self.truthy(val)?;
                let one = self.builder.ins().iconst(types::I8, 1);
                Ok(TypedValue::Bool(self.builder.ins().bxor(bool_val, one)))
            }
            UnaryOp::BitNot | UnaryOp::Neg => {
                let val = self.compile_expr(operand)?;
                if matches!(result_ty, PainlessType::Def) || val.repr() == TyRepr::Def {
                    let (tag, payload) = self.box_value(val)?;
                    let op_code = if op == UnaryOp::Neg {
                        OP_NEG
                    } else {
                        OP_BITNOT
                    };
                    let op_val = self.builder.ins().iconst(types::I32, i64::from(op_code));
                    self.call_helper_checked(
                        OFF_UNARY_DYNAMIC,
                        &[self.ptr_ty, types::I32, types::I64, types::I64],
                        &[self.ctx_ptr, op_val, tag, payload],
                    );
                    let (tag, payload) = self.load_ret_def();
                    return Ok(TypedValue::Def { tag, payload });
                }
                let target = TyRepr::of(result_ty);
                let val = self.coerce(val, target)?;
                Ok(match val {
                    TypedValue::I32(v) => TypedValue::I32(if op == UnaryOp::Neg {
                        self.builder.ins().ineg(v)
                    } else {
                        self.builder.ins().bnot(v)
                    }),
                    TypedValue::I64(v) => TypedValue::I64(if op == UnaryOp::Neg {
                        self.builder.ins().ineg(v)
                    } else {
                        self.builder.ins().bnot(v)
                    }),
                    TypedValue::F32(v) if op == UnaryOp::Neg => {
                        TypedValue::F32(self.builder.ins().fneg(v))
                    }
                    TypedValue::F64(v) if op == UnaryOp::Neg => {
                        TypedValue::F64(self.builder.ins().fneg(v))
                    }
                    other => other,
                })
            }
            UnaryOp::Pos => {
                let val = self.compile_expr(operand)?;
                self.coerce(val, TyRepr::of(result_ty))
            }
        }
    }

    fn compile_postfix(
        &mut self,
        op: PostfixOp,
        operand: &TypedExpr,
        result_ty: &PainlessType,
    ) -> CompileResult<TypedValue> {
        let delta = match op {
            PostfixOp::Increment => 1,
            PostfixOp::Decrement => -1,
        };
        self.compile_inc_dec(operand, result_ty, delta, false)
    }

    fn compile_inc_dec(
        &mut self,
        target: &TypedExpr,
        target_ty: &PainlessType,
        delta: i32,
        prefix: bool,
    ) -> CompileResult<TypedValue> {
        let lvalue = self.compile_lvalue(target)?;
        let old = self.read_lvalue(&lvalue)?;
        let old_typed = self.coerce(old, TyRepr::of(target_ty))?;
        let one = match TyRepr::of(target_ty) {
            TyRepr::I64 => TypedValue::I64(self.builder.ins().iconst(types::I64, i64::from(delta))),
            TyRepr::F32 => TypedValue::F32(
                self.builder
                    .ins()
                    .f32const(Ieee32::with_bits((delta as f32).to_bits())),
            ),
            TyRepr::F64 => TypedValue::F64(
                self.builder
                    .ins()
                    .f64const(Ieee64::with_bits((f64::from(delta)).to_bits())),
            ),
            TyRepr::Def => {
                let tag = self.builder.ins().iconst(types::I64, ValueTag::I32 as i64);
                let delta_val = self.builder.ins().iconst(types::I32, i64::from(delta));
                let payload = self.builder.ins().sextend(types::I64, delta_val);
                TypedValue::Def { tag, payload }
            }
            _ => TypedValue::I32(self.builder.ins().iconst(types::I32, i64::from(delta))),
        };
        let op = if delta >= 0 {
            BinaryOp::Add
        } else {
            BinaryOp::Sub
        };
        let computed = self.emit_binary_values(
            op,
            old_typed,
            target_ty,
            one,
            target_ty,
            target_ty,
            target.span,
        )?;
        let stored = self.coerce(computed, TyRepr::of(target_ty))?;
        self.write_lvalue(&lvalue, stored)?;
        Ok(if prefix { stored } else { old_typed })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_binary_values(
        &mut self,
        op: BinaryOp,
        left: TypedValue,
        left_ty: &PainlessType,
        right: TypedValue,
        right_ty: &PainlessType,
        result_ty: &PainlessType,
        span: Span,
    ) -> CompileResult<TypedValue> {
        let is_string_concat = op == BinaryOp::Add
            && (matches!(left_ty, PainlessType::String)
                || matches!(right_ty, PainlessType::String));
        if is_string_concat {
            // Native code keeps a float as a double, which prints more digits.
            if [left_ty, right_ty].contains(&&PainlessType::Float) {
                return Err(CompileError::from_span(
                    span,
                    "native code has no text form of a float",
                    "float",
                ));
            }
            let (lt, lp) = self.box_value(left)?;
            let (rt, rp) = self.box_value(right)?;
            self.call_helper_checked(
                OFF_CONCAT,
                &[self.ptr_ty, types::I64, types::I64, types::I64, types::I64],
                &[self.ctx_ptr, lt, lp, rt, rp],
            );
            let (tag, payload) = self.load_ret_def();
            return Ok(TypedValue::Def { tag, payload });
        }
        let bool_bitwise = matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor)
            && matches!(left_ty, PainlessType::Boolean)
            && matches!(right_ty, PainlessType::Boolean);
        if bool_bitwise {
            let a = self.truthy(left)?;
            let b = self.truthy(right)?;
            let value = match op {
                BinaryOp::BitAnd => self.builder.ins().band(a, b),
                BinaryOp::BitOr => self.builder.ins().bor(a, b),
                BinaryOp::BitXor => self.builder.ins().bxor(a, b),
                _ => unreachable!(),
            };
            return Ok(TypedValue::Bool(value));
        }
        let numeric_ok = matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod
        );
        let bit_shift_ok = matches!(
            op,
            BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::Shr
                | BinaryOp::UShr
        );
        let lhs_prim = left_ty.is_numeric() && !matches!(left_ty, PainlessType::Def);
        let rhs_prim = right_ty.is_numeric() && !matches!(right_ty, PainlessType::Def);
        let result_prim = result_ty.is_numeric() && !matches!(result_ty, PainlessType::Def);
        if (numeric_ok && lhs_prim && rhs_prim && result_prim)
            || (bit_shift_ok && lhs_prim && rhs_prim && result_prim)
        {
            let target = TyRepr::of(result_ty);
            let lhs = self.coerce(left, target)?;
            let rhs = self.coerce(right, target)?;
            return self.emit_native_binary(op, lhs, rhs, target, span);
        }
        let (lt, lp) = self.box_value(left)?;
        let (rt, rp) = self.box_value(right)?;
        let op_code = binary_op_code(op);
        let op_val = self.builder.ins().iconst(types::I32, i64::from(op_code));
        self.call_helper_checked(
            OFF_BINARY_DYNAMIC,
            &[
                self.ptr_ty,
                types::I32,
                types::I64,
                types::I64,
                types::I64,
                types::I64,
            ],
            &[self.ctx_ptr, op_val, lt, lp, rt, rp],
        );
        let result_repr = TyRepr::of(result_ty);
        if result_repr == TyRepr::Def {
            let (tag, payload) = self.load_ret_def();
            Ok(TypedValue::Def { tag, payload })
        } else {
            let (tag, payload) = self.load_ret_def();
            let def = TypedValue::Def { tag, payload };
            self.coerce(def, result_repr)
        }
    }

    fn emit_native_binary(
        &mut self,
        op: BinaryOp,
        left: TypedValue,
        right: TypedValue,
        target: TyRepr,
        _span: Span,
    ) -> CompileResult<TypedValue> {
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => match (left, right, target) {
                (TypedValue::I32(a), TypedValue::I32(b), _) => Ok(TypedValue::I32(match op {
                    BinaryOp::Add => self.builder.ins().iadd(a, b),
                    BinaryOp::Sub => self.builder.ins().isub(a, b),
                    _ => self.builder.ins().imul(a, b),
                })),
                (TypedValue::I64(a), TypedValue::I64(b), _) => Ok(TypedValue::I64(match op {
                    BinaryOp::Add => self.builder.ins().iadd(a, b),
                    BinaryOp::Sub => self.builder.ins().isub(a, b),
                    _ => self.builder.ins().imul(a, b),
                })),
                (TypedValue::F32(a), TypedValue::F32(b), _) => Ok(TypedValue::F32(match op {
                    BinaryOp::Add => self.builder.ins().fadd(a, b),
                    BinaryOp::Sub => self.builder.ins().fsub(a, b),
                    _ => self.builder.ins().fmul(a, b),
                })),
                (TypedValue::F64(a), TypedValue::F64(b), _) => Ok(TypedValue::F64(match op {
                    BinaryOp::Add => self.builder.ins().fadd(a, b),
                    BinaryOp::Sub => self.builder.ins().fsub(a, b),
                    _ => self.builder.ins().fmul(a, b),
                })),
                _ => Err(CompileError::new(
                    1,
                    1,
                    0,
                    "invalid numeric operands",
                    "binary",
                )),
            },
            BinaryOp::Div => match (left, right, target) {
                (TypedValue::I32(a), TypedValue::I32(b), _) => {
                    Ok(TypedValue::I32(self.emit_int_div(a, b, types::I32, false)))
                }
                (TypedValue::I64(a), TypedValue::I64(b), _) => {
                    Ok(TypedValue::I64(self.emit_int_div(a, b, types::I64, false)))
                }
                (TypedValue::F32(a), TypedValue::F32(b), _) => {
                    Ok(TypedValue::F32(self.builder.ins().fdiv(a, b)))
                }
                (TypedValue::F64(a), TypedValue::F64(b), _) => {
                    Ok(TypedValue::F64(self.builder.ins().fdiv(a, b)))
                }
                _ => Err(CompileError::new(
                    1,
                    1,
                    0,
                    "invalid division operands",
                    "division",
                )),
            },
            BinaryOp::Mod => match (left, right, target) {
                (TypedValue::I32(a), TypedValue::I32(b), _) => {
                    Ok(TypedValue::I32(self.emit_int_div(a, b, types::I32, true)))
                }
                (TypedValue::I64(a), TypedValue::I64(b), _) => {
                    Ok(TypedValue::I64(self.emit_int_div(a, b, types::I64, true)))
                }
                (TypedValue::F32(..), TypedValue::F32(..), _)
                | (TypedValue::F64(..), TypedValue::F64(..), _) => {
                    let (lt, lp) = self.box_value(left)?;
                    let (rt, rp) = self.box_value(right)?;
                    let op_val = self.builder.ins().iconst(types::I32, i64::from(OP_MOD));
                    self.call_helper_checked(
                        OFF_BINARY_DYNAMIC,
                        &[
                            self.ptr_ty,
                            types::I32,
                            types::I64,
                            types::I64,
                            types::I64,
                            types::I64,
                        ],
                        &[self.ctx_ptr, op_val, lt, lp, rt, rp],
                    );
                    Ok(self.load_ret_value(target))
                }
                _ => Err(CompileError::new(
                    1,
                    1,
                    0,
                    "invalid remainder operands",
                    "remainder",
                )),
            },
            BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::UShr => match (left, right) {
                (TypedValue::I32(a), TypedValue::I32(b)) => Ok(TypedValue::I32(match op {
                    BinaryOp::BitAnd => self.builder.ins().band(a, b),
                    BinaryOp::BitOr => self.builder.ins().bor(a, b),
                    BinaryOp::BitXor => self.builder.ins().bxor(a, b),
                    BinaryOp::Shl => self.builder.ins().ishl(a, b),
                    BinaryOp::Shr => self.builder.ins().sshr(a, b),
                    BinaryOp::UShr => self.builder.ins().ushr(a, b),
                    _ => unreachable!(),
                })),
                (TypedValue::I64(a), TypedValue::I64(b)) => Ok(TypedValue::I64(match op {
                    BinaryOp::BitAnd => self.builder.ins().band(a, b),
                    BinaryOp::BitOr => self.builder.ins().bor(a, b),
                    BinaryOp::BitXor => self.builder.ins().bxor(a, b),
                    BinaryOp::Shl => self.builder.ins().ishl(a, b),
                    BinaryOp::Shr => self.builder.ins().sshr(a, b),
                    BinaryOp::UShr => self.builder.ins().ushr(a, b),
                    _ => unreachable!(),
                })),
                _ => Err(CompileError::new(
                    1,
                    1,
                    0,
                    "invalid bitwise operands",
                    "bitwise",
                )),
            },
            _ => Err(CompileError::new(
                1,
                1,
                0,
                "unsupported native binary op",
                "binary",
            )),
        }
    }

    /// Quotient or remainder of whole numbers as in Java. The machine instructions for it can
    /// trap, so 32-bit operands are divided as `f64`, which holds their quotient exactly enough
    /// to be cut off, and larger ones by a helper.
    fn emit_int_div(&mut self, left: Value, right: Value, ty: Type, is_rem: bool) -> Value {
        let zero = self.builder.ins().iconst(ty, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, right, zero);
        self.emit_native_error_if(is_zero, ERR_DIVISION_BY_ZERO);
        if ty == types::I32 {
            return self.emit_small_div(left, right, ty, is_rem);
        }
        let small_block = self.builder.create_block();
        let large_block = self.builder.create_block();
        let merge_block = self.builder.create_block();
        self.builder.append_block_param(merge_block, ty);
        let [left_small, right_small] = [left, right].map(|value| {
            let low = self.builder.ins().ireduce(types::I32, value);
            let back = self.builder.ins().sextend(ty, low);
            self.builder.ins().icmp(IntCC::Equal, value, back)
        });
        let small = self.builder.ins().band(left_small, right_small);
        self.builder
            .ins()
            .brif(small, small_block, &[], large_block, &[]);
        self.builder.switch_to_block(small_block);
        let result = self.emit_small_div(left, right, ty, is_rem);
        self.builder.ins().jump(merge_block, &[result.into()]);
        self.builder.switch_to_block(large_block);
        let is_rem = self.builder.ins().iconst(types::I32, i64::from(is_rem));
        self.call_helper_checked(
            OFF_DIV_I64,
            &[self.ptr_ty, types::I64, types::I64, types::I32],
            &[self.ctx_ptr, left, right, is_rem],
        );
        let result = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            OFF_CTX_RET_PAYLOAD,
        );
        self.builder.ins().jump(merge_block, &[result.into()]);
        self.builder.switch_to_block(merge_block);
        self.builder.block_params(merge_block)[0]
    }

    /// Division of values in the range of `i32` by a value that is not zero. The smallest `i32`
    /// divided by -1 leaves the range and wraps around when the result is cut to 32 bits.
    fn emit_small_div(&mut self, left: Value, right: Value, ty: Type, is_rem: bool) -> Value {
        let [a, b] =
            [left, right].map(|value| self.builder.ins().fcvt_from_sint(types::F64, value));
        let quotient = self.builder.ins().fdiv(a, b);
        let mut quotient = self.builder.ins().fcvt_to_sint_sat(types::I64, quotient);
        if ty == types::I32 {
            quotient = self.builder.ins().ireduce(ty, quotient);
        }
        if !is_rem {
            return quotient;
        }
        let whole = self.builder.ins().imul(quotient, right);
        self.builder.ins().isub(left, whole)
    }

    fn compile_binary(
        &mut self,
        op: BinaryOp,
        left: &TypedExpr,
        right: &TypedExpr,
        result_ty: &PainlessType,
        span: Span,
    ) -> CompileResult<TypedValue> {
        match op {
            BinaryOp::And | BinaryOp::Or => {
                let lhs_val = self.compile_expr(left)?;
                let lhs = self.truthy(lhs_val)?;
                let rhs_block = self.builder.create_block();
                let short_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, types::I8);
                let is_and = op == BinaryOp::And;
                if is_and {
                    self.builder
                        .ins()
                        .brif(lhs, rhs_block, &[], short_block, &[]);
                } else {
                    self.builder
                        .ins()
                        .brif(lhs, short_block, &[], rhs_block, &[]);
                }
                self.builder.switch_to_block(short_block);
                let short_val = self.builder.ins().iconst(types::I8, i64::from(!is_and));
                self.builder.ins().jump(merge, &[short_val.into()]);
                self.builder.switch_to_block(rhs_block);
                let rhs_val = self.compile_expr(right)?;
                let rhs = self.truthy(rhs_val)?;
                self.builder.ins().jump(merge, &[rhs.into()]);
                self.builder.switch_to_block(merge);
                let result = self.builder.block_params(merge)[0];
                Ok(TypedValue::Bool(result))
            }
            BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::RefEq
            | BinaryOp::RefNotEq
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let lhs = self.compile_expr(left)?;
                let rhs = self.compile_expr(right)?;
                self.emit_compare(op, lhs, &left.ty, rhs, &right.ty, span)
            }
            BinaryOp::Match | BinaryOp::FullMatch => {
                let lhs = self.compile_expr(left)?;
                let rhs = self.compile_expr(right)?;
                let (lt, lp) = self.box_value(lhs)?;
                let (rt, rp) = self.box_value(rhs)?;
                let op_code = compare_op_code(op);
                let op_val = self.builder.ins().iconst(types::I32, i64::from(op_code));
                self.call_helper_checked(
                    OFF_COMPARE,
                    &[
                        self.ptr_ty,
                        types::I32,
                        types::I64,
                        types::I64,
                        types::I64,
                        types::I64,
                    ],
                    &[self.ctx_ptr, op_val, lt, lp, rt, rp],
                );
                Ok(self.load_ret_value(TyRepr::Bool))
            }
            _ => {
                let lhs = self.compile_expr(left)?;
                let rhs = self.compile_expr(right)?;
                self.emit_binary_values(op, lhs, &left.ty, rhs, &right.ty, result_ty, span)
            }
        }
    }

    fn emit_compare(
        &mut self,
        op: BinaryOp,
        left: TypedValue,
        left_ty: &PainlessType,
        right: TypedValue,
        right_ty: &PainlessType,
        _span: Span,
    ) -> CompileResult<TypedValue> {
        let lhs_numeric = left_ty.is_numeric() && !matches!(left_ty, PainlessType::Def);
        let rhs_numeric = right_ty.is_numeric() && !matches!(right_ty, PainlessType::Def);
        if matches!(
            op,
            BinaryOp::Eq
                | BinaryOp::NotEq
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
        ) && lhs_numeric
            && rhs_numeric
        {
            let any_float = matches!(left_ty, PainlessType::Float | PainlessType::Double)
                || matches!(right_ty, PainlessType::Float | PainlessType::Double);
            let result = if any_float {
                let l = self.coerce(left, TyRepr::F64)?;
                let r = self.coerce(right, TyRepr::F64)?;
                match (l, r) {
                    (TypedValue::F64(a), TypedValue::F64(b)) => {
                        let cc = match op {
                            BinaryOp::Eq => cranelift_codegen::ir::condcodes::FloatCC::Equal,
                            BinaryOp::NotEq => cranelift_codegen::ir::condcodes::FloatCC::NotEqual,
                            BinaryOp::Lt => cranelift_codegen::ir::condcodes::FloatCC::LessThan,
                            BinaryOp::Le => {
                                cranelift_codegen::ir::condcodes::FloatCC::LessThanOrEqual
                            }
                            BinaryOp::Gt => cranelift_codegen::ir::condcodes::FloatCC::GreaterThan,
                            BinaryOp::Ge => {
                                cranelift_codegen::ir::condcodes::FloatCC::GreaterThanOrEqual
                            }
                            _ => unreachable!(),
                        };
                        self.builder.ins().fcmp(cc, a, b)
                    }
                    _ => unreachable!(),
                }
            } else {
                let l = self.coerce(left, TyRepr::I64)?;
                let r = self.coerce(right, TyRepr::I64)?;
                match (l, r) {
                    (TypedValue::I64(a), TypedValue::I64(b)) => {
                        let cc = match op {
                            BinaryOp::Eq => IntCC::Equal,
                            BinaryOp::NotEq => IntCC::NotEqual,
                            BinaryOp::Lt => IntCC::SignedLessThan,
                            BinaryOp::Le => IntCC::SignedLessThanOrEqual,
                            BinaryOp::Gt => IntCC::SignedGreaterThan,
                            BinaryOp::Ge => IntCC::SignedGreaterThanOrEqual,
                            _ => unreachable!(),
                        };
                        self.builder.ins().icmp(cc, a, b)
                    }
                    _ => unreachable!(),
                }
            };
            return Ok(TypedValue::Bool(result));
        }
        if matches!(op, BinaryOp::Eq | BinaryOp::NotEq)
            && matches!(left_ty, PainlessType::Boolean)
            && matches!(right_ty, PainlessType::Boolean)
        {
            let a = self.truthy(left)?;
            let b = self.truthy(right)?;
            let cc = if op == BinaryOp::Eq {
                IntCC::Equal
            } else {
                IntCC::NotEqual
            };
            return Ok(TypedValue::Bool(self.builder.ins().icmp(cc, a, b)));
        }
        let (lt, lp) = self.box_value(left)?;
        let (rt, rp) = self.box_value(right)?;
        let op_code = compare_op_code(op);
        let op_val = self.builder.ins().iconst(types::I32, i64::from(op_code));
        self.call_helper_checked(
            OFF_COMPARE,
            &[
                self.ptr_ty,
                types::I32,
                types::I64,
                types::I64,
                types::I64,
                types::I64,
            ],
            &[self.ctx_ptr, op_val, lt, lp, rt, rp],
        );
        Ok(self.load_ret_value(TyRepr::Bool))
    }

    fn compile_ternary(
        &mut self,
        condition: &TypedExpr,
        then_expr: &TypedExpr,
        else_expr: &TypedExpr,
        result_ty: &PainlessType,
    ) -> CompileResult<TypedValue> {
        let cond_val = self.compile_expr(condition)?;
        let cond = self.truthy(cond_val)?;
        let then_block = self.builder.create_block();
        let else_block = self.builder.create_block();
        let merge = self.builder.create_block();
        let repr = TyRepr::of(result_ty);
        for ty in repr.abi_types() {
            self.builder.append_block_param(merge, ty);
        }
        self.builder
            .ins()
            .brif(cond, then_block, &[], else_block, &[]);
        self.builder.switch_to_block(then_block);
        let then_val = self.compile_expr(then_expr)?;
        let then_val = self.coerce(then_val, repr)?;
        let then_args = self.flatten_value(then_val);
        self.builder.ins().jump(
            merge,
            then_args
                .iter()
                .copied()
                .map(Into::into)
                .collect::<Vec<_>>()
                .as_slice(),
        );
        self.builder.switch_to_block(else_block);
        let else_val = self.compile_expr(else_expr)?;
        let else_val = self.coerce(else_val, repr)?;
        let else_args = self.flatten_value(else_val);
        self.builder.ins().jump(
            merge,
            else_args
                .iter()
                .copied()
                .map(Into::into)
                .collect::<Vec<_>>()
                .as_slice(),
        );
        self.builder.switch_to_block(merge);
        let params = self.builder.block_params(merge).to_vec();
        Ok(match repr {
            TyRepr::Void => TypedValue::Void,
            TyRepr::I32 => TypedValue::I32(params[0]),
            TyRepr::I64 => TypedValue::I64(params[0]),
            TyRepr::F32 => TypedValue::F32(params[0]),
            TyRepr::F64 => TypedValue::F64(params[0]),
            TyRepr::Bool => TypedValue::Bool(params[0]),
            TyRepr::Def => TypedValue::Def {
                tag: params[0],
                payload: params[1],
            },
        })
    }

    fn compile_elvis(
        &mut self,
        left: &TypedExpr,
        right: &TypedExpr,
        result_ty: &PainlessType,
    ) -> CompileResult<TypedValue> {
        let left_val = self.compile_expr(left)?;
        let (lt, lp) = self.box_value(left_val)?;
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, lt, 0);
        let right_block = self.builder.create_block();
        let merge = self.builder.create_block();
        let repr = TyRepr::of(result_ty);
        for ty in repr.abi_types() {
            self.builder.append_block_param(merge, ty);
        }
        let left_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_null, right_block, &[], left_block, &[]);
        self.builder.switch_to_block(left_block);
        let left_typed = TypedValue::Def {
            tag: lt,
            payload: lp,
        };
        let left_typed = self.coerce(left_typed, repr)?;
        let left_args = self.flatten_value(left_typed);
        self.builder.ins().jump(
            merge,
            left_args
                .iter()
                .copied()
                .map(Into::into)
                .collect::<Vec<_>>()
                .as_slice(),
        );
        self.builder.switch_to_block(right_block);
        let right_val = self.compile_expr(right)?;
        let right_val = self.coerce(right_val, repr)?;
        let right_args = self.flatten_value(right_val);
        self.builder.ins().jump(
            merge,
            right_args
                .iter()
                .copied()
                .map(Into::into)
                .collect::<Vec<_>>()
                .as_slice(),
        );
        self.builder.switch_to_block(merge);
        let params = self.builder.block_params(merge).to_vec();
        Ok(match repr {
            TyRepr::Void => TypedValue::Void,
            TyRepr::I32 => TypedValue::I32(params[0]),
            TyRepr::I64 => TypedValue::I64(params[0]),
            TyRepr::F32 => TypedValue::F32(params[0]),
            TyRepr::F64 => TypedValue::F64(params[0]),
            TyRepr::Bool => TypedValue::Bool(params[0]),
            TyRepr::Def => TypedValue::Def {
                tag: params[0],
                payload: params[1],
            },
        })
    }

    fn compile_member(
        &mut self,
        object: &TypedExpr,
        property: &str,
        null_safe: bool,
        result_ty: &PainlessType,
    ) -> CompileResult<TypedValue> {
        if let TypedExprKind::Ident { name } = &object.kind
            && self.lookup_slot(name).is_none()
            && let Some(spec) = allowlist::allowlist_class(name)
            && spec
                .fields
                .iter()
                .any(|field| field.name == property && field.is_static)
        {
            let owner_cid = self.pool.intern_str(spec.name);
            let field_cid = self.pool.intern_str(property);
            let owner_val = self.builder.ins().iconst(types::I32, i64::from(owner_cid));
            let field_val = self.builder.ins().iconst(types::I32, i64::from(field_cid));
            self.call_helper_checked(
                OFF_STATIC_FIELD,
                &[self.ptr_ty, types::I32, types::I32],
                &[self.ctx_ptr, owner_val, field_val],
            );
            return Ok(self.load_ret_value(TyRepr::of(result_ty)));
        }
        if matches!(object.ty, PainlessType::Array) && property == "length" {
            let object_val = self.compile_expr(object)?;
            let (tag, payload) = self.box_value(object_val)?;
            if null_safe {
                let null_block = self.builder.create_block();
                let non_null_block = self.builder.create_block();
                let merge = self.builder.create_block();
                self.builder.append_block_param(merge, types::I32);
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, tag, 0);
                self.builder
                    .ins()
                    .brif(is_null, null_block, &[], non_null_block, &[]);
                self.builder.switch_to_block(null_block);
                let zero = self.builder.ins().iconst(types::I32, 0);
                self.builder.ins().jump(merge, &[zero.into()]);
                self.builder.switch_to_block(non_null_block);
                self.call_helper_checked(
                    OFF_ARRAY_LENGTH,
                    &[self.ptr_ty, types::I64, types::I64],
                    &[self.ctx_ptr, tag, payload],
                );
                let len = match self.load_ret_value(TyRepr::I32) {
                    TypedValue::I32(v) => v,
                    _ => self.builder.ins().iconst(types::I32, 0),
                };
                self.builder.ins().jump(merge, &[len.into()]);
                self.builder.switch_to_block(merge);
                return Ok(TypedValue::I32(self.builder.block_params(merge)[0]));
            }
            let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, tag, 0);
            self.emit_native_error_if(is_null, ERR_NULL_POINTER);
            self.call_helper_checked(
                OFF_ARRAY_LENGTH,
                &[self.ptr_ty, types::I64, types::I64],
                &[self.ctx_ptr, tag, payload],
            );
            return Ok(self.load_ret_value(TyRepr::I32));
        }
        let object_val = self.compile_expr(object)?;
        let (tag, payload) = self.box_value(object_val)?;
        let name_cid = self.pool.intern_str(property);
        let name_val = self.builder.ins().iconst(types::I32, i64::from(name_cid));
        if null_safe {
            let null_block = self.builder.create_block();
            let non_null_block = self.builder.create_block();
            let merge = self.builder.create_block();
            let repr = TyRepr::of(result_ty);
            for ty in repr.abi_types() {
                self.builder.append_block_param(merge, ty);
            }
            let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, tag, 0);
            self.builder
                .ins()
                .brif(is_null, null_block, &[], non_null_block, &[]);
            self.builder.switch_to_block(null_block);
            let null_val = self.default_value(repr);
            let args = self.flatten_value(null_val);
            self.builder.ins().jump(
                merge,
                args.iter()
                    .copied()
                    .map(Into::into)
                    .collect::<Vec<_>>()
                    .as_slice(),
            );
            self.builder.switch_to_block(non_null_block);
            self.call_helper_checked(
                OFF_GET_MEMBER,
                &[self.ptr_ty, types::I64, types::I64, types::I32],
                &[self.ctx_ptr, tag, payload, name_val],
            );
            let val = self.get_ret_for_type(result_ty)?;
            let args = self.flatten_value(val);
            self.builder.ins().jump(
                merge,
                args.iter()
                    .copied()
                    .map(Into::into)
                    .collect::<Vec<_>>()
                    .as_slice(),
            );
            self.builder.switch_to_block(merge);
            let params = self.builder.block_params(merge).to_vec();
            return Ok(match repr {
                TyRepr::Void => TypedValue::Void,
                TyRepr::I32 => TypedValue::I32(params[0]),
                TyRepr::I64 => TypedValue::I64(params[0]),
                TyRepr::F32 => TypedValue::F32(params[0]),
                TyRepr::F64 => TypedValue::F64(params[0]),
                TyRepr::Bool => TypedValue::Bool(params[0]),
                TyRepr::Def => TypedValue::Def {
                    tag: params[0],
                    payload: params[1],
                },
            });
        }
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, tag, 0);
        self.emit_native_error_if(is_null, ERR_NULL_POINTER);
        self.call_helper_checked(
            OFF_GET_MEMBER,
            &[self.ptr_ty, types::I64, types::I64, types::I32],
            &[self.ctx_ptr, tag, payload, name_val],
        );
        self.get_ret_for_type(result_ty)
    }

    fn get_ret_for_type(&mut self, ty: &PainlessType) -> CompileResult<TypedValue> {
        let repr = TyRepr::of(ty);
        if repr == TyRepr::Def {
            let (tag, payload) = self.load_ret_def();
            Ok(TypedValue::Def { tag, payload })
        } else {
            let (tag, payload) = self.load_ret_def();
            let def = TypedValue::Def { tag, payload };
            self.coerce(def, repr)
        }
    }

    fn compile_index(
        &mut self,
        object: &TypedExpr,
        index: &TypedExpr,
        null_safe: bool,
        result_ty: &PainlessType,
    ) -> CompileResult<TypedValue> {
        let object_val = self.compile_expr(object)?;
        let (obj_tag, obj_payload) = self.box_value(object_val)?;
        if null_safe {
            let null_block = self.builder.create_block();
            let non_null_block = self.builder.create_block();
            let merge = self.builder.create_block();
            let repr = TyRepr::of(result_ty);
            for ty in repr.abi_types() {
                self.builder.append_block_param(merge, ty);
            }
            let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, obj_tag, 0);
            self.builder
                .ins()
                .brif(is_null, null_block, &[], non_null_block, &[]);
            self.builder.switch_to_block(null_block);
            let null_val = self.default_value(repr);
            let args = self.flatten_value(null_val);
            self.builder.ins().jump(
                merge,
                args.iter()
                    .copied()
                    .map(Into::into)
                    .collect::<Vec<_>>()
                    .as_slice(),
            );
            self.builder.switch_to_block(non_null_block);
            let index_val = self.compile_expr(index)?;
            let result = self.emit_index_get(obj_tag, obj_payload, index_val, result_ty, index)?;
            let args = self.flatten_value(result);
            self.builder.ins().jump(
                merge,
                args.iter()
                    .copied()
                    .map(Into::into)
                    .collect::<Vec<_>>()
                    .as_slice(),
            );
            self.builder.switch_to_block(merge);
            let params = self.builder.block_params(merge).to_vec();
            return Ok(match repr {
                TyRepr::Void => TypedValue::Void,
                TyRepr::I32 => TypedValue::I32(params[0]),
                TyRepr::I64 => TypedValue::I64(params[0]),
                TyRepr::F32 => TypedValue::F32(params[0]),
                TyRepr::F64 => TypedValue::F64(params[0]),
                TyRepr::Bool => TypedValue::Bool(params[0]),
                TyRepr::Def => TypedValue::Def {
                    tag: params[0],
                    payload: params[1],
                },
            });
        }
        let index_val = self.compile_expr(index)?;
        self.emit_index_get(obj_tag, obj_payload, index_val, result_ty, index)
    }

    fn emit_index_get(
        &mut self,
        obj_tag: Value,
        obj_payload: Value,
        index_val: TypedValue,
        result_ty: &PainlessType,
        index_expr: &TypedExpr,
    ) -> CompileResult<TypedValue> {
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, obj_tag, 0);
        self.emit_native_error_if(is_null, ERR_NULL_POINTER);
        let index_def = self.box_value(index_val)?;
        let _ = index_expr;
        let (idx_tag, idx_payload) = index_def;
        self.call_helper_checked(
            OFF_GET_INDEX,
            &[self.ptr_ty, types::I64, types::I64, types::I64, types::I64],
            &[self.ctx_ptr, obj_tag, obj_payload, idx_tag, idx_payload],
        );
        self.get_ret_for_type(result_ty)
    }

    fn compile_assignment(
        &mut self,
        op: AssignOp,
        target: &TypedExpr,
        value: &TypedExpr,
        result_ty: &PainlessType,
    ) -> CompileResult<TypedValue> {
        let lvalue = self.compile_lvalue(target)?;
        let rhs = self.compile_expr(value)?;
        let final_value = if op == AssignOp::Assign {
            self.coerce(rhs, TyRepr::of(&target.ty))?
        } else {
            let old = self.read_lvalue(&lvalue)?;
            let old_typed = self.coerce(old, TyRepr::of(&target.ty))?;
            let binary = assign_to_binary(op);
            let computed = self.emit_binary_values(
                binary,
                old_typed,
                &target.ty,
                rhs,
                &value.ty,
                result_ty,
                target.span,
            )?;
            self.coerce(computed, TyRepr::of(&target.ty))?
        };
        self.write_lvalue(&lvalue, final_value)?;
        Ok(final_value)
    }

    fn compile_lvalue(&mut self, target: &TypedExpr) -> CompileResult<LValue> {
        match &target.kind {
            TypedExprKind::Ident { name } => {
                let Some(slot) = self.lookup_slot(name) else {
                    return Err(CompileError::from_span(
                        target.span,
                        format!("cannot assign to '{name}'"),
                        name.as_str(),
                    ));
                };
                Ok(LValue::Local { slot })
            }
            TypedExprKind::Member {
                object, property, ..
            } => {
                let object_val = self.compile_expr(object)?;
                let (tag, payload) = self.box_value(object_val)?;
                let name_cid = self.pool.intern_str(property);
                Ok(LValue::Member {
                    tag,
                    payload,
                    name_cid,
                })
            }
            TypedExprKind::Index { object, index, .. } => {
                let object_val = self.compile_expr(object)?;
                let (obj_tag, obj_payload) = self.box_value(object_val)?;
                let index_val = self.compile_expr(index)?;
                let (idx_tag, idx_payload) = self.box_value(index_val)?;
                Ok(LValue::Index {
                    obj_tag,
                    obj_payload,
                    idx_tag,
                    idx_payload,
                })
            }
            _ => Err(CompileError::from_span(
                target.span,
                "invalid assignment target",
                "assignment target",
            )),
        }
    }

    fn read_lvalue(&mut self, lvalue: &LValue) -> CompileResult<TypedValue> {
        match lvalue {
            LValue::Local { slot } => Ok(self.read_slot(*slot)),
            LValue::Member {
                tag,
                payload,
                name_cid,
                ..
            } => {
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, *tag, 0);
                self.emit_native_error_if(is_null, ERR_NULL_POINTER);
                let name_val = self.builder.ins().iconst(types::I32, i64::from(*name_cid));
                self.call_helper_checked(
                    OFF_GET_MEMBER,
                    &[self.ptr_ty, types::I64, types::I64, types::I32],
                    &[self.ctx_ptr, *tag, *payload, name_val],
                );
                let (rt, rp) = self.load_ret_def();
                Ok(TypedValue::Def {
                    tag: rt,
                    payload: rp,
                })
            }
            LValue::Index {
                obj_tag,
                obj_payload,
                idx_tag,
                idx_payload,
                ..
            } => {
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, *obj_tag, 0);
                self.emit_native_error_if(is_null, ERR_NULL_POINTER);
                self.call_helper_checked(
                    OFF_GET_INDEX,
                    &[self.ptr_ty, types::I64, types::I64, types::I64, types::I64],
                    &[self.ctx_ptr, *obj_tag, *obj_payload, *idx_tag, *idx_payload],
                );
                let (rt, rp) = self.load_ret_def();
                Ok(TypedValue::Def {
                    tag: rt,
                    payload: rp,
                })
            }
        }
    }

    fn write_lvalue(&mut self, lvalue: &LValue, value: TypedValue) -> CompileResult<()> {
        match lvalue {
            LValue::Local { slot } => self.write_slot(*slot, value),
            LValue::Member {
                tag,
                payload,
                name_cid,
                ..
            } => {
                let (vt, vp) = self.box_value(value)?;
                let name_val = self.builder.ins().iconst(types::I32, i64::from(*name_cid));
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, *tag, 0);
                self.emit_native_error_if(is_null, ERR_NULL_POINTER);
                self.call_helper_checked(
                    OFF_SET_MEMBER,
                    &[
                        self.ptr_ty,
                        types::I64,
                        types::I64,
                        types::I32,
                        types::I64,
                        types::I64,
                    ],
                    &[self.ctx_ptr, *tag, *payload, name_val, vt, vp],
                );
                Ok(())
            }
            LValue::Index {
                obj_tag,
                obj_payload,
                idx_tag,
                idx_payload,
                ..
            } => {
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, *obj_tag, 0);
                self.emit_native_error_if(is_null, ERR_NULL_POINTER);
                let (vt, vp) = self.box_value(value)?;
                self.call_helper_checked(
                    OFF_SET_INDEX,
                    &[
                        self.ptr_ty,
                        types::I64,
                        types::I64,
                        types::I64,
                        types::I64,
                        types::I64,
                        types::I64,
                    ],
                    &[
                        self.ctx_ptr,
                        *obj_tag,
                        *obj_payload,
                        *idx_tag,
                        *idx_payload,
                        vt,
                        vp,
                    ],
                );
                Ok(())
            }
        }
    }

    fn emit_arg_buffer(&mut self, args: &[TypedValue]) -> CompileResult<Value> {
        let count = args.len();
        let bytes = u32::try_from(count.max(1) * 16).unwrap_or(u32::MAX);
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            bytes,
            3,
        ));
        let base = self.builder.ins().stack_addr(self.ptr_ty, slot, 0);
        for (index, value) in args.iter().enumerate() {
            let (tag, payload) = self.box_value(*value)?;
            let offset = i32::try_from(index * 16).unwrap_or(i32::MAX);
            self.builder
                .ins()
                .store(MemFlagsData::trusted(), tag, base, offset);
            self.builder
                .ins()
                .store(MemFlagsData::trusted(), payload, base, offset + 8);
        }
        Ok(base)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_call(
        &mut self,
        callee: &TypedExpr,
        arguments: &[TypedExpr],
        resolved: Option<&crate::ir::ResolvedMethod>,
        null_safe: bool,
        expr: &TypedExpr,
    ) -> CompileResult<TypedValue> {
        if let Some(resolved) = resolved {
            let site = CallSite {
                owner: resolved.owner.clone(),
                method: resolved.name.clone(),
                arity: resolved.arity,
                return_type: resolved.return_type.clone(),
                is_static: resolved.is_static,
            };
            let call_id = self.pool.add_call(site);
            let call_id_val = self.builder.ins().iconst(types::I32, i64::from(call_id));
            if resolved.is_static {
                let mut args = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    args.push(self.compile_expr(argument)?);
                }
                let buf = self.emit_arg_buffer(&args)?;
                let argc = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(arguments.len() as u32));
                self.call_helper_checked(
                    OFF_CALL_STATIC,
                    &[self.ptr_ty, types::I32, self.ptr_ty, types::I32],
                    &[self.ctx_ptr, call_id_val, buf, argc],
                );
                return self.get_ret_for_type(&resolved.return_type);
            }
            let (object, member_null_safe) = match &callee.kind {
                TypedExprKind::Member {
                    object, null_safe, ..
                } => (object.as_ref(), *null_safe),
                _ => {
                    return Err(CompileError::from_span(
                        expr.span,
                        "instance method call is missing its receiver",
                        "call",
                    ));
                }
            };
            let receiver_val = self.compile_expr(object)?;
            let (recv_tag, recv_payload) = self.box_value(receiver_val)?;
            let skip_null = null_safe || member_null_safe;
            if skip_null {
                let null_block = self.builder.create_block();
                let call_block = self.builder.create_block();
                let merge = self.builder.create_block();
                let repr = TyRepr::of(&resolved.return_type);
                for ty in repr.abi_types() {
                    self.builder.append_block_param(merge, ty);
                }
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, recv_tag, 0);
                self.builder
                    .ins()
                    .brif(is_null, null_block, &[], call_block, &[]);
                self.builder.switch_to_block(null_block);
                let null_val = self.default_value(repr);
                let args = self.flatten_value(null_val);
                self.builder.ins().jump(
                    merge,
                    args.iter()
                        .copied()
                        .map(Into::into)
                        .collect::<Vec<_>>()
                        .as_slice(),
                );
                self.builder.switch_to_block(call_block);
                let mut args = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    args.push(self.compile_expr(argument)?);
                }
                let buf = self.emit_arg_buffer(&args)?;
                let argc = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(arguments.len() as u32));
                self.call_helper_checked(
                    OFF_CALL_METHOD,
                    &[
                        self.ptr_ty,
                        types::I32,
                        types::I64,
                        types::I64,
                        self.ptr_ty,
                        types::I32,
                    ],
                    &[self.ctx_ptr, call_id_val, recv_tag, recv_payload, buf, argc],
                );
                let val = self.get_ret_for_type(&resolved.return_type)?;
                let args = self.flatten_value(val);
                self.builder.ins().jump(
                    merge,
                    args.iter()
                        .copied()
                        .map(Into::into)
                        .collect::<Vec<_>>()
                        .as_slice(),
                );
                self.builder.switch_to_block(merge);
                let params = self.builder.block_params(merge).to_vec();
                return Ok(match repr {
                    TyRepr::Void => TypedValue::Void,
                    TyRepr::I32 => TypedValue::I32(params[0]),
                    TyRepr::I64 => TypedValue::I64(params[0]),
                    TyRepr::F32 => TypedValue::F32(params[0]),
                    TyRepr::F64 => TypedValue::F64(params[0]),
                    TyRepr::Bool => TypedValue::Bool(params[0]),
                    TyRepr::Def => TypedValue::Def {
                        tag: params[0],
                        payload: params[1],
                    },
                });
            }
            let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, recv_tag, 0);
            self.emit_native_error_if(is_null, ERR_NULL_POINTER);
            let mut args = Vec::with_capacity(arguments.len());
            for argument in arguments {
                args.push(self.compile_expr(argument)?);
            }
            let buf = self.emit_arg_buffer(&args)?;
            let argc = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(arguments.len() as u32));
            self.call_helper_checked(
                OFF_CALL_METHOD,
                &[
                    self.ptr_ty,
                    types::I32,
                    types::I64,
                    types::I64,
                    self.ptr_ty,
                    types::I32,
                ],
                &[self.ctx_ptr, call_id_val, recv_tag, recv_payload, buf, argc],
            );
            return self.get_ret_for_type(&resolved.return_type);
        }
        match &callee.kind {
            TypedExprKind::Ident { name } if name == "emit" => {
                if let Some(argument) = arguments.first() {
                    let value = self.compile_expr(argument)?;
                    let (tag, payload) = self.box_value(value)?;
                    self.call_helper_checked(
                        OFF_EMIT,
                        &[self.ptr_ty, types::I64, types::I64],
                        &[self.ctx_ptr, tag, payload],
                    );
                }
                Ok(TypedValue::Void)
            }
            TypedExprKind::Ident { name } => self.compile_user_call(name, arguments, expr.span),
            TypedExprKind::Member {
                object, property, ..
            } if matches!(object.kind, TypedExprKind::This) => {
                self.compile_user_call(property, arguments, expr.span)
            }
            TypedExprKind::Member { object, .. }
                if matches!(object.ty, PainlessType::Null) && null_safe =>
            {
                let _ = self.compile_expr(object)?;
                Ok(TypedValue::Def {
                    tag: self.builder.ins().iconst(types::I64, 0),
                    payload: self.builder.ins().iconst(types::I64, 0),
                })
            }
            _ => Err(CompileError::from_span(
                expr.span,
                "dynamic callable values are not supported by the Tier-1 compiler",
                "call",
            )),
        }
    }

    fn compile_user_call(
        &mut self,
        name: &str,
        arguments: &[TypedExpr],
        span: Span,
    ) -> CompileResult<TypedValue> {
        let key = (name.to_owned(), arguments.len());
        let Some(info) = self.function_map.get(&key).cloned() else {
            return Err(CompileError::from_span(
                span,
                format!(
                    "unknown helper function '{name}' with {} argument(s)",
                    arguments.len()
                ),
                name,
            ));
        };
        let mut args = vec![self.ctx_ptr];
        for (index, argument) in arguments.iter().enumerate() {
            let value = self.compile_expr(argument)?;
            let param_ty = info
                .param_types
                .get(index)
                .cloned()
                .unwrap_or(PainlessType::Def);
            let coerced = self.coerce(value, TyRepr::of(&param_ty))?;
            args.extend(self.flatten_value(coerced));
        }
        let func_ref = if let Some(func_ref) = self.user_func_refs.get(&info.index) {
            *func_ref
        } else {
            let sig_ref = self.builder.import_signature(info.signature.clone());
            let name_ref = self.user_name_refs[info.index];
            let data = ExtFuncData {
                name: ExternalName::user(name_ref),
                signature: sig_ref,
                colocated: true,
                patchable: false,
            };
            let func_ref = self.builder.import_function(data);
            self.user_func_refs.insert(info.index, func_ref);
            func_ref
        };
        // A callee that fails does not leave its call level, so a caught error has to restore it.
        let depth = (!self.handlers.is_empty()).then(|| {
            self.builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                OFF_CTX_CALL_DEPTH,
            )
        });
        let call = self.builder.ins().call(func_ref, &args);
        let results = self.builder.inst_results(call).to_vec();
        if let Some(depth) = depth {
            self.builder.ins().store(
                MemFlagsData::trusted(),
                depth,
                self.ctx_ptr,
                OFF_CTX_CALL_DEPTH,
            );
        }
        self.branch_on_status(results[0]);
        let ret_repr = TyRepr::of(&info.return_type);
        let next = 1usize;
        Ok(match ret_repr {
            TyRepr::Void => TypedValue::Void,
            TyRepr::I32 => TypedValue::I32(results[next]),
            TyRepr::I64 => {
                let v = results[next];
                TypedValue::I64(v)
            }
            TyRepr::F32 => TypedValue::F32(results[next]),
            TyRepr::F64 => TypedValue::F64(results[next]),
            TyRepr::Bool => TypedValue::Bool(results[next]),
            TyRepr::Def => {
                let (tag, payload) = self.load_ret_def();
                TypedValue::Def { tag, payload }
            }
        })
    }

    fn compile_new_object(
        &mut self,
        type_name: &str,
        arguments: &[TypedExpr],
    ) -> CompileResult<TypedValue> {
        if !crate::jit::runtime::knows_constructor(type_name) {
            return Err(CompileError::new(
                1,
                1,
                0,
                format!("only the interpreter has the constructor of {type_name}"),
                "<script>",
            ));
        }
        let mut args = Vec::with_capacity(arguments.len());
        for argument in arguments {
            args.push(self.compile_expr(argument)?);
        }
        let buf = self.emit_arg_buffer(&args)?;
        let type_cid = self.pool.intern_str(type_name);
        let type_val = self.builder.ins().iconst(types::I32, i64::from(type_cid));
        let argc = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(arguments.len() as u32));
        self.call_helper_checked(
            OFF_NEW_OBJECT,
            &[self.ptr_ty, types::I32, self.ptr_ty, types::I32],
            &[self.ctx_ptr, type_val, buf, argc],
        );
        let (tag, payload) = self.load_ret_def();
        Ok(TypedValue::Def { tag, payload })
    }

    fn compile_new_array(
        &mut self,
        size: Option<&TypedExpr>,
        initializer: Option<&[TypedExpr]>,
        element: &PainlessType,
    ) -> CompileResult<TypedValue> {
        if let Some(elements) = initializer {
            return self.compile_list_literal(elements);
        }
        let Some(size_expr) = size else {
            self.call_helper_checked(OFF_ALLOC_LIST, &[self.ptr_ty], &[self.ctx_ptr]);
            let (tag, payload) = self.load_ret_def();
            return Ok(TypedValue::Def { tag, payload });
        };
        let size_val = self.compile_expr(size_expr)?;
        let size_i32 = self.coerce(size_val, TyRepr::I32)?;
        let size = match size_i32 {
            TypedValue::I32(v) => v,
            _ => self.builder.ins().iconst(types::I32, 0),
        };
        let tag = crate::value::DefValue::array_default(element).tag() as i64;
        let fill = self.builder.ins().iconst(types::I32, tag);
        self.call_helper_checked(
            OFF_NEW_ARRAY_SIZE,
            &[self.ptr_ty, types::I32, types::I32],
            &[self.ctx_ptr, size, fill],
        );
        let (tag, payload) = self.load_ret_def();
        Ok(TypedValue::Def { tag, payload })
    }
}

enum LValue {
    Local {
        slot: Slot,
    },
    Member {
        tag: Value,
        payload: Value,
        name_cid: u32,
    },
    Index {
        obj_tag: Value,
        obj_payload: Value,
        idx_tag: Value,
        idx_payload: Value,
    },
}
