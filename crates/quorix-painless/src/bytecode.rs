//! Tier-0 register-based bytecode format and typed-IR lowering pass.
//!
//! The compiler lowers a type-checked [`TypedScript`] into a compact,
//! register-addressed instruction set. Statically typed primitive expressions
//! use unboxed fast-path instructions (`I32`, `I64`, `F32`, `F64`, `Bool`),
//! while dynamic `def` values use the 16-byte [`crate::value::DefValue`]
//! boxing/unboxing operations. Every loop back-edge is an explicit
//! [`Instruction::LoopBackEdge`] so the interpreter can decrement fuel without
//! relying on hardware traps.

#![deny(unsafe_code)]

use std::collections::HashMap;

use crate::allowlist;
use crate::ast::{AssignOp, BinaryOp, Literal, PostfixOp, UnaryOp};
use crate::context::ScriptContext;
use crate::error::{CompileError, CompileResult};
use crate::ir::{
    PainlessType, TypedBlock, TypedCatchClause, TypedExpr, TypedExprKind, TypedFunctionDecl,
    TypedLambdaBody, TypedLambdaParameter, TypedScript, TypedStmt,
};
use crate::token::Span;
use crate::typecheck::{IntoScript, compile_to_ir};
use crate::value::DefValue;

/// Sentinel jump target meaning "no target" for optional handler destinations.
pub const NO_TARGET: u32 = u32::MAX;

/// Compile-time constant stored in the module constant pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constant {
    /// UTF-8 string literal (allocated lazily in the per-script arena on load).
    Str(String),
    /// Java-compatible regular expression literal.
    Pattern {
        /// Raw Java regex source.
        source: String,
        /// Decoded Java `Pattern` flags bitmask.
        flags: u32,
    },
}

/// Coercion/boxing target kind used by [`Instruction::Coerce`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoerceKind {
    /// Unbox/convert to 32-bit signed integer.
    I32,
    /// Unbox/convert to 64-bit signed integer.
    I64,
    /// Unbox/convert to 32-bit IEEE-754 float.
    F32,
    /// Unbox/convert to 64-bit IEEE-754 float.
    F64,
    /// Unbox/convert to boolean.
    Bool,
    /// Unbox/convert to a 16-bit UTF-16 `char` (`java.lang.Character`).
    Char,
    /// Box a primitive value into a 16-byte `DefValue`.
    Def,
    /// Reference identity conversion (null-safe no-op).
    Identity,
}

/// Primitive unboxed register kind for typed fast-path operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericKind {
    /// 32-bit signed integer.
    I32,
    /// 64-bit signed integer.
    I64,
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
}

/// Unboxed numeric unary operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericUnaryOp {
    /// Arithmetic negation.
    Neg,
    /// Bitwise complement (integral kinds only).
    BitNot,
}

/// Unboxed numeric binary operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericBinaryOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division (integer zero divisor errors; float follows IEEE-754).
    Div,
    /// Remainder (integer zero divisor errors; float follows IEEE-754).
    Mod,
    /// Left shift.
    Shl,
    /// Arithmetic right shift.
    Shr,
    /// Unsigned right shift.
    UShr,
    /// Bitwise AND.
    BitAnd,
    /// Bitwise OR.
    BitOr,
    /// Bitwise XOR.
    BitXor,
}

/// Dynamic `DefValue` arithmetic/bitwise operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynamicBinaryOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// Remainder.
    Mod,
    /// Left shift.
    Shl,
    /// Arithmetic right shift.
    Shr,
    /// Unsigned right shift.
    UShr,
    /// Bitwise AND.
    BitAnd,
    /// Bitwise OR.
    BitOr,
    /// Bitwise XOR.
    BitXor,
}

/// Comparison/equality/regex binary operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareOp {
    /// Structural equality `==`.
    Eq,
    /// Structural inequality `!=`.
    NotEq,
    /// Reference equality `===`.
    RefEq,
    /// Reference inequality `!==`.
    RefNotEq,
    /// Numeric less-than.
    Lt,
    /// Numeric less-than-or-equal.
    Le,
    /// Numeric greater-than.
    Gt,
    /// Numeric greater-than-or-equal.
    Ge,
    /// Regex find `=~`.
    Match,
    /// Regex full match `==~`.
    FullMatch,
}

/// Script global bound by the execution context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Global {
    /// `params`.
    Params,
    /// `doc`.
    Doc,
    /// `_score`.
    Score,
    /// `ctx`.
    Ctx,
    /// `state`.
    State,
}

/// Resolved method call-site metadata (owner, name, arity, staticness).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSite {
    /// Allowlisted owner class or `"def"`.
    pub owner: String,
    /// Method name.
    pub method: String,
    /// Parameter count.
    pub arity: usize,
    /// Statically resolved return type.
    pub return_type: PainlessType,
    /// Whether the call is static (no receiver register).
    pub is_static: bool,
}

/// One register-based Tier-0 instruction.
#[derive(Debug, Clone, PartialEq)]
pub enum Instruction {
    /// Load null.
    LoadNull {
        /// Destination register.
        dst: u16,
    },
    /// Load boolean.
    LoadBool {
        /// Destination register.
        dst: u16,
        /// Immediate boolean value.
        value: bool,
    },
    /// Load `int`.
    LoadI32 {
        /// Destination register.
        dst: u16,
        /// Immediate value.
        value: i32,
    },
    /// Load `long`.
    LoadI64 {
        /// Destination register.
        dst: u16,
        /// Immediate value.
        value: i64,
    },
    /// Load `float`.
    LoadF32 {
        /// Destination register.
        dst: u16,
        /// Immediate value.
        value: f32,
    },
    /// Load `double`.
    LoadF64 {
        /// Destination register.
        dst: u16,
        /// Immediate value.
        value: f64,
    },
    /// Load a string constant from the constant pool into the arena.
    LoadStr {
        /// Destination register.
        dst: u16,
        /// Constant pool index.
        constant: u32,
    },
    /// Load a compiled regex pattern constant.
    LoadPattern {
        /// Destination register.
        dst: u16,
        /// Constant pool index.
        constant: u32,
    },
    /// Copy one register to another.
    Move {
        /// Destination register.
        dst: u16,
        /// Source register.
        src: u16,
    },
    /// Unbox/box/convert a value.
    Coerce {
        /// Destination register.
        dst: u16,
        /// Source register.
        src: u16,
        /// Target conversion kind.
        kind: CoerceKind,
    },
    /// Load a context-bound global value.
    LoadGlobal {
        /// Destination register.
        dst: u16,
        /// Global selector.
        global: Global,
    },
    /// Load an allowlisted static field (`Math.PI`, `Integer.MAX_VALUE`, ...).
    LoadStaticField {
        /// Destination register.
        dst: u16,
        /// Owner class name string constant id.
        owner: u32,
        /// Field name string constant id.
        field: u32,
    },
    /// Unboxed unary numeric operation.
    UnaryTyped {
        /// Destination register.
        dst: u16,
        /// Operation.
        op: NumericUnaryOp,
        /// Unboxed numeric kind.
        kind: NumericKind,
        /// Source register.
        src: u16,
    },
    /// Dynamic unary numeric/bitwise operation.
    UnaryDynamic {
        /// Destination register.
        dst: u16,
        /// Operation.
        op: NumericUnaryOp,
        /// Source register.
        src: u16,
    },
    /// Boolean negation (`!`).
    NotBool {
        /// Destination register.
        dst: u16,
        /// Source register.
        src: u16,
    },
    /// Unboxed binary numeric/bitwise operation.
    BinaryTyped {
        /// Destination register.
        dst: u16,
        /// Operation.
        op: NumericBinaryOp,
        /// Unboxed numeric result/operand kind.
        kind: NumericKind,
        /// Left-hand register.
        lhs: u16,
        /// Right-hand register.
        rhs: u16,
    },
    /// Dynamic `DefValue` numeric/bitwise operation with Java promotion.
    BinaryDynamic {
        /// Destination register.
        dst: u16,
        /// Operation.
        op: DynamicBinaryOp,
        /// Left-hand register.
        lhs: u16,
        /// Right-hand register.
        rhs: u16,
    },
    /// Java string concatenation.
    Concat {
        /// Destination register.
        dst: u16,
        /// Left-hand register.
        lhs: u16,
        /// Right-hand register.
        rhs: u16,
    },
    /// Comparison, equality, reference equality, or regex match.
    Compare {
        /// Destination boolean register.
        dst: u16,
        /// Comparison operation.
        op: CompareOp,
        /// Left-hand register.
        lhs: u16,
        /// Right-hand register.
        rhs: u16,
    },
    /// Unconditional jump.
    Jump {
        /// Absolute instruction index.
        target: u32,
    },
    /// Branch when condition is falsy.
    JumpIfFalse {
        /// Condition register.
        condition: u16,
        /// Absolute instruction index.
        target: u32,
    },
    /// Branch when condition is truthy.
    JumpIfTrue {
        /// Condition register.
        condition: u16,
        /// Absolute instruction index.
        target: u32,
    },
    /// Branch when value is null (for `?.` and Elvis).
    JumpIfNull {
        /// Checked register.
        src: u16,
        /// Absolute instruction index.
        target: u32,
    },
    /// Branch when value is non-null.
    JumpIfNotNull {
        /// Checked register.
        src: u16,
        /// Absolute instruction index.
        target: u32,
    },
    /// Loop back-edge: consumes one fuel unit and jumps to `target`.
    LoopBackEdge {
        /// Absolute instruction index.
        target: u32,
    },
    /// Return from the current script/function frame.
    Return {
        /// Optional return value register.
        value: Option<u16>,
    },
    /// Call a user-defined script function.
    CallUser {
        /// Destination register.
        dst: u16,
        /// Function chunk index (`1 +` declaration order).
        function: u32,
        /// Argument registers in declaration order.
        args: Vec<u16>,
    },
    /// Call an allowlisted static method.
    CallStatic {
        /// Destination register.
        dst: u16,
        /// Call-site pool index.
        call: u32,
        /// Argument registers.
        args: Vec<u16>,
    },
    /// Call an allowlisted instance method.
    CallMethod {
        /// Destination register.
        dst: u16,
        /// Call-site pool index.
        call: u32,
        /// Receiver register.
        receiver: u16,
        /// Argument registers.
        args: Vec<u16>,
    },
    /// Read a field/property from a value.
    GetMember {
        /// Destination register.
        dst: u16,
        /// Object register.
        object: u16,
        /// Property name string constant id.
        name: u32,
    },
    /// Write a field/property on a value.
    SetMember {
        /// Object register.
        object: u16,
        /// Property name string constant id.
        name: u32,
        /// Assigned value register.
        value: u16,
    },
    /// Read an index from a list/map/array or `doc['field']`.
    GetIndex {
        /// Destination register.
        dst: u16,
        /// Object register.
        object: u16,
        /// Index/key register.
        index: u16,
    },
    /// Write an index on a list/map/array.
    SetIndex {
        /// Object register.
        object: u16,
        /// Index/key register.
        index: u16,
        /// Assigned value register.
        value: u16,
    },
    /// Read `.length` from an array.
    ArrayLength {
        /// Destination register.
        dst: u16,
        /// Array register.
        array: u16,
    },
    /// Allocate a new empty arena-backed list.
    NewList {
        /// Destination register.
        dst: u16,
    },
    /// Append to an arena-backed list (boxes value into `DefValue`).
    ListPush {
        /// List register.
        list: u16,
        /// Value register.
        value: u16,
    },
    /// Allocate a new empty arena-backed map.
    NewMap {
        /// Destination register.
        dst: u16,
    },
    /// Put an entry into an arena-backed map (boxes key/value).
    MapPut {
        /// Map register.
        map: u16,
        /// Key register.
        key: u16,
        /// Value register.
        value: u16,
    },
    /// Allocate a new array (represented as an arena list).
    NewArray {
        /// Destination register.
        dst: u16,
        /// Size register (integral).
        size: u16,
        /// Value of every element.
        fill: DefValue,
    },
    /// Construct an allowlisted object (`ArrayList`, `HashMap`, `Exception`, ...).
    NewObject {
        /// Destination register.
        dst: u16,
        /// Type name string constant id.
        type_name: u32,
        /// Constructor argument registers.
        args: Vec<u16>,
    },
    /// Runtime `instanceof` type test.
    InstanceOf {
        /// Destination boolean register.
        dst: u16,
        /// Tested value register.
        src: u16,
        /// Type name string constant id.
        type_name: u32,
    },
    /// Initialize an iterator register from an iterable value.
    IterInit {
        /// Destination iterator register.
        dst: u16,
        /// Source iterable register.
        src: u16,
    },
    /// Advance an iterator, branching to `done_target` when exhausted.
    IterNext {
        /// Destination register for the next element.
        dst: u16,
        /// Iterator register.
        iter: u16,
        /// Absolute instruction index to jump to when exhausted.
        done_target: u32,
    },
    /// Emit a derived field value.
    Emit {
        /// Value register.
        value: u16,
    },
    /// Throw a user exception value.
    Throw {
        /// Exception value register.
        value: u16,
    },
    /// Install an exception handler covering subsequent instructions.
    PushHandler {
        /// Catch handler instruction index, or [`NO_TARGET`].
        catch_target: u32,
        /// Finally/error handler instruction index, or [`NO_TARGET`].
        finally_target: u32,
        /// Register receiving the exception value on dispatch.
        exception_reg: u16,
    },
    /// Remove the innermost active exception handler.
    PopHandler,
    /// Re-throw the pending caught error after a finally block.
    Rethrow {
        /// Exception register to convert back into a thrown value if needed.
        value: u16,
    },
    /// Allocate a closure or method reference value in the script arena.
    MakeClosure {
        /// Destination register receiving the function value.
        dst: u16,
        /// Target chunk index, or `METHOD_REF_FLAG | method_ref_index` for a method reference.
        function: u32,
        /// Captured outer local registers (or receiver register for bound method references).
        captures: Vec<u16>,
    },
}

/// High bit set on [`Instruction::MakeClosure::function`] when it indexes [`CompiledBytecode::method_refs`].
pub const METHOD_REF_FLAG: u32 = 0x8000_0000;

/// Target descriptor for a compiled method reference (`::`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MethodRefTarget {
    /// `Type::method`: static call or unbound instance call (receiver is arg 0).
    TypeMethod {
        /// Canonical allowlisted class name.
        class: String,
        /// Method name.
        method: String,
    },
    /// `expr::method`: bound instance call (receiver is `captures[0]`).
    Instance {
        /// Method name.
        method: String,
    },
    /// `Type::new`: constructor call.
    Constructor {
        /// Canonical allowlisted class name.
        class: String,
    },
    /// `this::function`: declared script helper function.
    ScriptFunction {
        /// Helper function name.
        name: String,
    },
}

/// A compiled function chunk (index 0 is the script main body).
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionChunk {
    /// Function name (`"<main>"` for the top-level script chunk).
    pub name: String,
    /// Declared parameter count.
    pub arity: usize,
    /// Total number of registers required by this chunk.
    pub register_count: u16,
    /// Instruction stream.
    pub instructions: Vec<Instruction>,
    /// Source offset (bytes) reported when the instruction at the same index fails.
    pub positions: Vec<u32>,
}

/// Register index alias.
pub type Chunk = FunctionChunk;

/// Constant pool index alias.
pub type BytecodeModule = CompiledBytecode;

/// Fully lowered Tier-0 bytecode program.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledBytecode {
    /// Function chunks; chunk 0 is the script main body.
    pub chunks: Vec<FunctionChunk>,
    /// Shared constant pool.
    pub constants: Vec<Constant>,
    /// Shared resolved method call-site pool.
    pub call_sites: Vec<CallSite>,
    /// Compiled method reference targets referenced via [`METHOD_REF_FLAG`].
    pub method_refs: Vec<MethodRefTarget>,
    /// Script context used to type-check the program.
    pub context: ScriptContext,
    /// Inferred script result type, when statically known.
    pub result_type: Option<PainlessType>,
    /// Whether the script uses members of the text tables of the allowlist.
    pub extended: bool,
}

impl CompiledBytecode {
    /// Compiles source, AST, or an existing script into Tier-0 bytecode.
    pub fn compile<I: IntoScript>(input: I, context: ScriptContext) -> CompileResult<Self> {
        compile_tier0(input, context)
    }

    /// Compiles an already type-checked script IR into Tier-0 bytecode.
    pub fn from_ir(ir: &TypedScript) -> CompileResult<Self> {
        compile_tier0_ir(ir)
    }

    /// Returns the main chunk.
    #[must_use]
    pub fn main_chunk(&self) -> Option<&FunctionChunk> {
        self.chunks.first()
    }

    /// Total instruction count across all chunks.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.chunks
            .iter()
            .map(|chunk| chunk.instructions.len())
            .sum()
    }

    /// Number of compiled chunks (main + helper functions).
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Register count of the main chunk.
    #[must_use]
    pub fn register_count(&self) -> usize {
        self.main_chunk()
            .map_or(0, |chunk| usize::from(chunk.register_count))
    }
}

/// Parses, type-checks, and lowers Painless input into Tier-0 bytecode.
pub fn compile_tier0<I: IntoScript>(
    input: I,
    context: ScriptContext,
) -> CompileResult<CompiledBytecode> {
    let ir = compile_to_ir(input, context)?;
    compile_tier0_ir(&ir)
}

/// Lowers a type-checked [`TypedScript`] into Tier-0 bytecode.
pub fn compile_tier0_ir(ir: &TypedScript) -> CompileResult<CompiledBytecode> {
    Compiler::new(ir).compile(ir)
}

#[derive(Default)]
struct Pool {
    constants: Vec<Constant>,
    string_ids: HashMap<String, u32>,
    call_sites: Vec<CallSite>,
    base_extra_chunk_id: u32,
    extra_chunks: Vec<FunctionChunk>,
    method_refs: Vec<MethodRefTarget>,
}

impl Pool {
    fn reserve_extra_chunk(&mut self) -> (u32, usize) {
        let idx = self.extra_chunks.len();
        self.extra_chunks.push(FunctionChunk {
            name: String::new(),
            arity: 0,
            register_count: 0,
            instructions: Vec::new(),
            positions: Vec::new(),
        });
        let chunk_id = self
            .base_extra_chunk_id
            .saturating_add(u32::try_from(idx).unwrap_or(u32::MAX));
        (chunk_id, idx)
    }

    fn add_method_ref(&mut self, target: MethodRefTarget) -> u32 {
        let idx = u32::try_from(self.method_refs.len()).unwrap_or(u32::MAX);
        self.method_refs.push(target);
        METHOD_REF_FLAG | idx
    }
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

#[derive(Debug, Clone)]
struct UserFunction {
    param_types: Vec<PainlessType>,
    chunk_id: u32,
}

struct PlannedFunction<'a> {
    decl: &'a TypedFunctionDecl,
    chunk_id: u32,
}

struct Compiler<'a> {
    pool: Pool,
    functions: HashMap<(String, usize), UserFunction>,
    planned: Vec<PlannedFunction<'a>>,
    chunks: Vec<FunctionChunk>,
}

impl<'a> Compiler<'a> {
    fn new(_ir: &'a TypedScript) -> Self {
        Self {
            pool: Pool::default(),
            functions: HashMap::new(),
            planned: Vec::new(),
            chunks: Vec::new(),
        }
    }

    fn compile(mut self, ir: &'a TypedScript) -> CompileResult<CompiledBytecode> {
        // Pre-scan top-level helper declarations so forward/recursive calls resolve.
        for stmt in &ir.statements {
            if let TypedStmt::Function(function) = stmt {
                let chunk_id = 1 + u32::try_from(self.planned.len()).map_err(|_| {
                    CompileError::from_span(
                        function.span,
                        "too many helper functions in script",
                        &function.name,
                    )
                })?;
                let key = (function.name.clone(), function.parameters.len());
                let user = UserFunction {
                    param_types: function.parameters.iter().map(|p| p.ty.clone()).collect(),
                    chunk_id,
                };
                self.functions.insert(key, user);
                self.planned.push(PlannedFunction {
                    decl: function,
                    chunk_id,
                });
            }
        }

        self.pool.base_extra_chunk_id = 1 + u32::try_from(self.planned.len()).unwrap_or(0);

        let main_ty = ir.result_type.clone().unwrap_or(PainlessType::Def);
        let main_chunk = {
            let mut lowering = Lowering::new(&mut self.pool, &self.functions, main_ty, true)?;
            lowering.compile_main(&ir.statements)?;
            lowering.finish("<main>", 0, ir.span)?
        };
        self.chunks.push(main_chunk);

        let planned = std::mem::take(&mut self.planned);
        for plan in planned {
            let decl = plan.decl;
            let mut lowering = Lowering::new(
                &mut self.pool,
                &self.functions,
                decl.return_ty.clone(),
                false,
            )?;
            lowering.bind_parameters(&decl.parameters)?;
            lowering.compile_typed_block(&decl.body)?;
            let chunk = lowering.finish(&decl.name, decl.parameters.len(), decl.span)?;
            let expected_index = usize::try_from(plan.chunk_id).unwrap_or(usize::MAX);
            debug_assert_eq!(self.chunks.len(), expected_index);
            self.chunks.push(chunk);
        }

        self.chunks.append(&mut self.pool.extra_chunks);

        Ok(CompiledBytecode {
            chunks: self.chunks,
            constants: self.pool.constants,
            call_sites: self.pool.call_sites,
            method_refs: self.pool.method_refs,
            context: ir.context,
            result_type: ir.result_type.clone(),
            extended: ir.extended,
        })
    }
}

#[derive(Debug, Clone)]
struct VarBinding {
    reg: u16,
    ty: PainlessType,
}

struct LoopContext {
    break_patches: Vec<u32>,
    continue_patches: Vec<u32>,
}

enum LValue {
    Local {
        reg: u16,
        ty: PainlessType,
    },
    Member {
        object: u16,
        name: u32,
        ty: PainlessType,
    },
    Index {
        object: u16,
        index: u16,
        ty: PainlessType,
    },
}

/// Where a failing expression is reported: member accesses and calls at their `.`, every other
/// expression at its first character.
fn expr_error_offset(expr: &TypedExpr) -> u32 {
    let at = match &expr.kind {
        TypedExprKind::Member { property, .. } => (expr.span.position + expr.span.length)
            .saturating_sub(property.len() + 1)
            .max(expr.span.position),
        TypedExprKind::Call { callee, .. } => match &callee.kind {
            TypedExprKind::Member { property, .. } => (callee.span.position + callee.span.length)
                .saturating_sub(property.len() + 1)
                .max(callee.span.position),
            _ => expr.span.position,
        },
        _ => expr.span.position,
    };
    u32::try_from(at).unwrap_or(u32::MAX)
}

struct Lowering<'a, 'p> {
    pool: &'p mut Pool,
    functions: &'a HashMap<(String, usize), UserFunction>,
    instructions: Vec<Instruction>,
    positions: Vec<u32>,
    cur_pos: u32,
    next_reg: u16,
    scopes: Vec<HashMap<String, VarBinding>>,
    loops: Vec<LoopContext>,
    return_ty: PainlessType,
    is_main: bool,
}

impl<'a, 'p> Lowering<'a, 'p> {
    fn new(
        pool: &'p mut Pool,
        functions: &'a HashMap<(String, usize), UserFunction>,
        return_ty: PainlessType,
        is_main: bool,
    ) -> CompileResult<Self> {
        Ok(Self {
            pool,
            functions,
            instructions: Vec::new(),
            positions: Vec::new(),
            cur_pos: 0,
            next_reg: 0,
            scopes: vec![HashMap::new()],
            loops: Vec::new(),
            return_ty,
            is_main,
        })
    }

    fn finish(self, name: &str, arity: usize, span: Span) -> CompileResult<FunctionChunk> {
        let _ = span;
        debug_assert_eq!(self.instructions.len(), self.positions.len());
        Ok(FunctionChunk {
            name: name.to_owned(),
            arity,
            register_count: self.next_reg,
            instructions: self.instructions,
            positions: self.positions,
        })
    }

    fn bind_parameters(&mut self, parameters: &[crate::ir::TypedParameter]) -> CompileResult<()> {
        for parameter in parameters {
            let reg = self.alloc_reg(parameter.span)?;
            self.scopes.last_mut().expect("root scope exists").insert(
                parameter.name.clone(),
                VarBinding {
                    reg,
                    ty: parameter.ty.clone(),
                },
            );
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Register/scope/instruction helpers
    // ------------------------------------------------------------------

    fn alloc_reg(&mut self, span: Span) -> CompileResult<u16> {
        let reg = self.next_reg;
        self.next_reg = self.next_reg.checked_add(1).ok_or_else(|| {
            CompileError::from_span(span, "script requires too many registers", "<registers>")
        })?;
        Ok(reg)
    }

    fn emit(&mut self, instr: Instruction) -> u32 {
        let pc = u32::try_from(self.instructions.len()).unwrap_or(u32::MAX);
        self.instructions.push(instr);
        self.positions.push(self.cur_pos);
        pc
    }

    fn current_pc(&self) -> u32 {
        u32::try_from(self.instructions.len()).unwrap_or(u32::MAX)
    }

    fn emit_jump_placeholder(&mut self, make: impl FnOnce(u32) -> Instruction) -> u32 {
        self.emit(make(NO_TARGET))
    }

    fn patch_target(&mut self, instr_pc: u32, target: u32) {
        let Some(instr) = self.instructions.get_mut(instr_pc as usize) else {
            return;
        };
        match instr {
            Instruction::Jump { target: slot }
            | Instruction::JumpIfFalse { target: slot, .. }
            | Instruction::JumpIfTrue { target: slot, .. }
            | Instruction::JumpIfNull { target: slot, .. }
            | Instruction::JumpIfNotNull { target: slot, .. }
            | Instruction::LoopBackEdge { target: slot }
            | Instruction::IterNext {
                done_target: slot, ..
            } => *slot = target,
            Instruction::PushHandler { catch_target, .. } if *catch_target == NO_TARGET => {
                *catch_target = target;
            }
            Instruction::PushHandler { finally_target, .. } if *finally_target == NO_TARGET => {
                *finally_target = target;
            }
            _ => {}
        }
    }

    fn patch_jump(&mut self, instr_pc: u32, target: u32) {
        self.patch_target(instr_pc, target);
    }

    fn lookup_local(&self, name: &str) -> Option<VarBinding> {
        for scope in self.scopes.iter().rev() {
            if let Some(binding) = scope.get(name) {
                return Some(binding.clone());
            }
        }
        None
    }

    fn define_local(&mut self, name: &str, reg: u16, ty: PainlessType) {
        self.scopes
            .last_mut()
            .expect("scope stack is never empty")
            .insert(name.to_owned(), VarBinding { reg, ty });
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn intern_str(&mut self, value: &str) -> u32 {
        self.pool.intern_str(value)
    }

    // ------------------------------------------------------------------
    // Statement compilation
    // ------------------------------------------------------------------

    fn compile_main(&mut self, statements: &[TypedStmt]) -> CompileResult<()> {
        let last_index = statements.len().saturating_sub(1);
        let mut returned = false;
        for (index, stmt) in statements.iter().enumerate() {
            match stmt {
                TypedStmt::Function(_) => {}
                TypedStmt::Expr { expr, .. } if index == last_index => {
                    let reg = self.compile_expr(expr)?;
                    self.emit(Instruction::Return { value: Some(reg) });
                    returned = true;
                }
                _ => self.compile_stmt(stmt)?,
            }
        }
        if !returned {
            self.emit(Instruction::Return { value: None });
        }
        Ok(())
    }

    fn compile_stmt(&mut self, stmt: &TypedStmt) -> CompileResult<()> {
        match stmt {
            TypedStmt::Block(block) => self.compile_typed_block(block),
            TypedStmt::VarDecl(decl) => {
                for declarator in &decl.declarators {
                    let reg = self.alloc_reg(declarator.span)?;
                    let ty = declarator.ty.clone();
                    if let Some(init) = &declarator.init {
                        let value = self.compile_expr(init)?;
                        self.emit_coercion(reg, value, &ty, declarator.span)?;
                    } else {
                        self.emit_default(reg, &ty);
                    }
                    self.define_local(&declarator.name, reg, ty);
                }
                Ok(())
            }
            TypedStmt::Function(_) => Ok(()),
            TypedStmt::Expr { expr, .. } => {
                let _ = self.compile_expr(expr)?;
                Ok(())
            }
            TypedStmt::If { .. } => {
                // Compile `if / else if / ... / else` iteratively so long chains stay off the
                // Rust call stack.
                let mut end_jumps = Vec::new();
                let mut cur = stmt;
                while let TypedStmt::If {
                    condition,
                    then_branch,
                    else_branch,
                    ..
                } = cur
                {
                    let cond = self.compile_expr(condition)?;
                    let false_jump =
                        self.emit_jump_placeholder(|target| Instruction::JumpIfFalse {
                            condition: cond,
                            target,
                        });
                    self.compile_stmt(then_branch)?;
                    if let Some(next) = else_branch.as_deref() {
                        let end_jump =
                            self.emit_jump_placeholder(|target| Instruction::Jump { target });
                        end_jumps.push(end_jump);
                        let else_pc = self.current_pc();
                        self.patch_jump(false_jump, else_pc);
                        if matches!(next, TypedStmt::If { .. }) {
                            cur = next;
                            continue;
                        }
                        self.compile_stmt(next)?;
                    } else {
                        let end_pc = self.current_pc();
                        self.patch_jump(false_jump, end_pc);
                    }
                    break;
                }
                let end_pc = self.current_pc();
                for end_jump in end_jumps {
                    self.patch_jump(end_jump, end_pc);
                }
                Ok(())
            }
            TypedStmt::For {
                init,
                condition,
                update,
                body,
                ..
            } => {
                self.push_scope();
                if let Some(init) = init {
                    self.compile_stmt(init)?;
                }
                let loop_start = self.current_pc();
                let condition_jump = if let Some(condition) = condition {
                    let cond = self.compile_expr(condition)?;
                    Some(
                        self.emit_jump_placeholder(|target| Instruction::JumpIfFalse {
                            condition: cond,
                            target,
                        }),
                    )
                } else {
                    None
                };
                self.loops.push(LoopContext {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                self.compile_stmt(body)?;
                let update_start = self.current_pc();
                let continue_patches = std::mem::take(
                    &mut self
                        .loops
                        .last_mut()
                        .expect("loop context pushed above")
                        .continue_patches,
                );
                for patch in continue_patches {
                    self.patch_jump(patch, update_start);
                }
                for expr in update {
                    let _ = self.compile_expr(expr)?;
                }
                self.emit(Instruction::LoopBackEdge { target: loop_start });
                let end_pc = self.current_pc();
                if let Some(jump) = condition_jump {
                    self.patch_jump(jump, end_pc);
                }
                let loop_ctx = self.loops.pop().expect("loop context exists");
                for patch in loop_ctx.break_patches {
                    self.patch_jump(patch, end_pc);
                }
                self.pop_scope();
                Ok(())
            }
            TypedStmt::ForEach {
                var_ty,
                var_name,
                iterable,
                body,
                ..
            } => {
                let source = self.compile_expr(iterable)?;
                let iter_reg = self.alloc_reg(span(stmt))?;
                self.emit(Instruction::IterInit {
                    dst: iter_reg,
                    src: source,
                });
                let loop_start = self.current_pc();
                let value_reg = self.alloc_reg(span(stmt))?;
                let iter_next = self.emit_jump_placeholder(|done_target| Instruction::IterNext {
                    dst: value_reg,
                    iter: iter_reg,
                    done_target,
                });
                // `IterNext` only uses `done_target`; record it as a manual patch.
                self.push_scope();
                let var_reg = self.alloc_reg(span(stmt))?;
                self.emit_coercion(var_reg, value_reg, var_ty, span(stmt))?;
                self.define_local(var_name, var_reg, var_ty.clone());
                self.loops.push(LoopContext {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                self.compile_stmt(body)?;
                let backedge_pc = self.current_pc();
                self.emit(Instruction::LoopBackEdge { target: loop_start });
                let end_pc = self.current_pc();
                self.patch_target(iter_next, end_pc);
                let loop_ctx = self.loops.pop().expect("loop context exists");
                for patch in loop_ctx.continue_patches {
                    self.patch_jump(patch, backedge_pc);
                }
                for patch in loop_ctx.break_patches {
                    self.patch_jump(patch, end_pc);
                }
                self.pop_scope();
                Ok(())
            }
            TypedStmt::While {
                condition, body, ..
            } => {
                let loop_start = self.current_pc();
                let cond = self.compile_expr(condition)?;
                let exit_jump = self.emit_jump_placeholder(|target| Instruction::JumpIfFalse {
                    condition: cond,
                    target,
                });
                self.loops.push(LoopContext {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                self.compile_stmt(body)?;
                let backedge_pc = self.current_pc();
                self.emit(Instruction::LoopBackEdge { target: loop_start });
                let end_pc = self.current_pc();
                self.patch_jump(exit_jump, end_pc);
                let loop_ctx = self.loops.pop().expect("loop context exists");
                for patch in loop_ctx.continue_patches {
                    self.patch_jump(patch, backedge_pc);
                }
                for patch in loop_ctx.break_patches {
                    self.patch_jump(patch, end_pc);
                }
                Ok(())
            }
            TypedStmt::DoWhile {
                body, condition, ..
            } => {
                let body_start = self.current_pc();
                self.loops.push(LoopContext {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                self.compile_stmt(body)?;
                let condition_start = self.current_pc();
                let cond = self.compile_expr(condition)?;
                let exit_jump = self.emit_jump_placeholder(|target| Instruction::JumpIfFalse {
                    condition: cond,
                    target,
                });
                self.emit(Instruction::LoopBackEdge { target: body_start });
                let end_pc = self.current_pc();
                self.patch_jump(exit_jump, end_pc);
                let loop_ctx = self.loops.pop().expect("loop context exists");
                for patch in loop_ctx.continue_patches {
                    self.patch_jump(patch, condition_start);
                }
                for patch in loop_ctx.break_patches {
                    self.patch_jump(patch, end_pc);
                }
                Ok(())
            }
            TypedStmt::Try {
                body,
                catches,
                finally,
                ..
            } => self.compile_try(body, catches, finally.as_ref()),
            TypedStmt::Return { value, span, .. } => {
                let reg = match value {
                    Some(value) => {
                        let value_reg = self.compile_expr(value)?;
                        if !self.is_main && !matches!(self.return_ty, PainlessType::Void) {
                            let target_ty = self.return_ty.clone();
                            let coerced = self.coerce_to_new(value_reg, &target_ty, *span)?;
                            Some(coerced)
                        } else {
                            Some(value_reg)
                        }
                    }
                    None => None,
                };
                self.emit(Instruction::Return { value: reg });
                Ok(())
            }
            TypedStmt::Break { span } => {
                let jump = self.emit_jump_placeholder(|target| Instruction::Jump { target });
                let Some(ctx) = self.loops.last_mut() else {
                    return Err(CompileError::from_span(
                        *span,
                        "break statement is not inside a loop",
                        "break",
                    ));
                };
                ctx.break_patches.push(jump);
                Ok(())
            }
            TypedStmt::Continue { span } => {
                let jump = self.emit_jump_placeholder(|target| Instruction::Jump { target });
                let Some(ctx) = self.loops.last_mut() else {
                    return Err(CompileError::from_span(
                        *span,
                        "continue statement is not inside a loop",
                        "continue",
                    ));
                };
                ctx.continue_patches.push(jump);
                Ok(())
            }
            TypedStmt::Throw { value, .. } => {
                let reg = self.compile_expr(value)?;
                self.emit(Instruction::Throw { value: reg });
                Ok(())
            }
            TypedStmt::Empty { .. } => Ok(()),
        }
    }

    fn compile_typed_block(&mut self, block: &TypedBlock) -> CompileResult<()> {
        self.push_scope();
        for stmt in &block.statements {
            self.compile_stmt(stmt)?;
        }
        self.pop_scope();
        Ok(())
    }

    fn compile_try(
        &mut self,
        body: &TypedBlock,
        catches: &[TypedCatchClause],
        finally: Option<&TypedBlock>,
    ) -> CompileResult<()> {
        let span = body.span;
        if catches.is_empty() && finally.is_none() {
            return self.compile_typed_block(body);
        }
        if catches.is_empty() && finally.is_some() {
            let exc_reg = self.alloc_reg(span)?;
            let handler = self.emit(Instruction::PushHandler {
                catch_target: NO_TARGET,
                finally_target: NO_TARGET,
                exception_reg: exc_reg,
            });
            self.compile_typed_block(body)?;
            self.emit(Instruction::PopHandler);
            let normal_jump = self.emit_jump_placeholder(|target| Instruction::Jump { target });
            let finally_error_pc = self.current_pc();
            self.patch_jump(handler, finally_error_pc);
            if let Some(finally) = finally {
                self.compile_typed_block(finally)?;
            }
            self.emit(Instruction::Rethrow { value: exc_reg });
            let end = self.current_pc();
            self.patch_jump(normal_jump, end);
            if let Some(finally) = finally {
                self.compile_typed_block(finally)?;
            }
            return Ok(());
        }
        if catches.is_empty() || finally.is_none() {
            // try / catch without finally.
            let exc_reg = self.alloc_reg(span)?;
            let handler = self.emit(Instruction::PushHandler {
                catch_target: NO_TARGET,
                finally_target: NO_TARGET,
                exception_reg: exc_reg,
            });
            self.compile_typed_block(body)?;
            self.emit(Instruction::PopHandler);
            let end_jump = self.emit_jump_placeholder(|target| Instruction::Jump { target });
            let catch_pc = self.current_pc();
            self.patch_jump(handler, catch_pc);
            self.compile_catches(catches, exc_reg)?;
            let end = self.current_pc();
            self.patch_jump(end_jump, end);
            return Ok(());
        }

        // try / catch / finally.
        let finally = finally.expect("checked above");
        let exc_reg = self.alloc_reg(span)?;
        let outer_handler = self.emit(Instruction::PushHandler {
            catch_target: NO_TARGET,
            finally_target: NO_TARGET,
            exception_reg: exc_reg,
        });
        let inner_exc_reg = self.alloc_reg(span)?;
        let inner_handler = self.emit(Instruction::PushHandler {
            catch_target: NO_TARGET,
            finally_target: NO_TARGET,
            exception_reg: inner_exc_reg,
        });
        self.compile_typed_block(body)?;
        self.emit(Instruction::PopHandler);
        self.emit(Instruction::PopHandler);
        let normal_jump = self.emit_jump_placeholder(|target| Instruction::Jump { target });
        let catch_pc = self.current_pc();
        self.patch_jump(inner_handler, catch_pc);
        self.compile_catches(catches, inner_exc_reg)?;
        self.emit(Instruction::PopHandler);
        let catch_done_jump = self.emit_jump_placeholder(|target| Instruction::Jump { target });
        let finally_error_pc = self.current_pc();
        self.patch_jump(outer_handler, finally_error_pc);
        self.compile_typed_block(finally)?;
        self.emit(Instruction::Rethrow { value: exc_reg });
        let finally_normal_pc = self.current_pc();
        self.patch_jump(normal_jump, finally_normal_pc);
        self.patch_jump(catch_done_jump, finally_normal_pc);
        self.compile_typed_block(finally)?;
        Ok(())
    }

    /// Runs the first clause that names the class of the exception or a class above it; an
    /// exception without a clause goes on to the next handler.
    fn compile_catches(&mut self, catches: &[TypedCatchClause], exc_reg: u16) -> CompileResult<()> {
        let mut done = Vec::new();
        for catch in catches {
            let mut matched = Vec::new();
            for class in &catch.exception_types {
                let cond = self.alloc_reg(catch.span)?;
                let type_name = self.intern_str(&class.name);
                self.emit(Instruction::InstanceOf {
                    dst: cond,
                    src: exc_reg,
                    type_name,
                });
                matched.push(
                    self.emit_jump_placeholder(|target| Instruction::JumpIfTrue {
                        condition: cond,
                        target,
                    }),
                );
            }
            let next = self.emit_jump_placeholder(|target| Instruction::Jump { target });
            let body = self.current_pc();
            for jump in matched {
                self.patch_jump(jump, body);
            }
            self.compile_catch_clause(catch, exc_reg)?;
            done.push(self.emit_jump_placeholder(|target| Instruction::Jump { target }));
            let after = self.current_pc();
            self.patch_jump(next, after);
        }
        self.emit(Instruction::Rethrow { value: exc_reg });
        let end = self.current_pc();
        for jump in done {
            self.patch_jump(jump, end);
        }
        Ok(())
    }

    fn compile_catch_clause(
        &mut self,
        catch: &TypedCatchClause,
        exc_reg: u16,
    ) -> CompileResult<()> {
        self.push_scope();
        let var_reg = self.alloc_reg(catch.span)?;
        self.emit_coercion(var_reg, exc_reg, &catch.ty, catch.span)?;
        self.define_local(&catch.name, var_reg, catch.ty.clone());
        let mut block = catch.body.clone();
        let _ = &mut block;
        self.push_scope();
        for stmt in &catch.body.statements {
            self.compile_stmt(stmt)?;
        }
        self.pop_scope();
        self.pop_scope();
        Ok(())
    }

    // ------------------------------------------------------------------
    // Coercion / default helpers
    // ------------------------------------------------------------------

    fn coerce_kind(ty: &PainlessType) -> CoerceKind {
        match ty {
            PainlessType::Int | PainlessType::Byte | PainlessType::Short => CoerceKind::I32,
            PainlessType::Char => CoerceKind::Char,
            PainlessType::Long => CoerceKind::I64,
            PainlessType::Float => CoerceKind::F32,
            PainlessType::Double => CoerceKind::F64,
            PainlessType::Boolean => CoerceKind::Bool,
            PainlessType::Def => CoerceKind::Def,
            PainlessType::Null
            | PainlessType::Void
            | PainlessType::String
            | PainlessType::Array
            | PainlessType::Object(_)
            | PainlessType::Function => CoerceKind::Identity,
        }
    }

    fn emit_default(&mut self, dst: u16, ty: &PainlessType) {
        match ty {
            PainlessType::Int | PainlessType::Byte | PainlessType::Short | PainlessType::Char => {
                self.emit(Instruction::LoadI32 { dst, value: 0 });
            }
            PainlessType::Long => {
                self.emit(Instruction::LoadI64 { dst, value: 0 });
            }
            PainlessType::Float => {
                self.emit(Instruction::LoadF32 { dst, value: 0.0 });
            }
            PainlessType::Double => {
                self.emit(Instruction::LoadF64 { dst, value: 0.0 });
            }
            PainlessType::Boolean => {
                self.emit(Instruction::LoadBool { dst, value: false });
            }
            _ => {
                self.emit(Instruction::LoadNull { dst });
            }
        }
    }

    fn emit_coercion(
        &mut self,
        dst: u16,
        src: u16,
        target_ty: &PainlessType,
        span: Span,
    ) -> CompileResult<()> {
        let kind = Self::coerce_kind(target_ty);
        if kind == CoerceKind::Identity {
            self.emit(Instruction::Move { dst, src });
        } else {
            if dst == u16::MAX {
                return Err(CompileError::from_span(
                    span,
                    "invalid destination register",
                    "<register>",
                ));
            }
            self.emit(Instruction::Coerce { dst, src, kind });
        }
        Ok(())
    }

    fn coerce_to_new(
        &mut self,
        src: u16,
        target_ty: &PainlessType,
        span: Span,
    ) -> CompileResult<u16> {
        let dst = self.alloc_reg(span)?;
        self.emit_coercion(dst, src, target_ty, span)?;
        Ok(dst)
    }

    // ------------------------------------------------------------------
    // Expression compilation
    // ------------------------------------------------------------------

    fn compile_expr(&mut self, expr: &TypedExpr) -> CompileResult<u16> {
        let previous = self.cur_pos;
        self.cur_pos = expr_error_offset(expr);
        let result = self.compile_expr_inner(expr);
        self.cur_pos = previous;
        result
    }

    fn compile_expr_inner(&mut self, expr: &TypedExpr) -> CompileResult<u16> {
        match &expr.kind {
            TypedExprKind::Literal(literal) => self.compile_literal(literal, expr.span),
            TypedExprKind::Ident { name } => self.compile_ident(name, expr.span),
            TypedExprKind::This => Err(CompileError::from_span(
                expr.span,
                "'this' is only supported as a helper-call receiver",
                "this",
            )),
            TypedExprKind::Super => Err(CompileError::from_span(
                expr.span,
                "super is not allowed in Painless scripts",
                "super",
            )),
            TypedExprKind::ListLiteral { elements } => {
                let dst = self.alloc_reg(expr.span)?;
                self.emit(Instruction::NewList { dst });
                for element in elements {
                    let value = self.compile_expr(element)?;
                    self.emit(Instruction::ListPush { list: dst, value });
                }
                Ok(dst)
            }
            TypedExprKind::MapLiteral { entries } => {
                let dst = self.alloc_reg(expr.span)?;
                self.emit(Instruction::NewMap { dst });
                for entry in entries {
                    let key = self.compile_expr(&entry.key)?;
                    let value = self.compile_expr(&entry.value)?;
                    self.emit(Instruction::MapPut {
                        map: dst,
                        key,
                        value,
                    });
                }
                Ok(dst)
            }
            TypedExprKind::Unary { op, operand } => self.compile_unary(*op, operand, expr),
            TypedExprKind::Postfix { op, operand } => self.compile_postfix(*op, operand, expr),
            TypedExprKind::Binary { op, left, right } => {
                if matches!(op, BinaryOp::And | BinaryOp::Or) {
                    return self.compile_binary(*op, left, right, &expr.ty, expr.span);
                }
                // Walk left-leaning non-short-circuit binary chains iteratively.
                let mut steps: Vec<(BinaryOp, &TypedExpr, &TypedExpr, &PainlessType, Span)> =
                    Vec::new();
                let mut cur = expr;
                while let TypedExprKind::Binary { op, left, right } = &cur.kind {
                    if matches!(op, BinaryOp::And | BinaryOp::Or) {
                        break;
                    }
                    steps.push((*op, left.as_ref(), right.as_ref(), &cur.ty, cur.span));
                    cur = left.as_ref();
                }
                let mut lhs_reg = self.compile_expr(cur)?;
                while let Some((op, left, right, result_ty, span)) = steps.pop() {
                    let prev_pos = self.cur_pos;
                    self.cur_pos = u32::try_from(span.position).unwrap_or(u32::MAX);
                    let rhs_reg = self.compile_expr(right)?;
                    let res = self.compile_binary_regs(
                        op, &left.ty, lhs_reg, &right.ty, rhs_reg, result_ty, span,
                    );
                    self.cur_pos = prev_pos;
                    lhs_reg = res?;
                }
                Ok(lhs_reg)
            }
            TypedExprKind::Assignment { op, target, value } => {
                self.compile_assignment(*op, target, value, &expr.ty, expr.span)
            }
            TypedExprKind::Ternary { .. } => {
                let mut end_jumps: Vec<(u32, u16, &PainlessType, Span)> = Vec::new();
                let mut cur = expr;
                let mut out_dst: Option<u16> = None;
                while let TypedExprKind::Ternary {
                    condition,
                    then_expr,
                    else_expr,
                } = &cur.kind
                {
                    let cond = self.compile_expr(condition)?;
                    let else_jump = self.emit_jump_placeholder(|target| Instruction::JumpIfFalse {
                        condition: cond,
                        target,
                    });
                    let dst = match out_dst {
                        Some(d) => d,
                        None => {
                            let d = self.alloc_reg(cur.span)?;
                            out_dst = Some(d);
                            d
                        }
                    };
                    let then_reg = self.compile_expr(then_expr)?;
                    self.emit_coercion(dst, then_reg, &cur.ty, cur.span)?;
                    let end_jump =
                        self.emit_jump_placeholder(|target| Instruction::Jump { target });
                    end_jumps.push((end_jump, dst, &cur.ty, cur.span));
                    let else_pc = self.current_pc();
                    self.patch_jump(else_jump, else_pc);
                    cur = else_expr.as_ref();
                }
                let tail_reg = self.compile_expr(cur)?;
                let dst = out_dst.expect("non-empty ternary chain");
                let (_, _, last_ty, last_span) = end_jumps.last().expect("non-empty");
                self.emit_coercion(dst, tail_reg, last_ty, *last_span)?;
                let end_pc = self.current_pc();
                for (end_jump, _, _, _) in end_jumps.into_iter().rev() {
                    self.patch_jump(end_jump, end_pc);
                }
                Ok(dst)
            }
            TypedExprKind::Elvis { left, right } => {
                let left_reg = self.compile_expr(left)?;
                let dst = self.alloc_reg(expr.span)?;
                let else_jump = self.emit_jump_placeholder(|target| Instruction::JumpIfNull {
                    src: left_reg,
                    target,
                });
                self.emit_coercion(dst, left_reg, &expr.ty, expr.span)?;
                let end_jump = self.emit_jump_placeholder(|target| Instruction::Jump { target });
                let else_pc = self.current_pc();
                self.patch_jump(else_jump, else_pc);
                let right_reg = self.compile_expr(right)?;
                self.emit_coercion(dst, right_reg, &expr.ty, expr.span)?;
                let end_pc = self.current_pc();
                self.patch_jump(end_jump, end_pc);
                Ok(dst)
            }
            TypedExprKind::Cast {
                target_type,
                expr: inner,
                ..
            } => {
                let value = self.compile_expr(inner)?;
                self.coerce_to_new(value, target_type, expr.span)
            }
            TypedExprKind::InstanceOf {
                expr: inner,
                target_type,
                ..
            } => {
                let src = self.compile_expr(inner)?;
                let dst = self.alloc_reg(expr.span)?;
                let type_name = self.intern_str(target_type.name());
                self.emit(Instruction::InstanceOf {
                    dst,
                    src,
                    type_name,
                });
                Ok(dst)
            }
            TypedExprKind::Call { .. }
            | TypedExprKind::Member { .. }
            | TypedExprKind::Index { .. } => self.compile_postfix_chain(expr),
            TypedExprKind::MethodRef { receiver, method } => {
                self.compile_method_ref(receiver, method, expr.span)
            }
            TypedExprKind::Lambda {
                parameters,
                body,
                captures,
            } => self.compile_lambda(parameters, body, captures, expr.span),
            TypedExprKind::NewObject {
                type_ref,
                arguments,
            } => {
                let dst = self.alloc_reg(expr.span)?;
                let mut args = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    args.push(self.compile_expr(argument)?);
                }
                let type_name = self.intern_str(&type_ref.name);
                self.emit(Instruction::NewObject {
                    dst,
                    type_name,
                    args,
                });
                Ok(dst)
            }
            TypedExprKind::NewArray {
                size,
                initializer,
                element_ty,
                ..
            } => {
                if let Some(initializer) = initializer {
                    let dst = self.alloc_reg(expr.span)?;
                    self.emit(Instruction::NewList { dst });
                    for element in initializer {
                        let value = self.compile_expr(element)?;
                        self.emit(Instruction::ListPush { list: dst, value });
                    }
                    Ok(dst)
                } else {
                    let dst = self.alloc_reg(expr.span)?;
                    if let Some(size) = size {
                        let size_reg = self.compile_expr(size)?;
                        self.emit(Instruction::NewArray {
                            dst,
                            size: size_reg,
                            fill: DefValue::array_default(element_ty),
                        });
                    } else {
                        self.emit(Instruction::NewList { dst });
                    }
                    Ok(dst)
                }
            }
        }
    }

    fn compile_literal(&mut self, literal: &Literal, span: Span) -> CompileResult<u16> {
        let dst = self.alloc_reg(span)?;
        match literal {
            Literal::Int(value) => {
                self.emit(Instruction::LoadI32 {
                    dst,
                    value: *value as i32,
                });
            }
            Literal::Long(value) => {
                self.emit(Instruction::LoadI64 { dst, value: *value });
            }
            Literal::Float(value) => {
                self.emit(Instruction::LoadF32 {
                    dst,
                    value: *value as f32,
                });
            }
            Literal::Double(value) => {
                self.emit(Instruction::LoadF64 { dst, value: *value });
            }
            Literal::Bool(value) => {
                self.emit(Instruction::LoadBool { dst, value: *value });
            }
            Literal::Null => {
                self.emit(Instruction::LoadNull { dst });
            }
            Literal::String(value) => {
                let constant = self.intern_str(value);
                self.emit(Instruction::LoadStr { dst, constant });
            }
            Literal::Regex(regex) => {
                let constant = self
                    .pool
                    .add_pattern(regex.pattern.clone(), parse_regex_flags(&regex.flags));
                self.emit(Instruction::LoadPattern { dst, constant });
            }
        }
        Ok(dst)
    }

    fn compile_ident(&mut self, name: &str, span: Span) -> CompileResult<u16> {
        if let Some(binding) = self.lookup_local(name) {
            let dst = self.alloc_reg(span)?;
            self.emit(Instruction::Move {
                dst,
                src: binding.reg,
            });
            return Ok(dst);
        }
        let global = match name {
            "params" => Some(Global::Params),
            "doc" => Some(Global::Doc),
            "_score" => Some(Global::Score),
            "ctx" => Some(Global::Ctx),
            "state" => Some(Global::State),
            _ => None,
        };
        if let Some(global) = global {
            let dst = self.alloc_reg(span)?;
            self.emit(Instruction::LoadGlobal { dst, global });
            return Ok(dst);
        }
        if allowlist::is_class_allowed(name) {
            return Err(CompileError::from_span(
                span,
                format!("class '{name}' cannot be used as a value"),
                name,
            ));
        }
        Err(CompileError::from_span(
            span,
            format!("unknown variable '{name}'"),
            name,
        ))
    }

    fn compile_postfix_chain(&mut self, expr: &TypedExpr) -> CompileResult<u16> {
        enum PostfixStep<'a> {
            Call {
                expr: &'a TypedExpr,
                resolved: &'a crate::ir::ResolvedMethod,
                arguments: &'a [TypedExpr],
                member_null_safe: bool,
                null_safe: bool,
            },
            Member {
                expr: &'a TypedExpr,
                object_ty: &'a PainlessType,
                property: &'a str,
                null_safe: bool,
            },
            Index {
                expr: &'a TypedExpr,
                index: &'a TypedExpr,
                null_safe: bool,
            },
        }
        let mut steps: Vec<PostfixStep<'_>> = Vec::new();
        let mut cur = expr;
        loop {
            match &cur.kind {
                TypedExprKind::Call {
                    callee,
                    arguments,
                    resolved: Some(resolved),
                    null_safe,
                } if !resolved.is_static => {
                    if let TypedExprKind::Member {
                        object,
                        null_safe: member_null_safe,
                        ..
                    } = &callee.kind
                    {
                        steps.push(PostfixStep::Call {
                            expr: cur,
                            resolved,
                            arguments: arguments.as_slice(),
                            member_null_safe: *member_null_safe,
                            null_safe: *null_safe,
                        });
                        cur = object.as_ref();
                    } else {
                        break;
                    }
                }
                TypedExprKind::Member {
                    object,
                    property,
                    null_safe,
                } if !(matches!(&object.kind, TypedExprKind::Ident { name } if self.lookup_local(name).is_none() && allowlist::static_field_owner(name, property).is_some())) =>
                {
                    steps.push(PostfixStep::Member {
                        expr: cur,
                        object_ty: &object.ty,
                        property: property.as_str(),
                        null_safe: *null_safe,
                    });
                    cur = object.as_ref();
                }
                TypedExprKind::Index {
                    object,
                    index,
                    null_safe,
                } => {
                    steps.push(PostfixStep::Index {
                        expr: cur,
                        index: index.as_ref(),
                        null_safe: *null_safe,
                    });
                    cur = object.as_ref();
                }
                _ => break,
            }
        }
        if steps.is_empty() {
            return match &cur.kind {
                TypedExprKind::Call {
                    callee,
                    arguments,
                    resolved,
                    null_safe,
                } => self.compile_call(callee, arguments, resolved.as_ref(), *null_safe, cur),
                TypedExprKind::Member {
                    object,
                    property,
                    null_safe,
                } => self.compile_member(object, property, *null_safe, cur),
                TypedExprKind::Index {
                    object,
                    index,
                    null_safe,
                } => self.compile_index(object, index, *null_safe, cur),
                _ => unreachable!(),
            };
        }
        let mut receiver = self.compile_expr(cur)?;
        while let Some(step) = steps.pop() {
            let prev_pos = self.cur_pos;
            let res = match step {
                PostfixStep::Call {
                    expr: step_expr,
                    resolved,
                    arguments,
                    member_null_safe,
                    null_safe,
                } => {
                    self.cur_pos = expr_error_offset(step_expr);
                    self.compile_instance_call_on(
                        receiver,
                        resolved,
                        arguments,
                        null_safe || member_null_safe,
                        step_expr,
                    )
                }
                PostfixStep::Member {
                    expr: step_expr,
                    object_ty,
                    property,
                    null_safe,
                } => {
                    self.cur_pos = expr_error_offset(step_expr);
                    self.compile_member_on(receiver, object_ty, property, null_safe, step_expr)
                }
                PostfixStep::Index {
                    expr: step_expr,
                    index,
                    null_safe,
                } => {
                    self.cur_pos = expr_error_offset(step_expr);
                    self.compile_index_on(receiver, index, null_safe, step_expr)
                }
            };
            self.cur_pos = prev_pos;
            receiver = res?;
        }
        Ok(receiver)
    }

    fn compile_instance_call_on(
        &mut self,
        receiver: u16,
        resolved: &crate::ir::ResolvedMethod,
        arguments: &[TypedExpr],
        null_safe: bool,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        let site = CallSite {
            owner: resolved.owner.clone(),
            method: resolved.name.clone(),
            arity: resolved.arity,
            return_type: resolved.return_type.clone(),
            is_static: false,
        };
        let call = self.pool.add_call(site);
        let dst = self.alloc_reg(expr.span)?;
        if null_safe {
            self.emit(Instruction::LoadNull { dst });
            let skip = self.emit_jump_placeholder(|target| Instruction::JumpIfNull {
                src: receiver,
                target,
            });
            let mut args = Vec::with_capacity(arguments.len());
            for argument in arguments {
                args.push(self.compile_expr(argument)?);
            }
            self.emit(Instruction::CallMethod {
                dst,
                call,
                receiver,
                args,
            });
            let end = self.current_pc();
            self.patch_jump(skip, end);
            return Ok(dst);
        }
        let mut args = Vec::with_capacity(arguments.len());
        for argument in arguments {
            args.push(self.compile_expr(argument)?);
        }
        self.emit(Instruction::CallMethod {
            dst,
            call,
            receiver,
            args,
        });
        Ok(dst)
    }

    fn compile_member(
        &mut self,
        object: &TypedExpr,
        property: &str,
        null_safe: bool,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        // Static class field (e.g. Math.PI, Integer.MAX_VALUE, Boolean.TRUE).
        if let TypedExprKind::Ident { name } = &object.kind
            && self.lookup_local(name).is_none()
            && let Some(owner) = allowlist::static_field_owner(name, property)
        {
            let dst = self.alloc_reg(expr.span)?;
            let owner = self.intern_str(owner);
            let field = self.intern_str(property);
            self.emit(Instruction::LoadStaticField { dst, owner, field });
            return Ok(dst);
        }
        let object_reg = self.compile_expr(object)?;
        self.compile_member_on(object_reg, &object.ty, property, null_safe, expr)
    }

    fn compile_member_on(
        &mut self,
        object_reg: u16,
        object_ty: &PainlessType,
        property: &str,
        null_safe: bool,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        if matches!(object_ty, PainlessType::Array) && property == "length" {
            if null_safe {
                let dst = self.alloc_reg(expr.span)?;
                self.emit(Instruction::LoadNull { dst });
                let skip = self.emit_jump_placeholder(|target| Instruction::JumpIfNull {
                    src: object_reg,
                    target,
                });
                self.emit(Instruction::ArrayLength {
                    dst,
                    array: object_reg,
                });
                let end = self.current_pc();
                self.patch_jump(skip, end);
                return Ok(dst);
            }
            let dst = self.alloc_reg(expr.span)?;
            self.emit(Instruction::ArrayLength {
                dst,
                array: object_reg,
            });
            return Ok(dst);
        }
        let name = self.intern_str(property);
        if null_safe {
            let dst = self.alloc_reg(expr.span)?;
            self.emit(Instruction::LoadNull { dst });
            let skip = self.emit_jump_placeholder(|target| Instruction::JumpIfNull {
                src: object_reg,
                target,
            });
            self.emit(Instruction::GetMember {
                dst,
                object: object_reg,
                name,
            });
            let end = self.current_pc();
            self.patch_jump(skip, end);
            Ok(dst)
        } else {
            let dst = self.alloc_reg(expr.span)?;
            self.emit(Instruction::GetMember {
                dst,
                object: object_reg,
                name,
            });
            Ok(dst)
        }
    }

    fn compile_index(
        &mut self,
        object: &TypedExpr,
        index: &TypedExpr,
        null_safe: bool,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        let object_reg = self.compile_expr(object)?;
        self.compile_index_on(object_reg, index, null_safe, expr)
    }

    fn compile_index_on(
        &mut self,
        object_reg: u16,
        index: &TypedExpr,
        null_safe: bool,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        if null_safe {
            let dst = self.alloc_reg(expr.span)?;
            self.emit(Instruction::LoadNull { dst });
            let skip = self.emit_jump_placeholder(|target| Instruction::JumpIfNull {
                src: object_reg,
                target,
            });
            let index_reg = self.compile_expr(index)?;
            self.emit(Instruction::GetIndex {
                dst,
                object: object_reg,
                index: index_reg,
            });
            let end = self.current_pc();
            self.patch_jump(skip, end);
            Ok(dst)
        } else {
            let index_reg = self.compile_expr(index)?;
            let dst = self.alloc_reg(expr.span)?;
            self.emit(Instruction::GetIndex {
                dst,
                object: object_reg,
                index: index_reg,
            });
            Ok(dst)
        }
    }

    fn compile_unary(
        &mut self,
        op: UnaryOp,
        operand: &TypedExpr,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        match op {
            UnaryOp::PreIncrement | UnaryOp::PreDecrement => {
                let delta = if op == UnaryOp::PreIncrement {
                    1.0
                } else {
                    -1.0
                };
                self.compile_inc_dec(operand, &expr.ty, delta, true, expr.span)
            }
            UnaryOp::Not => {
                let src = self.compile_expr(operand)?;
                let dst = self.alloc_reg(expr.span)?;
                self.emit(Instruction::NotBool { dst, src });
                Ok(dst)
            }
            UnaryOp::BitNot => {
                let src = self.compile_expr(operand)?;
                let dst = self.alloc_reg(expr.span)?;
                if matches!(expr.ty, PainlessType::Def) {
                    self.emit(Instruction::UnaryDynamic {
                        dst,
                        op: NumericUnaryOp::BitNot,
                        src,
                    });
                } else {
                    let kind = numeric_kind(&expr.ty).unwrap_or(NumericKind::I32);
                    self.emit(Instruction::UnaryTyped {
                        dst,
                        op: NumericUnaryOp::BitNot,
                        kind,
                        src,
                    });
                }
                Ok(dst)
            }
            UnaryOp::Neg | UnaryOp::Pos => {
                let src = self.compile_expr(operand)?;
                let dst = self.alloc_reg(expr.span)?;
                if op == UnaryOp::Pos {
                    self.emit(Instruction::Move { dst, src });
                    return Ok(dst);
                }
                if matches!(expr.ty, PainlessType::Def) {
                    self.emit(Instruction::UnaryDynamic {
                        dst,
                        op: NumericUnaryOp::Neg,
                        src,
                    });
                } else {
                    let kind = numeric_kind(&expr.ty).unwrap_or(NumericKind::I32);
                    self.emit(Instruction::UnaryTyped {
                        dst,
                        op: NumericUnaryOp::Neg,
                        kind,
                        src,
                    });
                }
                Ok(dst)
            }
        }
    }

    fn compile_postfix(
        &mut self,
        op: PostfixOp,
        operand: &TypedExpr,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        let delta = match op {
            PostfixOp::Increment => 1.0,
            PostfixOp::Decrement => -1.0,
        };
        self.compile_inc_dec(operand, &expr.ty, delta, false, expr.span)
    }

    fn compile_inc_dec(
        &mut self,
        target: &TypedExpr,
        target_ty: &PainlessType,
        delta: f64,
        prefix: bool,
        span: Span,
    ) -> CompileResult<u16> {
        let lvalue = self.compile_lvalue(target)?;
        let old = self.lvalue_get(&lvalue, span)?;
        let one = self.load_step_constant(target_ty, delta, span)?;
        let new_reg = self.alloc_reg(span)?;
        if delta >= 0.0 {
            if matches!(target_ty, PainlessType::Def) {
                self.emit(Instruction::BinaryDynamic {
                    dst: new_reg,
                    op: DynamicBinaryOp::Add,
                    lhs: old,
                    rhs: one,
                });
            } else {
                let kind = numeric_kind(target_ty).unwrap_or(NumericKind::I32);
                self.emit(Instruction::BinaryTyped {
                    dst: new_reg,
                    op: NumericBinaryOp::Add,
                    kind,
                    lhs: old,
                    rhs: one,
                });
            }
        } else if matches!(target_ty, PainlessType::Def) {
            self.emit(Instruction::BinaryDynamic {
                dst: new_reg,
                op: DynamicBinaryOp::Sub,
                lhs: old,
                rhs: one,
            });
        } else {
            let kind = numeric_kind(target_ty).unwrap_or(NumericKind::I32);
            self.emit(Instruction::BinaryTyped {
                dst: new_reg,
                op: NumericBinaryOp::Sub,
                kind,
                lhs: old,
                rhs: one,
            });
        }
        let stored = self.coerce_to_new(new_reg, target_ty, span)?;
        self.lvalue_store(&lvalue, stored, span)?;
        Ok(if prefix { stored } else { old })
    }

    fn load_step_constant(
        &mut self,
        target_ty: &PainlessType,
        delta: f64,
        span: Span,
    ) -> CompileResult<u16> {
        let reg = self.alloc_reg(span)?;
        match target_ty {
            PainlessType::Def => {
                self.emit(Instruction::LoadI32 {
                    dst: reg,
                    value: delta as i32,
                });
            }
            PainlessType::Long => {
                self.emit(Instruction::LoadI64 {
                    dst: reg,
                    value: delta as i64,
                });
            }
            PainlessType::Float => {
                self.emit(Instruction::LoadF32 {
                    dst: reg,
                    value: delta as f32,
                });
            }
            PainlessType::Double => {
                self.emit(Instruction::LoadF64 {
                    dst: reg,
                    value: delta,
                });
            }
            _ => {
                self.emit(Instruction::LoadI32 {
                    dst: reg,
                    value: delta as i32,
                });
            }
        }
        Ok(reg)
    }

    fn compile_binary(
        &mut self,
        op: BinaryOp,
        left: &TypedExpr,
        right: &TypedExpr,
        result_ty: &PainlessType,
        span: Span,
    ) -> CompileResult<u16> {
        match op {
            BinaryOp::And | BinaryOp::Or => {
                let dst = self.alloc_reg(span)?;
                let left_reg = self.compile_expr(left)?;
                if op == BinaryOp::And {
                    let false_jump =
                        self.emit_jump_placeholder(|target| Instruction::JumpIfFalse {
                            condition: left_reg,
                            target,
                        });
                    let right_reg = self.compile_expr(right)?;
                    self.emit_coercion(dst, right_reg, &PainlessType::Boolean, span)?;
                    let end_jump =
                        self.emit_jump_placeholder(|target| Instruction::Jump { target });
                    let false_pc = self.current_pc();
                    self.patch_jump(false_jump, false_pc);
                    self.emit(Instruction::LoadBool { dst, value: false });
                    let end_pc = self.current_pc();
                    self.patch_jump(end_jump, end_pc);
                } else {
                    let true_jump = self.emit_jump_placeholder(|target| Instruction::JumpIfTrue {
                        condition: left_reg,
                        target,
                    });
                    let right_reg = self.compile_expr(right)?;
                    self.emit_coercion(dst, right_reg, &PainlessType::Boolean, span)?;
                    let end_jump =
                        self.emit_jump_placeholder(|target| Instruction::Jump { target });
                    let true_pc = self.current_pc();
                    self.patch_jump(true_jump, true_pc);
                    self.emit(Instruction::LoadBool { dst, value: true });
                    let end_pc = self.current_pc();
                    self.patch_jump(end_jump, end_pc);
                }
                Ok(dst)
            }
            _ => {
                let lhs = self.compile_expr(left)?;
                let rhs = self.compile_expr(right)?;
                self.compile_binary_regs(op, &left.ty, lhs, &right.ty, rhs, result_ty, span)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_binary_regs(
        &mut self,
        op: BinaryOp,
        left_ty: &PainlessType,
        lhs: u16,
        right_ty: &PainlessType,
        rhs: u16,
        result_ty: &PainlessType,
        span: Span,
    ) -> CompileResult<u16> {
        match op {
            BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::RefEq
            | BinaryOp::RefNotEq
            | BinaryOp::Match
            | BinaryOp::FullMatch
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let dst = self.alloc_reg(span)?;
                let compare_op = match op {
                    BinaryOp::Eq => CompareOp::Eq,
                    BinaryOp::NotEq => CompareOp::NotEq,
                    BinaryOp::RefEq => CompareOp::RefEq,
                    BinaryOp::RefNotEq => CompareOp::RefNotEq,
                    BinaryOp::Match => CompareOp::Match,
                    BinaryOp::FullMatch => CompareOp::FullMatch,
                    BinaryOp::Lt => CompareOp::Lt,
                    BinaryOp::Le => CompareOp::Le,
                    BinaryOp::Gt => CompareOp::Gt,
                    BinaryOp::Ge => CompareOp::Ge,
                    _ => unreachable!(),
                };
                self.emit(Instruction::Compare {
                    dst,
                    op: compare_op,
                    lhs,
                    rhs,
                });
                Ok(dst)
            }
            BinaryOp::Add
                if matches!(left_ty, PainlessType::String)
                    || matches!(right_ty, PainlessType::String) =>
            {
                let dst = self.alloc_reg(span)?;
                self.emit(Instruction::Concat { dst, lhs, rhs });
                Ok(dst)
            }
            _ => {
                let dst = self.alloc_reg(span)?;
                self.emit_binary_op(op, left_ty, lhs, right_ty, rhs, result_ty, dst, span)?;
                Ok(dst)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_binary_op(
        &mut self,
        op: BinaryOp,
        lhs_ty: &PainlessType,
        lhs: u16,
        rhs_ty: &PainlessType,
        rhs: u16,
        result_ty: &PainlessType,
        dst: u16,
        span: Span,
    ) -> CompileResult<()> {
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
        let lhs_prim = lhs_ty.is_numeric() && !matches!(lhs_ty, PainlessType::Def);
        let rhs_prim = rhs_ty.is_numeric() && !matches!(rhs_ty, PainlessType::Def);
        let result_prim = numeric_kind(result_ty).is_some();
        let bool_bitwise = matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor)
            && matches!(lhs_ty, PainlessType::Boolean)
            && matches!(rhs_ty, PainlessType::Boolean);

        if bool_bitwise {
            let dyn_op = match op {
                BinaryOp::BitAnd => DynamicBinaryOp::BitAnd,
                BinaryOp::BitOr => DynamicBinaryOp::BitOr,
                BinaryOp::BitXor => DynamicBinaryOp::BitXor,
                _ => unreachable!(),
            };
            self.emit(Instruction::BinaryDynamic {
                dst,
                op: dyn_op,
                lhs,
                rhs,
            });
            return Ok(());
        }

        if (numeric_ok && lhs_prim && rhs_prim && result_prim)
            || (bit_shift_ok && lhs_prim && rhs_prim && result_prim)
        {
            let kind = numeric_kind(result_ty).unwrap_or(NumericKind::I32);
            let numeric_op = match op {
                BinaryOp::Add => NumericBinaryOp::Add,
                BinaryOp::Sub => NumericBinaryOp::Sub,
                BinaryOp::Mul => NumericBinaryOp::Mul,
                BinaryOp::Div => NumericBinaryOp::Div,
                BinaryOp::Mod => NumericBinaryOp::Mod,
                BinaryOp::BitAnd => NumericBinaryOp::BitAnd,
                BinaryOp::BitOr => NumericBinaryOp::BitOr,
                BinaryOp::BitXor => NumericBinaryOp::BitXor,
                BinaryOp::Shl => NumericBinaryOp::Shl,
                BinaryOp::Shr => NumericBinaryOp::Shr,
                BinaryOp::UShr => NumericBinaryOp::UShr,
                _ => {
                    return Err(CompileError::from_span(
                        span,
                        format!("unsupported binary operator {op:?}"),
                        "operator",
                    ));
                }
            };
            self.emit(Instruction::BinaryTyped {
                dst,
                op: numeric_op,
                kind,
                lhs,
                rhs,
            });
            return Ok(());
        }

        let dyn_op = match op {
            BinaryOp::Add => DynamicBinaryOp::Add,
            BinaryOp::Sub => DynamicBinaryOp::Sub,
            BinaryOp::Mul => DynamicBinaryOp::Mul,
            BinaryOp::Div => DynamicBinaryOp::Div,
            BinaryOp::Mod => DynamicBinaryOp::Mod,
            BinaryOp::BitAnd => DynamicBinaryOp::BitAnd,
            BinaryOp::BitOr => DynamicBinaryOp::BitOr,
            BinaryOp::BitXor => DynamicBinaryOp::BitXor,
            BinaryOp::Shl => DynamicBinaryOp::Shl,
            BinaryOp::Shr => DynamicBinaryOp::Shr,
            BinaryOp::UShr => DynamicBinaryOp::UShr,
            _ => {
                return Err(CompileError::from_span(
                    span,
                    format!("unsupported binary operator {op:?}"),
                    "operator",
                ));
            }
        };
        self.emit(Instruction::BinaryDynamic {
            dst,
            op: dyn_op,
            lhs,
            rhs,
        });
        Ok(())
    }

    fn compile_lvalue(&mut self, target: &TypedExpr) -> CompileResult<LValue> {
        match &target.kind {
            TypedExprKind::Ident { name } => {
                let Some(binding) = self.lookup_local(name) else {
                    return Err(CompileError::from_span(
                        target.span,
                        format!("cannot assign to non-variable '{name}'"),
                        name,
                    ));
                };
                Ok(LValue::Local {
                    reg: binding.reg,
                    ty: binding.ty,
                })
            }
            TypedExprKind::Member {
                object, property, ..
            } => {
                let object_reg = self.compile_expr(object)?;
                let name = self.intern_str(property);
                Ok(LValue::Member {
                    object: object_reg,
                    name,
                    ty: target.ty.clone(),
                })
            }
            TypedExprKind::Index { object, index, .. } => {
                let object_reg = self.compile_expr(object)?;
                let index_reg = self.compile_expr(index)?;
                Ok(LValue::Index {
                    object: object_reg,
                    index: index_reg,
                    ty: target.ty.clone(),
                })
            }
            _ => Err(CompileError::from_span(
                target.span,
                "invalid assignment target",
                "assignment target",
            )),
        }
    }

    fn lvalue_get(&mut self, lvalue: &LValue, span: Span) -> CompileResult<u16> {
        let dst = self.alloc_reg(span)?;
        match lvalue {
            LValue::Local { reg, .. } => {
                self.emit(Instruction::Move { dst, src: *reg });
            }
            LValue::Member { object, name, .. } => {
                self.emit(Instruction::GetMember {
                    dst,
                    object: *object,
                    name: *name,
                });
            }
            LValue::Index { object, index, .. } => {
                self.emit(Instruction::GetIndex {
                    dst,
                    object: *object,
                    index: *index,
                });
            }
        }
        Ok(dst)
    }

    fn lvalue_store(&mut self, lvalue: &LValue, value: u16, span: Span) -> CompileResult<()> {
        let stored = self.coerce_to_new(value, &lvalue_type(lvalue), span)?;
        match lvalue {
            LValue::Local { reg, .. } => {
                self.emit(Instruction::Move {
                    dst: *reg,
                    src: stored,
                });
            }
            LValue::Member { object, name, .. } => {
                self.emit(Instruction::SetMember {
                    object: *object,
                    name: *name,
                    value: stored,
                });
            }
            LValue::Index { object, index, .. } => {
                self.emit(Instruction::SetIndex {
                    object: *object,
                    index: *index,
                    value: stored,
                });
            }
        }
        Ok(())
    }

    fn compile_assignment(
        &mut self,
        op: AssignOp,
        target: &TypedExpr,
        value: &TypedExpr,
        result_ty: &PainlessType,
        span: Span,
    ) -> CompileResult<u16> {
        let lvalue = self.compile_lvalue(target)?;
        let value_reg = self.compile_expr(value)?;
        let final_value = if matches!(op, AssignOp::Assign) {
            self.coerce_to_new(value_reg, &lvalue_type(&lvalue), span)?
        } else {
            let old = self.lvalue_get(&lvalue, span)?;
            let binary = assign_to_binary(op);
            let computed = self.alloc_reg(span)?;
            let computed_ty = result_ty.clone();
            self.emit_binary_op(
                binary,
                &lvalue_type(&lvalue),
                old,
                &value.ty,
                value_reg,
                &computed_ty,
                computed,
                span,
            )?;
            self.coerce_to_new(computed, &lvalue_type(&lvalue), span)?
        };
        let previous = self.cur_pos;
        self.cur_pos = expr_error_offset(target);
        self.store_stored_value(&lvalue, final_value)?;
        self.cur_pos = previous;
        // Return a copy of the stored value so the expression result is stable.
        let result = self.alloc_reg(span)?;
        self.emit(Instruction::Move {
            dst: result,
            src: final_value,
        });
        Ok(result)
    }

    fn store_stored_value(&mut self, lvalue: &LValue, value: u16) -> CompileResult<()> {
        match lvalue {
            LValue::Local { reg, .. } => {
                self.emit(Instruction::Move {
                    dst: *reg,
                    src: value,
                });
            }
            LValue::Member { object, name, .. } => {
                self.emit(Instruction::SetMember {
                    object: *object,
                    name: *name,
                    value,
                });
            }
            LValue::Index { object, index, .. } => {
                self.emit(Instruction::SetIndex {
                    object: *object,
                    index: *index,
                    value,
                });
            }
        }
        Ok(())
    }

    fn compile_call(
        &mut self,
        callee: &TypedExpr,
        arguments: &[TypedExpr],
        resolved: Option<&crate::ir::ResolvedMethod>,
        null_safe: bool,
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        if let Some(resolved) = resolved {
            let site = CallSite {
                owner: resolved.owner.clone(),
                method: resolved.name.clone(),
                arity: resolved.arity,
                return_type: resolved.return_type.clone(),
                is_static: resolved.is_static,
            };
            let call = self.pool.add_call(site);
            let dst = self.alloc_reg(expr.span)?;
            if resolved.is_static {
                let mut args = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    args.push(self.compile_expr(argument)?);
                }
                self.emit(Instruction::CallStatic { dst, call, args });
                return Ok(dst);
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
            let receiver = self.compile_expr(object)?;
            if null_safe || member_null_safe {
                self.emit(Instruction::LoadNull { dst });
                let skip = self.emit_jump_placeholder(|target| Instruction::JumpIfNull {
                    src: receiver,
                    target,
                });
                let mut args = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    args.push(self.compile_expr(argument)?);
                }
                self.emit(Instruction::CallMethod {
                    dst,
                    call,
                    receiver,
                    args,
                });
                let end = self.current_pc();
                self.patch_jump(skip, end);
                return Ok(dst);
            }
            let mut args = Vec::with_capacity(arguments.len());
            for argument in arguments {
                args.push(self.compile_expr(argument)?);
            }
            self.emit(Instruction::CallMethod {
                dst,
                call,
                receiver,
                args,
            });
            return Ok(dst);
        }

        // Unresolved call forms: emit(...), user helper functions, this.helper().
        match &callee.kind {
            TypedExprKind::Ident { name } if name == "emit" => {
                if let Some(argument) = arguments.first() {
                    let value = self.compile_expr(argument)?;
                    self.emit(Instruction::Emit { value });
                }
                let dst = self.alloc_reg(expr.span)?;
                self.emit(Instruction::LoadNull { dst });
                Ok(dst)
            }
            TypedExprKind::Ident { name } => self.compile_user_call(name, arguments, expr),
            TypedExprKind::Member {
                object, property, ..
            } if matches!(object.kind, TypedExprKind::This) => {
                self.compile_user_call(property, arguments, expr)
            }
            TypedExprKind::Member { object, .. }
                if matches!(object.ty, PainlessType::Null) && null_safe =>
            {
                let _ = self.compile_expr(object)?;
                let dst = self.alloc_reg(expr.span)?;
                self.emit(Instruction::LoadNull { dst });
                Ok(dst)
            }
            _ => Err(CompileError::from_span(
                expr.span,
                "dynamic callable values are not supported by the Tier-0 bytecode compiler",
                "call",
            )),
        }
    }

    fn compile_user_call(
        &mut self,
        name: &str,
        arguments: &[TypedExpr],
        expr: &TypedExpr,
    ) -> CompileResult<u16> {
        let key = (name.to_owned(), arguments.len());
        let Some(function) = self.functions.get(&key).cloned() else {
            return Err(CompileError::from_span(
                expr.span,
                format!(
                    "unknown helper function '{name}' with {} argument(s)",
                    arguments.len()
                ),
                name,
            ));
        };
        let mut args = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            let value = self.compile_expr(argument)?;
            let param_ty = function
                .param_types
                .get(index)
                .cloned()
                .unwrap_or(PainlessType::Def);
            args.push(self.coerce_to_new(value, &param_ty, argument.span)?);
        }
        let dst = self.alloc_reg(expr.span)?;
        self.emit(Instruction::CallUser {
            dst,
            function: function.chunk_id,
            args,
        });
        Ok(dst)
    }

    fn compile_lambda(
        &mut self,
        parameters: &[TypedLambdaParameter],
        body: &TypedLambdaBody,
        captures: &[String],
        span: Span,
    ) -> CompileResult<u16> {
        let mut cap_regs = Vec::with_capacity(captures.len());
        let mut cap_bindings = Vec::with_capacity(captures.len());
        for cap_name in captures {
            let Some(binding) = self.lookup_local(cap_name) else {
                return Err(CompileError::from_span(
                    span,
                    format!("captured variable '{cap_name}' is not in scope"),
                    cap_name,
                ));
            };
            cap_regs.push(binding.reg);
            cap_bindings.push((cap_name.clone(), binding.ty));
        }

        let (chunk_id, slot_idx) = self.pool.reserve_extra_chunk();
        let mut child = Lowering::new(self.pool, self.functions, PainlessType::Def, false)?;
        for (name, ty) in cap_bindings {
            let reg = child.alloc_reg(span)?;
            child
                .scopes
                .last_mut()
                .expect("root scope exists")
                .insert(name, VarBinding { reg, ty });
        }
        for param in parameters {
            let reg = child.alloc_reg(param.span)?;
            child.scopes.last_mut().expect("root scope exists").insert(
                param.name.clone(),
                VarBinding {
                    reg,
                    ty: param.ty.clone(),
                },
            );
        }
        match body {
            TypedLambdaBody::Expr(inner) => {
                let value = child.compile_expr(inner)?;
                child.emit(Instruction::Return { value: Some(value) });
            }
            TypedLambdaBody::Block(block) => {
                child.compile_typed_block(block)?;
                child.emit(Instruction::Return { value: None });
            }
        }
        let arity = captures.len() + parameters.len();
        let chunk = child.finish("<lambda>", arity, span)?;
        self.pool.extra_chunks[slot_idx] = chunk;

        let dst = self.alloc_reg(span)?;
        self.emit(Instruction::MakeClosure {
            dst,
            function: chunk_id,
            captures: cap_regs,
        });
        Ok(dst)
    }

    fn compile_method_ref(
        &mut self,
        receiver: &TypedExpr,
        method: &str,
        span: Span,
    ) -> CompileResult<u16> {
        let (target, captures) = match &receiver.kind {
            TypedExprKind::This => (
                MethodRefTarget::ScriptFunction {
                    name: method.to_owned(),
                },
                Vec::new(),
            ),
            TypedExprKind::Ident { name }
                if self.lookup_local(name).is_none()
                    && allowlist::canonical_class_name(name).is_some() =>
            {
                let canonical = allowlist::canonical_class_name(name)
                    .expect("checked above")
                    .to_owned();
                let target = if method == "new" {
                    MethodRefTarget::Constructor { class: canonical }
                } else {
                    MethodRefTarget::TypeMethod {
                        class: canonical,
                        method: method.to_owned(),
                    }
                };
                (target, Vec::new())
            }
            _ => {
                let recv_reg = self.compile_expr(receiver)?;
                (
                    MethodRefTarget::Instance {
                        method: method.to_owned(),
                    },
                    vec![recv_reg],
                )
            }
        };
        let function = self.pool.add_method_ref(target);
        let dst = self.alloc_reg(span)?;
        self.emit(Instruction::MakeClosure {
            dst,
            function,
            captures,
        });
        Ok(dst)
    }
}

fn lvalue_type(lvalue: &LValue) -> PainlessType {
    match lvalue {
        LValue::Local { ty, .. } | LValue::Member { ty, .. } | LValue::Index { ty, .. } => {
            ty.clone()
        }
    }
}

fn numeric_kind(ty: &PainlessType) -> Option<NumericKind> {
    match ty {
        PainlessType::Int | PainlessType::Byte | PainlessType::Short | PainlessType::Char => {
            Some(NumericKind::I32)
        }
        PainlessType::Long => Some(NumericKind::I64),
        PainlessType::Float => Some(NumericKind::F32),
        PainlessType::Double => Some(NumericKind::F64),
        _ => None,
    }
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
        AssignOp::Assign => {
            // Caller checks Assign separately; this fallback is never used for it.
            BinaryOp::Add
        }
    }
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

fn span(stmt: &TypedStmt) -> Span {
    stmt.span()
}
