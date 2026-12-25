//! Typed intermediate representation for OpenSearch 3.10.1 Painless scripts.
//!
//! Every expression and variable is annotated with a [`PainlessType`] and an
//! explicit [`UnboxedKind`] so the later Cranelift lowering pass can keep
//! statically known primitives in CPU registers while dynamic `def` values use
//! the 16-byte `DefValue` representation.

use std::fmt;

use crate::ast::{AssignOp, BinaryOp, Literal, PostfixOp, TypeRef, UnaryOp};
use crate::context::ScriptContext;
use crate::token::Span;

/// Static Painless/Java type lattice.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PainlessType {
    /// 32-bit signed integer.
    Int,
    /// 64-bit signed integer.
    Long,
    /// 32-bit IEEE-754 float.
    Float,
    /// 64-bit IEEE-754 double.
    Double,
    /// Boolean primitive.
    Boolean,
    /// UTF-16 code unit primitive.
    Char,
    /// 8-bit signed integer primitive.
    Byte,
    /// 16-bit signed integer primitive.
    Short,
    /// No-value type.
    Void,
    /// Dynamic Painless `def` type.
    Def,
    /// Null literal type.
    Null,
    /// `java.lang.String`.
    String,
    /// Java array (element metadata is tracked by the type checker internally).
    Array,
    /// Named reference type (e.g. `ArrayList`, `Matcher`, `ZonedDateTime`).
    Object(String),
    /// Lambda or method-reference value.
    Function,
}

impl PainlessType {
    /// Returns the unboxed fast-path classification for values of this type.
    #[must_use]
    pub fn unboxed_kind(&self) -> UnboxedKind {
        match self {
            Self::Int | Self::Byte | Self::Short | Self::Char => UnboxedKind::I32,
            Self::Long => UnboxedKind::I64,
            Self::Float => UnboxedKind::F32,
            Self::Double => UnboxedKind::F64,
            Self::Boolean => UnboxedKind::Bool,
            Self::Void
            | Self::Def
            | Self::Null
            | Self::String
            | Self::Array
            | Self::Object(_)
            | Self::Function => UnboxedKind::BoxedDef,
        }
    }

    /// Returns `true` for Java primitive numeric types (including `char`).
    #[must_use]
    pub fn is_numeric(&self) -> bool {
        matches!(
            self,
            Self::Byte
                | Self::Short
                | Self::Char
                | Self::Int
                | Self::Long
                | Self::Float
                | Self::Double
        )
    }

    /// Returns `true` for integral primitive types.
    #[must_use]
    pub fn is_integral(&self) -> bool {
        matches!(
            self,
            Self::Byte | Self::Short | Self::Char | Self::Int | Self::Long
        )
    }

    /// Returns `true` for floating-point primitive types.
    #[must_use]
    pub fn is_floating(&self) -> bool {
        matches!(self, Self::Float | Self::Double)
    }

    /// Returns `true` for primitive types.
    #[must_use]
    pub fn is_primitive(&self) -> bool {
        self.is_numeric() || matches!(self, Self::Boolean | Self::Void)
    }

    /// Returns `true` for reference-like types.
    #[must_use]
    pub fn is_reference(&self) -> bool {
        matches!(
            self,
            Self::String | Self::Array | Self::Object(_) | Self::Function
        )
    }

    /// Returns the canonical display name of this type.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Int => "int",
            Self::Long => "long",
            Self::Float => "float",
            Self::Double => "double",
            Self::Boolean => "boolean",
            Self::Char => "char",
            Self::Byte => "byte",
            Self::Short => "short",
            Self::Void => "void",
            Self::Def => "def",
            Self::Null => "null",
            Self::String => "String",
            Self::Array => "array",
            Self::Object(name) => name.as_str(),
            Self::Function => "function",
        }
    }
}

impl fmt::Display for PainlessType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Explicit unboxed lowering classification attached to every typed expression
/// and variable binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnboxedKind {
    /// Unboxed 32-bit integer (`int`, `byte`, `short`, `char`).
    I32,
    /// Unboxed 64-bit integer (`long`).
    I64,
    /// Unboxed 32-bit float (`float`).
    F32,
    /// Unboxed 64-bit float (`double`).
    F64,
    /// Unboxed boolean (`boolean`).
    Bool,
    /// Boxed 16-byte `DefValue` / dynamic path.
    BoxedDef,
}

impl UnboxedKind {
    /// Returns `true` when this tag selects an unboxed register fast path.
    #[must_use]
    pub const fn is_unboxed(self) -> bool {
        !matches!(self, Self::BoxedDef)
    }

    /// Short diagnostic spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::BoxedDef => "boxed_def",
        }
    }
}

/// A resolved allowlist method selected by `(receiver, name, arity)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedMethod {
    /// Allowlisted owner class.
    pub owner: String,
    /// Method name.
    pub name: String,
    /// Resolved arity (parameter count).
    pub arity: usize,
    /// Statically known return type.
    pub return_type: PainlessType,
    /// Whether the selected signature is static.
    pub is_static: bool,
    /// Whether only the interpreter has the method.
    pub extended: bool,
}

/// Owner of a method that the doc values of no field have.
pub(crate) const UNKNOWN_DOC_METHOD: &str = "unknown doc values";

/// A resolved allowlist field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedField {
    /// Allowlisted owner class.
    pub owner: String,
    /// Field name.
    pub name: String,
    /// Statically known field type.
    pub field_type: PainlessType,
    /// Whether the field is static.
    pub is_static: bool,
    /// Whether scripts may assign to this field.
    pub writable: bool,
    /// Whether only the interpreter has the field.
    pub extended: bool,
}

/// A resolved allowlist constructor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedConstructor {
    /// Allowlisted owner class.
    pub owner: String,
    /// Resolved arity.
    pub arity: usize,
    /// Constructed type.
    pub return_type: PainlessType,
    /// Whether only the interpreter has the class.
    pub extended: bool,
}

/// A type-checked script ready for tiered bytecode/JIT lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedScript {
    /// Typed top-level statements in source order.
    pub statements: Vec<TypedStmt>,
    /// Context used to type-check the script.
    pub context: ScriptContext,
    /// Inferred script result type (for implicit or explicit returns).
    pub result_type: Option<PainlessType>,
    /// Whether the script uses members that only the interpreter has.
    pub extended: bool,
    /// Span covering the source script.
    pub span: Span,
}

impl TypedScript {
    /// Returns the last top-level expression statement, if any.
    #[must_use]
    pub fn last_expr(&self) -> Option<&TypedExpr> {
        match self.statements.last()? {
            TypedStmt::Expr { expr, .. } => Some(expr),
            TypedStmt::Return {
                value: Some(expr), ..
            } => Some(expr),
            _ => None,
        }
    }

    /// Collects every expression node in source order (useful for diagnostics/tests).
    #[must_use]
    pub fn collect_expressions(&self) -> Vec<&TypedExpr> {
        let mut out = Vec::new();
        for stmt in &self.statements {
            collect_stmt_exprs(stmt, &mut out);
        }
        out
    }
}

/// A typed statement block.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedBlock {
    /// Typed statements.
    pub statements: Vec<TypedStmt>,
    /// Span from `{` through `}`.
    pub span: Span,
}

/// A typed function parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedParameter {
    /// Parameter name.
    pub name: String,
    /// Resolved parameter type.
    pub ty: PainlessType,
    /// Unboxed lowering classification.
    pub unboxed_kind: UnboxedKind,
    /// Source span.
    pub span: Span,
}

/// A typed user helper function declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedFunctionDecl {
    /// Declared return type.
    pub return_ty: PainlessType,
    /// Function name.
    pub name: String,
    /// Typed parameters.
    pub parameters: Vec<TypedParameter>,
    /// Typed body.
    pub body: TypedBlock,
    /// Whether declared `static`.
    pub is_static: bool,
    /// Source span.
    pub span: Span,
}

/// A typed variable declarator annotated with its static type.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedVarDeclarator {
    /// Variable name.
    pub name: String,
    /// Resolved variable type.
    pub ty: PainlessType,
    /// Unboxed lowering classification.
    pub unboxed_kind: UnboxedKind,
    /// Optional initializer.
    pub init: Option<TypedExpr>,
    /// Source span.
    pub span: Span,
}

/// A typed multi-declarator variable declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedVarDecl {
    /// Resolved declared type shared by declarators.
    pub ty: PainlessType,
    /// One or more typed declarators.
    pub declarators: Vec<TypedVarDeclarator>,
    /// Source span.
    pub span: Span,
}

/// A typed catch clause.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedCatchClause {
    /// Resolved exception type for the catch variable.
    pub ty: PainlessType,
    /// Caught exception type names (canonicalized).
    pub exception_types: Vec<TypeRef>,
    /// Bound exception variable name.
    pub name: String,
    /// Typed catch body.
    pub body: TypedBlock,
    /// Source span.
    pub span: Span,
}

/// A typed statement.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedStmt {
    /// `{ ... }`
    Block(TypedBlock),
    /// Variable declaration.
    VarDecl(TypedVarDecl),
    /// User helper function.
    Function(TypedFunctionDecl),
    /// Expression statement.
    Expr {
        /// Typed expression.
        expr: TypedExpr,
        /// Source span.
        span: Span,
    },
    /// `if` statement.
    If {
        /// Typed condition.
        condition: TypedExpr,
        /// Then branch.
        then_branch: Box<TypedStmt>,
        /// Optional else branch.
        else_branch: Option<Box<TypedStmt>>,
        /// Source span.
        span: Span,
    },
    /// Classic `for` loop.
    For {
        /// Optional initializer.
        init: Option<Box<TypedStmt>>,
        /// Optional condition.
        condition: Option<TypedExpr>,
        /// Update expressions.
        update: Vec<TypedExpr>,
        /// Loop body.
        body: Box<TypedStmt>,
        /// Source span.
        span: Span,
    },
    /// Enhanced `for` loop with typed loop variable.
    ForEach {
        /// Resolved loop variable type.
        var_ty: PainlessType,
        /// Unboxed lowering classification for the loop variable.
        var_unboxed_kind: UnboxedKind,
        /// Loop variable name.
        var_name: String,
        /// Typed iterable expression.
        iterable: TypedExpr,
        /// Loop body.
        body: Box<TypedStmt>,
        /// Source span.
        span: Span,
    },
    /// `while` loop.
    While {
        /// Typed condition.
        condition: TypedExpr,
        /// Loop body.
        body: Box<TypedStmt>,
        /// Source span.
        span: Span,
    },
    /// `do ... while` loop.
    DoWhile {
        /// Loop body.
        body: Box<TypedStmt>,
        /// Typed condition.
        condition: TypedExpr,
        /// Source span.
        span: Span,
    },
    /// `try`/`catch`/`finally`.
    Try {
        /// Protected block.
        body: TypedBlock,
        /// Typed catch clauses.
        catches: Vec<TypedCatchClause>,
        /// Optional finally block.
        finally: Option<TypedBlock>,
        /// Source span.
        span: Span,
    },
    /// `return`.
    Return {
        /// Optional typed return value.
        value: Option<TypedExpr>,
        /// Statically known return type (`Void` when absent).
        ty: PainlessType,
        /// Source span.
        span: Span,
    },
    /// `break`.
    Break {
        /// Source span.
        span: Span,
    },
    /// `continue`.
    Continue {
        /// Source span.
        span: Span,
    },
    /// `throw`.
    Throw {
        /// Thrown exception expression.
        value: TypedExpr,
        /// Source span.
        span: Span,
    },
    /// Empty statement.
    Empty {
        /// Source span.
        span: Span,
    },
}

impl TypedStmt {
    /// Returns the source span covering this typed statement.
    #[must_use]
    pub fn span(&self) -> Span {
        match self {
            Self::Block(block) => block.span,
            Self::VarDecl(decl) => decl.span,
            Self::Function(function) => function.span,
            Self::Expr { span, .. }
            | Self::If { span, .. }
            | Self::For { span, .. }
            | Self::ForEach { span, .. }
            | Self::While { span, .. }
            | Self::DoWhile { span, .. }
            | Self::Try { span, .. }
            | Self::Return { span, .. }
            | Self::Break { span }
            | Self::Continue { span }
            | Self::Throw { span, .. }
            | Self::Empty { span } => *span,
        }
    }
}

/// A typed map literal entry.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedMapEntry {
    /// Typed key expression.
    pub key: TypedExpr,
    /// Typed value expression.
    pub value: TypedExpr,
    /// Source span.
    pub span: Span,
}

/// A typed lambda parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedLambdaParameter {
    /// Resolved parameter type.
    pub ty: PainlessType,
    /// Unboxed lowering classification.
    pub unboxed_kind: UnboxedKind,
    /// Parameter name.
    pub name: String,
    /// Source span.
    pub span: Span,
}

/// A typed lambda body.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedLambdaBody {
    /// Expression body.
    Expr(Box<TypedExpr>),
    /// Block body.
    Block(TypedBlock),
}

/// A typed expression annotated with its static type and unboxed lowering tag.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedExpr {
    /// Typed expression payload.
    pub kind: TypedExprKind,
    /// Static Painless type.
    pub ty: PainlessType,
    /// Explicit unboxed lowering classification.
    pub unboxed_kind: UnboxedKind,
    /// Alias mirroring [`Self::unboxed_kind`].
    pub unboxed: UnboxedKind,
    /// Source span.
    pub span: Span,
}

impl TypedExpr {
    /// Creates an annotated expression from its payload and static type.
    #[must_use]
    pub fn new(kind: TypedExprKind, ty: PainlessType, span: Span) -> Self {
        let unboxed_kind = ty.unboxed_kind();
        Self {
            kind,
            ty,
            unboxed_kind,
            unboxed: unboxed_kind,
            span,
        }
    }

    /// Returns the unboxed lowering classification.
    #[must_use]
    pub const fn unboxed_kind(&self) -> UnboxedKind {
        self.unboxed_kind
    }

    /// Returns the static type of this expression.
    #[must_use]
    pub const fn ty(&self) -> &PainlessType {
        &self.ty
    }
}

/// A typed expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedExprKind {
    /// Literal value.
    Literal(Literal),
    /// Identifier reference.
    Ident {
        /// Identifier spelling.
        name: String,
    },
    /// `this` reference.
    This,
    /// `super` reference.
    Super,
    /// List literal.
    ListLiteral {
        /// Typed elements.
        elements: Vec<TypedExpr>,
    },
    /// Map literal.
    MapLiteral {
        /// Typed entries.
        entries: Vec<TypedMapEntry>,
    },
    /// Unary operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand.
        operand: Box<TypedExpr>,
    },
    /// Postfix increment/decrement.
    Postfix {
        /// Operator.
        op: PostfixOp,
        /// Operand.
        operand: Box<TypedExpr>,
    },
    /// Binary operation.
    Binary {
        /// Operator.
        op: BinaryOp,
        /// Left operand.
        left: Box<TypedExpr>,
        /// Right operand.
        right: Box<TypedExpr>,
    },
    /// Assignment operation.
    Assignment {
        /// Assignment operator.
        op: AssignOp,
        /// Target.
        target: Box<TypedExpr>,
        /// Assigned value.
        value: Box<TypedExpr>,
    },
    /// Ternary conditional.
    Ternary {
        /// Condition.
        condition: Box<TypedExpr>,
        /// Truthy branch.
        then_expr: Box<TypedExpr>,
        /// Falsy branch.
        else_expr: Box<TypedExpr>,
    },
    /// Elvis operator.
    Elvis {
        /// Left operand.
        left: Box<TypedExpr>,
        /// Right fallback.
        right: Box<TypedExpr>,
    },
    /// Cast expression.
    Cast {
        /// Declaration target syntax.
        type_ref: TypeRef,
        /// Resolved target type.
        target_type: PainlessType,
        /// Operand.
        expr: Box<TypedExpr>,
    },
    /// `instanceof` expression.
    InstanceOf {
        /// Tested expression.
        expr: Box<TypedExpr>,
        /// Declaration target syntax.
        type_ref: TypeRef,
        /// Resolved target type.
        target_type: PainlessType,
    },
    /// Function, method, or constructor-style call.
    Call {
        /// Typed callee.
        callee: Box<TypedExpr>,
        /// Typed arguments.
        arguments: Vec<TypedExpr>,
        /// Resolved allowlist method (if a member call).
        resolved: Option<ResolvedMethod>,
        /// Whether a null-safe navigation was traversed.
        null_safe: bool,
    },
    /// Member access.
    Member {
        /// Receiver.
        object: Box<TypedExpr>,
        /// Property name.
        property: String,
        /// Whether null-safe.
        null_safe: bool,
    },
    /// Index access.
    Index {
        /// Indexed object.
        object: Box<TypedExpr>,
        /// Index expression.
        index: Box<TypedExpr>,
        /// Whether null-safe.
        null_safe: bool,
    },
    /// Method reference.
    MethodRef {
        /// Receiver.
        receiver: Box<TypedExpr>,
        /// Method name.
        method: String,
    },
    /// Lambda expression.
    Lambda {
        /// Typed parameters.
        parameters: Vec<TypedLambdaParameter>,
        /// Typed body.
        body: TypedLambdaBody,
        /// Outer local variable names captured by value.
        captures: Vec<String>,
    },
    /// Object construction.
    NewObject {
        /// Declaration type syntax.
        type_ref: TypeRef,
        /// Typed arguments.
        arguments: Vec<TypedExpr>,
    },
    /// Array construction.
    NewArray {
        /// Declaration element type syntax.
        element_type: TypeRef,
        /// Resolved element type.
        element_ty: PainlessType,
        /// Optional dimension expression.
        size: Option<Box<TypedExpr>>,
        /// Optional initializer list.
        initializer: Option<Vec<TypedExpr>>,
    },
}

fn collect_stmt_exprs<'a>(stmt: &'a TypedStmt, out: &mut Vec<&'a TypedExpr>) {
    match stmt {
        TypedStmt::Block(block) => {
            for stmt in &block.statements {
                collect_stmt_exprs(stmt, out);
            }
        }
        TypedStmt::VarDecl(decl) => {
            for decl in &decl.declarators {
                if let Some(init) = &decl.init {
                    collect_expr(init, out);
                }
            }
        }
        TypedStmt::Function(function) => {
            for stmt in &function.body.statements {
                collect_stmt_exprs(stmt, out);
            }
        }
        TypedStmt::Expr { expr, .. } => collect_expr(expr, out),
        TypedStmt::If {
            condition,
            then_branch,
            else_branch,
            ..
        } => {
            collect_expr(condition, out);
            collect_stmt_exprs(then_branch, out);
            if let Some(branch) = else_branch {
                collect_stmt_exprs(branch, out);
            }
        }
        TypedStmt::For {
            init,
            condition,
            update,
            body,
            ..
        } => {
            if let Some(init) = init {
                collect_stmt_exprs(init, out);
            }
            if let Some(condition) = condition {
                collect_expr(condition, out);
            }
            for expr in update {
                collect_expr(expr, out);
            }
            collect_stmt_exprs(body, out);
        }
        TypedStmt::ForEach { iterable, body, .. } => {
            collect_expr(iterable, out);
            collect_stmt_exprs(body, out);
        }
        TypedStmt::While {
            condition, body, ..
        } => {
            collect_expr(condition, out);
            collect_stmt_exprs(body, out);
        }
        TypedStmt::DoWhile {
            body, condition, ..
        } => {
            collect_stmt_exprs(body, out);
            collect_expr(condition, out);
        }
        TypedStmt::Try {
            body,
            catches,
            finally,
            ..
        } => {
            for stmt in &body.statements {
                collect_stmt_exprs(stmt, out);
            }
            for catch in catches {
                for stmt in &catch.body.statements {
                    collect_stmt_exprs(stmt, out);
                }
            }
            if let Some(finally) = finally {
                for stmt in &finally.statements {
                    collect_stmt_exprs(stmt, out);
                }
            }
        }
        TypedStmt::Return { value, .. } => {
            if let Some(value) = value {
                collect_expr(value, out);
            }
        }
        TypedStmt::Throw { value, .. } => collect_expr(value, out),
        TypedStmt::Break { .. } | TypedStmt::Continue { .. } | TypedStmt::Empty { .. } => {}
    }
}

fn collect_expr<'a>(expr: &'a TypedExpr, out: &mut Vec<&'a TypedExpr>) {
    out.push(expr);
    match &expr.kind {
        TypedExprKind::ListLiteral { elements } => {
            for element in elements {
                collect_expr(element, out);
            }
        }
        TypedExprKind::MapLiteral { entries } => {
            for entry in entries {
                collect_expr(&entry.key, out);
                collect_expr(&entry.value, out);
            }
        }
        TypedExprKind::Unary { operand, .. } | TypedExprKind::Postfix { operand, .. } => {
            collect_expr(operand, out);
        }
        TypedExprKind::Binary { left, right, .. } => {
            collect_expr(left, out);
            collect_expr(right, out);
        }
        TypedExprKind::Assignment { target, value, .. } => {
            collect_expr(target, out);
            collect_expr(value, out);
        }
        TypedExprKind::Ternary {
            condition,
            then_expr,
            else_expr,
        } => {
            collect_expr(condition, out);
            collect_expr(then_expr, out);
            collect_expr(else_expr, out);
        }
        TypedExprKind::Elvis { left, right } => {
            collect_expr(left, out);
            collect_expr(right, out);
        }
        TypedExprKind::Cast { expr, .. } | TypedExprKind::InstanceOf { expr, .. } => {
            collect_expr(expr, out)
        }
        TypedExprKind::Call {
            callee, arguments, ..
        } => {
            collect_expr(callee, out);
            for argument in arguments {
                collect_expr(argument, out);
            }
        }
        TypedExprKind::Member { object, .. } => collect_expr(object, out),
        TypedExprKind::Index { object, index, .. } => {
            collect_expr(object, out);
            collect_expr(index, out);
        }
        TypedExprKind::MethodRef { receiver, .. } => collect_expr(receiver, out),
        TypedExprKind::Lambda { body, .. } => match body {
            TypedLambdaBody::Expr(expr) => collect_expr(expr, out),
            TypedLambdaBody::Block(block) => {
                for stmt in &block.statements {
                    collect_stmt_exprs(stmt, out);
                }
            }
        },
        TypedExprKind::NewObject { arguments, .. } => {
            for argument in arguments {
                collect_expr(argument, out);
            }
        }
        TypedExprKind::NewArray {
            size, initializer, ..
        } => {
            if let Some(size) = size {
                collect_expr(size, out);
            }
            if let Some(initializer) = initializer {
                for element in initializer {
                    collect_expr(element, out);
                }
            }
        }
        TypedExprKind::Literal(_)
        | TypedExprKind::Ident { .. }
        | TypedExprKind::This
        | TypedExprKind::Super => {}
    }
}

/// Compatibility alias for callers that refer to the typed program as an IR.
pub type TypedProgram = TypedScript;
