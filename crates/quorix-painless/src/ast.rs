//! Recursive-descent Painless abstract syntax tree.

use crate::token::{RegexLiteral, Span};

/// A parsed Painless script consisting of zero or more statements/functions.
#[derive(Debug, Clone, PartialEq)]
pub struct Script {
    /// Top-level statements (including function declarations).
    pub statements: Vec<Stmt>,
    /// Span covering the whole source.
    pub span: Span,
}

/// Alias for [`Script`].
pub type Program = Script;

/// A Painless type reference (`def`, primitive, named, generic, or array).
#[derive(Debug, Clone, PartialEq)]
pub struct TypeRef {
    /// Base type name (`def`, `int`, `String`, `java.util.List`, ...).
    pub name: String,
    /// Generic type arguments (`List<Map<String, def>>`).
    pub type_arguments: Vec<TypeRef>,
    /// Number of trailing `[]` array dimensions.
    pub array_dimensions: usize,
    /// `true` for diamond syntax such as `new ArrayList<>()`.
    pub is_diamond: bool,
    /// Source span of the type reference.
    pub span: Span,
}

impl TypeRef {
    /// Returns `true` for the dynamic `def` type.
    #[must_use]
    pub fn is_def(&self) -> bool {
        self.name == "def"
    }

    /// Returns `true` for primitive Java/Painless types.
    #[must_use]
    pub fn is_primitive(&self) -> bool {
        matches!(
            self.name.as_str(),
            "boolean" | "byte" | "char" | "short" | "int" | "long" | "float" | "double" | "void"
        )
    }

    /// Returns `true` when this type denotes an array.
    #[must_use]
    pub fn is_array(&self) -> bool {
        self.array_dimensions > 0
    }
}

/// Alias for [`TypeRef`].
pub type Type = TypeRef;

/// A brace-delimited block of statements.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// Statements in source order.
    pub statements: Vec<Stmt>,
    /// Span from `{` through `}`.
    pub span: Span,
}

/// A function parameter declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    /// Declared parameter type.
    pub param_type: TypeRef,
    /// Parameter name.
    pub name: String,
    /// Source span.
    pub span: Span,
}

/// A user helper function declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionDecl {
    /// Return type (`def`, `int`, `void`, ...).
    pub return_type: TypeRef,
    /// Function name.
    pub name: String,
    /// Ordered parameters.
    pub parameters: Vec<Parameter>,
    /// Function body block.
    pub body: Block,
    /// Whether the declaration carried a `static` modifier.
    pub is_static: bool,
    /// Source span.
    pub span: Span,
}

/// A single declarator in a variable declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct VarDeclarator {
    /// Variable name.
    pub name: String,
    /// Optional initializer expression.
    pub init: Option<Expr>,
    /// Source span.
    pub span: Span,
}

/// A variable declaration (`int a = 1, b = 2;`).
#[derive(Debug, Clone, PartialEq)]
pub struct VarDecl {
    /// Declared type.
    pub var_type: TypeRef,
    /// One or more comma-separated declarators.
    pub declarators: Vec<VarDeclarator>,
    /// Source span.
    pub span: Span,
}

/// A `catch` clause on a `try` statement.
#[derive(Debug, Clone, PartialEq)]
pub struct CatchClause {
    /// Caught exception type(s), supporting multi-catch with `|`.
    pub exception_types: Vec<TypeRef>,
    /// Bound exception variable name.
    pub name: String,
    /// Handler block.
    pub body: Block,
    /// Source span.
    pub span: Span,
}

/// A statement node.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// `{ ... }`
    Block(Block),
    /// Variable declaration statement.
    VarDecl(VarDecl),
    /// User helper function declaration.
    Function(FunctionDecl),
    /// Expression statement (terminated by `;` or end of script/block).
    Expr {
        /// Evaluated expression.
        expr: Expr,
        /// Source span.
        span: Span,
    },
    /// `if (condition) then_branch else else_branch`
    If {
        /// Condition expression.
        condition: Expr,
        /// Statement executed when truthy.
        then_branch: Box<Stmt>,
        /// Optional `else` statement.
        else_branch: Option<Box<Stmt>>,
        /// Source span.
        span: Span,
    },
    /// Classic `for (init; condition; update...) body`.
    For {
        /// Optional initializer statement.
        init: Option<Box<Stmt>>,
        /// Optional loop condition.
        condition: Option<Expr>,
        /// Zero or more update expressions.
        update: Vec<Expr>,
        /// Loop body.
        body: Box<Stmt>,
        /// Source span.
        span: Span,
    },
    /// Enhanced `for (x : iterable)` / `for (Type x : iterable)`.
    ForEach {
        /// Optional explicit variable type.
        var_type: Option<TypeRef>,
        /// Loop variable name.
        var_name: String,
        /// Iterable expression.
        iterable: Expr,
        /// Loop body.
        body: Box<Stmt>,
        /// Source span.
        span: Span,
    },
    /// `while (condition) body`
    While {
        /// Loop condition.
        condition: Expr,
        /// Loop body.
        body: Box<Stmt>,
        /// Source span.
        span: Span,
    },
    /// `do body while (condition);`
    DoWhile {
        /// Loop body.
        body: Box<Stmt>,
        /// Loop condition.
        condition: Expr,
        /// Source span.
        span: Span,
    },
    /// `try { ... } catch (...) { ... } finally { ... }`
    Try {
        /// Protected block.
        body: Block,
        /// Catch clauses.
        catches: Vec<CatchClause>,
        /// Optional finally block.
        finally: Option<Block>,
        /// Source span.
        span: Span,
    },
    /// `return expr?;`
    Return {
        /// Optional return value.
        value: Option<Expr>,
        /// Source span.
        span: Span,
    },
    /// `break;`
    Break {
        /// Source span.
        span: Span,
    },
    /// `continue;`
    Continue {
        /// Source span.
        span: Span,
    },
    /// `throw expr;`
    Throw {
        /// Thrown expression.
        value: Expr,
        /// Source span.
        span: Span,
    },
    /// Empty statement `;`.
    Empty {
        /// Source span.
        span: Span,
    },
}

/// A literal value.
#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    /// `int` literal.
    Int(i64),
    /// `long` literal.
    Long(i64),
    /// `float` literal (stored as `f64` after `f32` rounding).
    Float(f64),
    /// `double` literal.
    Double(f64),
    /// String literal.
    String(String),
    /// Boolean literal.
    Bool(bool),
    /// `null`.
    Null,
    /// `/pattern/flags` regex literal.
    Regex(RegexLiteral),
}

/// Unary operator kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// `!`
    Not,
    /// `~`
    BitNot,
    /// unary `-`
    Neg,
    /// unary `+`
    Pos,
    /// prefix `++`
    PreIncrement,
    /// prefix `--`
    PreDecrement,
}

/// Postfix operator kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PostfixOp {
    /// postfix `++`
    Increment,
    /// postfix `--`
    Decrement,
}

/// Binary operator kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`
    Mod,
    /// `==`
    Eq,
    /// `!=`
    NotEq,
    /// `===`
    RefEq,
    /// `!==`
    RefNotEq,
    /// `=~` (regex find)
    Match,
    /// `==~` (regex full match)
    FullMatch,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
    /// `&`
    BitAnd,
    /// `|`
    BitOr,
    /// `^`
    BitXor,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `>>>`
    UShr,
}

/// Assignment operator kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssignOp {
    /// `=`
    Assign,
    /// `+=`
    AddAssign,
    /// `-=`
    SubAssign,
    /// `*=`
    MulAssign,
    /// `/=`
    DivAssign,
    /// `%=`
    ModAssign,
    /// `&=`
    BitAndAssign,
    /// `|=`
    BitOrAssign,
    /// `^=`
    BitXorAssign,
    /// `<<=`
    ShlAssign,
    /// `>>=`
    ShrAssign,
    /// `>>>=`
    UShrAssign,
}

/// One key/value pair in a map literal.
#[derive(Debug, Clone, PartialEq)]
pub struct MapEntry {
    /// Key expression.
    pub key: Expr,
    /// Value expression.
    pub value: Expr,
    /// Source span.
    pub span: Span,
}

/// A lambda parameter (`x`, `int x`).
#[derive(Debug, Clone, PartialEq)]
pub struct LambdaParameter {
    /// Optional explicit parameter type.
    pub param_type: Option<TypeRef>,
    /// Parameter name.
    pub name: String,
    /// Source span.
    pub span: Span,
}

/// A lambda body.
#[derive(Debug, Clone, PartialEq)]
pub enum LambdaBody {
    /// Expression body: `x -> x + 1`.
    Expr(Box<Expr>),
    /// Block body: `x -> { return x + 1; }`.
    Block(Block),
}

/// An expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Literal value.
    Literal {
        /// Decoded literal.
        value: Literal,
        /// Source span.
        span: Span,
    },
    /// Identifier reference.
    Ident {
        /// Identifier spelling.
        name: String,
        /// Source span.
        span: Span,
    },
    /// `this`
    This {
        /// Source span.
        span: Span,
    },
    /// `super`
    Super {
        /// Source span.
        span: Span,
    },
    /// List literal `[1, 2]`.
    ListLiteral {
        /// Element expressions.
        elements: Vec<Expr>,
        /// Source span.
        span: Span,
    },
    /// Map literal `['a': 1, 'b': 2]` or `[:]`.
    MapLiteral {
        /// Map entries.
        entries: Vec<MapEntry>,
        /// Source span.
        span: Span,
    },
    /// Unary operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand.
        operand: Box<Expr>,
        /// Source span.
        span: Span,
    },
    /// Postfix increment/decrement.
    Postfix {
        /// Operator.
        op: PostfixOp,
        /// Operand.
        operand: Box<Expr>,
        /// Source span.
        span: Span,
    },
    /// Binary operation.
    Binary {
        /// Operator.
        op: BinaryOp,
        /// Left operand.
        left: Box<Expr>,
        /// Right operand.
        right: Box<Expr>,
        /// Source span.
        span: Span,
    },
    /// Assignment operation.
    Assignment {
        /// Assignment operator.
        op: AssignOp,
        /// Assignment target.
        target: Box<Expr>,
        /// Assigned value.
        value: Box<Expr>,
        /// Source span.
        span: Span,
    },
    /// Ternary `condition ? then_expr : else_expr`.
    Ternary {
        /// Condition.
        condition: Box<Expr>,
        /// Truthy branch.
        then_expr: Box<Expr>,
        /// Falsy branch.
        else_expr: Box<Expr>,
        /// Source span.
        span: Span,
    },
    /// Elvis `left ?: right`.
    Elvis {
        /// Left operand.
        left: Box<Expr>,
        /// Fallback when left is null/false.
        right: Box<Expr>,
        /// Source span.
        span: Span,
    },
    /// Cast `(type) expr`.
    Cast {
        /// Target type.
        type_ref: TypeRef,
        /// Cast operand.
        expr: Box<Expr>,
        /// Source span.
        span: Span,
    },
    /// `expr instanceof Type`.
    InstanceOf {
        /// Tested expression.
        expr: Box<Expr>,
        /// Target type.
        type_ref: TypeRef,
        /// Source span.
        span: Span,
    },
    /// Function, method, or constructor-style call.
    Call {
        /// Callee expression (identifier or member access).
        callee: Box<Expr>,
        /// Argument expressions.
        arguments: Vec<Expr>,
        /// Whether a null-safe `?.` was traversed by the callee.
        null_safe: bool,
        /// Source span.
        span: Span,
    },
    /// Member access `object.property` or `object?.property`.
    Member {
        /// Object expression.
        object: Box<Expr>,
        /// Property name.
        property: String,
        /// Whether navigation is null-safe (`?.`).
        null_safe: bool,
        /// Source span.
        span: Span,
    },
    /// Bracket indexing `object[index]`.
    Index {
        /// Indexed object.
        object: Box<Expr>,
        /// Index expression.
        index: Box<Expr>,
        /// Whether navigation is null-safe.
        null_safe: bool,
        /// Source span.
        span: Span,
    },
    /// Method reference `Type::method`, `this::method`, or `obj::method`.
    MethodRef {
        /// Receiver expression (identifier for types, `this`, or object expression).
        receiver: Box<Expr>,
        /// Referenced method name.
        method: String,
        /// Source span.
        span: Span,
    },
    /// Lambda expression.
    Lambda {
        /// Lambda parameters.
        parameters: Vec<LambdaParameter>,
        /// Expression or block body.
        body: LambdaBody,
        /// Source span.
        span: Span,
    },
    /// `new Type(args...)`.
    NewObject {
        /// Constructed type.
        type_ref: TypeRef,
        /// Constructor arguments.
        arguments: Vec<Expr>,
        /// Source span.
        span: Span,
    },
    /// `new Type[size]` or `new Type[] { ... }`.
    NewArray {
        /// Element type.
        element_type: TypeRef,
        /// Optional dimension expression.
        size: Option<Box<Expr>>,
        /// Sizes of the further dimensions of `new Type[a][b]`.
        more_sizes: Vec<Expr>,
        /// Optional array initializer list.
        initializer: Option<Vec<Expr>>,
        /// Source span.
        span: Span,
    },
}

impl Expr {
    /// Returns the source span covering this expression.
    #[must_use]
    pub fn span(&self) -> Span {
        match self {
            Self::Literal { span, .. }
            | Self::Ident { span, .. }
            | Self::This { span }
            | Self::Super { span }
            | Self::ListLiteral { span, .. }
            | Self::MapLiteral { span, .. }
            | Self::Unary { span, .. }
            | Self::Postfix { span, .. }
            | Self::Binary { span, .. }
            | Self::Assignment { span, .. }
            | Self::Ternary { span, .. }
            | Self::Elvis { span, .. }
            | Self::Cast { span, .. }
            | Self::InstanceOf { span, .. }
            | Self::Call { span, .. }
            | Self::Member { span, .. }
            | Self::Index { span, .. }
            | Self::MethodRef { span, .. }
            | Self::Lambda { span, .. }
            | Self::NewObject { span, .. }
            | Self::NewArray { span, .. } => *span,
        }
    }
}

impl Stmt {
    /// Returns the source span covering this statement.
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
