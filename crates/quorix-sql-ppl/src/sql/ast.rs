//! Abstract syntax tree (AST) definitions for OpenSearch 3.10.1 SQL.

use super::error::Span;

/// Top-level parsed OpenSearch SQL statement.
#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    /// `SELECT ...` query block.
    Select(Box<SelectStmt>),
    /// `UNION` / `UNION ALL` set operation.
    SetOp {
        /// Set operator kind.
        op: SetOperator,
        /// Left-hand query.
        left: Box<Statement>,
        /// Right-hand query.
        right: Box<Statement>,
    },
    /// `SHOW TABLES [LIKE <pattern>]`.
    ShowTables {
        /// Optional `LIKE` pattern filter.
        like: Option<String>,
    },
    /// `DESCRIBE TABLES [LIKE <pattern>]` or `DESCRIBE <index>`.
    DescribeTables {
        /// Optional index name or `LIKE` pattern.
        pattern: Option<String>,
        /// `true` when invoked with `LIKE`.
        like: bool,
    },
    /// `EXPLAIN <statement>`.
    Explain(Box<Statement>),
}

/// Binary set operator connecting two query statements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetOperator {
    /// `UNION` (deduplicating).
    Union,
    /// `UNION ALL` (preserving duplicates).
    UnionAll,
}

/// Parsed `SELECT` statement.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectStmt {
    /// `SELECT DISTINCT`.
    pub distinct: bool,
    /// Selected projection items.
    pub projections: Vec<SelectItem>,
    /// Table / index / subquery references in `FROM`.
    pub from: Vec<TableRef>,
    /// Explicit `JOIN` clauses attached to `FROM`.
    pub joins: Vec<JoinClause>,
    /// Optional `WHERE` filter predicate.
    pub where_clause: Option<Expr>,
    /// `GROUP BY` expressions.
    pub group_by: Vec<Expr>,
    /// Optional `HAVING` post-aggregation predicate.
    pub having: Option<Expr>,
    /// `ORDER BY` sort items.
    pub order_by: Vec<OrderByItem>,
    /// Optional `LIMIT` count.
    pub limit: Option<i64>,
    /// Optional `OFFSET` count.
    pub offset: Option<i64>,
    /// Source span of the `SELECT` keyword.
    pub span: Span,
}

/// Individual item in a `SELECT` projection list.
#[derive(Debug, Clone, PartialEq)]
pub enum SelectItem {
    /// `*`
    Wildcard,
    /// `<qualifier>.*`
    QualifiedWildcard(String),
    /// `<expr> [[AS] <alias>]`
    Expr {
        /// Projected expression.
        expr: Expr,
        /// Optional output alias.
        alias: Option<String>,
        /// Source span of the projection item.
        span: Span,
        /// Source text of the expression as the user wrote it, without the alias.
        text: String,
    },
}

/// Source relation referenced in `FROM` or `JOIN`.
#[derive(Debug, Clone, PartialEq)]
pub enum TableRef {
    /// Index name or pattern (e.g. `logs-2026-*`, `` `my-index` ``, `a-b,c-d`).
    Index {
        /// Raw index name or wildcard pattern.
        name: String,
        /// `true` if the identifier was quoted with backticks or double quotes.
        quoted: bool,
        /// Optional table alias.
        alias: Option<String>,
        /// Source span.
        span: Span,
    },
    /// Derived subquery table: `(SELECT ...) [AS] <alias>`.
    Subquery {
        /// Nested query statement.
        query: Box<Statement>,
        /// Optional table alias.
        alias: Option<String>,
        /// Source span.
        span: Span,
    },
}

/// SQL join type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinKind {
    /// `INNER JOIN` (or plain `JOIN`).
    Inner,
    /// `LEFT [OUTER] JOIN`.
    Left,
    /// `RIGHT [OUTER] JOIN`.
    Right,
    /// `FULL [OUTER] JOIN`.
    Full,
    /// `CROSS JOIN`.
    Cross,
}

/// Explicit `JOIN` clause.
#[derive(Debug, Clone, PartialEq)]
pub struct JoinClause {
    /// Join kind.
    pub kind: JoinKind,
    /// Right-hand relation being joined.
    pub table: TableRef,
    /// Optional `ON` join predicate.
    pub on: Option<Expr>,
    /// Source span of the `JOIN` keyword.
    pub span: Span,
}

/// Sort direction for `ORDER BY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDir {
    /// Ascending (`ASC`, default).
    Asc,
    /// Descending (`DESC`).
    Desc,
}

/// Null ordering modifier for `ORDER BY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullsOrder {
    /// `NULLS FIRST`.
    First,
    /// `NULLS LAST`.
    Last,
}

/// Individual `ORDER BY` item.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderByItem {
    /// Sort key expression.
    pub expr: Expr,
    /// Sort direction.
    pub dir: SortDir,
    /// Optional `NULLS FIRST` / `NULLS LAST`.
    pub nulls: Option<NullsOrder>,
}

/// Scalar literal value.
#[derive(Debug, Clone)]
pub enum Literal {
    /// SQL `NULL`.
    Null,
    /// Boolean `TRUE` / `FALSE`.
    Bool(bool),
    /// 64-bit signed integer literal.
    Int(i64),
    /// 64-bit IEEE-754 floating-point literal.
    Float(f64),
    /// Single-quoted string literal.
    String(String),
}

impl PartialEq for Literal {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.to_bits() == b.to_bits(),
            (Self::String(a), Self::String(b)) => a == b,
            _ => false,
        }
    }
}

/// Unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Numeric negation (`-x`).
    Neg,
    /// Numeric unary plus (`+x`).
    Pos,
    /// Logical negation (`NOT x`).
    Not,
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    /// `||`
    Concat,
    /// `=`
    Eq,
    /// `!=` or `<>`
    NotEq,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,
    /// `AND`
    And,
    /// `OR`
    Or,
    /// `REGEXP`
    Regexp,
}

/// SQL / OpenSearch target type for `CAST(expr AS type)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataType {
    /// `INT` / `INTEGER`.
    Integer,
    /// `BIGINT` / `LONG`.
    Long,
    /// `FLOAT` / `REAL`.
    Float,
    /// `DOUBLE`.
    Double,
    /// `BOOL` / `BOOLEAN`.
    Boolean,
    /// `KEYWORD`.
    Keyword,
    /// `TEXT`.
    Text,
    /// `DATE`.
    Date,
    /// `TIMESTAMP` / `DATETIME`.
    Timestamp,
    /// `IP`.
    Ip,
    /// `VARCHAR`.
    Varchar,
    /// `STRING`.
    String,
    /// Any other custom type name preserved as written.
    Custom(String),
}

impl DataType {
    /// Parses a type name case-insensitively.
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name.to_ascii_uppercase().as_str() {
            "INT" | "INTEGER" => Self::Integer,
            "LONG" | "BIGINT" => Self::Long,
            "FLOAT" | "REAL" => Self::Float,
            "DOUBLE" => Self::Double,
            "BOOL" | "BOOLEAN" => Self::Boolean,
            "KEYWORD" => Self::Keyword,
            "TEXT" => Self::Text,
            "DATE" => Self::Date,
            "TIMESTAMP" | "DATETIME" => Self::Timestamp,
            "IP" => Self::Ip,
            "VARCHAR" => Self::Varchar,
            "STRING" => Self::String,
            _ => Self::Custom(name.to_owned()),
        }
    }
}

/// Parsed SQL expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Constant literal value.
    Literal(Literal),
    /// Field or dotted field path (e.g. `status`, `user.address.city`, `host.name.keyword`).
    Identifier(String),
    /// Array literal (e.g. `['title', 'body']` in `MULTI_MATCH`).
    Array(Vec<Expr>),
    /// Unary prefix operation.
    UnaryOp {
        /// Operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<Expr>,
    },
    /// Binary infix operation.
    BinaryOp {
        /// Operator.
        op: BinaryOp,
        /// Left operand.
        left: Box<Expr>,
        /// Right operand.
        right: Box<Expr>,
    },
    /// `expr IS [NOT] NULL`.
    IsNull {
        /// Tested expression.
        expr: Box<Expr>,
        /// `true` for `IS NOT NULL`.
        negated: bool,
    },
    /// `expr [NOT] IN (v1, v2, ...)`.
    InList {
        /// Tested expression.
        expr: Box<Expr>,
        /// Candidate values.
        list: Vec<Expr>,
        /// `true` for `NOT IN`.
        negated: bool,
    },
    /// `expr [NOT] IN (SELECT ...)`.
    InSubquery {
        /// Tested expression.
        expr: Box<Expr>,
        /// Subquery statement.
        query: Box<Statement>,
        /// `true` for `NOT IN`.
        negated: bool,
    },
    /// `[NOT] EXISTS (SELECT ...)`.
    Exists {
        /// Subquery statement.
        query: Box<Statement>,
        /// `true` for `NOT EXISTS`.
        negated: bool,
    },
    /// `expr [NOT] BETWEEN low AND high`.
    Between {
        /// Tested expression.
        expr: Box<Expr>,
        /// Inclusive lower bound.
        low: Box<Expr>,
        /// Inclusive upper bound.
        high: Box<Expr>,
        /// `true` for `NOT BETWEEN`.
        negated: bool,
    },
    /// `expr [NOT] LIKE|ILIKE pattern`.
    Like {
        /// Tested expression.
        expr: Box<Expr>,
        /// Pattern expression.
        pattern: Box<Expr>,
        /// `true` for `NOT LIKE`.
        negated: bool,
        /// `true` for `ILIKE`.
        case_insensitive: bool,
    },
    /// `CASE [operand] WHEN cond THEN res ... [ELSE else_expr] END`.
    Case {
        /// Optional simple-case scrutinee expression.
        operand: Option<Box<Expr>>,
        /// `(condition, result)` branches.
        when_then: Vec<(Expr, Expr)>,
        /// Optional `ELSE` fallback expression.
        else_expr: Option<Box<Expr>>,
    },
    /// `CAST(expr AS data_type)`.
    Cast {
        /// Expression being cast.
        expr: Box<Expr>,
        /// Target type.
        data_type: DataType,
    },
    /// Function call (scalar, aggregate, full-text, `SCORE`, or `NESTED`).
    FunctionCall {
        /// Function name as written in SQL.
        name: String,
        /// `true` for `FUNC(DISTINCT ...)`.
        distinct: bool,
        /// `true` for `COUNT(*)`.
        wildcard: bool,
        /// Positional and named arguments.
        args: Vec<Expr>,
        /// Source span of the function name.
        span: Span,
    },
    /// Named argument inside a function call (e.g. `operator='AND'`).
    NamedArg {
        /// Option key name.
        name: String,
        /// Option value expression.
        value: Box<Expr>,
    },
    /// Scalar subquery `(SELECT ...)`.
    Subquery(Box<Statement>),
}
