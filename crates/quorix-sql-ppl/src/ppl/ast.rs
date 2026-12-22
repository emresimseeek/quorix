//! Abstract syntax tree for OpenSearch 3.10.1 PPL queries.

use crate::ppl::lexer::DurationUnit;
use crate::sql::error::Span;

/// Top-level parsed OpenSearch 3.10.1 PPL query.
#[derive(Debug, Clone, PartialEq)]
pub enum PplQuery {
    /// Standard search / pipeline query: `source = <idx> [filter] | cmd1 | cmd2 ...`.
    Search {
        /// Source index or wildcard pattern (e.g. `logs-2026-*`).
        source: String,
        /// Optional inline filter expression after the source name.
        filter: Option<PplExpr>,
        /// Zero or more piped commands chained with `|`.
        commands: Vec<PplCommand>,
        /// Location of the query start.
        span: Span,
    },
    /// `describe <index_pattern>`
    Describe {
        /// Target index pattern.
        index_pattern: String,
        /// Location of the command.
        span: Span,
    },
    /// `explain <ppl_query>`
    Explain {
        /// Inner query to explain.
        query: Box<PplQuery>,
        /// Location of the command.
        span: Span,
    },
}

/// Piped PPL command.
#[derive(Debug, Clone, PartialEq)]
pub enum PplCommand {
    /// `where <expr>`
    Where { expr: PplExpr, span: Span },
    /// `fields [+|-] <f1>, <f2>, ...`
    Fields {
        include: bool,
        fields: Vec<String>,
        span: Span,
    },
    /// `rename <old> as <new> [, ...]`
    Rename {
        mappings: Vec<(String, String)>,
        span: Span,
    },
    /// `eval <target> = <expr> [, ...]`
    Eval {
        assignments: Vec<EvalAssignment>,
        span: Span,
    },
    /// `stats <aggs...> [by <groups...>]`
    Stats {
        aggs: Vec<PplAggExpr>,
        by: Vec<PplGroupExpr>,
        span: Span,
    },
    /// `eventstats <aggs...> [by <groups...>]`
    EventStats {
        aggs: Vec<PplAggExpr>,
        by: Vec<PplGroupExpr>,
        span: Span,
    },
    /// `streamstats [options...] <aggs...> [by <groups...>]`
    StreamStats {
        current: bool,
        window: Option<u64>,
        global: bool,
        reset_before: Option<PplExpr>,
        reset_after: Option<PplExpr>,
        aggs: Vec<PplAggExpr>,
        by: Vec<PplGroupExpr>,
        span: Span,
    },
    /// `sort [N] [+|-] <field> [desc|asc] [, ...]`
    Sort {
        limit: Option<u64>,
        keys: Vec<SortKey>,
        span: Span,
    },
    /// `head [N] [from M]`
    Head { limit: u64, from: u64, span: Span },
    /// `top [N] <fields...> [by <groups...>]`
    Top {
        limit: u64,
        fields: Vec<String>,
        by: Vec<String>,
        span: Span,
    },
    /// `rare [N] <fields...> [by <groups...>]`
    Rare {
        limit: u64,
        fields: Vec<String>,
        by: Vec<String>,
        span: Span,
    },
    /// `dedup [N] <fields...> [keepempty=bool] [consecutive=bool]`
    Dedup {
        count: u64,
        fields: Vec<String>,
        keep_empty: bool,
        consecutive: bool,
        span: Span,
    },
    /// `fillnull with <val> in <fields...>` / `fillnull value=<val> <fields...>` / `fillnull using <f>=<v>, ...`
    FillNull { mode: FillNullMode, span: Span },
    /// `parse <field> '<regex_with_named_groups>'`
    Parse {
        field: String,
        pattern: String,
        span: Span,
    },
    /// `grok <field> '<grok_pattern>'`
    Grok {
        field: String,
        pattern: String,
        span: Span,
    },
    /// `rex [field=<f>] [mode=extract|sed] [max_match=N] '<pattern>'`
    Rex {
        field: Option<String>,
        mode: RexMode,
        max_match: Option<u64>,
        pattern: String,
        span: Span,
    },
    /// `patterns [new_field=<f>] [pattern_field=<f>] [method=...] <field> [by <groups...>]`
    Patterns {
        field: String,
        new_field: Option<String>,
        pattern_field: Option<String>,
        method: Option<PatternsMethod>,
        by: Vec<String>,
        span: Span,
    },
    /// `spath [input=<f>] [output=<f>] [path=<p>]`
    Spath {
        input: Option<String>,
        output: Option<String>,
        path: Option<String>,
        span: Span,
    },
    /// `mvexpand <field> [limit=N]`
    MvExpand {
        field: String,
        limit: Option<u64>,
        span: Span,
    },
    /// `join [type=...] [left=<alias>] [right=<alias>] [on <expr>] <source_or_subsearch>`
    Join {
        join_type: PplJoinType,
        left_alias: Option<String>,
        right_alias: Option<String>,
        on: Option<PplExpr>,
        right: JoinTarget,
        span: Span,
    },
    /// `append [ <subsearch> ]`
    Append {
        subsearch: Box<PplQuery>,
        span: Span,
    },
    /// `lookup <table> <join_field> [as <alias>] [replace|append <out_fields...>]`
    Lookup {
        table: String,
        join_field: String,
        join_alias: Option<String>,
        output_mode: Option<LookupOutputMode>,
        output_fields: Vec<(String, Option<String>)>,
        span: Span,
    },
}

/// Assignment inside `eval <target> = <expr>`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalAssignment {
    pub target: String,
    pub expr: PplExpr,
    pub span: Span,
}

/// Aggregate expression inside `stats` / `eventstats` / `streamstats`.
#[derive(Debug, Clone, PartialEq)]
pub struct PplAggExpr {
    pub expr: PplExpr,
    pub alias: Option<String>,
    pub span: Span,
}

/// Group-by expression inside `stats` / `eventstats` / `streamstats`.
#[derive(Debug, Clone, PartialEq)]
pub struct PplGroupExpr {
    pub expr: PplExpr,
    pub alias: Option<String>,
    pub span: Span,
}

/// Sort key inside `sort`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortKey {
    pub field: String,
    pub descending: bool,
    pub span: Span,
}

/// Mode for `fillnull`.
#[derive(Debug, Clone, PartialEq)]
pub enum FillNullMode {
    /// `fillnull with <value> in <fields...>` or `fillnull value=<value> <fields...>`
    WithFields { value: PplExpr, fields: Vec<String> },
    /// `fillnull using <field1>=<val1>, <field2>=<val2>, ...`
    UsingMappings(Vec<(String, PplExpr)>),
}

/// Mode for `rex`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RexMode {
    Extract,
    Sed,
}

/// Clustering algorithm for `patterns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternsMethod {
    SimplePattern,
    Brain,
}

/// Join type for `join`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PplJoinType {
    Inner,
    Left,
    Outer,
    Right,
    Semi,
    Anti,
}

/// Target of a `join` command.
#[derive(Debug, Clone, PartialEq)]
pub enum JoinTarget {
    Index(String),
    Subsearch(Box<PplQuery>),
}

/// Output mode for `lookup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupOutputMode {
    Replace,
    Append,
}

/// Literal values in PPL expressions.
#[derive(Debug, Clone, PartialEq)]
pub enum PplLiteral {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Duration(i64, DurationUnit),
}

/// Binary operators in PPL expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PplBinaryOp {
    Or,
    And,
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Like,
}

/// Unary operators in PPL expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PplUnaryOp {
    Not,
    Neg,
    Pos,
}

/// PPL expression AST node.
#[derive(Debug, Clone, PartialEq)]
pub enum PplExpr {
    Literal(PplLiteral, Span),
    Field(String, Span),
    Unary {
        op: PplUnaryOp,
        expr: Box<PplExpr>,
        span: Span,
    },
    Binary {
        op: PplBinaryOp,
        left: Box<PplExpr>,
        right: Box<PplExpr>,
        span: Span,
    },
    Call {
        name: String,
        args: Vec<PplExpr>,
        span: Span,
    },
    /// `span(field, interval)`
    Span {
        field: String,
        interval: Box<PplExpr>,
        span: Span,
    },
    /// `[a, b, c]` array literal.
    Array {
        elements: Vec<PplExpr>,
        span: Span,
    },
    /// `<expr> [not] in (<val1>, <val2>, ...)`
    InList {
        expr: Box<PplExpr>,
        negated: bool,
        values: Vec<PplExpr>,
        span: Span,
    },
    /// `<expr> [not] in [ search source=... | ... ]`
    InSubsearch {
        expr: Box<PplExpr>,
        negated: bool,
        subsearch: Box<PplQuery>,
        span: Span,
    },
    /// `<expr> is [not] null`
    IsNull {
        expr: Box<PplExpr>,
        negated: bool,
        span: Span,
    },
    /// Nested subsearch expression `[ search source=... | ... ]`
    Subsearch(Box<PplQuery>, Span),
}

impl PplExpr {
    /// Returns the source [`Span`] of this expression.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Literal(_, s)
            | Self::Field(_, s)
            | Self::Unary { span: s, .. }
            | Self::Binary { span: s, .. }
            | Self::Call { span: s, .. }
            | Self::Span { span: s, .. }
            | Self::Array { span: s, .. }
            | Self::InList { span: s, .. }
            | Self::InSubsearch { span: s, .. }
            | Self::IsNull { span: s, .. }
            | Self::Subsearch(_, s) => *s,
        }
    }
}
