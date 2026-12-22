//! Typed logical IR lowering and semantic validation for OpenSearch 3.10.1 SQL.

use std::collections::{BTreeMap, BTreeSet};

use super::ast::{
    BinaryOp, DataType, Expr, JoinKind, Literal, NullsOrder, SelectItem, SelectStmt, SetOperator,
    SortDir, Statement, TableRef, UnaryOp,
};
use super::error::{Span, SqlError};

/// Expression cardinality classification used by the planner and execution layer
/// to distinguish scalar projections from projection-driven multi-valued expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrValueCard {
    /// Produces at most one value per input row.
    Scalar,
    /// May produce multiple values per input row (e.g. `NESTED(...)`, array projections,
    /// or schema-hinted multi-valued fields).
    MultiValued,
}

impl IrValueCard {
    /// Combines two cardinalities, promoting to [`Self::MultiValued`] if either operand is multi-valued.
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::MultiValued, _) | (_, Self::MultiValued) => Self::MultiValued,
            (Self::Scalar, Self::Scalar) => Self::Scalar,
        }
    }
}

/// OpenSearch full-text search function variant lowered into the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullTextKind {
    /// `MATCH(field, query [, options...])`
    Match,
    /// `MATCH_PHRASE(field, query [, options...])`
    MatchPhrase,
    /// `MATCH_PHRASE_PREFIX(field, query [, options...])`
    MatchPhrasePrefix,
    /// `MULTI_MATCH(fields, query [, options...])`
    MultiMatch,
    /// `QUERY(query_string [, options...])`
    QueryString,
    /// `SIMPLE_QUERY_STRING(fields, query [, options...])`
    SimpleQueryString,
}

/// Standard SQL/OpenSearch aggregate function identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AggFunc {
    /// `COUNT`
    Count,
    /// `SUM`
    Sum,
    /// `AVG`
    Avg,
    /// `MIN`
    Min,
    /// `MAX`
    Max,
    /// `PERCENTILE`
    Percentile,
    /// `STDDEV_POP`
    StddevPop,
    /// `VAR_POP`
    VarPop,
}

impl AggFunc {
    /// Resolves an aggregate function name case-insensitively.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_uppercase().as_str() {
            "COUNT" => Some(Self::Count),
            "SUM" => Some(Self::Sum),
            "AVG" => Some(Self::Avg),
            "MIN" => Some(Self::Min),
            "MAX" => Some(Self::Max),
            "PERCENTILE" => Some(Self::Percentile),
            "STDDEV_POP" => Some(Self::StddevPop),
            "VAR_POP" => Some(Self::VarPop),
            _ => None,
        }
    }
}

/// Typed logical IR expression with explicit scalar vs multi-valued classification.
#[derive(Debug, Clone, PartialEq)]
pub enum IrExpr {
    /// Constant literal value.
    Literal(Literal),
    /// Field reference with classified cardinality.
    Column {
        /// Dotted or simple field name.
        name: String,
        /// Scalar vs multi-valued classification.
        cardinality: IrValueCard,
    },
    /// Relevance score pseudo-function (`SCORE()`, `SCORE(expr)`, `_SCORE()`).
    Score {
        /// Optional scoring argument expression.
        boost_expr: Option<Box<IrExpr>>,
    },
    /// OpenSearch full-text query function.
    FullText {
        /// Full-text function variant.
        kind: FullTextKind,
        /// Target field(s); empty for `QUERY(...)`.
        fields: Vec<String>,
        /// Query text literal.
        query: String,
        /// Optional `key=value` options.
        options: Vec<(String, Literal)>,
    },
    /// `NESTED(path, field)` or `NESTED(field)` projection/predicate expression.
    Nested {
        /// Explicit nested object path, when supplied.
        path: Option<String>,
        /// Target nested field path.
        field: String,
        /// Always [`IrValueCard::MultiValued`] for nested projections.
        cardinality: IrValueCard,
    },
    /// Aggregate function invocation (`COUNT`, `SUM`, `AVG`, ...).
    Aggregate {
        /// Aggregate function kind.
        func: AggFunc,
        /// `true` for `COUNT(DISTINCT x)`.
        distinct: bool,
        /// `true` for `COUNT(*)`.
        wildcard: bool,
        /// Argument expressions.
        args: Vec<IrExpr>,
    },
    /// Unary prefix operation.
    UnaryOp {
        /// Operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<IrExpr>,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// Binary infix operation.
    BinaryOp {
        /// Operator.
        op: BinaryOp,
        /// Left operand.
        left: Box<IrExpr>,
        /// Right operand.
        right: Box<IrExpr>,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// `expr IS [NOT] NULL`.
    IsNull {
        /// Operand expression.
        expr: Box<IrExpr>,
        /// `true` for `IS NOT NULL`.
        negated: bool,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// `expr [NOT] IN (list...)`.
    InList {
        /// Tested expression.
        expr: Box<IrExpr>,
        /// Candidate expressions.
        list: Vec<IrExpr>,
        /// `true` for `NOT IN`.
        negated: bool,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// `expr [NOT] IN (SELECT ...)`.
    InSubquery {
        /// Tested expression.
        expr: Box<IrExpr>,
        /// Lowered subquery plan.
        plan: Box<LogicalPlan>,
        /// `true` for `NOT IN`.
        negated: bool,
    },
    /// `[NOT] EXISTS (SELECT ...)`.
    Exists {
        /// Lowered subquery plan.
        plan: Box<LogicalPlan>,
        /// `true` for `NOT EXISTS`.
        negated: bool,
    },
    /// `expr [NOT] BETWEEN low AND high`.
    Between {
        /// Tested expression.
        expr: Box<IrExpr>,
        /// Lower bound.
        low: Box<IrExpr>,
        /// Upper bound.
        high: Box<IrExpr>,
        /// `true` for `NOT BETWEEN`.
        negated: bool,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// `expr [NOT] LIKE|ILIKE pattern`.
    Like {
        /// Tested expression.
        expr: Box<IrExpr>,
        /// Pattern expression.
        pattern: Box<IrExpr>,
        /// `true` for `NOT LIKE`.
        negated: bool,
        /// `true` for `ILIKE`.
        case_insensitive: bool,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// `CASE ... END` conditional expression.
    Case {
        /// Optional scrutinee.
        operand: Option<Box<IrExpr>>,
        /// `(condition, result)` branches.
        when_then: Vec<(IrExpr, IrExpr)>,
        /// Optional `ELSE` expression.
        else_expr: Option<Box<IrExpr>>,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// `CAST(expr AS type)`.
    Cast {
        /// Source expression.
        expr: Box<IrExpr>,
        /// Target type.
        data_type: DataType,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// Scalar / date / string / math function call.
    FunctionCall {
        /// Canonical upper-case function name.
        name: String,
        /// Lowered argument expressions.
        args: Vec<IrExpr>,
        /// Propagated cardinality.
        cardinality: IrValueCard,
    },
    /// Array literal / expression.
    Array(Vec<IrExpr>),
    /// Scalar subquery expression.
    Subquery(Box<LogicalPlan>),
    /// Wildcard marker used in `SELECT *` projections.
    Wildcard,
    /// Qualified wildcard marker used in `SELECT alias.*` projections.
    QualifiedWildcard(String),
}

impl IrExpr {
    /// Returns whether this expression evaluates to a scalar or multi-valued result.
    #[must_use]
    pub fn cardinality(&self) -> IrValueCard {
        match self {
            Self::Literal(_)
            | Self::Score { .. }
            | Self::FullText { .. }
            | Self::Aggregate { .. }
            | Self::InSubquery { .. }
            | Self::Exists { .. }
            | Self::Subquery(_)
            | Self::Wildcard
            | Self::QualifiedWildcard(_) => IrValueCard::Scalar,
            Self::Column { cardinality, .. }
            | Self::Nested { cardinality, .. }
            | Self::UnaryOp { cardinality, .. }
            | Self::BinaryOp { cardinality, .. }
            | Self::IsNull { cardinality, .. }
            | Self::InList { cardinality, .. }
            | Self::Between { cardinality, .. }
            | Self::Like { cardinality, .. }
            | Self::Case { cardinality, .. }
            | Self::Cast { cardinality, .. }
            | Self::FunctionCall { cardinality, .. } => *cardinality,
            Self::Array(_) => IrValueCard::MultiValued,
        }
    }

    /// Formats this expression into OpenSearch's canonical SQL schema `name` representation.
    #[must_use]
    pub fn canonical_sql_name(&self) -> String {
        match self {
            Self::Literal(lit) => format_sql_literal(lit),
            Self::Column { name, .. } => name.clone(),
            Self::Score { boost_expr } => match boost_expr {
                Some(expr) => format!("SCORE({})", expr.canonical_sql_name()),
                None => "SCORE()".to_owned(),
            },
            Self::FullText {
                kind,
                fields,
                query,
                options,
            } => {
                let func = match kind {
                    FullTextKind::Match => "MATCH",
                    FullTextKind::MatchPhrase => "MATCH_PHRASE",
                    FullTextKind::MatchPhrasePrefix => "MATCH_PHRASE_PREFIX",
                    FullTextKind::MultiMatch => "MULTI_MATCH",
                    FullTextKind::QueryString => "QUERY",
                    FullTextKind::SimpleQueryString => "SIMPLE_QUERY_STRING",
                };
                let mut args = Vec::new();
                if fields.len() == 1 {
                    args.push(fields[0].clone());
                } else if !fields.is_empty() {
                    args.push(format!("[{}]", fields.join(", ")));
                }
                args.push(format_sql_string(query));
                for (key, value) in options {
                    args.push(format!("{key}={}", format_sql_literal(value)));
                }
                format!("{func}({})", args.join(", "))
            }
            Self::Nested { path, field, .. } => match path {
                Some(path) => format!(
                    "NESTED({}, {})",
                    path,
                    field.strip_prefix(&format!("{path}.")).unwrap_or(field)
                ),
                None => format!("NESTED({field})"),
            },
            Self::Aggregate {
                func,
                distinct,
                wildcard,
                args,
            } => {
                let name = match func {
                    AggFunc::Count => "COUNT",
                    AggFunc::Sum => "SUM",
                    AggFunc::Avg => "AVG",
                    AggFunc::Min => "MIN",
                    AggFunc::Max => "MAX",
                    AggFunc::Percentile => "PERCENTILE",
                    AggFunc::StddevPop => "STDDEV_POP",
                    AggFunc::VarPop => "VAR_POP",
                };
                let distinct = if *distinct { "DISTINCT " } else { "" };
                if *wildcard && args.is_empty() {
                    format!("{name}({distinct}*)")
                } else {
                    let rendered = args
                        .iter()
                        .map(Self::canonical_sql_name)
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{name}({distinct}{rendered})")
                }
            }
            Self::UnaryOp { op, expr, .. } => {
                let inner = expr.canonical_sql_name();
                match op {
                    UnaryOp::Neg => format!("-{inner}"),
                    UnaryOp::Pos => inner,
                    UnaryOp::Not => format!("NOT {inner}"),
                }
            }
            Self::BinaryOp {
                op, left, right, ..
            } => {
                let op = match op {
                    BinaryOp::Add => "+",
                    BinaryOp::Sub => "-",
                    BinaryOp::Mul => "*",
                    BinaryOp::Div => "/",
                    BinaryOp::Mod => "%",
                    BinaryOp::Concat => "||",
                    BinaryOp::Eq => "=",
                    BinaryOp::NotEq => "<>",
                    BinaryOp::Lt => "<",
                    BinaryOp::LtEq => "<=",
                    BinaryOp::Gt => ">",
                    BinaryOp::GtEq => ">=",
                    BinaryOp::And => "AND",
                    BinaryOp::Or => "OR",
                    BinaryOp::Regexp => "REGEXP",
                };
                format!(
                    "{} {op} {}",
                    left.canonical_sql_name(),
                    right.canonical_sql_name()
                )
            }
            Self::IsNull { expr, negated, .. } => format!(
                "{} IS {}NULL",
                expr.canonical_sql_name(),
                if *negated { "NOT " } else { "" }
            ),
            Self::InList {
                expr,
                list,
                negated,
                ..
            } => format!(
                "{} {}IN ({})",
                expr.canonical_sql_name(),
                if *negated { "NOT " } else { "" },
                list.iter()
                    .map(Self::canonical_sql_name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::InSubquery { expr, negated, .. } => format!(
                "{} {}IN (SELECT ...)",
                expr.canonical_sql_name(),
                if *negated { "NOT " } else { "" }
            ),
            Self::Exists { negated, .. } => {
                format!("{}EXISTS (SELECT ...)", if *negated { "NOT " } else { "" })
            }
            Self::Between {
                expr,
                low,
                high,
                negated,
                ..
            } => format!(
                "{} {}BETWEEN {} AND {}",
                expr.canonical_sql_name(),
                if *negated { "NOT " } else { "" },
                low.canonical_sql_name(),
                high.canonical_sql_name()
            ),
            Self::Like {
                expr,
                pattern,
                negated,
                case_insensitive,
                ..
            } => format!(
                "{} {}{} {}",
                expr.canonical_sql_name(),
                if *negated { "NOT " } else { "" },
                if *case_insensitive { "ILIKE" } else { "LIKE" },
                pattern.canonical_sql_name()
            ),
            Self::Case {
                operand,
                when_then,
                else_expr,
                ..
            } => {
                let mut out = String::from("CASE");
                if let Some(op) = operand {
                    out.push(' ');
                    out.push_str(&op.canonical_sql_name());
                }
                for (cond, result) in when_then {
                    out.push_str(" WHEN ");
                    out.push_str(&cond.canonical_sql_name());
                    out.push_str(" THEN ");
                    out.push_str(&result.canonical_sql_name());
                }
                if let Some(el) = else_expr {
                    out.push_str(" ELSE ");
                    out.push_str(&el.canonical_sql_name());
                }
                out.push_str(" END");
                out
            }
            Self::Cast {
                expr, data_type, ..
            } => {
                let ty = match data_type {
                    DataType::Integer => "INTEGER",
                    DataType::Long => "LONG",
                    DataType::Float => "FLOAT",
                    DataType::Double => "DOUBLE",
                    DataType::Boolean => "BOOLEAN",
                    DataType::Keyword => "KEYWORD",
                    DataType::Text => "TEXT",
                    DataType::Date => "DATE",
                    DataType::Timestamp => "TIMESTAMP",
                    DataType::Ip => "IP",
                    DataType::Varchar => "VARCHAR",
                    DataType::String => "STRING",
                    DataType::Custom(name) => name.as_str(),
                };
                format!("CAST({} AS {ty})", expr.canonical_sql_name())
            }
            Self::FunctionCall { name, args, .. } => {
                let rendered = args
                    .iter()
                    .map(Self::canonical_sql_name)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{name}({rendered})")
            }
            Self::Array(items) => {
                let rendered = items
                    .iter()
                    .map(Self::canonical_sql_name)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{rendered}]")
            }
            Self::Subquery(_) => "(SELECT ...)".to_owned(),
            Self::Wildcard => "*".to_owned(),
            Self::QualifiedWildcard(qual) => format!("{qual}.*"),
        }
    }
}

fn format_sql_string(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

fn format_sql_literal(lit: &Literal) -> String {
    match lit {
        Literal::Null => "NULL".to_owned(),
        Literal::Bool(true) => "TRUE".to_owned(),
        Literal::Bool(false) => "FALSE".to_owned(),
        Literal::Int(value) => value.to_string(),
        Literal::Float(value) => value.to_string(),
        Literal::String(value) => format_sql_string(value),
    }
}

/// Output projection item in [`LogicalPlan::Project`].
#[derive(Debug, Clone, PartialEq)]
pub struct IrProjection {
    /// Lowered expression.
    pub expr: IrExpr,
    /// Explicit alias, if provided.
    pub alias: Option<String>,
    /// Resolved output column name.
    pub output_name: String,
    /// Source text of the expression as the user wrote it, when known.
    pub source_text: Option<String>,
    /// Classified cardinality of this projection.
    pub cardinality: IrValueCard,
}

/// Sort specification in [`LogicalPlan::Sort`].
#[derive(Debug, Clone, PartialEq)]
pub struct IrSortItem {
    /// Sort expression.
    pub expr: IrExpr,
    /// Direction.
    pub dir: SortDir,
    /// Optional null ordering.
    pub nulls: Option<NullsOrder>,
}

/// Typed logical query plan lowered from a parsed OpenSearch SQL AST.
#[derive(Debug, Clone, PartialEq)]
pub enum LogicalPlan {
    /// OpenSearch index scan with pushed-down required field list.
    Scan {
        /// Index name or wildcard pattern (e.g. `logs-2026-*`).
        index_pattern: String,
        /// Optional relation alias.
        alias: Option<String>,
        /// Deduplicated, sorted required fields (`["*"]` when wildcard projection is used).
        required_fields: Vec<String>,
    },
    /// Derived subquery source scan.
    SubqueryScan {
        /// Inner query plan.
        input: Box<LogicalPlan>,
        /// Optional relation alias.
        alias: Option<String>,
    },
    /// Constant relation for queries without `FROM` (e.g. `SELECT 1`).
    EmptyRelation,
    /// Unnest operator emitted for `NESTED(path, field)` references.
    NestedUnnest {
        /// Input relation.
        input: Box<LogicalPlan>,
        /// Nested object path.
        path: String,
        /// Referenced nested field names under `path`.
        fields: Vec<String>,
    },
    /// Filter operator (`WHERE` or `HAVING`).
    Filter {
        /// Input plan.
        input: Box<LogicalPlan>,
        /// Filter predicate.
        predicate: IrExpr,
    },
    /// Binary join operator.
    Join {
        /// Join kind.
        kind: JoinKind,
        /// Left input plan.
        left: Box<LogicalPlan>,
        /// Right input plan.
        right: Box<LogicalPlan>,
        /// Optional join predicate.
        on: Option<IrExpr>,
    },
    /// Aggregation operator (`GROUP BY` and/or aggregate functions).
    Aggregate {
        /// Input plan.
        input: Box<LogicalPlan>,
        /// Grouping key expressions.
        group_by: Vec<IrExpr>,
        /// Collected aggregate expressions.
        aggs: Vec<IrExpr>,
    },
    /// Projection operator (`SELECT`).
    Project {
        /// Input plan.
        input: Box<LogicalPlan>,
        /// Projected columns/expressions.
        exprs: Vec<IrProjection>,
        /// `SELECT DISTINCT`.
        distinct: bool,
    },
    /// Sort operator (`ORDER BY`).
    Sort {
        /// Input plan.
        input: Box<LogicalPlan>,
        /// Sort items.
        items: Vec<IrSortItem>,
    },
    /// Limit/Offset operator.
    Limit {
        /// Input plan.
        input: Box<LogicalPlan>,
        /// Maximum rows to return.
        limit: Option<u64>,
        /// Rows to skip before returning results.
        offset: Option<u64>,
    },
    /// Set union operator (`UNION` / `UNION ALL`).
    Union {
        /// Left plan.
        left: Box<LogicalPlan>,
        /// Right plan.
        right: Box<LogicalPlan>,
        /// `true` for `UNION ALL`.
        all: bool,
    },
    /// `SHOW TABLES [LIKE <pattern>]`.
    ShowTables {
        /// Optional pattern filter.
        pattern: Option<String>,
    },
    /// `DESCRIBE TABLES [LIKE <pattern>]` or `DESCRIBE <index>`.
    DescribeTables {
        /// Optional index name or pattern.
        pattern: Option<String>,
    },
    /// `EXPLAIN <plan>`.
    Explain(Box<LogicalPlan>),
}

/// Optional schema hints supplied during SQL-to-IR lowering.
#[derive(Debug, Clone, Default)]
pub struct IrContext {
    /// Fields known from index mappings to be multi-valued (arrays/nested).
    pub multi_valued_fields: BTreeSet<String>,
}

impl IrContext {
    /// Creates an empty [`IrContext`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks a field name as multi-valued for cardinality classification.
    #[must_use]
    pub fn with_multi_valued_field(mut self, field: impl Into<String>) -> Self {
        self.multi_valued_fields.insert(field.into());
        self
    }

    fn field_cardinality(&self, name: &str) -> IrValueCard {
        if self.multi_valued_fields.contains(name) {
            IrValueCard::MultiValued
        } else {
            IrValueCard::Scalar
        }
    }
}

/// Lowers a parsed [`Statement`] into a typed [`LogicalPlan`] with default context.
pub fn lower_statement(stmt: &Statement) -> Result<LogicalPlan, SqlError> {
    lower_statement_with_context(stmt, &IrContext::default())
}

/// Lowers a parsed [`Statement`] into a typed [`LogicalPlan`] using `ctx` for mapping hints.
pub fn lower_statement_with_context(
    stmt: &Statement,
    ctx: &IrContext,
) -> Result<LogicalPlan, SqlError> {
    match stmt {
        Statement::Select(select) => lower_select(select, ctx),
        Statement::SetOp { op, left, right } => {
            let left_plan = lower_statement_with_context(left, ctx)?;
            let right_plan = lower_statement_with_context(right, ctx)?;
            Ok(LogicalPlan::Union {
                left: Box::new(left_plan),
                right: Box::new(right_plan),
                all: *op == SetOperator::UnionAll,
            })
        }
        Statement::ShowTables { like } => Ok(LogicalPlan::ShowTables {
            pattern: like.clone(),
        }),
        Statement::DescribeTables { pattern, .. } => Ok(LogicalPlan::DescribeTables {
            pattern: pattern.clone(),
        }),
        Statement::Explain(inner) => {
            let plan = lower_statement_with_context(inner, ctx)?;
            Ok(LogicalPlan::Explain(Box::new(plan)))
        }
    }
}

struct SelectCollector<'a> {
    ctx: &'a IrContext,
    required_fields: BTreeSet<String>,
    has_wildcard: bool,
    nested_paths: BTreeMap<String, BTreeSet<String>>,
    agg_exprs: Vec<IrExpr>,
}

impl<'a> SelectCollector<'a> {
    fn new(ctx: &'a IrContext) -> Self {
        Self {
            ctx,
            required_fields: BTreeSet::new(),
            has_wildcard: false,
            nested_paths: BTreeMap::new(),
            agg_exprs: Vec::new(),
        }
    }

    fn record_field(&mut self, name: &str) {
        self.required_fields.insert(name.to_owned());
    }

    fn record_nested(&mut self, path: &str, field: &str) {
        self.nested_paths
            .entry(path.to_owned())
            .or_default()
            .insert(field.to_owned());
    }

    fn finish_required_fields(&self) -> Vec<String> {
        if self.has_wildcard {
            vec!["*".to_owned()]
        } else {
            self.required_fields.iter().cloned().collect()
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<IrExpr, SqlError> {
        match expr {
            Expr::Literal(lit) => Ok(IrExpr::Literal(lit.clone())),
            Expr::Identifier(name) => {
                self.record_field(name);
                Ok(IrExpr::Column {
                    name: name.clone(),
                    cardinality: self.ctx.field_cardinality(name),
                })
            }
            Expr::Array(items) => {
                let mut lowered = Vec::with_capacity(items.len());
                for item in items {
                    lowered.push(self.lower_expr(item)?);
                }
                Ok(IrExpr::Array(lowered))
            }
            Expr::UnaryOp { op, expr } => {
                let inner = self.lower_expr(expr)?;
                let cardinality = inner.cardinality();
                Ok(IrExpr::UnaryOp {
                    op: *op,
                    expr: Box::new(inner),
                    cardinality,
                })
            }
            Expr::BinaryOp { op, left, right } => {
                let l = self.lower_expr(left)?;
                let r = self.lower_expr(right)?;
                let cardinality = l.cardinality().combine(r.cardinality());
                Ok(IrExpr::BinaryOp {
                    op: *op,
                    left: Box::new(l),
                    right: Box::new(r),
                    cardinality,
                })
            }
            Expr::IsNull { expr, negated } => {
                let inner = self.lower_expr(expr)?;
                let cardinality = inner.cardinality();
                Ok(IrExpr::IsNull {
                    expr: Box::new(inner),
                    negated: *negated,
                    cardinality,
                })
            }
            Expr::InList {
                expr,
                list,
                negated,
            } => {
                let lhs = self.lower_expr(expr)?;
                let mut card = lhs.cardinality();
                let mut lowered_list = Vec::with_capacity(list.len());
                for item in list {
                    let li = self.lower_expr(item)?;
                    card = card.combine(li.cardinality());
                    lowered_list.push(li);
                }
                Ok(IrExpr::InList {
                    expr: Box::new(lhs),
                    list: lowered_list,
                    negated: *negated,
                    cardinality: card,
                })
            }
            Expr::InSubquery {
                expr,
                query,
                negated,
            } => {
                let lhs = self.lower_expr(expr)?;
                let plan = lower_statement_with_context(query, self.ctx)?;
                Ok(IrExpr::InSubquery {
                    expr: Box::new(lhs),
                    plan: Box::new(plan),
                    negated: *negated,
                })
            }
            Expr::Exists { query, negated } => {
                let plan = lower_statement_with_context(query, self.ctx)?;
                Ok(IrExpr::Exists {
                    plan: Box::new(plan),
                    negated: *negated,
                })
            }
            Expr::Between {
                expr,
                low,
                high,
                negated,
            } => {
                let e = self.lower_expr(expr)?;
                let lo = self.lower_expr(low)?;
                let hi = self.lower_expr(high)?;
                let cardinality = e
                    .cardinality()
                    .combine(lo.cardinality())
                    .combine(hi.cardinality());
                Ok(IrExpr::Between {
                    expr: Box::new(e),
                    low: Box::new(lo),
                    high: Box::new(hi),
                    negated: *negated,
                    cardinality,
                })
            }
            Expr::Like {
                expr,
                pattern,
                negated,
                case_insensitive,
            } => {
                let e = self.lower_expr(expr)?;
                let p = self.lower_expr(pattern)?;
                let cardinality = e.cardinality().combine(p.cardinality());
                Ok(IrExpr::Like {
                    expr: Box::new(e),
                    pattern: Box::new(p),
                    negated: *negated,
                    case_insensitive: *case_insensitive,
                    cardinality,
                })
            }
            Expr::Case {
                operand,
                when_then,
                else_expr,
            } => {
                let mut card = IrValueCard::Scalar;
                let op_ir = match operand {
                    Some(op) => {
                        let lowered = self.lower_expr(op)?;
                        card = card.combine(lowered.cardinality());
                        Some(Box::new(lowered))
                    }
                    None => None,
                };
                let mut branches = Vec::with_capacity(when_then.len());
                for (cond, res) in when_then {
                    let c = self.lower_expr(cond)?;
                    let r = self.lower_expr(res)?;
                    card = card.combine(c.cardinality()).combine(r.cardinality());
                    branches.push((c, r));
                }
                let else_ir = match else_expr {
                    Some(el) => {
                        let lowered = self.lower_expr(el)?;
                        card = card.combine(lowered.cardinality());
                        Some(Box::new(lowered))
                    }
                    None => None,
                };
                Ok(IrExpr::Case {
                    operand: op_ir,
                    when_then: branches,
                    else_expr: else_ir,
                    cardinality: card,
                })
            }
            Expr::Cast { expr, data_type } => {
                let inner = self.lower_expr(expr)?;
                let cardinality = inner.cardinality();
                Ok(IrExpr::Cast {
                    expr: Box::new(inner),
                    data_type: data_type.clone(),
                    cardinality,
                })
            }
            Expr::FunctionCall {
                name,
                distinct,
                wildcard,
                args,
                span,
            } => self.lower_function_call(name, *distinct, *wildcard, args, *span),
            Expr::NamedArg { name, .. } => Err(SqlError::semantic(
                format!("Named argument `{name}` is only valid inside function option lists"),
                None,
                None,
            )),
            Expr::Subquery(query) => {
                let plan = lower_statement_with_context(query, self.ctx)?;
                Ok(IrExpr::Subquery(Box::new(plan)))
            }
        }
    }

    fn lower_function_call(
        &mut self,
        name: &str,
        distinct: bool,
        wildcard: bool,
        args: &[Expr],
        span: Span,
    ) -> Result<IrExpr, SqlError> {
        let upper = name.to_ascii_uppercase();

        match upper.as_str() {
            "SCORE" | "_SCORE" => {
                if distinct || wildcard || args.len() > 1 {
                    return Err(SqlError::semantic_at(
                        format!("{upper}() accepts 0 or 1 argument"),
                        span,
                    ));
                }
                let boost_expr = match args.first() {
                    Some(arg) => Some(Box::new(self.lower_expr(arg)?)),
                    None => None,
                };
                return Ok(IrExpr::Score { boost_expr });
            }
            "MATCH" | "MATCH_PHRASE" | "MATCH_PHRASE_PREFIX" => {
                let kind = match upper.as_str() {
                    "MATCH" => FullTextKind::Match,
                    "MATCH_PHRASE" => FullTextKind::MatchPhrase,
                    _ => FullTextKind::MatchPhrasePrefix,
                };
                return self.lower_field_and_query_fulltext(kind, &upper, args, span);
            }
            "MULTI_MATCH" | "SIMPLE_QUERY_STRING" => {
                let kind = if upper == "MULTI_MATCH" {
                    FullTextKind::MultiMatch
                } else {
                    FullTextKind::SimpleQueryString
                };
                return self.lower_multi_field_fulltext(kind, &upper, args, span);
            }
            "QUERY" => {
                return self.lower_query_string_fulltext(args, span);
            }
            "NESTED" => {
                return self.lower_nested(args, span);
            }
            _ => {}
        }

        if let Some(func) = AggFunc::from_name(&upper) {
            let mut lowered_args = Vec::with_capacity(args.len());
            for arg in args {
                lowered_args.push(self.lower_expr(arg)?);
            }
            let agg = IrExpr::Aggregate {
                func,
                distinct,
                wildcard,
                args: lowered_args,
            };
            self.agg_exprs.push(agg.clone());
            return Ok(agg);
        }

        let mut card = IrValueCard::Scalar;
        let mut lowered_args = Vec::with_capacity(args.len());
        for arg in args {
            let la = self.lower_expr(arg)?;
            card = card.combine(la.cardinality());
            lowered_args.push(la);
        }
        Ok(IrExpr::FunctionCall {
            name: upper,
            args: lowered_args,
            cardinality: card,
        })
    }

    fn lower_field_and_query_fulltext(
        &mut self,
        kind: FullTextKind,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<IrExpr, SqlError> {
        let (positional, options) = split_function_args(args, span)?;
        if positional.len() != 2 {
            return Err(SqlError::semantic_at(
                format!(
                    "{name}(field, query [, options...]) requires exactly 2 positional arguments"
                ),
                span,
            ));
        }
        let field = extract_field_name(positional[0], name, span)?;
        let query = extract_string_literal(positional[1], name, span)?;
        self.record_field(&field);
        Ok(IrExpr::FullText {
            kind,
            fields: vec![field],
            query,
            options,
        })
    }

    fn lower_multi_field_fulltext(
        &mut self,
        kind: FullTextKind,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<IrExpr, SqlError> {
        let (positional, options) = split_function_args(args, span)?;
        if positional.len() != 2 {
            return Err(SqlError::semantic_at(
                format!(
                    "{name}(fields, query [, options...]) requires exactly 2 positional arguments"
                ),
                span,
            ));
        }
        let fields = match positional[0] {
            Expr::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let f = extract_field_name(item, name, span)?;
                    self.record_field(&f);
                    out.push(f);
                }
                if out.is_empty() {
                    return Err(SqlError::semantic_at(
                        format!("{name} field list cannot be empty"),
                        span,
                    ));
                }
                out
            }
            other => {
                let f = extract_field_name(other, name, span)?;
                self.record_field(&f);
                vec![f]
            }
        };
        let query = extract_string_literal(positional[1], name, span)?;
        Ok(IrExpr::FullText {
            kind,
            fields,
            query,
            options,
        })
    }

    fn lower_query_string_fulltext(
        &mut self,
        args: &[Expr],
        span: Span,
    ) -> Result<IrExpr, SqlError> {
        let (positional, options) = split_function_args(args, span)?;
        if positional.len() != 1 {
            return Err(SqlError::semantic_at(
                "QUERY(query_string [, options...]) requires exactly 1 positional argument",
                span,
            ));
        }
        let query = extract_string_literal(positional[0], "QUERY", span)?;
        Ok(IrExpr::FullText {
            kind: FullTextKind::QueryString,
            fields: Vec::new(),
            query,
            options,
        })
    }

    fn lower_nested(&mut self, args: &[Expr], span: Span) -> Result<IrExpr, SqlError> {
        match args {
            [field_expr] => {
                let field = extract_field_name(field_expr, "NESTED", span)?;
                let derived_path = field
                    .rsplit_once('.')
                    .map(|(prefix, _)| prefix.to_owned())
                    .unwrap_or_else(|| field.clone());
                self.record_field(&field);
                self.record_nested(&derived_path, &field);
                Ok(IrExpr::Nested {
                    path: Some(derived_path),
                    field,
                    cardinality: IrValueCard::MultiValued,
                })
            }
            [path_expr, field_expr] => {
                let path = extract_field_name(path_expr, "NESTED", span)?;
                let field = extract_field_name(field_expr, "NESTED", span)?;
                self.record_field(&field);
                self.record_nested(&path, &field);
                Ok(IrExpr::Nested {
                    path: Some(path),
                    field,
                    cardinality: IrValueCard::MultiValued,
                })
            }
            _ => Err(SqlError::semantic_at(
                "NESTED accepts 1 or 2 arguments: NESTED([path,] field)",
                span,
            )),
        }
    }
}

type SplitArgs<'a> = (Vec<&'a Expr>, Vec<(String, Literal)>);

fn split_function_args(args: &[Expr], span: Span) -> Result<SplitArgs<'_>, SqlError> {
    let mut positional = Vec::new();
    let mut options = Vec::new();
    for arg in args {
        match arg {
            Expr::NamedArg { name, value } => match value.as_ref() {
                Expr::Literal(lit) => options.push((name.clone(), lit.clone())),
                _ => {
                    return Err(SqlError::semantic_at(
                        format!("Option `{name}` must be a literal value"),
                        span,
                    ));
                }
            },
            other => {
                if !options.is_empty() {
                    return Err(SqlError::semantic_at(
                        "Positional arguments cannot follow named options",
                        span,
                    ));
                }
                positional.push(other);
            }
        }
    }
    Ok((positional, options))
}

fn extract_field_name(expr: &Expr, func_name: &str, span: Span) -> Result<String, SqlError> {
    match expr {
        Expr::Identifier(s) | Expr::Literal(Literal::String(s)) => Ok(s.clone()),
        _ => Err(SqlError::semantic_at(
            format!("{func_name} expects a field identifier or string literal"),
            span,
        )),
    }
}

fn extract_string_literal(expr: &Expr, func_name: &str, span: Span) -> Result<String, SqlError> {
    match expr {
        Expr::Literal(Literal::String(s)) => Ok(s.clone()),
        _ => Err(SqlError::semantic_at(
            format!("{func_name} expects a string literal query argument"),
            span,
        )),
    }
}

fn lower_select(select: &SelectStmt, ctx: &IrContext) -> Result<LogicalPlan, SqlError> {
    // Validate LIMIT / OFFSET bounds first.
    let limit = match select.limit {
        Some(n) if n < 0 => {
            return Err(SqlError::semantic_at(
                format!("LIMIT must be non-negative, got {n}"),
                select.span,
            ));
        }
        Some(n) => Some(n as u64),
        None => None,
    };

    let offset = match select.offset {
        Some(n) if n < 0 => {
            return Err(SqlError::semantic_at(
                format!("OFFSET must be non-negative, got {n}"),
                select.span,
            ));
        }
        Some(n) => Some(n as u64),
        None => None,
    };

    let mut collector = SelectCollector::new(ctx);

    // Lower WHERE predicate.
    let where_ir = match &select.where_clause {
        Some(expr) => Some(collector.lower_expr(expr)?),
        None => None,
    };

    // Lower JOIN ON predicates.
    let mut lowered_joins = Vec::with_capacity(select.joins.len());
    for join in &select.joins {
        if join.kind == JoinKind::Cross && join.on.is_some() {
            return Err(SqlError::semantic_at(
                "CROSS JOIN cannot have an ON clause",
                join.span,
            ));
        }
        let on_ir = match &join.on {
            Some(expr) => Some(collector.lower_expr(expr)?),
            None => None,
        };
        lowered_joins.push((join.kind, &join.table, on_ir));
    }

    // Lower GROUP BY expressions.
    let mut group_by_ir = Vec::with_capacity(select.group_by.len());
    for expr in &select.group_by {
        group_by_ir.push(collector.lower_expr(expr)?);
    }

    // Lower projections and validate duplicate explicit aliases.
    let mut projections = Vec::with_capacity(select.projections.len());
    let mut seen_aliases = BTreeSet::new();
    for item in &select.projections {
        match item {
            SelectItem::Wildcard => {
                collector.has_wildcard = true;
                projections.push(IrProjection {
                    expr: IrExpr::Wildcard,
                    alias: None,
                    output_name: "*".to_owned(),
                    source_text: None,
                    cardinality: IrValueCard::Scalar,
                });
            }
            SelectItem::QualifiedWildcard(qual) => {
                collector.has_wildcard = true;
                projections.push(IrProjection {
                    expr: IrExpr::QualifiedWildcard(qual.clone()),
                    alias: None,
                    output_name: format!("{qual}.*"),
                    source_text: None,
                    cardinality: IrValueCard::Scalar,
                });
            }
            SelectItem::Expr {
                expr,
                alias,
                span,
                text,
            } => {
                let ir_expr = collector.lower_expr(expr)?;
                if let Some(a) = alias
                    && !seen_aliases.insert(a.to_ascii_lowercase())
                {
                    return Err(SqlError::semantic_at(
                        format!("Duplicate output alias `{a}`"),
                        *span,
                    ));
                }
                let output_name = alias
                    .clone()
                    .unwrap_or_else(|| derive_output_name(&ir_expr));
                let cardinality = ir_expr.cardinality();
                projections.push(IrProjection {
                    expr: ir_expr,
                    alias: alias.clone(),
                    output_name,
                    source_text: Some(text.clone()),
                    cardinality,
                });
            }
        }
    }

    // Lower HAVING predicate and validate aggregation semantics.
    let having_ir = match &select.having {
        Some(expr) => Some(collector.lower_expr(expr)?),
        None => None,
    };
    if having_ir.is_some() && group_by_ir.is_empty() && collector.agg_exprs.is_empty() {
        return Err(SqlError::semantic_at(
            "HAVING requires GROUP BY or an aggregate function",
            select.span,
        ));
    }

    // Lower ORDER BY items.
    let mut sort_items = Vec::with_capacity(select.order_by.len());
    for item in &select.order_by {
        sort_items.push(IrSortItem {
            expr: collector.lower_expr(&item.expr)?,
            dir: item.dir,
            nulls: item.nulls,
        });
    }

    // Build base scan / join tree with pushed-down required fields.
    let required_fields = collector.finish_required_fields();
    let mut plan = if select.from.is_empty() {
        LogicalPlan::EmptyRelation
    } else {
        let mut iter = select.from.iter();
        let first = iter.next().expect("checked non-empty");
        let mut acc = lower_table_ref(first, &required_fields, ctx)?;
        for extra in iter {
            let right = lower_table_ref(extra, &required_fields, ctx)?;
            acc = LogicalPlan::Join {
                kind: JoinKind::Cross,
                left: Box::new(acc),
                right: Box::new(right),
                on: None,
            };
        }
        acc
    };

    for (kind, table, on_ir) in lowered_joins {
        let right = lower_table_ref(table, &required_fields, ctx)?;
        plan = LogicalPlan::Join {
            kind,
            left: Box::new(plan),
            right: Box::new(right),
            on: on_ir,
        };
    }

    // Emit explicit NestedUnnest nodes for every nested path referenced.
    for (path, fields) in collector.nested_paths {
        plan = LogicalPlan::NestedUnnest {
            input: Box::new(plan),
            path,
            fields: fields.into_iter().collect(),
        };
    }

    if let Some(predicate) = where_ir {
        plan = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate,
        };
    }

    if !group_by_ir.is_empty() || !collector.agg_exprs.is_empty() {
        plan = LogicalPlan::Aggregate {
            input: Box::new(plan),
            group_by: group_by_ir,
            aggs: collector.agg_exprs,
        };
    }

    if let Some(predicate) = having_ir {
        plan = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate,
        };
    }

    plan = LogicalPlan::Project {
        input: Box::new(plan),
        exprs: projections,
        distinct: select.distinct,
    };

    if !sort_items.is_empty() {
        plan = LogicalPlan::Sort {
            input: Box::new(plan),
            items: sort_items,
        };
    }

    if limit.is_some() || offset.is_some() {
        plan = LogicalPlan::Limit {
            input: Box::new(plan),
            limit,
            offset,
        };
    }

    Ok(plan)
}

fn lower_table_ref(
    table: &TableRef,
    required_fields: &[String],
    ctx: &IrContext,
) -> Result<LogicalPlan, SqlError> {
    match table {
        TableRef::Index { name, alias, .. } => Ok(LogicalPlan::Scan {
            index_pattern: name.clone(),
            alias: alias.clone(),
            required_fields: required_fields.to_vec(),
        }),
        TableRef::Subquery { query, alias, .. } => {
            let input = lower_statement_with_context(query, ctx)?;
            Ok(LogicalPlan::SubqueryScan {
                input: Box::new(input),
                alias: alias.clone(),
            })
        }
    }
}

fn derive_output_name(expr: &IrExpr) -> String {
    match expr {
        IrExpr::Column { name, .. } => name.clone(),
        IrExpr::Score { .. } => "_score".to_owned(),
        IrExpr::Nested { field, .. } => field.clone(),
        IrExpr::Aggregate { func, .. } => format!("{func:?}").to_ascii_lowercase(),
        IrExpr::FunctionCall { name, .. } => name.to_ascii_lowercase(),
        IrExpr::FullText { kind, .. } => format!("{kind:?}").to_ascii_lowercase(),
        IrExpr::Wildcard => "*".to_owned(),
        IrExpr::QualifiedWildcard(q) => format!("{q}.*"),
        _ => "expr".to_owned(),
    }
}
