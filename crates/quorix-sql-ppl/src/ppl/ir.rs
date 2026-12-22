//! Typed logical IR lowering, semantic validation, and projection-driven
//! multi-value demand analysis for OpenSearch 3.10.1 PPL.

use std::collections::BTreeSet;

use crate::ppl::ast::{
    EvalAssignment, FillNullMode, JoinTarget, LookupOutputMode, PatternsMethod, PplAggExpr,
    PplBinaryOp, PplCommand, PplExpr, PplGroupExpr, PplJoinType, PplLiteral, PplQuery, PplUnaryOp,
    RexMode, SortKey,
};
use crate::sql::error::SqlError;
use crate::sql::ir::IrValueCard;

/// Multi-valued PPL function names that demand multi-value input on their target field.
const MULTI_VALUE_FUNCTIONS: &[&str] = &["mvindex", "mvjoin", "mvcount", "mvfilter", "mvdedup"];

/// Returns `true` if `name` is a multi-value PPL function demanding multi-value input.
#[must_use]
pub fn is_multi_value_function(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    MULTI_VALUE_FUNCTIONS.iter().any(|f| *f == lower)
}

/// Returns `true` if `name` is an array-constructor function (`ARRAY(...)`).
#[must_use]
pub fn is_array_constructor(name: &str) -> bool {
    name.eq_ignore_ascii_case("array")
}

/// Typed logical IR expression with explicit scalar vs multi-valued classification.
#[derive(Debug, Clone, PartialEq)]
pub enum PplIrExpr {
    Literal(PplLiteral),
    Field {
        name: String,
        cardinality: IrValueCard,
    },
    Unary {
        op: PplUnaryOp,
        expr: Box<PplIrExpr>,
        cardinality: IrValueCard,
    },
    Binary {
        op: PplBinaryOp,
        left: Box<PplIrExpr>,
        right: Box<PplIrExpr>,
        cardinality: IrValueCard,
    },
    Call {
        name: String,
        args: Vec<PplIrExpr>,
        cardinality: IrValueCard,
    },
    Span {
        field: String,
        interval: Box<PplIrExpr>,
        cardinality: IrValueCard,
    },
    Array {
        elements: Vec<PplIrExpr>,
        cardinality: IrValueCard,
    },
    InList {
        expr: Box<PplIrExpr>,
        negated: bool,
        values: Vec<PplIrExpr>,
        cardinality: IrValueCard,
    },
    InSubsearch {
        expr: Box<PplIrExpr>,
        negated: bool,
        subsearch: Box<PplLogicalPlan>,
        cardinality: IrValueCard,
    },
    IsNull {
        expr: Box<PplIrExpr>,
        negated: bool,
        cardinality: IrValueCard,
    },
    Subsearch {
        plan: Box<PplLogicalPlan>,
        cardinality: IrValueCard,
    },
}

impl PplIrExpr {
    /// Returns the inferred [`IrValueCard`] of this IR expression.
    #[must_use]
    pub const fn cardinality(&self) -> IrValueCard {
        match self {
            Self::Literal(_) => IrValueCard::Scalar,
            Self::Field { cardinality, .. }
            | Self::Unary { cardinality, .. }
            | Self::Binary { cardinality, .. }
            | Self::Call { cardinality, .. }
            | Self::Span { cardinality, .. }
            | Self::Array { cardinality, .. }
            | Self::InList { cardinality, .. }
            | Self::InSubsearch { cardinality, .. }
            | Self::IsNull { cardinality, .. }
            | Self::Subsearch { cardinality, .. } => *cardinality,
        }
    }
}

/// Lowered assignment in [`PplLogicalPlan::Eval`].
#[derive(Debug, Clone, PartialEq)]
pub struct PplIrEvalAssignment {
    pub target: String,
    pub expr: PplIrExpr,
    pub cardinality: IrValueCard,
}

/// Lowered aggregate expression in `Stats` / `EventStats` / `StreamStats`.
#[derive(Debug, Clone, PartialEq)]
pub struct PplIrAggExpr {
    pub expr: PplIrExpr,
    pub alias: Option<String>,
}

/// Lowered group-by expression in `Stats` / `EventStats` / `StreamStats`.
#[derive(Debug, Clone, PartialEq)]
pub struct PplIrGroupExpr {
    pub expr: PplIrExpr,
    pub alias: Option<String>,
}

/// Lowered fillnull mode.
#[derive(Debug, Clone, PartialEq)]
pub enum PplIrFillNullMode {
    WithFields {
        value: PplIrExpr,
        fields: Vec<String>,
    },
    UsingMappings(Vec<(String, PplIrExpr)>),
}

/// Logical plan IR for OpenSearch 3.10.1 PPL.
#[derive(Debug, Clone, PartialEq)]
pub enum PplLogicalPlan {
    Scan {
        index_pattern: String,
        required_fields: BTreeSet<String>,
        multi_value_fields: BTreeSet<String>,
    },
    Filter {
        input: Box<PplLogicalPlan>,
        predicate: PplIrExpr,
        cardinality: IrValueCard,
    },
    Project {
        input: Box<PplLogicalPlan>,
        include: bool,
        fields: Vec<String>,
    },
    Rename {
        input: Box<PplLogicalPlan>,
        mappings: Vec<(String, String)>,
    },
    Eval {
        input: Box<PplLogicalPlan>,
        assignments: Vec<PplIrEvalAssignment>,
        cardinality: IrValueCard,
    },
    Stats {
        input: Box<PplLogicalPlan>,
        aggs: Vec<PplIrAggExpr>,
        by: Vec<PplIrGroupExpr>,
        cardinality: IrValueCard,
    },
    EventStats {
        input: Box<PplLogicalPlan>,
        aggs: Vec<PplIrAggExpr>,
        by: Vec<PplIrGroupExpr>,
        cardinality: IrValueCard,
    },
    StreamStats {
        input: Box<PplLogicalPlan>,
        current: bool,
        window: Option<u64>,
        global: bool,
        reset_before: Option<PplIrExpr>,
        reset_after: Option<PplIrExpr>,
        aggs: Vec<PplIrAggExpr>,
        by: Vec<PplIrGroupExpr>,
        cardinality: IrValueCard,
    },
    Sort {
        input: Box<PplLogicalPlan>,
        limit: Option<u64>,
        keys: Vec<SortKey>,
    },
    Head {
        input: Box<PplLogicalPlan>,
        limit: u64,
        from: u64,
    },
    Top {
        input: Box<PplLogicalPlan>,
        limit: u64,
        fields: Vec<String>,
        by: Vec<String>,
    },
    Rare {
        input: Box<PplLogicalPlan>,
        limit: u64,
        fields: Vec<String>,
        by: Vec<String>,
    },
    Dedup {
        input: Box<PplLogicalPlan>,
        count: u64,
        fields: Vec<String>,
        keep_empty: bool,
        consecutive: bool,
    },
    FillNull {
        input: Box<PplLogicalPlan>,
        mode: PplIrFillNullMode,
    },
    Parse {
        input: Box<PplLogicalPlan>,
        field: String,
        pattern: String,
    },
    Grok {
        input: Box<PplLogicalPlan>,
        field: String,
        pattern: String,
    },
    Rex {
        input: Box<PplLogicalPlan>,
        field: Option<String>,
        mode: RexMode,
        max_match: Option<u64>,
        pattern: String,
    },
    Patterns {
        input: Box<PplLogicalPlan>,
        field: String,
        new_field: Option<String>,
        pattern_field: Option<String>,
        method: Option<PatternsMethod>,
        by: Vec<String>,
    },
    Spath {
        input: Box<PplLogicalPlan>,
        input_field: Option<String>,
        output_field: Option<String>,
        path: Option<String>,
        cardinality: IrValueCard,
    },
    MvExpand {
        input: Box<PplLogicalPlan>,
        field: String,
        limit: Option<u64>,
        cardinality: IrValueCard,
    },
    Join {
        left: Box<PplLogicalPlan>,
        right: Box<PplLogicalPlan>,
        join_type: PplJoinType,
        left_alias: Option<String>,
        right_alias: Option<String>,
        on: Option<PplIrExpr>,
    },
    Append {
        left: Box<PplLogicalPlan>,
        right: Box<PplLogicalPlan>,
    },
    Lookup {
        input: Box<PplLogicalPlan>,
        table: String,
        join_field: String,
        join_alias: Option<String>,
        output_mode: Option<LookupOutputMode>,
        output_fields: Vec<(String, Option<String>)>,
    },
    Describe {
        index_pattern: String,
    },
    Explain {
        plan: Box<PplLogicalPlan>,
    },
}

impl PplLogicalPlan {
    /// Returns the [`IrValueCard`] of this plan node.
    #[must_use]
    pub const fn cardinality(&self) -> IrValueCard {
        match self {
            Self::Filter { cardinality, .. }
            | Self::Eval { cardinality, .. }
            | Self::Stats { cardinality, .. }
            | Self::EventStats { cardinality, .. }
            | Self::StreamStats { cardinality, .. }
            | Self::Spath { cardinality, .. }
            | Self::MvExpand { cardinality, .. } => *cardinality,
            _ => IrValueCard::Scalar,
        }
    }

    /// Returns the root `Scan` node's `multi_value_fields` when this plan is a linear pipeline.
    #[must_use]
    pub fn scan_multi_value_fields(&self) -> Option<&BTreeSet<String>> {
        match self {
            Self::Scan {
                multi_value_fields, ..
            } => Some(multi_value_fields),
            Self::Filter { input, .. }
            | Self::Project { input, .. }
            | Self::Rename { input, .. }
            | Self::Eval { input, .. }
            | Self::Stats { input, .. }
            | Self::EventStats { input, .. }
            | Self::StreamStats { input, .. }
            | Self::Sort { input, .. }
            | Self::Head { input, .. }
            | Self::Top { input, .. }
            | Self::Rare { input, .. }
            | Self::Dedup { input, .. }
            | Self::FillNull { input, .. }
            | Self::Parse { input, .. }
            | Self::Grok { input, .. }
            | Self::Rex { input, .. }
            | Self::Patterns { input, .. }
            | Self::Spath { input, .. }
            | Self::MvExpand { input, .. }
            | Self::Lookup { input, .. } => input.scan_multi_value_fields(),
            Self::Join { left, .. } | Self::Append { left, .. } => left.scan_multi_value_fields(),
            Self::Explain { plan } => plan.scan_multi_value_fields(),
            Self::Describe { .. } => None,
        }
    }
}

/// Summary produced by [`analyze_multi_value_demand`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultiValueDemand {
    /// Fields demanded as multi-valued from the source scan.
    pub multi_value_fields: BTreeSet<String>,
    /// All field references discovered in the query.
    pub required_fields: BTreeSet<String>,
}

/// Walks a parsed [`PplQuery`] to compute projection-driven multi-value field demand
/// and required source fields.
///
/// Fields are ONLY added to `multi_value_fields` when demanded by multi-valued
/// operators/functions (`mvindex`, `mvjoin`, `mvexpand`, `mvcount`, `mvfilter`,
/// `mvdedup`, `spath`, or `ARRAY`). Ordinary scalar pipelines keep
/// `multi_value_fields` empty.
#[must_use]
pub fn analyze_multi_value_demand(query: &PplQuery) -> MultiValueDemand {
    let mut demand = MultiValueDemand::default();
    if let PplQuery::Search {
        filter, commands, ..
    } = query
    {
        if let Some(expr) = filter {
            collect_expr_demand(expr, &mut demand, false);
        }
        for cmd in commands {
            collect_command_demand(cmd, &mut demand);
        }
    }
    demand
}

fn collect_command_demand(cmd: &PplCommand, demand: &mut MultiValueDemand) {
    match cmd {
        PplCommand::Where { expr, .. } => collect_expr_demand(expr, demand, false),
        PplCommand::Fields { fields, .. } => {
            for f in fields {
                if f != "*" {
                    demand.required_fields.insert(f.clone());
                }
            }
        }
        PplCommand::Rename { mappings, .. } => {
            for (old, _) in mappings {
                demand.required_fields.insert(old.clone());
            }
        }
        PplCommand::Eval { assignments, .. } => {
            for a in assignments {
                collect_expr_demand(&a.expr, demand, false);
            }
        }
        PplCommand::Stats { aggs, by, .. } | PplCommand::EventStats { aggs, by, .. } => {
            for agg in aggs {
                collect_expr_demand(&agg.expr, demand, false);
            }
            for grp in by {
                collect_expr_demand(&grp.expr, demand, false);
            }
        }
        PplCommand::StreamStats {
            reset_before,
            reset_after,
            aggs,
            by,
            ..
        } => {
            if let Some(e) = reset_before {
                collect_expr_demand(e, demand, false);
            }
            if let Some(e) = reset_after {
                collect_expr_demand(e, demand, false);
            }
            for agg in aggs {
                collect_expr_demand(&agg.expr, demand, false);
            }
            for grp in by {
                collect_expr_demand(&grp.expr, demand, false);
            }
        }
        PplCommand::Sort { keys, .. } => {
            for k in keys {
                demand.required_fields.insert(k.field.clone());
            }
        }
        PplCommand::Head { .. } => {}
        PplCommand::Top { fields, by, .. } | PplCommand::Rare { fields, by, .. } => {
            for f in fields.iter().chain(by.iter()) {
                demand.required_fields.insert(f.clone());
            }
        }
        PplCommand::Dedup { fields, .. } => {
            for f in fields {
                demand.required_fields.insert(f.clone());
            }
        }
        PplCommand::FillNull { mode, .. } => match mode {
            FillNullMode::WithFields { value, fields } => {
                collect_expr_demand(value, demand, false);
                for f in fields {
                    demand.required_fields.insert(f.clone());
                }
            }
            FillNullMode::UsingMappings(mappings) => {
                for (f, v) in mappings {
                    demand.required_fields.insert(f.clone());
                    collect_expr_demand(v, demand, false);
                }
            }
        },
        PplCommand::Parse { field, .. } | PplCommand::Grok { field, .. } => {
            demand.required_fields.insert(field.clone());
        }
        PplCommand::Rex { field, .. } => {
            if let Some(f) = field {
                demand.required_fields.insert(f.clone());
            }
        }
        PplCommand::Patterns { field, by, .. } => {
            demand.required_fields.insert(field.clone());
            for f in by {
                demand.required_fields.insert(f.clone());
            }
        }
        PplCommand::Spath { input, .. } => {
            let target = input.as_deref().unwrap_or("_raw");
            demand.required_fields.insert(target.to_string());
            demand.multi_value_fields.insert(target.to_string());
        }
        PplCommand::MvExpand { field, .. } => {
            demand.required_fields.insert(field.clone());
            demand.multi_value_fields.insert(field.clone());
        }
        PplCommand::Join { on, .. } => {
            if let Some(expr) = on {
                collect_expr_demand(expr, demand, false);
            }
        }
        PplCommand::Append { .. } => {}
        PplCommand::Lookup { join_field, .. } => {
            demand.required_fields.insert(join_field.clone());
        }
    }
}

fn collect_expr_demand(expr: &PplExpr, demand: &mut MultiValueDemand, force_mv: bool) {
    match expr {
        PplExpr::Literal(_, _) => {}
        PplExpr::Field(name, _) => {
            if name != "*" {
                demand.required_fields.insert(name.clone());
                if force_mv {
                    demand.multi_value_fields.insert(name.clone());
                }
            }
        }
        PplExpr::Unary { expr, .. } | PplExpr::IsNull { expr, .. } => {
            collect_expr_demand(expr, demand, force_mv);
        }
        PplExpr::Binary { left, right, .. } => {
            collect_expr_demand(left, demand, force_mv);
            collect_expr_demand(right, demand, force_mv);
        }
        PplExpr::Call { name, args, .. } => {
            let is_mv_fn = is_multi_value_function(name);
            for (idx, arg) in args.iter().enumerate() {
                // Multi-value functions demand MV on their first argument (target field).
                let arg_mv = force_mv || (is_mv_fn && idx == 0);
                collect_expr_demand(arg, demand, arg_mv);
            }
        }
        PplExpr::Span {
            field, interval, ..
        } => {
            demand.required_fields.insert(field.clone());
            collect_expr_demand(interval, demand, false);
        }
        PplExpr::Array { elements, .. } => {
            for el in elements {
                collect_expr_demand(el, demand, false);
            }
        }
        PplExpr::InList { expr, values, .. } => {
            collect_expr_demand(expr, demand, force_mv);
            for v in values {
                collect_expr_demand(v, demand, false);
            }
        }
        PplExpr::InSubsearch { expr, .. } => {
            collect_expr_demand(expr, demand, force_mv);
        }
        PplExpr::Subsearch(_, _) => {}
    }
}

/// Lowers a parsed [`PplQuery`] into a validated [`PplLogicalPlan`] with
/// projection-driven multi-value tagging.
pub fn lower_ppl(query: &PplQuery) -> Result<PplLogicalPlan, SqlError> {
    match query {
        PplQuery::Describe { index_pattern, .. } => Ok(PplLogicalPlan::Describe {
            index_pattern: index_pattern.clone(),
        }),
        PplQuery::Explain { query: inner, .. } => {
            let plan = lower_ppl(inner)?;
            Ok(PplLogicalPlan::Explain {
                plan: Box::new(plan),
            })
        }
        PplQuery::Search {
            source,
            filter,
            commands,
            span,
        } => {
            if source.is_empty() {
                return Err(SqlError::semantic_at(
                    "source index pattern must not be empty",
                    *span,
                ));
            }
            let demand = analyze_multi_value_demand(query);
            let mut plan = PplLogicalPlan::Scan {
                index_pattern: source.clone(),
                required_fields: demand.required_fields,
                multi_value_fields: demand.multi_value_fields.clone(),
            };

            if let Some(expr) = filter {
                let predicate = lower_expr(expr, &demand.multi_value_fields)?;
                let cardinality = predicate.cardinality();
                plan = PplLogicalPlan::Filter {
                    input: Box::new(plan),
                    predicate,
                    cardinality,
                };
            }

            for cmd in commands {
                plan = lower_command(plan, cmd, &demand.multi_value_fields)?;
            }

            Ok(plan)
        }
    }
}

fn lower_command(
    input: PplLogicalPlan,
    cmd: &PplCommand,
    mv_fields: &BTreeSet<String>,
) -> Result<PplLogicalPlan, SqlError> {
    match cmd {
        PplCommand::Where { expr, .. } => {
            let predicate = lower_expr(expr, mv_fields)?;
            let cardinality = predicate.cardinality();
            Ok(PplLogicalPlan::Filter {
                input: Box::new(input),
                predicate,
                cardinality,
            })
        }
        PplCommand::Fields {
            fields,
            include,
            span,
        } => {
            if fields.is_empty() {
                return Err(SqlError::semantic_at(
                    "fields command requires at least one field",
                    *span,
                ));
            }
            Ok(PplLogicalPlan::Project {
                input: Box::new(input),
                include: *include,
                fields: fields.clone(),
            })
        }
        PplCommand::Rename { mappings, span } => {
            if mappings.is_empty() {
                return Err(SqlError::semantic_at(
                    "rename command requires at least one mapping",
                    *span,
                ));
            }
            Ok(PplLogicalPlan::Rename {
                input: Box::new(input),
                mappings: mappings.clone(),
            })
        }
        PplCommand::Eval { assignments, span } => {
            if assignments.is_empty() {
                return Err(SqlError::semantic_at(
                    "eval command requires at least one assignment",
                    *span,
                ));
            }
            let mut lowered = Vec::with_capacity(assignments.len());
            let mut card = IrValueCard::Scalar;
            for EvalAssignment { target, expr, .. } in assignments {
                let ir_expr = lower_expr(expr, mv_fields)?;
                let item_card = ir_expr.cardinality();
                card = card.combine(item_card);
                lowered.push(PplIrEvalAssignment {
                    target: target.clone(),
                    expr: ir_expr,
                    cardinality: item_card,
                });
            }
            Ok(PplLogicalPlan::Eval {
                input: Box::new(input),
                assignments: lowered,
                cardinality: card,
            })
        }
        PplCommand::Stats { aggs, by, span } => {
            if aggs.is_empty() {
                return Err(SqlError::semantic_at(
                    "stats command requires at least one aggregation",
                    *span,
                ));
            }
            let (l_aggs, l_by, card) = lower_aggs_and_by(aggs, by, mv_fields)?;
            Ok(PplLogicalPlan::Stats {
                input: Box::new(input),
                aggs: l_aggs,
                by: l_by,
                cardinality: card,
            })
        }
        PplCommand::EventStats { aggs, by, span } => {
            if aggs.is_empty() {
                return Err(SqlError::semantic_at(
                    "eventstats command requires at least one aggregation",
                    *span,
                ));
            }
            let (l_aggs, l_by, card) = lower_aggs_and_by(aggs, by, mv_fields)?;
            Ok(PplLogicalPlan::EventStats {
                input: Box::new(input),
                aggs: l_aggs,
                by: l_by,
                cardinality: card,
            })
        }
        PplCommand::StreamStats {
            current,
            window,
            global,
            reset_before,
            reset_after,
            aggs,
            by,
            span,
        } => {
            if aggs.is_empty() {
                return Err(SqlError::semantic_at(
                    "streamstats command requires at least one aggregation",
                    *span,
                ));
            }
            let rb = reset_before
                .as_ref()
                .map(|e| lower_expr(e, mv_fields))
                .transpose()?;
            let ra = reset_after
                .as_ref()
                .map(|e| lower_expr(e, mv_fields))
                .transpose()?;
            let (l_aggs, l_by, card) = lower_aggs_and_by(aggs, by, mv_fields)?;
            Ok(PplLogicalPlan::StreamStats {
                input: Box::new(input),
                current: *current,
                window: *window,
                global: *global,
                reset_before: rb,
                reset_after: ra,
                aggs: l_aggs,
                by: l_by,
                cardinality: card,
            })
        }
        PplCommand::Sort { limit, keys, span } => {
            if keys.is_empty() {
                return Err(SqlError::semantic_at(
                    "sort command requires at least one sort key",
                    *span,
                ));
            }
            Ok(PplLogicalPlan::Sort {
                input: Box::new(input),
                limit: *limit,
                keys: keys.clone(),
            })
        }
        PplCommand::Head { limit, from, .. } => Ok(PplLogicalPlan::Head {
            input: Box::new(input),
            limit: *limit,
            from: *from,
        }),
        PplCommand::Top {
            limit,
            fields,
            by,
            span,
        } => {
            if fields.is_empty() {
                return Err(SqlError::semantic_at(
                    "top command requires at least one field",
                    *span,
                ));
            }
            Ok(PplLogicalPlan::Top {
                input: Box::new(input),
                limit: *limit,
                fields: fields.clone(),
                by: by.clone(),
            })
        }
        PplCommand::Rare {
            limit,
            fields,
            by,
            span,
        } => {
            if fields.is_empty() {
                return Err(SqlError::semantic_at(
                    "rare command requires at least one field",
                    *span,
                ));
            }
            Ok(PplLogicalPlan::Rare {
                input: Box::new(input),
                limit: *limit,
                fields: fields.clone(),
                by: by.clone(),
            })
        }
        PplCommand::Dedup {
            count,
            fields,
            keep_empty,
            consecutive,
            span,
        } => {
            if *count == 0 {
                return Err(SqlError::semantic_at(
                    "dedup count must be at least 1",
                    *span,
                ));
            }
            if fields.is_empty() {
                return Err(SqlError::semantic_at(
                    "dedup command requires at least one field",
                    *span,
                ));
            }
            Ok(PplLogicalPlan::Dedup {
                input: Box::new(input),
                count: *count,
                fields: fields.clone(),
                keep_empty: *keep_empty,
                consecutive: *consecutive,
            })
        }
        PplCommand::FillNull { mode, .. } => {
            let lowered_mode = match mode {
                FillNullMode::WithFields { value, fields } => PplIrFillNullMode::WithFields {
                    value: lower_expr(value, mv_fields)?,
                    fields: fields.clone(),
                },
                FillNullMode::UsingMappings(mappings) => {
                    let mut out = Vec::with_capacity(mappings.len());
                    for (f, v) in mappings {
                        out.push((f.clone(), lower_expr(v, mv_fields)?));
                    }
                    PplIrFillNullMode::UsingMappings(out)
                }
            };
            Ok(PplLogicalPlan::FillNull {
                input: Box::new(input),
                mode: lowered_mode,
            })
        }
        PplCommand::Parse { field, pattern, .. } => Ok(PplLogicalPlan::Parse {
            input: Box::new(input),
            field: field.clone(),
            pattern: pattern.clone(),
        }),
        PplCommand::Grok { field, pattern, .. } => Ok(PplLogicalPlan::Grok {
            input: Box::new(input),
            field: field.clone(),
            pattern: pattern.clone(),
        }),
        PplCommand::Rex {
            field,
            mode,
            max_match,
            pattern,
            ..
        } => Ok(PplLogicalPlan::Rex {
            input: Box::new(input),
            field: field.clone(),
            mode: *mode,
            max_match: *max_match,
            pattern: pattern.clone(),
        }),
        PplCommand::Patterns {
            field,
            new_field,
            pattern_field,
            method,
            by,
            ..
        } => Ok(PplLogicalPlan::Patterns {
            input: Box::new(input),
            field: field.clone(),
            new_field: new_field.clone(),
            pattern_field: pattern_field.clone(),
            method: *method,
            by: by.clone(),
        }),
        PplCommand::Spath {
            input: input_field,
            output: output_field,
            path,
            ..
        } => Ok(PplLogicalPlan::Spath {
            input: Box::new(input),
            input_field: input_field.clone(),
            output_field: output_field.clone(),
            path: path.clone(),
            cardinality: IrValueCard::MultiValued,
        }),
        PplCommand::MvExpand { field, limit, .. } => Ok(PplLogicalPlan::MvExpand {
            input: Box::new(input),
            field: field.clone(),
            limit: *limit,
            cardinality: IrValueCard::MultiValued,
        }),
        PplCommand::Join {
            join_type,
            left_alias,
            right_alias,
            on,
            right,
            ..
        } => {
            let right_plan = match right {
                JoinTarget::Index(idx) => PplLogicalPlan::Scan {
                    index_pattern: idx.clone(),
                    required_fields: BTreeSet::new(),
                    multi_value_fields: BTreeSet::new(),
                },
                JoinTarget::Subsearch(sub) => lower_ppl(sub)?,
            };
            let on_ir = on.as_ref().map(|e| lower_expr(e, mv_fields)).transpose()?;
            Ok(PplLogicalPlan::Join {
                left: Box::new(input),
                right: Box::new(right_plan),
                join_type: *join_type,
                left_alias: left_alias.clone(),
                right_alias: right_alias.clone(),
                on: on_ir,
            })
        }
        PplCommand::Append { subsearch, .. } => {
            let right = lower_ppl(subsearch)?;
            Ok(PplLogicalPlan::Append {
                left: Box::new(input),
                right: Box::new(right),
            })
        }
        PplCommand::Lookup {
            table,
            join_field,
            join_alias,
            output_mode,
            output_fields,
            ..
        } => Ok(PplLogicalPlan::Lookup {
            input: Box::new(input),
            table: table.clone(),
            join_field: join_field.clone(),
            join_alias: join_alias.clone(),
            output_mode: *output_mode,
            output_fields: output_fields.clone(),
        }),
    }
}

fn lower_aggs_and_by(
    aggs: &[PplAggExpr],
    by: &[PplGroupExpr],
    mv_fields: &BTreeSet<String>,
) -> Result<(Vec<PplIrAggExpr>, Vec<PplIrGroupExpr>, IrValueCard), SqlError> {
    let mut card = IrValueCard::Scalar;
    let mut l_aggs = Vec::with_capacity(aggs.len());
    for a in aggs {
        let expr = lower_expr(&a.expr, mv_fields)?;
        card = card.combine(expr.cardinality());
        l_aggs.push(PplIrAggExpr {
            expr,
            alias: a.alias.clone(),
        });
    }
    let mut l_by = Vec::with_capacity(by.len());
    for g in by {
        let expr = lower_expr(&g.expr, mv_fields)?;
        card = card.combine(expr.cardinality());
        l_by.push(PplIrGroupExpr {
            expr,
            alias: g.alias.clone(),
        });
    }
    Ok((l_aggs, l_by, card))
}

fn lower_expr(expr: &PplExpr, mv_fields: &BTreeSet<String>) -> Result<PplIrExpr, SqlError> {
    match expr {
        PplExpr::Literal(lit, _) => Ok(PplIrExpr::Literal(lit.clone())),
        PplExpr::Field(name, _) => {
            let cardinality = if mv_fields.contains(name) {
                IrValueCard::MultiValued
            } else {
                IrValueCard::Scalar
            };
            Ok(PplIrExpr::Field {
                name: name.clone(),
                cardinality,
            })
        }
        PplExpr::Unary { op, expr, .. } => {
            let inner = lower_expr(expr, mv_fields)?;
            let cardinality = inner.cardinality();
            Ok(PplIrExpr::Unary {
                op: *op,
                expr: Box::new(inner),
                cardinality,
            })
        }
        PplExpr::Binary {
            op, left, right, ..
        } => {
            let l = lower_expr(left, mv_fields)?;
            let r = lower_expr(right, mv_fields)?;
            let cardinality = l.cardinality().combine(r.cardinality());
            Ok(PplIrExpr::Binary {
                op: *op,
                left: Box::new(l),
                right: Box::new(r),
                cardinality,
            })
        }
        PplExpr::Call { name, args, span } => {
            validate_function_arity(name, args.len(), *span)?;
            let mut l_args = Vec::with_capacity(args.len());
            let mut card = if is_multi_value_function(name) || is_array_constructor(name) {
                IrValueCard::MultiValued
            } else {
                IrValueCard::Scalar
            };
            for arg in args {
                let lowered = lower_expr(arg, mv_fields)?;
                card = card.combine(lowered.cardinality());
                l_args.push(lowered);
            }
            Ok(PplIrExpr::Call {
                name: name.clone(),
                args: l_args,
                cardinality: card,
            })
        }
        PplExpr::Span {
            field, interval, ..
        } => {
            let int_ir = lower_expr(interval, mv_fields)?;
            let cardinality = int_ir.cardinality();
            Ok(PplIrExpr::Span {
                field: field.clone(),
                interval: Box::new(int_ir),
                cardinality,
            })
        }
        PplExpr::Array { elements, .. } => {
            let mut l_el = Vec::with_capacity(elements.len());
            for el in elements {
                l_el.push(lower_expr(el, mv_fields)?);
            }
            Ok(PplIrExpr::Array {
                elements: l_el,
                cardinality: IrValueCard::MultiValued,
            })
        }
        PplExpr::InList {
            expr,
            negated,
            values,
            ..
        } => {
            let inner = lower_expr(expr, mv_fields)?;
            let mut card = inner.cardinality();
            let mut l_vals = Vec::with_capacity(values.len());
            for v in values {
                let lv = lower_expr(v, mv_fields)?;
                card = card.combine(lv.cardinality());
                l_vals.push(lv);
            }
            Ok(PplIrExpr::InList {
                expr: Box::new(inner),
                negated: *negated,
                values: l_vals,
                cardinality: card,
            })
        }
        PplExpr::InSubsearch {
            expr,
            negated,
            subsearch,
            ..
        } => {
            let inner = lower_expr(expr, mv_fields)?;
            let sub_plan = lower_ppl(subsearch)?;
            let card = inner.cardinality();
            Ok(PplIrExpr::InSubsearch {
                expr: Box::new(inner),
                negated: *negated,
                subsearch: Box::new(sub_plan),
                cardinality: card,
            })
        }
        PplExpr::IsNull { expr, negated, .. } => {
            let inner = lower_expr(expr, mv_fields)?;
            let cardinality = inner.cardinality();
            Ok(PplIrExpr::IsNull {
                expr: Box::new(inner),
                negated: *negated,
                cardinality,
            })
        }
        PplExpr::Subsearch(sub, _) => {
            let plan = lower_ppl(sub)?;
            Ok(PplIrExpr::Subsearch {
                plan: Box::new(plan),
                cardinality: IrValueCard::Scalar,
            })
        }
    }
}

fn validate_function_arity(
    name: &str,
    arity: usize,
    span: crate::sql::error::Span,
) -> Result<(), SqlError> {
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "mvindex" if !(2..=3).contains(&arity) => Err(SqlError::semantic_at(
            format!("mvindex expects 2 or 3 arguments, got {arity}"),
            span,
        )),
        "mvjoin" if arity != 2 => Err(SqlError::semantic_at(
            format!("mvjoin expects 2 arguments, got {arity}"),
            span,
        )),
        "mvcount" | "mvfilter" | "mvdedup" if arity != 1 => Err(SqlError::semantic_at(
            format!("{lower} expects 1 argument, got {arity}"),
            span,
        )),
        "if" if arity != 3 => Err(SqlError::semantic_at(
            format!("if expects 3 arguments, got {arity}"),
            span,
        )),
        _ => Ok(()),
    }
}
