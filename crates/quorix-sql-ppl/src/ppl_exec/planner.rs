//! `PplExecutor`: lowers a validated [`PplLogicalPlan`] into a DataFusion [`ExecutionPlan`]
//! tree backed by [`QuorixScanExec`] and custom PPL operators, bounded by
//! [`CircuitBreakerRegistry`] and fail-closed [`SecurityContext`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::TableProvider;
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
    collect as collect_plan,
};
use datafusion::prelude::SessionContext;
use quorix_common::{CircuitBreakerRegistry, QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::ppl::ast::{PplJoinType, RexMode, SortKey};
use crate::ppl::ir::{PplIrAggExpr, PplIrExpr, PplIrFillNullMode, PplIrGroupExpr, PplLogicalPlan};
use crate::ppl::parse_and_lower_ppl;
use crate::ppl_exec::functions::validate_ppl_expr_functions;
use crate::ppl_exec::grok::{CompiledGrok, CompiledParse, CompiledRex};
use crate::ppl_exec::ops::{
    CellValue, EvalExec, FillNullExec, MvExpandExec, ParseGrokRexExec, ParseGrokRexKind, SpathExec,
    TopRareExec, TopRareMode, build_col_map, collect_rows, futures_stream_from_async,
    make_plan_properties, rows_to_batch, try_eval_ppl_expr,
};
use crate::ppl_exec::stateful::{
    DedupExec, EventStatsExec, JoinAppendExec, LookupExec, RunningAgg, StreamStatsExec,
    is_ppl_integral_type, parse_ppl_agg_spec, ppl_agg_order, ppl_agg_output_type,
    ppl_expr_data_type, ppl_mapped_field_type, validate_ppl_aggs,
};
use crate::scan::{QuorixTableProvider, SCORE_COLUMN_NAME};

/// Attempts to extract an underlying [`QuorixError`] (such as `429 CircuitBreaking`)
/// wrapped inside [`DataFusionError::External`].
#[must_use]
pub fn extract_quorix_error(err: &DataFusionError) -> Option<&QuorixError> {
    match err {
        DataFusionError::External(inner) => inner.downcast_ref::<QuorixError>(),
        _ => None,
    }
}

fn parsing_err(reason: String) -> QuorixError {
    QuorixError::Parsing {
        reason,
        line: None,
        col: None,
        caused_by: None,
    }
}

fn df_to_quorix_error(err: DataFusionError) -> QuorixError {
    match err {
        DataFusionError::External(inner) => match inner.downcast::<QuorixError>() {
            Ok(qerr) => *qerr,
            Err(other) => QuorixError::Internal {
                reason: other.to_string(),
                caused_by: None,
            },
        },
        other => QuorixError::IllegalArgument {
            reason: other.to_string(),
        },
    }
}

struct RegisteredIndex {
    provider: Arc<QuorixTableProvider>,
    segments: Option<Vec<Arc<dyn SegmentReader>>>,
    multi_value_fields: BTreeSet<String>,
}

/// Executes OpenSearch 3.10.1 PPL queries via custom DataFusion `ExecutionPlan` trees.
pub struct PplExecutor {
    providers: BTreeMap<String, RegisteredIndex>,
    breaker: Arc<CircuitBreakerRegistry>,
    session_ctx: SessionContext,
    doc_value_fields: std::sync::Mutex<BTreeSet<String>>,
}

impl PplExecutor {
    /// Creates a new [`PplExecutor`] bounded by `breaker`.
    #[must_use]
    pub fn new(breaker: Arc<CircuitBreakerRegistry>) -> Self {
        Self {
            providers: BTreeMap::new(),
            breaker,
            session_ctx: SessionContext::new(),
            doc_value_fields: std::sync::Mutex::new(BTreeSet::new()),
        }
    }

    /// Registers an index backed by `segments`, `security`, and `multi_value_fields`.
    pub fn register_index(
        &mut self,
        index_name: &str,
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
    ) -> Arc<QuorixTableProvider> {
        let provider = Arc::new(QuorixTableProvider::new(
            segments.clone(),
            security,
            multi_value_fields.clone(),
        ));
        self.providers.insert(
            index_name.to_owned(),
            RegisteredIndex {
                provider: Arc::clone(&provider),
                segments: Some(segments),
                multi_value_fields,
            },
        );
        provider
    }

    /// Registers a pre-constructed [`QuorixTableProvider`].
    pub fn register_provider(&mut self, index_name: &str, provider: Arc<QuorixTableProvider>) {
        let mv = provider.multi_value_fields().clone();
        self.providers.insert(
            index_name.to_owned(),
            RegisteredIndex {
                provider,
                segments: None,
                multi_value_fields: mv,
            },
        );
    }

    /// Returns the configured [`CircuitBreakerRegistry`].
    #[must_use]
    pub fn circuit_breaker(&self) -> &Arc<CircuitBreakerRegistry> {
        &self.breaker
    }

    /// Parses, lowers, builds the DataFusion `ExecutionPlan`, and executes `ppl`.
    pub async fn execute(
        &self,
        ppl: &str,
        security: &SecurityContext,
    ) -> QuorixResult<Vec<RecordBatch>> {
        let logical = parse_and_lower_ppl(ppl).map_err(|e| parsing_err(e.to_string()))?;
        self.execute_plan(&logical, security).await
    }

    /// Builds and executes a lowered [`PplLogicalPlan`], returning materialized Arrow batches.
    pub async fn execute_plan(
        &self,
        plan: &PplLogicalPlan,
        security: &SecurityContext,
    ) -> QuorixResult<Vec<RecordBatch>> {
        *self
            .doc_value_fields
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            collect_ppl_doc_value_fields(plan);
        let physical = self.lower_to_plan(plan, security)?;
        let task_ctx = self.session_ctx.task_ctx();
        let batches = collect_plan(physical, task_ctx)
            .await
            .map_err(df_to_quorix_error)?;
        if ppl_output_names_score(plan) {
            Ok(batches)
        } else {
            drop_score_column(batches).map_err(df_to_quorix_error)
        }
    }

    /// Lowers a [`PplLogicalPlan`] into a DataFusion [`ExecutionPlan`] tree.
    pub fn lower_to_plan(
        &self,
        plan: &PplLogicalPlan,
        security: &SecurityContext,
    ) -> QuorixResult<Arc<dyn ExecutionPlan>> {
        self.lower_to_plan_with_demand(plan, security, &ConflictScanDemand::default())
    }

    fn lower_to_plan_with_demand(
        &self,
        plan: &PplLogicalPlan,
        security: &SecurityContext,
        demand: &ConflictScanDemand,
    ) -> QuorixResult<Arc<dyn ExecutionPlan>> {
        match plan {
            PplLogicalPlan::Scan {
                index_pattern,
                multi_value_fields,
                ..
            } => {
                let entry = self.providers.get(index_pattern).ok_or_else(|| {
                    QuorixError::IndexNotFound {
                        index: index_pattern.clone(),
                        index_uuid: None,
                    }
                })?;
                let doc_value_fields = self
                    .doc_value_fields
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let projection = compute_conflict_free_projection(&entry.provider.schema(), demand);
                let proj_ref = projection.as_deref();
                let exec = if let Some(ref segments) = entry.segments {
                    let mut mv = entry.multi_value_fields.clone();
                    mv.extend(multi_value_fields.iter().cloned());
                    let scan_provider =
                        QuorixTableProvider::new(segments.clone(), security.clone(), mv);
                    scan_provider.set_doc_value_fields(doc_value_fields);
                    Arc::new(
                        scan_provider
                            .build_scan_exec(proj_ref, &[], None)
                            .map_err(df_to_quorix_error)?,
                    ) as Arc<dyn ExecutionPlan>
                } else {
                    entry.provider.set_doc_value_fields(doc_value_fields);
                    entry
                        .provider
                        .build_exec(proj_ref, &[], None)
                        .map_err(df_to_quorix_error)?
                };
                Ok(exec)
            }
            PplLogicalPlan::Filter {
                input, predicate, ..
            } => {
                let mut child_demand = demand.clone();
                extend_ir_fields(predicate, &mut child_demand.referenced);
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let schema = child.schema();
                validate_ppl_expr_functions(predicate, &schema)?;
                validate_filter_fields(predicate, &schema)?;
                Ok(Arc::new(PplFilterExec::new(child, predicate.clone())))
            }
            PplLogicalPlan::Project {
                input,
                include,
                fields,
            } => {
                let mut child_demand = demand.clone();
                if *include {
                    child_demand.output_limited = true;
                    child_demand.referenced.extend(fields.iter().cloned());
                } else {
                    child_demand.excluded.extend(fields.iter().cloned());
                }
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let schema = child.schema();
                let resolved_fields = resolve_project_fields(*include, fields, &schema)?;
                Ok(Arc::new(PplProjectExec::new(
                    child,
                    *include,
                    resolved_fields,
                )))
            }
            PplLogicalPlan::Rename { input, mappings } => {
                let remap = |set: &BTreeSet<String>| -> BTreeSet<String> {
                    set.iter()
                        .map(|name| {
                            mappings
                                .iter()
                                .find(|(_, new_name)| new_name == name)
                                .map_or_else(|| name.clone(), |(old_name, _)| old_name.clone())
                        })
                        .collect()
                };
                let child_demand = ConflictScanDemand {
                    output_limited: demand.output_limited,
                    referenced: remap(&demand.referenced),
                    excluded: remap(&demand.excluded),
                };
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                Ok(Arc::new(PplRenameExec::new(child, mappings.clone())))
            }
            PplLogicalPlan::Eval {
                input, assignments, ..
            } => {
                let mut child_demand = demand.clone();
                for assign in assignments {
                    child_demand.referenced.remove(&assign.target);
                    child_demand.excluded.remove(&assign.target);
                }
                for assign in assignments {
                    extend_ir_fields(&assign.expr, &mut child_demand.referenced);
                }
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let mut eval_fields: Vec<Field> = child
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| (**f).clone())
                    .collect();
                for assign in assignments {
                    let cur_schema = Schema::new(eval_fields.clone());
                    validate_ppl_expr_functions(&assign.expr, &cur_schema)?;
                    let inferred =
                        crate::ppl_exec::ops::infer_eval_expr_type(&assign.expr, &eval_fields);
                    let ty = if matches!(inferred, DataType::Null) {
                        DataType::Utf8
                    } else {
                        inferred
                    };
                    if let Some(existing) =
                        eval_fields.iter_mut().find(|f| f.name() == &assign.target)
                    {
                        *existing = Field::new(&assign.target, ty, true);
                    } else {
                        eval_fields.push(Field::new(&assign.target, ty, true));
                    }
                }
                Ok(Arc::new(EvalExec::new(child, assignments.clone())))
            }
            PplLogicalPlan::Stats {
                input, aggs, by, ..
            } => {
                let mut child_demand = ConflictScanDemand {
                    output_limited: true,
                    referenced: BTreeSet::new(),
                    excluded: BTreeSet::new(),
                };
                for agg in aggs {
                    extend_ir_fields(&agg.expr, &mut child_demand.referenced);
                }
                for group in by {
                    extend_ir_fields(&group.expr, &mut child_demand.referenced);
                }
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let schema = child.schema();
                for group in by {
                    validate_ppl_expr_functions(&group.expr, &schema)?;
                    validate_filter_fields(&group.expr, &schema)?;
                }
                validate_ppl_aggs(aggs, &schema)?;
                Ok(Arc::new(PplStatsExec::new(child, aggs.clone(), by.clone())))
            }
            PplLogicalPlan::EventStats {
                input, aggs, by, ..
            } => {
                let mut child_demand = demand.clone();
                for agg in aggs {
                    extend_ir_fields(&agg.expr, &mut child_demand.referenced);
                }
                for group in by {
                    extend_ir_fields(&group.expr, &mut child_demand.referenced);
                }
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                validate_ppl_aggs(aggs, &child.schema())?;
                Ok(Arc::new(EventStatsExec::new(
                    child,
                    aggs.clone(),
                    by.clone(),
                    Arc::clone(&self.breaker),
                )))
            }
            PplLogicalPlan::StreamStats {
                input,
                current,
                window,
                global,
                reset_before,
                reset_after,
                aggs,
                by,
                ..
            } => {
                let mut child_demand = demand.clone();
                if let Some(expr) = reset_before {
                    extend_ir_fields(expr, &mut child_demand.referenced);
                }
                if let Some(expr) = reset_after {
                    extend_ir_fields(expr, &mut child_demand.referenced);
                }
                for agg in aggs {
                    extend_ir_fields(&agg.expr, &mut child_demand.referenced);
                }
                for group in by {
                    extend_ir_fields(&group.expr, &mut child_demand.referenced);
                }
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                validate_ppl_aggs(aggs, &child.schema())?;
                Ok(Arc::new(StreamStatsExec::new(
                    child,
                    *current,
                    *window,
                    *global,
                    aggs.clone(),
                    by.clone(),
                    Arc::clone(&self.breaker),
                )))
            }
            PplLogicalPlan::Sort { input, limit, keys } => {
                let mut child_demand = demand.clone();
                for key in keys {
                    child_demand.referenced.insert(key.field.clone());
                }
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let schema = child.schema();
                for key in keys {
                    validate_field_exists(&key.field, &schema)?;
                }
                Ok(Arc::new(PplSortExec::new(child, *limit, keys.clone())))
            }
            PplLogicalPlan::Head { input, limit, from } => {
                let child = self.lower_to_plan_with_demand(input, security, demand)?;
                Ok(Arc::new(PplHeadExec::new(child, *limit, *from)))
            }
            PplLogicalPlan::Top {
                input,
                limit,
                fields,
                by,
            } => {
                let child_demand = ConflictScanDemand {
                    output_limited: true,
                    referenced: fields.iter().chain(by).cloned().collect(),
                    excluded: BTreeSet::new(),
                };
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let schema = child.schema();
                validate_fields_exist(fields, &schema)?;
                validate_fields_exist(by, &schema)?;
                Ok(Arc::new(TopRareExec::new(
                    child,
                    TopRareMode::Top,
                    *limit,
                    fields.clone(),
                    by.clone(),
                )))
            }
            PplLogicalPlan::Rare {
                input,
                limit,
                fields,
                by,
            } => {
                let child_demand = ConflictScanDemand {
                    output_limited: true,
                    referenced: fields.iter().chain(by).cloned().collect(),
                    excluded: BTreeSet::new(),
                };
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let schema = child.schema();
                validate_fields_exist(fields, &schema)?;
                validate_fields_exist(by, &schema)?;
                Ok(Arc::new(TopRareExec::new(
                    child,
                    TopRareMode::Rare,
                    *limit,
                    fields.clone(),
                    by.clone(),
                )))
            }
            PplLogicalPlan::Dedup {
                input,
                count,
                fields,
                keep_empty,
                consecutive,
            } => {
                let mut child_demand = demand.clone();
                child_demand.referenced.extend(fields.iter().cloned());
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                validate_fields_exist(fields, &child.schema())?;
                Ok(Arc::new(DedupExec::new(
                    child,
                    *count,
                    fields.clone(),
                    *keep_empty,
                    *consecutive,
                    Arc::clone(&self.breaker),
                )))
            }
            PplLogicalPlan::FillNull { input, mode } => {
                let mut child_demand = demand.clone();
                match mode {
                    PplIrFillNullMode::WithFields { value, fields } => {
                        extend_ir_fields(value, &mut child_demand.referenced);
                        child_demand.referenced.extend(fields.iter().cloned());
                    }
                    PplIrFillNullMode::UsingMappings(mappings) => {
                        for (field, expr) in mappings {
                            child_demand.referenced.insert(field.clone());
                            extend_ir_fields(expr, &mut child_demand.referenced);
                        }
                    }
                }
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let schema = child.schema();
                match mode {
                    PplIrFillNullMode::WithFields { value, .. } => {
                        validate_ppl_expr_functions(value, &schema)?;
                    }
                    PplIrFillNullMode::UsingMappings(mappings) => {
                        for (_, expr) in mappings {
                            validate_ppl_expr_functions(expr, &schema)?;
                        }
                    }
                }
                Ok(Arc::new(FillNullExec::new(child, mode.clone())))
            }
            PplLogicalPlan::Parse {
                input,
                field,
                pattern,
            } => {
                let mut child_demand = demand.clone();
                child_demand.referenced.insert(field.clone());
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let compiled = CompiledParse::compile(pattern).map_err(parsing_err)?;
                Ok(Arc::new(ParseGrokRexExec::new(
                    child,
                    field.clone(),
                    ParseGrokRexKind::Parse(compiled),
                )))
            }
            PplLogicalPlan::Grok {
                input,
                field,
                pattern,
            } => {
                let mut child_demand = demand.clone();
                child_demand.referenced.insert(field.clone());
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let compiled = CompiledGrok::compile(pattern).map_err(parsing_err)?;
                Ok(Arc::new(ParseGrokRexExec::new(
                    child,
                    field.clone(),
                    ParseGrokRexKind::Grok(compiled),
                )))
            }
            PplLogicalPlan::Rex {
                input,
                field,
                mode,
                max_match,
                pattern,
            } => {
                let target_field = field.clone().unwrap_or_else(|| "_raw".to_owned());
                let mut child_demand = demand.clone();
                child_demand.referenced.insert(target_field.clone());
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                let compiled = match mode {
                    RexMode::Extract => CompiledRex::compile_extract(pattern, *max_match),
                    RexMode::Sed => CompiledRex::compile_sed(pattern),
                }
                .map_err(parsing_err)?;
                Ok(Arc::new(ParseGrokRexExec::new(
                    child,
                    target_field,
                    ParseGrokRexKind::Rex(compiled),
                )))
            }
            PplLogicalPlan::Spath {
                input,
                input_field,
                output_field,
                path,
                ..
            } => {
                let mut child_demand = demand.clone();
                child_demand
                    .referenced
                    .insert(input_field.clone().unwrap_or_else(|| "_raw".to_owned()));
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                Ok(Arc::new(SpathExec::new(
                    child,
                    input_field.clone(),
                    output_field.clone(),
                    path.clone(),
                )))
            }
            PplLogicalPlan::MvExpand {
                input,
                field,
                limit,
                ..
            } => {
                let mut child_demand = demand.clone();
                child_demand.referenced.insert(field.clone());
                let child = self.lower_to_plan_with_demand(input, security, &child_demand)?;
                Ok(Arc::new(MvExpandExec::new(child, field.clone(), *limit)))
            }
            PplLogicalPlan::Join {
                left,
                right,
                join_type,
                on,
                ..
            } => {
                let mut left_demand = demand.clone();
                let mut right_demand = if matches!(join_type, PplJoinType::Semi | PplJoinType::Anti)
                {
                    ConflictScanDemand {
                        output_limited: true,
                        referenced: BTreeSet::new(),
                        excluded: BTreeSet::new(),
                    }
                } else {
                    demand.clone()
                };
                if let Some(expr) = on {
                    extend_ir_fields(expr, &mut left_demand.referenced);
                    extend_ir_fields(expr, &mut right_demand.referenced);
                }
                let l = self.lower_to_plan_with_demand(left, security, &left_demand)?;
                let r = self.lower_to_plan_with_demand(right, security, &right_demand)?;
                if let Some(expr) = on {
                    let mut combined: Vec<Field> =
                        l.schema().fields().iter().map(|f| (**f).clone()).collect();
                    for f in r.schema().fields() {
                        if !combined.iter().any(|ef| ef.name() == f.name()) {
                            combined.push((**f).clone());
                        }
                    }
                    validate_ppl_expr_functions(expr, &Schema::new(combined))?;
                }
                Ok(Arc::new(JoinAppendExec::new_join(
                    l,
                    r,
                    *join_type,
                    on.clone(),
                    Arc::clone(&self.breaker),
                )))
            }
            PplLogicalPlan::Append { left, right } => {
                let l = self.lower_to_plan_with_demand(left, security, demand)?;
                let r = self.lower_to_plan_with_demand(right, security, demand)?;
                Ok(Arc::new(JoinAppendExec::new_append(
                    l,
                    r,
                    Arc::clone(&self.breaker),
                )))
            }
            PplLogicalPlan::Lookup {
                input,
                table,
                join_field,
                join_alias,
                output_mode,
                output_fields,
            } => {
                let mut input_demand = demand.clone();
                input_demand.referenced.insert(join_field.clone());
                let child = self.lower_to_plan_with_demand(input, security, &input_demand)?;
                let lookup_demand = if output_fields.is_empty() {
                    ConflictScanDemand::default()
                } else {
                    let mut referenced = BTreeSet::new();
                    referenced.insert(join_alias.clone().unwrap_or_else(|| join_field.clone()));
                    for (src_field, _) in output_fields {
                        referenced.insert(src_field.clone());
                    }
                    ConflictScanDemand {
                        output_limited: true,
                        referenced,
                        excluded: BTreeSet::new(),
                    }
                };
                let lookup_scan = self.lower_to_plan_with_demand(
                    &PplLogicalPlan::Scan {
                        index_pattern: table.clone(),
                        required_fields: BTreeSet::new(),
                        multi_value_fields: BTreeSet::new(),
                    },
                    security,
                    &lookup_demand,
                )?;
                Ok(Arc::new(LookupExec::new(
                    child,
                    lookup_scan,
                    join_field.clone(),
                    join_alias.clone(),
                    *output_mode,
                    output_fields.clone(),
                    Arc::clone(&self.breaker),
                )))
            }
            PplLogicalPlan::Patterns {
                input, field, by, ..
            } => {
                let mut child_demand = demand.clone();
                child_demand.referenced.insert(field.clone());
                child_demand.referenced.extend(by.iter().cloned());
                self.lower_to_plan_with_demand(input, security, &child_demand)
            }
            PplLogicalPlan::Describe { index_pattern } => {
                let entry = self.providers.get(index_pattern).ok_or_else(|| {
                    QuorixError::IndexNotFound {
                        index: index_pattern.clone(),
                        index_uuid: None,
                    }
                })?;
                let rows: Vec<Vec<CellValue>> = entry
                    .provider
                    .schema()
                    .fields()
                    .iter()
                    .filter(|f| f.name() != SCORE_COLUMN_NAME)
                    .enumerate()
                    .map(|(idx, f)| {
                        let type_name = f
                            .metadata()
                            .get("quorix.field_type")
                            .map(|ft| match ft.as_str() {
                                "byte" | "short" | "integer" | "int" => "int".to_owned(),
                                "long" | "i64" => "bigint".to_owned(),
                                "unsigned_long" => "unsigned_long".to_owned(),
                                "float" | "half_float" => "float".to_owned(),
                                "double" | "f64" | "scaled_float" => "double".to_owned(),
                                "keyword" | "constant_keyword" | "text" | "wildcard"
                                | "match_only_text" => "string".to_owned(),
                                "boolean" | "bool" => "boolean".to_owned(),
                                "date" | "date_nanos" | "timestamp" => "timestamp".to_owned(),
                                "ip" => "ip".to_owned(),
                                "geo_point" => "geo_point".to_owned(),
                                "nested" => "array".to_owned(),
                                "object" => "object".to_owned(),
                                other => other.to_owned(),
                            })
                            .unwrap_or_else(|| {
                                crate::api::arrow_type_to_opensearch_ppl(f.data_type()).to_owned()
                            });
                        vec![
                            CellValue::Str("docker-cluster".to_owned()),
                            CellValue::Null,
                            CellValue::Str(index_pattern.clone()),
                            CellValue::Str(f.name().clone()),
                            CellValue::Null,
                            CellValue::Str(type_name),
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Int(10),
                            CellValue::Int(2),
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Int(idx as i64),
                            CellValue::Str(String::new()),
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Null,
                            CellValue::Str("NO".to_owned()),
                            CellValue::Str(String::new()),
                        ]
                    })
                    .collect();
                let str_field = |name: &str| {
                    let mut meta = std::collections::HashMap::with_capacity(1);
                    meta.insert("quorix.field_type".to_owned(), "keyword".to_owned());
                    Field::new(name, DataType::Utf8, true).with_metadata(meta)
                };
                let int_field = |name: &str| {
                    let mut meta = std::collections::HashMap::with_capacity(1);
                    meta.insert("quorix.field_type".to_owned(), "integer".to_owned());
                    Field::new(name, DataType::Int32, true).with_metadata(meta)
                };
                let schema = Arc::new(Schema::new(vec![
                    str_field("TABLE_CAT"),
                    str_field("TABLE_SCHEM"),
                    str_field("TABLE_NAME"),
                    str_field("COLUMN_NAME"),
                    int_field("DATA_TYPE"),
                    str_field("TYPE_NAME"),
                    int_field("COLUMN_SIZE"),
                    int_field("BUFFER_LENGTH"),
                    int_field("DECIMAL_DIGITS"),
                    int_field("NUM_PREC_RADIX"),
                    int_field("NULLABLE"),
                    str_field("REMARKS"),
                    str_field("COLUMN_DEF"),
                    int_field("SQL_DATA_TYPE"),
                    int_field("SQL_DATETIME_SUB"),
                    int_field("CHAR_OCTET_LENGTH"),
                    int_field("ORDINAL_POSITION"),
                    str_field("IS_NULLABLE"),
                    str_field("SCOPE_CATALOG"),
                    str_field("SCOPE_SCHEMA"),
                    str_field("SCOPE_TABLE"),
                    {
                        let mut meta = std::collections::HashMap::with_capacity(1);
                        meta.insert("quorix.field_type".to_owned(), "short".to_owned());
                        Field::new("SOURCE_DATA_TYPE", DataType::Int16, true).with_metadata(meta)
                    },
                    str_field("IS_AUTOINCREMENT"),
                    str_field("IS_GENERATEDCOLUMN"),
                ]));
                Ok(Arc::new(StaticRowsExec::new(schema, rows)))
            }
            PplLogicalPlan::Explain { plan: inner } => {
                let physical = self.lower_to_plan(inner, security)?;
                let display = datafusion::physical_plan::displayable(physical.as_ref())
                    .indent(true)
                    .to_string();
                let schema = Arc::new(Schema::new(vec![Field::new(
                    "logical_plan",
                    DataType::Utf8,
                    false,
                )]));
                Ok(Arc::new(StaticRowsExec::new(
                    schema,
                    vec![vec![CellValue::Str(display)]],
                )))
            }
        }
    }
}

#[derive(Debug)]
struct StaticRowsExec {
    schema: SchemaRef,
    rows: Vec<Vec<CellValue>>,
    props: Arc<PlanProperties>,
}

impl StaticRowsExec {
    fn new(schema: SchemaRef, rows: Vec<Vec<CellValue>>) -> Self {
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            schema,
            rows,
            props,
        }
    }
}

impl DisplayAs for StaticRowsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StaticRowsExec: {} rows", self.rows.len())
    }
}

impl ExecutionPlan for StaticRowsExec {
    fn name(&self) -> &str {
        "StaticRowsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let schema = Arc::clone(&self.schema);
        let rows = self.rows.clone();
        Ok(futures_stream_from_async(schema.clone(), async move {
            rows_to_batch(&schema, &rows)
        }))
    }
}

#[derive(Debug)]
struct PplFilterExec {
    input: Arc<dyn ExecutionPlan>,
    predicate: PplIrExpr,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl PplFilterExec {
    fn new(input: Arc<dyn ExecutionPlan>, predicate: PplIrExpr) -> Self {
        let schema = input.schema();
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            predicate,
            schema,
            props,
        }
    }
}

impl DisplayAs for PplFilterExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PplFilterExec")
    }
}

impl ExecutionPlan for PplFilterExec {
    fn name(&self) -> &str {
        "PplFilterExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("PplFilterExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(child, self.predicate.clone())))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let predicate = self.predicate.clone();
        let schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(schema.clone(), async move {
            let (in_schema, rows) = collect_rows(&input, context).await?;
            let col_map = build_col_map(&in_schema);
            let mut kept = Vec::new();
            for r in rows {
                if try_eval_ppl_expr(&predicate, &col_map, &r)
                    .map_err(|e| DataFusionError::External(Box::new(e)))?
                    .as_bool()
                {
                    kept.push(r);
                }
            }
            rows_to_batch(&schema, &kept)
        }))
    }
}

#[derive(Debug)]
struct PplProjectExec {
    input: Arc<dyn ExecutionPlan>,
    include: bool,
    fields: Vec<String>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl PplProjectExec {
    fn new(input: Arc<dyn ExecutionPlan>, include: bool, fields: Vec<String>) -> Self {
        let in_schema = input.schema();
        let out_fields: Vec<Field> = if include {
            fields
                .iter()
                .filter_map(|name| in_schema.field_with_name(name).ok().cloned())
                .collect()
        } else {
            in_schema
                .fields()
                .iter()
                .filter(|f| !is_excluded_field(f.name(), &fields, &in_schema))
                .map(|f| (**f).clone())
                .collect()
        };
        let schema = Arc::new(Schema::new(out_fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            include,
            fields,
            schema,
            props,
        }
    }
}

impl DisplayAs for PplProjectExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PplProjectExec: include={}", self.include)
    }
}

impl ExecutionPlan for PplProjectExec {
    fn name(&self) -> &str {
        "PplProjectExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("PplProjectExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.include,
            self.fields.clone(),
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(schema.clone(), async move {
            let (in_schema, rows) = collect_rows(&input, context).await?;
            let in_map = build_col_map(&in_schema);
            let idxs: Vec<usize> = schema
                .fields()
                .iter()
                .filter_map(|f| in_map.get(f.name()).copied())
                .collect();
            let projected: Vec<Vec<CellValue>> = rows
                .into_iter()
                .map(|r| idxs.iter().map(|&i| r[i].clone()).collect())
                .collect();
            rows_to_batch(&schema, &projected)
        }))
    }
}

#[derive(Debug)]
struct PplRenameExec {
    input: Arc<dyn ExecutionPlan>,
    mappings: Vec<(String, String)>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl PplRenameExec {
    fn new(input: Arc<dyn ExecutionPlan>, mappings: Vec<(String, String)>) -> Self {
        let fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| {
                if let Some((_, new_name)) = mappings.iter().find(|(old, _)| old == f.name()) {
                    let mut renamed = Field::new(new_name, f.data_type().clone(), f.is_nullable());
                    if !f.metadata().is_empty() {
                        renamed = renamed.with_metadata(f.metadata().clone());
                    }
                    renamed
                } else {
                    (**f).clone()
                }
            })
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            mappings,
            schema,
            props,
        }
    }
}

impl DisplayAs for PplRenameExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PplRenameExec")
    }
}

impl ExecutionPlan for PplRenameExec {
    fn name(&self) -> &str {
        "PplRenameExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("PplRenameExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(child, self.mappings.clone())))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(schema.clone(), async move {
            let (_in_schema, rows) = collect_rows(&input, context).await?;
            rows_to_batch(&schema, &rows)
        }))
    }
}

#[derive(Debug)]
struct PplSortExec {
    input: Arc<dyn ExecutionPlan>,
    limit: Option<u64>,
    keys: Vec<SortKey>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl PplSortExec {
    fn new(input: Arc<dyn ExecutionPlan>, limit: Option<u64>, keys: Vec<SortKey>) -> Self {
        let schema = input.schema();
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            limit,
            keys,
            schema,
            props,
        }
    }
}

impl DisplayAs for PplSortExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PplSortExec: limit={:?}", self.limit)
    }
}

impl ExecutionPlan for PplSortExec {
    fn name(&self) -> &str {
        "PplSortExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("PplSortExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(child, self.limit, self.keys.clone())))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let keys = self.keys.clone();
        let limit = self.limit;
        let schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(schema.clone(), async move {
            let (in_schema, mut rows) = collect_rows(&input, context).await?;
            let col_map = build_col_map(&in_schema);
            let key_idxs: Vec<(Option<usize>, bool)> = keys
                .iter()
                .map(|k| (col_map.get(&k.field).copied(), k.descending))
                .collect();
            rows.sort_by(|a, b| {
                for &(idx_opt, desc) in &key_idxs {
                    let Some(idx) = idx_opt else { continue };
                    let ord = match (a[idx].as_f64(), b[idx].as_f64()) {
                        (Some(fa), Some(fb)) => {
                            fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal)
                        }
                        _ => a[idx].to_display_string().cmp(&b[idx].to_display_string()),
                    };
                    if ord != std::cmp::Ordering::Equal {
                        return if desc { ord.reverse() } else { ord };
                    }
                }
                std::cmp::Ordering::Equal
            });
            if let Some(lim) = limit {
                rows.truncate(lim as usize);
            }
            rows_to_batch(&schema, &rows)
        }))
    }
}

#[derive(Debug)]
struct PplHeadExec {
    input: Arc<dyn ExecutionPlan>,
    limit: u64,
    from: u64,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl PplHeadExec {
    fn new(input: Arc<dyn ExecutionPlan>, limit: u64, from: u64) -> Self {
        let schema = input.schema();
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            limit,
            from,
            schema,
            props,
        }
    }
}

impl DisplayAs for PplHeadExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PplHeadExec: limit={}, from={}", self.limit, self.from)
    }
}

impl ExecutionPlan for PplHeadExec {
    fn name(&self) -> &str {
        "PplHeadExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("PplHeadExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(child, self.limit, self.from)))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let from = self.from as usize;
        let limit = self.limit as usize;
        let schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(schema.clone(), async move {
            let (_in_schema, rows) = collect_rows(&input, context).await?;
            let sliced: Vec<Vec<CellValue>> = rows.into_iter().skip(from).take(limit).collect();
            rows_to_batch(&schema, &sliced)
        }))
    }
}

#[derive(Debug)]
struct PplStatsExec {
    input: Arc<dyn ExecutionPlan>,
    aggs: Vec<PplIrAggExpr>,
    by: Vec<PplIrGroupExpr>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl PplStatsExec {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        aggs: Vec<PplIrAggExpr>,
        by: Vec<PplIrGroupExpr>,
    ) -> Self {
        let in_schema = input.schema();
        let mut fields = Vec::with_capacity(aggs.len() + by.len());
        // OpenSearch 3.10.1 PPL emits aggregate columns BEFORE group-by columns.
        for a in &aggs {
            let name = a.alias.clone().unwrap_or_else(|| match &a.expr {
                PplIrExpr::Call { name, .. } => name.clone(),
                _ => "agg".to_owned(),
            });
            let dt = match parse_ppl_agg_spec(a) {
                Ok((kind, _, arg)) => ppl_agg_output_type(kind, arg.as_ref(), &in_schema, true),
                Err(_) => DataType::Float64,
            };
            fields.push(Field::new(name, dt, true));
        }
        for g in &by {
            let name = g.alias.clone().unwrap_or_else(|| match &g.expr {
                PplIrExpr::Field { name, .. } => name.clone(),
                PplIrExpr::Span { field, .. } => field.clone(),
                _ => "group".to_owned(),
            });
            let dt = match &g.expr {
                PplIrExpr::Field { name: fname, .. } => in_schema
                    .field_with_name(fname)
                    .map_or(DataType::Utf8, ppl_mapped_field_type),
                PplIrExpr::Span { field, .. } => {
                    in_schema
                        .field_with_name(field)
                        .map_or(DataType::Int32, |f| {
                            let mapped = ppl_mapped_field_type(f);
                            if is_ppl_integral_type(&mapped) {
                                mapped
                            } else {
                                DataType::Int32
                            }
                        })
                }
                _ => DataType::Utf8,
            };
            fields.push(Field::new(name, dt, true));
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            aggs,
            by,
            schema,
            props,
        }
    }
}

impl DisplayAs for PplStatsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PplStatsExec: {} agg(s)", self.aggs.len())
    }
}

impl ExecutionPlan for PplStatsExec {
    fn name(&self) -> &str {
        "PplStatsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("PplStatsExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.aggs.clone(),
            self.by.clone(),
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let aggs = self.aggs.clone();
        let by = self.by.clone();
        let schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(schema.clone(), async move {
            let plan_schema = input.schema();
            let mut specs = Vec::with_capacity(aggs.len());
            for a in &aggs {
                let (kind, _, arg) =
                    parse_ppl_agg_spec(a).map_err(|e| DataFusionError::External(Box::new(e)))?;
                let arg_dt = arg
                    .as_ref()
                    .and_then(|e| ppl_expr_data_type(e, &plan_schema).map(|(dt, _)| dt));
                let order = ppl_agg_order(arg_dt.as_ref());
                let out_type = ppl_agg_output_type(kind, arg.as_ref(), &plan_schema, true);
                specs.push((kind, arg, order, out_type));
            }

            let (in_schema, rows) = collect_rows(&input, context).await?;
            let col_map = build_col_map(&in_schema);

            // (group values, per-agg accumulator)
            let mut groups: BTreeMap<String, (Vec<CellValue>, Vec<RunningAgg>)> = BTreeMap::new();
            for row in &rows {
                let mut gvals = Vec::with_capacity(by.len());
                for g in &by {
                    gvals.push(
                        try_eval_ppl_expr(&g.expr, &col_map, row)
                            .map_err(|e| DataFusionError::External(Box::new(e)))?,
                    );
                }
                let gkey = gvals
                    .iter()
                    .map(CellValue::key_string)
                    .collect::<Vec<_>>()
                    .join("\x1e");
                let entry = groups
                    .entry(gkey)
                    .or_insert_with(|| (gvals, vec![RunningAgg::default(); specs.len()]));
                for (i, (kind, arg, order, _)) in specs.iter().enumerate() {
                    let val = match arg.as_ref() {
                        Some(e) => try_eval_ppl_expr(e, &col_map, row)
                            .map_err(|e| DataFusionError::External(Box::new(e)))?,
                        None => CellValue::Int(1),
                    };
                    entry.1[i].push(*kind, &val, *order);
                }
            }

            let mut out_rows: Vec<Vec<CellValue>> = groups
                .into_values()
                .map(|(gvals, accs)| {
                    let mut row = Vec::with_capacity(specs.len() + gvals.len());
                    for (i, (kind, arg, _, out_type)) in specs.iter().enumerate() {
                        row.push(accs[i].finalize(*kind, arg.is_some(), out_type, true));
                    }
                    row.extend(gvals);
                    row
                })
                .collect();
            if out_rows.is_empty() && by.is_empty() {
                let empty = RunningAgg::default();
                let mut row = Vec::with_capacity(specs.len());
                for (kind, arg, _, out_type) in &specs {
                    row.push(empty.finalize(*kind, arg.is_some(), out_type, true));
                }
                out_rows.push(row);
            }

            rows_to_batch(&schema, &out_rows)
        }))
    }
}

fn wildcard_matches(pattern: &str, text: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut rest = text;
    let first = parts[0];
    if !first.is_empty() {
        let Some(after) = rest.strip_prefix(first) else {
            return false;
        };
        rest = after;
    }
    let last = parts[parts.len() - 1];
    if !last.is_empty() {
        let Some(before) = rest.strip_suffix(last) else {
            return false;
        };
        rest = before;
    }
    for part in &parts[1..parts.len() - 1] {
        if part.is_empty() {
            continue;
        }
        let Some(pos) = rest.find(part) else {
            return false;
        };
        rest = &rest[pos + part.len()..];
    }
    true
}

fn is_excluded_field(name: &str, excl_fields: &[String], schema: &Schema) -> bool {
    if name == SCORE_COLUMN_NAME || excl_fields.iter().any(|f| f == name) {
        return true;
    }
    // Exclude multi-field subfields (`title.eng`, `title.raw`) when the parent
    // scalar column (`title`) itself is present in the schema and excluded.
    // Object/nested parents (`comments`, `meta`) are not columns in the schema,
    // so their leaf columns (`comments.author`, `meta.a`) are preserved.
    excl_fields.iter().any(|excl| {
        schema.field_with_name(excl).is_ok()
            && name.len() > excl.len() + 1
            && name.starts_with(excl.as_str())
            && name.as_bytes()[excl.len()] == b'.'
    })
}

fn resolve_project_fields(
    include: bool,
    fields: &[String],
    schema: &Schema,
) -> QuorixResult<Vec<String>> {
    let mut resolved: Vec<String> = Vec::new();
    for field in fields {
        if field.contains('*') {
            let mut matched = false;
            for f in schema.fields() {
                let name = f.name();
                if name == SCORE_COLUMN_NAME || !wildcard_matches(field, name) {
                    continue;
                }
                matched = true;
                if !resolved.iter().any(|existing| existing == name) {
                    resolved.push(name.clone());
                }
            }
            if !matched {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("wildcard pattern [{field}] matches no fields"),
                });
            }
        } else {
            if include {
                validate_field_exists(field, schema)?;
            }
            if !resolved.iter().any(|existing| existing == field) {
                resolved.push(field.clone());
            }
        }
    }
    if !include {
        let remaining = schema
            .fields()
            .iter()
            .filter(|f| !is_excluded_field(f.name(), &resolved, schema))
            .count();
        if remaining == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "Invalid field exclusion: operation would exclude all fields from the result set".to_owned(),
            });
        }
    }
    Ok(resolved)
}

fn validate_field_exists(field: &str, schema: &Schema) -> QuorixResult<()> {
    if matches!(
        field,
        "_id" | "_index" | "_score" | "_sort" | "_routing" | "_maxscore"
    ) {
        return Ok(());
    }
    let exact = schema.field_with_name(field).is_ok();
    let prefix = format!("{field}.");
    let nested = schema
        .fields()
        .iter()
        .any(|f| f.name().starts_with(&prefix) || field.starts_with(&format!("{}.", f.name())));
    if !exact && !nested {
        return Err(QuorixError::IllegalArgument {
            reason: format!("Field [{field}] not found."),
        });
    }
    Ok(())
}

fn validate_fields_exist(fields: &[String], schema: &Schema) -> QuorixResult<()> {
    for field in fields {
        validate_field_exists(field, schema)?;
    }
    Ok(())
}

/// Collects the fields that filters, aggregations and join conditions of `plan` read.
///
/// OpenSearch evaluates those on the indexed values of a field, while a plain projection shows
/// the stored `_source` number (see [`QuorixTableProvider::set_doc_value_fields`]).
pub fn collect_ppl_doc_value_fields(plan: &PplLogicalPlan) -> BTreeSet<String> {
    let mut out = Vec::new();
    doc_value_walk(plan, &mut out);
    out.into_iter().collect()
}

fn doc_value_walk(plan: &PplLogicalPlan, out: &mut Vec<String>) {
    match plan {
        PplLogicalPlan::Filter {
            input, predicate, ..
        } => {
            doc_value_walk(input, out);
            collect_ir_fields(predicate, out);
        }
        PplLogicalPlan::Stats {
            input, aggs, by, ..
        }
        | PplLogicalPlan::EventStats {
            input, aggs, by, ..
        }
        | PplLogicalPlan::StreamStats {
            input, aggs, by, ..
        } => {
            doc_value_walk(input, out);
            for agg in aggs {
                collect_ir_fields(&agg.expr, out);
            }
            for group in by {
                collect_ir_fields(&group.expr, out);
            }
        }
        PplLogicalPlan::Top {
            input, fields, by, ..
        }
        | PplLogicalPlan::Rare {
            input, fields, by, ..
        } => {
            doc_value_walk(input, out);
            out.extend(fields.iter().chain(by).cloned());
        }
        PplLogicalPlan::Join {
            left, right, on, ..
        } => {
            doc_value_walk(left, out);
            doc_value_walk(right, out);
            if let Some(expr) = on {
                collect_ir_fields(expr, out);
            }
        }
        PplLogicalPlan::Append { left, right } => {
            doc_value_walk(left, out);
            doc_value_walk(right, out);
        }
        PplLogicalPlan::Project { input, .. }
        | PplLogicalPlan::Rename { input, .. }
        | PplLogicalPlan::Eval { input, .. }
        | PplLogicalPlan::Sort { input, .. }
        | PplLogicalPlan::Head { input, .. }
        | PplLogicalPlan::Dedup { input, .. }
        | PplLogicalPlan::FillNull { input, .. }
        | PplLogicalPlan::Parse { input, .. }
        | PplLogicalPlan::Grok { input, .. }
        | PplLogicalPlan::Rex { input, .. }
        | PplLogicalPlan::Patterns { input, .. }
        | PplLogicalPlan::Spath { input, .. }
        | PplLogicalPlan::MvExpand { input, .. }
        | PplLogicalPlan::Lookup { input, .. } => doc_value_walk(input, out),
        PplLogicalPlan::Explain { plan } => doc_value_walk(plan, out),
        PplLogicalPlan::Scan { .. } | PplLogicalPlan::Describe { .. } => {}
    }
}

fn validate_filter_fields(predicate: &PplIrExpr, schema: &Schema) -> QuorixResult<()> {
    let mut fields = Vec::new();
    collect_ir_fields(predicate, &mut fields);
    for field in fields {
        validate_field_exists(&field, schema)?;
    }
    Ok(())
}

fn collect_ir_fields(expr: &PplIrExpr, out: &mut Vec<String>) {
    match expr {
        PplIrExpr::Field { name, .. } => out.push(name.clone()),
        PplIrExpr::Span {
            field, interval, ..
        } => {
            out.push(field.clone());
            collect_ir_fields(interval, out);
        }
        PplIrExpr::Unary { expr, .. } | PplIrExpr::IsNull { expr, .. } => {
            collect_ir_fields(expr, out);
        }
        PplIrExpr::Binary { left, right, .. } => {
            collect_ir_fields(left, out);
            collect_ir_fields(right, out);
        }
        PplIrExpr::Call { name, args, .. } => {
            let skip_first = name.eq_ignore_ascii_case("timestampdiff");
            for (idx, arg) in args.iter().enumerate() {
                if skip_first && idx == 0 && matches!(arg, PplIrExpr::Field { .. }) {
                    continue;
                }
                collect_ir_fields(arg, out);
            }
        }
        PplIrExpr::Array { elements, .. } => {
            for el in elements {
                collect_ir_fields(el, out);
            }
        }
        PplIrExpr::InList { expr, values, .. } => {
            collect_ir_fields(expr, out);
            for v in values {
                collect_ir_fields(v, out);
            }
        }
        PplIrExpr::InSubsearch { expr, .. } => collect_ir_fields(expr, out),
        PplIrExpr::Literal(_) | PplIrExpr::Subsearch { .. } => {}
    }
}

#[derive(Debug, Clone, Default)]
struct ConflictScanDemand {
    output_limited: bool,
    referenced: BTreeSet<String>,
    excluded: BTreeSet<String>,
}

fn extend_ir_fields(expr: &PplIrExpr, out: &mut BTreeSet<String>) {
    let mut fields = Vec::new();
    collect_ir_fields(expr, &mut fields);
    out.extend(fields);
}

fn field_referenced_by(field: &str, pattern: &str) -> bool {
    if pattern.contains('*') {
        wildcard_matches(pattern, field)
    } else {
        field == pattern
            || (field.len() > pattern.len() + 1
                && field.starts_with(pattern)
                && field.as_bytes()[pattern.len()] == b'.')
            || (pattern.len() > field.len() + 1
                && pattern.starts_with(field)
                && pattern.as_bytes()[field.len()] == b'.')
    }
}

fn field_excluded_by(field: &str, pattern: &str) -> bool {
    if pattern.contains('*') {
        wildcard_matches(pattern, field)
    } else {
        field == pattern
            || (field.len() > pattern.len() + 1
                && field.starts_with(pattern)
                && field.as_bytes()[pattern.len()] == b'.')
    }
}

/// Omits structural-conflict columns only when the table has conflicts, no command refers to
/// them, and the plan limits output or explicitly excludes every conflicting column.
fn ppl_output_names_score(plan: &PplLogicalPlan) -> bool {
    match plan {
        PplLogicalPlan::Project {
            include: true,
            fields,
            ..
        } => fields.iter().any(|f| f == SCORE_COLUMN_NAME),
        PplLogicalPlan::Project { include: false, .. } => false,
        PplLogicalPlan::Rename {
            input, mappings, ..
        } => {
            mappings.iter().any(|(_, to)| to == SCORE_COLUMN_NAME) || ppl_output_names_score(input)
        }
        PplLogicalPlan::Eval {
            input, assignments, ..
        } => {
            assignments.iter().any(|a| a.target == SCORE_COLUMN_NAME)
                || ppl_output_names_score(input)
        }
        PplLogicalPlan::Filter { input, .. }
        | PplLogicalPlan::Sort { input, .. }
        | PplLogicalPlan::Head { input, .. }
        | PplLogicalPlan::Dedup { input, .. }
        | PplLogicalPlan::FillNull { input, .. }
        | PplLogicalPlan::Parse { input, .. }
        | PplLogicalPlan::Grok { input, .. }
        | PplLogicalPlan::Rex { input, .. }
        | PplLogicalPlan::Spath { input, .. }
        | PplLogicalPlan::MvExpand { input, .. }
        | PplLogicalPlan::EventStats { input, .. }
        | PplLogicalPlan::StreamStats { input, .. }
        | PplLogicalPlan::Lookup { input, .. } => ppl_output_names_score(input),
        PplLogicalPlan::Join { left, right, .. } | PplLogicalPlan::Append { left, right } => {
            ppl_output_names_score(left) || ppl_output_names_score(right)
        }
        PplLogicalPlan::Scan { .. }
        | PplLogicalPlan::Stats { .. }
        | PplLogicalPlan::Top { .. }
        | PplLogicalPlan::Rare { .. }
        | PplLogicalPlan::Patterns { .. }
        | PplLogicalPlan::Describe { .. }
        | PplLogicalPlan::Explain { .. } => false,
    }
}

fn drop_score_column(batches: Vec<RecordBatch>) -> DfResult<Vec<RecordBatch>> {
    let mut out = Vec::with_capacity(batches.len());
    for batch in batches {
        let schema = batch.schema();
        if schema.index_of(SCORE_COLUMN_NAME).is_err() {
            out.push(batch);
            continue;
        }
        let indices: Vec<usize> = schema
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, f)| f.name() != SCORE_COLUMN_NAME)
            .map(|(idx, _)| idx)
            .collect();
        out.push(batch.project(&indices)?);
    }
    Ok(out)
}

fn compute_conflict_free_projection(
    schema: &Schema,
    demand: &ConflictScanDemand,
) -> Option<Vec<usize>> {
    let has_conflict = schema.fields().iter().any(|f| {
        f.metadata()
            .contains_key(crate::scan::FIELD_CONFLICT_METADATA_KEY)
    });
    if !has_conflict {
        return None;
    }
    let mut projection = Vec::with_capacity(schema.fields().len());
    for (idx, field) in schema.fields().iter().enumerate() {
        if field
            .metadata()
            .contains_key(crate::scan::FIELD_CONFLICT_METADATA_KEY)
        {
            if demand
                .referenced
                .iter()
                .any(|p| field_referenced_by(field.name(), p))
            {
                return None;
            }
            let droppable = demand.output_limited
                || demand
                    .excluded
                    .iter()
                    .any(|p| field_excluded_by(field.name(), p));
            if !droppable {
                return None;
            }
        } else {
            projection.push(idx);
        }
    }
    Some(projection)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conflict_free_projection_leaves_clean_tables_untouched() {
        let clean = Schema::new(vec![
            Field::new("msg", DataType::Utf8, true),
            Field::new("v", DataType::Int64, true),
        ]);
        let demand = ConflictScanDemand {
            output_limited: true,
            referenced: BTreeSet::from(["msg".to_owned()]),
            excluded: BTreeSet::new(),
        };
        assert_eq!(compute_conflict_free_projection(&clean, &demand), None);
    }
}
