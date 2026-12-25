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

use crate::ppl::ast::{RexMode, SortKey};
use crate::ppl::ir::{PplIrAggExpr, PplIrExpr, PplIrGroupExpr, PplLogicalPlan};
use crate::ppl::parse_and_lower_ppl;
use crate::ppl_exec::grok::{CompiledGrok, CompiledParse, CompiledRex};
use crate::ppl_exec::ops::{
    CellValue, EvalExec, FillNullExec, MvExpandExec, ParseGrokRexExec, ParseGrokRexKind, SpathExec,
    TopRareExec, TopRareMode, build_col_map, collect_rows, eval_ppl_expr,
    futures_stream_from_async, make_plan_properties, rows_to_batch,
};
use crate::ppl_exec::stateful::{
    DedupExec, EventStatsExec, JoinAppendExec, LookupExec, StreamStatsExec,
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
        collect_plan(physical, task_ctx)
            .await
            .map_err(df_to_quorix_error)
    }

    /// Lowers a [`PplLogicalPlan`] into a DataFusion [`ExecutionPlan`] tree.
    pub fn lower_to_plan(
        &self,
        plan: &PplLogicalPlan,
        security: &SecurityContext,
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
                let exec = if let Some(ref segments) = entry.segments {
                    let mut mv = entry.multi_value_fields.clone();
                    mv.extend(multi_value_fields.iter().cloned());
                    let scan_provider =
                        QuorixTableProvider::new(segments.clone(), security.clone(), mv);
                    scan_provider.set_doc_value_fields(doc_value_fields);
                    Arc::new(
                        scan_provider
                            .build_scan_exec(None, &[], None)
                            .map_err(df_to_quorix_error)?,
                    ) as Arc<dyn ExecutionPlan>
                } else {
                    entry.provider.set_doc_value_fields(doc_value_fields);
                    entry
                        .provider
                        .build_exec(None, &[], None)
                        .map_err(df_to_quorix_error)?
                };
                Ok(exec)
            }
            PplLogicalPlan::Filter {
                input, predicate, ..
            } => {
                let child = self.lower_to_plan(input, security)?;
                validate_filter_fields(predicate, &child.schema())?;
                Ok(Arc::new(PplFilterExec::new(child, predicate.clone())))
            }
            PplLogicalPlan::Project {
                input,
                include,
                fields,
            } => {
                let child = self.lower_to_plan(input, security)?;
                let schema = child.schema();
                let resolved_fields = resolve_project_fields(*include, fields, &schema)?;
                Ok(Arc::new(PplProjectExec::new(
                    child,
                    *include,
                    resolved_fields,
                )))
            }
            PplLogicalPlan::Rename { input, mappings } => {
                let child = self.lower_to_plan(input, security)?;
                Ok(Arc::new(PplRenameExec::new(child, mappings.clone())))
            }
            PplLogicalPlan::Eval {
                input, assignments, ..
            } => {
                let child = self.lower_to_plan(input, security)?;
                Ok(Arc::new(EvalExec::new(child, assignments.clone())))
            }
            PplLogicalPlan::Stats {
                input, aggs, by, ..
            } => {
                let child = self.lower_to_plan(input, security)?;
                let schema = child.schema();
                for group in by {
                    validate_filter_fields(&group.expr, &schema)?;
                }
                Ok(Arc::new(PplStatsExec::new(child, aggs.clone(), by.clone())))
            }
            PplLogicalPlan::EventStats {
                input, aggs, by, ..
            } => {
                let child = self.lower_to_plan(input, security)?;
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
                aggs,
                by,
                ..
            } => {
                let child = self.lower_to_plan(input, security)?;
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
                let child = self.lower_to_plan(input, security)?;
                let schema = child.schema();
                for key in keys {
                    validate_field_exists(&key.field, &schema)?;
                }
                Ok(Arc::new(PplSortExec::new(child, *limit, keys.clone())))
            }
            PplLogicalPlan::Head { input, limit, from } => {
                let child = self.lower_to_plan(input, security)?;
                Ok(Arc::new(PplHeadExec::new(child, *limit, *from)))
            }
            PplLogicalPlan::Top {
                input,
                limit,
                fields,
                by,
            } => {
                let child = self.lower_to_plan(input, security)?;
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
                let child = self.lower_to_plan(input, security)?;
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
                let child = self.lower_to_plan(input, security)?;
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
                let child = self.lower_to_plan(input, security)?;
                Ok(Arc::new(FillNullExec::new(child, mode.clone())))
            }
            PplLogicalPlan::Parse {
                input,
                field,
                pattern,
            } => {
                let child = self.lower_to_plan(input, security)?;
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
                let child = self.lower_to_plan(input, security)?;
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
                let child = self.lower_to_plan(input, security)?;
                let target_field = field.clone().unwrap_or_else(|| "_raw".to_owned());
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
                let child = self.lower_to_plan(input, security)?;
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
                let child = self.lower_to_plan(input, security)?;
                Ok(Arc::new(MvExpandExec::new(child, field.clone(), *limit)))
            }
            PplLogicalPlan::Join {
                left,
                right,
                join_type,
                on,
                ..
            } => {
                let l = self.lower_to_plan(left, security)?;
                let r = self.lower_to_plan(right, security)?;
                Ok(Arc::new(JoinAppendExec::new_join(
                    l,
                    r,
                    *join_type,
                    on.clone(),
                    Arc::clone(&self.breaker),
                )))
            }
            PplLogicalPlan::Append { left, right } => {
                let l = self.lower_to_plan(left, security)?;
                let r = self.lower_to_plan(right, security)?;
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
                let child = self.lower_to_plan(input, security)?;
                let lookup_scan = self.lower_to_plan(
                    &PplLogicalPlan::Scan {
                        index_pattern: table.clone(),
                        required_fields: BTreeSet::new(),
                        multi_value_fields: BTreeSet::new(),
                    },
                    security,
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
            PplLogicalPlan::Patterns { input, .. } => self.lower_to_plan(input, security),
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
            let kept: Vec<Vec<CellValue>> = rows
                .into_iter()
                .filter(|r| eval_ppl_expr(&predicate, &col_map, r).as_bool())
                .collect();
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
            fields.push(Field::new(
                name,
                stats_agg_output_type(&a.expr, &in_schema),
                true,
            ));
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
                    .map_or(DataType::Utf8, ppl_mapped_type),
                PplIrExpr::Span { field, .. } => {
                    in_schema
                        .field_with_name(field)
                        .map_or(DataType::Int32, |f| {
                            let mapped = ppl_mapped_type(f);
                            if is_integral_type(&mapped) {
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
            let (in_schema, rows) = collect_rows(&input, context).await?;
            let col_map = build_col_map(&in_schema);

            #[derive(Clone, Default)]
            struct StatsAcc {
                cnt: u64,
                sum: f64,
                min: Option<f64>,
                max: Option<f64>,
                distinct: BTreeSet<String>,
            }
            // (group values, per-agg accumulator)
            let mut groups: BTreeMap<String, (Vec<CellValue>, Vec<StatsAcc>)> = BTreeMap::new();
            for row in &rows {
                let gvals: Vec<CellValue> = by
                    .iter()
                    .map(|g| eval_ppl_expr(&g.expr, &col_map, row))
                    .collect();
                let gkey = gvals
                    .iter()
                    .map(CellValue::key_string)
                    .collect::<Vec<_>>()
                    .join("\x1e");
                let entry = groups
                    .entry(gkey)
                    .or_insert_with(|| (gvals, vec![StatsAcc::default(); aggs.len()]));
                for (i, a) in aggs.iter().enumerate() {
                    if let PplIrExpr::Call { name, args, .. } = &a.expr {
                        let lower = name.to_ascii_lowercase();
                        match lower.as_str() {
                            "count" => {
                                entry.1[i].cnt += 1;
                            }
                            "dc" | "distinct_count" | "cardinality" | "dc_exact" => {
                                if let Some(arg) = args.first() {
                                    let val = eval_ppl_expr(arg, &col_map, row);
                                    if !val.is_null() {
                                        entry.1[i].distinct.insert(val.key_string());
                                    }
                                }
                            }
                            _ => {
                                if let Some(arg) = args.first()
                                    && let Some(v) = eval_ppl_expr(arg, &col_map, row).as_f64()
                                {
                                    entry.1[i].cnt += 1;
                                    entry.1[i].sum += v;
                                    entry.1[i].min = Some(entry.1[i].min.map_or(v, |m| m.min(v)));
                                    entry.1[i].max = Some(entry.1[i].max.map_or(v, |m| m.max(v)));
                                }
                            }
                        }
                    }
                }
            }

            let out_rows: Vec<Vec<CellValue>> = groups
                .into_values()
                .map(|(gvals, accs)| {
                    let mut row = Vec::with_capacity(aggs.len() + gvals.len());
                    for (i, a) in aggs.iter().enumerate() {
                        let acc = &accs[i];
                        let val = if let PplIrExpr::Call { name, .. } = &a.expr {
                            let lower = name.to_ascii_lowercase();
                            let integral = stats_agg_is_integral(&a.expr, &in_schema);
                            match lower.as_str() {
                                "count" => CellValue::Int(acc.cnt as i64),
                                "dc" | "distinct_count" | "cardinality" | "dc_exact" => {
                                    CellValue::Int(acc.distinct.len() as i64)
                                }
                                "sum" => {
                                    if integral {
                                        CellValue::Int(acc.sum as i64)
                                    } else {
                                        CellValue::Float(acc.sum)
                                    }
                                }
                                "avg" | "mean" => {
                                    if acc.cnt == 0 {
                                        CellValue::Null
                                    } else {
                                        CellValue::Float(acc.sum / acc.cnt as f64)
                                    }
                                }
                                "min" => acc.min.map_or(CellValue::Null, |v| {
                                    if integral {
                                        CellValue::Int(v as i64)
                                    } else {
                                        CellValue::Float(v)
                                    }
                                }),
                                "max" => acc.max.map_or(CellValue::Null, |v| {
                                    if integral {
                                        CellValue::Int(v as i64)
                                    } else {
                                        CellValue::Float(v)
                                    }
                                }),
                                _ => CellValue::Int(acc.cnt as i64),
                            }
                        } else {
                            CellValue::Int(acc.cnt as i64)
                        };
                        row.push(val);
                    }
                    row.extend(gvals);
                    row
                })
                .collect();

            rows_to_batch(&schema, &out_rows)
        }))
    }
}

fn is_integral_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    )
}

fn ppl_mapped_type(field: &Field) -> DataType {
    if let Some(ft) = field.metadata().get("quorix.field_type") {
        match ft.as_str() {
            "byte" => return DataType::Int8,
            "short" => return DataType::Int16,
            "integer" | "int" => return DataType::Int32,
            "long" | "i64" => return DataType::Int64,
            "unsigned_long" => return DataType::UInt64,
            "float" | "half_float" => return DataType::Float32,
            "double" | "f64" | "scaled_float" => return DataType::Float64,
            "boolean" | "bool" => return DataType::Boolean,
            "date" | "date_nanos" | "timestamp" => {
                return DataType::Timestamp(
                    datafusion::arrow::datatypes::TimeUnit::Millisecond,
                    None,
                );
            }
            _ => {}
        }
    }
    field.data_type().clone()
}

fn stats_agg_is_integral(expr: &PplIrExpr, schema: &Schema) -> bool {
    let PplIrExpr::Call { name, args, .. } = expr else {
        return true;
    };
    match name.to_ascii_lowercase().as_str() {
        "count" | "dc" | "distinct_count" | "cardinality" | "dc_exact" => true,
        "sum" | "min" | "max" => args.first().is_some_and(|arg| match arg {
            PplIrExpr::Field { name, .. } => schema
                .field_with_name(name)
                .is_ok_and(|f| is_integral_type(&ppl_mapped_type(f))),
            _ => false,
        }),
        _ => false,
    }
}

fn stats_agg_output_type(expr: &PplIrExpr, schema: &Schema) -> DataType {
    let PplIrExpr::Call { name, args, .. } = expr else {
        return DataType::Float64;
    };
    match name.to_ascii_lowercase().as_str() {
        "count" | "dc" | "distinct_count" | "cardinality" | "dc_exact" => DataType::Int64,
        "avg" | "mean" => DataType::Float64,
        "sum" => {
            if stats_agg_is_integral(expr, schema) {
                DataType::Int64
            } else {
                DataType::Float64
            }
        }
        "min" | "max" => args
            .first()
            .and_then(|arg| match arg {
                PplIrExpr::Field { name, .. } => schema.field_with_name(name).ok(),
                _ => None,
            })
            .map_or(DataType::Float64, ppl_mapped_type),
        _ => DataType::Float64,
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
fn collect_ppl_doc_value_fields(plan: &PplLogicalPlan) -> BTreeSet<String> {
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
        PplIrExpr::Call { args, .. } => {
            for arg in args {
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
