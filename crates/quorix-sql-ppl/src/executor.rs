//! SQL-to-DataFusion execution helper (`QuorixSqlExecutor`) wiring parsed Quorix SQL IR
//! to [`QuorixTableProvider`] / [`QuorixScanExec`] inside a DataFusion [`SessionContext`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{Array, ArrayRef, BooleanArray, Int32Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::TableProvider;
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
use datafusion::prelude::SessionContext;
use quorix_common::SecurityContext;
use quorix_index::SegmentReader;
use quorix_query::Query;

use crate::scan::{LocalIndexMember, QuorixTableProvider, SCORE_COLUMN_NAME};
use crate::sql::{IrExpr, IrProjection, LogicalPlan, parse_and_lower};

/// Executes OpenSearch SQL queries over registered Quorix `.qseg` indices via Apache DataFusion.
pub struct QuorixSqlExecutor {
    ctx: SessionContext,
    dotted_fields: Mutex<BTreeSet<String>>,
    field_types: Mutex<BTreeMap<String, String>>,
    known_tables: Mutex<BTreeSet<String>>,
    providers: Mutex<Vec<Arc<QuorixTableProvider>>>,
}

impl Default for QuorixSqlExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl QuorixSqlExecutor {
    /// Creates a new [`QuorixSqlExecutor`] backed by a fresh DataFusion [`SessionContext`].
    #[must_use]
    pub fn new() -> Self {
        let ctx = SessionContext::new();
        register_full_text_udfs(&ctx);
        Self {
            ctx,
            dotted_fields: Mutex::new(BTreeSet::new()),
            field_types: Mutex::new(BTreeMap::new()),
            known_tables: Mutex::new(BTreeSet::new()),
            providers: Mutex::new(Vec::new()),
        }
    }

    /// Returns a reference to the underlying DataFusion [`SessionContext`].
    #[must_use]
    pub const fn session_context(&self) -> &SessionContext {
        &self.ctx
    }

    /// Registers an index backed by `segments` under `security` and `multi_value_fields`.
    pub fn register_index(
        &self,
        index_name: &str,
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
    ) -> DfResult<Arc<QuorixTableProvider>> {
        let provider = Arc::new(QuorixTableProvider::new(
            segments,
            security,
            multi_value_fields,
        ));
        self.record_table(index_name, &provider);
        self.ctx
            .register_table(index_name, Arc::clone(&provider) as Arc<_>)?;
        Ok(provider)
    }

    /// Registers a logical table backed by multiple local concrete indices, each with its own
    /// security context and optional base query (e.g. alias filter).
    pub fn register_multi_index(
        &self,
        table_name: &str,
        members: Vec<LocalIndexMember>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        expose_index_col: bool,
    ) -> DfResult<Arc<QuorixTableProvider>> {
        let provider = Arc::new(
            QuorixTableProvider::from_members(
                members,
                security,
                multi_value_fields,
                expose_index_col,
            )
            .map_err(crate::remote_scan::quorix_to_df_err)?,
        );
        self.record_table(table_name, &provider);
        self.ctx
            .register_table(table_name, Arc::clone(&provider) as Arc<_>)?;
        Ok(provider)
    }

    fn record_table(&self, table_name: &str, provider: &Arc<QuorixTableProvider>) {
        self.known_tables
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(table_name.to_owned());
        self.record_dotted_fields(provider);
    }

    /// Registers an index with an explicit Arrow schema (useful when FLS-denied columns must
    /// remain present as all-null columns instead of being omitted).
    pub fn register_index_with_schema(
        &self,
        index_name: &str,
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        schema: SchemaRef,
    ) -> DfResult<Arc<QuorixTableProvider>> {
        let provider = Arc::new(QuorixTableProvider::with_schema(
            segments,
            security,
            multi_value_fields,
            schema,
        ));
        self.record_table(index_name, &provider);
        self.ctx
            .register_table(index_name, Arc::clone(&provider) as Arc<_>)?;
        Ok(provider)
    }

    /// Registers an index with an explicit schema and a pre-lowered [`quorix_query::Query`].
    pub fn register_index_with_schema_and_query(
        &self,
        index_name: &str,
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        schema: SchemaRef,
        query: Query,
    ) -> DfResult<Arc<QuorixTableProvider>> {
        let provider = Arc::new(
            QuorixTableProvider::with_schema(segments, security, multi_value_fields, schema)
                .with_query(query),
        );
        self.record_table(index_name, &provider);
        self.ctx
            .register_table(index_name, Arc::clone(&provider) as Arc<_>)?;
        Ok(provider)
    }

    /// Registers an index with a pre-lowered [`quorix_query::Query`] whose BM25 scores populate
    /// `_score: Float32`.
    pub fn register_index_with_query(
        &self,
        index_name: &str,
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        query: Query,
    ) -> DfResult<Arc<QuorixTableProvider>> {
        let provider = Arc::new(
            QuorixTableProvider::new(segments, security, multi_value_fields).with_query(query),
        );
        self.record_table(index_name, &provider);
        self.ctx
            .register_table(index_name, Arc::clone(&provider) as Arc<_>)?;
        Ok(provider)
    }

    /// Registers a table backed by a remote per-unit Arrow batch source.
    pub fn register_remote_table(
        &self,
        index_name: &str,
        source: Arc<dyn crate::remote_scan::RemoteUnitSource>,
        query: Option<Query>,
        query_dsl: Option<Vec<u8>>,
    ) -> DfResult<Arc<QuorixTableProvider>> {
        let mut provider = QuorixTableProvider::from_remote(source);
        if let Some(q) = query {
            provider = provider.with_query(q);
        }
        if let Some(dsl) = query_dsl {
            provider = provider.with_base_query_dsl(dsl);
        }
        let provider = Arc::new(provider);
        self.record_table(index_name, &provider);
        self.ctx
            .register_table(index_name, Arc::clone(&provider) as Arc<_>)?;
        Ok(provider)
    }

    fn record_dotted_fields(&self, provider: &Arc<QuorixTableProvider>) {
        self.providers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Arc::clone(provider));
        let mut fields = self.dotted_fields.lock().unwrap_or_else(|p| p.into_inner());
        let mut field_types = self.field_types.lock().unwrap_or_else(|p| p.into_inner());
        for field in provider.schema().fields() {
            if field.name().contains('.') {
                fields.insert(field.name().clone());
            }
            if let Some(ft) = field.metadata().get("quorix.field_type") {
                field_types.insert(field.name().clone(), ft.clone());
            }
        }
    }

    /// Parses and lowers `sql` using [`crate::sql::parse_and_lower`], then executes it via
    /// DataFusion returning the materialized Arrow [`RecordBatch`]es.
    pub async fn execute_sql(&self, sql: &str) -> DfResult<Vec<RecordBatch>> {
        let (_plan, batches) = self.parse_lower_and_execute(sql).await?;
        Ok(batches)
    }

    /// Parses `sql` via [`crate::sql::parse_and_lower`] and returns the lowered [`LogicalPlan`]
    /// alongside its materialized Arrow [`RecordBatch`]es.
    pub async fn parse_lower_and_execute(
        &self,
        sql: &str,
    ) -> DfResult<(LogicalPlan, Vec<RecordBatch>)> {
        let plan = parse_and_lower(sql).map_err(|e| DataFusionError::Plan(e.to_string()))?;
        let doc_value_fields = collect_sql_doc_value_fields(&plan);
        for provider in self
            .providers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
        {
            provider.set_doc_value_fields(doc_value_fields.clone());
        }
        let mut batches = match &plan {
            LogicalPlan::ShowTables { pattern } => self.execute_show_tables(pattern.as_deref())?,
            LogicalPlan::DescribeTables { pattern } => {
                self.execute_describe_tables(pattern.as_deref()).await?
            }
            _ => {
                let known_fields: BTreeSet<String> = {
                    let guard = self.dotted_fields.lock().unwrap_or_else(|p| p.into_inner());
                    guard.clone()
                };
                let known_tables: BTreeSet<String> = {
                    let guard = self.known_tables.lock().unwrap_or_else(|p| p.into_inner());
                    guard.clone()
                };
                let rewritten = rewrite_sql_for_datafusion(sql, &known_fields, &known_tables);
                let rewritten = expand_wildcards_without_score(&rewritten, &self.ctx).await;
                let df = self.ctx.sql(&rewritten).await?;
                let arrow_schema = Arc::new(df.schema().as_arrow().clone());
                let mut batches = df.collect().await?;
                if let Some(keys) = implicit_group_key_columns(&plan) {
                    batches = sort_by_group_keys(batches, &keys)?;
                }
                if batches.is_empty() && !arrow_schema.fields().is_empty() {
                    batches.push(RecordBatch::new_empty(arrow_schema));
                }
                batches
            }
        };
        let field_types = self
            .field_types
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        annotate_sql_batches(&plan, &mut batches, &field_types)?;
        Ok((plan, batches))
    }

    fn execute_show_tables(&self, pattern: Option<&str>) -> DfResult<Vec<RecordBatch>> {
        let mut names: Vec<String> = self
            .ctx
            .catalog("datafusion")
            .and_then(|c| c.schema("public"))
            .map(|s| s.table_names())
            .unwrap_or_default();
        names.sort();
        if let Some(pat) = pattern {
            names.retain(|n| sql_like_matches(n, pat));
        }
        let n = names.len();
        let keyword_field = |name: &str| {
            let mut meta = std::collections::HashMap::with_capacity(1);
            meta.insert("quorix.field_type".to_owned(), "keyword".to_owned());
            Field::new(name, DataType::Utf8, true).with_metadata(meta)
        };
        let schema = Arc::new(Schema::new(vec![
            keyword_field("TABLE_CAT"),
            keyword_field("TABLE_SCHEM"),
            keyword_field("TABLE_NAME"),
            keyword_field("TABLE_TYPE"),
            keyword_field("REMARKS"),
            keyword_field("TYPE_CAT"),
            keyword_field("TYPE_SCHEM"),
            keyword_field("TYPE_NAME"),
            keyword_field("SELF_REFERENCING_COL_NAME"),
            keyword_field("REF_GENERATION"),
        ]));
        let nulls: Vec<Option<&str>> = vec![None; n];
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["docker-cluster"; n])),
                Arc::new(StringArray::from(nulls.clone())),
                Arc::new(StringArray::from(names)),
                Arc::new(StringArray::from(vec!["BASE TABLE"; n])),
                Arc::new(StringArray::from(nulls.clone())),
                Arc::new(StringArray::from(nulls.clone())),
                Arc::new(StringArray::from(nulls.clone())),
                Arc::new(StringArray::from(nulls.clone())),
                Arc::new(StringArray::from(nulls.clone())),
                Arc::new(StringArray::from(nulls)),
            ],
        )?;
        Ok(vec![batch])
    }

    async fn execute_describe_tables(&self, pattern: Option<&str>) -> DfResult<Vec<RecordBatch>> {
        let Some(schema_provider) = self
            .ctx
            .catalog("datafusion")
            .and_then(|c| c.schema("public"))
        else {
            return Ok(Vec::new());
        };
        let mut names = schema_provider.table_names();
        names.sort();
        if let Some(pat) = pattern {
            names.retain(|n| sql_like_matches(n, pat));
        }
        let mut table_names = Vec::new();
        let mut col_names = Vec::new();
        let mut type_names = Vec::new();
        let mut ordinal_positions = Vec::new();
        for tname in names {
            if let Some(table) = schema_provider.table(&tname).await? {
                let mut pos: i32 = 0;
                let table_schema = table.schema();
                let columns: Vec<String> = table_schema
                    .fields()
                    .iter()
                    .filter(|f| f.name() != SCORE_COLUMN_NAME)
                    .map(|f| f.name().clone())
                    .collect();
                for column in crate::field_order::flat_order(&columns) {
                    let Ok(field) = table_schema.field_with_name(&column) else {
                        continue;
                    };
                    pos += 1;
                    table_names.push(tname.clone());
                    col_names.push(field.name().clone());
                    ordinal_positions.push(Some(pos));
                    type_names.push(
                        field
                            .metadata()
                            .get("quorix.field_type")
                            .map(|ft| match ft.as_str() {
                                "integer" | "int" => "integer".to_owned(),
                                "float" | "half_float" => "float".to_owned(),
                                "keyword" | "constant_keyword" => "keyword".to_owned(),
                                "text" | "match_only_text" => "text".to_owned(),
                                "boolean" | "bool" => "boolean".to_owned(),
                                "date" | "date_nanos" => "date".to_owned(),
                                "geo_point" => "geo_point".to_owned(),
                                "ip" => "ip".to_owned(),
                                other => other.to_owned(),
                            })
                            .unwrap_or_else(|| {
                                crate::api::arrow_type_to_opensearch(field.data_type()).to_owned()
                            }),
                    );
                }
            }
        }
        let n = table_names.len();
        let keyword_field = |name: &str| {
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
            keyword_field("TABLE_CAT"),
            keyword_field("TABLE_SCHEM"),
            keyword_field("TABLE_NAME"),
            keyword_field("COLUMN_NAME"),
            int_field("DATA_TYPE"),
            keyword_field("TYPE_NAME"),
            int_field("COLUMN_SIZE"),
            int_field("BUFFER_LENGTH"),
            int_field("DECIMAL_DIGITS"),
            int_field("NUM_PREC_RADIX"),
            int_field("NULLABLE"),
            keyword_field("REMARKS"),
            keyword_field("COLUMN_DEF"),
            int_field("SQL_DATA_TYPE"),
            int_field("SQL_DATETIME_SUB"),
            int_field("CHAR_OCTET_LENGTH"),
            int_field("ORDINAL_POSITION"),
            keyword_field("IS_NULLABLE"),
            keyword_field("SCOPE_CATALOG"),
            keyword_field("SCOPE_SCHEMA"),
            keyword_field("SCOPE_TABLE"),
            int_field("SOURCE_DATA_TYPE"),
            keyword_field("IS_AUTOINCREMENT"),
            keyword_field("IS_GENERATEDCOLUMN"),
        ]));
        let null_strs: ArrayRef = Arc::new(StringArray::from(vec![None::<&str>; n]));
        let null_ints: ArrayRef = Arc::new(Int32Array::from(vec![None::<i32>; n]));
        let empty_strs: ArrayRef = Arc::new(StringArray::from(vec![""; n]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["docker-cluster"; n])) as ArrayRef,
                Arc::clone(&null_strs),
                Arc::new(StringArray::from(table_names)) as ArrayRef,
                Arc::new(StringArray::from(col_names)) as ArrayRef,
                Arc::clone(&null_ints),
                Arc::new(StringArray::from(type_names)) as ArrayRef,
                Arc::clone(&null_ints),
                Arc::clone(&null_ints),
                Arc::clone(&null_ints),
                Arc::new(Int32Array::from(vec![Some(10); n])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(2); n])) as ArrayRef,
                Arc::clone(&null_strs),
                Arc::clone(&null_strs),
                Arc::clone(&null_ints),
                Arc::clone(&null_ints),
                Arc::clone(&null_ints),
                Arc::new(Int32Array::from(ordinal_positions)) as ArrayRef,
                Arc::clone(&empty_strs),
                Arc::clone(&null_strs),
                Arc::clone(&null_strs),
                Arc::clone(&null_strs),
                Arc::clone(&null_ints),
                Arc::new(StringArray::from(vec!["NO"; n])) as ArrayRef,
                empty_strs,
            ],
        )?;
        Ok(vec![batch])
    }
}

/// Output columns holding the grouping keys of a `GROUP BY` query without `ORDER BY` or `LIMIT`.
///
/// OpenSearch answers such a query with a composite aggregation, whose buckets come in ascending
/// key order; DataFusion's hash aggregation has no output order of its own.
fn implicit_group_key_columns(plan: &LogicalPlan) -> Option<Vec<usize>> {
    let LogicalPlan::Project { input, exprs, .. } = plan else {
        return None;
    };
    let mut node = input.as_ref();
    while let LogicalPlan::Filter { input, .. } = node {
        node = input;
    }
    let LogicalPlan::Aggregate { group_by, .. } = node else {
        return None;
    };
    if exprs
        .iter()
        .any(|p| matches!(p.expr, IrExpr::Wildcard | IrExpr::QualifiedWildcard(_)))
    {
        return None;
    }
    let keys: Vec<usize> = exprs
        .iter()
        .enumerate()
        .filter(|(_, p)| group_by.contains(&p.expr))
        .map(|(pos, _)| pos)
        .collect();
    (!keys.is_empty()).then_some(keys)
}

/// Orders `batches` ascending by the `keys` columns (nulls first) into one batch.
fn sort_by_group_keys(batches: Vec<RecordBatch>, keys: &[usize]) -> DfResult<Vec<RecordBatch>> {
    use datafusion::arrow::compute::{
        SortColumn, SortOptions, concat_batches, lexsort_to_indices, take_record_batch,
    };
    let Some(first) = batches.first() else {
        return Ok(batches);
    };
    let schema = first.schema();
    if keys.iter().any(|&k| k >= schema.fields().len()) {
        return Ok(batches);
    }
    let all = concat_batches(&schema, &batches)?;
    if all.num_rows() < 2 {
        return Ok(vec![all]);
    }
    let options = SortOptions {
        descending: false,
        nulls_first: true,
    };
    let columns: Vec<SortColumn> = keys
        .iter()
        .map(|&k| SortColumn {
            values: Arc::clone(all.column(k)),
            options: Some(options),
        })
        .collect();
    let indices = lexsort_to_indices(&columns, None)?;
    Ok(vec![take_record_batch(&all, &indices)?])
}

fn find_project_exprs(plan: &LogicalPlan) -> Option<&[IrProjection]> {
    match plan {
        LogicalPlan::Project { exprs, .. } => Some(exprs),
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. }
        | LogicalPlan::SubqueryScan { input, .. } => find_project_exprs(input),
        _ => None,
    }
}

fn annotate_sql_batches(
    plan: &LogicalPlan,
    batches: &mut [RecordBatch],
    field_types: &BTreeMap<String, String>,
) -> DfResult<()> {
    let Some(exprs) = find_project_exprs(plan) else {
        return Ok(());
    };
    if exprs.is_empty() {
        return Ok(());
    }
    let has_wildcard = exprs
        .iter()
        .any(|p| matches!(p.expr, IrExpr::Wildcard | IrExpr::QualifiedWildcard(_)));
    for batch in batches {
        let schema = batch.schema();
        let fields = schema.fields();
        if fields.is_empty() {
            continue;
        }
        let mut new_fields: Vec<Field> = fields.iter().map(|f| (**f).clone()).collect();
        let mut changed = false;
        for (pos, proj) in exprs.iter().enumerate() {
            if matches!(proj.expr, IrExpr::Wildcard | IrExpr::QualifiedWildcard(_)) {
                continue;
            }
            let canonical = proj.expr.canonical_sql_name();
            let idx = if !has_wildcard && exprs.len() == fields.len() {
                Some(pos)
            } else if let Some(alias) = &proj.alias {
                fields.iter().position(|f| f.name() == alias)
            } else {
                let lower = canonical.to_ascii_lowercase();
                fields.iter().position(|f| {
                    f.name() == &canonical
                        || f.name().eq_ignore_ascii_case(&lower)
                        || f.name() == &proj.output_name
                })
            };
            let Some(idx) = idx else {
                continue;
            };
            if idx >= new_fields.len() {
                continue;
            }
            let mut field = new_fields[idx].clone();
            let mut meta = field.metadata().clone();
            // Aggregate columns keep the text the user wrote ("max(hf)", "count(*)").
            let sql_name = match (&proj.expr, &proj.source_text) {
                (IrExpr::Aggregate { .. }, Some(text)) if !text.is_empty() => text.clone(),
                _ => canonical,
            };
            meta.insert("quorix.sql_name".to_owned(), sql_name);
            if let Some(alias) = &proj.alias {
                meta.insert("quorix.sql_alias".to_owned(), alias.clone());
            }
            if let Some(inferred) = infer_opensearch_type(&proj.expr, field_types) {
                meta.insert("quorix.field_type".to_owned(), inferred.to_owned());
            }
            field = field.with_metadata(meta);
            new_fields[idx] = field;
            changed = true;
        }
        if changed {
            let new_schema = Arc::new(Schema::new(new_fields));
            *batch = RecordBatch::try_new(new_schema, batch.columns().to_vec())?;
        }
    }
    Ok(())
}

fn normalize_mapping_type(ft: &str) -> Option<&'static str> {
    match ft {
        "byte" | "short" | "integer" | "int" => Some("integer"),
        "long" | "i64" => Some("long"),
        "unsigned_long" => Some("unsigned_long"),
        "float" | "half_float" => Some("float"),
        "double" | "f64" | "scaled_float" => Some("double"),
        "boolean" | "bool" => Some("boolean"),
        "keyword" | "constant_keyword" | "wildcard" => Some("keyword"),
        "text" | "match_only_text" => Some("text"),
        "date" | "date_nanos" | "timestamp" => Some("date"),
        "ip" => Some("ip"),
        "geo_point" => Some("geo_point"),
        "nested" => Some("nested"),
        "object" => Some("object"),
        _ => None,
    }
}

fn numeric_type_rank(ty: &str) -> Option<u8> {
    match ty {
        "integer" => Some(1),
        "long" | "unsigned_long" => Some(2),
        "float" => Some(3),
        "double" => Some(4),
        _ => None,
    }
}

fn widen_numeric(left: &str, right: &str) -> Option<&'static str> {
    let rank = numeric_type_rank(left)?.max(numeric_type_rank(right)?);
    match rank {
        1 => Some("integer"),
        2 => Some("long"),
        3 => Some("float"),
        _ => Some("double"),
    }
}

fn infer_opensearch_type(
    expr: &IrExpr,
    field_types: &BTreeMap<String, String>,
) -> Option<&'static str> {
    match expr {
        IrExpr::Literal(lit) => match lit {
            crate::sql::Literal::Null => None,
            crate::sql::Literal::Bool(_) => Some("boolean"),
            crate::sql::Literal::Int(_) => Some("integer"),
            crate::sql::Literal::Float(_) => Some("double"),
            crate::sql::Literal::String(_) => Some("keyword"),
        },
        IrExpr::Column { name, .. } => field_types
            .get(name)
            .and_then(|ft| normalize_mapping_type(ft)),
        IrExpr::Aggregate { func, args, .. } => match func {
            crate::sql::AggFunc::Count => Some("long"),
            crate::sql::AggFunc::Avg
            | crate::sql::AggFunc::Percentile
            | crate::sql::AggFunc::StddevPop
            | crate::sql::AggFunc::VarPop => Some("double"),
            crate::sql::AggFunc::Sum | crate::sql::AggFunc::Min | crate::sql::AggFunc::Max => {
                args.first().and_then(|arg| {
                    infer_opensearch_type(arg, field_types).map(|ty| match ty {
                        "integer" | "long" | "unsigned_long" | "float" | "double" => ty,
                        _ => "double",
                    })
                })
            }
        },
        IrExpr::UnaryOp { op, expr, .. } => match op {
            crate::sql::UnaryOp::Not => Some("boolean"),
            _ => infer_opensearch_type(expr, field_types),
        },
        IrExpr::BinaryOp {
            op, left, right, ..
        } => match op {
            crate::sql::BinaryOp::And
            | crate::sql::BinaryOp::Or
            | crate::sql::BinaryOp::Eq
            | crate::sql::BinaryOp::NotEq
            | crate::sql::BinaryOp::Lt
            | crate::sql::BinaryOp::LtEq
            | crate::sql::BinaryOp::Gt
            | crate::sql::BinaryOp::GtEq
            | crate::sql::BinaryOp::Regexp => Some("boolean"),
            crate::sql::BinaryOp::Concat => Some("keyword"),
            crate::sql::BinaryOp::Add
            | crate::sql::BinaryOp::Sub
            | crate::sql::BinaryOp::Mul
            | crate::sql::BinaryOp::Mod => {
                let l = infer_opensearch_type(left, field_types)?;
                let r = infer_opensearch_type(right, field_types)?;
                widen_numeric(l, r)
            }
            crate::sql::BinaryOp::Div => Some("double"),
        },
        IrExpr::Case {
            when_then,
            else_expr,
            ..
        } => {
            let mut chosen: Option<&'static str> = None;
            for (_, result) in when_then {
                if let Some(ty) = infer_opensearch_type(result, field_types) {
                    chosen = Some(match chosen {
                        Some(prev)
                            if numeric_type_rank(prev).is_some()
                                && numeric_type_rank(ty).is_some() =>
                        {
                            widen_numeric(prev, ty).unwrap_or(ty)
                        }
                        _ => ty,
                    });
                }
            }
            if let Some(el) = else_expr
                && let Some(ty) = infer_opensearch_type(el, field_types)
            {
                chosen = Some(match chosen {
                    Some(prev)
                        if numeric_type_rank(prev).is_some() && numeric_type_rank(ty).is_some() =>
                    {
                        widen_numeric(prev, ty).unwrap_or(ty)
                    }
                    _ => ty,
                });
            }
            chosen
        }
        IrExpr::Cast { data_type, .. } => match data_type {
            crate::sql::DataType::Integer => Some("integer"),
            crate::sql::DataType::Long => Some("long"),
            crate::sql::DataType::Float => Some("float"),
            crate::sql::DataType::Double => Some("double"),
            crate::sql::DataType::Boolean => Some("boolean"),
            crate::sql::DataType::Keyword => Some("keyword"),
            crate::sql::DataType::Text => Some("text"),
            crate::sql::DataType::Date | crate::sql::DataType::Timestamp => Some("date"),
            crate::sql::DataType::Ip => Some("ip"),
            crate::sql::DataType::Varchar | crate::sql::DataType::String => Some("keyword"),
            crate::sql::DataType::Custom(_) => None,
        },
        IrExpr::IsNull { .. }
        | IrExpr::InList { .. }
        | IrExpr::InSubquery { .. }
        | IrExpr::Exists { .. }
        | IrExpr::Between { .. }
        | IrExpr::Like { .. } => Some("boolean"),
        IrExpr::Score { .. } => Some("float"),
        IrExpr::Nested { .. } | IrExpr::Array(_) => None,
        IrExpr::FullText { .. }
        | IrExpr::FunctionCall { .. }
        | IrExpr::Subquery(_)
        | IrExpr::Wildcard
        | IrExpr::QualifiedWildcard(_) => None,
    }
}

fn sql_like_matches(text: &str, pattern: &str) -> bool {
    let t = text.as_bytes();
    let p = pattern.as_bytes();
    let (mut ti, mut pi) = (0_usize, 0_usize);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'%' || p[pi] == b'*') {
            star = Some((pi, ti));
            pi += 1;
        } else if pi < p.len()
            && (p[pi] == b'_' || p[pi] == b'?' || p[pi].eq_ignore_ascii_case(&t[ti]))
        {
            pi += 1;
            ti += 1;
        } else if let Some((sp, st)) = star {
            pi = sp + 1;
            let next_st = st + 1;
            star = Some((sp, next_st));
            ti = next_st;
        } else {
            return false;
        }
    }
    while pi < p.len() && (p[pi] == b'%' || p[pi] == b'*') {
        pi += 1;
    }
    pi == p.len()
}

/// Collects field names explicitly demanded as multi-valued (`List<T>`) by a lowered SQL
/// [`LogicalPlan`] (e.g., `NESTED(...)`, `ARRAY(...)`, or multi-value scalar functions).
#[must_use]
pub fn collect_sql_multi_value_fields(plan: &LogicalPlan) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    visit_plan(plan, &mut out);
    out
}

/// Collects the columns that filters, aggregations and join conditions of `plan` read.
///
/// OpenSearch evaluates those on the indexed values of a field, while a plain projection shows
/// the stored `_source` number (see [`QuorixTableProvider::set_doc_value_fields`]).
#[must_use]
pub fn collect_sql_doc_value_fields(plan: &LogicalPlan) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    doc_value_plan(plan, &mut out);
    out
}

fn doc_value_plan(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    match plan {
        LogicalPlan::Filter { input, predicate } => {
            doc_value_plan(input, out);
            doc_value_expr(predicate, out);
        }
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggs,
        } => {
            doc_value_plan(input, out);
            for e in group_by.iter().chain(aggs) {
                doc_value_expr(e, out);
            }
        }
        LogicalPlan::Join {
            left, right, on, ..
        } => {
            doc_value_plan(left, out);
            doc_value_plan(right, out);
            if let Some(expr) = on {
                doc_value_expr(expr, out);
            }
        }
        LogicalPlan::NestedUnnest { input, .. }
        | LogicalPlan::SubqueryScan { input, .. }
        | LogicalPlan::Explain(input)
        | LogicalPlan::Project { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. } => doc_value_plan(input, out),
        LogicalPlan::Union { left, right, .. } => {
            doc_value_plan(left, out);
            doc_value_plan(right, out);
        }
        LogicalPlan::Scan { .. }
        | LogicalPlan::EmptyRelation
        | LogicalPlan::ShowTables { .. }
        | LogicalPlan::DescribeTables { .. } => {}
    }
}

/// Adds every column `expr` reads, with and without a table qualifier.
fn doc_value_expr(expr: &IrExpr, out: &mut BTreeSet<String>) {
    match expr {
        IrExpr::Column { name, .. } => {
            out.insert(name.clone());
            if let Some((_, rest)) = name.split_once('.') {
                out.insert(rest.to_owned());
            }
        }
        IrExpr::FunctionCall { args, .. } | IrExpr::Aggregate { args, .. } => {
            for arg in args {
                doc_value_expr(arg, out);
            }
        }
        IrExpr::Array(items) => {
            for item in items {
                doc_value_expr(item, out);
            }
        }
        IrExpr::UnaryOp { expr: inner, .. }
        | IrExpr::IsNull { expr: inner, .. }
        | IrExpr::Cast { expr: inner, .. } => doc_value_expr(inner, out),
        IrExpr::BinaryOp { left, right, .. } => {
            doc_value_expr(left, out);
            doc_value_expr(right, out);
        }
        IrExpr::InList {
            expr: inner, list, ..
        } => {
            doc_value_expr(inner, out);
            for item in list {
                doc_value_expr(item, out);
            }
        }
        IrExpr::Between {
            expr: inner,
            low,
            high,
            ..
        } => {
            doc_value_expr(inner, out);
            doc_value_expr(low, out);
            doc_value_expr(high, out);
        }
        IrExpr::Like {
            expr: inner,
            pattern,
            ..
        } => {
            doc_value_expr(inner, out);
            doc_value_expr(pattern, out);
        }
        IrExpr::Case {
            operand,
            when_then,
            else_expr,
            ..
        } => {
            if let Some(op) = operand {
                doc_value_expr(op, out);
            }
            for (w, t) in when_then {
                doc_value_expr(w, out);
                doc_value_expr(t, out);
            }
            if let Some(el) = else_expr {
                doc_value_expr(el, out);
            }
        }
        IrExpr::InSubquery {
            expr: inner, plan, ..
        } => {
            doc_value_expr(inner, out);
            doc_value_plan(plan, out);
        }
        IrExpr::Exists { plan, .. } | IrExpr::Subquery(plan) => doc_value_plan(plan, out),
        IrExpr::Nested { .. }
        | IrExpr::Literal(_)
        | IrExpr::Score { .. }
        | IrExpr::FullText { .. }
        | IrExpr::Wildcard
        | IrExpr::QualifiedWildcard(_) => {}
    }
}

fn visit_plan(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    match plan {
        LogicalPlan::NestedUnnest { input, fields, .. } => {
            visit_plan(input, out);
            for f in fields {
                out.insert(f.clone());
            }
        }
        LogicalPlan::SubqueryScan { input, .. } | LogicalPlan::Explain(input) => {
            visit_plan(input, out);
        }
        LogicalPlan::Filter { input, predicate } => {
            visit_plan(input, out);
            visit_expr(predicate, out);
        }
        LogicalPlan::Join {
            left, right, on, ..
        } => {
            visit_plan(left, out);
            visit_plan(right, out);
            if let Some(expr) = on {
                visit_expr(expr, out);
            }
        }
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggs,
        } => {
            visit_plan(input, out);
            for g in group_by {
                visit_expr(g, out);
            }
            for a in aggs {
                visit_expr(a, out);
            }
        }
        LogicalPlan::Project { input, exprs, .. } => {
            visit_plan(input, out);
            for p in exprs {
                visit_expr(&p.expr, out);
            }
        }
        LogicalPlan::Sort { input, items } => {
            visit_plan(input, out);
            for item in items {
                visit_expr(&item.expr, out);
            }
        }
        LogicalPlan::Limit { input, .. } => visit_plan(input, out),
        LogicalPlan::Union { left, right, .. } => {
            visit_plan(left, out);
            visit_plan(right, out);
        }
        LogicalPlan::Scan { .. }
        | LogicalPlan::EmptyRelation
        | LogicalPlan::ShowTables { .. }
        | LogicalPlan::DescribeTables { .. } => {}
    }
}

fn visit_expr(expr: &IrExpr, out: &mut BTreeSet<String>) {
    match expr {
        IrExpr::Nested { field, .. } => {
            out.insert(field.clone());
        }
        IrExpr::FunctionCall { name, args, .. } => {
            if matches!(
                name.as_str(),
                "MVINDEX" | "MVJOIN" | "MVEXPAND" | "SPATH" | "ARRAY"
            ) && let Some(IrExpr::Column { name: col, .. }) = args.first()
            {
                out.insert(col.clone());
            }
            for arg in args {
                visit_expr(arg, out);
            }
        }
        IrExpr::Array(items) => {
            for item in items {
                if let IrExpr::Column { name, .. } = item {
                    out.insert(name.clone());
                }
                visit_expr(item, out);
            }
        }
        IrExpr::UnaryOp { expr: inner, .. }
        | IrExpr::IsNull { expr: inner, .. }
        | IrExpr::Cast { expr: inner, .. } => visit_expr(inner, out),
        IrExpr::BinaryOp { left, right, .. } => {
            visit_expr(left, out);
            visit_expr(right, out);
        }
        IrExpr::InList {
            expr: inner, list, ..
        } => {
            visit_expr(inner, out);
            for item in list {
                visit_expr(item, out);
            }
        }
        IrExpr::Between {
            expr: inner,
            low,
            high,
            ..
        } => {
            visit_expr(inner, out);
            visit_expr(low, out);
            visit_expr(high, out);
        }
        IrExpr::Like {
            expr: inner,
            pattern,
            ..
        } => {
            visit_expr(inner, out);
            visit_expr(pattern, out);
        }
        IrExpr::Case {
            operand,
            when_then,
            else_expr,
            ..
        } => {
            if let Some(op) = operand {
                visit_expr(op, out);
            }
            for (w, t) in when_then {
                visit_expr(w, out);
                visit_expr(t, out);
            }
            if let Some(el) = else_expr {
                visit_expr(el, out);
            }
        }
        IrExpr::Aggregate { args, .. } => {
            for arg in args {
                visit_expr(arg, out);
            }
        }
        IrExpr::InSubquery {
            expr: inner, plan, ..
        } => {
            visit_expr(inner, out);
            visit_plan(plan, out);
        }
        IrExpr::Exists { plan, .. } | IrExpr::Subquery(plan) => visit_plan(plan, out),
        IrExpr::Literal(_)
        | IrExpr::Column { .. }
        | IrExpr::Score { .. }
        | IrExpr::FullText { .. }
        | IrExpr::Wildcard
        | IrExpr::QualifiedWildcard(_) => {}
    }
}

// ---------------------------------------------------------------------------------------------
// SQL compatibility rewrites for DataFusion execution
// ---------------------------------------------------------------------------------------------

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn rewrite_sql_for_datafusion(
    sql: &str,
    known_dotted: &BTreeSet<String>,
    known_tables: &BTreeSet<String>,
) -> String {
    let unbackticked = rewrite_backtick_idents(sql);
    let table_quoted = quote_table_patterns(&unbackticked, known_tables);
    let quoted = quote_dotted_fields(&table_quoted, known_dotted);
    let functions = rewrite_sql_functions(&quoted);
    rewrite_order_by_nulls(&functions)
}

/// Expands `SELECT *` and `SELECT alias.*` using registered schemas without the virtual
/// `_score` column, matching OpenSearch 3.10.1 (`_score` is returned only when named).
async fn expand_wildcards_without_score(sql: &str, ctx: &SessionContext) -> String {
    use datafusion::sql::sqlparser::ast::Statement;
    use datafusion::sql::sqlparser::dialect::GenericDialect;
    use datafusion::sql::sqlparser::parser::Parser;

    let Ok(mut stmts) = Parser::parse_sql(&GenericDialect {}, sql) else {
        return sql.to_owned();
    };
    let mut changed = false;
    let mut ctes = BTreeMap::new();
    for stmt in &mut stmts {
        if let Statement::Query(query) = stmt {
            let _ = rewrite_query_wildcards(query, ctx, &mut ctes, &mut changed).await;
        }
    }
    if changed && stmts.len() == 1 {
        stmts[0].to_string()
    } else {
        sql.to_owned()
    }
}

fn has_wildcard_options(opts: &datafusion::sql::sqlparser::ast::WildcardAdditionalOptions) -> bool {
    opts.opt_ilike.is_some()
        || opts.opt_exclude.is_some()
        || opts.opt_except.is_some()
        || opts.opt_replace.is_some()
        || opts.opt_rename.is_some()
        || opts.opt_alias.is_some()
}

fn quote_sql_ident(name: &str) -> datafusion::sql::sqlparser::ast::Ident {
    datafusion::sql::sqlparser::ast::Ident::with_quote('"', name)
}

fn relation_key(name: &datafusion::sql::sqlparser::ast::ObjectName) -> String {
    name.0
        .last()
        .and_then(|part| part.as_ident().map(|id| id.value.clone()))
        .unwrap_or_else(|| name.to_string())
}

async fn lookup_table_columns(ctx: &SessionContext, name: &str) -> Option<Vec<String>> {
    let schema = ctx.catalog("datafusion")?.schema("public")?;
    let table = match schema.table(name).await.ok().flatten() {
        Some(t) => t,
        None => schema
            .table(&name.to_ascii_lowercase())
            .await
            .ok()
            .flatten()?,
    };
    Some(
        table
            .schema()
            .fields()
            .iter()
            .filter(|f| f.name() != SCORE_COLUMN_NAME)
            .map(|f| f.name().clone())
            .collect(),
    )
}

fn rewrite_query_wildcards<'a>(
    query: &'a mut datafusion::sql::sqlparser::ast::Query,
    ctx: &'a SessionContext,
    ctes: &'a mut BTreeMap<String, Vec<String>>,
    changed: &'a mut bool,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<Vec<String>>> + Send + 'a>> {
    Box::pin(async move {
        let mut local_ctes = ctes.clone();
        if let Some(with) = query.with.as_mut() {
            for cte in &mut with.cte_tables {
                let name = cte.alias.name.value.clone();
                if let Some(cols) =
                    rewrite_query_wildcards(&mut cte.query, ctx, &mut local_ctes, changed).await
                {
                    let out = if cte.alias.columns.is_empty() {
                        cols
                    } else {
                        cte.alias
                            .columns
                            .iter()
                            .map(|c| c.name.value.clone())
                            .collect()
                    };
                    local_ctes.insert(name, out);
                }
            }
        }
        rewrite_set_expr_wildcards(&mut query.body, ctx, &mut local_ctes, changed).await
    })
}

fn rewrite_set_expr_wildcards<'a>(
    body: &'a mut datafusion::sql::sqlparser::ast::SetExpr,
    ctx: &'a SessionContext,
    ctes: &'a mut BTreeMap<String, Vec<String>>,
    changed: &'a mut bool,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<Vec<String>>> + Send + 'a>> {
    Box::pin(async move {
        use datafusion::sql::sqlparser::ast::SetExpr;
        match body {
            SetExpr::Select(select) => rewrite_select_wildcards(select, ctx, ctes, changed).await,
            SetExpr::Query(inner) => rewrite_query_wildcards(inner, ctx, ctes, changed).await,
            SetExpr::SetOperation { left, right, .. } => {
                let l = rewrite_set_expr_wildcards(left, ctx, ctes, changed).await;
                let _ = rewrite_set_expr_wildcards(right, ctx, ctes, changed).await;
                l
            }
            _ => None,
        }
    })
}

async fn resolve_table_factor_cols(
    factor: &mut datafusion::sql::sqlparser::ast::TableFactor,
    ctx: &SessionContext,
    ctes: &mut BTreeMap<String, Vec<String>>,
    changed: &mut bool,
) -> Option<(String, Vec<String>)> {
    use datafusion::sql::sqlparser::ast::TableFactor;
    match factor {
        TableFactor::Table { name, alias, .. } => {
            let key = relation_key(name);
            let cols = ctes
                .get(&key)
                .cloned()
                .or(lookup_table_columns(ctx, &key).await)?;
            let qual = alias.as_ref().map(|a| a.name.value.clone()).unwrap_or(key);
            Some((qual, cols))
        }
        TableFactor::Derived {
            subquery, alias, ..
        } => {
            let cols = rewrite_query_wildcards(subquery, ctx, ctes, changed).await?;
            let (qual, out_cols) = match alias {
                Some(a) => {
                    let mapped = if a.columns.is_empty() {
                        cols
                    } else {
                        a.columns.iter().map(|c| c.name.value.clone()).collect()
                    };
                    (a.name.value.clone(), mapped)
                }
                None => (String::new(), cols),
            };
            Some((qual, out_cols))
        }
        _ => None,
    }
}

async fn rewrite_select_wildcards(
    select: &mut datafusion::sql::sqlparser::ast::Select,
    ctx: &SessionContext,
    ctes: &mut BTreeMap<String, Vec<String>>,
    changed: &mut bool,
) -> Option<Vec<String>> {
    use datafusion::sql::sqlparser::ast::{Expr, SelectItem, SelectItemQualifiedWildcardKind};

    let mut relations: Vec<(String, Vec<String>)> = Vec::new();
    let mut all_resolved = true;
    for from_item in &mut select.from {
        if let Some(rel) =
            resolve_table_factor_cols(&mut from_item.relation, ctx, ctes, changed).await
        {
            relations.push(rel);
        } else {
            all_resolved = false;
        }
        for join in &mut from_item.joins {
            if let Some(rel) =
                resolve_table_factor_cols(&mut join.relation, ctx, ctes, changed).await
            {
                relations.push(rel);
            } else {
                all_resolved = false;
            }
        }
    }

    let qualify_all = relations.len() > 1;
    let mut new_proj = Vec::with_capacity(select.projection.len());
    let mut out_cols: Option<Vec<String>> = Some(Vec::new());
    let mut select_changed = false;

    for item in std::mem::take(&mut select.projection) {
        match item {
            SelectItem::Wildcard(ref opts)
                if all_resolved
                    && !relations.is_empty()
                    && !has_wildcard_options(opts)
                    && relations.iter().all(|(_, cols)| !cols.is_empty()) =>
            {
                select_changed = true;
                for (qual, cols) in &relations {
                    for col in cols {
                        let expr = if qualify_all && !qual.is_empty() {
                            Expr::CompoundIdentifier(vec![
                                quote_sql_ident(qual),
                                quote_sql_ident(col),
                            ])
                        } else {
                            Expr::Identifier(quote_sql_ident(col))
                        };
                        new_proj.push(SelectItem::UnnamedExpr(expr));
                        if let Some(out) = out_cols.as_mut() {
                            out.push(col.clone());
                        }
                    }
                }
            }
            SelectItem::QualifiedWildcard(
                SelectItemQualifiedWildcardKind::ObjectName(ref name),
                ref opts,
            ) if !has_wildcard_options(opts) => {
                let target = relation_key(name);
                if let Some((qual, cols)) = relations
                    .iter()
                    .find(|(q, _)| q == &target || q.eq_ignore_ascii_case(&target))
                    && !cols.is_empty()
                {
                    select_changed = true;
                    for col in cols {
                        let expr = Expr::CompoundIdentifier(vec![
                            quote_sql_ident(qual),
                            quote_sql_ident(col),
                        ]);
                        new_proj.push(SelectItem::UnnamedExpr(expr));
                        if let Some(out) = out_cols.as_mut() {
                            out.push(col.clone());
                        }
                    }
                } else {
                    out_cols = None;
                    new_proj.push(item);
                }
            }
            SelectItem::UnnamedExpr(ref expr) => {
                if let Some(out) = out_cols.as_mut() {
                    match expr {
                        Expr::Identifier(id) => out.push(id.value.clone()),
                        Expr::CompoundIdentifier(ids) => {
                            if let Some(last) = ids.last() {
                                out.push(last.value.clone());
                            } else {
                                out_cols = None;
                            }
                        }
                        _ => out_cols = None,
                    }
                }
                new_proj.push(item);
            }
            SelectItem::ExprWithAlias { ref alias, .. } => {
                if let Some(out) = out_cols.as_mut() {
                    out.push(alias.value.clone());
                }
                new_proj.push(item);
            }
            other => {
                out_cols = None;
                new_proj.push(other);
            }
        }
    }
    select.projection = new_proj;
    if select_changed {
        *changed = true;
    }
    out_cols
}

fn table_name_needs_quoting(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if first.is_ascii_digit() {
        return true;
    }
    if !(first.is_ascii_lowercase() || first == '_') {
        return true;
    }
    chars.any(|c| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
}

fn rewrite_backtick_idents(sql: &str) -> String {
    if !sql.contains('`') {
        return sql.to_owned();
    }
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len() + 8);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(quote as char);
            i += 1;
            while i < bytes.len() {
                let ch = sql[i..].chars().next().expect("valid utf8");
                let ch_len = ch.len_utf8();
                if bytes[i] == quote {
                    out.push(quote as char);
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        out.push(quote as char);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(ch);
                i += ch_len;
            }
            continue;
        }
        if b == b'`' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                let ch = sql[i..].chars().next().expect("valid utf8");
                let ch_len = ch.len_utf8();
                if ch == '`' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'`' {
                        out.push('`');
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                if ch == '"' {
                    out.push('"');
                    out.push('"');
                } else {
                    out.push(ch);
                }
                i += ch_len;
            }
            out.push('"');
            continue;
        }
        let ch = sql[i..].chars().next().expect("valid utf8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_pat_start_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '*' || ch == '.'
}

fn is_pat_body_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '*' || ch == '.'
}

fn scan_unquoted_table_pattern(sql: &str, start: usize) -> usize {
    let mut i = start;
    let mut angle_depth: usize = 0;
    while i < sql.len() {
        let ch = sql[i..].chars().next().expect("valid utf8");
        if angle_depth > 0 {
            if ch == '\r' || ch == '\n' {
                break;
            }
            i += ch.len_utf8();
            if ch == '<' {
                angle_depth += 1;
            } else if ch == '>' {
                angle_depth -= 1;
            }
            continue;
        }
        if ch == '<' {
            angle_depth = 1;
            i += ch.len_utf8();
        } else if is_pat_body_char(ch) {
            i += ch.len_utf8();
        } else if ch == ',' {
            let mut look = sql[i..].chars().skip(1);
            let after = look.next();
            let after2 = look.next();
            let valid = after.is_some_and(|n| is_pat_start_char(n) || n == '<')
                || (after == Some('-') && after2.is_some_and(|n| is_pat_start_char(n) || n == '<'));
            if valid {
                i += 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    i
}

fn quote_table_patterns(sql: &str, known_tables: &BTreeSet<String>) -> String {
    if known_tables.is_empty() || !known_tables.iter().any(|t| table_name_needs_quoting(t)) {
        return sql.to_owned();
    }
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(quote as char);
            i += 1;
            while i < bytes.len() {
                let ch = sql[i..].chars().next().expect("valid utf8");
                let ch_len = ch.len_utf8();
                if bytes[i] == quote {
                    out.push(quote as char);
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        out.push(quote as char);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(ch);
                i += ch_len;
            }
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            let mut end = i + 1;
            while end < bytes.len() && is_ident_cont(bytes[end]) {
                end += 1;
            }
            let ident = &sql[start..end];
            out.push_str(ident);
            i = end;
            if ident.eq_ignore_ascii_case("from") || ident.eq_ignore_ascii_case("join") {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    out.push(bytes[j] as char);
                    j += 1;
                }
                i = j;
                if j < bytes.len() && !matches!(bytes[j], b'(' | b'"' | b'\'') {
                    let pat_end = scan_unquoted_table_pattern(sql, j);
                    let token = &sql[j..pat_end];
                    if known_tables.contains(token) && table_name_needs_quoting(token) {
                        out.push('"');
                        out.push_str(&token.replace('"', "\"\""));
                        out.push('"');
                        i = pat_end;
                    }
                }
            }
            continue;
        }
        let ch = sql[i..].chars().next().expect("valid utf8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn quote_dotted_fields(sql: &str, known_dotted: &BTreeSet<String>) -> String {
    let bytes = sql.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(sql.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(quote);
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    out.push(quote);
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        out.push(quote);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(bytes[i]);
                i += 1;
            }
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            let mut end = i + 1;
            while end < bytes.len() && (is_ident_cont(bytes[end]) || bytes[end] == b'.') {
                end += 1;
            }
            let candidate = &sql[start..end];
            if !known_dotted.is_empty()
                && candidate.contains('.')
                && known_dotted.contains(candidate)
            {
                out.push(b'"');
                out.extend_from_slice(candidate.as_bytes());
                out.push(b'"');
            } else {
                out.extend_from_slice(candidate.as_bytes());
            }
            i = end;
            continue;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

fn rewrite_sql_functions(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(sql.len() + 32);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(quote);
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    out.push(quote);
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        out.push(quote);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(bytes[i]);
                i += 1;
            }
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            let mut end = i + 1;
            while end < bytes.len() && is_ident_cont(bytes[end]) {
                end += 1;
            }
            let name = &sql[start..end];
            let lower = name.to_ascii_lowercase();
            let mut j = end;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len()
                && bytes[j] == b'('
                && is_rewritable_function(&lower)
                && let Some(close) = find_matching_paren(bytes, j)
            {
                let inner = &sql[j + 1..close];
                let skip_sum_over = lower == "sum" && is_followed_by_over(bytes, close + 1);
                if !skip_sum_over && let Some(rewritten) = rewrite_function_call(&lower, inner) {
                    out.extend_from_slice(rewritten.as_bytes());
                    i = close + 1;
                    continue;
                }
            }
            out.extend_from_slice(name.as_bytes());
            i = end;
            continue;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

fn is_rewritable_function(name: &str) -> bool {
    matches!(
        name,
        "year"
            | "month"
            | "day"
            | "dayofmonth"
            | "ceil"
            | "ceiling"
            | "floor"
            | "length"
            | "char_length"
            | "match"
            | "match_phrase"
            | "match_phrase_prefix"
            | "sum"
    )
}

fn rewrite_function_call(name: &str, inner: &str) -> Option<String> {
    let args = split_top_level_args(inner);
    match name {
        "year" | "month" | "day" | "dayofmonth" if args.len() == 1 => {
            let part = match name {
                "year" => "year",
                "month" => "month",
                _ => "day",
            };
            Some(format!(
                "CAST(date_part('{part}', {}) AS INT)",
                args[0].trim()
            ))
        }
        "ceil" | "ceiling" if args.len() == 1 => {
            Some(format!("CAST(CEIL({}) AS BIGINT)", args[0].trim()))
        }
        "floor" if args.len() == 1 => Some(format!("CAST(FLOOR({}) AS BIGINT)", args[0].trim())),
        "length" | "char_length" if args.len() == 1 => Some(format!(
            "CAST(length(CAST({} AS VARCHAR)) AS INT)",
            args[0].trim()
        )),
        "match" | "match_phrase" | "match_phrase_prefix" if args.len() == 2 => {
            let field = args[0].trim();
            let raw = args[1].trim();
            let query = unquote_sql_string(raw)?;
            let escaped = query.replace('\'', "''");
            let udf_name = match name {
                "match" => "quorix_match",
                "match_phrase" => "quorix_match_phrase",
                _ => "quorix_match_phrase_prefix",
            };
            Some(format!("{udf_name}(CAST({field} AS VARCHAR), '{escaped}')"))
        }
        "sum" if args.len() == 1 => Some(format!("COALESCE(SUM({}), 0)", args[0].trim())),
        _ => None,
    }
}

fn is_followed_by_over(bytes: &[u8], start: usize) -> bool {
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let end = i + 4;
    if end > bytes.len() {
        return false;
    }
    bytes[i..end].eq_ignore_ascii_case(b"over")
        && (end == bytes.len() || !is_ident_cont(bytes[end]))
}

#[derive(Clone, Copy)]
enum SqlFullTextMode {
    Match,
    MatchPhrase,
    MatchPhrasePrefix,
}

fn tokenize_alnum_lower(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn eval_sql_full_text(text: &str, query_tokens: &[String], mode: SqlFullTextMode) -> bool {
    if query_tokens.is_empty() {
        return false;
    }
    let doc_tokens = tokenize_alnum_lower(text);
    match mode {
        SqlFullTextMode::Match => query_tokens
            .iter()
            .any(|qt| doc_tokens.iter().any(|dt| dt == qt)),
        SqlFullTextMode::MatchPhrase => doc_tokens
            .windows(query_tokens.len())
            .any(|window| window == query_tokens),
        SqlFullTextMode::MatchPhrasePrefix => {
            if doc_tokens.len() < query_tokens.len() {
                return false;
            }
            let prefix_len = query_tokens.len() - 1;
            let last_q = &query_tokens[prefix_len];
            doc_tokens.windows(query_tokens.len()).any(|window| {
                window[..prefix_len] == query_tokens[..prefix_len]
                    && window[prefix_len].starts_with(last_q.as_str())
            })
        }
    }
}

fn make_full_text_udf(name: &str, mode: SqlFullTextMode) -> datafusion::logical_expr::ScalarUDF {
    let func = Arc::new(move |args: &[ColumnarValue]| -> DfResult<ColumnarValue> {
        let arrays = ColumnarValue::values_to_arrays(args)?;
        let texts = arrays[0]
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| DataFusionError::Internal("expected Utf8 text argument".to_owned()))?;
        let queries = arrays[1]
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| DataFusionError::Internal("expected Utf8 query argument".to_owned()))?;
        let mut out = Vec::with_capacity(texts.len());
        for i in 0..texts.len() {
            if texts.is_null(i) || queries.is_null(i) {
                out.push(Some(false));
            } else {
                let q_tokens = tokenize_alnum_lower(queries.value(i));
                out.push(Some(eval_sql_full_text(texts.value(i), &q_tokens, mode)));
            }
        }
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(out))))
    });
    create_udf(
        name,
        vec![DataType::Utf8, DataType::Utf8],
        DataType::Boolean,
        Volatility::Immutable,
        func,
    )
}

fn register_full_text_udfs(ctx: &SessionContext) {
    ctx.register_udf(make_full_text_udf("quorix_match", SqlFullTextMode::Match));
    ctx.register_udf(make_full_text_udf(
        "quorix_match_phrase",
        SqlFullTextMode::MatchPhrase,
    ));
    ctx.register_udf(make_full_text_udf(
        "quorix_match_phrase_prefix",
        SqlFullTextMode::MatchPhrasePrefix,
    ));
}

fn unquote_sql_string(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    if bytes.len() >= 2
        && ((bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\'')
            || (bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"'))
    {
        let quote = bytes[0] as char;
        let inner = &raw[1..raw.len() - 1];
        Some(inner.replace(&format!("{quote}{quote}"), &quote.to_string()))
    } else {
        None
    }
}

fn split_top_level_args(inner: &str) -> Vec<&str> {
    let bytes = inner.as_bytes();
    let mut args = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        match b {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 => {
                args.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    args.push(&inner[start..]);
    args
}

fn find_matching_paren(bytes: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut i = open;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn rewrite_order_by_nulls(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(sql.len() + 32);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(quote);
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    out.push(quote);
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        out.push(quote);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(bytes[i]);
                i += 1;
            }
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            let mut end = i + 1;
            while end < bytes.len() && is_ident_cont(bytes[end]) {
                end += 1;
            }
            let ident = &sql[start..end];
            out.extend_from_slice(ident.as_bytes());
            i = end;
            if ident.eq_ignore_ascii_case("order") {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j + 2 <= bytes.len()
                    && sql[j..j + 2].eq_ignore_ascii_case("by")
                    && (j + 2 == bytes.len() || !is_ident_cont(bytes[j + 2]))
                {
                    out.extend_from_slice(&bytes[i..j + 2]);
                    i = j + 2;
                    let end = find_order_by_end(sql, i);
                    let rewritten = rewrite_order_items(&sql[i..end]);
                    out.extend_from_slice(rewritten.as_bytes());
                    i = end;
                }
            }
            continue;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

fn find_order_by_end(sql: &str, start: usize) -> usize {
    let bytes = sql.as_bytes();
    let mut depth = 0i32;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            if depth == 0 {
                break;
            }
            depth -= 1;
            i += 1;
            continue;
        }
        if depth == 0 && is_ident_start(b) {
            let word_start = i;
            let mut word_end = i + 1;
            while word_end < bytes.len() && is_ident_cont(bytes[word_end]) {
                word_end += 1;
            }
            let ident = &sql[word_start..word_end];
            if [
                "limit",
                "offset",
                "fetch",
                "union",
                "except",
                "intersect",
                "window",
            ]
            .iter()
            .any(|kw| ident.eq_ignore_ascii_case(kw))
            {
                let prev = sql[..word_start]
                    .bytes()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace());
                if prev != Some(b'.') {
                    return word_start;
                }
            }
            i = word_end;
            continue;
        }
        if depth == 0 && b == b';' {
            break;
        }
        i += 1;
    }
    i
}

fn split_order_items(clause: &str) -> Vec<(&str, bool)> {
    let bytes = clause.as_bytes();
    let mut items = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        match b {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 => {
                items.push((&clause[start..i], true));
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    items.push((&clause[start..], false));
    items
}

fn order_item_has_nulls(item: &str) -> bool {
    let bytes = item.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        match b {
            b'(' => depth += 1,
            b')' => depth -= 1,
            _ if depth == 0 && is_ident_start(b) => {
                let start = i;
                let mut end = i + 1;
                while end < bytes.len() && is_ident_cont(bytes[end]) {
                    end += 1;
                }
                if item[start..end].eq_ignore_ascii_case("nulls") {
                    return true;
                }
                i = end;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn rewrite_order_items(clause: &str) -> String {
    let mut out = String::with_capacity(clause.len() + 16);
    for (item, has_comma) in split_order_items(clause) {
        if order_item_has_nulls(item) {
            out.push_str(item);
        } else {
            let trimmed = item.trim_end();
            let trailing = &item[trimmed.len()..];
            let bytes = trimmed.as_bytes();
            let mut end = bytes.len();
            while end > 0 && bytes[end - 1].is_ascii_whitespace() {
                end -= 1;
            }
            let mut start = end;
            while start > 0 && is_ident_cont(bytes[start - 1]) {
                start -= 1;
            }
            let descending = trimmed[start..end].eq_ignore_ascii_case("desc");
            out.push_str(trimmed);
            out.push_str(if descending {
                " NULLS LAST"
            } else {
                " NULLS FIRST"
            });
            out.push_str(trailing);
        }
        if has_comma {
            out.push(',');
        }
    }
    out
}

#[cfg(test)]
mod group_order_tests {
    use super::*;
    use datafusion::arrow::array::{Float64Array, Int64Array};

    #[test]
    fn group_keys_are_ordered_ascending_nulls_first() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("sf", DataType::Float64, true),
            Field::new("c", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(vec![
                    Some(10.0),
                    None,
                    Some(1.24),
                    Some(0.0),
                ])),
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            ],
        )
        .unwrap();
        let sorted = sort_by_group_keys(vec![batch], &[0]).unwrap();
        let counts = sorted[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(counts.values().to_vec(), vec![2, 4, 3, 1]);
    }

    #[test]
    fn rewrite_sql_functions_preserves_window_sum_over() {
        assert_eq!(
            rewrite_sql_functions("SELECT SUM(x) OVER (PARTITION BY y) FROM t"),
            "SELECT SUM(x) OVER (PARTITION BY y) FROM t"
        );
        assert_eq!(
            rewrite_sql_functions("SELECT sum(x)   over (ORDER BY y) FROM t"),
            "SELECT sum(x)   over (ORDER BY y) FROM t"
        );
        assert_eq!(
            rewrite_sql_functions("SELECT SUM(x) FROM t"),
            "SELECT COALESCE(SUM(x), 0) FROM t"
        );
        assert_eq!(
            rewrite_sql_functions("SELECT SUM(x) AS overall_sum FROM t"),
            "SELECT COALESCE(SUM(x), 0) AS overall_sum FROM t"
        );
        assert_eq!(
            rewrite_sql_functions("SELECT * FROM t WHERE match_phrase(msg, '100% done')"),
            "SELECT * FROM t WHERE quorix_match_phrase(CAST(msg AS VARCHAR), '100% done')"
        );
    }
}
