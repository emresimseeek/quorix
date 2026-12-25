//! DataFusion `TableProvider` and `ExecutionPlan` (`QuorixScanExec`) backed by
//! immutable `.qseg` [`SegmentReader`] instances with fail-closed [`SecurityContext`]
//! enforcement.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use datafusion::arrow::array::{
    ArrayRef, BooleanBuilder, DictionaryArray, Float32Builder, Float64Builder, Int64Builder,
    ListArray, StringBuilder, StructArray, TimestampMillisecondBuilder, UInt32Builder,
    new_null_array,
};
use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};
use datafusion::arrow::datatypes::{
    DataType, Field, Fields, Schema, SchemaRef, TimeUnit, UInt32Type,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result as DfResult, ScalarValue, Statistics};
use datafusion::datasource::TableType;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::memory::MemoryStream;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use quorix_common::{InternalSystemPrivilege, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, Query, QueryExecOptions, RangeBound, RangeQuery, RangeValue,
    TermQuery, TermValue, TermsQuery, execute_query_on_segment,
};

/// Virtual relevance score column exposed on every `QuorixTableProvider` schema.
pub const SCORE_COLUMN_NAME: &str = "_score";

/// Internal marker field attached to root documents in nested Block-Join segments.
const QUORIX_ROOT_FIELD: &str = "_quorix_root";

/// Default batch size (rows) emitted per Arrow [`RecordBatch`] during scan.
const DEFAULT_BATCH_SIZE: usize = 1024;

/// Maps an OpenSearch/Quorix `.qseg` field type name to its default scalar Arrow [`DataType`].
///
/// Keyword and text fields map to zero-copy `Dictionary<UInt32, Utf8>` built directly from
/// sorted keyword Doc Values ordinals.
#[must_use]
pub fn field_type_to_arrow(field_type: &str) -> DataType {
    match field_type {
        "long" | "i64" | "integer" | "int" | "short" | "byte" | "unsigned_long" => DataType::Int64,
        "double" | "f64" | "float" | "half_float" | "scaled_float" => DataType::Float64,
        "boolean" | "bool" => DataType::Boolean,
        "date" | "timestamp" | "date_nanos" => {
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()))
        }
        "geo_point" => DataType::Struct(geo_point_fields()),
        "keyword" | "constant_keyword" | "text" | "wildcard" | "match_only_text" => {
            keyword_dictionary_type()
        }
        _ => keyword_dictionary_type(),
    }
}

/// Canonical `Dictionary<UInt32, Utf8>` Arrow type used for keyword and text Doc Values.
#[must_use]
pub fn keyword_dictionary_type() -> DataType {
    DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8))
}

/// Arrow struct field list for `geo_point` columns (`{lat, lon}`).
fn geo_point_fields() -> Fields {
    Fields::from(vec![
        Field::new("lat", DataType::Float64, true),
        Field::new("lon", DataType::Float64, true),
    ])
}

/// Resolves an Arrow [`DataType`] from a segment `ColumnKind` when `FieldInfoEntry.field_type`
/// is unavailable or generic.
#[must_use]
fn column_kind_to_arrow(kind: ColumnKind) -> DataType {
    match kind {
        ColumnKind::NumericI64 | ColumnKind::NumericU64 => DataType::Int64,
        ColumnKind::NumericF64 => DataType::Float64,
        ColumnKind::DateMillis => DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
        ColumnKind::Boolean => DataType::Boolean,
        ColumnKind::SortedKeyword => keyword_dictionary_type(),
    }
}

/// Wraps `base_type` in `List<item: base_type>` when `field_name` is explicitly demanded by a
/// multi-value operator (`mvindex`, `mvjoin`, `mvexpand`, `spath`, `ARRAY`, `nested(...)`).
fn maybe_wrap_list(
    field_name: &str,
    base_type: DataType,
    multi_value_fields: &BTreeSet<String>,
) -> DataType {
    if multi_value_fields.contains(field_name) {
        DataType::List(Arc::new(Field::new("item", base_type, true)))
    } else {
        base_type
    }
}

/// Discovers the FLS-scoped Arrow schema across `segments`, honoring `multi_value_fields`.
///
/// Ordinary fields default to scalar Arrow types (even if stored multi-valued in `.qseg`).
/// Only columns explicitly present in `multi_value_fields` are wrapped in `DataType::List<T>`.
/// Virtual `_score: Float32` is always appended as a nullable column.
#[must_use]
pub fn discover_schema(
    segments: &[Arc<dyn SegmentReader>],
    security: &SecurityContext,
    multi_value_fields: &BTreeSet<String>,
) -> SchemaRef {
    let mut fields_map: BTreeMap<String, (DataType, Option<String>)> = BTreeMap::new();

    for seg in segments {
        for name in seg.scoped_field_names(security) {
            if !security.is_field_allowed(&name)
                || name == SCORE_COLUMN_NAME
                || name == QUORIX_ROOT_FIELD
            {
                continue;
            }
            if fields_map.contains_key(&name) {
                continue;
            }
            let Some(fid) = seg.field_id_by_name(&name, security) else {
                continue;
            };
            let (base_type, orig_type) = if let Some(info) = seg.field_info(fid, security) {
                (
                    field_type_to_arrow(&info.field_type),
                    Some(info.field_type.clone()),
                )
            } else if let Some(dv) = seg.doc_values(fid, security) {
                (column_kind_to_arrow(dv.column_kind()), None)
            } else {
                (keyword_dictionary_type(), None)
            };
            let dt = maybe_wrap_list(&name, base_type, multi_value_fields);
            fields_map.insert(name, (dt, orig_type));
        }
    }

    let names: Vec<String> = fields_map.keys().cloned().collect();
    let mut arrow_fields: Vec<Field> = Vec::with_capacity(names.len() + 1);
    for name in crate::field_order::tree_order(&names) {
        let Some((dt, orig_type)) = fields_map.remove(&name) else {
            continue;
        };
        let mut field = Field::new(name, dt, true);
        if let Some(ft) = orig_type {
            let mut meta = std::collections::HashMap::with_capacity(1);
            meta.insert("quorix.field_type".to_owned(), ft);
            field = field.with_metadata(meta);
        }
        arrow_fields.push(field);
    }
    arrow_fields.push(Field::new(SCORE_COLUMN_NAME, DataType::Float32, true));

    Arc::new(Schema::new(arrow_fields))
}

/// Table backing store: immutable local `.qseg` segments or a remote per-unit batch source.
enum TableSource {
    Local(Vec<Arc<dyn SegmentReader>>),
    Remote(Arc<dyn crate::remote_scan::RemoteUnitSource>),
}

/// DataFusion [`TableProvider`] wrapping Quorix immutable `.qseg` segments or a remote per-unit
/// batch source.
///
/// Enforces fail-closed [`SecurityContext`] (DLS/FLS/masking) on schema discovery,
/// filter pushdown, statistics reporting, and execution.
pub struct QuorixTableProvider {
    source: TableSource,
    security: SecurityContext,
    multi_value_fields: BTreeSet<String>,
    base_query: Option<Query>,
    base_query_dsl: Option<Vec<u8>>,
    analyzers: Arc<AnalyzerRegistry>,
    schema: SchemaRef,
    doc_value_fields: RwLock<BTreeSet<String>>,
}

impl fmt::Debug for QuorixTableProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (is_remote, segment_count) = match &self.source {
            TableSource::Local(segments) => (false, segments.len()),
            TableSource::Remote(remote) => (true, remote.units().len()),
        };
        f.debug_struct("QuorixTableProvider")
            .field("remote", &is_remote)
            .field("segment_or_unit_count", &segment_count)
            .field("has_dls", &self.security.has_dls())
            .field("has_fls", &self.security.has_fls())
            .field("multi_value_fields", &self.multi_value_fields)
            .field(
                "has_base_query",
                &(self.base_query.is_some() || self.base_query_dsl.is_some()),
            )
            .field("schema", &self.schema)
            .finish()
    }
}

impl QuorixTableProvider {
    /// Creates a new [`QuorixTableProvider`] discovering its FLS-scoped schema from `segments`.
    #[must_use]
    pub fn new(
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
    ) -> Self {
        let schema = discover_schema(&segments, &security, &multi_value_fields);
        Self {
            source: TableSource::Local(segments),
            security,
            multi_value_fields,
            base_query: None,
            base_query_dsl: None,
            analyzers: Arc::new(AnalyzerRegistry::default()),
            schema,
            doc_value_fields: RwLock::new(BTreeSet::new()),
        }
    }

    /// Creates a [`QuorixTableProvider`] with an explicit Arrow schema (useful when callers
    /// need a fixed schema contract where FLS-excluded columns project as null).
    #[must_use]
    pub fn with_schema(
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            source: TableSource::Local(segments),
            security,
            multi_value_fields,
            base_query: None,
            base_query_dsl: None,
            analyzers: Arc::new(AnalyzerRegistry::default()),
            schema,
            doc_value_fields: RwLock::new(BTreeSet::new()),
        }
    }

    /// Creates a [`QuorixTableProvider`] backed by a remote per-unit Arrow batch source.
    #[must_use]
    pub fn from_remote(source: Arc<dyn crate::remote_scan::RemoteUnitSource>) -> Self {
        let security = source.security().clone();
        let multi_value_fields = source.multi_value_fields().clone();
        let schema = source.schema();
        Self {
            source: TableSource::Remote(source),
            security,
            multi_value_fields,
            base_query: None,
            base_query_dsl: None,
            analyzers: Arc::new(AnalyzerRegistry::default()),
            schema,
            doc_value_fields: RwLock::new(BTreeSet::new()),
        }
    }

    /// Attaches a pushed-down full-text / structured `quorix_query::Query` (e.g., `MATCH`,
    /// `MATCH_PHRASE`, `TERM`, `RANGE`) whose BM25 scores populate `_score: Float32`.
    #[must_use]
    pub fn with_query(mut self, query: Query) -> Self {
        self.base_query = Some(query);
        self
    }

    /// Attaches raw OpenSearch Query DSL JSON bytes forwarded to remote scan units.
    #[must_use]
    pub fn with_base_query_dsl(mut self, query_dsl: Vec<u8>) -> Self {
        self.base_query_dsl = Some(query_dsl);
        self
    }

    /// Returns `true` when this table scans units over a remote batch source.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        matches!(self.source, TableSource::Remote(_))
    }

    /// Overrides the analyzer registry used when executing pushed-down full-text queries.
    #[must_use]
    pub fn with_analyzers(mut self, analyzers: Arc<AnalyzerRegistry>) -> Self {
        self.analyzers = analyzers;
        self
    }

    /// Names the fields that filters and aggregations of the running query read.
    ///
    /// `scaled_float` and `half_float` columns outside this set expose the number of the
    /// stored `_source`, as OpenSearch SQL/PPL does for projections; columns inside it expose
    /// the indexed doc values (the scaled long, the half-precision value), which are what
    /// OpenSearch filters and aggregates on.
    pub fn set_doc_value_fields(&self, fields: BTreeSet<String>) {
        *self
            .doc_value_fields
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = fields;
    }

    /// Returns the active [`SecurityContext`].
    #[must_use]
    pub const fn security(&self) -> &SecurityContext {
        &self.security
    }

    /// Returns the configured multi-value field demand set.
    #[must_use]
    pub const fn multi_value_fields(&self) -> &BTreeSet<String> {
        &self.multi_value_fields
    }

    /// Returns whether `expr` may be handed to the index as a query.
    ///
    /// A literal compared with a `float`, `half_float` or `scaled_float` column is compared in
    /// the double domain of the decoded doc values, which the index terms do not share, so
    /// DataFusion evaluates those filters on the scanned values.
    fn is_pushable(&self, expr: &Expr) -> bool {
        expr.column_refs().iter().all(|col| {
            self.schema
                .field_with_name(&col.name)
                .ok()
                .and_then(|f| f.metadata().get("quorix.field_type"))
                .is_none_or(|t| !matches!(t.as_str(), "float" | "half_float" | "scaled_float"))
        })
    }

    fn compute_source_fields(&self, projected_schema: &SchemaRef) -> BTreeSet<String> {
        let doc_value_fields = self
            .doc_value_fields
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        projected_schema
            .fields()
            .iter()
            .filter(|f| {
                matches!(f.data_type(), DataType::Float64)
                    && f.metadata()
                        .get("quorix.field_type")
                        .is_some_and(|t| t == "scaled_float" || t == "half_float")
                    && !doc_value_fields.contains(f.name())
            })
            .map(|f| f.name().clone())
            .collect()
    }

    fn project_and_push_filters(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
    ) -> DfResult<(SchemaRef, Vec<Query>)> {
        let projected_schema = match projection {
            Some(indices) => Arc::new(self.schema.project(indices).map_err(|e| {
                DataFusionError::ArrowError(Box::new(e), Some("projection failed".to_owned()))
            })?),
            None => Arc::clone(&self.schema),
        };
        let mut pushed_filters = Vec::new();
        for expr in filters {
            if !self.is_pushable(expr) {
                continue;
            }
            if let Some(q) = translate_expr_to_query(expr) {
                pushed_filters.push(q);
            }
        }
        Ok((projected_schema, pushed_filters))
    }

    /// Builds a [`QuorixScanExec`] directly for inspection (e.g., checking `partition_statistics`).
    pub fn build_scan_exec(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<QuorixScanExec> {
        let TableSource::Local(ref segments) = self.source else {
            return Err(DataFusionError::Execution(
                "cannot build local QuorixScanExec for a remote table".to_owned(),
            ));
        };
        let (projected_schema, pushed_filters) =
            self.project_and_push_filters(projection, filters)?;
        let effective_query = combine_queries(self.base_query.as_ref(), &pushed_filters);
        let source_fields = self.compute_source_fields(&projected_schema);

        Ok(QuorixScanExec::new(
            segments.clone(),
            self.security.clone(),
            self.multi_value_fields.clone(),
            projected_schema,
            effective_query,
            Arc::clone(&self.analyzers),
            limit,
        )
        .with_source_fields(source_fields))
    }

    /// Builds either [`QuorixScanExec`] (local tables) or
    /// [`crate::remote_scan::RemoteScanExec`] (tables with remote units).
    pub fn build_exec(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        match &self.source {
            TableSource::Local(_) => {
                Ok(Arc::new(self.build_scan_exec(projection, filters, limit)?)
                    as Arc<dyn ExecutionPlan>)
            }
            TableSource::Remote(remote) => {
                let (projected_schema, pushed_filters) =
                    self.project_and_push_filters(projection, filters)?;
                let pushed_only = if self.base_query_dsl.is_some() {
                    combine_queries(None, &pushed_filters)
                } else {
                    combine_queries(self.base_query.as_ref(), &pushed_filters)
                };
                let query_dsl = crate::remote_scan::combine_query_dsl(
                    self.base_query_dsl.as_deref(),
                    pushed_only.as_ref(),
                );
                let source_fields = self.compute_source_fields(&projected_schema);
                Ok(Arc::new(crate::remote_scan::RemoteScanExec::new(
                    Arc::clone(remote),
                    projected_schema,
                    query_dsl,
                    self.multi_value_fields.clone(),
                    source_fields,
                    limit,
                )) as Arc<dyn ExecutionPlan>)
            }
        }
    }
}

impl TableProvider for QuorixTableProvider {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|expr| {
                if self.is_pushable(expr) && translate_expr_to_query(expr).is_some() {
                    // Return `Inexact` so DataFusion still applies a residual filter on top
                    // for exact SQL NULL / type-coercion semantics while Quorix prunes rows.
                    TableProviderFilterPushDown::Inexact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    fn scan<'life0, 'life1, 'life2, 'life3, 'async_trait>(
        &'life0 self,
        _state: &'life1 dyn Session,
        projection: Option<&'life2 [usize]>,
        filters: &'life3 [Expr],
        limit: Option<usize>,
    ) -> Pin<Box<dyn Future<Output = DfResult<Arc<dyn ExecutionPlan>>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        'life3: 'async_trait,
        Self: 'async_trait,
    {
        let res = self.build_exec(projection, filters, limit);
        Box::pin(async move { res })
    }
}

/// Physical DataFusion [`ExecutionPlan`] scanning Quorix `.qseg` segments into Arrow batches.
///
/// Guarantees:
/// - Default scalar Arrow columns (`Int64`, `Float64`, `Boolean`, `Timestamp(ms, UTC)`,
///   `Dictionary<UInt32, Utf8>`).
/// - Projection-driven `List<T>` ONLY for columns in `multi_value_fields`.
/// - Fail-closed [`SecurityContext`] passed to every `SegmentReader` / `ScopedDocValues` /
///   `quorix-query` call.
/// - Disables metadata statistics pushdown (`Statistics::new_unknown`) whenever DLS, FLS,
///   masking, or a pushed-down query/filter is active.
pub struct QuorixScanExec {
    segments: Vec<Arc<dyn SegmentReader>>,
    security: SecurityContext,
    multi_value_fields: BTreeSet<String>,
    projected_schema: SchemaRef,
    pushed_query: Option<Query>,
    analyzers: Arc<AnalyzerRegistry>,
    limit: Option<usize>,
    properties: Arc<PlanProperties>,
    source_fields: BTreeSet<String>,
}

impl fmt::Debug for QuorixScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuorixScanExec")
            .field("segment_count", &self.segments.len())
            .field("has_dls", &self.security.has_dls())
            .field("has_fls", &self.security.has_fls())
            .field("has_masking", &self.security.has_masking())
            .field("has_pushed_query", &self.pushed_query.is_some())
            .field("limit", &self.limit)
            .field("projected_schema", &self.projected_schema)
            .finish()
    }
}

impl QuorixScanExec {
    /// Constructs a new [`QuorixScanExec`].
    #[must_use]
    pub fn new(
        segments: Vec<Arc<dyn SegmentReader>>,
        security: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        projected_schema: SchemaRef,
        pushed_query: Option<Query>,
        analyzers: Arc<AnalyzerRegistry>,
        limit: Option<usize>,
    ) -> Self {
        let eq_properties = EquivalenceProperties::new(Arc::clone(&projected_schema));
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            segments,
            security,
            multi_value_fields,
            projected_schema,
            pushed_query,
            analyzers,
            limit,
            properties,
            source_fields: BTreeSet::new(),
        }
    }

    /// Sets the float columns that expose the stored `_source` number instead of doc values.
    #[must_use]
    pub fn with_source_fields(mut self, source_fields: BTreeSet<String>) -> Self {
        self.source_fields = source_fields;
        self
    }

    /// Returns whether metadata-based statistics pushdown MUST be disabled for this scan.
    #[must_use]
    pub const fn statistics_disabled(&self) -> bool {
        self.security.has_dls()
            || !self.security.fls.is_unrestricted()
            || self.security.has_masking()
            || self.pushed_query.is_some()
    }

    /// Computes statistics for this plan, returning `Statistics::new_unknown` (`Precision::Absent`)
    /// whenever DLS, FLS, masking, or a pushed-down query is active.
    #[must_use]
    pub fn compute_statistics(&self) -> Statistics {
        if self.statistics_disabled() {
            return Statistics::new_unknown(&self.projected_schema);
        }
        let mut num_rows = 0_usize;
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-sql-ppl::scan_stats");
        for seg in &self.segments {
            let live = seg.effective_live_docs(&self.security);
            let bj = seg.block_join(&self.security);
            let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
            let doc_count = seg.doc_count_internal(&priv_token);
            let mut cursor = 0_u32;
            while let Some(doc) = live.next_live(cursor) {
                if doc >= doc_count {
                    break;
                }
                if root_bits.is_none_or(|pb| pb.is_parent(doc)) {
                    num_rows = num_rows.saturating_add(1);
                }
                match doc.checked_add(1) {
                    Some(next) => cursor = next,
                    None => break,
                }
            }
        }
        let mut stats = Statistics::new_unknown(&self.projected_schema);
        stats.num_rows = datafusion::common::stats::Precision::Exact(num_rows);
        stats
    }

    /// Executes the scan synchronously across all segments into Arrow [`RecordBatch`]es.
    pub fn collect_batches(&self) -> DfResult<Vec<RecordBatch>> {
        let mut batches = Vec::new();
        let mut remaining = self.limit;

        for seg in &self.segments {
            if matches!(remaining, Some(0)) {
                break;
            }

            let matched_docs = self.collect_matching_docs(seg.as_ref(), remaining)?;
            if matched_docs.is_empty() {
                continue;
            }

            if let Some(ref mut rem) = remaining {
                *rem = rem.saturating_sub(matched_docs.len());
            }

            for chunk in matched_docs.chunks(DEFAULT_BATCH_SIZE) {
                let batch = build_record_batch(
                    seg.as_ref(),
                    &self.security,
                    &self.projected_schema,
                    &self.multi_value_fields,
                    &self.source_fields,
                    chunk,
                )?;
                batches.push(batch);
            }
        }

        Ok(batches)
    }

    fn collect_matching_docs(
        &self,
        seg: &dyn SegmentReader,
        limit: Option<usize>,
    ) -> DfResult<Vec<(u32, f32)>> {
        collect_matching_docs_on_segment(
            seg,
            &self.security,
            self.pushed_query.as_ref(),
            &self.analyzers,
            limit,
        )
    }
}

/// Collects matching `(doc_id, score)` rows from `seg` honoring block-join root filtering and
/// fail-closed [`SecurityContext`] enforcement.
pub fn collect_matching_docs_on_segment(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    pushed_query: Option<&Query>,
    analyzers: &AnalyzerRegistry,
    limit: Option<usize>,
) -> DfResult<Vec<(u32, f32)>> {
    if let Some(query) = pushed_query {
        let res = execute_query_on_segment(query, seg, sec, analyzers, QueryExecOptions::default())
            .map_err(|e| DataFusionError::Execution(format!("quorix-query failed: {e}")))?;

        let bj = seg.block_join(sec);
        let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
        let mut out: Vec<(u32, f32)> = res
            .hits
            .into_iter()
            .filter(|hit| root_bits.is_none_or(|pb| pb.is_parent(hit.doc_id)))
            .map(|hit| (hit.doc_id, hit.score))
            .collect();
        if let Some(max) = limit {
            out.truncate(max);
        }
        return Ok(out);
    }

    let live = seg.effective_live_docs(sec);
    let bj = seg.block_join(sec);
    let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
    let priv_token =
        InternalSystemPrivilege::acquire_audited_internal("quorix-sql-ppl::scan_live_docs");
    let doc_count = seg.doc_count_internal(&priv_token);
    let mut out = Vec::new();
    let mut cursor = 0_u32;
    while let Some(doc) = live.next_live(cursor) {
        if doc >= doc_count {
            break;
        }
        if root_bits.is_none_or(|pb| pb.is_parent(doc)) {
            out.push((doc, 1.0_f32));
            if let Some(max) = limit
                && out.len() >= max
            {
                break;
            }
        }
        match doc.checked_add(1) {
            Some(next) => cursor = next,
            None => break,
        }
    }
    Ok(out)
}

impl DisplayAs for QuorixScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "QuorixScanExec: segments={}, dls={}, fls={}, pushed_query={}, limit={:?}",
                    self.segments.len(),
                    self.security.has_dls(),
                    self.security.has_fls(),
                    self.pushed_query.is_some(),
                    self.limit
                )
            }
        }
    }
}

impl ExecutionPlan for QuorixScanExec {
    fn name(&self) -> &str {
        "QuorixScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Internal(
                "QuorixScanExec does not accept child execution plans".to_owned(),
            ));
        }
        Ok(self)
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DfResult<Arc<Statistics>> {
        Ok(Arc::new(self.compute_statistics()))
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let schema = Arc::clone(&self.projected_schema);
        let batches = self.collect_batches()?;
        let stream = MemoryStream::try_new(batches, schema, None)?;
        Ok(Box::pin(stream))
    }
}

/// Builds a single Arrow [`RecordBatch`] from matched `(doc_id, score)` rows on `seg`,
/// strictly passing `&SecurityContext` to every `SegmentReader` / `ScopedDocValues` access.
pub fn build_record_batch_from_docs(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    schema: &SchemaRef,
    multi_value_fields: &BTreeSet<String>,
    source_fields: &BTreeSet<String>,
    docs: &[(u32, f32)],
) -> DfResult<RecordBatch> {
    build_record_batch(seg, sec, schema, multi_value_fields, source_fields, docs)
}

/// Builds a single Arrow [`RecordBatch`] from matched `(doc_id, score)` rows on `seg`,
/// strictly passing `&SecurityContext` to every `SegmentReader` / `ScopedDocValues` access.
fn build_record_batch(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    schema: &SchemaRef,
    multi_value_fields: &BTreeSet<String>,
    source_fields: &BTreeSet<String>,
    docs: &[(u32, f32)],
) -> DfResult<RecordBatch> {
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());

    let needs_source = schema_has_source_fallback(seg, sec, schema)
        || schema
            .fields()
            .iter()
            .any(|f| source_fields.contains(f.name()));
    let source_values = if needs_source {
        fetch_source_values(seg, sec, docs)
    } else {
        None
    };

    for field in schema.fields() {
        let name = field.name();
        let data_type = field.data_type();

        if name == SCORE_COLUMN_NAME {
            let mut builder = Float32Builder::with_capacity(docs.len());
            for &(_, score) in docs {
                builder.append_value(score);
            }
            columns.push(Arc::new(builder.finish()));
            continue;
        }

        // Fail closed under FLS: emit all-null array if field is disallowed.
        if !sec.is_field_allowed(name) {
            columns.push(new_null_array(data_type, docs.len()));
            continue;
        }

        let Some(fid) = seg.field_id_by_name(name, sec) else {
            columns.push(new_null_array(data_type, docs.len()));
            continue;
        };
        let dv_opt = seg.doc_values(fid, sec);

        let is_list = multi_value_fields.contains(name) || matches!(data_type, DataType::List(_));
        let col = if is_list {
            match (dv_opt, data_type) {
                (Some(dv), DataType::List(item_field)) => build_list_column(&dv, item_field, docs)?,
                _ => new_null_array(data_type, docs.len()),
            }
        } else if let DataType::Struct(fields) = data_type {
            match dv_opt {
                Some(dv) if dv.is_numeric() => build_geo_struct_column(&dv, fields, docs)?,
                _ => new_null_array(data_type, docs.len()),
            }
        } else if matches!(data_type, DataType::Dictionary(_, _)) {
            match dv_opt {
                Some(dv) if dv.is_sorted_keyword() => build_scalar_column(&dv, data_type, docs)?,
                _ => build_dict_from_sources(source_values.as_deref(), name, data_type, docs.len()),
            }
        } else if source_fields.contains(name)
            && let Some(sources) = source_values.as_deref()
        {
            let half = field
                .metadata()
                .get("quorix.field_type")
                .is_some_and(|t| t == "half_float");
            build_source_float_column(dv_opt.as_ref(), sources, name, half, docs)?
        } else {
            match dv_opt {
                Some(dv) => build_scalar_column(&dv, data_type, docs)?,
                None => new_null_array(data_type, docs.len()),
            }
        };
        columns.push(col);
    }

    RecordBatch::try_new(Arc::clone(schema), columns).map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct RecordBatch".to_owned()),
        )
    })
}

fn schema_has_source_fallback(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    schema: &SchemaRef,
) -> bool {
    for field in schema.fields() {
        let name = field.name();
        if name == SCORE_COLUMN_NAME || !sec.is_field_allowed(name) {
            continue;
        }
        let DataType::Dictionary(key, value) = field.data_type() else {
            continue;
        };
        if !matches!(key.as_ref(), DataType::UInt32) || !matches!(value.as_ref(), DataType::Utf8) {
            continue;
        }
        let Some(fid) = seg.field_id_by_name(name, sec) else {
            continue;
        };
        if !matches!(seg.doc_values(fid, sec), Some(dv) if dv.is_sorted_keyword()) {
            return true;
        }
    }
    false
}

fn fetch_source_values(
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    docs: &[(u32, f32)],
) -> Option<Vec<Option<serde_json::Value>>> {
    if sec.has_fls() || sec.has_masking() {
        return None;
    }
    let doc_ids: Vec<u32> = docs.iter().map(|&(doc_id, _)| doc_id).collect();
    let mut fut = seg.fetch_stored_sources(&doc_ids, sec);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let fetched = match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(Ok(values)) => values,
        _ => return None,
    };
    Some(
        fetched
            .into_iter()
            .map(|bytes| {
                let bytes = bytes?;
                if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    return Some(value);
                }
                if bytes.first() == Some(&1) {
                    return serde_json::from_slice::<serde_json::Value>(&bytes[1..]).ok();
                }
                None
            })
            .collect(),
    )
}

fn lookup_source_value<'a>(
    source: &'a serde_json::Value,
    name: &str,
) -> Option<&'a serde_json::Value> {
    if let Some(value) = source.get(name) {
        return Some(value);
    }
    let mut current = source;
    for part in name.split('.') {
        match current {
            serde_json::Value::Object(map) => {
                current = map.get(part)?;
            }
            serde_json::Value::Array(items) => {
                let first = items.iter().find_map(|item| item.get(part))?;
                current = first;
            }
            _ => return None,
        }
    }
    Some(current)
}

fn source_value_to_string(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        serde_json::Value::Bool(b) => Some(b.to_string()),
        other => Some(other.to_string()),
    }
}

fn build_dict_from_sources(
    sources: Option<&[Option<serde_json::Value>]>,
    field_name: &str,
    data_type: &DataType,
    len: usize,
) -> ArrayRef {
    let Some(sources) = sources else {
        return new_null_array(data_type, len);
    };
    let raw: Vec<Option<String>> = (0..len)
        .map(|row| {
            sources
                .get(row)
                .and_then(Option::as_ref)
                .and_then(|source| lookup_source_value(source, field_name))
                .and_then(source_value_to_string)
        })
        .collect();
    let mut ord_to_local: BTreeMap<String, u32> = BTreeMap::new();
    for value in raw.iter().flatten() {
        ord_to_local.entry(value.clone()).or_insert(0);
    }
    let mut dict_values = StringBuilder::new();
    for (local_idx, (value, slot)) in ord_to_local.iter_mut().enumerate() {
        *slot = local_idx as u32;
        dict_values.append_value(value);
    }
    let mut keys = UInt32Builder::with_capacity(len);
    for value in &raw {
        match value.as_ref().and_then(|v| ord_to_local.get(v).copied()) {
            Some(idx) => keys.append_value(idx),
            None => keys.append_null(),
        }
    }
    match DictionaryArray::<UInt32Type>::try_new(keys.finish(), Arc::new(dict_values.finish())) {
        Ok(dict) => Arc::new(dict),
        Err(_) => new_null_array(data_type, len),
    }
}

fn build_geo_struct_column(
    dv: &quorix_index::ScopedDocValues<'_>,
    fields: &Fields,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut lat_builder = Float64Builder::with_capacity(docs.len());
    let mut lon_builder = Float64Builder::with_capacity(docs.len());
    let mut valid = Vec::with_capacity(docs.len());
    for &(doc_id, _) in docs {
        let points = dv.doc_geo_points(doc_id).map_err(dv_err)?;
        if let Some(&(lat, lon)) = points.first() {
            lat_builder.append_value(lat);
            lon_builder.append_value(lon);
            valid.push(true);
        } else {
            lat_builder.append_null();
            lon_builder.append_null();
            valid.push(false);
        }
    }
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(lat_builder.finish()),
        Arc::new(lon_builder.finish()),
    ];
    let nulls = NullBuffer::from(valid);
    let array = StructArray::try_new(fields.clone(), arrays, Some(nulls)).map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct geo_point StructArray".to_owned()),
        )
    })?;
    Ok(Arc::new(array))
}

/// Builds a `Float64` column from the `_source` numbers: the number as written for a
/// `scaled_float`, narrowed to `f32` for a `half_float`. A document whose source holds no number
/// for the field (no source, `copy_to`, object arrays) falls back to its doc value.
fn build_source_float_column(
    dv: Option<&quorix_index::ScopedDocValues<'_>>,
    sources: &[Option<serde_json::Value>],
    field_name: &str,
    narrow_to_f32: bool,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut builder = Float64Builder::with_capacity(docs.len());
    for (row, &(doc_id, _)) in docs.iter().enumerate() {
        let from_source = sources
            .get(row)
            .and_then(Option::as_ref)
            .and_then(|source| lookup_source_value(source, field_name))
            .map(|raw| match raw {
                serde_json::Value::Array(items) => items.first().unwrap_or(raw),
                other => other,
            })
            .and_then(|raw| match raw {
                serde_json::Value::Number(n) => n.as_f64(),
                serde_json::Value::String(s) => s.trim().parse::<f64>().ok(),
                _ => None,
            })
            .map(|v| {
                if narrow_to_f32 {
                    f64::from(v as f32)
                } else {
                    v
                }
            });
        let value = match (from_source, dv) {
            (Some(v), _) => Some(v),
            (None, Some(dv)) => dv.iter_doc_values_f64(doc_id).map_err(dv_err)?.next(),
            (None, None) => None,
        };
        match value {
            Some(v) => builder.append_value(v),
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn build_scalar_column(
    dv: &quorix_index::ScopedDocValues<'_>,
    data_type: &DataType,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    match data_type {
        DataType::Int64 => {
            let mut builder = Int64Builder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                match dv.column_kind() {
                    ColumnKind::NumericU64 => {
                        let vals = dv.iter_doc_values_u64(doc_id).map_err(dv_err)?;
                        if let Some(v) = vals.into_iter().next() {
                            builder.append_value(v as i64);
                        } else {
                            builder.append_null();
                        }
                    }
                    _ => {
                        let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                        if let Some(v) = vals.into_iter().next() {
                            builder.append_value(v);
                        } else {
                            builder.append_null();
                        }
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let mut builder = TimestampMillisecondBuilder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                if let Some(v) = vals.into_iter().next() {
                    builder.append_value(v);
                } else {
                    builder.append_null();
                }
            }
            Ok(Arc::new(builder.finish().with_timezone("UTC")))
        }
        DataType::Float64 => {
            let mut builder = Float64Builder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_f64(doc_id).map_err(dv_err)?;
                if let Some(v) = vals.into_iter().next() {
                    builder.append_value(v);
                } else {
                    builder.append_null();
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Boolean => {
            let mut builder = BooleanBuilder::with_capacity(docs.len());
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_bool(doc_id).map_err(dv_err)?;
                if let Some(v) = vals.into_iter().next() {
                    builder.append_value(v);
                } else {
                    builder.append_null();
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Dictionary(key, val)
            if matches!(key.as_ref(), DataType::UInt32)
                && matches!(val.as_ref(), DataType::Utf8) =>
        {
            if !dv.is_sorted_keyword() {
                return Ok(new_null_array(data_type, docs.len()));
            }
            build_keyword_dict_scalar(dv, docs)
        }
        _ => Ok(new_null_array(data_type, docs.len())),
    }
}

fn build_keyword_dict_scalar(
    dv: &quorix_index::ScopedDocValues<'_>,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut keys_builder = UInt32Builder::with_capacity(docs.len());
    let mut ord_to_local: BTreeMap<u32, u32> = BTreeMap::new();
    let mut doc_ords = Vec::new();
    let mut raw_keys: Vec<Option<u32>> = Vec::with_capacity(docs.len());

    for &(doc_id, _) in docs {
        doc_ords.clear();
        dv.doc_ordinals(doc_id, &mut doc_ords).map_err(dv_err)?;
        if let Some(&ord) = doc_ords.first() {
            ord_to_local.entry(ord).or_insert(0);
            raw_keys.push(Some(ord));
        } else {
            raw_keys.push(None);
        }
    }

    let mut dict_values = StringBuilder::new();
    let mut term_buf = Vec::new();
    for (local_idx, (ord, slot)) in ord_to_local.iter_mut().enumerate() {
        *slot = local_idx as u32;
        term_buf.clear();
        if dv.decode_ord_into(*ord, &mut term_buf).map_err(dv_err)? {
            dict_values.append_value(String::from_utf8_lossy(&term_buf));
        } else {
            dict_values.append_null();
        }
    }

    for key_opt in raw_keys {
        match key_opt.and_then(|ord| ord_to_local.get(&ord).copied()) {
            Some(local) => keys_builder.append_value(local),
            None => keys_builder.append_null(),
        }
    }

    let dict = DictionaryArray::<UInt32Type>::try_new(
        keys_builder.finish(),
        Arc::new(dict_values.finish()),
    )
    .map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct DictionaryArray".to_owned()),
        )
    })?;
    Ok(Arc::new(dict))
}

fn build_list_column(
    dv: &quorix_index::ScopedDocValues<'_>,
    item_field: &Arc<Field>,
    docs: &[(u32, f32)],
) -> DfResult<ArrayRef> {
    let mut offsets: Vec<i32> = Vec::with_capacity(docs.len() + 1);
    offsets.push(0);
    let mut cur_offset: i32 = 0;

    let values_array: ArrayRef = match item_field.data_type() {
        DataType::Int64 => {
            let mut builder = Int64Builder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish())
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let mut builder = TimestampMillisecondBuilder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish().with_timezone("UTC"))
        }
        DataType::Float64 => {
            let mut builder = Float64Builder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_f64(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish())
        }
        DataType::Boolean => {
            let mut builder = BooleanBuilder::new();
            for &(doc_id, _) in docs {
                let vals = dv.iter_doc_values_bool(doc_id).map_err(dv_err)?;
                for v in vals {
                    builder.append_value(v);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            Arc::new(builder.finish())
        }
        DataType::Dictionary(key, val)
            if matches!(key.as_ref(), DataType::UInt32)
                && matches!(val.as_ref(), DataType::Utf8) =>
        {
            if !dv.is_sorted_keyword() {
                return Ok(new_null_array(
                    &DataType::List(Arc::clone(item_field)),
                    docs.len(),
                ));
            }
            let mut ord_to_local: BTreeMap<u32, u32> = BTreeMap::new();
            let mut doc_ords = Vec::new();
            let mut flat_ords: Vec<u32> = Vec::new();
            for &(doc_id, _) in docs {
                doc_ords.clear();
                dv.doc_ordinals(doc_id, &mut doc_ords).map_err(dv_err)?;
                for &ord in &doc_ords {
                    ord_to_local.entry(ord).or_insert(0);
                    flat_ords.push(ord);
                    cur_offset += 1;
                }
                offsets.push(cur_offset);
            }
            let mut dict_values = StringBuilder::new();
            let mut term_buf = Vec::new();
            for (local_idx, (ord, slot)) in ord_to_local.iter_mut().enumerate() {
                *slot = local_idx as u32;
                term_buf.clear();
                if dv.decode_ord_into(*ord, &mut term_buf).map_err(dv_err)? {
                    dict_values.append_value(String::from_utf8_lossy(&term_buf));
                } else {
                    dict_values.append_null();
                }
            }
            let mut keys_builder = UInt32Builder::with_capacity(flat_ords.len());
            for ord in flat_ords {
                if let Some(&local) = ord_to_local.get(&ord) {
                    keys_builder.append_value(local);
                } else {
                    keys_builder.append_null();
                }
            }
            let dict = DictionaryArray::<UInt32Type>::try_new(
                keys_builder.finish(),
                Arc::new(dict_values.finish()),
            )
            .map_err(|e| {
                DataFusionError::ArrowError(
                    Box::new(e),
                    Some("failed to construct List DictionaryArray".to_owned()),
                )
            })?;
            Arc::new(dict)
        }
        _ => {
            return Ok(new_null_array(
                &DataType::List(Arc::clone(item_field)),
                docs.len(),
            ));
        }
    };

    let list = ListArray::try_new(
        Arc::clone(item_field),
        OffsetBuffer::new(offsets.into()),
        values_array,
        None,
    )
    .map_err(|e| {
        DataFusionError::ArrowError(
            Box::new(e),
            Some("failed to construct ListArray".to_owned()),
        )
    })?;
    Ok(Arc::new(list))
}

fn dv_err(err: quorix_index::DocValuesError) -> DataFusionError {
    DataFusionError::Execution(format!("doc values error: {err}"))
}

fn combine_queries(base_query: Option<&Query>, filters: &[Query]) -> Option<Query> {
    if base_query.is_none() && filters.is_empty() {
        return None;
    }
    if base_query.is_none() && filters.len() == 1 {
        return Some(filters[0].clone());
    }
    if filters.is_empty() {
        return base_query.cloned();
    }
    let mut b = BoolQuery::default();
    if let Some(q) = base_query {
        b.must.push(q.clone());
    }
    b.filter.extend(filters.iter().cloned());
    Some(Query::Bool(b))
}

/// Translates a supported DataFusion [`Expr`] predicate into a `quorix_query::Query`.
///
/// Supported forms: `=`, `!=`, `<`, `<=`, `>`, `>=`, `AND`, `OR`, `IN`, `NOT`.
#[must_use]
pub fn translate_expr_to_query(expr: &Expr) -> Option<Query> {
    match expr {
        Expr::BinaryExpr(bin) => match bin.op {
            Operator::And => {
                let left = translate_expr_to_query(&bin.left)?;
                let right = translate_expr_to_query(&bin.right)?;
                let mut b = BoolQuery::default();
                b.filter.push(left);
                b.filter.push(right);
                Some(Query::Bool(b))
            }
            Operator::Or => {
                let left = translate_expr_to_query(&bin.left)?;
                let right = translate_expr_to_query(&bin.right)?;
                let mut b = BoolQuery::default();
                b.should.push(left);
                b.should.push(right);
                Some(Query::Bool(b))
            }
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq => {
                let (field, value, op) = extract_col_lit_pair(&bin.left, &bin.right, bin.op)?;
                if field == SCORE_COLUMN_NAME {
                    return None;
                }
                match op {
                    Operator::Eq => Some(Query::Term(TermQuery {
                        doc_freq: None,
                        field,
                        value: scalar_to_term_value(value)?,
                        boost: 1.0,
                    })),
                    Operator::NotEq => {
                        let mut b = BoolQuery::default();
                        b.must_not.push(Query::Term(TermQuery {
                            doc_freq: None,
                            field,
                            value: scalar_to_term_value(value)?,
                            boost: 1.0,
                        }));
                        Some(Query::Bool(b))
                    }
                    Operator::Lt => Some(Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field,
                        lower: RangeBound::Unbounded,
                        upper: RangeBound::Excluded(scalar_to_range_value(value)?),
                        boost: 1.0,
                    })),
                    Operator::LtEq => Some(Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field,
                        lower: RangeBound::Unbounded,
                        upper: RangeBound::Included(scalar_to_range_value(value)?),
                        boost: 1.0,
                    })),
                    Operator::Gt => Some(Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field,
                        lower: RangeBound::Excluded(scalar_to_range_value(value)?),
                        upper: RangeBound::Unbounded,
                        boost: 1.0,
                    })),
                    Operator::GtEq => Some(Query::Range(RangeQuery {
                        relation: quorix_query::RangeRelation::Intersects,
                        field,
                        lower: RangeBound::Included(scalar_to_range_value(value)?),
                        upper: RangeBound::Unbounded,
                        boost: 1.0,
                    })),
                    _ => None,
                }
            }
            _ => None,
        },
        Expr::InList(in_list) => {
            let field = unwrap_column_name(&in_list.expr)?;
            if field == SCORE_COLUMN_NAME {
                return None;
            }
            let mut values = Vec::with_capacity(in_list.list.len());
            for item in &in_list.list {
                let lit = unwrap_literal(item)?;
                values.push(scalar_to_term_value(lit)?);
            }
            let terms = Query::Terms(TermsQuery {
                field,
                values,
                boost: 1.0,
            });
            if in_list.negated {
                let mut b = BoolQuery::default();
                b.must_not.push(terms);
                Some(Query::Bool(b))
            } else {
                Some(terms)
            }
        }
        Expr::Not(inner) => {
            let q = translate_expr_to_query(inner)?;
            let mut b = BoolQuery::default();
            b.must_not.push(q);
            Some(Query::Bool(b))
        }
        _ => None,
    }
}

fn unwrap_column_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Column(col) => Some(col.name.clone()),
        Expr::Cast(cast) => unwrap_column_name(&cast.expr),
        Expr::TryCast(cast) => unwrap_column_name(&cast.expr),
        _ => None,
    }
}

fn unwrap_literal(expr: &Expr) -> Option<&ScalarValue> {
    match expr {
        Expr::Literal(val, _) => Some(val),
        Expr::Cast(cast) => unwrap_literal(&cast.expr),
        Expr::TryCast(cast) => unwrap_literal(&cast.expr),
        _ => None,
    }
}

fn flip_comparison(op: Operator) -> Operator {
    match op {
        Operator::Lt => Operator::Gt,
        Operator::LtEq => Operator::GtEq,
        Operator::Gt => Operator::Lt,
        Operator::GtEq => Operator::LtEq,
        other => other,
    }
}

fn extract_col_lit_pair<'a>(
    left: &'a Expr,
    right: &'a Expr,
    op: Operator,
) -> Option<(String, &'a ScalarValue, Operator)> {
    if let (Some(col), Some(lit)) = (unwrap_column_name(left), unwrap_literal(right)) {
        Some((col, lit, op))
    } else if let (Some(lit), Some(col)) = (unwrap_literal(left), unwrap_column_name(right)) {
        Some((col, lit, flip_comparison(op)))
    } else {
        None
    }
}

fn scalar_to_term_value(val: &ScalarValue) -> Option<TermValue> {
    match val {
        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => {
            Some(TermValue::String(s.clone()))
        }
        ScalarValue::Dictionary(_, inner) => scalar_to_term_value(inner),
        ScalarValue::Int64(Some(v)) => Some(TermValue::Int(*v)),
        ScalarValue::Int32(Some(v)) => Some(TermValue::Int(i64::from(*v))),
        ScalarValue::Int16(Some(v)) => Some(TermValue::Int(i64::from(*v))),
        ScalarValue::Int8(Some(v)) => Some(TermValue::Int(i64::from(*v))),
        ScalarValue::UInt64(Some(v)) => Some(TermValue::Uint(*v)),
        ScalarValue::UInt32(Some(v)) => Some(TermValue::Uint(u64::from(*v))),
        ScalarValue::Float64(Some(v)) => Some(TermValue::Float(*v)),
        ScalarValue::Float32(Some(v)) => Some(TermValue::Float(f64::from(*v))),
        ScalarValue::Boolean(Some(b)) => Some(TermValue::Bool(*b)),
        _ => None,
    }
}

fn scalar_to_range_value(val: &ScalarValue) -> Option<RangeValue> {
    match val {
        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => {
            Some(RangeValue::Keyword(s.clone()))
        }
        ScalarValue::Dictionary(_, inner) => scalar_to_range_value(inner),
        ScalarValue::Int64(Some(v)) => Some(RangeValue::Int(*v)),
        ScalarValue::Int32(Some(v)) => Some(RangeValue::Int(i64::from(*v))),
        ScalarValue::Int16(Some(v)) => Some(RangeValue::Int(i64::from(*v))),
        ScalarValue::Int8(Some(v)) => Some(RangeValue::Int(i64::from(*v))),
        ScalarValue::UInt64(Some(v)) => Some(RangeValue::Uint(*v)),
        ScalarValue::UInt32(Some(v)) => Some(RangeValue::Uint(u64::from(*v))),
        ScalarValue::Float64(Some(v)) => Some(RangeValue::Float(*v)),
        ScalarValue::Float32(Some(v)) => Some(RangeValue::Float(f64::from(*v))),
        ScalarValue::TimestampMillisecond(Some(ms), _) => Some(RangeValue::DateMillis(*ms)),
        _ => None,
    }
}
