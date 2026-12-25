//! Remote batch source abstraction and `RemoteScanExec` for SQL and PPL queries over
//! tables whose shard units live on other nodes.
//!
//! # Design
//!
//! Following OpenSearch SQL 3.10.x (`opensearch-project/sql`: `OpenSearchIndexScan` /
//! `CalciteLogicalIndexScan` with point-in-time reads and pushed-down filter, projection, and
//! limit), the node that receives a SQL or PPL statement plans and executes it locally while
//! reading non-local tables through internal node steps:
//!
//! - **Two scan implementations:**
//!   1. Local scan ([`crate::scan::QuorixScanExec`]): unchanged code path and speed whenever
//!      every shard unit of a table lives on the receiving node.
//!   2. Remote scan ([`RemoteScanExec`]): used for any table that has at least one shard unit
//!      on another node (split indices across nodes, whole indices on other nodes, multi-table
//!      joins, wildcards). Local units of a split table are still read in-process without
//!      loopback HTTP; remote units are read over internal `x-quorix-sql-step` requests.
//! - **Internal scan step protocol:** `schema`, `open`, `page`, and `close` operations return
//!   Arrow IPC streams (`StreamWriter` / `StreamReader`, one `RecordBatch` per page stream so
//!   per-batch `Dictionary<UInt32, Utf8>` values never collide) instead of JSON `_search` hits.
//!   Each unit pins its own point-in-time context on the owning node so data stays consistent
//!   while the statement reads pages.
//! - **Pushdowns:** Column projection, `multi_value_fields` / `source_fields` hints, pushed-down
//!   `quorix_query::Query` filters (encoded as OpenSearch Query DSL JSON), and remaining row
//!   limits are sent to each unit. Neither `QuorixSqlExecutor` nor `PplExecutor` pushes
//!   aggregations into `QuorixScanExec` today, so aggregations execute on the coordinating node
//!   over the streamed Arrow batches (exact, reusing the single-node operators).
//! - **Security:** Every remote step authenticates the caller with the request headers, checks
//!   search permission per index, runs `limit_scope` (DLS/FLS/masking), and binds open scan
//!   contexts to `(user, tenant, security_epoch, peer_node)`.
//! - **Limits & cancellation:** Each page is capped at [`MAX_SCAN_PAGE_BYTES`] and accounted
//!   against [`CircuitBreakerRegistry`] (`BreakerKind::Request`). A [`CancellationToken`] stops
//!   paging and closes all open unit contexts on EOF, error, timeout, `_tasks/_cancel`, or drop.
//! - **Fault handling:** Units are pre-opened before paging begins. If opening a unit or
//!   fetching its very first page fails with a retryable error, [`RemoteScanExec`] tries another
//!   in-sync copy of that unit (excluding copies already tried). Once a unit's first page has
//!   been received, any failure aborts the entire statement rather than returning partial rows.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Cursor;
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::new_null_array;
use datafusion::arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::arrow::ipc::writer::StreamWriter;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result as DfResult, Statistics};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use quorix_common::{
    BoxFuture, BreakerKind, CancellationToken, CircuitBreakerRegistry, MemoryReservation, NodeId,
    QuorixError, QuorixResult, SecurityContext,
};
use quorix_query::{BoolQuery, Query, RangeBound, RangeValue, TermValue};
use serde_json::{Map, Number, Value, json};

use crate::ppl::ir::{PplIrExpr, PplLogicalPlan};
use crate::sql::ir::{IrExpr, LogicalPlan};

/// Default rows requested per remote scan page.
pub const DEFAULT_SCAN_PAGE_ROWS: usize = 1024;

/// Hard upper bound (bytes) for a single encoded Arrow IPC scan page.
pub const MAX_SCAN_PAGE_BYTES: usize = 4 * 1024 * 1024;

/// One physical shard unit belonging to a table read by [`RemoteScanExec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitSpec {
    /// Concrete index name.
    pub index: String,
    /// Physical shard number (`0` for whole indices).
    pub shard: u32,
    /// Whether this index is split into per-shard units.
    pub split: bool,
    /// Initial node chosen for this unit (`None` means local in-process read).
    pub node: Option<NodeId>,
    /// In-sync nodes that hold a copy of this unit at planning time.
    pub in_sync: Vec<NodeId>,
}

/// Request sent to open a point-in-time scan context on a single unit.
#[derive(Debug, Clone)]
pub struct ScanOpenRequest {
    /// Projected column names in schema order.
    pub columns: Vec<String>,
    /// Pushed-down filter/query encoded as OpenSearch Query DSL JSON.
    pub query_dsl: Option<Vec<u8>>,
    /// Fields that demand multi-value `List<T>` columns.
    pub multi_value_fields: BTreeSet<String>,
    /// Float fields (`scaled_float` / `half_float`) that read from `_source`.
    pub source_fields: BTreeSet<String>,
    /// Maximum rows to return from this unit (`None` means unbounded).
    pub limit: Option<usize>,
    /// Rows requested per page.
    pub page_rows: usize,
    /// Maximum encoded Arrow IPC bytes per page.
    pub max_page_bytes: usize,
    /// Whether to return the first page inline with the open response.
    pub include_first_page: bool,
}

/// Opaque handle to an open point-in-time scan context for one unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanCursor {
    /// Concrete index name.
    pub index: String,
    /// Physical shard number.
    pub shard: u32,
    /// Node holding the context (`None` for local in-process contexts).
    pub node: Option<NodeId>,
    /// Opaque context identifier returned by the owning node.
    pub context_id: String,
}

/// Result of opening a unit scan context.
#[derive(Debug)]
pub struct OpenedUnit {
    /// Open cursor to fetch further pages (or close early); `None` when already exhausted.
    pub cursor: Option<ScanCursor>,
    /// Optional first page returned inline when `include_first_page` was requested.
    pub batches: Vec<RecordBatch>,
    /// Encoded byte size of `batches` (for circuit breaker accounting).
    pub bytes: usize,
    /// `true` when the unit has no more rows and its context is already closed.
    pub done: bool,
}

/// Result of fetching one page from an open unit scan context.
#[derive(Debug)]
pub struct ScanPage {
    /// Decoded Arrow record batches for this page.
    pub batches: Vec<RecordBatch>,
    /// Encoded byte size of this page (for circuit breaker accounting).
    pub bytes: usize,
    /// `true` when this page exhausted the unit and its context is already closed.
    pub done: bool,
}

/// Explains where a table's units are read from in `EXPLAIN` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableExplainSource {
    /// `true` when at least one unit is read from a remote node.
    pub remote: bool,
    /// Human-readable unit placements (`"shard@node"` or `"shard@local"`).
    pub units: Vec<String>,
}

/// Shared list of currently open unit scan cursors for deterministic cleanup on EOF, error,
/// cancellation, or drop.
#[derive(Debug, Default)]
pub struct OpenCursorList {
    cursors: Mutex<Vec<ScanCursor>>,
}

impl OpenCursorList {
    /// Creates an empty cursor list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a newly opened cursor.
    pub fn insert(&self, cursor: ScanCursor) {
        self.cursors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(cursor);
    }

    /// Removes a cursor once exhausted or explicitly closed.
    pub fn remove(&self, cursor: &ScanCursor) {
        self.cursors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|c| c != cursor);
    }

    /// Drains all remaining open cursors.
    pub fn drain(&self) -> Vec<ScanCursor> {
        std::mem::take(
            &mut *self
                .cursors
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    /// Returns the number of currently tracked open cursors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cursors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `true` when no open cursors remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Object-safe source of Arrow batches for tables that have units on remote nodes.
pub trait RemoteUnitSource: Send + Sync {
    /// Concrete table name.
    fn table_name(&self) -> &str;

    /// FLS-scoped Arrow schema discovered for this table.
    fn schema(&self) -> SchemaRef;

    /// Security context flags used for statistics disabling and diagnostics.
    fn security(&self) -> &SecurityContext;

    /// Multi-value fields configured for this table.
    fn multi_value_fields(&self) -> &BTreeSet<String>;

    /// Ordered physical shard units backing this table.
    fn units(&self) -> &[UnitSpec];

    /// Optional cancellation token bound to the enclosing SQL/PPL request.
    fn cancel_token(&self) -> CancellationToken;

    /// Optional shared circuit breaker bounding page and statement memory.
    fn breaker(&self) -> Option<Arc<CircuitBreakerRegistry>>;

    /// Shared cursor tracker used to release open contexts on drop or abort.
    fn cursor_list(&self) -> Option<Arc<OpenCursorList>> {
        None
    }

    /// Opens a point-in-time scan context for `unit`, skipping nodes in `excluded`.
    fn open_unit<'a>(
        &'a self,
        unit: &'a UnitSpec,
        req: &'a ScanOpenRequest,
        excluded: &'a [NodeId],
    ) -> BoxFuture<'a, QuorixResult<OpenedUnit>>;

    /// Reads the next page from `cursor`.
    fn next_page<'a>(
        &'a self,
        cursor: &'a ScanCursor,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, QuorixResult<ScanPage>>;

    /// Best-effort close freeing the point-in-time context held for `cursor`.
    fn close_unit<'a>(&'a self, cursor: ScanCursor) -> BoxFuture<'a, ()>;
}

/// Returns `true` when `err` indicates a lost/unavailable copy that may be retried on another
/// in-sync copy before a unit's first page has been received.
#[must_use]
pub fn is_retryable_copy_error(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::ServiceUnavailable { .. }
            | QuorixError::NoLocalCopy { .. }
            | QuorixError::NoShardAvailable { .. }
            | QuorixError::UnavailableShards { .. }
            | QuorixError::Io { .. }
    )
}

/// RAII cleanup guard ensuring any unclosed remote cursors are closed when the stream drops
/// early (client disconnect, `LIMIT`, task abort).
struct StreamCleanupGuard {
    source: Arc<dyn RemoteUnitSource>,
    local_cursors: Vec<ScanCursor>,
    cancel: CancellationToken,
    finished: bool,
}

impl StreamCleanupGuard {
    fn new(source: Arc<dyn RemoteUnitSource>, cancel: CancellationToken) -> Self {
        Self {
            source,
            local_cursors: Vec::new(),
            cancel,
            finished: false,
        }
    }

    fn track(&mut self, cursor: ScanCursor) {
        if let Some(shared) = self.source.cursor_list() {
            shared.insert(cursor.clone());
        }
        self.local_cursors.push(cursor);
    }

    fn untrack(&mut self, cursor: &ScanCursor) {
        if let Some(shared) = self.source.cursor_list() {
            shared.remove(cursor);
        }
        self.local_cursors.retain(|c| c != cursor);
    }

    async fn close_all(&mut self) {
        let cursors = std::mem::take(&mut self.local_cursors);
        let shared = self.source.cursor_list();
        for cursor in cursors {
            if let Some(ref list) = shared {
                list.remove(&cursor);
            }
            self.source.close_unit(cursor).await;
        }
        self.finished = true;
    }
}

impl Drop for StreamCleanupGuard {
    fn drop(&mut self) {
        if self.finished || self.local_cursors.is_empty() {
            return;
        }
        self.cancel.cancel();
        let cursors = std::mem::take(&mut self.local_cursors);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let source = Arc::clone(&self.source);
            let shared = source.cursor_list();
            handle.spawn(async move {
                for cursor in cursors {
                    if let Some(ref list) = shared {
                        list.remove(&cursor);
                    }
                    source.close_unit(cursor).await;
                }
            });
        }
    }
}

/// Physical DataFusion [`ExecutionPlan`] scanning a table whose shard units are not all local.
pub struct RemoteScanExec {
    source: Arc<dyn RemoteUnitSource>,
    projected_schema: SchemaRef,
    pushed_query_dsl: Option<Vec<u8>>,
    multi_value_fields: BTreeSet<String>,
    source_fields: BTreeSet<String>,
    limit: Option<usize>,
    page_rows: usize,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for RemoteScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteScanExec")
            .field("table", &self.source.table_name())
            .field("unit_count", &self.source.units().len())
            .field("has_dls", &self.source.security().has_dls())
            .field("has_fls", &self.source.security().has_fls())
            .field("has_pushed_query", &self.pushed_query_dsl.is_some())
            .field("limit", &self.limit)
            .field("projected_schema", &self.projected_schema)
            .finish()
    }
}

impl RemoteScanExec {
    /// Creates a new [`RemoteScanExec`] over `source`.
    #[must_use]
    pub fn new(
        source: Arc<dyn RemoteUnitSource>,
        projected_schema: SchemaRef,
        pushed_query_dsl: Option<Vec<u8>>,
        multi_value_fields: BTreeSet<String>,
        source_fields: BTreeSet<String>,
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
            source,
            projected_schema,
            pushed_query_dsl,
            multi_value_fields,
            source_fields,
            limit,
            page_rows: DEFAULT_SCAN_PAGE_ROWS,
            properties,
        }
    }

    /// Overrides the rows requested per remote page (clamped to at least `1`).
    #[must_use]
    pub fn with_page_rows(mut self, page_rows: usize) -> Self {
        self.page_rows = page_rows.max(1);
        self
    }

    /// Returns a concise summary of unit placements for `EXPLAIN` output.
    #[must_use]
    pub fn explain_units(&self) -> Vec<String> {
        format_explain_units(self.source.units())
    }
}

/// Formats `units` as `["0@node-a", "1@local", ...]` for `EXPLAIN` output.
#[must_use]
pub fn format_explain_units(units: &[UnitSpec]) -> Vec<String> {
    units
        .iter()
        .map(|u| match &u.node {
            Some(node) => format!("{}@{}", u.shard, node.as_str()),
            None => format!("{}@local", u.shard),
        })
        .collect()
}

impl DisplayAs for RemoteScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "RemoteScanExec: table={}, units=[{}], pushed_query={}, limit={:?}",
                    self.source.table_name(),
                    self.explain_units().join(", "),
                    self.pushed_query_dsl.is_some(),
                    self.limit
                )
            }
        }
    }
}

impl ExecutionPlan for RemoteScanExec {
    fn name(&self) -> &str {
        "RemoteScanExec"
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
                "RemoteScanExec does not accept child execution plans".to_owned(),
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
        // Remote scans never expose metadata row counts to avoid leaking DLS/FLS state or
        // relying on stale cluster-wide stats.
        Ok(Arc::new(Statistics::new_unknown(&self.projected_schema)))
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let source = Arc::clone(&self.source);
        let schema = Arc::clone(&self.projected_schema);
        let columns: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        let query_dsl = self.pushed_query_dsl.clone();
        let multi_value_fields = self.multi_value_fields.clone();
        let source_fields = self.source_fields.clone();
        let limit = self.limit;
        let page_rows = self.page_rows;
        let cancel = source.cancel_token();
        let breaker = source.breaker();

        let mut builder = RecordBatchReceiverStreamBuilder::new(Arc::clone(&schema), 1);
        let tx = builder.tx();
        builder.spawn(async move {
            let result = drive_remote_scan(
                source,
                schema,
                columns,
                query_dsl,
                multi_value_fields,
                source_fields,
                limit,
                page_rows,
                cancel,
                breaker,
                &tx,
            )
            .await;
            if let Err(err) = result {
                let _ = tx.send(Err(err)).await;
            }
            Ok(())
        });
        Ok(builder.build())
    }
}

struct OpenedUnitState {
    unit: UnitSpec,
    cursor: Option<ScanCursor>,
    tried: Vec<NodeId>,
    done: bool,
    emitted_first_page: bool,
}

#[allow(clippy::too_many_arguments)]
async fn drive_remote_scan(
    source: Arc<dyn RemoteUnitSource>,
    schema: SchemaRef,
    columns: Vec<String>,
    query_dsl: Option<Vec<u8>>,
    multi_value_fields: BTreeSet<String>,
    source_fields: BTreeSet<String>,
    limit: Option<usize>,
    page_rows: usize,
    cancel: CancellationToken,
    breaker: Option<Arc<CircuitBreakerRegistry>>,
    tx: &tokio::sync::mpsc::Sender<DfResult<RecordBatch>>,
) -> DfResult<()> {
    if matches!(limit, Some(0)) || source.units().is_empty() {
        return Ok(());
    }
    let mut guard = StreamCleanupGuard::new(Arc::clone(&source), cancel.clone());
    let base_req = ScanOpenRequest {
        columns,
        query_dsl,
        multi_value_fields,
        source_fields,
        limit,
        page_rows,
        max_page_bytes: MAX_SCAN_PAGE_BYTES,
        include_first_page: false,
    };

    // Pre-open all units upfront so every shard unit pins its point in time before paging starts.
    let mut states: Vec<OpenedUnitState> = Vec::with_capacity(source.units().len());
    for unit in source.units() {
        if let Err(err) = cancel.check() {
            guard.close_all().await;
            return Err(quorix_to_df_err(err));
        }
        match source.open_unit(unit, &base_req, &[]).await {
            Ok(opened) => {
                let mut tried = Vec::new();
                if let Some(ref cursor) = opened.cursor {
                    if let Some(ref node) = cursor.node {
                        tried.push(node.clone());
                    }
                    if !opened.done {
                        guard.track(cursor.clone());
                    }
                } else if let Some(ref node) = unit.node {
                    tried.push(node.clone());
                }
                states.push(OpenedUnitState {
                    unit: unit.clone(),
                    cursor: opened.cursor,
                    tried,
                    done: opened.done,
                    emitted_first_page: false,
                });
            }
            Err(err) => {
                guard.close_all().await;
                return Err(quorix_to_df_err(err));
            }
        }
    }

    let mut remaining = limit;
    let mut total_reservation: Option<MemoryReservation> = None;

    for state in &mut states {
        if matches!(remaining, Some(0)) {
            break;
        }
        while !state.done {
            if let Err(err) = cancel.check() {
                guard.close_all().await;
                return Err(quorix_to_df_err(err));
            }
            let Some(cursor) = state.cursor.clone() else {
                state.done = true;
                break;
            };
            let page_res = source.next_page(&cursor, &cancel).await;
            let page = match page_res {
                Ok(page) => page,
                Err(err) => {
                    guard.untrack(&cursor);
                    source.close_unit(cursor).await;
                    state.cursor = None;
                    // Only retry on another in-sync copy before this unit's first page is received.
                    if state.emitted_first_page || !is_retryable_copy_error(&err) {
                        guard.close_all().await;
                        return Err(quorix_to_df_err(err));
                    }
                    let mut retry_req = base_req.clone();
                    retry_req.limit = remaining;
                    retry_req.include_first_page = false;
                    let reopened = match source
                        .open_unit(&state.unit, &retry_req, &state.tried)
                        .await
                    {
                        Ok(opened) => opened,
                        Err(open_err) => {
                            guard.close_all().await;
                            return Err(quorix_to_df_err(open_err));
                        }
                    };
                    if let Some(ref new_cursor) = reopened.cursor {
                        if let Some(ref node) = new_cursor.node {
                            state.tried.push(node.clone());
                        }
                        if !reopened.done {
                            guard.track(new_cursor.clone());
                        }
                    }
                    state.cursor = reopened.cursor;
                    state.done = reopened.done;
                    continue;
                }
            };

            state.emitted_first_page = true;
            if page.done {
                guard.untrack(&cursor);
                state.cursor = None;
                state.done = true;
            }

            // Reserve memory for the decoded page while delivering it downstream.
            let page_bytes = u64::try_from(page.bytes).unwrap_or(u64::MAX);
            let page_guard = if let Some(ref b) = breaker {
                match b.reserve(BreakerKind::Request, page_bytes) {
                    Ok(res) => Some(res),
                    Err(err) => {
                        guard.close_all().await;
                        return Err(quorix_to_df_err(err));
                    }
                }
            } else {
                None
            };

            for batch in page.batches {
                if matches!(remaining, Some(0)) {
                    break;
                }
                let aligned = match align_batch_to_schema(&batch, &schema) {
                    Ok(b) => b,
                    Err(err) => {
                        guard.close_all().await;
                        return Err(err);
                    }
                };
                if aligned.num_rows() == 0 {
                    continue;
                }
                let sliced = match remaining {
                    Some(rem) if aligned.num_rows() > rem => {
                        remaining = Some(0);
                        aligned.slice(0, rem)
                    }
                    Some(rem) => {
                        remaining = Some(rem.saturating_sub(aligned.num_rows()));
                        aligned
                    }
                    None => aligned,
                };
                if let Some(ref b) = breaker {
                    let mem = u64::try_from(sliced.get_array_memory_size()).unwrap_or(u64::MAX);
                    let reserve_res = match total_reservation.as_mut() {
                        Some(res) => res.grow(mem),
                        None => b.reserve(BreakerKind::Request, mem).map(|res| {
                            total_reservation = Some(res);
                        }),
                    };
                    if let Err(err) = reserve_res {
                        guard.close_all().await;
                        return Err(quorix_to_df_err(err));
                    }
                }
                if tx.send(Ok(sliced)).await.is_err() {
                    // Downstream stopped early (e.g., LIMIT or client disconnect).
                    guard.close_all().await;
                    return Ok(());
                }
            }
            drop(page_guard);
        }
    }

    guard.close_all().await;
    Ok(())
}

/// Converts a [`QuorixError`] into [`DataFusionError::External`] so callers can recover the
/// original status/error type via [`crate::ppl_exec::extract_quorix_error`].
#[must_use]
pub fn quorix_to_df_err(err: QuorixError) -> DataFusionError {
    DataFusionError::External(Box::new(err))
}

/// Aligns `batch` to `target` schema, inserting typed null arrays for missing columns and
/// dropping unexpected columns so remote replies fail closed.
pub fn align_batch_to_schema(batch: &RecordBatch, target: &SchemaRef) -> DfResult<RecordBatch> {
    if batch.schema().fields().len() == target.fields().len()
        && batch
            .schema()
            .fields()
            .iter()
            .zip(target.fields().iter())
            .all(|(a, b)| a.name() == b.name() && types_match(a.data_type(), b.data_type()))
    {
        return RecordBatch::try_new(Arc::clone(target), batch.columns().to_vec()).map_err(|e| {
            DataFusionError::ArrowError(Box::new(e), Some("schema alignment failed".to_owned()))
        });
    }
    let rows = batch.num_rows();
    let mut columns = Vec::with_capacity(target.fields().len());
    for field in target.fields() {
        match batch.schema().index_of(field.name()) {
            Ok(idx) => {
                let col = batch.column(idx);
                if !types_match(col.data_type(), field.data_type()) {
                    return Err(DataFusionError::Execution(format!(
                        "remote scan column [{}] type mismatch: got {:?}, expected {:?}",
                        field.name(),
                        col.data_type(),
                        field.data_type()
                    )));
                }
                columns.push(Arc::clone(col));
            }
            Err(_) => {
                columns.push(new_null_array(field.data_type(), rows));
            }
        }
    }
    RecordBatch::try_new(Arc::clone(target), columns).map_err(|e| {
        DataFusionError::ArrowError(Box::new(e), Some("schema alignment failed".to_owned()))
    })
}

fn types_match(a: &DataType, b: &DataType) -> bool {
    a == b
}

/// Encodes a single Arrow [`RecordBatch`] (or empty schema message) as an Arrow IPC stream.
pub fn encode_ipc_page(schema: &Schema, batch: Option<&RecordBatch>) -> QuorixResult<Vec<u8>> {
    let mut writer =
        StreamWriter::try_new(Vec::new(), schema).map_err(|e| QuorixError::Internal {
            reason: format!("failed to start Arrow IPC stream: {e}"),
            caused_by: None,
        })?;
    if let Some(batch) = batch {
        writer.write(batch).map_err(|e| QuorixError::Internal {
            reason: format!("failed to write Arrow IPC batch: {e}"),
            caused_by: None,
        })?;
    }
    writer.into_inner().map_err(|e| QuorixError::Internal {
        reason: format!("failed to finish Arrow IPC stream: {e}"),
        caused_by: None,
    })
}

/// Decodes an Arrow IPC stream page into its schema and record batches.
pub fn decode_ipc_page(bytes: &[u8]) -> QuorixResult<(SchemaRef, Vec<RecordBatch>)> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None).map_err(|e| {
        QuorixError::IllegalArgument {
            reason: format!("invalid Arrow IPC scan page: {e}"),
        }
    })?;
    let schema = reader.schema();
    let mut batches = Vec::new();
    for item in reader {
        let batch = item.map_err(|e| QuorixError::IllegalArgument {
            reason: format!("corrupt Arrow IPC batch: {e}"),
        })?;
        batches.push(batch);
    }
    Ok((schema, batches))
}

/// Encodes a subset of [`quorix_query::Query`] (the forms emitted by
/// [`crate::scan::translate_expr_to_query`]) as OpenSearch Query DSL JSON bytes.
///
/// Returns `None` if the query contains a form without a direct DSL encoding in this helper.
#[must_use]
pub fn query_to_dsl_json(query: &Query) -> Option<Vec<u8>> {
    let value = query_to_value(query)?;
    serde_json::to_vec(&value).ok()
}

/// Combines an optional raw Query DSL JSON object with an optional pushed-down [`Query`].
#[must_use]
pub fn combine_query_dsl(base_dsl: Option<&[u8]>, pushed: Option<&Query>) -> Option<Vec<u8>> {
    let pushed_val = pushed.and_then(query_to_value);
    match (base_dsl, pushed_val) {
        (None, None) => None,
        (Some(base), None) => Some(base.to_vec()),
        (None, Some(p)) => serde_json::to_vec(&p).ok(),
        (Some(base), Some(p)) => {
            let Ok(base_val) = serde_json::from_slice::<Value>(base) else {
                return Some(base.to_vec());
            };
            let combined = json!({
                "bool": {
                    "must": [base_val],
                    "filter": [p],
                }
            });
            serde_json::to_vec(&combined).ok()
        }
    }
}

fn query_to_value(query: &Query) -> Option<Value> {
    match query {
        Query::Term(term) => {
            let mut field = Map::new();
            field.insert(term.field.clone(), term_value_to_json(&term.value)?);
            Some(json!({ "term": field }))
        }
        Query::Terms(terms) => {
            let mut vals = Vec::with_capacity(terms.values.len());
            for v in &terms.values {
                vals.push(term_value_to_json(v)?);
            }
            let mut field = Map::new();
            field.insert(terms.field.clone(), Value::Array(vals));
            Some(json!({ "terms": field }))
        }
        Query::Range(range) => {
            let mut spec = Map::new();
            let mut has_date = false;
            match &range.lower {
                RangeBound::Unbounded => {}
                RangeBound::Included(v) => {
                    has_date |= matches!(v, RangeValue::DateMillis(_));
                    spec.insert("gte".to_owned(), range_value_to_json(v)?);
                }
                RangeBound::Excluded(v) => {
                    has_date |= matches!(v, RangeValue::DateMillis(_));
                    spec.insert("gt".to_owned(), range_value_to_json(v)?);
                }
            }
            match &range.upper {
                RangeBound::Unbounded => {}
                RangeBound::Included(v) => {
                    has_date |= matches!(v, RangeValue::DateMillis(_));
                    spec.insert("lte".to_owned(), range_value_to_json(v)?);
                }
                RangeBound::Excluded(v) => {
                    has_date |= matches!(v, RangeValue::DateMillis(_));
                    spec.insert("lt".to_owned(), range_value_to_json(v)?);
                }
            }
            if has_date {
                spec.insert(
                    "format".to_owned(),
                    Value::String("epoch_millis".to_owned()),
                );
            }
            let mut field = Map::new();
            field.insert(range.field.clone(), Value::Object(spec));
            Some(json!({ "range": field }))
        }
        Query::Bool(b) => bool_query_to_value(b),
        Query::MatchAll(_) => Some(json!({ "match_all": {} })),
        _ => None,
    }
}

fn bool_query_to_value(b: &BoolQuery) -> Option<Value> {
    let mut obj = Map::new();
    let push_clauses = |obj: &mut Map<String, Value>, key: &str, list: &[Query]| -> Option<()> {
        if list.is_empty() {
            return Some(());
        }
        let mut out = Vec::with_capacity(list.len());
        for q in list {
            out.push(query_to_value(q)?);
        }
        obj.insert(key.to_owned(), Value::Array(out));
        Some(())
    };
    push_clauses(&mut obj, "must", &b.must)?;
    push_clauses(&mut obj, "filter", &b.filter)?;
    push_clauses(&mut obj, "should", &b.should)?;
    push_clauses(&mut obj, "must_not", &b.must_not)?;
    Some(json!({ "bool": obj }))
}

fn term_value_to_json(v: &TermValue) -> Option<Value> {
    match v {
        TermValue::String(s) => Some(Value::String(s.clone())),
        TermValue::Int(i) => Some(json!(*i)),
        TermValue::Uint(u) => Some(json!(*u)),
        TermValue::Float(f) => Number::from_f64(*f).map(Value::Number),
        TermValue::Bool(b) => Some(Value::Bool(*b)),
    }
}

fn range_value_to_json(v: &RangeValue) -> Option<Value> {
    match v {
        RangeValue::Int(i) => Some(json!(*i)),
        RangeValue::Uint(u) => Some(json!(*u)),
        RangeValue::Float(f) => Number::from_f64(*f).map(Value::Number),
        RangeValue::DateMillis(ms) => Some(json!(*ms)),
        RangeValue::Keyword(s) => Some(Value::String(s.clone())),
    }
}

/// Collects every table name or wildcard pattern referenced by a SQL [`LogicalPlan`].
#[must_use]
pub fn collect_sql_tables(plan: &LogicalPlan) -> Vec<String> {
    let mut out = BTreeSet::new();
    visit_sql_tables(plan, &mut out);
    out.into_iter().collect()
}

fn visit_sql_tables(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    match plan {
        LogicalPlan::Scan { index_pattern, .. } => {
            out.insert(index_pattern.clone());
        }
        LogicalPlan::SubqueryScan { input, .. }
        | LogicalPlan::NestedUnnest { input, .. }
        | LogicalPlan::Aggregate { input, .. }
        | LogicalPlan::Project { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. }
        | LogicalPlan::Explain(input) => visit_sql_tables(input, out),
        LogicalPlan::Filter { input, predicate } => {
            visit_sql_tables(input, out);
            visit_sql_expr_tables(predicate, out);
        }
        LogicalPlan::Join {
            left, right, on, ..
        } => {
            visit_sql_tables(left, out);
            visit_sql_tables(right, out);
            if let Some(expr) = on {
                visit_sql_expr_tables(expr, out);
            }
        }
        LogicalPlan::Union { left, right, .. } => {
            visit_sql_tables(left, out);
            visit_sql_tables(right, out);
        }
        LogicalPlan::DescribeTables {
            pattern: Some(pat), ..
        } => {
            out.insert(pat.clone());
        }
        LogicalPlan::ShowTables { .. }
        | LogicalPlan::DescribeTables { pattern: None }
        | LogicalPlan::EmptyRelation => {}
    }
}

fn visit_sql_expr_tables(expr: &IrExpr, out: &mut BTreeSet<String>) {
    match expr {
        IrExpr::InSubquery { expr, plan, .. } => {
            visit_sql_expr_tables(expr, out);
            visit_sql_tables(plan, out);
        }
        IrExpr::Exists { plan, .. } | IrExpr::Subquery(plan) => visit_sql_tables(plan, out),
        IrExpr::UnaryOp { expr, .. } | IrExpr::IsNull { expr, .. } | IrExpr::Cast { expr, .. } => {
            visit_sql_expr_tables(expr, out)
        }
        IrExpr::BinaryOp { left, right, .. } => {
            visit_sql_expr_tables(left, out);
            visit_sql_expr_tables(right, out);
        }
        IrExpr::InList { expr, list, .. } => {
            visit_sql_expr_tables(expr, out);
            for item in list {
                visit_sql_expr_tables(item, out);
            }
        }
        IrExpr::Between {
            expr, low, high, ..
        } => {
            visit_sql_expr_tables(expr, out);
            visit_sql_expr_tables(low, out);
            visit_sql_expr_tables(high, out);
        }
        IrExpr::Like { expr, pattern, .. } => {
            visit_sql_expr_tables(expr, out);
            visit_sql_expr_tables(pattern, out);
        }
        IrExpr::Case {
            operand,
            when_then,
            else_expr,
            ..
        } => {
            if let Some(op) = operand {
                visit_sql_expr_tables(op, out);
            }
            for (w, t) in when_then {
                visit_sql_expr_tables(w, out);
                visit_sql_expr_tables(t, out);
            }
            if let Some(e) = else_expr {
                visit_sql_expr_tables(e, out);
            }
        }
        IrExpr::FunctionCall { args, .. } | IrExpr::Aggregate { args, .. } => {
            for arg in args {
                visit_sql_expr_tables(arg, out);
            }
        }
        IrExpr::Array(items) => {
            for item in items {
                visit_sql_expr_tables(item, out);
            }
        }
        IrExpr::Score { boost_expr } => {
            if let Some(e) = boost_expr {
                visit_sql_expr_tables(e, out);
            }
        }
        IrExpr::Literal(_)
        | IrExpr::Column { .. }
        | IrExpr::FullText { .. }
        | IrExpr::Nested { .. }
        | IrExpr::Wildcard
        | IrExpr::QualifiedWildcard(_) => {}
    }
}

/// Collects every table name or wildcard pattern referenced by a PPL [`PplLogicalPlan`].
#[must_use]
pub fn collect_ppl_tables(plan: &PplLogicalPlan) -> Vec<String> {
    let mut out = BTreeSet::new();
    visit_ppl_tables(plan, &mut out);
    out.into_iter().collect()
}

fn visit_ppl_tables(plan: &PplLogicalPlan, out: &mut BTreeSet<String>) {
    match plan {
        PplLogicalPlan::Scan { index_pattern, .. } | PplLogicalPlan::Describe { index_pattern } => {
            out.insert(index_pattern.clone());
        }
        PplLogicalPlan::Lookup { input, table, .. } => {
            visit_ppl_tables(input, out);
            out.insert(table.clone());
        }
        PplLogicalPlan::Join {
            left, right, on, ..
        } => {
            visit_ppl_tables(left, out);
            visit_ppl_tables(right, out);
            if let Some(expr) = on {
                visit_ppl_expr_tables(expr, out);
            }
        }
        PplLogicalPlan::Append { left, right } => {
            visit_ppl_tables(left, out);
            visit_ppl_tables(right, out);
        }
        PplLogicalPlan::Filter {
            input, predicate, ..
        } => {
            visit_ppl_tables(input, out);
            visit_ppl_expr_tables(predicate, out);
        }
        PplLogicalPlan::Project { input, .. }
        | PplLogicalPlan::Rename { input, .. }
        | PplLogicalPlan::Eval { input, .. }
        | PplLogicalPlan::Stats { input, .. }
        | PplLogicalPlan::EventStats { input, .. }
        | PplLogicalPlan::StreamStats { input, .. }
        | PplLogicalPlan::Sort { input, .. }
        | PplLogicalPlan::Head { input, .. }
        | PplLogicalPlan::Top { input, .. }
        | PplLogicalPlan::Rare { input, .. }
        | PplLogicalPlan::Dedup { input, .. }
        | PplLogicalPlan::FillNull { input, .. }
        | PplLogicalPlan::Parse { input, .. }
        | PplLogicalPlan::Grok { input, .. }
        | PplLogicalPlan::Rex { input, .. }
        | PplLogicalPlan::Patterns { input, .. }
        | PplLogicalPlan::Spath { input, .. }
        | PplLogicalPlan::MvExpand { input, .. } => visit_ppl_tables(input, out),
        PplLogicalPlan::Explain { plan } => visit_ppl_tables(plan, out),
    }
}

fn visit_ppl_expr_tables(expr: &PplIrExpr, out: &mut BTreeSet<String>) {
    match expr {
        PplIrExpr::InSubsearch {
            expr, subsearch, ..
        } => {
            visit_ppl_expr_tables(expr, out);
            visit_ppl_tables(subsearch, out);
        }
        PplIrExpr::Subsearch { plan, .. } => visit_ppl_tables(plan, out),
        PplIrExpr::Unary { expr, .. }
        | PplIrExpr::IsNull { expr, .. }
        | PplIrExpr::Span { interval: expr, .. } => visit_ppl_expr_tables(expr, out),
        PplIrExpr::Binary { left, right, .. } => {
            visit_ppl_expr_tables(left, out);
            visit_ppl_expr_tables(right, out);
        }
        PplIrExpr::Call { args, .. } | PplIrExpr::Array { elements: args, .. } => {
            for arg in args {
                visit_ppl_expr_tables(arg, out);
            }
        }
        PplIrExpr::InList { expr, values, .. } => {
            visit_ppl_expr_tables(expr, out);
            for v in values {
                visit_ppl_expr_tables(v, out);
            }
        }
        PplIrExpr::Literal(_) | PplIrExpr::Field { .. } => {}
    }
}

/// Annotates `EXPLAIN` JSON scan nodes (`TableScanOperator`, `OpenSearchIndexScan`) with
/// remote unit placements from `sources`.
pub fn annotate_explain_sources(
    explain: &mut Value,
    sources: &BTreeMap<String, TableExplainSource>,
) {
    if let Some(root) = explain.get_mut("root") {
        annotate_node(root, sources);
    }
}

fn annotate_node(node: &mut Value, sources: &BTreeMap<String, TableExplainSource>) {
    if let Some(obj) = node.as_object_mut() {
        let table = obj
            .get("description")
            .and_then(|d| d.get("table"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(table) = table
            && let Some(src) = sources.get(&table)
            && src.remote
        {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("TableScanOperator");
            if matches!(name, "TableScanOperator" | "OpenSearchIndexScan") {
                obj.insert(
                    "name".to_owned(),
                    Value::String("RemoteIndexScan".to_owned()),
                );
            }
            if let Some(desc) = obj.get_mut("description").and_then(Value::as_object_mut) {
                desc.insert("remote".to_owned(), Value::Bool(true));
                desc.insert("units".to_owned(), json!(src.units));
            }
        }
        if let Some(children) = obj.get_mut("children").and_then(Value::as_array_mut) {
            for child in children {
                annotate_node(child, sources);
            }
        }
    }
}

/// Helper for building Arrow batches from a slice of `(doc_id, score)` rows, reusing the
/// local scan's exact column conversion logic.
pub use crate::scan::build_record_batch_from_docs;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use quorix_common::{BreakerLimits, Principal, Tenant};

    use super::*;
    use crate::ppl::parse_and_lower_ppl;
    use crate::sql::parse_and_lower;

    fn test_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn make_batch(ids: &[i64], names: &[&str]) -> RecordBatch {
        RecordBatch::try_new(
            test_schema(),
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(StringArray::from(names.to_vec())),
            ],
        )
        .expect("batch")
    }

    fn node(name: &str) -> NodeId {
        NodeId::new(name).expect("node")
    }

    struct FakeUnitSource {
        name: String,
        schema: SchemaRef,
        sec: SecurityContext,
        mv: BTreeSet<String>,
        units: Vec<UnitSpec>,
        pages_by_unit: BTreeMap<u32, Vec<RecordBatch>>,
        fail_first_page_once: Mutex<BTreeSet<u32>>,
        fail_after_first_page: BTreeSet<u32>,
        closed: Arc<AtomicUsize>,
        opens: Arc<AtomicUsize>,
        page_counter: Arc<Mutex<BTreeMap<String, usize>>>,
        cursor_list: Arc<OpenCursorList>,
        cancel: CancellationToken,
        breaker: Option<Arc<CircuitBreakerRegistry>>,
    }

    impl RemoteUnitSource for FakeUnitSource {
        fn table_name(&self) -> &str {
            &self.name
        }

        fn schema(&self) -> SchemaRef {
            Arc::clone(&self.schema)
        }

        fn security(&self) -> &SecurityContext {
            &self.sec
        }

        fn multi_value_fields(&self) -> &BTreeSet<String> {
            &self.mv
        }

        fn units(&self) -> &[UnitSpec] {
            &self.units
        }

        fn cancel_token(&self) -> CancellationToken {
            self.cancel.clone()
        }

        fn breaker(&self) -> Option<Arc<CircuitBreakerRegistry>> {
            self.breaker.clone()
        }

        fn cursor_list(&self) -> Option<Arc<OpenCursorList>> {
            Some(Arc::clone(&self.cursor_list))
        }

        fn open_unit<'a>(
            &'a self,
            unit: &'a UnitSpec,
            _req: &'a ScanOpenRequest,
            excluded: &'a [NodeId],
        ) -> BoxFuture<'a, QuorixResult<OpenedUnit>> {
            let candidate = unit.in_sync.iter().find(|n| !excluded.contains(n)).cloned();
            let seq = self.opens.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move {
                let Some(chosen) = candidate else {
                    return Err(QuorixError::NoShardAvailable {
                        reason: format!("no copy for shard {}", unit.shard),
                    });
                };
                Ok(OpenedUnit {
                    cursor: Some(ScanCursor {
                        index: unit.index.clone(),
                        shard: unit.shard,
                        node: Some(chosen),
                        context_id: format!("{}-{seq}", unit.shard),
                    }),
                    batches: Vec::new(),
                    bytes: 0,
                    done: false,
                })
            })
        }

        fn next_page<'a>(
            &'a self,
            cursor: &'a ScanCursor,
            _cancel: &'a CancellationToken,
        ) -> BoxFuture<'a, QuorixResult<ScanPage>> {
            let page_idx = {
                let mut parts = cursor.context_id.split(':');
                let _ = parts.next();
                parts
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0)
            };
            let fail_once = self
                .fail_first_page_once
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&cursor.shard);
            let fail_mid = self.fail_after_first_page.contains(&cursor.shard);
            let page_counter = Arc::clone(&self.page_counter);
            let batches = self
                .pages_by_unit
                .get(&cursor.shard)
                .cloned()
                .unwrap_or_default();
            let schema = Arc::clone(&self.schema);
            Box::pin(async move {
                if fail_once {
                    return Err(QuorixError::ServiceUnavailable {
                        reason: "copy dropped before first page".to_owned(),
                    });
                }
                let idx = {
                    let mut map = page_counter
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let entry = map.entry(cursor.context_id.clone()).or_insert(page_idx);
                    let cur = *entry;
                    *entry += 1;
                    cur
                };
                if fail_mid && idx >= 1 {
                    return Err(QuorixError::ServiceUnavailable {
                        reason: "copy lost mid-stream".to_owned(),
                    });
                }
                let Some(batch) = batches.get(idx) else {
                    let raw = encode_ipc_page(&schema, None)?;
                    let bytes = raw.len();
                    return Ok(ScanPage {
                        batches: Vec::new(),
                        bytes,
                        done: true,
                    });
                };
                let raw = encode_ipc_page(&schema, Some(batch))?;
                let bytes = raw.len();
                let (_, decoded) = decode_ipc_page(&raw)?;
                Ok(ScanPage {
                    batches: decoded,
                    bytes,
                    done: idx + 1 >= batches.len(),
                })
            })
        }

        fn close_unit<'a>(&'a self, _cursor: ScanCursor) -> BoxFuture<'a, ()> {
            self.closed.fetch_add(1, Ordering::Relaxed);
            Box::pin(async {})
        }
    }

    fn base_source(pages: BTreeMap<u32, Vec<RecordBatch>>) -> Arc<FakeUnitSource> {
        let units = pages
            .keys()
            .map(|&shard| UnitSpec {
                index: "logs".to_owned(),
                shard,
                split: true,
                node: Some(node("n1")),
                in_sync: vec![node("n1"), node("n2")],
            })
            .collect();
        Arc::new(FakeUnitSource {
            name: "logs".to_owned(),
            schema: test_schema(),
            sec: SecurityContext::new(Principal::new("alice"), Tenant::Global, 1),
            mv: BTreeSet::new(),
            units,
            pages_by_unit: pages,
            fail_first_page_once: Mutex::new(BTreeSet::new()),
            fail_after_first_page: BTreeSet::new(),
            closed: Arc::new(AtomicUsize::new(0)),
            opens: Arc::new(AtomicUsize::new(0)),
            page_counter: Arc::new(Mutex::new(BTreeMap::new())),
            cursor_list: Arc::new(OpenCursorList::new()),
            cancel: CancellationToken::new(),
            breaker: None,
        })
    }

    #[tokio::test]
    async fn ipc_round_trip_and_multi_page_scan_match_expected_rows() {
        let mut pages = BTreeMap::new();
        pages.insert(
            0,
            vec![make_batch(&[1, 2], &["a", "b"]), make_batch(&[3], &["c"])],
        );
        pages.insert(1, vec![make_batch(&[4, 5], &["d", "e"])]);
        let src = base_source(pages);
        let exec = Arc::new(RemoteScanExec::new(
            src.clone(),
            test_schema(),
            None,
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        ));
        let ctx = datafusion::prelude::SessionContext::new().task_ctx();
        let out = datafusion::physical_plan::collect(exec, ctx)
            .await
            .expect("collect");
        let ids: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("i64")
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(ids, vec![1, 2, 3, 4, 5]);
        assert!(src.cursor_list.is_empty());
    }

    #[tokio::test]
    async fn retries_before_first_page_and_fails_after_first_page() {
        let mut pages = BTreeMap::new();
        pages.insert(0, vec![make_batch(&[10, 11], &["x", "y"])]);
        let src = base_source(pages.clone());
        src.fail_first_page_once.lock().unwrap().insert(0);
        let exec = Arc::new(RemoteScanExec::new(
            src.clone(),
            test_schema(),
            None,
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        ));
        let out = datafusion::physical_plan::collect(
            exec,
            datafusion::prelude::SessionContext::new().task_ctx(),
        )
        .await
        .expect("retry before first page succeeds");
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        assert_eq!(src.opens.load(Ordering::Relaxed), 2);
        assert_eq!(src.closed.load(Ordering::Relaxed), 1);

        pages.insert(0, vec![make_batch(&[1], &["a"]), make_batch(&[2], &["b"])]);
        let failing = Arc::new(FakeUnitSource {
            fail_after_first_page: BTreeSet::from([0]),
            ..Arc::try_unwrap(base_source(pages)).ok().expect("unique")
        });
        let exec = Arc::new(RemoteScanExec::new(
            failing.clone(),
            test_schema(),
            None,
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        ));
        let err = datafusion::physical_plan::collect(
            exec,
            datafusion::prelude::SessionContext::new().task_ctx(),
        )
        .await
        .expect_err("mid-stream loss must fail");
        assert!(err.to_string().contains("copy lost mid-stream"));
        assert!(failing.cursor_list.is_empty());
    }

    #[tokio::test]
    async fn breaker_trip_and_cancellation_close_all_cursors() {
        let mut pages = BTreeMap::new();
        pages.insert(0, vec![make_batch(&[1, 2], &["a", "b"])]);
        pages.insert(1, vec![make_batch(&[3, 4], &["c", "d"])]);
        let tiny = Arc::new(CircuitBreakerRegistry::from_limits(BreakerLimits {
            parent: 16,
            request: 16,
            in_flight_requests: 16,
            fielddata: 16,
            knn: 16,
            script: 16,
        }));
        let src = Arc::new(FakeUnitSource {
            breaker: Some(tiny),
            ..Arc::try_unwrap(base_source(pages.clone()))
                .ok()
                .expect("unique")
        });
        let exec = Arc::new(RemoteScanExec::new(
            src.clone(),
            test_schema(),
            None,
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        ));
        let err = datafusion::physical_plan::collect(
            exec,
            datafusion::prelude::SessionContext::new().task_ctx(),
        )
        .await
        .expect_err("breaker should trip");
        assert!(matches!(
            crate::ppl_exec::extract_quorix_error(&err),
            Some(QuorixError::CircuitBreaking { .. })
        ));
        assert!(src.cursor_list.is_empty());

        let cancelled = base_source(pages);
        cancelled.cancel.cancel();
        let exec = Arc::new(RemoteScanExec::new(
            cancelled.clone(),
            test_schema(),
            None,
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        ));
        let err = datafusion::physical_plan::collect(
            exec,
            datafusion::prelude::SessionContext::new().task_ctx(),
        )
        .await
        .expect_err("cancel should abort");
        assert!(matches!(
            crate::ppl_exec::extract_quorix_error(&err),
            Some(QuorixError::TaskCancelled { .. })
        ));
        assert!(cancelled.cursor_list.is_empty());
    }

    #[test]
    fn collects_tables_and_annotates_explain() {
        let sql_plan =
            parse_and_lower("SELECT a.id FROM idx_a a JOIN idx_b b ON a.id = b.id").expect("sql");
        assert_eq!(collect_sql_tables(&sql_plan), vec!["idx_a", "idx_b"]);

        let ppl_plan = parse_and_lower_ppl("source=idx_a | join idx_b | fields id").expect("ppl");
        assert_eq!(collect_ppl_tables(&ppl_plan), vec!["idx_a", "idx_b"]);

        let mut explained = crate::api::explain_sql_plan(&sql_plan, None);
        let sources = BTreeMap::from([(
            "idx_b".to_owned(),
            TableExplainSource {
                remote: true,
                units: vec!["0@n2".to_owned()],
            },
        )]);
        annotate_explain_sources(&mut explained, &sources);
        let text = explained.to_string();
        assert!(text.contains("RemoteIndexScan"));
        assert!(text.contains("0@n2"));
    }

    #[test]
    fn query_dsl_round_trips_date_millis_and_terms() {
        let q = Query::Range(quorix_query::RangeQuery {
            relation: quorix_query::RangeRelation::Intersects,
            field: "ts".to_owned(),
            lower: RangeBound::Included(RangeValue::DateMillis(1_700_000_000_000)),
            upper: RangeBound::Unbounded,
            boost: 1.0,
        });
        let bytes = query_to_dsl_json(&q).expect("dsl");
        let parsed = quorix_query::parse_query_dsl_bytes(&bytes).expect("parse");
        assert_eq!(parsed, q);
    }
}
