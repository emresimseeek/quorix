//! Cluster execution and internal step endpoint for SQL and PPL scans.
//!
//! Coordinates per-unit reads across nodes using the `x-quorix-sql-step` internal header over
//! `ClusterService::node_http`:
//! - `schema`: returns the FLS-scoped Arrow schema (IPC header-only stream) for an index unit.
//! - `open`: pins a unit's point-in-time segments (with `may_search` and `limit_scope` DLS/FLS
//!   enforcement), stores the lazy scan cursor in `engine.sql_scan_steps`, and optionally returns
//!   the first Arrow IPC page inline.
//! - `page`: emits the next Arrow IPC page (bounded by `MAX_SCAN_PAGE_BYTES` and the node's
//!   `CircuitBreakerRegistry`) and auto-closes the context when exhausted.
//! - `close`: releases an open unit scan context immediately.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hyper::body::Bytes;
use hyper::header::CONTENT_TYPE;
use hyper::{HeaderMap, Response, StatusCode};
use quorix_common::metadata::{FieldMapping, IndexMetadata};
use quorix_common::{
    BoxFuture, BreakerKind, CancellationToken, ClusterState, MemoryReservation, NodeId, PoolKind,
    QuorixError, QuorixResult, SecurityContext,
};
use quorix_index::ResolvedTarget;
use quorix_plugins::quorix_sql_ppl::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use quorix_plugins::quorix_sql_ppl::arrow::record_batch::RecordBatch;
use quorix_plugins::quorix_sql_ppl::{
    DEFAULT_SCAN_PAGE_ROWS, INDEX_COLUMN_NAME, MAX_SCAN_PAGE_BYTES, OpenCursorList, OpenedUnit,
    RemoteUnitSource, ScanCursor, ScanOpenRequest, ScanPage, TableExplainSource, UnitSpec,
    align_batch_to_schema_with_index, build_record_batch_from_docs,
    collect_matching_docs_on_segment, decode_ipc_page, discover_merged_schema, discover_schema,
    encode_ipc_page, field_order, field_type_to_arrow, is_retryable_copy_error,
    keyword_dictionary_type,
};
use quorix_query::{AnalyzerRegistry, Query};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cluster_service::{NODE_CALL_HEADER, NodeHttpRequest};
use crate::engine::{SearchScope, SingleNodeEngine};
use crate::node_fanout::forwarded_headers;
use crate::remote_search::{ContextOwner, PEER_HEADER, STEP_HEADER, UNITS_HEADER};
use crate::server::{FullBytesBody, HttpRequestContext};

/// Internal header selecting a SQL/PPL remote scan step (`schema`, `open`, `page`, `close`).
/// Stripped from all external requests in both `server.rs` and cluster forwarding.
pub const SQL_STEP_HEADER: &str = "x-quorix-sql-step";
/// Response header carrying the opaque point-in-time scan context id.
const CONTEXT_HEADER: &str = "x-quorix-sql-context";
/// Response header set to `"1"` when a unit scan reached EOF and auto-closed.
const DONE_HEADER: &str = "x-quorix-sql-done";
/// Content type for Arrow IPC streaming pages.
const ARROW_STREAM_CT: &str = "application/vnd.apache.arrow.stream";
/// Default timeout for a SQL or PPL statement across nodes.
pub(crate) const DEFAULT_SQL_TIMEOUT: Duration = Duration::from_secs(60);
/// Timeout for each individual step call.
const STEP_CALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Virtual relevance score column name (must match `quorix_sql_ppl::SCORE_COLUMN_NAME`).
const SCORE_COLUMN_NAME: &str = "_score";

/// Kind of internal remote scan step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SqlStepKind {
    Schema,
    Open,
    Page,
    Close,
}

impl SqlStepKind {
    pub(crate) fn from_headers(headers: &HeaderMap) -> Option<Self> {
        let raw = headers.get(SQL_STEP_HEADER)?.to_str().ok()?;
        match raw {
            "schema" => Some(Self::Schema),
            "open" => Some(Self::Open),
            "page" => Some(Self::Page),
            "close" => Some(Self::Close),
            _ => None,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Schema => "schema",
            Self::Open => "open",
            Self::Page => "page",
            Self::Close => "close",
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct SchemaStepBody {
    index: String,
    shard: u32,
    split: bool,
    #[serde(default)]
    multi_value_fields: BTreeSet<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenStepBody {
    index: String,
    shard: u32,
    split: bool,
    columns: Vec<String>,
    #[serde(default)]
    query_dsl: Option<Vec<u8>>,
    #[serde(default)]
    multi_value_fields: BTreeSet<String>,
    #[serde(default)]
    source_fields: BTreeSet<String>,
    #[serde(default)]
    doc_value_fields: BTreeSet<String>,
    #[serde(default)]
    limit: Option<usize>,
    page_rows: usize,
    max_page_bytes: usize,
    #[serde(default)]
    include_first_page: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct PageStepBody {
    context_id: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct CloseStepBody {
    context_id: String,
}

/// Shared handle held inside `engine.sql_scan_steps` for an open remote unit PIT scan.
#[derive(Clone)]
pub(crate) struct SqlScanContext {
    state: Arc<Mutex<SqlScanState>>,
}

struct SqlScanState {
    index_name: String,
    scope: Arc<SearchScope>,
    sec: SecurityContext,
    scan_schema: SchemaRef,
    projected_schema: SchemaRef,
    multi_value_fields: BTreeSet<String>,
    source_fields: BTreeSet<String>,
    pushed_query: Option<Query>,
    analyzers: Arc<AnalyzerRegistry>,
    remaining: Option<usize>,
    page_rows: usize,
    max_page_bytes: usize,
    seg_idx: usize,
    next_doc: u32,
    seg_hits: Vec<(u32, f32)>,
    seg_hit_pos: usize,
    pending_seg: Option<usize>,
    pending_docs: Vec<(u32, f32)>,
    hits_reservation: Option<MemoryReservation>,
}

/// `(segment_index, [(doc_id, score)])` chunk returned by a lazy scan cursor.
type SegmentDocs = (usize, Vec<(u32, f32)>);

impl SqlScanState {
    fn new(
        index_name: String,
        scope: Arc<SearchScope>,
        sec: SecurityContext,
        projected_schema: SchemaRef,
        req: &ScanOpenRequest,
        pushed_query: Option<Query>,
        analyzers: Arc<AnalyzerRegistry>,
    ) -> Self {
        let scan_schema = if projected_schema.index_of(INDEX_COLUMN_NAME).is_ok() {
            let fields: Vec<Field> = projected_schema
                .fields()
                .iter()
                .filter(|f| f.name() != INDEX_COLUMN_NAME)
                .map(|f| f.as_ref().clone())
                .collect();
            Arc::new(Schema::new(fields))
        } else {
            Arc::clone(&projected_schema)
        };
        Self {
            index_name,
            scope,
            sec,
            scan_schema,
            projected_schema,
            multi_value_fields: req.multi_value_fields.clone(),
            source_fields: req.source_fields.clone(),
            pushed_query,
            analyzers,
            remaining: req.limit,
            page_rows: req.page_rows.clamp(1, DEFAULT_SCAN_PAGE_ROWS * 4),
            max_page_bytes: req.max_page_bytes.clamp(1024, MAX_SCAN_PAGE_BYTES),
            seg_idx: 0,
            next_doc: 0,
            seg_hits: Vec::new(),
            seg_hit_pos: 0,
            pending_seg: None,
            pending_docs: Vec::new(),
            hits_reservation: None,
        }
    }

    fn build_batch(
        &self,
        seg: &dyn quorix_index::SegmentReader,
        docs: &[(u32, f32)],
    ) -> QuorixResult<RecordBatch> {
        let raw = build_record_batch_from_docs(
            seg,
            &self.sec,
            &self.scan_schema,
            &self.multi_value_fields,
            &self.source_fields,
            docs,
        )
        .map_err(|e| QuorixError::IllegalArgument {
            reason: e.to_string(),
        })?;
        if self.scan_schema.fields().len() == self.projected_schema.fields().len() {
            return Ok(raw);
        }
        align_batch_to_schema_with_index(&raw, &self.projected_schema, Some(&self.index_name))
            .map_err(|e| QuorixError::IllegalArgument {
                reason: e.to_string(),
            })
    }

    fn is_exhausted(&self) -> bool {
        matches!(self.remaining, Some(0))
            || (self.pending_docs.is_empty() && self.seg_idx >= self.scope.snapshot.segments.len())
    }

    /// Reads the next chunk of `(doc_id, score)` rows from one segment into `(seg_idx, docs)`.
    fn next_segment_docs(
        &mut self,
        max_rows: usize,
        breakers: &quorix_common::CircuitBreakerRegistry,
    ) -> QuorixResult<Option<SegmentDocs>> {
        if !self.pending_docs.is_empty()
            && let Some(seg_idx) = self.pending_seg
        {
            let take = max_rows.min(self.pending_docs.len());
            let rest = self.pending_docs.split_off(take);
            let chunk = std::mem::replace(&mut self.pending_docs, rest);
            if self.pending_docs.is_empty() {
                self.pending_seg = None;
            }
            return Ok(Some((seg_idx, chunk)));
        }
        while self.seg_idx < self.scope.snapshot.segments.len() {
            let seg_idx = self.seg_idx;
            let seg = self.scope.snapshot.segments[seg_idx].as_ref();
            if let Some(query) = self.pushed_query.clone() {
                if self.seg_hits.is_empty() && self.seg_hit_pos == 0 {
                    let hits = collect_matching_docs_on_segment(
                        seg,
                        &self.sec,
                        Some(&query),
                        &self.analyzers,
                        None,
                    )
                    .map_err(|e| QuorixError::IllegalArgument {
                        reason: e.to_string(),
                    })?;
                    if hits.is_empty() {
                        self.seg_idx += 1;
                        continue;
                    }
                    let bytes = u64::try_from(hits.len().saturating_mul(8)).unwrap_or(u64::MAX);
                    self.hits_reservation = Some(breakers.reserve(BreakerKind::Request, bytes)?);
                    self.seg_hits = hits;
                }
                let avail = self.seg_hits.len().saturating_sub(self.seg_hit_pos);
                if avail == 0 {
                    self.seg_hits.clear();
                    self.hits_reservation = None;
                    self.seg_hit_pos = 0;
                    self.seg_idx += 1;
                    continue;
                }
                let take = max_rows.min(avail);
                let chunk = self.seg_hits[self.seg_hit_pos..self.seg_hit_pos + take].to_vec();
                self.seg_hit_pos += take;
                if self.seg_hit_pos >= self.seg_hits.len() {
                    self.seg_hits.clear();
                    self.hits_reservation = None;
                    self.seg_hit_pos = 0;
                    self.seg_idx += 1;
                }
                return Ok(Some((seg_idx, chunk)));
            }

            let live = seg.effective_live_docs(&self.sec);
            let bj = seg.block_join(&self.sec);
            let root_bits = bj.as_ref().and_then(|b| b.parent_bitset(0));
            let priv_token = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
                "quorix-http::sql_remote_scan",
            );
            let doc_count = seg.doc_count_internal(&priv_token);
            let mut chunk = Vec::with_capacity(max_rows.min(64));
            let mut cursor = self.next_doc;
            let mut exhausted = false;
            while chunk.len() < max_rows {
                let Some(doc) = live.next_live(cursor) else {
                    exhausted = true;
                    break;
                };
                if doc >= doc_count {
                    exhausted = true;
                    break;
                }
                if root_bits.is_none_or(|pb| pb.is_parent(doc)) {
                    chunk.push((doc, 1.0_f32));
                }
                match doc.checked_add(1) {
                    Some(next) => cursor = next,
                    None => {
                        exhausted = true;
                        break;
                    }
                }
            }
            if exhausted {
                self.next_doc = 0;
                self.seg_idx += 1;
            } else {
                self.next_doc = cursor;
            }
            if !chunk.is_empty() {
                return Ok(Some((seg_idx, chunk)));
            }
        }
        Ok(None)
    }

    fn next_page_batch(
        &mut self,
        breakers: &quorix_common::CircuitBreakerRegistry,
    ) -> QuorixResult<(Option<RecordBatch>, bool)> {
        if matches!(self.remaining, Some(0)) {
            return Ok((None, true));
        }
        let max_rows = match self.remaining {
            Some(rem) => self.page_rows.min(rem),
            None => self.page_rows,
        };
        let Some((seg_idx, docs)) = self.next_segment_docs(max_rows, breakers)? else {
            return Ok((None, true));
        };
        let seg = self.scope.snapshot.segments[seg_idx].as_ref();
        let batch = self.build_batch(seg, &docs)?;
        // Build one batch per segment segment-order matching QuorixScanExec.
        if let Some(ref mut rem) = self.remaining {
            *rem = rem.saturating_sub(batch.num_rows());
        }
        let done = self.is_exhausted();
        Ok((Some(batch), done))
    }

    fn next_page_ipc(
        &mut self,
        breakers: &quorix_common::CircuitBreakerRegistry,
    ) -> QuorixResult<(Vec<u8>, bool, MemoryReservation)> {
        if matches!(self.remaining, Some(0)) {
            let ipc = encode_ipc_page(&self.projected_schema, None)?;
            let guard = breakers.reserve(
                BreakerKind::Request,
                u64::try_from(ipc.len()).unwrap_or(u64::MAX),
            )?;
            return Ok((ipc, true, guard));
        }
        let max_rows = match self.remaining {
            Some(rem) => self.page_rows.min(rem),
            None => self.page_rows,
        };
        let Some((seg_idx, mut docs)) = self.next_segment_docs(max_rows, breakers)? else {
            let ipc = encode_ipc_page(&self.projected_schema, None)?;
            let guard = breakers.reserve(
                BreakerKind::Request,
                u64::try_from(ipc.len()).unwrap_or(u64::MAX),
            )?;
            return Ok((ipc, true, guard));
        };
        let mut leftover: Vec<(u32, f32)> = Vec::new();
        loop {
            let seg = self.scope.snapshot.segments[seg_idx].as_ref();
            let batch = self.build_batch(seg, &docs)?;
            let ipc = encode_ipc_page(&self.projected_schema, Some(&batch))?;
            if ipc.len() <= self.max_page_bytes {
                if !leftover.is_empty() {
                    let mut combined = leftover;
                    combined.append(&mut self.pending_docs);
                    self.pending_docs = combined;
                    self.pending_seg = Some(seg_idx);
                }
                if let Some(ref mut rem) = self.remaining {
                    *rem = rem.saturating_sub(batch.num_rows());
                }
                let done = self.is_exhausted();
                let guard = breakers.reserve(
                    BreakerKind::Request,
                    u64::try_from(ipc.len()).unwrap_or(u64::MAX),
                )?;
                return Ok((ipc, done, guard));
            }
            if docs.len() <= 1 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "single SQL/PPL row ({} bytes) exceeds max scan page size ({} bytes)",
                        ipc.len(),
                        self.max_page_bytes
                    ),
                });
            }
            let half = (docs.len() / 2).max(1);
            let tail = docs.split_off(half);
            let mut next_leftover = tail;
            next_leftover.extend(leftover);
            leftover = next_leftover;
        }
    }
}

/// Runs blocking SQL/PPL scan work on the node's bounded `search` thread pool without blocking
/// the async runtime worker; rejects with `429 rejected_execution_exception` when the queue is
/// full.
async fn run_on_search_pool<T, F>(engine: &SingleNodeEngine, task: F) -> QuorixResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> QuorixResult<T> + Send + 'static,
{
    let pool = engine.pools().pool(PoolKind::Search);
    let (tx, rx) = tokio::sync::oneshot::channel();
    pool.try_spawn(move || {
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)).unwrap_or_else(|_| {
                Err(QuorixError::Internal {
                    reason: "SQL/PPL scan task panicked on search thread pool".to_owned(),
                    caused_by: None,
                })
            });
        let _ = tx.send(res);
    })?;
    rx.await.map_err(|_| QuorixError::Internal {
        reason: "SQL/PPL scan task dropped on search thread pool".to_owned(),
        caused_by: None,
    })?
}

/// Checks internal step headers, runs `kind`, and returns an HTTP response.
pub(crate) async fn handle_step(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    kind: SqlStepKind,
) -> Response<FullBytesBody> {
    let marker = ctx
        .headers
        .get(NODE_CALL_HEADER)
        .and_then(|v| v.to_str().ok());
    if !engine.search_steps_enabled() || !engine.cluster().is_node_call(marker) {
        return json_error(
            StatusCode::FORBIDDEN,
            "security_exception",
            "SQL/PPL scan steps are restricted to cluster nodes",
        );
    }
    let Some(peer) = ctx
        .headers
        .get(PEER_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    else {
        return json_error(
            StatusCode::FORBIDDEN,
            "security_exception",
            "missing verified peer node header",
        );
    };

    let result = match kind {
        SqlStepKind::Schema => {
            handle_schema_step(
                engine,
                ctx.effective_body.to_vec(),
                ctx.security_context.clone(),
            )
            .await
        }
        SqlStepKind::Open => {
            handle_open_step(
                engine,
                ctx.effective_body.to_vec(),
                ctx.security_context.clone(),
                peer,
            )
            .await
        }
        SqlStepKind::Page => {
            handle_page_step(
                engine,
                ctx.effective_body.to_vec(),
                ctx.security_context.clone(),
                peer,
            )
            .await
        }
        SqlStepKind::Close => {
            handle_close_step(engine, &ctx.effective_body, &ctx.security_context, &peer)
        }
    };
    match result {
        Ok(resp) => resp,
        Err(err) => {
            let status =
                StatusCode::from_u16(err.to_envelope().status).unwrap_or(StatusCode::BAD_REQUEST);
            json_error(status, err.error_type(), &err.to_string())
        }
    }
}

fn json_error(status: StatusCode, error_type: &str, reason: &str) -> Response<FullBytesBody> {
    let body = json!({
        "error": {
            "root_cause": [{ "type": error_type, "reason": reason }],
            "type": error_type,
            "reason": reason,
        },
        "status": status.as_u16(),
    })
    .to_string();
    let mut resp = Response::new(FullBytesBody::from(Bytes::from(body)));
    *resp.status_mut() = status;
    if let Ok(hv) = "application/json; charset=UTF-8".parse() {
        resp.headers_mut().insert(CONTENT_TYPE, hv);
    }
    resp
}

fn ipc_response(bytes: Vec<u8>, context_id: Option<&str>, done: bool) -> Response<FullBytesBody> {
    let mut resp = Response::new(FullBytesBody::from(Bytes::from(bytes)));
    *resp.status_mut() = StatusCode::OK;
    if let Ok(hv) = ARROW_STREAM_CT.parse() {
        resp.headers_mut().insert(CONTENT_TYPE, hv);
    }
    if let Some(id) = context_id
        && let Ok(hv) = id.parse()
    {
        resp.headers_mut().insert(CONTEXT_HEADER, hv);
    }
    let done_val = if done { "1" } else { "0" };
    if let Ok(hv) = done_val.parse() {
        resp.headers_mut().insert(DONE_HEADER, hv);
    }
    resp
}

fn open_unit_scope(
    engine: &SingleNodeEngine,
    index: &str,
    shard: u32,
    split: bool,
    sec: &SecurityContext,
) -> QuorixResult<(Arc<SearchScope>, SecurityContext)> {
    if !engine.may_search(sec, index) {
        return Err(sec.missing_permission(crate::access::SEARCH));
    }
    let mut units_map = BTreeMap::new();
    let mut resolved = ResolvedTarget {
        indices: vec![index.to_owned()],
        ..ResolvedTarget::default()
    };
    if split {
        units_map.insert(index.to_owned(), vec![shard]);
        resolved
            .index_shards
            .insert(index.to_owned(), BTreeSet::from([shard]));
    } else {
        // Check whole-index allocation so stale/recovering copies trigger retry.
        let state = engine.store.current_state();
        let me = engine.cluster().local_node_id();
        if let Some(meta) = state.index_by_name(index) {
            let alloc = &meta.allocation;
            let unplaced =
                alloc.primary.is_none() && alloc.in_sync.is_empty() && alloc.recovering.is_empty();
            if !unplaced && !alloc.in_sync.contains(&me) {
                return Err(QuorixError::NoLocalCopy {
                    index: index.to_owned(),
                });
            }
        }
    }
    engine.check_local_in_sync_units(&[index.to_owned()], &units_map)?;
    let open = || engine.open_search_scope(resolved);
    let scope = match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(open)
        }
        _ => open(),
    }?;
    engine.limit_scope(Arc::new(scope), sec)
}

fn discover_unit_schema(
    engine: &SingleNodeEngine,
    index: &str,
    scope: &SearchScope,
    seg_sec: &SecurityContext,
    rules: &crate::field_rules::FieldRules<'_>,
    multi_value_fields: &BTreeSet<String>,
) -> SchemaRef {
    let seg_schema = discover_schema(&scope.snapshot.segments, seg_sec, multi_value_fields);
    let state = engine.store.current_state();
    let Some(meta) = state.index_by_name(index) else {
        return seg_schema;
    };
    let visible = engine.visible_mapping(rules.as_security_context(), meta);
    let mut fields: BTreeMap<String, (DataType, Option<String>, Option<String>)> = BTreeMap::new();
    for field in seg_schema.fields() {
        if field.name() == SCORE_COLUMN_NAME
            || !rules.is_visible_in_mapping(&meta.mapping, field.name())
        {
            continue;
        }
        fields.insert(
            field.name().clone(),
            (
                field.data_type().clone(),
                field.metadata().get("quorix.field_type").cloned(),
                field.metadata().get("quorix.multi_valued").cloned(),
            ),
        );
    }
    collect_mapping_fields(
        "",
        &visible.fields,
        &meta.mapping,
        rules,
        multi_value_fields,
        &mut fields,
    );
    build_ordered_schema(fields, false)
}

fn collect_mapping_fields(
    parent: &str,
    map: &BTreeMap<String, FieldMapping>,
    full_mapping: &quorix_common::metadata::IndexMapping,
    rules: &crate::field_rules::FieldRules<'_>,
    multi_value_fields: &BTreeSet<String>,
    out: &mut BTreeMap<String, (DataType, Option<String>, Option<String>)>,
) {
    for (name, mapping) in map {
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        if !mapping.sub_fields.is_empty() {
            collect_mapping_fields(
                &path,
                &mapping.sub_fields,
                full_mapping,
                rules,
                multi_value_fields,
                out,
            );
        }
        if matches!(
            mapping.field_type,
            quorix_common::metadata::FieldType::Object | quorix_common::metadata::FieldType::Nested
        ) {
            continue;
        }
        if path == SCORE_COLUMN_NAME
            || path == INDEX_COLUMN_NAME
            || !rules.is_visible_in_mapping(full_mapping, &path)
            || out.contains_key(&path)
        {
            continue;
        }
        let ft = mapping.field_type.as_str().to_owned();
        let mut dt = field_type_to_arrow(&ft);
        if multi_value_fields.contains(&path) {
            dt = DataType::List(Arc::new(Field::new("item", dt, true)));
        }
        out.insert(path, (dt, Some(ft), None));
    }
}

fn build_ordered_schema(
    mut fields: BTreeMap<String, (DataType, Option<String>, Option<String>)>,
    expose_index_col: bool,
) -> SchemaRef {
    let names: Vec<String> = fields.keys().cloned().collect();
    let mut arrow_fields = Vec::with_capacity(names.len() + 1 + usize::from(expose_index_col));
    for name in field_order::tree_order(&names) {
        let Some((dt, orig_type, multi_valued)) = fields.remove(&name) else {
            continue;
        };
        let mut field = Field::new(name, dt, true);
        let mut meta = std::collections::HashMap::with_capacity(2);
        if let Some(ft) = orig_type {
            meta.insert("quorix.field_type".to_owned(), ft);
        }
        if let Some(mv) = multi_valued {
            meta.insert("quorix.multi_valued".to_owned(), mv);
        }
        if !meta.is_empty() {
            field = field.with_metadata(meta);
        }
        arrow_fields.push(field);
    }
    if expose_index_col {
        arrow_fields.push(Field::new(
            INDEX_COLUMN_NAME,
            keyword_dictionary_type(),
            true,
        ));
    }
    arrow_fields.push(Field::new(SCORE_COLUMN_NAME, DataType::Float32, true));
    Arc::new(Schema::new(arrow_fields))
}

fn derive_unit_source_fields(
    projected_schema: &SchemaRef,
    coordinator_source_fields: &BTreeSet<String>,
    doc_value_fields: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut out = coordinator_source_fields.clone();
    for field in projected_schema.fields() {
        if doc_value_fields.contains(field.name()) {
            continue;
        }
        let is_source_float = matches!(field.data_type(), DataType::Float64)
            && field
                .metadata()
                .get("quorix.field_type")
                .is_some_and(|t| t == "scaled_float" || t == "half_float");
        let is_multi_valued_dict = matches!(
            field.data_type(),
            DataType::List(item)
                if matches!(item.data_type(), DataType::Dictionary(k, v)
                    if matches!(k.as_ref(), DataType::UInt32)
                        && matches!(v.as_ref(), DataType::Utf8))
        );
        if is_source_float || is_multi_valued_dict {
            out.insert(field.name().clone());
        }
    }
    out
}

fn project_schema_by_names(full: &SchemaRef, columns: &[String]) -> SchemaRef {
    let mut fields = Vec::with_capacity(columns.len());
    for name in columns {
        if let Ok(field) = full.field_with_name(name) {
            fields.push(field.clone());
        } else if name == INDEX_COLUMN_NAME {
            fields.push(Field::new(
                INDEX_COLUMN_NAME,
                keyword_dictionary_type(),
                true,
            ));
        } else if name == SCORE_COLUMN_NAME {
            fields.push(Field::new(SCORE_COLUMN_NAME, DataType::Float32, true));
        } else {
            fields.push(Field::new(name, DataType::Null, true));
        }
    }
    Arc::new(Schema::new(fields))
}

async fn handle_schema_step(
    engine: &Arc<SingleNodeEngine>,
    body: Vec<u8>,
    sec: SecurityContext,
) -> QuorixResult<Response<FullBytesBody>> {
    let eng = Arc::clone(engine);
    run_on_search_pool(engine, move || {
        let req: SchemaStepBody =
            serde_json::from_slice(&body).map_err(|e| QuorixError::IllegalArgument {
                reason: format!("invalid schema step body: {e}"),
            })?;
        let rules = crate::field_rules::FieldRules::for_index(&eng, &sec, &req.index);
        let (scope, sec) = open_unit_scope(&eng, &req.index, req.shard, req.split, &sec)?;
        let schema = discover_unit_schema(
            &eng,
            &req.index,
            &scope,
            &sec,
            &rules,
            &req.multi_value_fields,
        );
        let ipc = encode_ipc_page(&schema, None)?;
        Ok(ipc_response(ipc, None, true))
    })
    .await
}

async fn handle_open_step(
    engine: &Arc<SingleNodeEngine>,
    body: Vec<u8>,
    sec: SecurityContext,
    peer: String,
) -> QuorixResult<Response<FullBytesBody>> {
    let eng = Arc::clone(engine);
    run_on_search_pool(engine, move || {
        let req: OpenStepBody =
            serde_json::from_slice(&body).map_err(|e| QuorixError::IllegalArgument {
                reason: format!("invalid open step body: {e}"),
            })?;
        let rules = crate::field_rules::FieldRules::for_index(&eng, &sec, &req.index);
        let (scope, sec) = open_unit_scope(&eng, &req.index, req.shard, req.split, &sec)?;
        let full_schema = discover_unit_schema(
            &eng,
            &req.index,
            &scope,
            &sec,
            &rules,
            &req.multi_value_fields,
        );
        // Filter requested columns through FLS again so disallowed fields are never projected.
        let allowed_columns: Vec<String> = req
            .columns
            .iter()
            .filter(|name| {
                *name == SCORE_COLUMN_NAME || *name == INDEX_COLUMN_NAME || rules.is_allowed(name)
            })
            .cloned()
            .collect();
        let projected_schema = project_schema_by_names(&full_schema, &allowed_columns);
        let pushed_query = match req.query_dsl.as_deref() {
            Some(bytes) => Some(quorix_query::parse_query_dsl_bytes(bytes)?),
            None => None,
        };
        let analyzers = eng.analyzers_for_targets(std::slice::from_ref(&req.index));
        let source_fields =
            derive_unit_source_fields(&projected_schema, &req.source_fields, &req.doc_value_fields);
        let open_req = ScanOpenRequest {
            columns: allowed_columns,
            query_dsl: req.query_dsl,
            multi_value_fields: req.multi_value_fields,
            source_fields,
            doc_value_fields: req.doc_value_fields,
            limit: req.limit,
            page_rows: req.page_rows,
            max_page_bytes: req.max_page_bytes,
            include_first_page: req.include_first_page,
        };
        let mut state = SqlScanState::new(
            req.index,
            scope,
            sec.clone(),
            Arc::clone(&projected_schema),
            &open_req,
            pushed_query,
            analyzers,
        );
        let breakers = eng.breakers();

        if req.include_first_page {
            let (ipc, done, _guard) = state.next_page_ipc(&breakers)?;
            if done {
                return Ok(ipc_response(ipc, None, true));
            }
            let context_id = sql_scan_steps(&eng).open(
                ContextOwner {
                    user: &sec.principal.username,
                    tenant: &sec.tenant,
                    security_epoch: sec.security_epoch,
                    node: &peer,
                },
                eng.search_step_keep_alive(),
                Instant::now(),
                SqlScanContext {
                    state: Arc::new(Mutex::new(state)),
                },
            )?;
            return Ok(ipc_response(ipc, Some(&context_id), false));
        }

        if state.is_exhausted() {
            let ipc = encode_ipc_page(&projected_schema, None)?;
            return Ok(ipc_response(ipc, None, true));
        }
        let context_id = sql_scan_steps(&eng).open(
            ContextOwner {
                user: &sec.principal.username,
                tenant: &sec.tenant,
                security_epoch: sec.security_epoch,
                node: &peer,
            },
            eng.search_step_keep_alive(),
            Instant::now(),
            SqlScanContext {
                state: Arc::new(Mutex::new(state)),
            },
        )?;
        let ipc = encode_ipc_page(&projected_schema, None)?;
        Ok(ipc_response(ipc, Some(&context_id), false))
    })
    .await
}

async fn handle_page_step(
    engine: &Arc<SingleNodeEngine>,
    body: Vec<u8>,
    sec: SecurityContext,
    peer: String,
) -> QuorixResult<Response<FullBytesBody>> {
    let eng = Arc::clone(engine);
    run_on_search_pool(engine, move || {
        let req: PageStepBody =
            serde_json::from_slice(&body).map_err(|e| QuorixError::IllegalArgument {
                reason: format!("invalid page step body: {e}"),
            })?;
        let owner = ContextOwner {
            user: &sec.principal.username,
            tenant: &sec.tenant,
            security_epoch: sec.security_epoch,
            node: &peer,
        };
        let ctx = sql_scan_steps(&eng).get_checked(
            &req.context_id,
            owner,
            eng.search_step_keep_alive(),
            Instant::now(),
        )?;
        let breakers = eng.breakers();
        let result = {
            let mut guard = ctx
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.next_page_ipc(&breakers)
        };
        match result {
            Ok((ipc, done, _mem)) => {
                if done {
                    let _ = sql_scan_steps(&eng).take(&req.context_id, owner, Instant::now());
                }
                Ok(ipc_response(ipc, Some(&req.context_id), done))
            }
            Err(err) => {
                let _ = sql_scan_steps(&eng).take(&req.context_id, owner, Instant::now());
                Err(err)
            }
        }
    })
    .await
}

fn handle_close_step(
    engine: &SingleNodeEngine,
    body: &[u8],
    sec: &SecurityContext,
    peer: &str,
) -> QuorixResult<Response<FullBytesBody>> {
    let req: CloseStepBody =
        serde_json::from_slice(body).map_err(|e| QuorixError::IllegalArgument {
            reason: format!("invalid close step body: {e}"),
        })?;
    let owner = ContextOwner {
        user: &sec.principal.username,
        tenant: &sec.tenant,
        security_epoch: sec.security_epoch,
        node: peer,
    };
    let _ = sql_scan_steps(engine).take(&req.context_id, owner, Instant::now());
    let mut resp = Response::new(FullBytesBody::from(Bytes::from_static(br#"{"ok":true}"#)));
    *resp.status_mut() = StatusCode::OK;
    if let Ok(hv) = "application/json; charset=UTF-8".parse() {
        resp.headers_mut().insert(CONTENT_TYPE, hv);
    }
    Ok(resp)
}

/// Resolved SQL/PPL table expression carrying concrete target indices, per-index alias filters,
/// and (when clustered) per-unit placements.
pub(crate) struct ResolvedSqlTable {
    /// Exact table name/pattern as written in the statement.
    pub(crate) name: String,
    /// Concrete resolved indices and per-index alias filters (exact case, sorted).
    pub(crate) resolved: ResolvedTarget,
    /// Physical shard units across all resolved indices (populated when clustered).
    pub(crate) units: Vec<UnitSpec>,
    /// `true` when at least one shard unit lives on another node.
    pub(crate) remote: bool,
}

fn is_node_present(state: &ClusterState, node: &NodeId) -> bool {
    state.node(node).is_some_and(|n| n.present)
}

/// Only nodes running this exact version understand `x-quorix-sql-step`; older nodes would treat
/// the internal step POST as a normal SQL statement.
fn speaks_sql_steps(state: &ClusterState, node: &NodeId) -> bool {
    state
        .node(node)
        .is_some_and(|n| n.present && n.version == env!("CARGO_PKG_VERSION"))
}

fn build_unit_specs(
    engine: &SingleNodeEngine,
    state: &ClusterState,
    meta: &IndexMetadata,
    me: &NodeId,
    alias_filters: &[String],
) -> QuorixResult<(Vec<UnitSpec>, bool)> {
    let split = meta.is_split();
    let count = if split { meta.unit_count() } else { 1 };
    let mut units = Vec::with_capacity(count as usize);
    let mut any_remote = false;
    for shard in 0..count {
        let alloc = meta.unit_allocation(shard).unwrap_or(&meta.allocation);
        let unplaced =
            alloc.primary.is_none() && alloc.in_sync.is_empty() && alloc.recovering.is_empty();
        if unplaced {
            units.push(UnitSpec {
                index: meta.name.clone(),
                shard,
                split,
                node: None,
                in_sync: vec![me.clone()],
                alias_filters: alias_filters.to_vec(),
            });
            continue;
        }
        if alloc.in_sync.contains(me) && engine.shard_unit(&meta.name, shard).is_ok() {
            units.push(UnitSpec {
                index: meta.name.clone(),
                shard,
                split,
                node: None,
                in_sync: alloc.in_sync.clone(),
                alias_filters: alias_filters.to_vec(),
            });
            continue;
        }
        let chosen = alloc
            .in_sync
            .iter()
            .find(|n| *n != me && speaks_sql_steps(state, n))
            .cloned();
        let Some(node) = chosen else {
            let has_older = alloc
                .in_sync
                .iter()
                .any(|n| n != me && is_node_present(state, n));
            if has_older {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "no node running version {} holds an in-sync copy of [{}][{shard}] for remote SQL/PPL scan",
                        env!("CARGO_PKG_VERSION"),
                        meta.name
                    ),
                });
            }
            return Err(QuorixError::NoShardAvailable {
                reason: format!("no in-sync copy available for [{}][{shard}]", meta.name),
            });
        };
        any_remote = true;
        units.push(UnitSpec {
            index: meta.name.clone(),
            shard,
            split,
            node: Some(node),
            in_sync: alloc.in_sync.clone(),
            alias_filters: alias_filters.to_vec(),
        });
    }
    Ok((units, any_remote))
}

/// Lists concrete index names visible to `sec` in deterministic sorted order without pinning
/// any shards (used for `SHOW TABLES` and `DESCRIBE TABLES`).
pub(crate) fn list_searchable_index_names(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
) -> Vec<String> {
    let state = engine.store.current_state();
    state
        .indices_by_name
        .keys()
        .filter(|name| engine.may_search(sec, name))
        .cloned()
        .collect()
}

/// Resolves a SQL/PPL table expression using the search index-expression resolver (exact case,
/// date math, aliases with OR-combined filters, data streams, wildcards, comma lists,
/// exclusions) and enforces rights:
/// - A named index, alias, or data stream that the user may not search returns `403`.
/// - Forbidden indices behind a wildcard (`*`, `_all`) are omitted; if all matches are
///   forbidden, returns `403`.
pub(crate) fn resolve_sql_table_expr(
    engine: &SingleNodeEngine,
    expr: &str,
    sec: &SecurityContext,
) -> QuorixResult<ResolvedTarget> {
    let expanded = crate::index_date_math::resolve_text(expr)?;
    if sec.access.is_some() {
        let state = engine.store.current_state();
        for part in expanded.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            if part.starts_with('-') || part.contains('*') || part == "_all" || part == "_none" {
                continue;
            }
            // Check named targets before closed/unassigned checks so forbidden names always
            // answer 403 without leaking index state.
            if let Ok(term_target) = quorix_index::resolve_targets(
                &state,
                Some(part),
                quorix_index::TargetOptions {
                    ignore_unavailable: true,
                    allow_no_indices: true,
                },
            ) && term_target
                .indices
                .iter()
                .any(|name| !engine.may_search(sec, name))
            {
                return Err(sec.missing_permission(crate::access::SEARCH));
            }
        }
    }
    let mut resolved = engine.resolve_search_targets(Some(&expanded), false, false)?;
    if sec.access.is_some() {
        let had_matches = !resolved.indices.is_empty();
        let mut kept = Vec::with_capacity(resolved.indices.len());
        for name in resolved.indices {
            if engine.may_search(sec, &name) {
                kept.push(name);
            } else {
                resolved.index_filters.remove(&name);
            }
        }
        if had_matches && kept.is_empty() {
            return Err(sec.missing_permission(crate::access::SEARCH));
        }
        resolved.indices = kept;
    }
    Ok(resolved)
}

/// Resolves every referenced SQL/PPL table expression against the search resolver and, when
/// clustered, computes physical unit placements for each concrete member index.
pub(crate) fn resolve_sql_tables(
    engine: &SingleNodeEngine,
    exprs: &[String],
    sec: &SecurityContext,
) -> QuorixResult<Vec<ResolvedSqlTable>> {
    let clustered = engine.cluster().is_clustered();
    let state = engine.store.current_state();
    let me = engine.cluster().local_node_id();
    let mut out = Vec::with_capacity(exprs.len());

    for expr in exprs {
        let resolved = resolve_sql_table_expr(engine, expr, sec)?;
        let mut units = Vec::new();
        let mut remote = false;
        if clustered {
            for idx_name in &resolved.indices {
                let Some(meta) = state.index_by_name(idx_name) else {
                    continue;
                };
                let (idx_units, idx_remote) =
                    build_unit_specs(engine, &state, meta, &me, resolved.filters_for(idx_name))?;
                remote |= idx_remote;
                units.extend(idx_units);
            }
        }
        out.push(ResolvedSqlTable {
            name: expr.clone(),
            resolved,
            units,
            remote,
        });
    }
    Ok(out)
}

/// Resolves all visible concrete indices for `DESCRIBE TABLES` / `DESCRIBE TABLES LIKE ...`.
pub(crate) fn resolve_all_describe_tables(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
) -> QuorixResult<Vec<ResolvedSqlTable>> {
    let clustered = engine.cluster().is_clustered();
    let state = engine.store.current_state();
    let me = engine.cluster().local_node_id();
    let mut out = Vec::new();
    for name in list_searchable_index_names(engine, sec) {
        let mut units = Vec::new();
        let mut remote = false;
        if clustered && let Some(meta) = state.index_by_name(&name) {
            let (idx_units, idx_remote) = build_unit_specs(engine, &state, meta, &me, &[])?;
            remote = idx_remote;
            units = idx_units;
        }
        out.push(ResolvedSqlTable {
            name: name.clone(),
            resolved: ResolvedTarget {
                indices: vec![name],
                ..ResolvedTarget::default()
            },
            units,
            remote,
        });
    }
    Ok(out)
}

/// Wraps an optional query with per-index alias filters (OR-combined as in search).
pub(crate) fn build_member_base_query(
    base_query: Option<&Query>,
    alias_filters: &[String],
) -> QuorixResult<Option<Query>> {
    if alias_filters.is_empty() {
        return Ok(base_query.cloned());
    }
    let inner = base_query
        .cloned()
        .unwrap_or_else(|| Query::MatchAll(quorix_query::MatchAllQuery::default()));
    Ok(Some(crate::engine::wrap_query_with_alias_filters(
        &inner,
        alias_filters,
    )?))
}

/// The pinned segments of a local table, the context to read them with, and their schema.
type LocalTable = (
    Vec<Arc<dyn quorix_index::SegmentReader>>,
    SecurityContext,
    SchemaRef,
);

/// Pins a local table and returns its mapping-merged schema so mapped fields with no indexed
/// values stay present as nullable columns.
pub(crate) fn local_table_with_schema(
    engine: &SingleNodeEngine,
    name: &str,
    sec: &SecurityContext,
    multi_value_fields: &BTreeSet<String>,
) -> QuorixResult<LocalTable> {
    let resolved = ResolvedTarget {
        indices: vec![name.to_owned()],
        ..ResolvedTarget::default()
    };
    let (scope, scoped_sec) = engine.open_sql_tables(&resolved, sec)?;
    let rules = crate::field_rules::FieldRules::for_index(engine, sec, name);
    let schema = discover_unit_schema(
        engine,
        name,
        &scope,
        &scoped_sec,
        &rules,
        multi_value_fields,
    );
    Ok((scope.snapshot.segments.clone(), scoped_sec, schema))
}

/// Returns per-table remote/local unit placement metadata for `EXPLAIN`.
pub(crate) fn explain_sources(
    engine: &SingleNodeEngine,
    patterns: &[String],
    sec: &SecurityContext,
) -> BTreeMap<String, TableExplainSource> {
    if !engine.cluster().is_clustered() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for pat in patterns {
        let Ok(tables) = resolve_sql_tables(engine, std::slice::from_ref(pat), sec) else {
            continue;
        };
        for table in tables {
            if table.remote {
                let formatted = quorix_plugins::quorix_sql_ppl::format_explain_units(&table.units);
                out.insert(
                    table.name,
                    TableExplainSource {
                        remote: true,
                        units: formatted,
                    },
                );
            }
        }
    }
    out
}

/// Tracks all remote scan sources created for one SQL/PPL statement so every unclosed context
/// is closed on normal completion, error, cancellation, or drop.
pub(crate) struct ActiveRemoteScans {
    pub(crate) cancel: CancellationToken,
    sources: Vec<Arc<ClusterUnitSource>>,
    closed: bool,
}

impl ActiveRemoteScans {
    pub(crate) fn new(cancel: CancellationToken) -> Self {
        Self {
            cancel,
            sources: Vec::new(),
            closed: false,
        }
    }

    pub(crate) fn register(&mut self, source: Arc<ClusterUnitSource>) {
        self.sources.push(source);
    }

    pub(crate) async fn close_all(&mut self) {
        self.closed = true;
        for src in &self.sources {
            src.close_all_open().await;
        }
    }
}

impl Drop for ActiveRemoteScans {
    fn drop(&mut self) {
        if self.closed || self.sources.is_empty() {
            return;
        }
        self.cancel.cancel();
        let sources = std::mem::take(&mut self.sources);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                for src in sources {
                    src.close_all_open().await;
                }
            });
        }
    }
}

/// Concrete [`RemoteUnitSource`] reading local units in-process and remote units via
/// `x-quorix-sql-step` Arrow IPC calls.
pub(crate) struct ClusterUnitSource {
    engine: Arc<SingleNodeEngine>,
    table: String,
    schema: SchemaRef,
    sec: SecurityContext,
    multi_value_fields: BTreeSet<String>,
    units: Vec<UnitSpec>,
    headers: Vec<(String, String)>,
    node_identity: bool,
    me: NodeId,
    cancel: CancellationToken,
    breakers: Arc<quorix_common::CircuitBreakerRegistry>,
    local_contexts: Mutex<BTreeMap<String, Arc<Mutex<SqlScanState>>>>,
    local_seq: std::sync::atomic::AtomicU64,
    cursor_list: Arc<OpenCursorList>,
}

impl ClusterUnitSource {
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn open_with_schema(
        engine: Arc<SingleNodeEngine>,
        table: String,
        units: Vec<UnitSpec>,
        sec: SecurityContext,
        multi_value_fields: BTreeSet<String>,
        expose_index_col: bool,
        req_headers: &HeaderMap,
        cancel: CancellationToken,
    ) -> QuorixResult<Arc<Self>> {
        let headers = step_headers(req_headers, &engine.cluster().local_node_id());
        let node_identity = NodeHttpRequest::identity_of(&headers);
        let me = engine.cluster().local_node_id();
        let breakers = Arc::new(engine.breakers());
        let schema = discover_remote_table_schema(
            &engine,
            &table,
            &units,
            &sec,
            &multi_value_fields,
            expose_index_col,
            &headers,
            node_identity,
            &cancel,
        )
        .await?;
        Ok(Arc::new(Self {
            engine,
            table,
            schema,
            sec,
            multi_value_fields,
            units,
            headers,
            node_identity,
            me,
            cancel,
            breakers,
            local_contexts: Mutex::new(BTreeMap::new()),
            local_seq: std::sync::atomic::AtomicU64::new(1),
            cursor_list: Arc::new(OpenCursorList::new()),
        }))
    }

    async fn close_all_open(&self) {
        let cursors = self.cursor_list.drain();
        for cursor in cursors {
            self.close_unit(cursor).await;
        }
        self.local_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn candidate_nodes(&self, unit: &UnitSpec, excluded: &[NodeId]) -> Vec<NodeId> {
        let state = self.engine.store.current_state();
        let mut out = Vec::new();
        if let Some(ref initial) = unit.node
            && !excluded.contains(initial)
            && *initial != self.me
            && speaks_sql_steps(&state, initial)
        {
            out.push(initial.clone());
        }
        if let Some(meta) = state.index_by_name(&unit.index)
            && let Some(alloc) = meta.unit_allocation(unit.shard)
        {
            for node in &alloc.in_sync {
                if *node != self.me
                    && !excluded.contains(node)
                    && !out.contains(node)
                    && speaks_sql_steps(&state, node)
                {
                    out.push(node.clone());
                }
            }
        }
        out
    }

    fn local_available(&self, unit: &UnitSpec, excluded: &[NodeId]) -> bool {
        if excluded.contains(&self.me) {
            return false;
        }
        let state = self.engine.store.current_state();
        let Some(meta) = state.index_by_name(&unit.index) else {
            return false;
        };
        let Some(alloc) = meta.unit_allocation(unit.shard) else {
            return false;
        };
        let unplaced =
            alloc.primary.is_none() && alloc.in_sync.is_empty() && alloc.recovering.is_empty();
        (unplaced || alloc.in_sync.contains(&self.me))
            && self.engine.shard_unit(&unit.index, unit.shard).is_ok()
    }

    async fn call_step(
        &self,
        node: &NodeId,
        kind: SqlStepKind,
        body: Vec<u8>,
    ) -> QuorixResult<(Vec<u8>, Option<String>, bool)> {
        self.cancel.check()?;
        if !speaks_sql_steps(&self.engine.store.current_state(), node) {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "node [{node}] does not support SQL/PPL scan steps for version {}",
                    env!("CARGO_PKG_VERSION")
                ),
            });
        }
        let timeout = self
            .cancel
            .deadline()
            .map(|d| {
                d.saturating_duration_since(Instant::now())
                    .min(STEP_CALL_TIMEOUT)
            })
            .unwrap_or(STEP_CALL_TIMEOUT)
            .max(Duration::from_millis(1));
        let mut headers = self.headers.clone();
        headers.push((SQL_STEP_HEADER.to_owned(), kind.as_str().to_owned()));
        let req = NodeHttpRequest {
            method: "POST".to_owned(),
            path: "/_plugins/_sql".to_owned(),
            headers,
            body: Bytes::from(body),
            timeout,
            node_identity: self.node_identity,
        };
        let resp = tokio::time::timeout(timeout, self.engine.cluster().node_http(node, req))
            .await
            .map_err(|_| QuorixError::Timeout {
                reason: format!("SQL/PPL scan step timed out on node [{node}]"),
            })??;
        if !(200..300).contains(&resp.status) {
            return Err(parse_remote_error(resp.status, &resp.body));
        }
        let ctx_id = header_value(&resp.headers, CONTEXT_HEADER).map(str::to_owned);
        let done = header_value(&resp.headers, DONE_HEADER) == Some("1");
        Ok((resp.body.to_vec(), ctx_id, done))
    }
}

impl RemoteUnitSource for ClusterUnitSource {
    fn table_name(&self) -> &str {
        &self.table
    }

    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn security(&self) -> &SecurityContext {
        &self.sec
    }

    fn multi_value_fields(&self) -> &BTreeSet<String> {
        &self.multi_value_fields
    }

    fn units(&self) -> &[UnitSpec] {
        &self.units
    }

    fn cancel_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    fn breaker(&self) -> Option<Arc<quorix_common::CircuitBreakerRegistry>> {
        Some(Arc::clone(&self.breakers))
    }

    fn cursor_list(&self) -> Option<Arc<OpenCursorList>> {
        Some(Arc::clone(&self.cursor_list))
    }

    fn open_unit<'a>(
        &'a self,
        unit: &'a UnitSpec,
        req: &'a ScanOpenRequest,
        excluded: &'a [NodeId],
    ) -> BoxFuture<'a, QuorixResult<OpenedUnit>> {
        Box::pin(async move {
            self.cancel.check()?;
            let mut tried = excluded.to_vec();
            let mut last_err: Option<QuorixError> = None;
            if unit.node.is_none() && self.local_available(unit, &tried) {
                let eng = Arc::clone(&self.engine);
                let unit_owned = unit.clone();
                let req_owned = req.clone();
                let sec_owned = self.sec.clone();
                let breakers = Arc::clone(&self.breakers);
                let local_res = run_on_search_pool(&self.engine, move || {
                    let rules = crate::field_rules::FieldRules::for_index(
                        &eng,
                        &sec_owned,
                        &unit_owned.index,
                    );
                    let (scope, sec) = open_unit_scope(
                        &eng,
                        &unit_owned.index,
                        unit_owned.shard,
                        unit_owned.split,
                        &sec_owned,
                    )?;
                    let full_schema = discover_unit_schema(
                        &eng,
                        &unit_owned.index,
                        &scope,
                        &sec,
                        &rules,
                        &req_owned.multi_value_fields,
                    );
                    let projected_schema =
                        project_schema_by_names(&full_schema, &req_owned.columns);
                    let pushed_query = match req_owned.query_dsl.as_deref() {
                        Some(bytes) => Some(quorix_query::parse_query_dsl_bytes(bytes)?),
                        None => None,
                    };
                    let analyzers =
                        eng.analyzers_for_targets(std::slice::from_ref(&unit_owned.index));
                    let mut local_req = req_owned.clone();
                    local_req.source_fields = derive_unit_source_fields(
                        &projected_schema,
                        &req_owned.source_fields,
                        &req_owned.doc_value_fields,
                    );
                    let mut state = SqlScanState::new(
                        unit_owned.index.clone(),
                        scope,
                        sec,
                        projected_schema,
                        &local_req,
                        pushed_query,
                        analyzers,
                    );
                    if req_owned.include_first_page {
                        let (batch, done) = state.next_page_batch(&breakers)?;
                        let bytes = batch.as_ref().map_or(0, RecordBatch::get_array_memory_size);
                        let batches = batch.into_iter().collect();
                        Ok((state, batches, bytes, done))
                    } else {
                        let done = state.is_exhausted();
                        Ok((state, Vec::new(), 0, done))
                    }
                })
                .await;
                match local_res {
                    Ok((state, batches, bytes, done)) => {
                        if done {
                            return Ok(OpenedUnit {
                                cursor: None,
                                batches,
                                bytes,
                                done: true,
                            });
                        }
                        let id = format!(
                            "local-{}",
                            self.local_seq
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        );
                        self.local_contexts
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(id.clone(), Arc::new(Mutex::new(state)));
                        return Ok(OpenedUnit {
                            cursor: Some(ScanCursor {
                                index: unit.index.clone(),
                                shard: unit.shard,
                                node: None,
                                context_id: id,
                            }),
                            batches,
                            bytes,
                            done: false,
                        });
                    }
                    Err(err) => {
                        if !is_retryable_copy_error(&err) {
                            return Err(err);
                        }
                        tried.push(self.me.clone());
                        last_err = Some(err);
                    }
                }
            }

            let body = serde_json::to_vec(&OpenStepBody {
                index: unit.index.clone(),
                shard: unit.shard,
                split: unit.split,
                columns: req.columns.clone(),
                query_dsl: req.query_dsl.clone(),
                multi_value_fields: req.multi_value_fields.clone(),
                source_fields: req.source_fields.clone(),
                doc_value_fields: req.doc_value_fields.clone(),
                limit: req.limit,
                page_rows: req.page_rows,
                max_page_bytes: req.max_page_bytes,
                include_first_page: req.include_first_page,
            })
            .map_err(|e| QuorixError::Internal {
                reason: format!("failed to encode SQL open step: {e}"),
                caused_by: None,
            })?;

            let candidates = self.candidate_nodes(unit, &tried);
            if candidates.is_empty() {
                return Err(last_err.unwrap_or_else(|| QuorixError::NoShardAvailable {
                    reason: format!(
                        "no in-sync copy available for [{}][{}]",
                        unit.index, unit.shard
                    ),
                }));
            }
            for node in candidates {
                tried.push(node.clone());
                match self.call_step(&node, SqlStepKind::Open, body.clone()).await {
                    Ok((ipc, ctx_id, done)) => {
                        let bytes = ipc.len();
                        let batches = if req.include_first_page {
                            decode_ipc_page(&ipc)?.1
                        } else {
                            Vec::new()
                        };
                        let cursor = if done {
                            None
                        } else {
                            Some(ScanCursor {
                                index: unit.index.clone(),
                                shard: unit.shard,
                                node: Some(node),
                                context_id: ctx_id.ok_or_else(|| QuorixError::Internal {
                                    reason: "SQL open step omitted context header".to_owned(),
                                    caused_by: None,
                                })?,
                            })
                        };
                        return Ok(OpenedUnit {
                            cursor,
                            batches,
                            bytes,
                            done,
                        });
                    }
                    Err(err) => {
                        if !is_retryable_copy_error(&err) {
                            return Err(err);
                        }
                        last_err = Some(err);
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| QuorixError::NoShardAvailable {
                reason: format!(
                    "no in-sync copy answered for [{}][{}]",
                    unit.index, unit.shard
                ),
            }))
        })
    }

    fn next_page<'a>(
        &'a self,
        cursor: &'a ScanCursor,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, QuorixResult<ScanPage>> {
        Box::pin(async move {
            cancel.check()?;
            if cursor.node.is_none() {
                let state = self
                    .local_contexts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&cursor.context_id)
                    .cloned()
                    .ok_or_else(|| QuorixError::ResourceNotFound {
                        resource_type: "sql_scan_context".to_owned(),
                        resource_id: cursor.context_id.clone(),
                        reason: format!("local scan context [{}] not found", cursor.context_id),
                    })?;
                let breakers = Arc::clone(&self.breakers);
                let (batch, done) = run_on_search_pool(&self.engine, move || {
                    state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .next_page_batch(&breakers)
                })
                .await?;
                if done {
                    self.local_contexts
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&cursor.context_id);
                }
                let bytes = batch.as_ref().map_or(0, RecordBatch::get_array_memory_size);
                return Ok(ScanPage {
                    batches: batch.into_iter().collect(),
                    bytes,
                    done,
                });
            }
            let node = cursor.node.as_ref().expect("checked above");
            let body = serde_json::to_vec(&PageStepBody {
                context_id: cursor.context_id.clone(),
            })
            .map_err(|e| QuorixError::Internal {
                reason: format!("failed to encode SQL page step: {e}"),
                caused_by: None,
            })?;
            let (ipc, _, done) = self.call_step(node, SqlStepKind::Page, body).await?;
            let bytes = ipc.len();
            let (_, batches) = decode_ipc_page(&ipc)?;
            Ok(ScanPage {
                batches,
                bytes,
                done,
            })
        })
    }

    fn close_unit<'a>(&'a self, cursor: ScanCursor) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            if cursor.node.is_none() {
                self.local_contexts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&cursor.context_id);
                return;
            }
            let Some(node) = cursor.node else {
                return;
            };
            if !speaks_sql_steps(&self.engine.store.current_state(), &node) {
                return;
            }
            let Ok(body) = serde_json::to_vec(&CloseStepBody {
                context_id: cursor.context_id,
            }) else {
                return;
            };
            let headers = {
                let mut h = self.headers.clone();
                h.push((
                    SQL_STEP_HEADER.to_owned(),
                    SqlStepKind::Close.as_str().to_owned(),
                ));
                h
            };
            let req = NodeHttpRequest {
                method: "POST".to_owned(),
                path: "/_plugins/_sql".to_owned(),
                headers,
                body: Bytes::from(body),
                timeout: Duration::from_secs(5),
                node_identity: self.node_identity,
            };
            let _ = tokio::time::timeout(
                Duration::from_secs(5),
                self.engine.cluster().node_http(&node, req),
            )
            .await;
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn discover_remote_table_schema(
    engine: &Arc<SingleNodeEngine>,
    table: &str,
    units: &[UnitSpec],
    sec: &SecurityContext,
    multi_value_fields: &BTreeSet<String>,
    expose_index_col: bool,
    headers: &[(String, String)],
    node_identity: bool,
    cancel: &CancellationToken,
) -> QuorixResult<SchemaRef> {
    let mut index_schemas: Vec<(String, SchemaRef)> = Vec::new();
    let mut by_index: BTreeMap<String, Vec<&UnitSpec>> = BTreeMap::new();
    for unit in units {
        by_index.entry(unit.index.clone()).or_default().push(unit);
    }
    if by_index.is_empty() {
        return Err(QuorixError::IndexNotFound {
            index: table.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        });
    }

    let state = engine.store.current_state();
    let me = engine.cluster().local_node_id();
    for (index_name, index_units) in by_index {
        let mut got_index = false;
        let mut last_err: Option<QuorixError> = None;

        // Prefer a local unit first if present for this concrete index.
        for unit in &index_units {
            cancel.check()?;
            if unit.node.is_none() {
                let eng = Arc::clone(engine);
                let index = unit.index.clone();
                let shard = unit.shard;
                let split = unit.split;
                let sec_owned = sec.clone();
                let mv_owned = multi_value_fields.clone();
                let schema = run_on_search_pool(engine, move || {
                    let rules = crate::field_rules::FieldRules::for_index(&eng, &sec_owned, &index);
                    let (scope, scoped_sec) =
                        open_unit_scope(&eng, &index, shard, split, &sec_owned)?;
                    Ok(discover_unit_schema(
                        &eng,
                        &index,
                        &scope,
                        &scoped_sec,
                        &rules,
                        &mv_owned,
                    ))
                })
                .await?;
                index_schemas.push((index_name.clone(), schema));
                got_index = true;
                break;
            }
        }

        if !got_index {
            let mut tried: Vec<NodeId> = Vec::new();
            for unit in index_units {
                let Some(ref node) = unit.node else {
                    continue;
                };
                let body = serde_json::to_vec(&SchemaStepBody {
                    index: index_name.clone(),
                    shard: unit.shard,
                    split: unit.split,
                    multi_value_fields: multi_value_fields.clone(),
                })
                .map_err(|e| QuorixError::Internal {
                    reason: format!("failed to encode SQL schema step: {e}"),
                    caused_by: None,
                })?;
                let mut candidates = Vec::new();
                if speaks_sql_steps(&state, node) {
                    candidates.push(node.clone());
                }
                if let Some(meta) = state.index_by_name(&unit.index)
                    && let Some(alloc) = meta.unit_allocation(unit.shard)
                {
                    for alt in &alloc.in_sync {
                        if *alt != me && !candidates.contains(alt) && speaks_sql_steps(&state, alt)
                        {
                            candidates.push(alt.clone());
                        }
                    }
                }
                if candidates.is_empty() && last_err.is_none() {
                    last_err = Some(QuorixError::ServiceUnavailable {
                        reason: format!(
                            "no node running version {} holds an in-sync copy of [{index_name}][{}] for remote SQL/PPL scan",
                            env!("CARGO_PKG_VERSION"),
                            unit.shard
                        ),
                    });
                }
                for cand in candidates {
                    if tried.contains(&cand) {
                        continue;
                    }
                    tried.push(cand.clone());
                    let timeout = cancel
                        .deadline()
                        .map(|d| {
                            d.saturating_duration_since(Instant::now())
                                .min(STEP_CALL_TIMEOUT)
                        })
                        .unwrap_or(STEP_CALL_TIMEOUT)
                        .max(Duration::from_millis(1));
                    let mut h = headers.to_vec();
                    h.push((
                        SQL_STEP_HEADER.to_owned(),
                        SqlStepKind::Schema.as_str().to_owned(),
                    ));
                    let req = NodeHttpRequest {
                        method: "POST".to_owned(),
                        path: "/_plugins/_sql".to_owned(),
                        headers: h,
                        body: Bytes::from(body.clone()),
                        timeout,
                        node_identity,
                    };
                    match tokio::time::timeout(timeout, engine.cluster().node_http(&cand, req))
                        .await
                    {
                        Ok(Ok(resp)) if (200..300).contains(&resp.status) => {
                            let (schema, _) = decode_ipc_page(&resp.body)?;
                            index_schemas.push((index_name.clone(), schema));
                            got_index = true;
                            break;
                        }
                        Ok(Ok(resp)) => {
                            let err = parse_remote_error(resp.status, &resp.body);
                            if !is_retryable_copy_error(&err) {
                                return Err(err);
                            }
                            last_err = Some(err);
                        }
                        Ok(Err(err)) => {
                            if !is_retryable_copy_error(&err) {
                                return Err(err);
                            }
                            last_err = Some(err);
                        }
                        Err(_) => {
                            last_err = Some(QuorixError::Timeout {
                                reason: format!("SQL/PPL schema step timed out on node [{cand}]"),
                            });
                        }
                    }
                }
                if got_index {
                    break;
                }
            }
        }

        if !got_index {
            return Err(last_err.unwrap_or_else(|| QuorixError::NoShardAvailable {
                reason: format!("no in-sync copy answered schema request for [{index_name}]"),
            }));
        }
    }

    let refs: Vec<(&str, SchemaRef)> = index_schemas
        .iter()
        .map(|(name, schema)| (name.as_str(), Arc::clone(schema)))
        .collect();
    discover_merged_schema(&refs, expose_index_col)
}

fn step_headers(headers: &HeaderMap, me: &NodeId) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = forwarded_headers(headers)
        .into_iter()
        .filter(|(name, _)| {
            ![
                "content-type",
                "accept",
                SQL_STEP_HEADER,
                STEP_HEADER,
                PEER_HEADER,
                UNITS_HEADER,
            ]
            .iter()
            .any(|dropped| name.eq_ignore_ascii_case(dropped))
        })
        .collect();
    out.push(("content-type".to_owned(), "application/json".to_owned()));
    out.push((PEER_HEADER.to_owned(), me.as_str().to_owned()));
    out
}

fn header_value<'a>(headers: &'a [(String, String)], key: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn parse_remote_error(status: u16, body: &[u8]) -> QuorixError {
    let (kind, reason) = serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| {
            let err = v.get("error")?;
            let kind = err
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("illegal_argument_exception")
                .to_owned();
            let reason = err
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("remote SQL/PPL scan failed")
                .to_owned();
            Some((kind, reason))
        })
        .unwrap_or_else(|| {
            (
                "service_unavailable_exception".to_owned(),
                String::from_utf8_lossy(body).into_owned(),
            )
        });
    match (status, kind.as_str()) {
        (403, _) | (_, "security_exception") => QuorixError::Forbidden { reason },
        (404, "index_not_found_exception" | "IndexNotFoundException") => {
            QuorixError::IndexNotFound {
                index: reason,
                index_uuid: None,
            }
        }
        (404, _) => QuorixError::ResourceNotFound {
            resource_type: "sql_scan_context".to_owned(),
            resource_id: String::new(),
            reason,
        },
        (408, _) | (_, "timeout_exception") => QuorixError::Timeout { reason },
        (429, _) | (_, "circuit_breaking_exception") => QuorixError::RejectedExecution { reason },
        (_, "task_cancelled_exception") => QuorixError::TaskCancelled { reason },
        (_, "no_shard_available_action_exception") => QuorixError::NoShardAvailable { reason },
        (503, _) | (_, "service_unavailable_exception" | "node_disconnected_exception") => {
            QuorixError::ServiceUnavailable { reason }
        }
        _ => QuorixError::IllegalArgument { reason },
    }
}

static SQL_SCAN_STEPS: std::sync::LazyLock<
    Mutex<std::collections::HashMap<u64, Arc<crate::engine_state::Contexts<SqlScanContext>>>>,
> = std::sync::LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

pub(crate) fn sql_scan_steps(
    engine: &SingleNodeEngine,
) -> Arc<crate::engine_state::Contexts<SqlScanContext>> {
    SQL_SCAN_STEPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(engine.instance_id())
        .or_default()
        .clone()
}

pub(crate) fn sweep_sql_scan_steps(engine_id: u64, now: Instant) {
    let table = SQL_SCAN_STEPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine_id)
        .cloned();
    if let Some(table) = table {
        table.sweep(now);
    }
}

pub(crate) fn release_sql_scan_steps(engine_id: u64) {
    SQL_SCAN_STEPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&engine_id);
}

#[cfg(test)]
mod tests {
    use quorix_common::metadata::{AliasAction, AliasDefinition};
    use quorix_common::{AccessPolicy, DlsFilter, FlsPolicy, IndexRules, Principal, Tenant};

    use super::*;

    #[derive(Debug)]
    struct AllowOnly(BTreeSet<String>);

    impl AccessPolicy for AllowOnly {
        fn allows_cluster(&self, _action: &str) -> bool {
            true
        }

        fn allows_index(&self, _action: &str, names: &[&str]) -> bool {
            names.iter().any(|n| self.0.contains(*n))
        }

        fn index_rules(&self, _names: &[&str]) -> IndexRules {
            IndexRules {
                dls: DlsFilter::Unrestricted,
                fls: FlsPolicy::Unrestricted,
                masking: Vec::new(),
            }
        }

        fn has_rules(&self) -> bool {
            false
        }
    }

    #[test]
    fn resolves_aliases_wildcards_case_rights_and_pins_only_referenced() {
        let engine = crate::new_engine().expect("engine");
        let mapping = br#"{"mappings":{"properties":{"env":{"type":"keyword"}}}}"#;
        engine.create_index("logs-a", mapping).expect("logs-a");
        engine.create_index("logs-b", mapping).expect("logs-b");
        engine.create_index("other", mapping).expect("other");
        engine
            .update_aliases(vec![
                AliasAction::Add {
                    index: "logs-a".to_owned(),
                    alias: "al_prod".to_owned(),
                    definition: AliasDefinition {
                        filter: Some(r#"{"term":{"env":"prod"}}"#.to_owned()),
                        ..AliasDefinition::default()
                    },
                },
                AliasAction::Add {
                    index: "logs-a".to_owned(),
                    alias: "al_stage".to_owned(),
                    definition: AliasDefinition {
                        filter: Some(r#"{"term":{"env":"stage"}}"#.to_owned()),
                        ..AliasDefinition::default()
                    },
                },
                AliasAction::Add {
                    index: "logs-b".to_owned(),
                    alias: "secret_alias".to_owned(),
                    definition: AliasDefinition::default(),
                },
            ])
            .expect("aliases");

        let admin = SecurityContext::unrestricted();
        let wrong_case = resolve_sql_table_expr(&engine, "LOGS-A", &admin);
        assert!(matches!(wrong_case, Err(QuorixError::IndexNotFound { .. })));

        let or_aliases =
            resolve_sql_table_expr(&engine, "al_prod,al_stage", &admin).expect("or aliases");
        assert_eq!(or_aliases.indices, vec!["logs-a"]);
        assert_eq!(or_aliases.filters_for("logs-a").len(), 2);

        let excl = resolve_sql_table_expr(&engine, "logs-*,-logs-b", &admin).expect("excl");
        assert_eq!(excl.indices, vec!["logs-a"]);

        let resolved_date = crate::index_date_math::resolve_list("<logs-{now/d{yyyy.MM.dd}}>", 0)
            .expect("date math");
        assert_eq!(resolved_date, "logs-1970.01.01");

        let reader = SecurityContext::new(Principal::new("reader"), Tenant::Global, 1)
            .with_access(Arc::new(AllowOnly(BTreeSet::from(["logs-a".to_owned()]))));
        assert!(matches!(
            resolve_sql_table_expr(&engine, "logs-b", &reader),
            Err(QuorixError::Forbidden { .. })
        ));
        assert!(matches!(
            resolve_sql_table_expr(&engine, "secret_alias", &reader),
            Err(QuorixError::Forbidden { .. })
        ));
        let wc = resolve_sql_table_expr(&engine, "logs-*", &reader).expect("wildcard");
        assert_eq!(wc.indices, vec!["logs-a"]);

        let (scope, _) = engine.open_sql_tables(&wc, &reader).expect("open scope");
        assert_eq!(scope.indices, vec!["logs-a"]);

        let secret_only = SecurityContext::new(Principal::new("none"), Tenant::Global, 1)
            .with_access(Arc::new(AllowOnly(BTreeSet::new())));
        assert!(matches!(
            resolve_sql_table_expr(&engine, "logs-*", &secret_only),
            Err(QuorixError::Forbidden { .. })
        ));
    }

    #[test]
    fn remote_unit_derives_source_fields_from_own_schema() {
        let mut sf_meta = std::collections::HashMap::new();
        sf_meta.insert("quorix.field_type".to_owned(), "scaled_float".to_owned());
        let mut hf_meta = std::collections::HashMap::new();
        hf_meta.insert("quorix.field_type".to_owned(), "half_float".to_owned());
        let projected = Arc::new(Schema::new(vec![
            Field::new("price", DataType::Float64, true).with_metadata(sf_meta),
            Field::new("temp", DataType::Float64, true).with_metadata(hf_meta),
            Field::new("other", DataType::Float64, true),
        ]));

        // Coordinator merged scaled_float + double -> sent empty source_fields & doc_value_fields.
        let derived = derive_unit_source_fields(&projected, &BTreeSet::new(), &BTreeSet::new());
        assert!(derived.contains("price"));
        assert!(derived.contains("temp"));
        assert!(!derived.contains("other"));

        // Explicit doc_value_fields keep doc values; coordinator source_fields are additive.
        let derived_dv = derive_unit_source_fields(
            &projected,
            &BTreeSet::from(["extra".to_owned()]),
            &BTreeSet::from(["temp".to_owned()]),
        );
        assert!(derived_dv.contains("price"));
        assert!(derived_dv.contains("extra"));
        assert!(!derived_dv.contains("temp"));
    }
}
