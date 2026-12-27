//! Asynchronous search service (`_plugins/_async_search`, 8 ops parity) with
//! `wait_for_completion_timeout`, incremental partial snapshots, bounded TTL storage,
//! and `TaskRegistry` cancellation integration.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks) and zero
//! `sonic_rs::Value` / `serde_json::Value` DOM allocation.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use hashbrown::HashMap;
use quorix_common::{
    CancellationToken, QuorixError, QuorixResult, SecurityContext, wildcard_match,
};
use quorix_index::SegmentReader;
use quorix_query::{AnalyzerRegistry, TotalHitsRelation, TrackTotalHits};
use serde::{Deserialize, Serialize};

use crate::coordinator::LocalSearchCoordinator;
use crate::request::{SearchRequest, SortSpec};
use crate::response::{
    ExactNumber, FieldValue, ScoreExplanation, SearchHitDocument, SearchResponse, SortValue,
};
use crate::snapshot_registry::{ClockFn, parse_keep_alive, system_now_ms};
use crate::sort::{SortCandidate, compare_candidates, effective_sort_specs};
use crate::tasks::{ACTION_SEARCH, TASK_TYPE_TRANSPORT, TaskOwner, TaskRegistry, TaskSpec};

/// Default `wait_for_completion_timeout` for `submit` (`1s`).
pub const DEFAULT_WAIT_FOR_COMPLETION_TIMEOUT_MS: u64 = 1_000;

/// Default `keep_alive` TTL for stored async search responses (`5d`).
pub const DEFAULT_ASYNC_KEEP_ALIVE_MS: u64 = 5 * 86_400_000;

/// Default `batched_reduce_size` for incremental partial segment reduction (`512`).
pub const DEFAULT_BATCHED_REDUCE_SIZE: usize = 512;

/// Default maximum number of concurrently stored async search entries.
pub const DEFAULT_MAX_STORED_RESPONSES: usize = 100;

/// Default maximum total bytes retained in [`AsyncSearchStore`] (`100 MiB`).
pub const DEFAULT_MAX_STORED_BYTES: u64 = 100 * 1024 * 1024;

/// Configuration limits and defaults for [`AsyncSearchStore`] and [`AsyncSearchService`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncSearchConfig {
    /// Maximum number of stored async search entries (running + completed).
    pub max_stored_responses: usize,
    /// Maximum total estimated bytes retained across all stored responses.
    pub max_stored_bytes: u64,
    /// Default `wait_for_completion_timeout` in milliseconds when omitted.
    pub default_wait_for_completion_timeout_ms: u64,
    /// Default `keep_alive` TTL in milliseconds when omitted.
    pub default_keep_alive_ms: u64,
    /// Default `batched_reduce_size` controlling how many segments trigger a partial snapshot.
    pub default_batched_reduce_size: usize,
}

impl Default for AsyncSearchConfig {
    fn default() -> Self {
        Self {
            max_stored_responses: DEFAULT_MAX_STORED_RESPONSES,
            max_stored_bytes: DEFAULT_MAX_STORED_BYTES,
            default_wait_for_completion_timeout_ms: DEFAULT_WAIT_FOR_COMPLETION_TIMEOUT_MS,
            default_keep_alive_ms: DEFAULT_ASYNC_KEEP_ALIVE_MS,
            default_batched_reduce_size: DEFAULT_BATCHED_REDUCE_SIZE,
        }
    }
}

impl AsyncSearchConfig {
    /// Overrides `max_stored_responses`.
    #[must_use]
    pub const fn with_max_stored_responses(mut self, max: usize) -> Self {
        self.max_stored_responses = max;
        self
    }

    /// Overrides `max_stored_bytes`.
    #[must_use]
    pub const fn with_max_stored_bytes(mut self, max_bytes: u64) -> Self {
        self.max_stored_bytes = max_bytes;
        self
    }

    /// Overrides `default_wait_for_completion_timeout_ms`.
    #[must_use]
    pub const fn with_default_wait_for_completion_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.default_wait_for_completion_timeout_ms = timeout_ms;
        self
    }

    /// Overrides `default_keep_alive_ms`.
    #[must_use]
    pub const fn with_default_keep_alive_ms(mut self, keep_alive_ms: u64) -> Self {
        self.default_keep_alive_ms = keep_alive_ms;
        self
    }

    /// Overrides `default_batched_reduce_size`.
    #[must_use]
    pub const fn with_default_batched_reduce_size(mut self, size: usize) -> Self {
        self.default_batched_reduce_size = size;
        self
    }
}

/// Shard-level failure entry inside [`AsyncSearchShards`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncSearchShardFailure {
    /// Shard ordinal (segment index within the local shard).
    pub shard: usize,
    /// Target index name.
    pub index: String,
    /// Error message explaining why the shard failed.
    pub reason: String,
}

/// OpenSearch `_shards` summary reported by async search responses and status endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AsyncSearchShards {
    /// Total number of shards/segments targeted by this search.
    pub total: usize,
    /// Number of shards/segments completed successfully so far.
    pub successful: usize,
    /// Number of shards/segments skipped.
    pub skipped: usize,
    /// Number of shards/segments that failed.
    pub failed: usize,
    /// Per-shard failure details (omitted when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<AsyncSearchShardFailure>,
}

/// Serializable `hits.total` DTO.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AsyncSearchTotalHits {
    /// Matching document count.
    pub value: u64,
    /// Relation (`"eq"` or `"gte"`).
    pub relation: String,
}

/// Owned, round-trippable sort value DTO (zero JSON DOM allocation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum AsyncSortValue {
    /// Relevance score (`_score`).
    Score(f32),
    /// Shard-global document ordinal (`_doc`).
    Doc(u32),
    /// Cross-shard document ordinal (`_shard_doc`).
    ShardDoc(i64),
    /// Signed 64-bit integer.
    I64(i64),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Double-precision floating point value.
    F64(f64),
    /// Boolean value.
    Bool(bool),
    /// UTF-8 keyword string.
    Keyword(String),
    /// Missing value.
    Missing,
}

impl From<&SortValue> for AsyncSortValue {
    fn from(value: &SortValue) -> Self {
        match value {
            SortValue::Score(v) => Self::Score(*v),
            SortValue::Doc(v) => Self::Doc(*v),
            SortValue::ShardDoc(v) => Self::ShardDoc(*v),
            SortValue::I64(v) => Self::I64(*v),
            SortValue::U64(v) => Self::U64(*v),
            SortValue::F64(v) => Self::F64(*v),
            SortValue::Bool(v) => Self::Bool(*v),
            SortValue::Keyword(v) => Self::Keyword(v.clone()),
            SortValue::Missing => Self::Missing,
        }
    }
}

impl From<&AsyncSortValue> for SortValue {
    fn from(value: &AsyncSortValue) -> Self {
        match value {
            AsyncSortValue::Score(v) => Self::Score(*v),
            AsyncSortValue::Doc(v) => Self::Doc(*v),
            AsyncSortValue::ShardDoc(v) => Self::ShardDoc(*v),
            AsyncSortValue::I64(v) => Self::I64(*v),
            AsyncSortValue::U64(v) => Self::U64(*v),
            AsyncSortValue::F64(v) => Self::F64(*v),
            AsyncSortValue::Bool(v) => Self::Bool(*v),
            AsyncSortValue::Keyword(v) => Self::Keyword(v.clone()),
            AsyncSortValue::Missing => Self::Missing,
        }
    }
}

/// Owned, round-trippable Doc Values field entry DTO.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum AsyncFieldValue {
    /// Signed 64-bit integer.
    I64(i64),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Double-precision floating point value.
    F64(f64),
    /// Boolean value.
    Bool(bool),
    /// UTF-8 keyword string.
    Keyword(String),
    /// Geographic point.
    GeoPoint {
        /// Latitude in degrees.
        lat: f64,
        /// Longitude in degrees.
        lon: f64,
    },
    /// Planar point.
    XyPoint {
        /// X coordinate.
        x: f64,
        /// Y coordinate.
        y: f64,
    },
    /// Nested array value.
    Array(Vec<AsyncFieldValue>),
    /// Structured object value.
    Object(BTreeMap<String, AsyncFieldValue>),
}

impl From<&FieldValue> for AsyncFieldValue {
    fn from(value: &FieldValue) -> Self {
        match value {
            FieldValue::I64(v) => Self::I64(*v),
            FieldValue::U64(v) => Self::U64(*v),
            FieldValue::F64(v) => Self::F64(*v),
            FieldValue::Bool(v) => Self::Bool(*v),
            FieldValue::Keyword(v) => Self::Keyword(v.clone()),
            FieldValue::GeoPoint { lat, lon } => Self::GeoPoint {
                lat: *lat,
                lon: *lon,
            },
            FieldValue::XyPoint { x, y } => Self::XyPoint { x: *x, y: *y },
            FieldValue::Array(items) => Self::Array(items.iter().map(Self::from).collect()),
            FieldValue::Object(map) => Self::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), Self::from(v)))
                    .collect(),
            ),
            FieldValue::Map(entries) => Self::Object(
                entries
                    .iter()
                    .map(|(k, v)| (k.clone(), Self::from(v)))
                    .collect(),
            ),
        }
    }
}

/// Round-trippable score explanation tree DTO.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsyncScoreExplanation {
    /// Numeric value computed at this node.
    pub value: ExactNumber,
    /// Human-readable description.
    pub description: String,
    /// Child contribution nodes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<AsyncScoreExplanation>,
}

/// The `double` that prints the same digits as `value`.
fn shortest(value: f32) -> ExactNumber {
    ExactNumber::Double(value.to_string().parse().unwrap_or(f64::from(value)))
}

impl From<&ScoreExplanation> for AsyncScoreExplanation {
    fn from(exp: &ScoreExplanation) -> Self {
        Self {
            value: exp.exact.unwrap_or_else(|| shortest(exp.value)),
            description: exp.description.clone(),
            details: exp.details.iter().map(Self::from).collect(),
        }
    }
}

/// Serializable single hit entry inside [`AsyncSearchHits`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsyncSearchHit {
    /// Target index name.
    #[serde(rename = "_index")]
    pub index: String,
    /// Document `_id`.
    #[serde(rename = "_id")]
    pub id: String,
    /// Relevance score (`None` when omitted).
    #[serde(rename = "_score", default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    /// Projected UTF-8 JSON `_source` string (zero DOM allocation).
    #[serde(rename = "_source", default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Sort keys for this hit.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sort: Vec<AsyncSortValue>,
    /// Requested Doc Values / stored fields.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Vec<AsyncFieldValue>>,
    /// Score explanation when requested with `explain: true`.
    #[serde(
        rename = "_explanation",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub explanation: Option<AsyncScoreExplanation>,
}

impl From<&SearchHitDocument> for AsyncSearchHit {
    fn from(hit: &SearchHitDocument) -> Self {
        let source = hit
            .source
            .as_ref()
            .map(|b| String::from_utf8_lossy(b).into_owned());
        let sort = hit.sort.iter().map(AsyncSortValue::from).collect();
        let fields = hit
            .fields
            .iter()
            .map(|(k, vals)| (k.clone(), vals.iter().map(AsyncFieldValue::from).collect()))
            .collect();
        let explanation = hit.explanation.as_ref().map(AsyncScoreExplanation::from);
        Self {
            index: hit.index.clone(),
            id: hit.id.clone(),
            score: hit.score,
            source,
            sort,
            fields,
            explanation,
        }
    }
}

/// Serializable `hits` envelope inside [`AsyncSearchPayload`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AsyncSearchHits {
    /// Total matching hit count and relation.
    pub total: AsyncSearchTotalHits,
    /// Maximum relevance score among matching hits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_score: Option<f32>,
    /// Winning hits slice.
    #[serde(default)]
    pub hits: Vec<AsyncSearchHit>,
}

/// Full or partial search payload embedded in [`AsyncSearchResponse`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AsyncSearchPayload {
    /// Elapsed wall-clock time in milliseconds.
    pub took: u64,
    /// Whether execution timed out.
    pub timed_out: bool,
    /// Shard completion progress.
    #[serde(rename = "_shards")]
    pub shards: AsyncSearchShards,
    /// Matching hits snapshot.
    pub hits: AsyncSearchHits,
}

/// OpenSearch 3.10.1 `_plugins/_async_search` submit request.
#[derive(Debug, Clone)]
pub struct AsyncSearchSubmitRequest {
    /// Underlying single-shard search request.
    pub search: SearchRequest,
    /// Time in milliseconds to wait inline before returning `is_running: true`.
    pub wait_for_completion_timeout_ms: u64,
    /// Whether to persist the response in [`AsyncSearchStore`] when it completes inline.
    pub keep_on_completion: bool,
    /// TTL duration in milliseconds for storing the async search response.
    pub keep_alive_ms: u64,
    /// Number of completed segments per partial snapshot flush (`default = 512`).
    pub batched_reduce_size: usize,
    /// Whether to attach partial response snapshots as segments finish.
    pub keep_partial: bool,
}

impl AsyncSearchSubmitRequest {
    /// Creates an async search submit request with OpenSearch 3.10.1 defaults:
    /// `wait_for_completion_timeout = 1s`, `keep_on_completion = false`,
    /// `keep_alive = 5d`, `batched_reduce_size = 512`, `keep_partial = true`.
    #[must_use]
    pub const fn new(search: SearchRequest) -> Self {
        Self {
            search,
            wait_for_completion_timeout_ms: DEFAULT_WAIT_FOR_COMPLETION_TIMEOUT_MS,
            keep_on_completion: false,
            keep_alive_ms: DEFAULT_ASYNC_KEEP_ALIVE_MS,
            batched_reduce_size: DEFAULT_BATCHED_REDUCE_SIZE,
            keep_partial: true,
        }
    }

    /// Sets `wait_for_completion_timeout` from milliseconds.
    #[must_use]
    pub const fn with_wait_for_completion_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.wait_for_completion_timeout_ms = timeout_ms;
        self
    }

    /// Sets `wait_for_completion_timeout` from an OpenSearch duration string (e.g. `"500ms"`).
    pub fn with_wait_for_completion_timeout(mut self, raw: &str) -> QuorixResult<Self> {
        self.wait_for_completion_timeout_ms = parse_duration_allowing_zero(raw)?;
        Ok(self)
    }

    /// Sets `keep_on_completion`.
    #[must_use]
    pub const fn with_keep_on_completion(mut self, keep: bool) -> Self {
        self.keep_on_completion = keep;
        self
    }

    /// Sets `keep_alive` TTL from milliseconds.
    #[must_use]
    pub const fn with_keep_alive_ms(mut self, keep_alive_ms: u64) -> Self {
        self.keep_alive_ms = keep_alive_ms;
        self
    }

    /// Sets `keep_alive` TTL from an OpenSearch duration string (e.g. `"10m"`, `"5d"`).
    pub fn with_keep_alive(mut self, raw: &str) -> QuorixResult<Self> {
        self.keep_alive_ms = parse_keep_alive(raw)?;
        Ok(self)
    }

    /// Sets `batched_reduce_size`.
    #[must_use]
    pub const fn with_batched_reduce_size(mut self, size: usize) -> Self {
        self.batched_reduce_size = size;
        self
    }

    /// Sets whether partial response snapshots are emitted as segments complete.
    #[must_use]
    pub const fn with_keep_partial(mut self, keep_partial: bool) -> Self {
        self.keep_partial = keep_partial;
        self
    }
}

/// OpenSearch 3.10.1 response DTO for `POST /_plugins/_async_search` and
/// `GET /_plugins/_async_search/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsyncSearchResponse {
    /// Async search identifier (`None` only for inline completion with `keep_on_completion = false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// `true` if the payload reflects only a subset of target shards/segments.
    pub is_partial: bool,
    /// `true` while the background search is still executing.
    pub is_running: bool,
    /// Start timestamp in Unix epoch milliseconds.
    pub start_time_in_millis: u64,
    /// Expiration timestamp in Unix epoch milliseconds.
    pub expiration_time_in_millis: u64,
    /// Completion timestamp in Unix epoch milliseconds (`None` while running).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_time_in_millis: Option<u64>,
    /// Full or partial search payload (`None` if omitted or failed before any shard finished).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<AsyncSearchPayload>,
    /// Error description if execution failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// OpenSearch 3.10.1 lightweight status DTO for `GET /_plugins/_async_search/status/{id}`
/// (intentionally omits the full `hits` payload).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncSearchStatusResponse {
    /// Async search identifier.
    pub id: String,
    /// `true` while the background search is still executing.
    pub is_running: bool,
    /// `true` if the search has not yet completed all shards/segments.
    pub is_partial: bool,
    /// Start timestamp in Unix epoch milliseconds.
    pub start_time_in_millis: u64,
    /// Expiration timestamp in Unix epoch milliseconds.
    pub expiration_time_in_millis: u64,
    /// HTTP-style completion status code (`200` on success; `None` while running).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_status: Option<u16>,
    /// Shard completion progress.
    #[serde(rename = "_shards")]
    pub shards: AsyncSearchShards,
}

/// OpenSearch 3.10.1 response DTO for `DELETE /_plugins/_async_search/{id}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncSearchDeleteResponse {
    /// Always `true` when the async search was deleted (and cancelled if running).
    pub acknowledged: bool,
}

/// Per-node statistics for `GET /_plugins/_async_search/stats/{node_id}`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AsyncSearchNodeStats {
    /// Currently running background async searches on this node.
    pub running_current: usize,
    /// Total async searches submitted on this node that entered background execution.
    pub running_total: u64,
    /// Total async searches completed successfully on this node.
    pub completed_total: u64,
    /// Total async searches that failed on this node.
    pub failed_total: u64,
    /// Total async searches cancelled via `delete` on this node.
    pub cancelled_total: u64,
    /// Total entries currently retained in [`AsyncSearchStore`] (running + completed).
    pub stored_responses: usize,
    /// Estimated total bytes currently retained in [`AsyncSearchStore`].
    pub stored_bytes: u64,
    /// Completed responses currently persisted in [`AsyncSearchStore`].
    pub persisted_responses: usize,
    /// Cumulative number of expired entries evicted by TTL sweeps.
    pub evicted_expired: u64,
}

/// OpenSearch 3.10.1 response DTO for `GET /_plugins/_async_search/stats`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AsyncSearchStatsResponse {
    /// Currently running background async searches across matched nodes.
    pub running_current: usize,
    /// Total entries currently retained across matched nodes.
    pub stored_responses: usize,
    /// Estimated total bytes currently retained across matched nodes.
    pub stored_bytes: u64,
    /// Completed responses currently persisted across matched nodes.
    pub persisted_responses: usize,
    /// Cumulative number of expired entries evicted across matched nodes.
    pub evicted_expired: u64,
    /// Per-node breakdown keyed by node id.
    #[serde(default)]
    pub nodes: BTreeMap<String, AsyncSearchNodeStats>,
}

/// Summary returned by [`AsyncSearchStore::sweep_expired`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AsyncSearchSweepResult {
    /// Number of expired entries removed.
    pub evicted_entries: usize,
    /// Estimated bytes freed by removing expired entries.
    pub freed_bytes: u64,
}

struct AsyncSearchCompletion {
    signal: Mutex<bool>,
    cvar: Condvar,
}

impl AsyncSearchCompletion {
    fn new() -> Self {
        Self {
            signal: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn mark_done(&self) {
        if let Ok(mut done) = self.signal.lock() {
            *done = true;
            self.cvar.notify_all();
        }
    }

    fn wait_timeout(&self, timeout: Duration) -> bool {
        let Ok(guard) = self.signal.lock() else {
            return true;
        };
        if *guard {
            return true;
        }
        if timeout.is_zero() {
            return false;
        }
        let deadline = Instant::now().checked_add(timeout);
        let mut current = guard;
        while !*current {
            let remaining = match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    dl.duration_since(now)
                }
                None => timeout,
            };
            match self.cvar.wait_timeout(current, remaining) {
                Ok((next, _)) => current = next,
                Err(poisoned) => current = poisoned.into_inner().0,
            }
        }
        true
    }
}

struct StoredAsyncEntry {
    id: String,
    owner: TaskOwner,
    task_id: Option<String>,
    cancel_token: Option<CancellationToken>,
    completion: Arc<AsyncSearchCompletion>,
    is_running: bool,
    is_partial: bool,
    start_time_in_millis: u64,
    keep_alive_ms: u64,
    expiration_time_in_millis: u64,
    completion_time_in_millis: Option<u64>,
    completion_status: Option<u16>,
    shards: AsyncSearchShards,
    response: Option<AsyncSearchPayload>,
    error: Option<String>,
    accounted_bytes: u64,
}

impl StoredAsyncEntry {
    fn to_response(&self) -> AsyncSearchResponse {
        AsyncSearchResponse {
            id: Some(self.id.clone()),
            is_partial: self.is_partial,
            is_running: self.is_running,
            start_time_in_millis: self.start_time_in_millis,
            expiration_time_in_millis: self.expiration_time_in_millis,
            completion_time_in_millis: self.completion_time_in_millis,
            response: self.response.clone(),
            error: self.error.clone(),
        }
    }

    fn to_status(&self) -> AsyncSearchStatusResponse {
        AsyncSearchStatusResponse {
            id: self.id.clone(),
            is_running: self.is_running,
            is_partial: self.is_partial,
            start_time_in_millis: self.start_time_in_millis,
            expiration_time_in_millis: self.expiration_time_in_millis,
            completion_status: self.completion_status,
            shards: self.shards.clone(),
        }
    }
}

struct StoreInner {
    entries: HashMap<String, StoredAsyncEntry>,
    stored_bytes: u64,
    next_seq: u64,
    running_total: u64,
    completed_total: u64,
    failed_total: u64,
    cancelled_total: u64,
    evicted_expired: u64,
}

/// Bounded, TTL-backed in-memory store for async search entries and partial snapshots.
pub struct AsyncSearchStore {
    config: AsyncSearchConfig,
    clock: ClockFn,
    inner: Mutex<StoreInner>,
}

impl std::fmt::Debug for AsyncSearchStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (count, bytes) = self
            .inner
            .lock()
            .map(|g| (g.entries.len(), g.stored_bytes))
            .unwrap_or((0, 0));
        f.debug_struct("AsyncSearchStore")
            .field("config", &self.config)
            .field("stored_responses", &count)
            .field("stored_bytes", &bytes)
            .finish()
    }
}

struct RemovedAsyncEntry {
    task_id: Option<String>,
    cancel_token: Option<CancellationToken>,
    completion: Arc<AsyncSearchCompletion>,
    was_running: bool,
}

impl AsyncSearchStore {
    /// Creates a new store using the system wall clock.
    #[must_use]
    pub fn new(config: AsyncSearchConfig) -> Self {
        Self::with_clock(config, Arc::new(system_now_ms))
    }

    /// Creates a new store with an injectable millisecond clock for deterministic TTL tests.
    #[must_use]
    pub fn with_clock(config: AsyncSearchConfig, clock: ClockFn) -> Self {
        Self {
            config,
            clock,
            inner: Mutex::new(StoreInner {
                entries: HashMap::new(),
                stored_bytes: 0,
                next_seq: 1,
                running_total: 0,
                completed_total: 0,
                failed_total: 0,
                cancelled_total: 0,
                evicted_expired: 0,
            }),
        }
    }

    /// Returns the store configuration limits.
    #[must_use]
    pub const fn config(&self) -> &AsyncSearchConfig {
        &self.config
    }

    /// Returns the current timestamp in milliseconds from the store clock.
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        (self.clock)()
    }

    /// Returns the number of currently stored entries (including un-swept expired ones).
    #[must_use]
    pub fn stored_count(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    /// Returns the estimated bytes currently retained in the store.
    #[must_use]
    pub fn stored_bytes(&self) -> u64 {
        self.inner.lock().map(|g| g.stored_bytes).unwrap_or(0)
    }

    /// Deterministically evicts all entries whose `expiration_time_in_millis <= now_ms`.
    #[must_use]
    pub fn sweep_expired(&self, now_ms: u64) -> AsyncSearchSweepResult {
        let Ok(mut inner) = self.lock_inner() else {
            return AsyncSearchSweepResult::default();
        };
        sweep_store_locked(&mut inner, now_ms)
    }

    /// Allocates a new opaque async search id.
    fn next_id_locked(inner: &mut StoreInner, now_ms: u64) -> String {
        let seq = inner.next_seq;
        inner.next_seq = inner.next_seq.wrapping_add(1);
        format!("as_{now_ms:x}_{seq:x}")
    }

    /// Inserts a completed response into the store, sweeping expired entries first and returning
    /// [`QuorixError::CircuitBreaking`] (HTTP `429`) if count or byte capacity would be exceeded.
    #[allow(clippy::too_many_arguments)]
    fn insert_completed(
        &self,
        owner: TaskOwner,
        start_ms: u64,
        done_ms: u64,
        keep_alive_ms: u64,
        payload: AsyncSearchPayload,
    ) -> QuorixResult<AsyncSearchResponse> {
        let now = self.now_ms();
        let entry_bytes = estimate_payload_bytes(&payload);
        let mut inner = self.lock_inner()?;
        sweep_store_locked(&mut inner, now);
        check_capacity(&inner, &self.config, 1, entry_bytes)?;

        let id = Self::next_id_locked(&mut inner, start_ms);
        let expiration_ms = start_ms.saturating_add(keep_alive_ms);
        let shards = payload.shards.clone();
        let completion = Arc::new(AsyncSearchCompletion::new());
        completion.mark_done();

        let entry = StoredAsyncEntry {
            id: id.clone(),
            owner,
            task_id: None,
            cancel_token: None,
            completion,
            is_running: false,
            is_partial: false,
            start_time_in_millis: start_ms,
            keep_alive_ms,
            expiration_time_in_millis: expiration_ms,
            completion_time_in_millis: Some(done_ms),
            completion_status: Some(200),
            shards,
            response: Some(payload),
            error: None,
            accounted_bytes: entry_bytes,
        };
        let resp = entry.to_response();
        inner.stored_bytes = inner.stored_bytes.saturating_add(entry_bytes);
        inner.completed_total = inner.completed_total.saturating_add(1);
        inner.entries.insert(id, entry);
        Ok(resp)
    }

    /// Registers an in-flight background async search entry with optional initial partial payload.
    #[allow(clippy::too_many_arguments)]
    fn insert_running(
        &self,
        owner: TaskOwner,
        task_id: String,
        cancel_token: CancellationToken,
        completion: Arc<AsyncSearchCompletion>,
        start_ms: u64,
        keep_alive_ms: u64,
        shards: AsyncSearchShards,
        partial_payload: Option<AsyncSearchPayload>,
    ) -> QuorixResult<AsyncSearchResponse> {
        let now = self.now_ms();
        let entry_bytes = partial_payload
            .as_ref()
            .map_or(BASE_ENTRY_OVERHEAD_BYTES, estimate_payload_bytes);
        let mut inner = self.lock_inner()?;
        sweep_store_locked(&mut inner, now);
        check_capacity(&inner, &self.config, 1, entry_bytes)?;

        let id = Self::next_id_locked(&mut inner, start_ms);
        let expiration_ms = start_ms.saturating_add(keep_alive_ms);

        let entry = StoredAsyncEntry {
            id: id.clone(),
            owner,
            task_id: Some(task_id),
            cancel_token: Some(cancel_token),
            completion,
            is_running: true,
            is_partial: true,
            start_time_in_millis: start_ms,
            keep_alive_ms,
            expiration_time_in_millis: expiration_ms,
            completion_time_in_millis: None,
            completion_status: None,
            shards,
            response: partial_payload,
            error: None,
            accounted_bytes: entry_bytes,
        };
        let resp = entry.to_response();
        inner.stored_bytes = inner.stored_bytes.saturating_add(entry_bytes);
        inner.running_total = inner.running_total.saturating_add(1);
        inner.entries.insert(id, entry);
        Ok(resp)
    }

    fn update_partial(&self, id: &str, payload: AsyncSearchPayload) {
        let now = self.now_ms();
        let Ok(mut inner) = self.lock_inner() else {
            return;
        };
        sweep_store_locked(&mut inner, now);
        let new_bytes = estimate_payload_bytes(&payload);
        let Some(entry) = inner.entries.get(id) else {
            return;
        };
        if !entry.is_running {
            return;
        }
        let old_bytes = entry.accounted_bytes;
        let projected = inner
            .stored_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_bytes);
        if projected > self.config.max_stored_bytes {
            // Keep running metadata without growing past `max_stored_bytes`.
            if let Some(entry_mut) = inner.entries.get_mut(id) {
                entry_mut.shards = payload.shards;
            }
            return;
        }
        if let Some(entry_mut) = inner.entries.get_mut(id) {
            entry_mut.shards = payload.shards.clone();
            entry_mut.response = Some(payload);
            entry_mut.accounted_bytes = new_bytes;
            inner.stored_bytes = projected;
        }
    }

    fn finish_running_ok(&self, id: &str, done_ms: u64, payload: AsyncSearchPayload) {
        let now = self.now_ms();
        let Ok(mut inner) = self.lock_inner() else {
            return;
        };
        sweep_store_locked(&mut inner, now);
        let new_bytes = estimate_payload_bytes(&payload);
        let Some(old_bytes) = inner.entries.get(id).map(|e| e.accounted_bytes) else {
            return;
        };
        let projected = inner
            .stored_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_bytes);
        if projected > self.config.max_stored_bytes {
            let Some(entry) = inner.entries.get_mut(id) else {
                return;
            };
            entry.is_running = false;
            entry.is_partial = true;
            entry.completion_time_in_millis = Some(done_ms);
            entry.completion_status = Some(429);
            entry.shards = payload.shards;
            entry.response = None;
            entry.error = Some(format!(
                "async search response exceeded max_stored_bytes ({})",
                self.config.max_stored_bytes
            ));
            entry.accounted_bytes = BASE_ENTRY_OVERHEAD_BYTES;
            let completion = Arc::clone(&entry.completion);
            let _ = entry;
            inner.stored_bytes = inner
                .stored_bytes
                .saturating_sub(old_bytes)
                .saturating_add(BASE_ENTRY_OVERHEAD_BYTES);
            inner.failed_total = inner.failed_total.saturating_add(1);
            completion.mark_done();
            return;
        }

        let Some(entry) = inner.entries.get_mut(id) else {
            return;
        };
        entry.is_running = false;
        entry.is_partial = false;
        entry.completion_time_in_millis = Some(done_ms);
        entry.completion_status = Some(200);
        entry.shards = payload.shards.clone();
        entry.response = Some(payload);
        entry.error = None;
        entry.accounted_bytes = new_bytes;
        let completion = Arc::clone(&entry.completion);
        let _ = entry;
        inner.stored_bytes = projected;
        inner.completed_total = inner.completed_total.saturating_add(1);
        completion.mark_done();
    }

    fn finish_running_err(
        &self,
        id: &str,
        done_ms: u64,
        err: &QuorixError,
        shards: AsyncSearchShards,
    ) {
        let now = self.now_ms();
        let Ok(mut inner) = self.lock_inner() else {
            return;
        };
        sweep_store_locked(&mut inner, now);
        let status_code = error_status_code(err);
        let msg = err.to_string();
        let err_bytes = BASE_ENTRY_OVERHEAD_BYTES.saturating_add(msg.len() as u64);
        let Some(old_bytes) = inner.entries.get(id).map(|e| e.accounted_bytes) else {
            return;
        };
        if let Some(entry) = inner.entries.get_mut(id) {
            entry.is_running = false;
            entry.is_partial = true;
            entry.completion_time_in_millis = Some(done_ms);
            entry.completion_status = Some(status_code);
            entry.shards = shards;
            entry.error = Some(msg);
            entry.response = None;
            entry.accounted_bytes = err_bytes;
            let completion = Arc::clone(&entry.completion);
            let _ = entry;
            inner.stored_bytes = inner
                .stored_bytes
                .saturating_sub(old_bytes)
                .saturating_add(err_bytes);
            if matches!(err, QuorixError::TaskCancelled { .. }) {
                inner.cancelled_total = inner.cancelled_total.saturating_add(1);
            } else {
                inner.failed_total = inner.failed_total.saturating_add(1);
            }
            completion.mark_done();
        }
    }

    fn remove_entry(&self, id: &str, sec: &SecurityContext) -> QuorixResult<RemovedAsyncEntry> {
        let now = self.now_ms();
        let mut inner = self.lock_inner()?;
        sweep_store_locked(&mut inner, now);
        let Some(entry) = inner.entries.get(id) else {
            return Err(async_search_not_found(id));
        };
        if !entry.owner.can_cancel(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to delete async search [{id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }
        let Some(removed) = inner.entries.remove(id) else {
            return Err(async_search_not_found(id));
        };
        inner.stored_bytes = inner.stored_bytes.saturating_sub(removed.accounted_bytes);
        if removed.is_running {
            inner.cancelled_total = inner.cancelled_total.saturating_add(1);
        }
        Ok(RemovedAsyncEntry {
            task_id: removed.task_id,
            cancel_token: removed.cancel_token,
            completion: removed.completion,
            was_running: removed.is_running,
        })
    }

    fn node_stats(&self) -> AsyncSearchNodeStats {
        let now = self.now_ms();
        let Ok(mut inner) = self.lock_inner() else {
            return AsyncSearchNodeStats::default();
        };
        sweep_store_locked(&mut inner, now);
        let running_current = inner.entries.values().filter(|e| e.is_running).count();
        let stored_responses = inner.entries.len();
        let persisted_responses = stored_responses.saturating_sub(running_current);
        AsyncSearchNodeStats {
            running_current,
            running_total: inner.running_total,
            completed_total: inner.completed_total,
            failed_total: inner.failed_total,
            cancelled_total: inner.cancelled_total,
            stored_responses,
            stored_bytes: inner.stored_bytes,
            persisted_responses,
            evicted_expired: inner.evicted_expired,
        }
    }

    fn lock_inner(&self) -> QuorixResult<MutexGuard<'_, StoreInner>> {
        self.inner.lock().map_err(|_| QuorixError::Internal {
            reason: "AsyncSearchStore mutex poisoned".to_owned(),
            caused_by: None,
        })
    }
}

fn check_capacity(
    inner: &StoreInner,
    config: &AsyncSearchConfig,
    additional_entries: usize,
    additional_bytes: u64,
) -> QuorixResult<()> {
    let next_count = inner.entries.len().saturating_add(additional_entries);
    if next_count > config.max_stored_responses {
        return Err(QuorixError::CircuitBreaking {
            reason: format!(
                "async search store response limit exceeded: [{next_count}] > [{}]",
                config.max_stored_responses
            ),
            bytes_wanted: next_count as u64,
            bytes_limit: config.max_stored_responses as u64,
            durability: Some("TRANSIENT".to_owned()),
        });
    }
    let next_bytes = inner.stored_bytes.saturating_add(additional_bytes);
    if next_bytes > config.max_stored_bytes {
        return Err(QuorixError::CircuitBreaking {
            reason: format!(
                "async search store byte limit exceeded: [{next_bytes}] > [{}]",
                config.max_stored_bytes
            ),
            bytes_wanted: next_bytes,
            bytes_limit: config.max_stored_bytes,
            durability: Some("TRANSIENT".to_owned()),
        });
    }
    Ok(())
}

fn sweep_store_locked(inner: &mut StoreInner, now_ms: u64) -> AsyncSearchSweepResult {
    let expired_ids: Vec<String> = inner
        .entries
        .iter()
        .filter(|(_, entry)| !entry.is_running && entry.expiration_time_in_millis <= now_ms)
        .map(|(id, _)| id.clone())
        .collect();

    let mut result = AsyncSearchSweepResult::default();
    for id in expired_ids {
        if let Some(entry) = inner.entries.remove(&id) {
            inner.stored_bytes = inner.stored_bytes.saturating_sub(entry.accounted_bytes);
            inner.evicted_expired = inner.evicted_expired.saturating_add(1);
            result.evicted_entries += 1;
            result.freed_bytes = result.freed_bytes.saturating_add(entry.accounted_bytes);
        }
    }
    result
}

const BASE_ENTRY_OVERHEAD_BYTES: u64 = 128;

fn estimate_payload_bytes(payload: &AsyncSearchPayload) -> u64 {
    let mut total = BASE_ENTRY_OVERHEAD_BYTES;
    for failure in &payload.shards.failures {
        total = total
            .saturating_add(failure.index.len() as u64)
            .saturating_add(failure.reason.len() as u64)
            .saturating_add(16);
    }
    for hit in &payload.hits.hits {
        total = total
            .saturating_add(hit.index.len() as u64)
            .saturating_add(hit.id.len() as u64)
            .saturating_add(hit.source.as_ref().map_or(0, |s| s.len() as u64))
            .saturating_add((hit.sort.len() as u64).saturating_mul(16))
            .saturating_add((hit.fields.len() as u64).saturating_mul(32))
            .saturating_add(32);
    }
    total
}

enum WorkerOutcome {
    Ok {
        done_ms: u64,
        payload: AsyncSearchPayload,
    },
    Err {
        done_ms: u64,
        err: QuorixError,
        shards: AsyncSearchShards,
    },
}

struct SharedWorkerState {
    id_slot: Mutex<Option<String>>,
    latest_partial: Mutex<Option<AsyncSearchPayload>>,
    shards: Mutex<AsyncSearchShards>,
    outcome: Mutex<Option<WorkerOutcome>>,
    completion: Arc<AsyncSearchCompletion>,
    deleted: Mutex<bool>,
}

/// Service implementing all 8 OpenSearch 3.10.1 `_plugins/_async_search` operations on top of
/// [`LocalSearchCoordinator`], [`TaskRegistry`], and [`AsyncSearchStore`].
pub struct AsyncSearchService {
    coordinator: LocalSearchCoordinator,
    tasks: Arc<TaskRegistry>,
    store: Arc<AsyncSearchStore>,
    clock: ClockFn,
    inline_completed: AtomicU64,
}

impl std::fmt::Debug for AsyncSearchService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncSearchService")
            .field("node_id", &self.tasks.node_id())
            .field("store", &self.store)
            .field(
                "inline_completed",
                &self.inline_completed.load(AtomicOrdering::Relaxed),
            )
            .finish()
    }
}

impl AsyncSearchService {
    /// Creates a new async search service using the system wall clock.
    #[must_use]
    pub fn new(
        coordinator: LocalSearchCoordinator,
        tasks: Arc<TaskRegistry>,
        config: AsyncSearchConfig,
    ) -> Self {
        let clock: ClockFn = Arc::new(system_now_ms);
        Self::with_clock(coordinator, tasks, config, clock)
    }

    /// Creates a new async search service with an injectable millisecond clock.
    #[must_use]
    pub fn with_clock(
        coordinator: LocalSearchCoordinator,
        tasks: Arc<TaskRegistry>,
        config: AsyncSearchConfig,
        clock: ClockFn,
    ) -> Self {
        let store = Arc::new(AsyncSearchStore::with_clock(config, Arc::clone(&clock)));
        Self {
            coordinator,
            tasks,
            store,
            clock,
            inline_completed: AtomicU64::new(0),
        }
    }

    /// Returns a reference to the underlying [`AsyncSearchStore`].
    #[must_use]
    pub fn store(&self) -> &Arc<AsyncSearchStore> {
        &self.store
    }

    /// Returns a reference to the underlying [`TaskRegistry`].
    #[must_use]
    pub fn tasks(&self) -> &Arc<TaskRegistry> {
        &self.tasks
    }

    /// Implements `POST /_plugins/_async_search` and `POST /{index}/_plugins/_async_search`.
    pub fn submit(
        &self,
        segments: Vec<Arc<dyn SegmentReader>>,
        req: AsyncSearchSubmitRequest,
        analyzers: Arc<AnalyzerRegistry>,
        sec: &SecurityContext,
    ) -> QuorixResult<AsyncSearchResponse> {
        // Validate pagination window and batched reduce size upfront before spawning work.
        let k = req.search.from.saturating_add(req.search.size);
        if k > req.search.max_result_window {
            return Err(QuorixError::IllegalArgument {
                reason: crate::coordinator::result_window_message(req.search.max_result_window, k),
            });
        }
        if req.batched_reduce_size == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "batched_reduce_size must be > 0".to_owned(),
            });
        }

        let start_ms = (self.clock)();
        let total_shards = segments.len();
        let initial_shards = AsyncSearchShards {
            total: total_shards,
            successful: 0,
            skipped: 0,
            failed: 0,
            failures: Vec::new(),
        };

        let mut task_spec = TaskSpec::new(ACTION_SEARCH)
            .with_type(TASK_TYPE_TRANSPORT)
            .with_description(format!(
                "async_search indices[{}], size[{}], from[{}]",
                req.search.index_name, req.search.size, req.search.from
            ))
            .with_target_indices(vec![req.search.index_name.clone()]);
        if !req.search.index_name.is_empty() {
            task_spec = task_spec.with_header("indices", req.search.index_name.clone());
        }

        let task_guard = self.tasks.register(task_spec, sec);
        let task_id = task_guard.task_id().to_owned();
        let cancel_token = task_guard.token().clone();
        let owner = TaskOwner::from_security(sec, vec![req.search.index_name.clone()]);

        let shared = Arc::new(SharedWorkerState {
            id_slot: Mutex::new(None),
            latest_partial: Mutex::new(None),
            shards: Mutex::new(initial_shards.clone()),
            outcome: Mutex::new(None),
            completion: Arc::new(AsyncSearchCompletion::new()),
            deleted: Mutex::new(false),
        });

        let coordinator = self.coordinator.clone();
        let store = Arc::clone(&self.store);
        let clock = Arc::clone(&self.clock);
        let worker_shared = Arc::clone(&shared);
        let worker_sec = sec.clone();
        let worker_search = req.search;
        let worker_cancel = cancel_token.clone();
        let batched_reduce_size = req.batched_reduce_size;
        let keep_partial = req.keep_partial;

        let spawn_res = thread::Builder::new()
            .name("quorix-async-search".to_owned())
            .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
            .spawn(move || {
                // Move TaskGuard into worker so it stays registered until completion/cancel.
                let _guard = task_guard;
                let wall_start = Instant::now();
                let mut acc = SegmentAccumulator::new(&worker_search, total_shards);
                let mut final_err: Option<QuorixError> = None;

                if segments.is_empty() {
                    if let Err(err) = worker_cancel.check() {
                        final_err = Some(err);
                    }
                } else {
                    for (seg_idx, seg) in segments.into_iter().enumerate() {
                        if let Err(err) = worker_cancel.check() {
                            final_err = Some(err);
                            break;
                        }

                        let mut seg_req = worker_search.clone();
                        seg_req.from = 0;
                        seg_req.size = k;

                        match coordinator.search(
                            &[seg],
                            &seg_req,
                            &analyzers,
                            &worker_sec,
                            worker_cancel.clone(),
                        ) {
                            Ok(resp) => {
                                acc.push_segment(seg_idx, resp);
                                if keep_partial
                                    && ((seg_idx + 1) % batched_reduce_size == 0
                                        || seg_idx + 1 < total_shards)
                                {
                                    let partial_payload = acc.build_payload(
                                        &worker_search,
                                        wall_start.elapsed().as_millis() as u64,
                                    );
                                    if let Ok(mut sh) = worker_shared.shards.lock() {
                                        *sh = partial_payload.shards.clone();
                                    }
                                    if let Ok(mut p) = worker_shared.latest_partial.lock() {
                                        *p = Some(partial_payload.clone());
                                    }
                                    let maybe_id =
                                        worker_shared.id_slot.lock().ok().and_then(|g| g.clone());
                                    if let Some(id) = maybe_id {
                                        store.update_partial(&id, partial_payload);
                                    }
                                }
                            }
                            Err(err) => {
                                if matches!(
                                    err,
                                    QuorixError::TaskCancelled { .. } | QuorixError::Timeout { .. }
                                ) {
                                    final_err = Some(err);
                                    break;
                                }
                                acc.push_failure(seg_idx, &worker_search.index_name, &err);
                                if final_err.is_none() {
                                    final_err = Some(err);
                                }
                            }
                        }
                    }
                }

                let done_ms = (clock)();
                let is_deleted = worker_shared.deleted.lock().map(|g| *g).unwrap_or(false);
                if is_deleted {
                    worker_shared.completion.mark_done();
                    return;
                }

                let maybe_id = worker_shared.id_slot.lock().ok().and_then(|g| g.clone());
                let outcome = if let Some(err) = final_err {
                    let shards = acc.shards.clone();
                    if let Ok(mut sh) = worker_shared.shards.lock() {
                        *sh = shards.clone();
                    }
                    if let Some(id) = maybe_id {
                        store.finish_running_err(&id, done_ms, &err, shards.clone());
                    }
                    WorkerOutcome::Err {
                        done_ms,
                        err,
                        shards,
                    }
                } else {
                    let payload =
                        acc.build_payload(&worker_search, wall_start.elapsed().as_millis() as u64);
                    if let Ok(mut sh) = worker_shared.shards.lock() {
                        *sh = payload.shards.clone();
                    }
                    if let Some(id) = maybe_id {
                        store.finish_running_ok(&id, done_ms, payload.clone());
                    }
                    WorkerOutcome::Ok { done_ms, payload }
                };

                if let Ok(mut slot) = worker_shared.outcome.lock() {
                    *slot = Some(outcome);
                }
                worker_shared.completion.mark_done();
            });

        if let Err(err) = spawn_res {
            return Err(QuorixError::Internal {
                reason: format!("failed to spawn async search worker thread: {err}"),
                caused_by: None,
            });
        }

        let finished = shared
            .completion
            .wait_timeout(Duration::from_millis(req.wait_for_completion_timeout_ms));

        if finished {
            let outcome = shared.outcome.lock().ok().and_then(|mut g| g.take());
            match outcome {
                Some(WorkerOutcome::Ok { done_ms, payload }) => {
                    if req.keep_on_completion {
                        return self.store.insert_completed(
                            owner,
                            start_ms,
                            done_ms,
                            req.keep_alive_ms,
                            payload,
                        );
                    }
                    self.inline_completed.fetch_add(1, AtomicOrdering::Relaxed);
                    Ok(AsyncSearchResponse {
                        id: None,
                        is_partial: false,
                        is_running: false,
                        start_time_in_millis: start_ms,
                        expiration_time_in_millis: start_ms,
                        completion_time_in_millis: Some(done_ms),
                        response: Some(payload),
                        error: None,
                    })
                }
                Some(WorkerOutcome::Err { err, .. }) => Err(err),
                None => Err(QuorixError::Internal {
                    reason: "async search worker exited without producing a result".to_owned(),
                    caused_by: None,
                }),
            }
        } else {
            // Did not finish within `wait_for_completion_timeout` -> persist running entry.
            let partial = if req.keep_partial {
                shared.latest_partial.lock().ok().and_then(|g| g.clone())
            } else {
                None
            };
            let current_shards = shared
                .shards
                .lock()
                .map(|g| g.clone())
                .unwrap_or(initial_shards);

            let resp = match self.store.insert_running(
                owner,
                task_id.clone(),
                cancel_token.clone(),
                Arc::clone(&shared.completion),
                start_ms,
                req.keep_alive_ms,
                current_shards,
                partial,
            ) {
                Ok(r) => r,
                Err(err) => {
                    // Rejecting with 429: cancel the orphaned worker immediately.
                    if let Ok(mut d) = shared.deleted.lock() {
                        *d = true;
                    }
                    cancel_token.cancel();
                    let _ = self.tasks.cancel_task(&task_id, sec);
                    return Err(err);
                }
            };

            let id = resp.id.clone().unwrap_or_default();
            if let Ok(mut id_slot) = shared.id_slot.lock() {
                *id_slot = Some(id.clone());
            }

            // Close the race window if the worker completed right before `id_slot` was published.
            let late_outcome = shared.outcome.lock().ok().and_then(|mut g| g.take());
            if let Some(outcome) = late_outcome {
                match outcome {
                    WorkerOutcome::Ok { done_ms, payload } => {
                        self.store.finish_running_ok(&id, done_ms, payload);
                    }
                    WorkerOutcome::Err {
                        done_ms,
                        err,
                        shards,
                    } => {
                        self.store.finish_running_err(&id, done_ms, &err, shards);
                    }
                }
                if let Ok(inner) = self.store.lock_inner()
                    && let Some(entry) = inner.entries.get(&id)
                {
                    return Ok(entry.to_response());
                }
            } else if req.keep_partial
                && let Some(latest) = shared.latest_partial.lock().ok().and_then(|g| g.clone())
            {
                self.store.update_partial(&id, latest);
                if let Ok(inner) = self.store.lock_inner()
                    && let Some(entry) = inner.entries.get(&id)
                {
                    return Ok(entry.to_response());
                }
            }

            Ok(resp)
        }
    }

    /// Implements `GET /_plugins/_async_search/{id}` with optional
    /// `wait_for_completion_timeout` and `keep_alive` TTL refresh.
    pub fn get(
        &self,
        id: &str,
        wait_for_completion_timeout_ms: Option<u64>,
        keep_alive_override: Option<&str>,
        sec: &SecurityContext,
    ) -> QuorixResult<AsyncSearchResponse> {
        let override_ms = match keep_alive_override {
            Some(raw) => Some(parse_keep_alive(raw)?),
            None => None,
        };

        let (completion, is_running) = {
            let now = self.store.now_ms();
            let mut inner = self.store.lock_inner()?;
            sweep_store_locked(&mut inner, now);
            let Some(entry) = inner.entries.get_mut(id) else {
                return Err(async_search_not_found(id));
            };
            if !entry.owner.can_view(sec) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "principal [{}] in tenant [{:?}] is not authorized to access async search [{id}]",
                        sec.principal.username, sec.tenant
                    ),
                });
            }
            if let Some(ms) = override_ms {
                entry.keep_alive_ms = ms;
                entry.expiration_time_in_millis = now.saturating_add(ms);
            }
            (Arc::clone(&entry.completion), entry.is_running)
        };

        if is_running && let Some(wait_ms) = wait_for_completion_timeout_ms {
            let _ = completion.wait_timeout(Duration::from_millis(wait_ms));
        }

        let now = self.store.now_ms();
        let mut inner = self.store.lock_inner()?;
        sweep_store_locked(&mut inner, now);
        let Some(entry) = inner.entries.get(id) else {
            return Err(async_search_not_found(id));
        };
        if !entry.owner.can_view(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to access async search [{id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }
        Ok(entry.to_response())
    }

    /// Implements `GET /_plugins/_async_search/status/{id}` (lightweight status without `hits`).
    pub fn status(
        &self,
        id: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<AsyncSearchStatusResponse> {
        let now = self.store.now_ms();
        let mut inner = self.store.lock_inner()?;
        sweep_store_locked(&mut inner, now);
        let Some(entry) = inner.entries.get(id) else {
            return Err(async_search_not_found(id));
        };
        if !entry.owner.can_view(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to view async search status [{id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }
        Ok(entry.to_status())
    }

    /// Implements `DELETE /_plugins/_async_search/{id}`: immediately cancels any in-flight
    /// `TaskRegistry` task AND removes the stored entry from [`AsyncSearchStore`].
    pub fn delete(
        &self,
        id: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<AsyncSearchDeleteResponse> {
        let removed = self.store.remove_entry(id, sec)?;
        if let Some(tok) = removed.cancel_token {
            tok.cancel();
        }
        if removed.was_running
            && let Some(tid) = removed.task_id
        {
            // Best-effort task registry cancel (task may have just exited concurrently).
            let _ = self.tasks.cancel_task(&tid, sec);
        }
        removed.completion.mark_done();
        Ok(AsyncSearchDeleteResponse { acknowledged: true })
    }

    /// Implements `GET /_plugins/_async_search/stats`.
    #[must_use]
    pub fn stats(&self) -> AsyncSearchStatsResponse {
        self.stats_for_nodes(&[])
    }

    /// Implements `GET /_plugins/_async_search/stats/{node_id}` (supports `_local`, `_all`, wildcards).
    #[must_use]
    pub fn stats_for_nodes(&self, node_patterns: &[String]) -> AsyncSearchStatsResponse {
        let node_id = self.tasks.node_id();
        let matched = node_patterns.is_empty()
            || node_patterns
                .iter()
                .any(|p| p == "_local" || p == "_all" || wildcard_match(p, node_id));
        if !matched {
            return AsyncSearchStatsResponse::default();
        }
        let node_stats = self.store.node_stats();
        let mut nodes = BTreeMap::new();
        let top_running = node_stats.running_current;
        let top_stored = node_stats.stored_responses;
        let top_bytes = node_stats.stored_bytes;
        let top_persisted = node_stats.persisted_responses;
        let top_evicted = node_stats.evicted_expired;
        nodes.insert(node_id.to_owned(), node_stats);
        AsyncSearchStatsResponse {
            running_current: top_running,
            stored_responses: top_stored,
            stored_bytes: top_bytes,
            persisted_responses: top_persisted,
            evicted_expired: top_evicted,
            nodes,
        }
    }
}

struct SegmentAccumulator {
    shards: AsyncSearchShards,
    total_matched: u64,
    any_gte: bool,
    max_score: Option<f32>,
    sort_specs: Vec<SortSpec>,
    entries: Vec<(SortCandidate, AsyncSearchHit)>,
}

impl SegmentAccumulator {
    fn new(search: &SearchRequest, total_shards: usize) -> Self {
        Self {
            shards: AsyncSearchShards {
                total: total_shards,
                successful: 0,
                skipped: 0,
                failed: 0,
                failures: Vec::new(),
            },
            total_matched: 0,
            any_gte: false,
            max_score: None,
            sort_specs: effective_sort_specs(&search.sort),
            entries: Vec::new(),
        }
    }

    fn push_segment(&mut self, segment_index: usize, resp: SearchResponse) {
        self.shards.successful += 1;
        self.total_matched = self.total_matched.saturating_add(resp.total_hits.value);
        if matches!(resp.total_hits.relation, TotalHitsRelation::Gte) {
            self.any_gte = true;
        }
        if let Some(ms) = resp.max_score {
            self.max_score = Some(self.max_score.map_or(ms, |cur| cur.max(ms)));
        }
        for hit in &resp.hits {
            let cand = SortCandidate {
                segment_index,
                doc_id: hit.doc_id,
                score: hit.score.unwrap_or(0.0),
                sort_keys: hit.sort.clone(),
                rescore_trace: None,
            };
            self.entries.push((cand, AsyncSearchHit::from(hit)));
        }
    }

    fn push_failure(&mut self, shard: usize, index: &str, err: &QuorixError) {
        self.shards.failed += 1;
        self.shards.failures.push(AsyncSearchShardFailure {
            shard,
            index: index.to_owned(),
            reason: err.to_string(),
        });
    }

    fn build_payload(&self, search: &SearchRequest, took: u64) -> AsyncSearchPayload {
        let mut sorted: Vec<(usize, &SortCandidate)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, (c, _))| (i, c))
            .collect();
        sorted.sort_by(|(_, a), (_, b)| compare_candidates(a, b, &self.sort_specs));

        let hits: Vec<AsyncSearchHit> = sorted
            .into_iter()
            .skip(search.from)
            .take(search.size)
            .map(|(i, _)| self.entries[i].1.clone())
            .collect();

        let (total_value, relation) = match search.track_total_hits {
            TrackTotalHits::Accurate => {
                (self.total_matched, if self.any_gte { "gte" } else { "eq" })
            }
            TrackTotalHits::Count(cap) => {
                if self.total_matched > cap || self.any_gte {
                    (cap.min(self.total_matched), "gte")
                } else {
                    (self.total_matched, "eq")
                }
            }
        };

        // Ensure deterministic ordering of max_score.
        let max_score = self
            .max_score
            .filter(|ms| ms.partial_cmp(&f32::NEG_INFINITY) == Some(Ordering::Greater));

        AsyncSearchPayload {
            took,
            timed_out: false,
            shards: self.shards.clone(),
            hits: AsyncSearchHits {
                total: AsyncSearchTotalHits {
                    value: total_value,
                    relation: relation.to_owned(),
                },
                max_score,
                hits,
            },
        }
    }
}

fn async_search_not_found(id: &str) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "async_search".to_owned(),
        resource_id: id.to_owned(),
        reason: format!("async search [{id}] was not found"),
    }
}

fn error_status_code(err: &QuorixError) -> u16 {
    match err {
        QuorixError::ResourceNotFound { .. } => 404,
        QuorixError::Forbidden { .. } => 403,
        QuorixError::IllegalArgument { .. } => 400,
        QuorixError::CircuitBreaking { .. } => 429,
        QuorixError::Timeout { .. } => 408,
        QuorixError::TaskCancelled { .. } => 499,
        _ => 500,
    }
}

fn parse_duration_allowing_zero(raw: &str) -> QuorixResult<u64> {
    let trimmed = raw.trim();
    if trimmed == "0" || trimmed == "0ms" || trimmed == "0s" || trimmed == "0m" {
        return Ok(0);
    }
    parse_keep_alive(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_duration_zero_and_units() {
        assert_eq!(parse_duration_allowing_zero("0").unwrap(), 0);
        assert_eq!(parse_duration_allowing_zero("0ms").unwrap(), 0);
        assert_eq!(parse_duration_allowing_zero("250ms").unwrap(), 250);
        assert_eq!(parse_duration_allowing_zero("2s").unwrap(), 2_000);
        assert!(parse_duration_allowing_zero("bad").is_err());
    }
}
