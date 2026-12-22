//! Typed OpenSearch 3.10.1 request and response DTOs for `_reindex`, `_update_by_query`,
//! and `_delete_by_query`.
//!
//! Strictly zero `sonic_rs::Value` / `serde_json::Value` DOM allocations: raw query and document
//! `_source` payloads are carried as raw JSON strings.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::tasks::TaskStatus;

/// OpenSearch canonical action name for `_reindex`.
pub const ACTION_REINDEX: &str = "indices:data/write/reindex";

/// OpenSearch canonical action name for `_update_by_query`.
pub const ACTION_UPDATE_BY_QUERY: &str = "indices:data/write/update/byquery";

/// OpenSearch canonical action name for `_delete_by_query`.
pub const ACTION_DELETE_BY_QUERY: &str = "indices:data/write/delete/byquery";

/// Default batch/scroll size for by-query operations.
pub const DEFAULT_SCROLL_SIZE: usize = 1_000;

/// Default scroll keep-alive duration sent to remote OpenSearch servers.
pub const DEFAULT_SCROLL_KEEP_ALIVE: &str = "5m";

/// Conflict handling policy for `_reindex`, `_update_by_query`, and `_delete_by_query`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictsPolicy {
    /// Abort on the first version conflict and return it in `failures` (OpenSearch default).
    #[default]
    Abort,
    /// Count version conflicts in `version_conflicts` and continue processing remaining docs.
    Proceed,
}

/// Write operation type for destination documents during `_reindex`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpType {
    /// Upsert/overwrite existing document (OpenSearch default).
    #[default]
    Index,
    /// Fail with a version conflict if the document already exists.
    Create,
}

/// Slice specification: explicit positive slice count or `"auto"` matching source shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlicesSpec {
    /// Automatically match the source shard count (bounded by `max_auto_slices`).
    Auto,
    /// Explicit number of slices (must be >= 1).
    Count(usize),
}

impl Serialize for SlicesSpec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Count(n) => serializer.serialize_u64(*n as u64),
        }
    }
}

impl<'de> Deserialize<'de> for SlicesSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SlicesVisitor;

        impl serde::de::Visitor<'_> for SlicesVisitor {
            type Value = SlicesSpec;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a positive integer or \"auto\"")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.eq_ignore_ascii_case("auto") {
                    Ok(SlicesSpec::Auto)
                } else {
                    v.parse::<usize>()
                        .map(SlicesSpec::Count)
                        .map_err(|_| E::custom(format!("invalid slices value [{v}]")))
                }
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                usize::try_from(v)
                    .map(SlicesSpec::Count)
                    .map_err(|_| E::custom(format!("slices value [{v}] overflows usize")))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                if v < 1 {
                    return Err(E::custom(format!(
                        "slices must be a positive integer or \"auto\", got [{v}]"
                    )));
                }
                usize::try_from(v)
                    .map(SlicesSpec::Count)
                    .map_err(|_| E::custom(format!("slices value [{v}] overflows usize")))
            }
        }

        deserializer.deserialize_any(SlicesVisitor)
    }
}

/// Deterministic slice partition descriptor (`id` in `0..max`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceRef {
    /// Zero-based slice identifier.
    pub id: usize,
    /// Total number of slices.
    pub max: usize,
}

impl SliceRef {
    /// Returns `true` when `id < max && max > 0`.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.max > 0 && self.id < self.max
    }
}

/// Remote OpenSearch HTTP source configuration for `_reindex`.
///
/// [`fmt::Debug`] deliberately redacts `username`, `password`, and `headers` values so
/// credentials never leak into logs or error diagnostics.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSourceConfig {
    /// Base URL of the remote OpenSearch cluster (e.g. `"http://127.0.0.1:9200"`).
    pub host: String,
    /// Optional HTTP Basic Auth username (never logged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub username: Option<String>,
    /// Optional HTTP Basic Auth password (never logged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub password: Option<String>,
    /// Optional socket read/write timeout in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket_timeout_ms: Option<u64>,
    /// Optional TCP connect timeout in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connect_timeout_ms: Option<u64>,
    /// Optional extra HTTP request headers (values redacted in `Debug`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
}

impl RemoteSourceConfig {
    /// Creates a minimal remote source pointing at `host`.
    #[must_use]
    pub fn new(host: impl Into<String>) -> Self {
        Self {
            host: host.into(),
            username: None,
            password: None,
            socket_timeout_ms: None,
            connect_timeout_ms: None,
            headers: BTreeMap::new(),
        }
    }
}

impl fmt::Debug for RemoteSourceConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteSourceConfig")
            .field("host", &self.host)
            .field("username", &self.username.as_ref().map(|_| "[REDACTED]"))
            .field("password", &self.password.as_ref().map(|_| "[REDACTED]"))
            .field("socket_timeout_ms", &self.socket_timeout_ms)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("headers_count", &self.headers.len())
            .finish()
    }
}

/// Source specification for `_reindex`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReindexSource {
    /// One or more source index names.
    #[serde(default)]
    pub index: Vec<String>,
    /// Optional raw JSON query body (e.g. `{"term":{"status":"active"}}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_json: Option<String>,
    /// Optional batch/scroll page size override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,
    /// Optional explicit single slice selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice: Option<SliceRef>,
    /// Optional remote OpenSearch HTTP source configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote: Option<RemoteSourceConfig>,
    /// Optional routing key filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Optional `_source` field inclusion list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_fields: Option<Vec<String>>,
}

/// Destination specification for `_reindex`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexDest {
    /// Destination index name.
    pub index: String,
    /// Write operation type (`index` or `create`).
    #[serde(default)]
    pub op_type: OpType,
    /// Optional version type (e.g. `"external"`, `"internal"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_type: Option<String>,
    /// Optional routing override for destination writes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Optional ingest pipeline name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pipeline: Option<String>,
}

impl ReindexDest {
    /// Creates a destination targeting `index` with default `op_type = index`.
    #[must_use]
    pub fn new(index: impl Into<String>) -> Self {
        Self {
            index: index.into(),
            op_type: OpType::Index,
            version_type: None,
            routing: None,
            pipeline: None,
        }
    }
}

/// Typed request payload for `POST /_reindex`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReindexRequest {
    /// Source index(es) and optional remote/query configuration.
    pub source: ReindexSource,
    /// Destination index configuration.
    pub dest: ReindexDest,
    /// Conflict handling policy (`abort` or `proceed`).
    #[serde(default)]
    pub conflicts: ConflictsPolicy,
    /// Optional cap on total documents processed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_docs: Option<u64>,
    /// Optional batch/scroll size (overrides `source.size` when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,
    /// Optional slicing specification (`"auto"` or positive integer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slices: Option<SlicesSpec>,
    /// Optional rate limit in requests (documents) per second (`<= 0` means unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_per_second: Option<f64>,
    /// When `false`, register task in `TaskRegistry` and return `{"task": "<node>:<id>"}`.
    #[serde(default = "default_true")]
    pub wait_for_completion: bool,
    /// Optional Painless script source (reserved hook).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_source: Option<String>,
    /// Optional script language (defaults to `"painless"` when a script is supplied).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_lang: Option<String>,
    /// Optional routing override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Whether to refresh the destination index when finished.
    #[serde(default)]
    pub refresh: bool,
    /// Scroll keep-alive duration for remote sources (default `"5m"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scroll: Option<String>,
}

/// Typed request payload for `POST /{index}/_update_by_query`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateByQueryRequest {
    /// Target index names.
    pub indices: Vec<String>,
    /// Optional raw JSON query body matching documents to update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_json: Option<String>,
    /// Optional Painless script source (reserved hook).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_source: Option<String>,
    /// Optional script language.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_lang: Option<String>,
    /// Conflict handling policy (`abort` or `proceed`).
    #[serde(default)]
    pub conflicts: ConflictsPolicy,
    /// Optional cap on total documents processed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_docs: Option<u64>,
    /// Optional batch/scroll size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,
    /// Optional slicing specification (`"auto"` or positive integer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slices: Option<SlicesSpec>,
    /// Optional rate limit in requests (documents) per second (`<= 0` means unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_per_second: Option<f64>,
    /// When `false`, register task in `TaskRegistry` and return `{"task": "<node>:<id>"}`.
    #[serde(default = "default_true")]
    pub wait_for_completion: bool,
    /// Optional routing filter/override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Whether to refresh target indices when finished.
    #[serde(default)]
    pub refresh: bool,
}

/// Typed request payload for `POST /{index}/_delete_by_query`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeleteByQueryRequest {
    /// Target index names.
    pub indices: Vec<String>,
    /// Optional raw JSON query body matching documents to delete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_json: Option<String>,
    /// Conflict handling policy (`abort` or `proceed`).
    #[serde(default)]
    pub conflicts: ConflictsPolicy,
    /// Optional cap on total documents processed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_docs: Option<u64>,
    /// Optional batch/scroll size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,
    /// Optional slicing specification (`"auto"` or positive integer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slices: Option<SlicesSpec>,
    /// Optional rate limit in requests (documents) per second (`<= 0` means unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_per_second: Option<f64>,
    /// When `false`, register task in `TaskRegistry` and return `{"task": "<node>:<id>"}`.
    #[serde(default = "default_true")]
    pub wait_for_completion: bool,
    /// Optional routing filter/override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Whether to refresh target indices when finished.
    #[serde(default)]
    pub refresh: bool,
}

const fn default_true() -> bool {
    true
}

/// Retry counters in OpenSearch 3.10.1 by-query responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ByQueryRetries {
    /// Bulk retry count.
    pub bulk: u64,
    /// Search retry count.
    pub search: u64,
}

/// Cause details nested inside a [`ByQueryFailure`] entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByQueryFailureCause {
    /// OpenSearch exception type (e.g. `"version_conflict_engine_exception"`).
    #[serde(rename = "type")]
    pub cause_type: String,
    /// Human-readable error message.
    pub reason: String,
}

/// Individual document failure entry in a by-query response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByQueryFailure {
    /// Index containing the failed document.
    pub index: String,
    /// Document identifier.
    pub id: String,
    /// Structured error cause.
    pub cause: ByQueryFailureCause,
    /// HTTP status code associated with this failure (e.g. `409`).
    pub status: u16,
}

impl ByQueryFailure {
    /// Creates a `409 version_conflict_engine_exception` failure entry.
    #[must_use]
    pub fn version_conflict(
        index: impl Into<String>,
        id: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            index: index.into(),
            id: id.into(),
            cause: ByQueryFailureCause {
                cause_type: "version_conflict_engine_exception".to_owned(),
                reason: reason.into(),
            },
            status: 409,
        }
    }
}

/// Per-slice summary breakdown included in [`ByQueryResponse::slices`] when sliced.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SliceExecutionSummary {
    /// Slice id (`0..max`).
    pub slice_id: usize,
    /// Total number of slices.
    pub max: usize,
    /// Documents matched/scanned in this slice.
    pub total: u64,
    /// Documents updated in this slice.
    pub updated: u64,
    /// Documents created in this slice.
    pub created: u64,
    /// Documents deleted in this slice.
    pub deleted: u64,
    /// Batches processed in this slice.
    pub batches: u64,
    /// Version conflicts encountered in this slice.
    pub version_conflicts: u64,
    /// No-op updates in this slice.
    pub noops: u64,
    /// Time spent throttled by this slice in milliseconds.
    pub throttled_millis: u64,
    /// Effective rate limit (`-1.0` when unlimited).
    pub requests_per_second: f32,
    /// Remaining throttle sleep in milliseconds.
    pub throttled_until_millis: u64,
}

/// Exact OpenSearch 3.10.1 response envelope for `_reindex`, `_update_by_query`,
/// and `_delete_by_query`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ByQueryResponse {
    /// Total execution time in milliseconds.
    pub took: u64,
    /// Whether the request timed out before finishing.
    pub timed_out: bool,
    /// Total documents matched/targeted.
    pub total: u64,
    /// Documents updated.
    pub updated: u64,
    /// Documents created.
    pub created: u64,
    /// Documents deleted.
    pub deleted: u64,
    /// Number of scroll/scan batches processed.
    pub batches: u64,
    /// Number of version conflicts encountered.
    pub version_conflicts: u64,
    /// Number of no-op updates.
    pub noops: u64,
    /// Bulk and search retry counts.
    pub retries: ByQueryRetries,
    /// Total time spent sleeping due to throttling in milliseconds.
    pub throttled_millis: u64,
    /// Effective throttle rate (`-1.0` when unlimited).
    pub requests_per_second: f32,
    /// Remaining throttle sleep in milliseconds.
    pub throttled_until_millis: u64,
    /// Failures encountered (e.g. version conflict when `conflicts = abort`).
    pub failures: Vec<ByQueryFailure>,
    /// Optional per-slice breakdown populated when executed with multiple slices.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slices: Vec<SliceExecutionSummary>,
}

impl Default for ByQueryResponse {
    fn default() -> Self {
        Self {
            took: 0,
            timed_out: false,
            total: 0,
            updated: 0,
            created: 0,
            deleted: 0,
            batches: 0,
            version_conflicts: 0,
            noops: 0,
            retries: ByQueryRetries::default(),
            throttled_millis: 0,
            requests_per_second: -1.0,
            throttled_until_millis: 0,
            failures: Vec::new(),
            slices: Vec::new(),
        }
    }
}

impl ByQueryResponse {
    /// Projects this response's progress counters into a [`TaskStatus`] snapshot.
    #[must_use]
    pub fn to_task_status(&self) -> TaskStatus {
        TaskStatus {
            total: self.total,
            updated: self.updated,
            created: self.created,
            deleted: self.deleted,
            batches: self.batches,
            version_conflicts: self.version_conflicts,
            noops: self.noops,
            retries: crate::tasks::TaskRetries {
                bulk: self.retries.bulk,
                search: self.retries.search,
            },
            throttled_millis: self.throttled_millis,
            requests_per_second: self.requests_per_second,
            throttled_until_millis: self.throttled_until_millis,
            message: None,
        }
    }
}

/// Immediate response returned when `wait_for_completion = false`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskSubmittedResponse {
    /// Canonical `"{node}:{id}"` task identifier registered in `TaskRegistry`.
    pub task: String,
}

/// Outcome returned by [`crate::by_query::ByQueryService`] operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ByQueryExecutionResult {
    /// Synchronous completion (`wait_for_completion = true`).
    Completed(ByQueryResponse),
    /// Asynchronous task submission (`wait_for_completion = false`).
    Task(TaskSubmittedResponse),
}

/// Document representation flowing between scan/remote-scroll and write stages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByQuerySourceDoc {
    /// Source (or rewritten destination) index name.
    pub index: String,
    /// Document identifier.
    pub id: String,
    /// Optional routing key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Optional sequence number for optimistic concurrency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq_no: Option<u64>,
    /// Optional primary term for optimistic concurrency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_term: Option<u64>,
    /// Optional document version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u64>,
    /// Raw JSON `_source` payload (no DOM allocation).
    pub source_json: String,
}

/// Write operation applied to each document during execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByQueryWriteOp {
    /// Upsert/index document into destination (reindex `op_type: index` or update).
    Index,
    /// Create document strictly failing on conflict if it already exists (`op_type: create`).
    Create,
    /// Update existing document in place (`_update_by_query`).
    Update,
    /// Delete existing document (`_delete_by_query`).
    Delete,
}

/// Outcome of applying a single [`ByQueryWriteOp`] to a backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ByQueryWriteOutcome {
    /// A new document was created.
    Created,
    /// An existing document was updated.
    Updated,
    /// An existing document was deleted.
    Deleted,
    /// Document required no modification.
    Noop,
    /// Optimistic concurrency or `op_type: create` conflict occurred.
    VersionConflict {
        /// Conflict diagnostic message.
        reason: String,
    },
}

/// Batch returned by [`crate::by_query::ByQueryIndexBackend::scan_batch`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ByQueryScanBatch {
    /// Documents in this page.
    pub docs: Vec<ByQuerySourceDoc>,
    /// Total matching documents known by the backend for this scan/slice.
    pub total: u64,
    /// Opaque continuation cursor (`None` when exhausted).
    pub next_cursor: Option<String>,
}
