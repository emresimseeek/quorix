use super::*;

/// Default per-shard indexing buffer ceiling (`256 MiB`, i.e. `~64 MiB` per active DWPT).
pub const DEFAULT_INDEXING_BUFFER_BYTES: usize = 256 * 1024 * 1024;

/// Default `indices.query.bool.max_clause_count` (OpenSearch / Lucene default).
pub const DEFAULT_BOOL_MAX_CLAUSE_COUNT: usize = 1024;

/// Cluster setting key governing the maximum number of `bool` clauses per query.
pub const BOOL_MAX_CLAUSE_COUNT_SETTING: &str = "indices.query.bool.max_clause_count";

/// Default OpenSearch `search.max_buckets` ceiling per search request.
pub const DEFAULT_MAX_BUCKETS: u64 = 65_535;

/// Cluster setting key governing the maximum number of aggregation buckets per search request.
pub const MAX_BUCKETS_SETTING: &str = "search.max_buckets";

/// Cluster setting: whether a search may return partial results.
pub const ALLOW_PARTIAL_RESULTS_SETTING: &str = "search.default_allow_partial_results";

/// Marker prefix in [`QuorixError::CircuitBreaking`] reasons mapped to `too_many_buckets_exception`.
pub(crate) const TOO_MANY_BUCKETS_MARKER: &str = quorix_agg::TOO_MANY_BUCKETS_MARKER;

/// Maximum retries when a write hits a concurrent data stream rollover (`StaleWriteIndex`).
pub(super) const MAX_STALE_WRITE_INDEX_RETRIES: usize = 16;

/// Default maximum retries when an optimistic semantic `_update` encounters a concurrent change
/// and the caller did not specify `retry_on_conflict`.
pub(super) const MAX_SEMANTIC_UPDATE_RETRIES: u32 = 16;

/// Canonical OpenSearch error message for non-create writes targeting a data stream.
pub(super) const DATA_STREAM_CREATE_ONLY_ERR: &str =
    "only write ops with an op_type of create are allowed in data streams";

/// Result of `POST /{target}/_rollover` (matching OpenSearch 3.10.1 JSON shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolloverOutcome {
    /// Whether the rollover action was acknowledged (or conditions were met on `dry_run`).
    pub acknowledged: bool,
    /// Whether shards for the new backing/target index were acknowledged.
    pub shards_acknowledged: bool,
    /// Previous write index name.
    pub old_index: String,
    /// New write index name.
    pub new_index: String,
    /// Whether the index actually rolled over (`false` on `dry_run` or unmet conditions).
    pub rolled_over: bool,
    /// Whether this request was a dry run.
    pub dry_run: bool,
    /// Per-condition evaluation map (`"[max_docs: 100]": true`, ...).
    pub conditions: BTreeMap<String, bool>,
}

/// Aggregated statistics for a single data stream (`GET /_data_stream/_stats`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataStreamStats {
    /// Data stream name.
    pub name: String,
    /// Number of backing indices currently belonging to this data stream.
    pub backing_indices: usize,
    /// Total store size across all backing indices in bytes.
    pub store_size_bytes: u64,
    /// Maximum timestamp observed (epoch millis; `0` when empty).
    pub maximum_timestamp: i64,
}

/// How a write enters the shard.
#[derive(Clone, Copy)]
pub(crate) enum WriteMode {
    /// A write of this node's primary. `persist_wal` appends the WAL record before the memory
    /// changes; without it the caller queues the record for a group commit. `lenient` is set for
    /// internal resize copies (`_split`/`_shrink`/`_clone`) so documents acknowledged by an older
    /// release stay readable instead of failing stricter validation.
    Primary { persist_wal: bool, lenient: bool },
    /// An operation of the WAL or of another copy with exactly its sequence number and version.
    /// A copy (`replica`) never changes the mapping.
    Replicated {
        stamp: ReplicatedStamp,
        term: u64,
        replica: bool,
    },
}

pub(super) enum WriteTarget {
    Index {
        name: String,
    },
    DataStream {
        data_stream: String,
        timestamp_field: String,
        backing_index: String,
        expected_generation: u64,
    },
}

/// What a WAL record stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalOpKind {
    /// Index or create a document.
    Index,
    /// Delete a document.
    Delete,
    /// A sequence number without an operation.
    NoOp,
}

/// One operation as the WAL stores it.
#[derive(Debug, Clone, Copy)]
pub struct WalOp<'a> {
    /// Sequence number.
    pub seq_no: u64,
    /// Primary term.
    pub primary_term: u64,
    /// Document version after the operation.
    pub version: u64,
    /// What the operation does.
    pub kind: WalOpKind,
    /// Routing key of the request.
    pub routing: Option<&'a str>,
    /// Document `_id`.
    pub id: &'a str,
    /// Canonical `_source` (empty for a delete or a no-op).
    pub source: &'a [u8],
}

/// Single WAL record queued for batched group-commit persistence via
/// [`NodePersistence::on_wal_records_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalBatchEntry {
    /// Assigned shard sequence number.
    pub seq_no: u64,
    /// Assigned primary term.
    pub primary_term: u64,
    /// Document version after the operation.
    pub version: u64,
    /// What the operation does.
    pub kind: WalOpKind,
    /// Routing key of the request.
    pub routing: Option<String>,
    /// Document `_id`.
    pub doc_id: String,
    /// Canonical JSON `_source` bytes (empty for deletes), shared zero-copy with `_bulk` inputs.
    pub canonical_source: Bytes,
}

impl WalBatchEntry {
    /// The record as a [`WalOp`].
    #[must_use]
    pub fn as_op(&self) -> WalOp<'_> {
        WalOp {
            seq_no: self.seq_no,
            primary_term: self.primary_term,
            version: self.version,
            kind: self.kind,
            routing: self.routing.as_deref(),
            id: &self.doc_id,
            source: &self.canonical_source,
        }
    }
}

/// One shard unit's sequence-ordered WAL records passed to
/// [`NodePersistence::on_wal_records_batches`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardWalBatch {
    /// Index name owning the shard unit.
    pub index: String,
    /// Target shard key.
    pub key: ShardKey,
    /// Monotonic epoch of the persistence handle that owns this shard instance.
    pub expected_epoch: u64,
    /// Primary term for the batch.
    pub primary_term: u64,
    /// WAL entries sorted by ascending `seq_no`.
    pub records: Vec<WalBatchEntry>,
}

/// Fixed non-zero handle epoch returned by [`NodePersistence::shard_handle_epoch`] for test
/// doubles that never replace shard handles. Real disk persistence overrides it with the handle's
/// monotonic epoch.
pub const TEST_PERSISTENCE_EPOCH: u64 = 1;

/// `index.default_pipeline` and `index.final_pipeline` of the merged settings of a template.
pub(super) fn template_pipelines(settings_json: &str) -> (Option<String>, Option<String>) {
    let Ok(serde_json::Value::Object(settings)) = serde_json::from_str(settings_json) else {
        return (None, None);
    };
    let find = |name: &str| -> Option<String> {
        let flat = format!("index.{name}");
        settings
            .get(&flat)
            .or_else(|| settings.get(name))
            .or_else(|| settings.get("index").and_then(|i| i.get(name)))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    };
    (find("default_pipeline"), find("final_pipeline"))
}

/// What a write request collects while it runs: the WAL records of a `_bulk` whose group
/// commit comes at the end, the operations to replicate, and the permits to write as primary.
#[derive(Default)]
pub(crate) struct WriteBatch {
    /// WAL records per shard unit: `(index_name, term, records)`.
    pub(crate) wal: BTreeMap<ShardKey, (String, u64, Vec<WalBatchEntry>)>,
    /// Operations to replicate per shard unit: `(index_name, ops)`.
    pub(crate) ops: BTreeMap<ShardKey, (String, Vec<ReplicatedOp>)>,
    /// Permits of the shard units written so far, kept until their operations were replicated.
    pub(crate) permits: BTreeMap<ShardKey, WritePermit>,
    /// Shard units written by this batch, refreshed when `refresh=true|wait_for`.
    pub(crate) touched: BTreeSet<(String, u32)>,
    /// Monotonic `IndexShard::instance_id` that received each queued WAL entry, so a batch
    /// cannot append into a reopened replacement shard's WAL that never applied it.
    pub(crate) wal_instances: BTreeMap<ShardKey, u64>,
    /// Shard unit that received the most recent write attempt in this batch.
    pub(crate) last_key: Option<ShardKey>,
    /// Shard unit that received a deferred WAL record for the most recent item in this batch.
    pub(crate) last_wal_key: Option<ShardKey>,
    /// Some write of the request asked for a refresh.
    pub(crate) refresh: bool,
    /// `wait_for_active_shards` of the request, for the writes that carry none of their own.
    pub(crate) wait_for_active_shards: Option<String>,
    /// `timeout` of the request, for the writes that carry none of their own.
    pub(crate) timeout: Option<std::time::Duration>,
    /// Shared deadline across all shard waits in this request.
    pub(crate) deadline: Option<std::time::Instant>,
    /// Outcomes of partial flushes performed when waiting for another shard released permits.
    pub(crate) flushes: Vec<FlushOutcome>,
    /// Outcome of the check of the active copies per index, on a node without other copies.
    pub(crate) active_checks: BTreeMap<String, QuorixResult<()>>,
}

/// Outcome of the replication of the operations of each shard unit.
pub(crate) type BatchAcks = BTreeMap<ShardKey, QuorixResult<ShardAck>>;

/// Outcome of flushing a `_bulk` batch: replication answers for every unit (including units whose
/// WAL append failed, so copies stay equal to the primary's in-memory state) and per-unit WAL
/// errors used only to report those units' items as failed.
#[derive(Default)]
pub(crate) struct FlushOutcome {
    pub(crate) acks: BatchAcks,
    pub(crate) wal_errors: BTreeMap<ShardKey, QuorixError>,
}

/// `max_seq_no` of a commit that must not claim any sequence number as covered: nothing is
/// known to be in the flushed segments (and persisted deletes) yet, so the WAL keeps everything.
pub const NO_SEQ_NO_COVERAGE: u64 = u64::MAX;

/// Outcome of a manifest commit call on [`NodePersistence`].
///
/// Tells the caller explicitly whether an error happened before the manifest was exposed (safe to
/// roll back) or after it became visible/durable (must keep the commit and retry maintenance).
#[derive(Debug, Default)]
pub enum CommitOutcome {
    /// The manifest is durable and post-commit cleanup and WAL retirement succeeded.
    #[default]
    Committed,
    /// The manifest was renamed on disk, then `fsync_dir` failed. Keep the new state in memory,
    /// leave `commit_pending = true`, do not advance WAL coverage or trim WAL, and do not retire
    /// segment files named by the previous manifest until a later durable commit succeeds.
    VisibleNotDurable(QuorixError),
    /// The manifest is durable (`fsync_dir` succeeded), but obsolete-file cleanup or WAL
    /// retirement failed. Segments superseded by this commit may be retired now, and
    /// `commit_pending = true` repeats maintenance on the next commit.
    DurableWithMaintenanceError(QuorixError),
}

impl CommitOutcome {
    /// Converts a non-durable or maintenance failure into `Err` for callers that do not
    /// distinguish phases.
    pub fn into_result(self) -> QuorixResult<()> {
        match self {
            Self::Committed => Ok(()),
            Self::VisibleNotDurable(err) | Self::DurableWithMaintenanceError(err) => Err(err),
        }
    }
}

/// `?refresh=` policy of a write request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefreshPolicy {
    /// `refresh=false` (default): the write is buffered and not yet searchable.
    #[default]
    None,
    /// `refresh=true`: refresh the shard immediately after the write.
    Immediate,
    /// `refresh=wait_for`: single-node treats this as an immediate refresh.
    WaitFor,
}

impl RefreshPolicy {
    /// Parses the raw `?refresh=` value (`None` when absent).
    pub fn parse(raw: Option<&str>) -> QuorixResult<Self> {
        match raw {
            None | Some("false") => Ok(Self::None),
            Some("" | "true") => Ok(Self::Immediate),
            Some("wait_for") => Ok(Self::WaitFor),
            Some(other) => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Failed to parse value [{other}] as only [true], [false] or [wait_for] are allowed for parameter [refresh]"
                ),
            }),
        }
    }

    /// Returns `true` when the write must be followed by a shard refresh.
    #[must_use]
    pub const fn refreshes(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Per-write options (`op_type`, optimistic concurrency, `refresh`, `routing`).
/// Owner metadata supplied when creating a resize target; `target_uuid` is assigned atomically
/// with index creation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResizeOwnerSpec {
    /// UUID of the source index being copied.
    pub source_uuid: IndexUuid,
    /// Node running the resize operation.
    pub owner_node_id: quorix_common::NodeId,
    /// Ephemeral process id of `owner_node_id`.
    pub owner_process_id: String,
    /// Unix timestamp in milliseconds when the resize started.
    pub started_at_ms: i64,
}

impl ResizeOwnerSpec {
    pub(crate) fn into_owner(self, target_uuid: IndexUuid) -> quorix_common::ResizeOwner {
        quorix_common::ResizeOwner {
            target_uuid,
            source_uuid: self.source_uuid,
            owner_node_id: self.owner_node_id,
            owner_process_id: self.owner_process_id,
            started_at_ms: self.started_at_ms,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WriteOptions {
    /// `op_type=create` (fails with `409` when a live document already exists).
    pub create_only: bool,
    /// `if_seq_no` precondition.
    pub if_seq_no: Option<i64>,
    /// `if_primary_term` precondition.
    pub if_primary_term: Option<u64>,
    /// Explicit document `version`.
    pub version: Option<u64>,
    /// `version_type` (`internal`, `external`, `external_gte`).
    pub version_type: Option<String>,
    /// `refresh` policy applied after the write.
    pub refresh: RefreshPolicy,
    /// Accepted for API compatibility (single shard: routing has no effect).
    pub routing: Option<String>,
    /// Optional ingest pipeline ID (`?pipeline=`, or `"_none"` to bypass `default_pipeline`).
    pub pipeline: Option<String>,
    /// User of the request: needs permission for the index that a pipeline sends a document to.
    pub user: Option<SecurityContext>,
    /// `wait_for_active_shards` of the request, checked by the replication hook before the write.
    pub wait_for_active_shards: Option<String>,
    /// `timeout` of the request: the longest wait for the primary and for the active copies.
    pub timeout: Option<std::time::Duration>,
    /// `require_alias`: the index the write ends at (after the pipelines) must be an alias.
    pub require_alias: bool,
    /// `true` when the forwarding node already generated the document `_id`, keeping the
    /// auto-generated fast path for new documents.
    pub generated_id: bool,
    /// `true` when the forwarding node already ran both initial and final ingest pipelines.
    pub pipeline_done: bool,
    /// Expected target index UUID for internal copy writes into a resize target marked in progress.
    pub resize_copy_target: Option<IndexUuid>,
}

impl WriteOptions {
    /// Resolves the effective [`ConcurrencyCheck`] precondition.
    pub fn concurrency(&self) -> QuorixResult<ConcurrencyCheck> {
        match (self.if_seq_no, self.if_primary_term) {
            (Some(seq), Some(term)) => {
                return Ok(ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no: seq,
                    if_primary_term: term,
                });
            }
            (Some(_), None) | (None, Some(_)) => {
                return Err(QuorixError::ActionRequestValidation {
                    reason: "Validation Failed: 1: ifSeqNo is set, but primary term is [0];"
                        .to_owned(),
                });
            }
            (None, None) => {}
        }
        let version_type = match self.version_type.as_deref() {
            None | Some("internal") => VersionType::Internal,
            Some("external" | "external_gt") => VersionType::External,
            Some("external_gte") => VersionType::ExternalGte,
            Some(other) => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("No version type match [{other}]"),
                });
            }
        };
        match self.version {
            Some(version) => Ok(ConcurrencyCheck::Version {
                version,
                version_type,
            }),
            None if version_type != VersionType::Internal => {
                Err(QuorixError::ActionRequestValidation {
                    reason: "Validation Failed: 1: version type is set but version is missing;"
                        .to_owned(),
                })
            }
            None => Ok(ConcurrencyCheck::None),
        }
    }
}

/// Terminal state of a write operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteResult {
    /// New document created.
    Created,
    /// Existing document overwritten / merged.
    Updated,
    /// Document deleted.
    Deleted,
    /// Delete of a missing document.
    NotFound,
    /// `_update` detected no change.
    Noop,
}

impl WriteResult {
    /// OpenSearch `result` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Updated => "updated",
            Self::Deleted => "deleted",
            Self::NotFound => "not_found",
            Self::Noop => "noop",
        }
    }
}

/// Result of an `index` / `create` / `delete` / `update` operation.
#[derive(Debug, Clone)]
pub struct WriteOutcome {
    /// Target index name.
    pub index: String,
    /// Physical shard unit that executed the write (`0` for whole indices or dropped no-ops).
    pub shard: u32,
    /// Document `_id`.
    pub id: String,
    /// Resulting `_version`.
    pub version: u64,
    /// Terminal [`WriteResult`].
    pub result: WriteResult,
    /// Assigned `_seq_no`.
    pub seq_no: i64,
    /// `_primary_term`.
    pub primary_term: u64,
    /// `true` when a refresh was executed as part of this write.
    pub forced_refresh: bool,
    /// Copies that took part in the write.
    pub shards: ShardAck,
}

impl WriteOutcome {
    /// Returns the HTTP status code of this outcome (`201` created, `404` not_found, else `200`).
    #[must_use]
    pub const fn http_status(&self) -> u16 {
        match self.result {
            WriteResult::Created => 201,
            WriteResult::NotFound => 404,
            _ => 200,
        }
    }
}

/// Real-time snapshot of a single document.
#[derive(Debug, Clone)]
pub struct DocSnapshot {
    /// Index name.
    pub index: String,
    /// Document `_id`.
    pub id: String,
    /// Current `_version`.
    pub version: u64,
    /// Current `_seq_no`.
    pub seq_no: i64,
    /// Current `_primary_term`.
    pub primary_term: u64,
    /// Raw canonical UTF-8 JSON `_source`.
    pub source: Bytes,
    /// `_routing` a document of a join index was written with.
    pub routing: Option<String>,
}

/// `POST /{index}/_update/{id}` request payload (raw JSON sub-objects).
#[derive(Debug, Clone)]
pub struct UpdateRequest {
    /// Partial document merged into the stored `_source`.
    pub doc: Option<Bytes>,
    /// Optional Painless update script (`script: { source, lang, params }`).
    pub script: Option<quorix_query::ScriptSpec>,
    /// Execute `script` even when the document does not exist (with `upsert` or `{}`).
    pub scripted_upsert: bool,
    /// Full document indexed when the target is missing.
    pub upsert: Option<Bytes>,
    /// Index `doc` itself when the target is missing.
    pub doc_as_upsert: bool,
    /// Skip the write when the merged `_source` is unchanged (default `true`).
    pub detect_noop: bool,
    /// Accepted for API compatibility (writes are serialized per shard).
    pub retry_on_conflict: u32,
    /// `true` when the caller explicitly supplied `retry_on_conflict` (including `0`).
    pub retry_on_conflict_given: bool,
    /// The update is an item of a `_bulk` request.
    pub via_bulk: bool,
}

impl Default for UpdateRequest {
    fn default() -> Self {
        Self {
            doc: None,
            script: None,
            scripted_upsert: false,
            upsert: None,
            doc_as_upsert: false,
            detect_noop: true,
            retry_on_conflict: 0,
            retry_on_conflict_given: false,
            via_bulk: false,
        }
    }
}

/// Lightweight per-index listing entry.
#[derive(Debug, Clone)]
pub struct IndexSummary {
    /// Index name.
    pub name: String,
    /// Index UUID.
    pub uuid: IndexUuid,
    /// Live document count.
    pub docs_count: u64,
    /// Primary shard count.
    pub primary_shards: u32,
    /// Replica count.
    pub replicas: u32,
}

/// Per-segment row exposed by `GET /_cat/segments` and `GET /_segments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentRow {
    /// Segment identifier (`.qseg` ULID).
    pub name: String,
    /// Lucene-style segment name (`_0`, `_1`, ...).
    pub generation: u64,
    /// Number of live documents in this segment.
    pub docs_count: u64,
    /// Number of deleted documents still resident in this segment.
    pub docs_deleted: u64,
    /// Serialized segment size in bytes.
    pub size_bytes: u64,
    /// Whether this segment is compound (always `false` for `.qseg`).
    pub compound: bool,
    /// Whether this segment is searchable.
    pub search: bool,
}

/// Per-index statistics snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexStats {
    /// Live searchable documents (refreshed, not tombstoned).
    pub docs_count: u64,
    /// Tombstoned documents still resident in immutable segments.
    pub docs_deleted: u64,
    /// Documents written but not yet refreshed.
    pub pending_docs: u64,
    /// Number of immutable `.qseg` segments.
    pub segments_count: u64,
    /// Total serialized `.qseg` bytes.
    pub store_size_bytes: u64,
    /// Total index operations.
    pub indexing_index_total: u64,
    /// Total delete operations.
    pub indexing_delete_total: u64,
    /// Total search / count operations.
    pub search_query_total: u64,
    /// Total refreshes.
    pub refresh_total: u64,
    /// Total flushes.
    pub flush_total: u64,
    /// Highest assigned `_seq_no` (`-1` when none).
    pub max_seq_no: i64,
    /// Local checkpoint (`-1` when none).
    pub local_checkpoint: i64,
}

/// Node-level statistics snapshot.
#[derive(Debug, Clone)]
pub struct NodeStats {
    /// Number of live indices.
    pub indices_count: u64,
    /// Aggregated live documents.
    pub docs_count: u64,
    /// Aggregated `.qseg` bytes.
    pub store_size_bytes: u64,
    /// Aggregated index operations.
    pub indexing_index_total: u64,
    /// Aggregated search operations.
    pub search_query_total: u64,
    /// Process-local engine uptime.
    pub uptime_ms: u64,
    /// Bounded CPU pool statistics.
    pub thread_pools: Vec<PoolStats>,
}

/// Snapshot of in-memory persistent and transient cluster settings (`/_cluster/settings`).
///
/// Keys are canonical dotted setting names (e.g. `"cluster.routing.allocation.enable"`) and
/// values are canonical JSON literals (e.g. `"\"all\""`, `"true"`, `"2"`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClusterSettings {
    /// Persistent cluster settings.
    pub persistent: BTreeMap<String, String>,
    /// Transient cluster settings.
    pub transient: BTreeMap<String, String>,
}

/// Result of [`SingleNodeEngine::search`].
#[derive(Debug, Clone)]
pub struct EngineSearchResult {
    /// Merged coordinator response.
    pub response: SearchResponse,
    /// `_index` name per returned hit (aligned with `response.hits`).
    pub hit_indices: Vec<String>,
    /// Number of shards searched.
    pub shards_total: u32,
    /// Pre-formatted JSON object for `"aggregations": {...}` when aggregations were requested.
    pub aggregations_json: Option<String>,
    /// Execution telemetry attached when `verbose_pipeline=true` or `profile=true`.
    pub pipeline_telemetry: Option<quorix_search::PipelineExecutionTelemetry>,
    /// The `profile` object of the response, when the request asked for `profile: true`.
    pub profile: Option<serde_json::Value>,
    /// Additional per-hit JSON members (e.g. `highlight`, `inner_hits`) aligned with hits.
    pub hit_extras: Vec<Option<serde_json::Map<String, serde_json::Value>>>,
    /// Per-unit shard-rewritten query when the search contained a `knn` clause (empty otherwise),
    /// shared with `inner_hits` and aggregations so vectors are never searched twice.
    pub(crate) resolved_unit_queries: Vec<Option<Query>>,
    /// Whether `terminate_after` stopped collection early (`Some(false)` when explicitly requested
    /// and not reached; `None` when omitted from the response).
    pub terminated_early: Option<bool>,
    /// Whether `_id` should be omitted from hits (`stored_fields: "_none_"`).
    pub omit_hit_id: bool,
    /// Pre-formatted JSON object for `"suggest": {...}` when suggesters were requested.
    pub suggest_json: Option<String>,
    /// Shards that failed while the search ran; their hits are missing.
    pub failures: Vec<ShardSearchFailure>,
    /// Shards that could not match the query and were not searched.
    pub shards_skipped: u32,
    /// Reduce phases that the coordinating node ran, the final one included.
    pub num_reduce_phases: u32,
    /// Shards of `shards_total` that have no allocated copy: neither successful nor failed.
    pub shards_unavailable: u32,
}

/// What [`SingleNodeEngine::query_step`] found, and what its fetch step needs.
pub(crate) struct QueryStepRun {
    /// The scope the fetch step reads, which holds the segments.
    pub(crate) scope: Arc<SearchScope>,
    pub(crate) context: QueryContext,
    /// The hits for the fetch step, aligned with `hits`.
    pub(crate) candidates: Vec<Candidate>,
    pub(crate) hits: Vec<crate::engine_state::WireHit>,
    pub(crate) total_hits: TotalHits,
    pub(crate) max_score: Option<f32>,
    pub(crate) timed_out: bool,
    /// For a scroll, what the page after each candidate continues from.
    pub(crate) positions: Vec<Vec<quorix_search::SortValue>>,
    /// Per-sub-query hit lists for a `hybrid` query, fused on the coordinating node.
    pub(crate) hybrid_subqueries: Option<Vec<Vec<crate::engine_state::HybridSubHit>>>,
}

/// Result of [`SingleNodeEngine::count`].
#[derive(Debug, Clone)]
pub struct EngineCountResult {
    /// Coordinator response.
    pub response: CountResponse,
    /// Number of shards searched.
    pub shards_total: u32,
    /// Shards that failed; their documents are not counted.
    pub failures: Vec<ShardSearchFailure>,
    /// Whether `terminate_after` stopped collection early.
    pub terminated_early: bool,
}

pub(super) fn no_embedding_provider(model_id: Option<&str>) -> QuorixError {
    quorix_search::model_unavailable_error(model_id.unwrap_or("unknown"))
}

/// The error of a query phase in which `failures` of the `total` shards failed: all shards
/// failed, or partial results are not allowed.
pub(crate) fn failed_phase(total: usize, failures: Vec<ShardSearchFailure>) -> QuorixError {
    let reason = if failures.len() >= total {
        quorix_common::ALL_SHARDS_FAILED
    } else {
        "Partial shards failure"
    };
    QuorixError::search_phase("query", reason, failures)
}

/// The row of one segment in `_cat/segments`.
pub(super) fn segment_row(
    position: usize,
    reader: &QsegSegmentReader,
    size_bytes: u64,
) -> SegmentRow {
    let total = u64::from(reader.doc_count_internal(
        &quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-http cat segments",
        ),
    ));
    let dead = reader
        .live_docs()
        .map_or(0, |ld| u64::from(ld.deleted_count()));
    SegmentRow {
        name: reader.segment_ulid().to_string(),
        generation: position as u64,
        docs_count: total.saturating_sub(dead),
        docs_deleted: dead,
        size_bytes,
        compound: false,
        search: true,
    }
}

pub(crate) fn fresh_uuid() -> IndexUuid {
    #[cfg(not(miri))]
    {
        use quorix_common::OsRng;
        IndexUuid::generate(&mut OsRng::new())
    }
    #[cfg(miri)]
    {
        static NEXT_SEED: AtomicU64 = AtomicU64::new(1);
        let mut rng = quorix_common::SimRng::from_seed(NEXT_SEED.fetch_add(1, Ordering::Relaxed));
        IndexUuid::generate(&mut rng)
    }
}

pub(crate) fn fresh_segment_ulid() -> SegmentUlid {
    SegmentUlid::from_bytes(*fresh_uuid().as_bytes())
}

pub(crate) fn internal(reason: impl std::fmt::Display) -> QuorixError {
    QuorixError::Internal {
        reason: reason.to_string(),
        caused_by: None,
    }
}

/// Polls an in-memory `BoxFuture` to completion without a runtime (never parks).
pub(crate) fn block_on_ready<T>(mut fut: BoxFuture<'_, T>) -> T {
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// Milliseconds elapsed on a process-wide monotonic clock.
pub(super) fn monotonic_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    u64::try_from(EPOCH.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Parses an OpenSearch time value (`<n>ms`, `<n>s`, `<n>m`, `<n>h`, `<n>d`, or a bare `0`) into
/// milliseconds.
pub(super) fn parse_time_value_ms(setting: &str, raw: &str) -> QuorixResult<u64> {
    crate::setting_values::parse_time_ms(setting, raw).map(|v| v.unwrap_or(0))
}
