//! Real single-node `.qseg` engine backing the Core HTTP handler.
//!
//! Every index is backed by the production `quorix-index` + `quorix-search` stack:
//! [`MappingEngine`] (dynamic / `strict` / `false` mapping + `PutMappingDelta` commits through
//! [`LocalWalMetadataStore`]), a shard-local [`DwptPool`] (`docIdLock`, `FlakeId` auto-ID
//! fast-path, [`LiveVersionMap`] optimistic concurrency), immutable `.qseg` bundles flushed by
//! [`SearchSegmentSink`] and opened through [`QsegReader`] / [`QsegSegmentReader`] with atomically
//! rotated `.del` [`LiveDocs`] tombstones, and [`LocalSearchCoordinator`] over refreshed
//! `Arc<dyn SegmentReader>` snapshots.
//!
//! Visibility model (OpenSearch 3.10.1): writes land in an unrefreshed buffer and are visible to
//! real-time `GET` / `_source` / `_mget` immediately, but to `_search` / `_count` only after
//! `refresh=true|wait_for` or an explicit [`SingleNodeEngine::refresh_index`].
//!
//! The public surface (`create_index`, `delete_index`, `exists_index`, `refresh_index`,
//! `flush_index`, `get_index_metadata`, `update_mapping`, `update_settings`, `list_indices`,
//! `index_stats`, `node_stats`, `analyze_text`) is intentionally stable so the admin handler
//! (`indices`, `_cat`, `_cluster`, `_nodes`) can plug straight into `Arc<SingleNodeEngine>`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use hyper::body::Bytes;
use quorix_analysis::{AnalyzeRequest, AnalyzeResponse, AnalyzerRegistry};
use quorix_cluster::remote_segments::{SimStorageIo, StorageIo};
use quorix_cluster::{
    CcrReplicationManager, PullIngestionConfig, PullIngestionIndex, PullIngestionShard,
    PullIngestionSource, RemoteClusterRegistry, RemoteStoreRestoreCoordinator, RemoteStoreStats,
    ShardPullPoller, WlmManager,
};
use quorix_common::{
    AliasAction, AliasDefinition, ApplyOutcome, BoxFuture, CancellationToken,
    CircuitBreakerRegistry, ClusterState, ClusterStateDelta, ComponentTemplate, DataStreamMetadata,
    DocMappingGroup, FieldId, FieldMapping, FieldType, IndexMapping, IndexMetadata, IndexSettings,
    IndexSettingsUpdate, IndexTemplate, IndexUuid, LegacyIndexTemplate, LocalWalMetadataStore,
    MappingRejectionReason, MemoryBudget, MemoryProfile, MetadataStore, PoolKind, PoolStats,
    PrimaryTerm, PutMappingDelta, QuorixClock, QuorixError, QuorixResult, SecurityContext,
    SegmentUlid, SeqNo, ShardId, ShardKey, ShardSearchFailure, ThreadPoolRegistry,
    stage_mapping_group, wildcard_match,
};
use quorix_index::{
    CompactionOptions, CompactionResult, ConcurrencyCheck, DeleteResultKind, DocOpType, DocumentId,
    DwptDocument, DwptFieldValue, DwptFlushSink, DwptPool, DwptPoolConfig, FieldIdRegistry,
    IndexResultKind, LiveDocs, LiveVersionMap, MappingEngine, MappingScratch, MergeSegmentInput,
    PreparedDocument, PublishedIdLookup, PublishedVersion, QsegReader, QsegSegmentReader,
    QsegWriteSummary, QsegWriter, ReplicatedStamp, ResolvedTarget, RolloverConditions,
    RolloverIndexStats, SegmentMergeInfo, SegmentReader, TargetOptions, TieredMergePolicy,
    VersionType, evaluate_rollover_conditions, format_backing_index_name,
    format_rollover_alias_index_name, is_valid_timestamp_i64, is_valid_timestamp_str,
    merge_create_index_body, parse_create_index_mapping, parse_create_index_mapping_from_template,
    parse_create_index_mapping_lenient, parse_put_mapping_delta_with_knn, resolve_field_alias,
    resolve_targets, resolve_template, validate_data_stream_template,
};
use quorix_query::{BoolQuery, Query, TotalHits, TotalHitsRelation, parse_query_dsl};
use quorix_search::{
    Candidate, CountRequest, CountResponse, CreatePitResponse, LocalSearchCoordinator,
    PitListEntry, QueryAnswer, SearchHitDocument, SearchRequest, SearchResponse,
    SnapshotContextRegistry, SnapshotRegistryConfig,
};

use crate::ingest_update::dropped_update_outcome;
use crate::json_out::write_arena_value;
use crate::recovery::{CommitPin, RecoveredIndexData, RecoveryStore};
use crate::replication::{
    OpBatch, OpKind, ReplicatedOp, ReplicationHook, ShardAck, ShardReplication, WritePermit,
};
use crate::sax::{ArenaValue, DedupObject, DocArenaPool, SourceCodecPath, parse_document_dedup};
use crate::segment_sink::{SearchSegmentSink, SegmentFileStore};

mod index_field;
mod partial_aggs;
pub(crate) use partial_aggs::PartialAggsRun;
mod recovery;
mod replica;
#[cfg(test)]
mod replica_permit_tests;
#[cfg(test)]
mod replica_restart_tests;
#[cfg(test)]
mod replica_routing_tests;
mod reroute;
mod snapshot_restore;
mod stats;

pub(crate) use recovery::RecoveryStage;
pub(crate) use snapshot_restore::RestoredStream;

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
const MAX_STALE_WRITE_INDEX_RETRIES: usize = 16;

/// Default maximum retries when an optimistic semantic `_update` encounters a concurrent change
/// and the caller did not specify `retry_on_conflict`.
const MAX_SEMANTIC_UPDATE_RETRIES: u32 = 16;

/// Canonical OpenSearch error message for non-create writes targeting a data stream.
const DATA_STREAM_CREATE_ONLY_ERR: &str =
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
    /// changes; without it the caller queues the record for a group commit.
    Primary { persist_wal: bool },
    /// An operation of the WAL or of another copy with exactly its sequence number and version.
    /// A copy (`replica`) never changes the mapping.
    Replicated {
        stamp: ReplicatedStamp,
        term: u64,
        replica: bool,
    },
}

enum WriteTarget {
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
    /// Primary term for the batch.
    pub primary_term: u64,
    /// WAL entries sorted by ascending `seq_no`.
    pub records: Vec<WalBatchEntry>,
}

/// `index.default_pipeline` and `index.final_pipeline` of the merged settings of a template.
fn template_pipelines(settings_json: &str) -> (Option<String>, Option<String>) {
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

pub use reroute::{RoutedPipelineJob, RoutedPipelineOutput};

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

/// Optional zero-`quorix-storage` durability hook implemented by `quorix-cli` (or embedders)
/// to persist indices, WAL records, flushed `.qseg` bundles, and atomic commits to disk
/// without violating the acyclic crate DAG (`quorix-http` never depends on `quorix-storage`).
pub trait NodePersistence: Send + Sync {
    /// Called after a new shard is created in cluster metadata.
    fn on_index_created(&self, index: &str, key: ShardKey) -> QuorixResult<()>;

    /// Called after a shard is deleted from cluster metadata.
    fn on_index_deleted(&self, index: &str, key: ShardKey) -> QuorixResult<()>;

    /// Whether this node already has files of the shard. A shard with files is recovered from
    /// them, never created empty.
    fn has_local_data(&self, _index: &str, _key: ShardKey) -> bool {
        false
    }

    /// Called synchronously before a write/delete returns OK so the WAL append is durable.
    fn on_wal_record(&self, index: &str, key: ShardKey, op: &WalOp<'_>) -> QuorixResult<()>;

    /// Called to durably persist a batch of WAL records for a single shard in one group commit.
    ///
    /// Implementations should append all entries in a single write+fsync when possible.
    /// Defaults to calling [`Self::on_wal_record`] sequentially for each entry.
    fn on_wal_records_batch(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        for rec in records {
            let mut op = rec.as_op();
            if op.primary_term == 0 {
                op.primary_term = primary_term;
            }
            self.on_wal_record(index, key, &op)?;
        }
        Ok(())
    }

    /// Persists WAL batches for multiple shard units and returns only after every batch has
    /// completed.
    ///
    /// Implementations should enqueue every shard's records before awaiting durability so disk
    /// syncs overlap across shards. Failures are reported per [`ShardKey`] without failing sibling
    /// shards. Defaults to calling [`Self::on_wal_records_batch`] sequentially.
    fn on_wal_records_batches(
        &self,
        batches: Vec<ShardWalBatch>,
    ) -> BTreeMap<ShardKey, QuorixError> {
        let mut errors = BTreeMap::new();
        for batch in batches {
            if let Err(err) = self.on_wal_records_batch(
                &batch.index,
                batch.key,
                batch.primary_term,
                batch.records,
            ) {
                errors.insert(batch.key, err);
            }
        }
        errors
    }

    /// Tells the persistence the primary term and global checkpoint of a replicated shard. They
    /// go into the next commit, and the WAL files that hold operations above the global
    /// checkpoint are kept. `None`: no global checkpoint was set yet.
    fn on_checkpoints(
        &self,
        _index: &str,
        _key: ShardKey,
        _primary_term: u64,
        _global_checkpoint: Option<i64>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Called to persist a batch of WAL records when `index.translog.durability: async` is
    /// configured. Implementations may buffer/defer the fsync; defaults to the durable sync path.
    fn on_wal_records_batch_async(
        &self,
        index: &str,
        key: ShardKey,
        primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.on_wal_records_batch(index, key, primary_term, records)
    }

    /// Called whenever a `.qseg` segment is flushed so the bundle and `commit_<gen>.qmeta`
    /// are written durably with `fsync(dir)`.
    ///
    /// `max_seq_no` is the highest sequence number whose effect is complete in the active
    /// segments (documents flushed, deletes applied) or [`NO_SEQ_NO_COVERAGE`]. Operations above
    /// it may still be buffered, so their WAL records must stay replayable.
    #[allow(clippy::too_many_arguments)]
    fn on_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()>;

    /// Called whenever a batch of `.qseg` segments is flushed so all bundles are persisted before
    /// a single manifest commit (`commit_<gen>.qmeta`) and durability barrier.
    ///
    /// Defaults to calling [`Self::on_segment_flushed`] sequentially for each segment.
    #[allow(clippy::too_many_arguments)]
    fn on_segments_flushed(
        &self,
        index: &str,
        key: ShardKey,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        for &(ulid, doc_count, qseg_bytes, file_xxh3_128) in segs {
            self.on_segment_flushed(
                index,
                key,
                ulid,
                doc_count,
                qseg_bytes,
                file_xxh3_128,
                active_segments,
                max_seq_no,
                primary_term,
            )?;
        }
        Ok(())
    }

    /// Like [`Self::on_segments_flushed`], but distinguishes pre-commit errors (`Err`),
    /// post-rename non-durable commits ([`CommitOutcome::VisibleNotDurable`]), and durable
    /// commits with failed post-commit cleanup ([`CommitOutcome::DurableWithMaintenanceError`]).
    #[allow(clippy::too_many_arguments)]
    fn on_segments_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        segs: &[(SegmentUlid, u32, &[u8], u128)],
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_flushed(index, key, segs, active_segments, max_seq_no, primary_term)
            .map(|()| CommitOutcome::Committed)
    }

    /// Re-opens a persisted `.qseg` segment as a read-only OS `mmap`-backed [`QsegReader`]
    /// so heap byte buffers can be released immediately after durability.
    fn open_segment_mmap(
        &self,
        _index: &str,
        _key: ShardKey,
        _ulid: SegmentUlid,
    ) -> QuorixResult<Option<Arc<quorix_index::qseg::QsegReader>>> {
        Ok(None)
    }

    /// Returns the store that streams flushed and merged `.qseg` bundles straight to their
    /// durable files for `(index, key)`, or `None` when the persistence layer wants the raw
    /// bytes through [`Self::on_segment_flushed`] instead.
    ///
    /// Segments written through the store are already durable and mapped; they are committed
    /// with [`Self::on_segments_replaced`].
    fn segment_file_store(
        &self,
        _index: &str,
        _key: ShardKey,
    ) -> QuorixResult<Option<Arc<dyn SegmentFileStore>>> {
        Ok(None)
    }

    /// Rewrites `commit_<gen>.qmeta` for a new active segment set without handing over segment
    /// bytes: used when every document of the merged segments was deleted, and to commit
    /// segments that a [`SegmentFileStore`] already wrote durably. `max_seq_no` has the meaning
    /// described at [`Self::on_segment_flushed`].
    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Like [`Self::on_segments_replaced`], but distinguishes pre-commit errors (`Err`),
    /// post-rename non-durable commits ([`CommitOutcome::VisibleNotDurable`]), and durable
    /// commits with failed post-commit cleanup ([`CommitOutcome::DurableWithMaintenanceError`]).
    fn on_segments_replaced_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        max_seq_no: u64,
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_replaced(index, key, active_segments, max_seq_no, primary_term)
            .map(|()| CommitOutcome::Committed)
    }

    /// Commits the segment set a merge produced. Unlike [`Self::on_segments_replaced`] it must
    /// not advance the commit's sequence-number coverage or the WAL floor: documents and deletes
    /// acknowledged while the merge ran are in no segment file, so their WAL records have to stay
    /// replayable. The default forwards to [`Self::on_segments_replaced`] with no coverage claim.
    fn on_segments_merged(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segments_replaced(
            index,
            key,
            active_segments,
            NO_SEQ_NO_COVERAGE,
            primary_term,
        )
    }

    /// Like [`Self::on_segments_merged`], returning [`CommitOutcome`].
    fn on_segments_merged_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_segments_merged(index, key, active_segments, primary_term)
            .map(|()| CommitOutcome::Committed)
    }

    /// Persists a merged `.qseg` segment that was built in memory and commits the segment set
    /// that contains it. Like [`Self::on_segments_merged`] it must not advance the commit's
    /// sequence-number coverage or the WAL floor. The default forwards to
    /// [`Self::on_segment_flushed`] with no coverage claim.
    #[allow(clippy::too_many_arguments)]
    fn on_merged_segment_flushed(
        &self,
        index: &str,
        key: ShardKey,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<()> {
        self.on_segment_flushed(
            index,
            key,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            NO_SEQ_NO_COVERAGE,
            primary_term,
        )
    }

    /// Like [`Self::on_merged_segment_flushed`], returning [`CommitOutcome`].
    #[allow(clippy::too_many_arguments)]
    fn on_merged_segment_flushed_with_outcome(
        &self,
        index: &str,
        key: ShardKey,
        ulid: SegmentUlid,
        doc_count: u32,
        qseg_bytes: &[u8],
        file_xxh3_128: u128,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        self.on_merged_segment_flushed(
            index,
            key,
            ulid,
            doc_count,
            qseg_bytes,
            file_xxh3_128,
            active_segments,
            primary_term,
        )
        .map(|()| CommitOutcome::Committed)
    }

    /// Returns `true` when [`Self::persist_live_docs`] stores the live docs (deletes and
    /// overwrites of published documents) durably and every later commit references them. The
    /// engine then lets a commit claim the deletes that it persisted; otherwise the WAL records
    /// of those deletes stay replayable until a merge drops the deleted documents.
    fn persists_live_docs(&self) -> bool {
        false
    }

    /// Durably writes the live docs of the segments whose deletes changed since they were last
    /// persisted (one `.del` file per segment, generation in the name), including the file and
    /// directory `fsync`. Called right before the commit that must reference them; every
    /// following commit keeps referencing the newest file of a segment until it is replaced or
    /// the segment is retired. Only called when [`Self::persists_live_docs`] is `true`.
    fn persist_live_docs(
        &self,
        _index: &str,
        _key: ShardKey,
        _live_docs: &[Arc<LiveDocs>],
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Pins the files of the newest commit of a shard against merge and deletion until the
    /// returned value is dropped, so that another node can copy them.
    fn pin_commit(&self, _index: &str, _key: ShardKey) -> QuorixResult<Box<dyn CommitPin>> {
        Err(QuorixError::IllegalState {
            reason: "this persistence cannot serve the files of an index".to_owned(),
        })
    }

    /// Starts the replacement of the copy of a shard by received files: a new directory next to
    /// the live one. Dropping the store before [`Self::install_recovered`] removes it.
    fn begin_recovery(&self, _index: &str, _key: ShardKey) -> QuorixResult<Box<dyn RecoveryStore>> {
        Err(QuorixError::IllegalState {
            reason: "this persistence cannot receive the files of an index".to_owned(),
        })
    }

    /// Starts the replacement of a shard copy belonging to `history_id` (`0` for the initial
    /// lineage). Implementations skip reusing files from a different lineage and stamp
    /// `history_id` before sealing the recovered copy.
    fn begin_recovery_with_history(
        &self,
        index: &str,
        key: ShardKey,
        _history_id: u64,
    ) -> QuorixResult<Box<dyn RecoveryStore>> {
        self.begin_recovery(index, key)
    }

    /// Returns the lineage id recorded on disk for `key`: `None` if no shard directory exists,
    /// `Some(0)` if a legacy directory exists without a history marker, or `Some(id)`.
    fn local_history_id(&self, _index: &str, _key: ShardKey) -> QuorixResult<Option<u64>> {
        Ok(None)
    }

    /// Durably records `history_id` on the existing shard directory of `key`.
    fn set_local_history_id(
        &self,
        _index: &str,
        _key: ShardKey,
        _history_id: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    /// Reports `(has_data, history_id)` for `key` on disk without creating or modifying files
    /// (other than completing an interrupted directory swap). Fails closed on corrupt markers.
    fn probe_local_shard(&self, _index: &str, _key: ShardKey) -> QuorixResult<(bool, Option<u64>)> {
        Ok((false, None))
    }

    /// Discards any existing files or open handle for `key` (including `.recovering`/`.replaced`
    /// directories), creates a fresh empty shard directory, and stamps `history_id`.
    fn reset_empty_shard(&self, index: &str, key: ShardKey, history_id: u64) -> QuorixResult<()> {
        self.on_index_deleted(index, key)?;
        self.on_index_created(index, key)?;
        self.set_local_history_id(index, key, history_id)
    }

    /// Deletes any stale local copy of `key` on disk even when no WAL handle is currently open.
    fn discard_stale_disk_copy(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        self.on_index_deleted(index, key)
    }

    /// Replaces the live directory of a shard by the sealed new one (a crash at any moment
    /// leaves one of the two, and a restart finishes a swap that was started), forgets the
    /// open log of the old copy and opens the new one. Safe to repeat.
    fn install_recovered(&self, _index: &str, _key: ShardKey) -> QuorixResult<RecoveredIndexData> {
        Err(QuorixError::IllegalState {
            reason: "this persistence cannot receive the files of an index".to_owned(),
        })
    }

    /// Deletes retired `.qseg` segment files from disk after compaction commits a replacement.
    fn on_segments_retired(
        &self,
        _index: &str,
        _key: ShardKey,
        _ulids: &[SegmentUlid],
    ) -> QuorixResult<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Public request / outcome models
// ---------------------------------------------------------------------------------------------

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
    /// `true` for internal copy writes into a resize target marked in progress.
    pub allow_resize_copy: bool,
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
    pub(crate) hits: Vec<crate::remote_search::WireHit>,
    pub(crate) total_hits: TotalHits,
    pub(crate) max_score: Option<f32>,
    pub(crate) timed_out: bool,
    /// For a scroll, what the page after each candidate continues from.
    pub(crate) positions: Vec<Vec<quorix_search::SortValue>>,
    /// Per-sub-query hit lists for a `hybrid` query, fused on the coordinating node.
    pub(crate) hybrid_subqueries: Option<Vec<Vec<crate::remote_search::HybridSubHit>>>,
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

// ---------------------------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------------------------

/// The segment readers searchers see, swapped atomically on every publication. It doubles as the
/// shard's [`PublishedIdLookup`]: the version map resolves ids it no longer tracks against the
/// `_id` tables of exactly these segments.
#[derive(Debug)]
pub(crate) struct PublishedReaders {
    readers: quorix_index::arc_swap::ArcSwap<Vec<Arc<QsegSegmentReader>>>,
    /// `scaling_factor` per `scaled_float` field of the index mapping, applied to every reader
    /// published here so their doc-values columns decode to the mapped doubles.
    scaled_fields: quorix_index::arc_swap::ArcSwap<BTreeMap<String, f64>>,
    /// `alias path -> target path` of the mapping's `alias` fields, applied to every reader
    /// published here.
    field_aliases: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// Explicit `format` per `date` field of the mapping, applied to every reader published here.
    date_formats: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// Normalizer filter list per normalized `keyword` field, applied to every reader published
    /// here.
    keyword_normalizers: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// Value per `constant_keyword` field, applied to every reader published here.
    constant_keywords: quorix_index::arc_swap::ArcSwap<BTreeMap<String, String>>,
    /// `random_score` salt of the shard, applied to every reader published here.
    random_score_salt: std::sync::atomic::AtomicI32,
    /// Circuit breakers of the engine, applied to every reader published here.
    breakers: quorix_index::arc_swap::ArcSwap<Option<CircuitBreakerRegistry>>,
    /// Per-engine `QTD2` chunk and term-metadata caches, applied to every reader published here.
    term_dict_caches: quorix_index::arc_swap::ArcSwap<Option<Arc<quorix_index::TermDictCaches>>>,
    /// Opaque handle to the engine's per-node segment filter bitset cache.
    filter_cache_slot:
        quorix_index::arc_swap::ArcSwap<Option<Arc<dyn std::any::Any + Send + Sync>>>,
    /// Weak handle to the engine's request cache so dropped segment readers evict stale answers.
    request_cache: quorix_index::arc_swap::ArcSwap<Option<std::sync::Weak<RwLock<RequestCache>>>>,
    /// Number of this open index, applied to every reader published here.
    index_token: u64,
    /// Serializes writer-side config updates and `publish` so unchanged readers carrying
    /// `index_token` never miss a concurrent setting update. Read paths stay lock-free.
    config_lock: Mutex<()>,
}

impl PublishedReaders {
    fn new() -> Self {
        static NEXT_TOKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            index_token: NEXT_TOKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            config_lock: Mutex::new(()),
            readers: quorix_index::arc_swap::ArcSwap::from_pointee(Vec::new()),
            scaled_fields: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            field_aliases: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            date_formats: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            keyword_normalizers: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            constant_keywords: quorix_index::arc_swap::ArcSwap::from_pointee(BTreeMap::new()),
            random_score_salt: std::sync::atomic::AtomicI32::new(0),
            breakers: quorix_index::arc_swap::ArcSwap::from_pointee(None),
            term_dict_caches: quorix_index::arc_swap::ArcSwap::from_pointee(None),
            filter_cache_slot: quorix_index::arc_swap::ArcSwap::from_pointee(None),
            request_cache: quorix_index::arc_swap::ArcSwap::from_pointee(None),
        }
    }

    pub(crate) fn set_term_dict_caches(&self, caches: Arc<quorix_index::TermDictCaches>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.term_dict_caches.store(Arc::new(Some(caches.clone())));
        for reader in self.readers.load().iter() {
            reader.set_term_dict_caches(caches.clone());
        }
    }

    pub(crate) fn set_filter_cache_slot(&self, slot: Arc<dyn std::any::Any + Send + Sync>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.filter_cache_slot.store(Arc::new(Some(slot.clone())));
        for reader in self.readers.load().iter() {
            reader.set_filter_cache_slot(slot.clone());
        }
    }

    pub(crate) fn set_request_cache(&self, cache: std::sync::Weak<RwLock<RequestCache>>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.request_cache.store(Arc::new(Some(cache.clone())));
        for reader in self.readers.load().iter() {
            Self::attach_request_cache_hook(reader, &cache);
        }
    }

    fn attach_request_cache_hook(
        reader: &Arc<QsegSegmentReader>,
        cache: &std::sync::Weak<RwLock<RequestCache>>,
    ) {
        let token = cache.as_ptr() as usize;
        if token == 0 {
            return;
        }
        let weak = cache.clone();
        let ulid = reader.segment_ulid();
        reader.register_drop_hook(
            token,
            Box::new(move || {
                if let Some(c) = weak.upgrade()
                    && let Ok(mut guard) = c.write()
                {
                    guard.evict_segment(ulid);
                }
            }),
        );
    }

    pub(crate) fn set_breakers(&self, breakers: CircuitBreakerRegistry) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.breakers.store(Arc::new(Some(breakers.clone())));
        for reader in self.readers.load().iter() {
            reader.set_breakers(breakers.clone());
        }
    }

    pub(crate) fn breakers(&self) -> Option<CircuitBreakerRegistry> {
        self.breakers.load().as_ref().clone()
    }

    /// Sets the `random_score` salt (`index name hash << 10 | shard id`) of this shard.
    pub(crate) fn set_random_score_salt(&self, salt: i32) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.random_score_salt
            .store(salt, std::sync::atomic::Ordering::Relaxed);
        for reader in self.readers.load().iter() {
            reader.set_random_score_salt(salt);
        }
    }

    /// Replaces the `scaled_float` factors of the mapping and applies them to the published
    /// readers.
    pub(crate) fn set_date_formats(&self, formats: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let formats = Arc::new(formats);
        self.date_formats.store(Arc::clone(&formats));
        for reader in self.readers.load().iter() {
            reader.set_date_formats_shared(&formats);
        }
    }

    pub(crate) fn set_keyword_normalizers(&self, normalizers: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let normalizers = Arc::new(normalizers);
        self.keyword_normalizers.store(Arc::clone(&normalizers));
        for reader in self.readers.load().iter() {
            reader.set_keyword_normalizers_shared(&normalizers);
        }
    }

    pub(crate) fn set_constant_keywords(&self, values: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let values = Arc::new(values);
        self.constant_keywords.store(Arc::clone(&values));
        for reader in self.readers.load().iter() {
            reader.set_constant_keywords_shared(&values);
        }
    }

    pub(crate) fn set_field_aliases(&self, aliases: BTreeMap<String, String>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let aliases = Arc::new(aliases);
        self.field_aliases.store(Arc::clone(&aliases));
        for reader in self.readers.load().iter() {
            reader.set_field_aliases_shared(&aliases);
        }
    }

    pub(crate) fn set_scaled_fields(&self, factors: BTreeMap<String, f64>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let factors = Arc::new(factors);
        self.scaled_fields.store(Arc::clone(&factors));
        for reader in self.readers.load().iter() {
            reader.set_scaled_fields(&factors);
        }
    }

    /// Returns the currently published readers.
    pub(crate) fn snapshot(&self) -> Arc<Vec<Arc<QsegSegmentReader>>> {
        self.readers.load_full()
    }

    /// Makes `readers` the set searchers and version lookups see.
    ///
    /// Readers already carrying `self.index_token` keep their existing configuration intact.
    pub(crate) fn publish(&self, readers: Vec<Arc<QsegSegmentReader>>) {
        let _guard = self.config_lock.lock().unwrap_or_else(|p| p.into_inner());
        let factors = self.scaled_fields.load();
        let aliases = self.field_aliases.load();
        let formats = self.date_formats.load();
        let normalizers = self.keyword_normalizers.load();
        let constants = self.constant_keywords.load();
        let salt = self
            .random_score_salt
            .load(std::sync::atomic::Ordering::Relaxed);
        let breakers = self.breakers();
        let term_dict_caches = self.term_dict_caches.load();
        let filter_cache_slot = self.filter_cache_slot.load();
        let request_cache = self.request_cache.load();
        for reader in &readers {
            if reader.index_token() == self.index_token {
                continue;
            }
            reader.set_random_score_salt(salt);
            reader.set_scaled_fields(&factors);
            reader.set_field_aliases_shared(&aliases);
            reader.set_date_formats_shared(&formats);
            reader.set_keyword_normalizers_shared(&normalizers);
            reader.set_constant_keywords_shared(&constants);
            if let Some(ref reg) = breakers {
                reader.set_breakers(reg.clone());
            }
            if let Some(ref caches) = **term_dict_caches {
                reader.set_term_dict_caches(caches.clone());
            }
            if let Some(ref slot) = **filter_cache_slot {
                reader.set_filter_cache_slot(slot.clone());
            }
            if let Some(ref req_cache) = **request_cache {
                Self::attach_request_cache_hook(reader, req_cache);
            }
            reader.set_index_token(self.index_token);
        }
        self.readers.store(Arc::new(readers));
    }
}

impl PublishedIdLookup for PublishedReaders {
    fn lookup(&self, id: &str, hash: u64) -> Option<PublishedVersion> {
        let readers = self.readers.load();
        let privilege = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-http engine version resolution",
        );
        let mut best: Option<PublishedVersion> = None;
        for reader in readers.iter().rev() {
            let Some(entry) = reader.lookup_live_id(&privilege, id, hash) else {
                continue;
            };
            let newer = best.is_none_or(|b| {
                (entry.seq_no.as_i64(), entry.version) > (b.seq_no.as_i64(), b.version)
            });
            if newer {
                best = Some(PublishedVersion {
                    seq_no: entry.seq_no,
                    primary_term: entry.primary_term,
                    version: entry.version,
                    segment_ulid: reader.segment_ulid(),
                    doc_id: entry.doc_id,
                });
            }
        }
        best
    }
}

/// Entries of the unrefreshed-document map whose table is kept across a refresh; a map that grew
/// beyond this during a large bulk load is shrunk back so the memory is reusable.
const PENDING_RETAINED_CAPACITY: usize = 4_096;

/// Drops `pending` entries whose documents are already flushed to a segment, deleted, or
/// superseded in `vmap`, and shrinks oversized map capacity back to [`PENDING_RETAINED_CAPACITY`].
fn prune_pending_and_shrink(state: &mut ShardState, vmap: &LiveVersionMap) {
    state.pending.retain(|id, doc| {
        vmap.get(id).is_some_and(|entry| {
            !entry.deleted && entry.segment_ulid.is_none() && entry.seq_no.as_i64() == doc.seq_no
        })
    });
    if state.pending.capacity() > PENDING_RETAINED_CAPACITY {
        state.pending.shrink_to(PENDING_RETAINED_CAPACITY);
    }
}

/// How long deletes may stay in the live docs of a shard that flushes nothing before a refresh
/// writes a commit for them: the `.del` files are rewritten whole, so they are not written on
/// every refresh of a delete-only workload, but a restart must not replay the WAL of hours of
/// deletes either.
const LIVE_DOCS_COMMIT_INTERVAL: Duration = Duration::from_secs(30);

pub(crate) struct PendingDoc {
    pub(crate) seq_no: i64,
    pub(crate) source: Bytes,
    pub(crate) routing: Option<String>,
}

pub(crate) struct SegmentEntry {
    pub(crate) ulid: SegmentUlid,
    pub(crate) reader: Arc<QsegSegmentReader>,
    pub(crate) doc_count: u32,
    pub(crate) qseg_bytes_len: u64,
    pub(crate) file_xxh3_128: u128,
    /// Lower bound of the sequence numbers of the deletes that the live docs of this segment
    /// absorbed but no commit persisted (`i64::MAX` when there are none). Until a commit writes
    /// them to a `.del` file (or a merge drops the deleted documents) they live only in memory,
    /// so the WAL records of these deletes must not be retired before.
    pub(crate) del_floor: i64,
    /// Highest sequence number of the deletes and overwrites that the live docs absorbed since a
    /// commit last persisted them (`i64::MIN` when there are none). An overwrite of a published
    /// document may sit in a buffer that is not in a flushed segment yet; its WAL record is not
    /// durable then either, so the live docs are written to a `.del` file only once everything
    /// up to this sequence number is in a flushed segment (see
    /// [`ShardState::durable_seq_floor`]).
    pub(crate) del_max_seq: i64,
    /// `del_gen` of the live docs that the last successful commit persisted in a `.del` file
    /// (`0` when none did). The live docs are dirty while their generation differs.
    pub(crate) persisted_del_gen: u64,
}

impl SegmentEntry {
    /// `true` when the live docs changed since a commit last persisted them.
    fn live_docs_dirty(&self) -> bool {
        self.reader.del_gen() != self.persisted_del_gen
    }

    /// `true` when the live docs changed and every delete they absorbed is backed by operations
    /// up to `durable_seq_floor` that are in flushed segments, so a commit may write them.
    fn live_docs_persistable(&self, durable_seq_floor: i64) -> bool {
        self.live_docs_dirty() && self.del_max_seq <= durable_seq_floor
    }
}

/// The next background merge chosen by the tiered policy.
enum PlannedMerge {
    /// Positions in `ShardState::segments`.
    Registered(Vec<usize>),
    /// Flushed segments no refresh has registered yet, in flush order.
    Unregistered(Vec<SegmentUlid>),
}

/// Inputs of one segment merge, captured under the shard lock so the merge can run without it.
struct MergeSnapshot {
    inputs: Vec<MergeSegmentInput>,
    retired_ulids: Vec<SegmentUlid>,
    knn_configs: BTreeMap<String, (usize, String)>,
    nested_knn_parents: BTreeMap<String, (String, String)>,
    index_sort: Option<Arc<quorix_index::IndexSortPlan>>,
    file_store: Option<Arc<dyn SegmentFileStore>>,
    /// Lower bound of the sequence numbers of the deletes that reach the sources after the
    /// snapshot: the merged segment carries them in its live docs.
    carry_del_floor: i64,
    /// The sources are flushed segments that no refresh had registered when the snapshot was
    /// taken (they are in the sink only).
    unregistered: bool,
}

/// A serialised merged segment and the reader opened on it.
struct BuiltSegment {
    summary: QsegWriteSummary,
    qseg: Arc<QsegReader>,
    /// Raw bundle kept only for persistence layers without a [`SegmentFileStore`].
    heap_bytes: Option<Arc<[u8]>>,
}

/// Memory limit of the node, detected once; sizes the background merges.
fn merge_memory_limit_bytes() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(quorix_common::detect_memory_limit_bytes)
}

/// Splits `live.len()` segments, given by their live document counts in shard order, into
/// `group_count` runs of consecutive indices with about the same number of live documents. A
/// segment goes to the run that holds the middle of its documents, so the run number never
/// decreases along the shard.
fn consecutive_runs(live: &[u64], group_count: usize) -> Vec<Vec<usize>> {
    let len = live.len();
    let group_count = group_count.min(len).max(1);
    let total: u128 = live.iter().map(|&n| u128::from(n)).sum();
    let mut runs: Vec<Vec<usize>> = vec![Vec::new(); group_count];
    let mut seen = 0u128;
    for (idx, &docs) in live.iter().enumerate() {
        let run = if total == 0 {
            idx * group_count / len
        } else {
            let middle_twice = seen * 2 + u128::from(docs);
            usize::try_from(middle_twice * group_count as u128 / (2 * total))
                .unwrap_or(group_count - 1)
                .min(group_count - 1)
        };
        runs[run].push(idx);
        seen += u128::from(docs);
    }
    runs
}

/// Background merges that may run at the same time on the node: one per 2 GiB of memory limit
/// (at least one, at most four), so the merge heap of all shards together stays bounded.
fn background_merge_permits() -> usize {
    usize::try_from(merge_memory_limit_bytes() / (2 * 1024 * 1024 * 1024))
        .unwrap_or(4)
        .clamp(1, 4)
}

/// Node-wide limit on concurrent background merges.
struct MergePermits {
    state: Mutex<MergePermitState>,
    released: Condvar,
}

struct MergePermitState {
    running: usize,
    /// Next waiting position to hand out.
    next_ticket: u64,
    /// Waiting position that may claim a slot next: waiters are served in arrival order, so a
    /// shard that merges back to back cannot keep the others waiting.
    serving: u64,
    /// Waiting positions whose waiter gave up; `serving` skips them.
    abandoned: BTreeSet<u64>,
}

static BACKGROUND_MERGES: MergePermits = MergePermits {
    state: Mutex::new(MergePermitState {
        running: 0,
        next_ticket: 0,
        serving: 0,
        abandoned: BTreeSet::new(),
    }),
    released: Condvar::new(),
};

/// A running background merge slot of the node; released on drop.
struct MergePermit(&'static MergePermits);

impl MergePermits {
    /// Waits for its turn and until fewer than `limit` background merges run, then claims a slot.
    #[cfg(test)]
    fn acquire(&'static self, limit: usize) -> MergePermit {
        self.acquire_unless(limit, || false)
            .expect("an acquire that never aborts gets a slot")
    }

    /// Like [`Self::acquire`], but gives up its place in the queue and returns `None` as soon as
    /// `abort` returns `true` (checked every few milliseconds while waiting).
    fn acquire_unless(
        &'static self,
        limit: usize,
        abort: impl Fn() -> bool,
    ) -> Option<MergePermit> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        while state.serving != ticket || state.running >= limit {
            if abort() {
                if state.serving == ticket {
                    Self::advance(&mut state);
                } else {
                    state.abandoned.insert(ticket);
                }
                self.released.notify_all();
                return None;
            }
            state = self
                .released
                .wait_timeout(state, Duration::from_millis(10))
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        state.running += 1;
        Self::advance(&mut state);
        // The next waiter may fit in a free slot too.
        self.released.notify_all();
        Some(MergePermit(self))
    }

    /// Moves `serving` to the next waiting position that was not abandoned.
    fn advance(state: &mut MergePermitState) {
        state.serving += 1;
        while state.abandoned.remove(&state.serving) {
            state.serving += 1;
        }
    }
}

impl Drop for MergePermit {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|p| p.into_inner());
        state.running = state.running.saturating_sub(1);
        self.0.released.notify_all();
    }
}

/// Number of `_bulk` requests currently inside [`SingleNodeEngine::bulk_index_documents`].
static BULK_REQUESTS_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
/// Number of merge slots released since process start (background compactions and force merges).
static MERGE_SLOT_RELEASES: AtomicU64 = AtomicU64::new(0);

/// Point-in-time write/merge activity of a node, used to detect when it went idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteActivity {
    /// Monotonic counter over indexed and deleted documents, refreshes and finished merges.
    pub ops: u64,
    /// `true` while a `_bulk` request or a merge is running.
    pub busy: bool,
}

/// Holds a shard's merge slot (`compaction_in_progress`) and releases it on drop.
struct MergeExclusion<'a>(&'a AtomicBool);

impl Drop for MergeExclusion<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
        MERGE_SLOT_RELEASES.fetch_add(1, Ordering::AcqRel);
    }
}

pub(crate) struct ShardState {
    pub(crate) metadata: Arc<IndexMetadata>,
    pub(crate) scratch: MappingScratch,
    pub(crate) arena: DocArenaPool,
    pub(crate) sink: Arc<SearchSegmentSink>,
    pub(crate) segments: Vec<SegmentEntry>,
    pub(crate) registered_flushes: HashSet<SegmentUlid>,
    pub(crate) pending: HashMap<String, PendingDoc>,
    pub(crate) last_refresh_at: Instant,
    /// Highest sequence number `n` for which a refresh saw every operation up to `n` in a
    /// flushed segment of [`Self::segments`] (`-1` before the first refresh). Live docs whose
    /// deletes are all at or below it can be persisted without losing an overwriting document
    /// that is still buffered.
    pub(crate) durable_seq_floor: i64,
    /// Set while the in-memory segment set may be ahead of the durable manifest (a merge
    /// swapped its segments but its commit did not complete); the next refresh writes a commit.
    pub(crate) commit_pending: bool,
    /// Coverage sequence number written by the last successful manifest commit on this shard.
    pub(crate) last_committed_seq_no: Option<u64>,
    /// Superseded segment ULIDs whose physical removal was deferred because the manifest commit
    /// that replaced them returned [`CommitOutcome::VisibleNotDurable`]. Drained only after a
    /// subsequent durable commit succeeds.
    pub(crate) deferred_retire: Vec<SegmentUlid>,
    /// When a commit last persisted live docs (or the shard was created).
    pub(crate) last_live_docs_commit: Instant,
}

impl ShardState {
    /// Bytes of every written segment: the registered ones and those that no refresh has
    /// registered yet. Computed when asked, so that a refresh or write that fails after it wrote
    /// a segment cannot leave an old size behind.
    pub(crate) fn store_size_bytes(&self) -> u64 {
        self.segments
            .iter()
            .map(|s| s.qseg_bytes_len)
            .sum::<u64>()
            .saturating_add(self.sink.unregistered_bytes())
    }
}

/// Proof that the caller currently holds `shard.refresh_lock` (must be acquired before
/// `shard.state`, never after). Required by every refresh path that executes `DwptPool::cut`.
pub(crate) struct RefreshGuard<'a>(#[allow(dead_code)] std::sync::MutexGuard<'a, ()>);

impl IndexShard {
    pub(crate) fn lock_refresh(&self) -> RefreshGuard<'_> {
        RefreshGuard(self.refresh_lock.lock().unwrap_or_else(|p| p.into_inner()))
    }

    pub(crate) fn try_lock_refresh(&self) -> Option<RefreshGuard<'_>> {
        self.refresh_lock.try_lock().ok().map(RefreshGuard)
    }
}

pub(crate) struct IndexShard {
    pub(crate) name: String,
    pub(crate) uuid: IndexUuid,
    pub(crate) key: ShardKey,
    #[cfg_attr(
        not(any(feature = "all-plugins", feature = "plugin-ism")),
        allow(dead_code)
    )]
    pub(crate) created_at_ms: u64,
    pub(crate) mapping_snapshot: quorix_index::arc_swap::ArcSwap<IndexMapping>,
    pub(crate) metadata_snapshot: quorix_index::arc_swap::ArcSwap<IndexMetadata>,
    /// Thread-safe shard DWPT pool with per-slot locks; accessed outside `state` for concurrent
    /// multi-core `_bulk` indexing.
    pub(crate) pool: Arc<DwptPool>,
    /// Concurrency-safe `FieldIdRegistry` shared across parallel indexers.
    pub(crate) registry: RwLock<FieldIdRegistry>,
    /// Serializes refreshes on this shard so `pool.refresh_with_cut()` can run without holding
    /// `state`. Always acquire before `state`, never after.
    pub(crate) refresh_lock: Mutex<()>,
    pub(crate) state: Mutex<ShardState>,
    pub(crate) readers: Arc<PublishedReaders>,
    pub(crate) has_unrefreshed_writes: std::sync::atomic::AtomicBool,
    /// Time of the last search on this shard, in milliseconds on the [`monotonic_ms`] clock.
    pub(crate) last_search_ms: AtomicU64,
    /// `index.search.idle.after` in milliseconds; `u64::MAX` when `index.refresh_interval` is set
    /// explicitly, because such a shard never becomes search idle.
    pub(crate) search_idle_after_ms: AtomicU64,
    /// `index.gc_deletes` in milliseconds: how long a delete tombstone keeps the version of a
    /// deleted document.
    pub(crate) gc_deletes_ms: AtomicU64,
    /// Set when a refresh of buffered writes was skipped (or is being forced) because the shard is
    /// search idle; the next search refreshes before it reads. Cleared by every refresh.
    pub(crate) idle_refresh_pending: AtomicBool,
    /// Write count (`index_total + delete_total`) seen by the last skipped idle refresh.
    pub(crate) idle_writes_seen: AtomicU64,
    /// Time, on the [`monotonic_ms`] clock, since which that write count has not changed.
    pub(crate) idle_quiet_since_ms: AtomicU64,
    /// `delete_total` when the last refresh ran: deletes after it are not published yet.
    pub(crate) deletes_at_last_refresh: AtomicU64,
    pub(crate) compaction_in_progress: AtomicBool,
    /// Cancel flag of the background merge that runs now, if any.
    pub(crate) running_merge_cancel: Mutex<Option<Arc<AtomicBool>>>,
    /// Force merges waiting for the merge slot: no background merge starts while it is non-zero.
    pub(crate) force_merges_waiting: AtomicUsize,
    /// Set once the index is deleted or the node shuts down: no merge starts and a running one
    /// discards its output instead of publishing it.
    pub(crate) merges_stopped: Arc<AtomicBool>,
    /// Set once this shard instance is removed from the live table (for example during in-place
    /// conversion) so writers that waited on its tracker never write into a detached instance.
    pub(crate) detached: AtomicBool,
    pub(crate) translog_async: AtomicBool,
    /// Primary term, global checkpoint and the operations that are kept for the other copies.
    pub(crate) repl: ShardReplication,
    pub(crate) index_total: AtomicU64,
    pub(crate) delete_total: AtomicU64,
    pub(crate) search_total: AtomicU64,
    pub(crate) refresh_total: AtomicU64,
    pub(crate) flush_total: AtomicU64,
    /// Times, failures and gauges that the statistics endpoints report.
    pub(crate) stats: crate::stats_counters::ShardCounters,
}

impl IndexShard {
    /// Asks the background merge that runs now, if any, to stop and discard its output.
    pub(crate) fn cancel_running_merge(&self) {
        if let Some(flag) = self
            .running_merge_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            flag.store(true, Ordering::Release);
        }
    }

    /// Stops the merges of the shard for good: the running ones are cancelled and none starts.
    pub(crate) fn stop_merges(&self) {
        self.merges_stopped.store(true, Ordering::Release);
        self.cancel_running_merge();
    }

    /// Marks this shard instance detached from the live index table and stops its merges.
    pub(crate) fn detach(&self) {
        self.detached.store(true, Ordering::Release);
        self.stop_merges();
    }

    /// `true` once [`Self::detach`] removed this shard instance from the live index table.
    pub(crate) fn is_detached(&self) -> bool {
        self.detached.load(Ordering::Acquire)
    }
}

/// Data stream metadata captured when resolving a `_bulk` fast-path target.
pub(crate) struct DataStreamBulkTarget {
    pub(crate) name: String,
    pub(crate) timestamp_field: String,
    pub(crate) expected_generation: u64,
}

/// Hoisted per-index `_bulk` target state (resolved once per index per bulk request).
pub(crate) struct BulkIndexTarget {
    pub(crate) shard: Arc<IndexShard>,
    pub(crate) metadata: Arc<IndexMetadata>,
    pub(crate) settings: IndexSettings,
    pub(crate) mapping: Arc<IndexMapping>,
    pub(crate) registry: FieldIdRegistry,
    pub(crate) unit_count: u32,
    pub(crate) data_stream: Option<Arc<DataStreamBulkTarget>>,
}

/// One shard unit's eligible `_bulk` items grouped for parallel indexing.
pub(crate) struct BulkGroup<'a> {
    pub(crate) target: Arc<BulkIndexTarget>,
    pub(crate) inputs: Vec<BulkIndexInput<'a>>,
}

/// One `index`/`create` item handed to the concurrent bulk fast path.
pub(crate) struct BulkIndexInput<'a> {
    pub(crate) source: Bytes,
    pub(crate) source_str: Option<&'a str>,
    pub(crate) id: Option<Cow<'a, str>>,
    pub(crate) auto_id: Option<quorix_index::id_index::FlakeId>,
    pub(crate) generated_id: bool,
    pub(crate) create_only: bool,
    pub(crate) if_seq_no: Option<i64>,
    pub(crate) if_primary_term: Option<u64>,
    pub(crate) version: Option<u64>,
    pub(crate) version_type: Option<String>,
    pub(crate) concurrency: ConcurrencyCheck,
}

impl BulkIndexInput<'_> {
    /// Detaches the input from the request buffers it borrows (`source` is a refcounted slice
    /// and stays shared; only the `_id` is copied) so it can move to a pool worker.
    fn to_static(&self) -> BulkIndexInput<'static> {
        BulkIndexInput {
            source: self.source.clone(),
            source_str: None,
            id: self.id.as_deref().map(|id| Cow::Owned(id.to_owned())),
            auto_id: self.auto_id,
            generated_id: self.generated_id,
            create_only: self.create_only,
            if_seq_no: self.if_seq_no,
            if_primary_term: self.if_primary_term,
            version: self.version,
            version_type: self.version_type.clone(),
            concurrency: self.concurrency,
        }
    }
}

/// Resolves a write's [`DocumentId`], keeping the auto-generated fast path when the forwarding
/// node marked the `_id` as freshly generated.
fn doc_id_for_write(
    id: Option<&str>,
    auto_id: Option<quorix_index::id_index::FlakeId>,
    generated_id: bool,
    pool: &quorix_index::dwpt::DwptPool,
) -> Result<DocumentId, quorix_index::id_index::IdIndexError> {
    match id {
        Some(id) if generated_id => {
            if let Ok(flake) = id.parse::<quorix_index::id_index::FlakeId>() {
                Ok(DocumentId::auto_generated(flake))
            } else {
                DocumentId::user_provided(id)
            }
        }
        Some(id) => DocumentId::user_provided(id),
        None => match auto_id {
            Some(flake) => Ok(DocumentId::auto_generated(flake)),
            None => Ok(DocumentId::auto_generated(pool.next_auto_id())),
        },
    }
}

/// Most mapping changes one document write commits before it gives up.
const MAPPING_RETRIES: usize = 8;

/// The engine refused an index operation because of a version conflict.
fn note_index_failure(shard: &IndexShard, err: &QuorixError) {
    if matches!(err, QuorixError::VersionConflict { .. }) {
        shard.stats.on_index_failed(1);
    }
}

/// Result of one attempt to write a document.
enum WriteStep {
    /// The document is indexed.
    Done(WriteOutcome),
    /// The document needs these new fields in the mapping first.
    Mapping(DocMappingGroup),
}

/// Per-document result of the bulk fast path.
pub(crate) enum BulkIndexOutcome {
    /// Indexed via the parallel fast path; state/pending/WAL updated by the caller.
    Indexed {
        outcome: WriteOutcome,
        flushed: bool,
    },
    /// Dynamic mapping discovery (or unregistered field) requires sequential handling.
    NeedsSequential,
    /// Already committed through the sequential fallback path.
    Done(WriteOutcome),
    /// Per-item failure preserving partial-success semantics.
    Failed(QuorixError),
}

fn run_bulk_worker(
    target: &BulkIndexTarget,
    inputs: &[BulkIndexInput<'_>],
    preserve_order_on_fallback: bool,
) -> Vec<BulkIndexOutcome> {
    let mut scratch = MappingScratch::new();
    let mapping_engine = MappingEngine::new();
    let shard = &target.shard;
    let mapping = target.mapping.as_ref();
    let settings = &target.settings;
    let registry = &target.registry;
    let mut out = Vec::with_capacity(inputs.len());
    if mapping_has_nested_fields(mapping) {
        out.resize_with(inputs.len(), || BulkIndexOutcome::NeedsSequential);
        return out;
    }
    let mut deferred_rest = false;
    let mut batch = shard.pool.begin_batch();
    for input in inputs {
        if deferred_rest {
            out.push(BulkIndexOutcome::NeedsSequential);
            continue;
        }
        if target.data_stream.is_some() && !input.create_only {
            let mut pool = DocArenaPool::new();
            if let Err(err) = parse_document_dedup(&input.source, &mut pool) {
                out.push(BulkIndexOutcome::Failed(err));
            } else {
                out.push(BulkIndexOutcome::Failed(QuorixError::IllegalArgument {
                    reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
                }));
            }
            continue;
        }
        let prepared = match match (target.data_stream.as_deref(), input.source_str) {
            (Some(ds), Some(raw_str)) => mapping_engine.prepare_document_utf8_for_data_stream(
                &shard.name,
                &ds.name,
                &ds.timestamp_field,
                mapping,
                settings,
                0,
                raw_str,
                &mut scratch,
            ),
            (Some(ds), None) => mapping_engine.prepare_document_for_data_stream(
                &shard.name,
                &ds.name,
                &ds.timestamp_field,
                mapping,
                settings,
                0,
                &input.source,
                &mut scratch,
            ),
            (None, Some(raw_str)) => mapping_engine
                .prepare_document_utf8_with_scratch_and_settings(
                    &shard.name,
                    mapping,
                    settings,
                    0,
                    raw_str,
                    &mut scratch,
                ),
            (None, None) => mapping_engine.prepare_document_with_scratch_and_settings(
                &shard.name,
                mapping,
                settings,
                0,
                &input.source,
                &mut scratch,
            ),
        }
        .map_err(normalize_mapping_limit_error)
        {
            Ok(prepared) => prepared,
            Err(err) => {
                if let QuorixError::Parsing {
                    reason,
                    line,
                    col,
                    caused_by,
                } = err
                {
                    let prefixed = if reason.starts_with(crate::sax::parser::XCONTENT_PARSE_PREFIX)
                    {
                        reason
                    } else {
                        format!("{}{reason}", crate::sax::parser::XCONTENT_PARSE_PREFIX)
                    };
                    out.push(BulkIndexOutcome::Failed(QuorixError::Parsing {
                        reason: prefixed,
                        line,
                        col,
                        caused_by,
                    }));
                } else {
                    out.push(BulkIndexOutcome::Failed(name_document(
                        shard,
                        input.id.as_deref(),
                        err,
                    )));
                }
                continue;
            }
        };
        if prepared.discovered_delta.is_some() || scratch.has_duplicate_keys() {
            out.push(BulkIndexOutcome::NeedsSequential);
            if preserve_order_on_fallback {
                deferred_rest = true;
            }
            continue;
        }
        let Some(fields) = resolve_dwpt_fields_snapshot(registry, &prepared) else {
            out.push(BulkIndexOutcome::NeedsSequential);
            if preserve_order_on_fallback {
                deferred_rest = true;
            }
            continue;
        };
        let doc_id = match doc_id_for_write(
            input.id.as_deref(),
            input.auto_id,
            input.generated_id,
            &shard.pool,
        ) {
            Ok(doc_id) => doc_id,
            Err(err) => {
                out.push(BulkIndexOutcome::Failed(QuorixError::from(err)));
                continue;
            }
        };
        let doc = DwptDocument {
            id: doc_id,
            op_type: if input.create_only {
                DocOpType::Create
            } else {
                DocOpType::Index
            },
            concurrency: input.concurrency,
            primary_term: PrimaryTerm::new(shard.repl.term()),
            fields: &fields,
            raw_source: &input.source,
        };
        match batch.index_document(&doc) {
            Ok(res) => {
                let flushed = res.auto_flushed_bytes > 0;
                out.push(BulkIndexOutcome::Indexed {
                    outcome: WriteOutcome {
                        index: shard.name.clone(),
                        shard: shard.key.shard,
                        id: res.id,
                        version: res.version,
                        result: match res.result {
                            IndexResultKind::Created => WriteResult::Created,
                            IndexResultKind::Updated => WriteResult::Updated,
                        },
                        seq_no: res.seq_no.as_i64(),
                        primary_term: res.primary_term.as_u64(),
                        forced_refresh: false,
                        shards: ShardAck::single(),
                    },
                    flushed,
                });
            }
            Err(err) => out.push(BulkIndexOutcome::Failed(err)),
        }
    }
    out
}

pub(crate) use crate::search_phase::is_shard_error;

fn no_embedding_provider(model_id: Option<&str>) -> QuorixError {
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
fn segment_row(position: usize, reader: &QsegSegmentReader, size_bytes: u64) -> SegmentRow {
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

/// Result of a run over the shards that did not fail.
pub(crate) struct PartialRun<T> {
    /// What the run returned.
    pub(crate) value: T,
    /// The scope the run used: the targets that did not fail.
    pub(crate) scope: SearchScope,
    /// Positions of those targets in the scope the run started with.
    pub(crate) kept: Vec<usize>,
    /// The targets that failed.
    pub(crate) failures: Vec<ShardSearchFailure>,
}

/// One physical shard unit pinned inside a [`TargetSnapshot`].
#[derive(Clone)]
pub(crate) struct UnitSlice {
    /// Position of the owning index inside `SearchScope::resolved.indices`.
    pub(crate) target: usize,
    /// Shard engine of this unit.
    pub(crate) shard: Arc<IndexShard>,
    /// Range of this unit's segments inside `TargetSnapshot::segments`.
    pub(crate) segments: std::ops::Range<usize>,
}

/// Segments of all targets of one search. They are collected once, so that every step of the
/// search (hits, aggregations, highlighting, later scroll pages) reads the same documents.
#[derive(Clone)]
pub(crate) struct TargetSnapshot {
    pub(crate) segments: Vec<Arc<dyn SegmentReader>>,
    /// The same segments without the rules of a user.
    pub(crate) readers: Vec<Arc<QsegSegmentReader>>,
    /// Position of the owning target for every segment.
    pub(crate) owners: Vec<usize>,
    /// Representative shard per target, in target order.
    pub(crate) shards: Vec<Arc<IndexShard>>,
    /// Deletion generation of every segment.
    pub(crate) del_gens: Vec<u64>,
    /// Identity of every segment.
    pub(crate) ulids: Vec<SegmentUlid>,
    /// Rules of the user for every target; empty when nothing is hidden.
    pub(crate) rules: Vec<Arc<SecurityContext>>,
    /// Physical shard units when at least one target in the scope is split (empty for
    /// single-unit scopes so they keep today's path with zero extra allocation).
    pub(crate) units: Vec<UnitSlice>,
}

/// Resolved targets of a search together with their pinned segments.
#[derive(Clone)]
pub struct SearchScope {
    pub(crate) resolved: ResolvedTarget,
    pub(crate) snapshot: Arc<TargetSnapshot>,
    /// Derived fields of the request; their overlays are already in the snapshot.
    pub(crate) request_derived: Arc<BTreeMap<String, quorix_index::DerivedFieldSpec>>,
    /// `stats` groups the request named; its searches are counted under them as well.
    pub(crate) stats_groups: Vec<String>,
    /// Segments of the shards that failed only when they looked for documents. A search with
    /// `dfs_query_then_fetch` has collected their statistics before.
    pub(crate) counted: Vec<Arc<dyn SegmentReader>>,
    /// Base `_shard_doc` ordinal per index for cross-node/multi-index searches (empty when 0).
    pub(crate) shard_bases: BTreeMap<String, u32>,
    /// Full searched shard list per split index when a query contains `slice`.
    pub(crate) slice_shards: BTreeMap<String, Vec<u32>>,
}

/// What a query step keeps for its fetch step: the request of every index and the state of the
/// coordinator. It is dropped with the search; the segments belong to the [`SearchScope`].
pub(crate) struct QueryContext {
    groups: Vec<quorix_search::SearchGroup>,
    analyzers: Arc<AnalyzerRegistry>,
    state: quorix_search::QueryState,
    force_shard_doc: bool,
}

impl std::ops::Deref for SearchScope {
    type Target = ResolvedTarget;

    fn deref(&self) -> &ResolvedTarget {
        &self.resolved
    }
}

impl SearchScope {
    /// Segments of the target at `position`.
    pub(crate) fn segment_range(&self, position: usize) -> std::ops::Range<usize> {
        let owners = &self.snapshot.owners;
        owners.partition_point(|&o| o < position)..owners.partition_point(|&o| o <= position)
    }

    /// Whether this scope uses separate physical shard-unit groups.
    pub(crate) fn has_unit_groups(&self) -> bool {
        !self.snapshot.units.is_empty()
    }

    /// Number of search groups (physical units when split, otherwise target indices).
    pub(crate) fn group_count(&self) -> usize {
        if self.snapshot.units.is_empty() {
            self.resolved.indices.len()
        } else {
            self.snapshot.units.len()
        }
    }

    /// Target index position owning `group`.
    pub(crate) fn group_target(&self, group: usize) -> usize {
        if self.snapshot.units.is_empty() {
            group
        } else {
            self.snapshot.units[group].target
        }
    }

    /// Shard engine owning `group`.
    pub(crate) fn group_shard(&self, group: usize) -> Option<&Arc<IndexShard>> {
        if self.snapshot.units.is_empty() {
            self.snapshot.shards.get(group)
        } else {
            self.snapshot.units.get(group).map(|u| &u.shard)
        }
    }

    /// Segment range inside `snapshot.segments` belonging to `group`.
    pub(crate) fn group_segment_range(&self, group: usize) -> std::ops::Range<usize> {
        if self.snapshot.units.is_empty() {
            self.segment_range(group)
        } else {
            self.snapshot.units[group].segments.clone()
        }
    }

    /// Visits every pinned shard unit in this scope (or every target shard when single-unit).
    pub(crate) fn for_each_shard(&self, mut f: impl FnMut(&Arc<IndexShard>)) {
        if self.snapshot.units.is_empty() {
            for shard in &self.snapshot.shards {
                f(shard);
            }
        } else {
            for unit in &self.snapshot.units {
                f(&unit.shard);
            }
        }
    }

    /// Per-segment unit owner ids and matching index names for partial aggregation execution.
    pub(crate) fn unit_owners_and_names(&self) -> (Vec<usize>, Vec<String>) {
        let mut unit_owners = Vec::with_capacity(self.snapshot.segments.len());
        let mut unit_names = Vec::with_capacity(self.snapshot.units.len());
        for (unit_idx, unit) in self.snapshot.units.iter().enumerate() {
            unit_names.push(self.resolved.indices[unit.target].clone());
            unit_owners.resize(unit_owners.len() + unit.segments.len(), unit_idx);
        }
        (unit_owners, unit_names)
    }

    /// The scope of the targets at `positions` (ascending), with their segments only.
    pub(crate) fn restrict(&self, positions: &[usize]) -> SearchScope {
        let raw = self.snapshot.as_ref();
        let mut snapshot = TargetSnapshot {
            segments: Vec::new(),
            readers: Vec::new(),
            owners: Vec::new(),
            shards: Vec::with_capacity(positions.len()),
            del_gens: Vec::new(),
            ulids: Vec::new(),
            rules: Vec::new(),
            units: Vec::new(),
        };
        for (owner, &position) in positions.iter().enumerate() {
            if raw.units.is_empty() {
                for segment in self.segment_range(position) {
                    snapshot.segments.push(Arc::clone(&raw.segments[segment]));
                    snapshot.readers.push(Arc::clone(&raw.readers[segment]));
                    snapshot.owners.push(owner);
                    snapshot.del_gens.push(raw.del_gens[segment]);
                    snapshot.ulids.push(raw.ulids[segment]);
                }
            } else {
                for unit in raw.units.iter().filter(|u| u.target == position) {
                    let start = snapshot.segments.len();
                    for segment in unit.segments.clone() {
                        snapshot.segments.push(Arc::clone(&raw.segments[segment]));
                        snapshot.readers.push(Arc::clone(&raw.readers[segment]));
                        snapshot.owners.push(owner);
                        snapshot.del_gens.push(raw.del_gens[segment]);
                        snapshot.ulids.push(raw.ulids[segment]);
                    }
                    let end = snapshot.segments.len();
                    snapshot.units.push(UnitSlice {
                        target: owner,
                        shard: Arc::clone(&unit.shard),
                        segments: start..end,
                    });
                }
            }
            snapshot.shards.push(Arc::clone(&raw.shards[position]));
            if let Some(rules) = raw.rules.get(position) {
                snapshot.rules.push(Arc::clone(rules));
            }
        }
        let indices: Vec<String> = positions
            .iter()
            .map(|&position| self.resolved.indices[position].clone())
            .collect();
        let index_filters = self
            .resolved
            .index_filters
            .iter()
            .filter(|(name, _)| indices.contains(name))
            .map(|(name, filters)| (name.clone(), filters.clone()))
            .collect();
        let index_shards = self
            .resolved
            .index_shards
            .iter()
            .filter(|(name, _)| indices.contains(name))
            .map(|(name, shards)| (name.clone(), shards.clone()))
            .collect();
        SearchScope {
            resolved: ResolvedTarget {
                indices,
                index_filters,
                index_shards,
                unassigned_shards: self.resolved.unassigned_shards,
            },
            snapshot: Arc::new(snapshot),
            request_derived: Arc::clone(&self.request_derived),
            stats_groups: self.stats_groups.clone(),
            counted: self.counted.clone(),
            shard_bases: self.shard_bases.clone(),
            slice_shards: self.slice_shards.clone(),
        }
    }

    /// The scope keeping only the shard units at `kept_units` (ascending).
    pub(crate) fn restrict_units(&self, kept_units: &[usize]) -> SearchScope {
        let raw = self.snapshot.as_ref();
        if raw.units.is_empty() {
            return self.clone();
        }
        let mut snapshot = TargetSnapshot {
            segments: Vec::new(),
            readers: Vec::new(),
            owners: Vec::new(),
            shards: Vec::new(),
            del_gens: Vec::new(),
            ulids: Vec::new(),
            rules: Vec::new(),
            units: Vec::with_capacity(kept_units.len()),
        };
        let mut indices = Vec::new();
        let mut target_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut index_shards: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
        for &unit_idx in kept_units {
            let unit = &raw.units[unit_idx];
            let owner = match target_map.get(&unit.target) {
                Some(&existing) => existing,
                None => {
                    let pos = indices.len();
                    target_map.insert(unit.target, pos);
                    indices.push(self.resolved.indices[unit.target].clone());
                    snapshot.shards.push(Arc::clone(&raw.shards[unit.target]));
                    if let Some(rules) = raw.rules.get(unit.target) {
                        snapshot.rules.push(Arc::clone(rules));
                    }
                    pos
                }
            };
            let start = snapshot.segments.len();
            for segment in unit.segments.clone() {
                snapshot.segments.push(Arc::clone(&raw.segments[segment]));
                snapshot.readers.push(Arc::clone(&raw.readers[segment]));
                snapshot.owners.push(owner);
                snapshot.del_gens.push(raw.del_gens[segment]);
                snapshot.ulids.push(raw.ulids[segment]);
            }
            let end = snapshot.segments.len();
            index_shards
                .entry(indices[owner].clone())
                .or_default()
                .insert(unit.shard.key.shard);
            snapshot.units.push(UnitSlice {
                target: owner,
                shard: Arc::clone(&unit.shard),
                segments: start..end,
            });
        }
        let index_filters = self
            .resolved
            .index_filters
            .iter()
            .filter(|(name, _)| indices.contains(name))
            .map(|(name, filters)| (name.clone(), filters.clone()))
            .collect();
        SearchScope {
            resolved: ResolvedTarget {
                indices,
                index_filters,
                index_shards,
                unassigned_shards: self.resolved.unassigned_shards,
            },
            snapshot: Arc::new(snapshot),
            request_derived: Arc::clone(&self.request_derived),
            stats_groups: self.stats_groups.clone(),
            counted: self.counted.clone(),
            shard_bases: self.shard_bases.clone(),
            slice_shards: self.slice_shards.clone(),
        }
    }

    /// Counts a lookup of the request cache for the shards of the scope.
    pub(crate) fn note_request_cache(&self, hit: bool) {
        for shard in &self.snapshot.shards {
            let counter = if hit {
                &shard.stats.request_cache_hits
            } else {
                &shard.stats.request_cache_misses
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Name of the index that owns the segment.
    fn index_of_segment(&self, segment: usize) -> &str {
        self.snapshot
            .owners
            .get(segment)
            .and_then(|&owner| self.resolved.indices.get(owner))
            .map_or("", String::as_str)
    }

    /// Segments with the document positions of the hits that belong to them, one entry per target
    /// that has hits: target position, and per hit its position in `hits`, segment and document.
    pub(crate) fn hits_by_target(
        &self,
        hits: &[quorix_search::SearchHitDocument],
    ) -> BTreeMap<usize, Vec<(usize, usize, u32)>> {
        let mut out: BTreeMap<usize, Vec<(usize, usize, u32)>> = BTreeMap::new();
        for (pos, hit) in hits.iter().enumerate() {
            if let Some(&owner) = self.snapshot.owners.get(hit.segment_index) {
                out.entry(owner)
                    .or_default()
                    .push((pos, hit.segment_index, hit.doc_id));
            }
        }
        out
    }
}

fn ensure_timestamp_field_mapping(mapping: &mut IndexMapping, timestamp_field: &str) {
    if mapping.get_field_path(timestamp_field).is_some() {
        return;
    }
    let parts: Vec<&str> = timestamp_field.split('.').collect();
    if parts.len() == 1 {
        mapping.fields.insert(
            timestamp_field.to_owned(),
            FieldMapping::new(timestamp_field, FieldType::Date),
        );
        return;
    }
    let Some((&leaf, ancestors)) = parts.split_last() else {
        return;
    };
    let mut node = FieldMapping::new(leaf, FieldType::Date);
    for &seg in ancestors.iter().rev() {
        let mut parent = FieldMapping::new(seg, FieldType::Object);
        parent.sub_fields.insert(node.name.clone(), node);
        node = parent;
    }
    mapping.fields.entry(node.name.clone()).or_insert(node);
}

fn matches_ds_pattern(name: &str, filter: Option<&str>) -> bool {
    let Some(raw) = filter else {
        return true;
    };
    let raw = raw.trim();
    if raw.is_empty() || raw == "*" || raw == "_all" {
        return true;
    }
    raw.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .any(|p| wildcard_match(p, name))
}

fn validate_data_stream_timestamp(
    canonical: &[u8],
    timestamp_field: &str,
    data_stream: &str,
) -> QuorixResult<()> {
    let mut pool = DocArenaPool::new();
    let parsed = parse_document_dedup(canonical, &mut pool)?;
    let mut current: Option<&ArenaValue<'_>> = None;
    let mut parts = timestamp_field.split('.');
    if let Some(first) = parts.next() {
        current = parsed.root.get(first);
    }
    for seg in parts {
        match current {
            Some(ArenaValue::Object(obj)) => current = obj.get(seg),
            _ => {
                current = None;
                break;
            }
        }
    }
    let valid = match current {
        Some(ArenaValue::Str(s)) => is_valid_timestamp_str(s),
        Some(ArenaValue::Number(n)) => {
            if let Some(v) = n.as_i64() {
                is_valid_timestamp_i64(v)
            } else {
                false
            }
        }
        _ => false,
    };
    if !valid {
        return Err(QuorixError::MapperParsing {
            reason: "failed to parse".to_owned(),
            index: Some(data_stream.to_owned()),
            caused_by: Some(Box::new(quorix_common::CausedBy::new(
                "illegal_argument_exception",
                format!(
                    "documents must contain a single-valued timestamp field '{timestamp_field}' of date type"
                ),
            ))),
        });
    }
    Ok(())
}

fn parse_inline_aliases(body: &[u8]) -> QuorixResult<Option<BTreeMap<String, AliasDefinition>>> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return Ok(None);
    };
    let Some(aliases_obj) = val.get("aliases").and_then(serde_json::Value::as_object) else {
        return Ok(None);
    };
    let mut out = BTreeMap::new();
    for (alias_name, def_val) in aliases_obj {
        let mut def = AliasDefinition::default();
        if let Some(obj) = def_val.as_object() {
            if let Some(f) = obj.get("filter").filter(|v| v.is_object()) {
                def.filter =
                    Some(
                        serde_json::to_string(f).map_err(|err| QuorixError::Internal {
                            reason: format!("failed to serialize alias filter: {err}"),
                            caused_by: None,
                        })?,
                    );
            }
            def.index_routing = obj
                .get("index_routing")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            def.search_routing = obj
                .get("search_routing")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let routing = obj
                .get("routing")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            if def.index_routing.is_none() {
                def.index_routing = routing.clone();
            }
            if def.search_routing.is_none() {
                def.search_routing = routing;
            }
            def.routing = None;
            def.is_write_index = obj
                .get("is_write_index")
                .and_then(serde_json::Value::as_bool);
            def.is_hidden = obj.get("is_hidden").and_then(serde_json::Value::as_bool);
        }
        out.insert(alias_name.clone(), def);
    }
    Ok(Some(out))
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

fn script_uses_score(spec: &quorix_query::ScriptSpec) -> bool {
    let source = spec.source.as_bytes();
    let needle = b"_score";
    let mut from = 0;
    while let Some(pos) = source[from..]
        .windows(needle.len())
        .position(|window| window == needle)
    {
        let start = from + pos;
        let end = start + needle.len();
        let left_ok = start == 0 || !is_script_ident_byte(source[start - 1]);
        let right_ok = end == source.len() || !is_script_ident_byte(source[end]);
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

fn is_script_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn agg_tree_needs_scores(tree: &quorix_agg::AggTree) -> bool {
    use quorix_agg::{AggKind, MetricAggSpec};
    tree.iter().any(|(_, spec)| {
        let value_source_score = spec
            .value_sources
            .iter()
            .any(|vs| vs.script.as_ref().is_some_and(script_uses_score));
        let self_needs = value_source_score
            || match &spec.kind {
                AggKind::Metric(MetricAggSpec::TopHits(_) | MetricAggSpec::TopMetrics(_))
                | AggKind::Sampler(_)
                | AggKind::DiversifiedSampler(_) => true,
                AggKind::Metric(
                    MetricAggSpec::Avg(s)
                    | MetricAggSpec::Sum(s)
                    | MetricAggSpec::Min(s)
                    | MetricAggSpec::Max(s)
                    | MetricAggSpec::ValueCount(s)
                    | MetricAggSpec::Stats(s),
                ) => s.script.as_ref().is_some_and(script_uses_score),
                AggKind::Metric(MetricAggSpec::Cardinality(s)) => {
                    s.script.as_ref().is_some_and(script_uses_score)
                }
                AggKind::ScriptedMetric(s) => script_uses_score(&s.map_script),
                AggKind::Terms(s) => s.script.as_ref().is_some_and(script_uses_score),
                AggKind::Histogram(s) => s.script.as_ref().is_some_and(script_uses_score),
                _ => false,
            };
        self_needs || agg_tree_needs_scores(&spec.sub_aggs)
    })
}

fn too_many_buckets_error(limit: u64, actual: u64) -> QuorixError {
    quorix_agg::too_many_buckets_error(limit, actual)
}

fn declared_bucket_count(tree: &quorix_agg::AggTree) -> u64 {
    use quorix_agg::{AggKind, AggTree};

    fn walk(tree: &AggTree) -> u64 {
        let mut total = 0u64;
        for (_, spec) in tree.iter() {
            let own: u64 = match &spec.kind {
                AggKind::Terms(spec) => spec.size as u64,
                AggKind::MultiTerms(spec) => spec.size as u64,
                AggKind::SignificantTerms(spec) => spec.size as u64,
                AggKind::SignificantText(spec) => spec.size as u64,
                AggKind::AdjacencyMatrix(spec) => {
                    let n = spec.filters.len() as u64;
                    n.saturating_add(n.saturating_mul(n.saturating_sub(1)) / 2)
                }
                AggKind::Histogram(spec) => spec.extended_bounds.as_ref().map_or(0, |bounds| {
                    if spec.interval > 0.0
                        && spec.interval.is_finite()
                        && bounds.min.is_finite()
                        && bounds.max.is_finite()
                    {
                        let span = (bounds.max - bounds.min).max(0.0);
                        (span / spec.interval).ceil() as u64 + 1
                    } else {
                        0
                    }
                }),
                AggKind::DateHistogram(spec) => {
                    match (spec.fixed_interval.as_ref(), spec.extended_bounds.as_ref()) {
                        (Some(interval), Some(bounds)) if interval.millis > 0 => {
                            match (&bounds.min, &bounds.max) {
                                (
                                    quorix_agg::DateBound::EpochMillis(min),
                                    quorix_agg::DateBound::EpochMillis(max),
                                ) => {
                                    let span = max.saturating_sub(*min).max(0);
                                    (span / interval.millis) as u64 + 1
                                }
                                _ => 0,
                            }
                        }
                        _ => 0,
                    }
                }
                AggKind::AutoDateHistogram(spec) => spec.buckets as u64,
                AggKind::Range(spec) => spec.ranges.len() as u64,
                AggKind::DateRange(spec) => spec.ranges.len() as u64,
                AggKind::IpRange(spec) => spec.ranges.len() as u64,
                AggKind::Composite(spec) => spec.size as u64,
                AggKind::GeoDistance(spec) => spec.ranges.len() as u64,
                AggKind::GeohashGrid(spec) => spec.size as u64,
                AggKind::GeotileGrid(spec) => spec.size as u64,
                AggKind::GeohexGrid(spec) => spec.size as u64,
                AggKind::Filter(_)
                | AggKind::Missing(_)
                | AggKind::Global(_)
                | AggKind::Sampler(_)
                | AggKind::DiversifiedSampler(_)
                | AggKind::Nested(_)
                | AggKind::ReverseNested(_)
                | AggKind::Children(_)
                | AggKind::Parent(_) => 1,
                _ => 0,
            };
            total = total
                .saturating_add(own)
                .saturating_add(walk(&spec.sub_aggs));
        }
        total
    }

    walk(tree)
}

fn returned_bucket_count_map(map: &BTreeMap<String, quorix_agg::AggResult>) -> u64 {
    map.values()
        .map(returned_bucket_count)
        .fold(0u64, u64::saturating_add)
}

fn returned_bucket_count(result: &quorix_agg::AggResult) -> u64 {
    use quorix_agg::AggResult;
    match result {
        AggResult::Terms(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::MultiTerms(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::RareTerms(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::SignificantTerms(res) | AggResult::SignificantText(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::AdjacencyMatrix(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Histogram(quorix_agg::HistogramResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Histogram(quorix_agg::HistogramResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateHistogram(quorix_agg::DateHistogramResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateHistogram(quorix_agg::DateHistogramResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::AutoDateHistogram(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Range(quorix_agg::RangeResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Range(quorix_agg::RangeResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateRange(quorix_agg::DateRangeResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::DateRange(quorix_agg::DateRangeResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::IpRange(quorix_agg::IpRangeResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::IpRange(quorix_agg::IpRangeResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Composite(res) => res
            .buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Filter(res)
        | AggResult::Missing(res)
        | AggResult::Global(res)
        | AggResult::Sampler(res)
        | AggResult::DiversifiedSampler(res)
        | AggResult::Nested(res)
        | AggResult::ReverseNested(res)
        | AggResult::Children(res)
        | AggResult::Parent(res) => 1u64.saturating_add(returned_bucket_count_map(&res.sub_aggs)),
        AggResult::Filters(quorix_agg::FiltersResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::Filters(quorix_agg::FiltersResult::Anonymous { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::GeoDistance(quorix_agg::GeoDistanceResult::Unkeyed { buckets }) => buckets
            .iter()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::GeoDistance(quorix_agg::GeoDistanceResult::Keyed { buckets }) => buckets
            .values()
            .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
            .sum(),
        AggResult::GeohashGrid(res) | AggResult::GeotileGrid(res) | AggResult::GeohexGrid(res) => {
            res.buckets
                .iter()
                .map(|b| 1u64.saturating_add(returned_bucket_count_map(&b.sub_aggs)))
                .sum()
        }
        AggResult::Metric(_) | AggResult::Pipeline(_) | AggResult::ScriptedMetric(_) => 0,
    }
}

pub(crate) fn enforce_returned_bucket_limit(
    results: &BTreeMap<String, quorix_agg::AggResult>,
    limit: u64,
) -> QuorixResult<()> {
    let total = returned_bucket_count_map(results);
    if total > limit {
        Err(too_many_buckets_error(limit, total))
    } else {
        Ok(())
    }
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

/// Converts a mapping-group rejection into the OpenSearch HTTP error surface.
///
/// `total_fields.limit` violations surface as `400 illegal_argument_exception` mentioning the
/// canonical `index.mapping.total_fields.limit` setting name.
/// Fields that the root and the nested objects of one document add to the mapping.
#[derive(Default)]
struct DiscoveredFields {
    /// The index mapping with the added fields; `None` while there are none.
    mapping: Option<IndexMapping>,
    /// The added fields as one group, so that they are accepted or refused together.
    group: Option<DocMappingGroup>,
}

impl DiscoveredFields {
    fn add(
        &mut self,
        index: &str,
        metadata: &IndexMetadata,
        group: &DocMappingGroup,
    ) -> QuorixResult<()> {
        let refused = |reason| mapping_rejection_error(index, &reason);
        crate::mapping_limits::check_dynamic(&group.fields, &metadata.settings)?;
        let mapping = self.mapping.get_or_insert_with(|| metadata.mapping.clone());
        let (fields, _, _) = stage_mapping_group(
            group,
            &mapping.fields,
            mapping.total_field_count(),
            metadata.settings.total_fields_limit,
        )
        .map_err(refused)?;
        mapping.fields.extend(fields);

        let mut merged: BTreeMap<String, FieldMapping> = self
            .group
            .take()
            .into_iter()
            .flat_map(|group| group.fields)
            .map(|field| (field.name.clone(), field))
            .collect();
        let (fields, _, _) = stage_mapping_group(group, &merged, 0, usize::MAX).map_err(refused)?;
        merged.extend(fields);
        self.group = Some(DocMappingGroup::new(
            group.doc_group_id,
            merged.into_values().collect(),
        ));
        Ok(())
    }
}

pub(crate) fn mapping_rejection_error(index: &str, reason: &MappingRejectionReason) -> QuorixError {
    match reason {
        MappingRejectionReason::TotalFieldsLimitExceeded {
            limit,
            current,
            attempted,
        } => {
            let _ = (index, current, attempted);
            QuorixError::IllegalArgument {
                reason: format!("Limit of total fields [{limit}] has been exceeded"),
            }
        }
        other => QuorixError::MapperParsing {
            reason: other.to_string(),
            index: Some(index.to_owned()),
            caused_by: None,
        },
    }
}

/// Adds the id of the document to the error of a field value. A document without an id is
/// refused before it gets one, so the error names the next id.
fn name_document(shard: &IndexShard, id: Option<&str>, err: QuorixError) -> QuorixError {
    quorix_index::with_document_id(err, || {
        id.map_or_else(
            || DocumentId::auto_generated(shard.pool.next_auto_id()).to_id_string(),
            str::to_owned,
        )
    })
}

fn normalize_mapping_limit_error(err: QuorixError) -> QuorixError {
    if let QuorixError::MapperParsing {
        ref reason,
        ref index,
        ..
    } = err
        && (reason.contains("limit of total fields") || reason.contains("Limit of nested fields"))
    {
        let _ = index;
        return QuorixError::IllegalArgument {
            reason: reason.replacen("limit of", "Limit of", 1),
        };
    }
    err
}

/// Returns `true` when `key` (canonical dotted setting name) is a static/non-dynamic index
/// setting that cannot be updated on an open index.
fn is_non_dynamic_index_setting(key: &str) -> bool {
    crate::index_settings::is_known(key) && !crate::index_settings::is_dynamic(key)
}

/// `random_score` salt of a shard: Java `String.hashCode` of the index name shifted left by 10,
/// or-ed with the shard id.
fn random_score_salt(index: &str, shard: u32) -> i32 {
    let hash = index.encode_utf16().fold(0_i32, |h, unit| {
        h.wrapping_mul(31).wrapping_add(i32::from(unit))
    });
    (hash << 10) | i32::try_from(shard).unwrap_or(0)
}

/// Validates an OpenSearch index name for creation.
pub fn validate_index_name(name: &str) -> QuorixResult<()> {
    let invalid = |reason: &str| QuorixError::InvalidIndexName {
        index: name.to_owned(),
        reason: format!("Invalid index name [{name}], {reason}"),
    };
    if name.chars().any(|c| {
        matches!(
            c,
            '\\' | '/' | '*' | '?' | '"' | '<' | '>' | '|' | ' ' | ','
        )
    }) {
        return Err(invalid(
            "must not contain the following characters [ , \", *, \\, <, |, ,, >, /, ?]",
        ));
    }
    if name.is_empty() {
        return Err(invalid("must not be empty"));
    }
    if name.contains('#') {
        return Err(invalid("must not contain '#'"));
    }
    if name.contains(':') {
        return Err(invalid("must not contain ':'"));
    }
    if name.starts_with(['_', '-', '+']) {
        return Err(invalid("must not start with '_', '-', or '+'"));
    }
    if name.len() > 255 {
        return Err(invalid(&format!(
            "index name is too long, ({} > 255)",
            name.len()
        )));
    }
    if name == "." || name == ".." {
        return Err(invalid("must not be '.' or '..'"));
    }
    if name.chars().any(|c| c.is_uppercase()) {
        return Err(invalid("must be lowercase"));
    }
    Ok(())
}

#[cfg(test)]
fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn validate_alias_filter(filter: Option<&str>) -> QuorixResult<()> {
    if let Some(raw) = filter {
        if raw.trim().is_empty() {
            return Err(QuorixError::Parsing {
                reason: "alias filter must not be empty".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        parse_query_dsl(raw)?;
    }
    Ok(())
}

fn validate_alias_map_filters(aliases: &BTreeMap<String, AliasDefinition>) -> QuorixResult<()> {
    for def in aliases.values() {
        validate_alias_filter(def.filter.as_deref())?;
    }
    Ok(())
}

pub(crate) fn wrap_query_with_alias_filters(
    user_query: &Query,
    filters: &[String],
) -> QuorixResult<Query> {
    if filters.is_empty() {
        return Ok(user_query.clone());
    }
    let filter_clause = if filters.len() == 1 {
        parse_query_dsl(&filters[0])?
    } else {
        let mut should = Vec::with_capacity(filters.len());
        for f in filters {
            should.push(parse_query_dsl(f)?);
        }
        Query::Bool(BoolQuery {
            must: Vec::new(),
            filter: Vec::new(),
            should,
            must_not: Vec::new(),
            minimum_should_match: Some(quorix_query::MinimumShouldMatch::Simple(
                quorix_query::MsmSimple::Integer(1),
            )),
            boost: 1.0,
        })
    };
    Ok(Query::Bool(BoolQuery {
        must: vec![user_query.clone()],
        filter: vec![filter_clause],
        should: Vec::new(),
        must_not: Vec::new(),
        minimum_should_match: None,
        boost: 1.0,
    }))
}

pub(crate) fn wrap_json_query_with_alias_filters(
    query: serde_json::Value,
    filters: &[String],
) -> QuorixResult<serde_json::Value> {
    if filters.is_empty() {
        return Ok(query);
    }
    let parse = |raw: &str| {
        serde_json::from_str::<serde_json::Value>(raw).map_err(|err| QuorixError::Parsing {
            reason: format!("invalid alias filter query: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })
    };
    let filter_clause = if filters.len() == 1 {
        parse(&filters[0])?
    } else {
        let mut should = Vec::with_capacity(filters.len());
        for f in filters {
            should.push(parse(f)?);
        }
        serde_json::json!({
            "bool": {
                "should": should,
                "minimum_should_match": 1,
            }
        })
    };
    Ok(serde_json::json!({
        "bool": {
            "must": [query],
            "filter": [filter_clause],
        }
    }))
}

/// Canonicalizes a source slice into raw UTF-8 JSON bytes with last-key-wins deduplication.
fn canonical_source(arena: &mut DocArenaPool, source: &[u8]) -> QuorixResult<Vec<u8>> {
    let doc = parse_document_dedup(source, arena)?;
    Ok(match doc.codec_path {
        SourceCodecPath::RawUtf8ZeroReencode { bytes, .. } => bytes.to_vec(),
        SourceCodecPath::ReencodeRequired { .. } => {
            let mut out = Vec::with_capacity(source.len());
            crate::json_out::write_dedup_object(&mut out, &doc.root);
            out
        }
    })
}

/// Propagates `doc_values: false` settings from `mapping` into the shard's DWPT pool.
fn sync_doc_values_from_mapping(shard: &IndexShard, mapping: &IndexMapping) {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        registry: &FieldIdRegistry,
        pool: &DwptPool,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if let Some(field_id) = registry.get(&path) {
                // Shapes keep an internal column that feeds the shape index.
                pool.set_field_doc_values(
                    field_id,
                    field.doc_values
                        || matches!(
                            field.field_type,
                            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint
                        ),
                );
                pool.set_field_indexed(field_id, field.indexed);
                pool.set_field_skip_term_dict(field_id, field.field_type == FieldType::Ip);
                pool.set_field_text_options(
                    field_id,
                    &text_field_options_with_subfields(&path, field, registry),
                );
            }
            if !field.sub_fields.is_empty() {
                walk(&path, &field.sub_fields, registry, pool);
            }
        }
    }
    let reg = shard.registry.read().unwrap_or_else(|p| p.into_inner());
    walk("", &mapping.fields, &reg, &shard.pool);
}

fn text_field_options_with_subfields(
    path: &str,
    field: &FieldMapping,
    registry: &FieldIdRegistry,
) -> quorix_index::TextFieldOptions {
    let mut options = quorix_index::text_field_options(field);
    if field.field_type == FieldType::Text && field.indexed {
        let params = quorix_index::field_params(field);
        if params.index_phrases {
            options.phrase_field =
                registry.get(&format!("{path}{}", quorix_index::FAST_PHRASE_SUFFIX));
        }
        if let Some(cfg) = params.index_prefixes
            && let Some(prefix_fid) =
                registry.get(&format!("{path}{}", quorix_index::INDEX_PREFIX_SUFFIX))
        {
            options.prefix_field = Some((
                prefix_fid,
                u32::try_from(cfg.min_chars.max(1)).unwrap_or(1),
                u32::try_from(cfg.max_chars.max(1)).unwrap_or(1),
            ));
        }
    }
    options
}

/// Resolves prepared field names to `FieldId`s against the shard registry, taking only a read
/// lock on the common already-registered path.
fn resolve_dwpt_fields<'a>(
    registry: &RwLock<FieldIdRegistry>,
    prepared: &'a PreparedDocument<'_>,
) -> Vec<(FieldId, &'a str, DwptFieldValue<'a>)> {
    {
        let reg = registry.read().unwrap_or_else(|p| p.into_inner());
        if prepared
            .fields
            .iter()
            .all(|field| reg.get(&field.field_name).is_some())
        {
            return prepared
                .fields
                .iter()
                .map(|field| {
                    let id = reg.get(&field.field_name).expect("checked present");
                    (id, field.field_name.as_str(), field.value.as_dwpt_value())
                })
                .collect();
        }
    }
    let mut reg = registry.write().unwrap_or_else(|p| p.into_inner());
    prepared
        .fields
        .iter()
        .map(|field| {
            let id = reg.get_or_assign(&field.field_name);
            (id, field.field_name.as_str(), field.value.as_dwpt_value())
        })
        .collect()
}

/// Lock-free field resolution against a per-worker registry snapshot; returns `None` if a field
/// is not yet registered (caller falls back to sequential dynamic-mapping handling).
fn resolve_dwpt_fields_snapshot<'a>(
    registry: &FieldIdRegistry,
    prepared: &'a PreparedDocument<'_>,
) -> Option<Vec<(FieldId, &'a str, DwptFieldValue<'a>)>> {
    let mut fields = Vec::with_capacity(prepared.fields.len());
    for field in &prepared.fields {
        let id = registry.get(&field.field_name)?;
        fields.push((id, field.field_name.as_str(), field.value.as_dwpt_value()));
    }
    Some(fields)
}

fn merge_objects(out: &mut Vec<u8>, base: &DedupObject<'_>, patch: &DedupObject<'_>) {
    out.push(b'{');
    let mut first = true;
    for field in base.iter() {
        if !first {
            out.push(b',');
        }
        first = false;
        crate::json_out::write_key(out, field.key);
        match (patch.get(field.key), &field.value) {
            (Some(ArenaValue::Object(p)), ArenaValue::Object(b)) => merge_objects(out, b, p),
            (Some(replacement), _) => write_arena_value(out, replacement),
            (None, original) => write_arena_value(out, original),
        }
    }
    for field in patch.iter() {
        if base.get(field.key).is_some() {
            continue;
        }
        if !first {
            out.push(b',');
        }
        first = false;
        crate::json_out::write_key(out, field.key);
        write_arena_value(out, &field.value);
    }
    out.push(b'}');
}

// ---------------------------------------------------------------------------------------------
// SingleNodeEngine
// ---------------------------------------------------------------------------------------------

/// Synchronous metadata-store boundary used by [`SingleNodeEngine`].
///
/// Production single-node runs wrap [`LocalWalMetadataStore`], while multi-node tests can inject
/// an Raft-backed adapter that commits through OpenRaft while exposing the same synchronous
/// delta API to the engine's write paths.
pub trait SyncMetadataStore: MetadataStore {
    /// Synchronously validates, commits, and returns the deterministic apply outcome.
    fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome>;

    /// Synchronously commits `delta` only when this node leads, refusing instead of forwarding a
    /// full-document snapshot to another leader. Single-node stores delegate to
    /// [`Self::apply_delta_sync`].
    fn apply_delta_sync_local_leader(
        &self,
        delta: ClusterStateDelta,
    ) -> QuorixResult<ApplyOutcome> {
        self.apply_delta_sync(delta)
    }

    /// Atomically rewrites matching `PutCustom` records in a local metadata WAL file.
    /// Non-local stores return `Ok(0)`.
    fn scrub_custom_records(
        &self,
        _target_kind: &str,
        _target_id: &str,
        _transform: &mut dyn FnMut(&str) -> Option<String>,
    ) -> QuorixResult<usize> {
        Ok(0)
    }
}

impl SyncMetadataStore for LocalWalMetadataStore {
    fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        LocalWalMetadataStore::apply_delta_sync(self, delta)
    }

    fn scrub_custom_records(
        &self,
        target_kind: &str,
        target_id: &str,
        transform: &mut dyn FnMut(&str) -> Option<String>,
    ) -> QuorixResult<usize> {
        LocalWalMetadataStore::scrub_custom_records(self, target_kind, target_id, transform)
    }
}

/// Type-erased synchronous metadata store held by [`SingleNodeEngine`].
pub struct EngineMetadataStore {
    inner: Arc<dyn SyncMetadataStore>,
}

impl std::fmt::Debug for EngineMetadataStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineMetadataStore")
            .field("state_version", &self.current_state().state_version)
            .finish()
    }
}

impl EngineMetadataStore {
    /// Wraps a caller-supplied synchronous metadata store implementation.
    #[must_use]
    pub fn from_sync(inner: Arc<dyn SyncMetadataStore>) -> Arc<Self> {
        Arc::new(Self { inner })
    }

    /// Wraps a local WAL metadata store.
    #[must_use]
    pub fn from_local(store: Arc<LocalWalMetadataStore>) -> Arc<Self> {
        Self::from_sync(store)
    }

    /// Returns the latest committed cluster-state snapshot.
    #[must_use]
    pub fn current_state(&self) -> Arc<ClusterState> {
        self.inner.current_state()
    }

    /// Applies a metadata delta synchronously.
    pub fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        self.inner.apply_delta_sync(delta)
    }

    /// Applies a metadata delta synchronously only when this node leads.
    pub fn apply_delta_sync_local_leader(
        &self,
        delta: ClusterStateDelta,
    ) -> QuorixResult<ApplyOutcome> {
        self.inner.apply_delta_sync_local_leader(delta)
    }

    /// Atomically scrubs matching `PutCustom` records in a local metadata WAL file.
    pub fn scrub_custom_records(
        &self,
        target_kind: &str,
        target_id: &str,
        transform: &mut dyn FnMut(&str) -> Option<String>,
    ) -> QuorixResult<usize> {
        self.inner
            .scrub_custom_records(target_kind, target_id, transform)
    }
}

impl MetadataStore for EngineMetadataStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.inner.current_state()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        self.inner.last_leader_contact_ms()
    }

    fn is_caught_up(&self) -> bool {
        self.inner.is_caught_up()
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.inner.wait_for_security_epoch(epoch, timeout)
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        self.inner.apply_delta(delta)
    }

    fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.inner.subscribe()
    }

    fn wait_for_state_version(
        &self,
        version: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.inner.wait_for_state_version(version, timeout)
    }
}

type FilterCacheKey = (u64, SegmentUlid, u64, String);
const MAX_FILTER_CACHE_ENTRIES: usize = 1024;
/// Upper bound on the heap bytes held by cached filter bitsets (64 MiB).
const MAX_FILTER_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Per-segment filter match set kept as packed 64-bit words (one 1024-doc window is 16 words).
type FilterBitset = Arc<quorix_common::FixedBitset>;

/// One segment's filter evaluation: match bitset, per-doc scores (only when scores were
/// requested) and the number of matches when the executor already counted them.
type SegmentFilterEval = (quorix_query::SegmentFilterMatch, Option<usize>);

/// Runs the query of every index over all segments of that index, so that the scores use the
/// statistics of the whole shard. Returns the matches and the scores of each segment.
#[allow(clippy::type_complexity)]
fn scored_matches_per_segment(
    segments: &[Arc<dyn SegmentReader>],
    owners: &[usize],
    per_target_queries: &[Query],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    breakers: &CircuitBreakerRegistry,
) -> QuorixResult<(
    Vec<quorix_agg::SegmentMatches>,
    Vec<hashbrown::HashMap<u32, f32>>,
)> {
    let bitset_bytes: u64 = segments
        .iter()
        .map(|s| u64::from(s.effective_live_docs(sec).max_doc()).div_ceil(8))
        .sum();
    let _req_res = breakers.reserve(quorix_common::BreakerKind::Request, bitset_bytes)?;
    let mut hits: Vec<Vec<quorix_query::SearchHit>> = vec![Vec::new(); segments.len()];
    for (target, query) in per_target_queries.iter().enumerate() {
        let ordinals: Vec<usize> = (0..segments.len())
            .filter(|&i| owners.get(i).copied().unwrap_or(0) == target)
            .collect();
        let shard: Vec<&dyn SegmentReader> =
            ordinals.iter().map(|&i| segments[i].as_ref()).collect();
        let result = quorix_query::execute_query_on_shard(
            query,
            &shard,
            sec,
            analyzers,
            quorix_query::QueryExecOptions::default(),
        )?;
        for hit in result.hits {
            hits[ordinals[hit.segment_index]].push(hit);
        }
    }
    Ok(hits
        .into_iter()
        .zip(segments)
        .map(|(hits, segment)| {
            let max_doc = segment.effective_live_docs(sec).max_doc();
            (
                quorix_agg::SegmentMatches::bitset(Arc::new(bitset_from_hits(max_doc, &hits))),
                hits.iter().map(|h| (h.doc_id, h.score)).collect(),
            )
        })
        .unzip())
}

/// A cached per-segment filter result: empty, all live docs, dense bitset with cached count,
/// or sorted ids when matches are sparse.
#[derive(Clone)]
enum CachedFilter {
    Empty,
    All,
    Dense { bits: FilterBitset, ones: u64 },
    Sparse { ids: Arc<[u32]> },
}

impl CachedFilter {
    /// Packs `bits` sparsely when `matches * 32 < max_doc` (4 bytes/match vs 1 bit/doc).
    fn from_bitset(bits: &FilterBitset) -> Self {
        use quorix_common::BitsetView;
        Self::from_bitset_counted(bits, bits.count_ones() as usize)
    }

    /// Like [`Self::from_bitset`] for callers that already know the number of set bits.
    fn from_bitset_counted(bits: &FilterBitset, matches: usize) -> Self {
        use quorix_common::BitsetView;
        if matches == 0 {
            return Self::Empty;
        }
        let len_bits = bits.len_bits();
        if matches.saturating_mul(32) < len_bits as usize {
            let mut ids = Vec::with_capacity(matches);
            let mut next = bits.next_set_bit(0);
            while let Some(doc) = next {
                ids.push(doc);
                next = doc.checked_add(1).and_then(|n| bits.next_set_bit(n));
            }
            Self::Sparse { ids: ids.into() }
        } else {
            Self::Dense {
                bits: Arc::clone(bits),
                ones: matches as u64,
            }
        }
    }

    /// Match set for aggregation workers; sparse entries hand out their sorted ids directly
    /// (no expansion into a bitset) and dense entries retain their precomputed popcount.
    fn to_matches(&self) -> quorix_agg::SegmentMatches {
        match self {
            Self::Empty => quorix_agg::SegmentMatches::none(),
            Self::All => quorix_agg::SegmentMatches::all(),
            Self::Dense { bits, ones } => {
                quorix_agg::SegmentMatches::bitset_counted(Arc::clone(bits), *ones)
            }
            Self::Sparse { ids } => quorix_agg::SegmentMatches::sorted_ids(Arc::clone(ids)),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Empty | Self::All => 0,
            Self::Dense { bits, .. } => filter_bitset_bytes(bits),
            Self::Sparse { ids, .. } => ids.len().saturating_mul(std::mem::size_of::<u32>()),
        }
    }
}

fn reserve_cache_bytes(
    reservation: &mut Option<quorix_common::MemoryReservation>,
    breakers: Option<&CircuitBreakerRegistry>,
    bytes: usize,
) -> bool {
    let Some(reg) = breakers else {
        return true;
    };
    let target = bytes as u64;
    match reservation {
        Some(res) => {
            if target > res.bytes() {
                res.grow(target - res.bytes()).is_ok()
            } else {
                res.shrink(res.bytes() - target);
                true
            }
        }
        None => match reg.reserve(quorix_common::BreakerKind::Fielddata, target) {
            Ok(res) => {
                *reservation = Some(res);
                true
            }
            Err(_) => false,
        },
    }
}

/// Bounded filter cache: tracks bytes with a running counter, evicts oldest entries first, and
/// accounts retained bytes against [`quorix_common::BreakerKind::Fielddata`].
struct FilterCache {
    map: hashbrown::HashMap<FilterCacheKey, CachedFilter>,
    order: std::collections::VecDeque<FilterCacheKey>,
    bytes: usize,
    max_bytes: usize,
    breakers: Option<CircuitBreakerRegistry>,
    reservation: Option<quorix_common::MemoryReservation>,
    hits: AtomicU64,
    misses: AtomicU64,
    cache_count: u64,
    evictions: u64,
}

impl Default for FilterCache {
    fn default() -> Self {
        Self {
            map: hashbrown::HashMap::new(),
            order: std::collections::VecDeque::new(),
            bytes: 0,
            max_bytes: MAX_FILTER_CACHE_BYTES,
            breakers: None,
            reservation: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            cache_count: 0,
            evictions: 0,
        }
    }
}

impl FilterCache {
    fn with_budget(budget: &MemoryBudget) -> Self {
        Self {
            max_bytes: (budget.foyer_cache_bytes / 4)
                .clamp(1024 * 1024, MAX_FILTER_CACHE_BYTES as u64) as usize,
            ..Self::default()
        }
    }

    fn bind_breakers(&mut self, breakers: CircuitBreakerRegistry) {
        let cap = (breakers.limit_bytes(quorix_common::BreakerKind::Fielddata) / 10)
            .clamp(1024 * 1024, MAX_FILTER_CACHE_BYTES as u64) as usize;
        self.max_bytes = cap;
        self.reservation = None;
        self.breakers = Some(breakers);
        while self.bytes > self.max_bytes && !self.order.is_empty() {
            if let Some(oldest) = self.order.pop_front()
                && let Some(old) = self.map.remove(&oldest)
            {
                self.bytes = self.bytes.saturating_sub(old.heap_bytes());
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes) {
            self.evictions = self.evictions.saturating_add(self.map.len() as u64);
            self.map.clear();
            self.order.clear();
            self.bytes = 0;
            self.reservation = None;
        } else if self.bytes == 0 {
            self.reservation = None;
        }
    }

    fn get(&self, key: &FilterCacheKey) -> Option<quorix_agg::SegmentMatches> {
        let hit = self.map.get(key).map(CachedFilter::to_matches);
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    fn stats(&self) -> quorix_query::QueryCacheStatsSnapshot {
        quorix_query::QueryCacheStatsSnapshot {
            memory_size_in_bytes: self.bytes as u64,
            hit_count: self.hits.load(Ordering::Relaxed),
            miss_count: self.misses.load(Ordering::Relaxed),
            cache_size: self.map.len() as u64,
            cache_count: self.cache_count,
            evictions: self.evictions,
        }
    }

    /// Inserts `value`; an entry larger than the whole budget is rejected without touching the
    /// rest, otherwise the oldest entries are evicted until it fits.
    fn insert(&mut self, key: FilterCacheKey, value: CachedFilter) {
        let size = value.heap_bytes();
        if size > self.max_bytes || self.map.contains_key(&key) {
            return;
        }
        while self.map.len() >= MAX_FILTER_CACHE_ENTRIES
            || self.bytes.saturating_add(size) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.map.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(old.heap_bytes());
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        let next_bytes = self.bytes.saturating_add(size);
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), next_bytes) {
            let _ = reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
            return;
        }
        self.bytes = next_bytes;
        self.cache_count = self.cache_count.saturating_add(1);
        self.order.push_back(key.clone());
        self.map.insert(key, value);
    }

    fn evict_segment(&mut self, cache_id: u64) {
        if cache_id == 0 {
            return;
        }
        let mut removed = 0usize;
        self.order.retain(|k| {
            if k.0 == cache_id {
                if let Some(old) = self.map.remove(k) {
                    removed = removed.saturating_add(old.heap_bytes());
                }
                false
            } else {
                true
            }
        });
        if removed > 0 {
            self.bytes = self.bytes.saturating_sub(removed);
            if self.bytes == 0 {
                self.reservation = None;
            } else {
                let _ =
                    reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
            }
        }
    }
}

#[inline]
fn filter_bitset_bytes(bits: &quorix_common::FixedBitset) -> usize {
    use quorix_common::BitsetView;
    bits.word_count().saturating_mul(std::mem::size_of::<u64>())
}

/// Builds a segment match bitset from query hits; duplicate hits collapse naturally.
fn bitset_from_hits(max_doc: u32, hits: &[quorix_query::SearchHit]) -> quorix_common::FixedBitset {
    let len = hits
        .iter()
        .map(|h| h.doc_id.saturating_add(1))
        .max()
        .unwrap_or(0)
        .max(max_doc);
    let mut bits = quorix_common::FixedBitset::new_empty(len);
    for hit in hits {
        bits.set(hit.doc_id);
    }
    bits
}

pub(crate) const MAX_REQUEST_CACHE_ENTRIES: usize = 512;
/// Upper bound on total heap bytes retained by the shard request cache (`16 MiB`).
pub(crate) const MAX_REQUEST_CACHE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct RequestCacheKey {
    /// Sorted per-index `(IndexUuid, [(SegmentUlid, del_gen)])` generation fingerprint.
    pub(crate) shard_generations: Vec<(IndexUuid, Vec<(SegmentUlid, u64)>)>,
    pub(crate) security_epoch: u64,
    pub(crate) principal_id: String,
    pub(crate) tenant: quorix_common::Tenant,
    pub(crate) body: Vec<u8>,
    pub(crate) query_params: String,
}

fn request_cache_entry_bytes(key: &RequestCacheKey, value: &Bytes) -> usize {
    key.body
        .len()
        .saturating_add(key.query_params.len())
        .saturating_add(key.principal_id.len())
        .saturating_add(value.len())
}

pub(crate) struct RequestCache {
    entries: hashbrown::HashMap<RequestCacheKey, Bytes>,
    order: std::collections::VecDeque<RequestCacheKey>,
    bytes: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
    breakers: Option<CircuitBreakerRegistry>,
    reservation: Option<quorix_common::MemoryReservation>,
}

impl std::fmt::Debug for RequestCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestCache")
            .field("entries", &self.entries.len())
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl Default for RequestCache {
    fn default() -> Self {
        Self {
            entries: hashbrown::HashMap::new(),
            order: std::collections::VecDeque::new(),
            bytes: 0,
            max_bytes: MAX_REQUEST_CACHE_BYTES,
            max_entry_bytes: MAX_REQUEST_CACHE_BYTES / 4,
            breakers: None,
            reservation: None,
        }
    }
}

impl RequestCache {
    fn with_budget(budget: &MemoryBudget) -> Self {
        let max_bytes = (budget.foyer_cache_bytes / 8)
            .clamp(512 * 1024, MAX_REQUEST_CACHE_BYTES as u64) as usize;
        Self {
            max_bytes,
            max_entry_bytes: max_bytes / 4,
            ..Self::default()
        }
    }

    fn bind_breakers(&mut self, breakers: CircuitBreakerRegistry) {
        let cap = (breakers.limit_bytes(quorix_common::BreakerKind::Fielddata) / 16)
            .clamp(512 * 1024, MAX_REQUEST_CACHE_BYTES as u64) as usize;
        self.max_bytes = cap;
        self.max_entry_bytes = cap / 4;
        self.reservation = None;
        self.breakers = Some(breakers);
        while self.bytes > self.max_bytes && !self.order.is_empty() {
            if let Some(oldest) = self.order.pop_front()
                && let Some(old) = self.entries.remove(&oldest)
            {
                self.bytes = self
                    .bytes
                    .saturating_sub(request_cache_entry_bytes(&oldest, &old));
            }
        }
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes) {
            self.clear();
        } else if self.bytes == 0 {
            self.reservation = None;
        }
    }

    pub(crate) fn get(&self, key: &RequestCacheKey) -> Option<Bytes> {
        self.entries.get(key).cloned()
    }

    pub(crate) fn insert(&mut self, key: RequestCacheKey, value: Bytes) {
        let new_size = request_cache_entry_bytes(&key, &value);
        if new_size > self.max_entry_bytes || new_size > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.get(&key) {
            let old_size = request_cache_entry_bytes(&key, old);
            let next_bytes = self.bytes.saturating_sub(old_size).saturating_add(new_size);
            if next_bytes > self.max_bytes {
                return;
            }
            if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), next_bytes) {
                return;
            }
            self.bytes = next_bytes;
            self.entries.insert(key, value);
            return;
        }
        while self.entries.len() >= MAX_REQUEST_CACHE_ENTRIES
            || self.bytes.saturating_add(new_size) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                self.entries.clear();
                self.bytes = 0;
                break;
            };
            if let Some(old) = self.entries.remove(&oldest) {
                self.bytes = self
                    .bytes
                    .saturating_sub(request_cache_entry_bytes(&oldest, &old));
            }
        }
        let next_bytes = self.bytes.saturating_add(new_size);
        if !reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), next_bytes) {
            let _ = reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
            return;
        }
        self.bytes = next_bytes;
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.bytes = 0;
        self.reservation = None;
    }

    pub(crate) fn evict_segment(&mut self, ulid: SegmentUlid) {
        let mut removed = 0usize;
        self.order.retain(|k| {
            let matches = k
                .shard_generations
                .iter()
                .any(|(_, segs)| segs.iter().any(|(u, _)| *u == ulid));
            if matches {
                if let Some(old) = self.entries.remove(k) {
                    removed = removed.saturating_add(request_cache_entry_bytes(k, &old));
                }
                false
            } else {
                true
            }
        });
        self.shrink_after_evict(removed);
    }

    pub(crate) fn evict_index(&mut self, uuid: IndexUuid) {
        let mut removed = 0usize;
        self.order.retain(|k| {
            let matches = k.shard_generations.iter().any(|(id, _)| *id == uuid);
            if matches {
                if let Some(old) = self.entries.remove(k) {
                    removed = removed.saturating_add(request_cache_entry_bytes(k, &old));
                }
                false
            } else {
                true
            }
        });
        self.shrink_after_evict(removed);
    }

    fn shrink_after_evict(&mut self, removed: usize) {
        if removed == 0 {
            return;
        }
        self.bytes = self.bytes.saturating_sub(removed);
        if self.bytes == 0 {
            self.reservation = None;
        } else {
            let _ = reserve_cache_bytes(&mut self.reservation, self.breakers.as_ref(), self.bytes);
        }
    }

    /// Bytes the cached answers of the searches that touch the index `uuid` hold, keys included;
    /// an entry over several indices is shared equally.
    pub(crate) fn bytes_of(&self, uuid: IndexUuid) -> u64 {
        let mut total = 0u64;
        for (key, value) in &self.entries {
            let owners = key.shard_generations.len() as u64;
            if owners == 0 || !key.shard_generations.iter().any(|(id, _)| *id == uuid) {
                continue;
            }
            let size = (key.body.len() + key.query_params.len() + key.principal_id.len()) as u64
                + value.len() as u64;
            total = total.saturating_add(size / owners);
        }
        total
    }
}

/// Real single-node engine managing live indices, mappings, settings, and shard segments.
pub struct SingleNodeEngine {
    pub(crate) store: Arc<EngineMetadataStore>,
    pub(crate) persistence: Option<Arc<dyn NodePersistence>>,
    pub(crate) indices: RwLock<BTreeMap<String, Vec<Arc<IndexShard>>>>,
    multi_shard_indices: RwLock<BTreeSet<String>>,
    filter_cache: Arc<RwLock<FilterCache>>,
    pub(crate) request_cache: Arc<RwLock<RequestCache>>,
    term_dict_caches: Arc<quorix_index::TermDictCaches>,
    segment_filter_cache: quorix_query::SegmentFilterCache,
    /// Cluster state version (shifted left by one, plus one when an index has the rollup setting)
    /// that the last scan of the indices for the rollup setting saw; zero before the first scan.
    pub(crate) rollup_flag_seen: AtomicU64,
    pub(crate) cluster_settings: RwLock<ClusterSettings>,
    pub(crate) node_auto_create_index: RwLock<Option<String>>,
    pub(crate) allocation: crate::allocation::Ledger,
    pub(crate) async_searches: crate::async_search::AsyncSearchStore,
    pub(crate) coordinator: LocalSearchCoordinator,
    pub(crate) pools: Arc<ThreadPoolRegistry>,
    pub(crate) analyzers: Arc<AnalyzerRegistry>,
    pub(crate) index_analyzers: RwLock<BTreeMap<String, Arc<AnalyzerRegistry>>>,
    pub(crate) knn_cache: Arc<quorix_index::KnnGraphCache>,
    pub(crate) knn_models: RwLock<BTreeMap<String, crate::knn_handler::KnnModelRecord>>,
    pub(crate) unreadable_knn_models: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) search_pipelines:
        RwLock<BTreeMap<String, Arc<quorix_search::SearchPipelineDefinition>>>,
    pub(crate) unreadable_search_pipelines: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) search_contexts: Arc<SnapshotContextRegistry>,
    pub(crate) script_cache: Arc<quorix_search::quorix_painless::ScriptCache>,
    pub(crate) stored_scripts: RwLock<BTreeMap<String, crate::scripts_handler::StoredScriptRecord>>,
    pub(crate) unreadable_stored_scripts: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) unreadable_datasources: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) unreadable_snapshot_repos: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) neural_stats: Arc<crate::neural_handler::NeuralStats>,
    pub(crate) embedding_provider: RwLock<Option<Arc<dyn quorix_query::EmbeddingProvider>>>,
    pub(crate) neural_provider: RwLock<Option<Arc<dyn quorix_search::NeuralInferenceProvider>>>,
    pub(crate) dangling_indices: Arc<quorix_cluster::DanglingIndicesManager>,
    /// Sends the operations of this node's primaries to the other copies; unset on a node
    /// that runs alone.
    pub(crate) replication_hook: std::sync::OnceLock<Arc<dyn ReplicationHook>>,
    /// Query steps of searches that another node received, waiting for their fetch step.
    pub(crate) node_steps: crate::remote_search::Contexts<Box<crate::core_handler::HeldSearch>>,
    /// Coordinator-held lookahead buffers for multi-cluster HTTP scroll searches.
    pub(crate) remote_scroll_contexts: crate::remote_search::Contexts<
        Arc<tokio::sync::Mutex<crate::remote_clusters::RemoteScrollState>>,
    >,
    pub(crate) remote_pit_contexts:
        crate::remote_search::Contexts<crate::remote_clusters::RemotePitState>,
    /// Open point-in-time SQL/PPL remote scan contexts waiting for page or close steps.
    pub(crate) sql_scan_steps: crate::remote_search::Contexts<crate::sql_remote::SqlScanContext>,
    /// Time that the searches this node received spent in their phases.
    request_stats: crate::request_phases::RequestStats,
    /// Set on a node of a cluster, which answers the steps of a search.
    node_steps_enabled: std::sync::atomic::AtomicBool,
    /// Sends a write that this node may not run as non-primary to the primary.
    pub(crate) remote_writer: std::sync::OnceLock<Arc<dyn crate::remote_write::RemoteWriter>>,
    /// No-ops of failed writes that no replication took along yet.
    pub(crate) pending_noops: AtomicUsize,
    /// Copies that are being recovered: the operations that reached them meanwhile.
    recoveries: Mutex<HashMap<ShardKey, recovery::RecoveryEntry>>,
    pub(crate) remote_clusters: Arc<RemoteClusterRegistry>,
    pub(crate) remote_cluster_runtime: Arc<crate::remote_clusters::RemoteClusterRuntime>,
    pub(crate) ccr_replication: Arc<CcrReplicationManager>,
    pub(crate) wlm: Arc<WlmManager>,
    cluster: RwLock<Arc<dyn crate::cluster_service::ClusterService>>,
    pub(crate) follow: crate::state_follow::FollowState,
    pub(crate) cluster_admin: Arc<crate::cluster_extra_handler::ClusterAdminState>,
    pub(crate) shard_allocator: Arc<quorix_cluster::BalancedShardAllocator>,
    pub(crate) watermark_monitor: Arc<quorix_cluster::WatermarkMonitor>,
    pub(crate) remote_store_restore: RwLock<Option<Arc<dyn RemoteStoreRestoreCoordinator>>>,
    pub(crate) pull_ingestion: RwLock<BTreeMap<String, Arc<quorix_cluster::PullIngestionIndex>>>,
    pub(crate) pull_ingestion_storage: Arc<SimStorageIo>,
    pub(crate) flood_stage_blocked_indices: RwLock<std::collections::BTreeSet<String>>,
    pub(crate) security_freshness_guard:
        RwLock<Option<Arc<quorix_security::CoordinatorFreshnessGuard>>>,
    pub(crate) security_config_store: Arc<quorix_security::SecurityConfigStore>,
    http_security: RwLock<Option<Arc<crate::security_gate::HttpSecurityState>>>,
    breakers: RwLock<CircuitBreakerRegistry>,
    pub(crate) ml_state: Arc<crate::ml_handler::MlHttpState>,
    pub(crate) ml_runtime: Arc<crate::ml_runtime::MlRuntime>,
    pub(crate) sql_ppl_service: Arc<quorix_plugins::quorix_sql_ppl::SqlPplService>,
    pub(crate) plugin_registry: Arc<quorix_plugins::PluginRegistry>,
    /// Serializes background and test-driven job rounds on this node so two rounds never overlap.
    pub(crate) job_round_lock: std::sync::Mutex<()>,
    pub(crate) clock: Arc<dyn QuorixClock>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) ism_clock: Arc<crate::ism_live_backend::SingleNodeIsmClock>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) ism_backend: Arc<crate::ism_live_backend::SingleNodeIsmBackend>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) ism_engine: Arc<quorix_plugins::IsmEngine>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    job_hooks: Arc<crate::alerting_jobs::JobHooks>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
    pub(crate) ltr_engine: Arc<quorix_plugins::LtrEngine>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
    pub(crate) top_queries_tracker: Arc<quorix_plugins::TopQueriesTracker>,
    pub(crate) snapshot_engine: Arc<quorix_plugins::SnapshotEngine>,
    pub(crate) indexing_buffer_bytes: usize,
    /// Write-buffer memory shared by the DWPT pools of all indices of this node.
    pub(crate) write_budget: Arc<quorix_index::NodeWriteBudget>,
    started: Instant,
}

impl std::fmt::Debug for SingleNodeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleNodeEngine")
            .field("indices", &self.list_index_names())
            .finish_non_exhaustive()
    }
}

impl SingleNodeEngine {
    /// Returns the dangling indices registry attached to this engine.
    #[must_use]
    pub const fn dangling_indices(&self) -> &Arc<quorix_cluster::DanglingIndicesManager> {
        &self.dangling_indices
    }

    /// Returns the remote-cluster (CCS) registry attached to this engine.
    #[must_use]
    pub const fn remote_clusters(&self) -> &Arc<RemoteClusterRegistry> {
        &self.remote_clusters
    }

    /// Returns the remote-cluster runtime (allowlist, static seeds, credentials).
    #[must_use]
    pub const fn remote_cluster_runtime(
        &self,
    ) -> &Arc<crate::remote_clusters::RemoteClusterRuntime> {
        &self.remote_cluster_runtime
    }

    /// Sets `cluster.remote.allowlist` for runtime-configured remote cluster addresses.
    pub fn set_remote_cluster_allowlist(&self, patterns: Vec<String>) {
        self.remote_cluster_runtime.set_allowlist(patterns);
    }

    /// Sets the node-level default for `action.auto_create_index`.
    pub fn set_node_auto_create_index(&self, value: String) -> QuorixResult<()> {
        crate::cluster_settings::parse_auto_create_value(&value)?;
        *self
            .node_auto_create_index
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Some(value);
        Ok(())
    }

    /// Returns the node-level default for `action.auto_create_index`, if configured.
    #[must_use]
    pub fn node_auto_create_index(&self) -> Option<String> {
        self.node_auto_create_index
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Sets credentials loaded from node config file or environment for remote clusters.
    pub fn set_remote_cluster_credentials(
        &self,
        creds: BTreeMap<String, crate::remote_clusters::RemoteClusterCredentials>,
    ) {
        self.remote_cluster_runtime.set_credentials(creds);
    }

    /// Registers a static remote cluster from node startup config and trusts its seed authorities
    /// for that alias.
    pub fn register_static_remote_cluster(
        &self,
        config: quorix_cluster::RemoteClusterConfig,
    ) -> QuorixResult<()> {
        self.remote_cluster_runtime
            .register_static(&self.remote_clusters, config)
    }

    /// Registers a remote cluster in the CCS registry.
    pub fn register_remote_cluster(
        &self,
        config: quorix_cluster::RemoteClusterConfig,
    ) -> QuorixResult<()> {
        self.remote_clusters.register(config)
    }

    /// Returns the Cross-Cluster Replication (CCR) manager attached to this engine.
    #[must_use]
    pub const fn ccr(&self) -> &Arc<CcrReplicationManager> {
        &self.ccr_replication
    }

    /// Alias for [`Self::ccr`].
    #[must_use]
    pub const fn ccr_replication(&self) -> &Arc<CcrReplicationManager> {
        &self.ccr_replication
    }

    /// Returns the Workload Management (WLM) manager attached to this engine.
    #[must_use]
    pub const fn wlm(&self) -> &Arc<WlmManager> {
        &self.wlm
    }

    /// Returns the auxiliary cluster admin state (voting exclusions, decommission awareness).
    #[must_use]
    pub const fn cluster_admin(&self) -> &Arc<crate::cluster_extra_handler::ClusterAdminState> {
        &self.cluster_admin
    }

    /// Returns the balanced shard allocator attached to this engine.
    #[must_use]
    pub const fn shard_allocator(&self) -> &Arc<quorix_cluster::BalancedShardAllocator> {
        &self.shard_allocator
    }

    /// Returns the disk watermark monitor attached to this engine.
    #[must_use]
    pub const fn watermark_monitor(&self) -> &Arc<quorix_cluster::WatermarkMonitor> {
        &self.watermark_monitor
    }

    /// Registers the remote-store restore hook triggered by `POST /_remotestore/_restore`.
    pub fn set_remote_store_restore_coordinator(
        &self,
        coordinator: Option<Arc<dyn RemoteStoreRestoreCoordinator>>,
    ) {
        *self
            .remote_store_restore
            .write()
            .unwrap_or_else(|e| e.into_inner()) = coordinator;
    }

    /// Registers a concrete remote-store restore hook implementation.
    pub fn register_remote_store_restore_coordinator<C>(&self, coordinator: Arc<C>)
    where
        C: RemoteStoreRestoreCoordinator + 'static,
    {
        let coordinator: Arc<dyn RemoteStoreRestoreCoordinator> = coordinator;
        self.set_remote_store_restore_coordinator(Some(coordinator));
    }

    /// Clears any registered remote-store restore hook.
    pub fn clear_remote_store_restore_coordinator(&self) {
        self.set_remote_store_restore_coordinator(None);
    }

    /// Returns the registered remote-store restore hook, if any.
    #[must_use]
    pub fn remote_store_restore_coordinator(
        &self,
    ) -> Option<Arc<dyn RemoteStoreRestoreCoordinator>> {
        self.remote_store_restore
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns remote-store upload/download/restore telemetry from the registered hook.
    #[must_use]
    pub fn remote_store_stats(&self) -> RemoteStoreStats {
        self.remote_store_restore_coordinator()
            .map_or_else(RemoteStoreStats::default, |hook| hook.stats())
    }

    /// Registers (or replaces) the pull-ingestion controller for one index.
    pub fn register_pull_ingestion_index(&self, index: Arc<PullIngestionIndex>) {
        let name = index.index_name().to_owned();
        self.pull_ingestion
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name, index);
    }

    /// Returns the registered pull-ingestion controller for `name`, if any.
    #[must_use]
    pub fn pull_ingestion_index(&self, name: &str) -> Option<Arc<PullIngestionIndex>> {
        self.pull_ingestion
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
    }

    /// Returns the existing pull-ingestion controller for `name`, creating an empty one if absent.
    #[must_use]
    pub fn ensure_pull_ingestion_index(&self, name: &str) -> Arc<PullIngestionIndex> {
        if let Some(existing) = self.pull_ingestion_index(name) {
            return existing;
        }
        let mut guard = self
            .pull_ingestion
            .write()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(name.to_owned())
                .or_insert_with(|| Arc::new(PullIngestionIndex::new(name))),
        )
    }

    /// Registers an object-safe shard handle under `index_name`.
    pub fn register_pull_ingestion_shard_handle(
        &self,
        index_name: &str,
        shard: Arc<dyn PullIngestionShard>,
    ) {
        self.ensure_pull_ingestion_index(index_name)
            .insert_shard_handle(shard);
    }

    /// Registers a concrete [`ShardPullPoller`] for its configured index.
    pub fn register_pull_ingestion_shard<S: StorageIo>(&self, poller: Arc<ShardPullPoller<S>>) {
        let index_name = poller.config().index_name.clone();
        let handle: Arc<dyn PullIngestionShard> = poller;
        self.register_pull_ingestion_shard_handle(&index_name, handle);
    }

    /// Opens (recovering the durable offset checkpoint) and registers a pull-ingestion poller
    /// backed by the engine's document indexing sink.
    pub async fn register_pull_ingestion_poller<S: StorageIo>(
        self: &Arc<Self>,
        io: Arc<S>,
        shard_dir: PathBuf,
        config: PullIngestionConfig,
        source: Arc<dyn PullIngestionSource>,
    ) -> QuorixResult<Arc<ShardPullPoller<S>>> {
        let sink = crate::ingestion_handler::engine_ingest_sink(self);
        let poller = Arc::new(ShardPullPoller::open(io, shard_dir, config, source, sink).await?);
        self.register_pull_ingestion_shard(Arc::clone(&poller));
        Ok(poller)
    }

    /// Convenience: opens and registers a poller over the engine's shared `SimStorageIo`.
    pub async fn configure_pull_ingestion(
        self: &Arc<Self>,
        config: PullIngestionConfig,
        source: Arc<dyn PullIngestionSource>,
    ) -> QuorixResult<Arc<ShardPullPoller<SimStorageIo>>> {
        let dir = PathBuf::from(format!(
            "/pull_ingestion/{}/shard_{}",
            config.index_name, config.shard_id
        ));
        self.pull_ingestion_storage.create_dir_all(&dir)?;
        self.register_pull_ingestion_poller(
            Arc::clone(&self.pull_ingestion_storage),
            dir,
            config,
            source,
        )
        .await
    }

    /// Returns the pull-ingestion state snapshots for an existing index.
    #[must_use]
    pub fn pull_ingestion_state(&self, index: &str) -> Vec<quorix_cluster::ShardIngestionState> {
        self.ensure_pull_ingestion_index(index).state_snapshot()
    }

    /// Pauses all pull-ingestion shard pollers for `index`.
    pub async fn pause_pull_ingestion(
        &self,
        index: &str,
    ) -> QuorixResult<Vec<quorix_cluster::ShardIngestionState>> {
        self.ensure_pull_ingestion_index(index).pause_all().await
    }

    /// Resumes all pull-ingestion shard pollers for `index` with optional reset settings.
    pub async fn resume_pull_ingestion(
        &self,
        index: &str,
        resets: &BTreeMap<u32, quorix_cluster::PointerInitReset>,
    ) -> QuorixResult<Vec<quorix_cluster::ShardIngestionState>> {
        self.ensure_pull_ingestion_index(index)
            .resume_all(resets)
            .await
    }

    /// Attaches or clears the optional [`quorix_security::CoordinatorFreshnessGuard`] used in
    /// clustered/security mode to enforce fail-closed `last_leader_contact_ms` checks.
    pub fn set_security_freshness_guard(
        &self,
        guard: Option<Arc<quorix_security::CoordinatorFreshnessGuard>>,
    ) {
        *self
            .security_freshness_guard
            .write()
            .unwrap_or_else(|e| e.into_inner()) = guard;
    }

    /// Returns the optional [`quorix_security::CoordinatorFreshnessGuard`] attached to this
    /// engine.
    #[must_use]
    pub fn security_freshness_guard(
        &self,
    ) -> Option<Arc<quorix_security::CoordinatorFreshnessGuard>> {
        self.security_freshness_guard
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the shared security configuration store backing `/_plugins/_security/api/*` and
    /// `/_opendistro/_security/api/*`.
    #[must_use]
    pub const fn security_config_store(&self) -> &Arc<quorix_security::SecurityConfigStore> {
        &self.security_config_store
    }

    /// Attaches the HTTP security state so background tasks can validate live credentials.
    pub fn set_http_security_state(&self, state: Arc<crate::security_gate::HttpSecurityState>) {
        *self
            .http_security
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(state);
    }

    /// Returns whether HTTP authentication/RBAC is currently enforced on this engine.
    pub(crate) fn is_security_enforced(&self) -> bool {
        self.http_security_state()
            .is_some_and(|state| state.mode() == crate::security_gate::HttpSecurityMode::Enforced)
    }

    /// Returns the attached HTTP security state, when one has been bound.
    pub(crate) fn http_security_state(
        &self,
    ) -> Option<Arc<crate::security_gate::HttpSecurityState>> {
        self.http_security
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Shares an external [`CircuitBreakerRegistry`] with the engine for aggregation and cache
    /// accounting.
    pub fn set_breakers(&self, breakers: CircuitBreakerRegistry) {
        *self.breakers.write().unwrap_or_else(|e| e.into_inner()) = breakers.clone();
        self.filter_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .bind_breakers(breakers.clone());
        self.request_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .bind_breakers(breakers.clone());
        self.term_dict_caches.bind_breakers(&breakers);
        self.segment_filter_cache.bind_breakers(&breakers);
        let indices = self.indices.read().unwrap_or_else(|e| e.into_inner());
        for units in indices.values() {
            for shard in units {
                shard
                    .readers
                    .set_term_dict_caches(Arc::clone(&self.term_dict_caches));
                shard
                    .readers
                    .set_filter_cache_slot(Arc::new(self.segment_filter_cache.clone()));
                shard
                    .readers
                    .set_request_cache(Arc::downgrade(&self.request_cache));
                shard.readers.set_breakers(breakers.clone());
            }
        }
    }

    /// Returns combined counters for the node filter cache and the segment filter bitset cache.
    pub(crate) fn query_cache_stats(&self) -> quorix_query::QueryCacheStatsSnapshot {
        let mut total = self
            .filter_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .stats();
        total.add(&self.segment_filter_cache.stats());
        total
    }

    /// Returns a cloned handle to the node's circuit breaker registry.
    pub(crate) fn breakers(&self) -> CircuitBreakerRegistry {
        self.breakers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn breaker_registry(&self) -> CircuitBreakerRegistry {
        let registry = self
            .breakers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        registry.set_bucket_limit(self.max_buckets());
        registry
    }

    /// Returns the shared ML Commons state store backing `/_plugins/_ml/*`.
    #[must_use]
    pub const fn ml_state(&self) -> &Arc<crate::ml_handler::MlHttpState> {
        &self.ml_state
    }

    /// Returns the shared ML connector runtime backing outbound remote model calls.
    #[must_use]
    pub const fn ml_runtime(&self) -> &Arc<crate::ml_runtime::MlRuntime> {
        &self.ml_runtime
    }

    /// Configures the envelope-encryption KMS provider used for ML connector credentials.
    pub fn set_ml_kms(&self, kms: Arc<dyn quorix_plugins::quorix_ml::KeyEncryptionProvider>) {
        self.ml_runtime.set_kms(kms);
    }

    /// Configures the local node roles enforced when decrypting ML connector credentials.
    pub fn set_ml_node_roles(&self, roles: quorix_plugins::quorix_ml::NodeRoleSet) {
        self.ml_runtime.set_node_roles(roles);
    }

    /// Applies node-level `plugins.ml_commons.*` defaults from `quorix.yml`, letting committed
    /// cluster settings override them.
    pub fn apply_ml_node_defaults(
        &self,
        defaults: crate::ml_runtime::MlNodeDefaults,
    ) -> QuorixResult<()> {
        let settings = self
            .cluster_settings
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        self.ml_runtime.apply_node_defaults(defaults, &settings)
    }

    /// Attaches a Tokio runtime handle for synchronous ML connector call sites.
    pub fn set_ml_runtime_handle(&self, handle: tokio::runtime::Handle) {
        self.ml_runtime.set_runtime_handle(handle);
    }

    /// Returns `true` when `index` currently carries an auto-applied flood-stage block.
    #[must_use]
    pub fn is_flood_stage_blocked(&self, index: &str) -> bool {
        let guard = self
            .flood_stage_blocked_indices
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.contains(index)
    }

    /// Applies or clears an auto-applied flood-stage `index.blocks.read_only_allow_delete` block.
    ///
    /// When `blocked` is `true`, writes fail with HTTP `429 cluster_block_exception`.
    pub fn set_flood_stage_block(&self, index: &str, blocked: bool) -> QuorixResult<()> {
        let units = self.shard_units(index)?;
        for shard in units {
            let mut guard = Self::lock(&shard);
            if blocked {
                Arc::make_mut(&mut guard.metadata).settings.extra.insert(
                    "index.blocks.read_only_allow_delete".to_owned(),
                    "true".to_owned(),
                );
                shard.metadata_snapshot.store(Arc::clone(&guard.metadata));
            } else if self
                .flood_stage_blocked_indices
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains(index)
            {
                Arc::make_mut(&mut guard.metadata)
                    .settings
                    .extra
                    .remove("index.blocks.read_only_allow_delete");
                shard.metadata_snapshot.store(Arc::clone(&guard.metadata));
            }
        }
        let mut set = self
            .flood_stage_blocked_indices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if blocked {
            set.insert(index.to_owned());
        } else {
            set.remove(index);
        }
        Ok(())
    }

    pub(crate) fn check_write_allowed(&self, meta: &IndexMetadata) -> QuorixResult<()> {
        self.check_write_allowed_for_opts(meta, false)
    }

    pub(crate) fn check_write_allowed_for_opts(
        &self,
        meta: &IndexMetadata,
        allow_resize_copy: bool,
    ) -> QuorixResult<()> {
        self.check_write_blocks(meta, allow_resize_copy)?;
        self.check_primaries_for_write(meta)
    }

    /// The blocks of the index that refuse a write; a primary that is not allocated is not one.
    fn check_write_blocks(
        &self,
        meta: &IndexMetadata,
        allow_resize_copy: bool,
    ) -> QuorixResult<()> {
        if self.is_flood_stage_blocked(&meta.name)
            && crate::indices_ops::has_index_block(meta, "read_only_allow_delete")
        {
            return Err(crate::indices_ops::flood_stage_block_error(&meta.name));
        }
        crate::indices_ops::check_write_allowed_with_resize(meta, allow_resize_copy)
    }

    /// Creates an engine with default thread pools sized to available cores.
    pub fn new() -> QuorixResult<Arc<Self>> {
        let cores = std::thread::available_parallelism().map_or(2, std::num::NonZero::get);
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(
            cores.clamp(2, 8),
        )?);
        Self::with_pools(pools)
    }

    /// Creates an engine over caller-supplied [`ThreadPoolRegistry`].
    pub fn with_pools(pools: Arc<ThreadPoolRegistry>) -> QuorixResult<Arc<Self>> {
        let cluster_uuid = fresh_uuid();
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            cluster_uuid,
            "quorix-single-node",
        ));
        Self::with_store_and_persistence(store, pools, DEFAULT_INDEXING_BUFFER_BYTES, None)
    }

    /// Creates an engine backed by a caller-supplied [`LocalWalMetadataStore`], thread pools,
    /// indexing buffer limit, and optional [`NodePersistence`] durability hook.
    pub fn with_store_and_persistence(
        store: Arc<LocalWalMetadataStore>,
        pools: Arc<ThreadPoolRegistry>,
        indexing_buffer_bytes: usize,
        persistence: Option<Arc<dyn NodePersistence>>,
    ) -> QuorixResult<Arc<Self>> {
        // A node that runs alone forgets its transient settings when it restarts.
        Self::forget_transient_settings(&EngineMetadataStore::from_local(Arc::clone(&store)))?;
        Self::with_engine_store_and_persistence(
            EngineMetadataStore::from_local(store),
            pools,
            indexing_buffer_bytes,
            persistence,
        )
    }

    /// Drops the transient cluster settings that a store kept from the run before; a node that
    /// starts without other nodes to hold them calls this before it builds its engine.
    pub fn forget_transient_settings(store: &EngineMetadataStore) -> QuorixResult<()> {
        store.apply_delta_sync(ClusterStateDelta::DeleteCustom {
            kind: crate::durable_state::KIND_CLUSTER_SETTINGS.to_owned(),
            id: crate::durable_state::CLUSTER_SETTINGS_TRANSIENT_ID.to_owned(),
        })?;
        Ok(())
    }

    /// Creates an engine backed by a type-erased synchronous metadata store (for example a
    /// Raft/OpenRaft cluster adapter).
    pub fn with_engine_store_and_persistence(
        store: Arc<EngineMetadataStore>,
        pools: Arc<ThreadPoolRegistry>,
        indexing_buffer_bytes: usize,
        persistence: Option<Arc<dyn NodePersistence>>,
    ) -> QuorixResult<Arc<Self>> {
        #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
        let ltr_engine = Arc::new(quorix_plugins::LtrEngine::new_in_memory());
        #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
        let (ism_clock, clock, ism_backend, ism_engine, plugin_registry, job_hooks) = {
            let ism_clock = Arc::new(crate::ism_live_backend::SingleNodeIsmClock::new());
            let clock: Arc<dyn QuorixClock> = Arc::clone(&ism_clock) as Arc<dyn QuorixClock>;
            let ism_backend = Arc::new(crate::ism_live_backend::SingleNodeIsmBackend::new(
                Arc::clone(&clock),
            ));
            let lock_store = crate::ism_live_backend::live_ism_lock_store(Arc::clone(&clock));
            let node_id =
                quorix_common::NodeId::new("local-node").expect("static local node id is valid");
            let sm_engine = Arc::new(quorix_plugins::SmEngine::new(
                Arc::clone(&clock),
                Arc::clone(&lock_store) as Arc<dyn quorix_plugins::scheduler::JobLockStore>,
                node_id.clone(),
            ));
            let ism_engine = Arc::new(quorix_plugins::IsmEngine::new(
                Arc::clone(&ism_backend) as Arc<dyn quorix_plugins::IsmClusterBackend>,
                lock_store,
                node_id,
                Arc::clone(&clock),
            ));
            let ism_router: Arc<dyn quorix_plugins::PluginRouter> =
                Arc::new(quorix_plugins::IsmPluginRouter::with_sm_engine(
                    Arc::clone(&ism_engine),
                    Arc::clone(&sm_engine),
                ));
            let plugin_registry = Arc::new(crate::ism_live_backend::compiled_registry_with_ism(
                ism_router,
                &ism_backend,
                sm_engine,
                #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
                Arc::clone(&ltr_engine),
            ));
            let job_hooks = crate::alerting_jobs::JobHooks::new();
            job_hooks.register(&plugin_registry, &ism_backend);
            (
                ism_clock,
                clock,
                ism_backend,
                ism_engine,
                plugin_registry,
                job_hooks,
            )
        };
        #[cfg(not(any(feature = "all-plugins", feature = "plugin-ism")))]
        let (clock, plugin_registry): (
            Arc<dyn QuorixClock>,
            Arc<quorix_plugins::PluginRegistry>,
        ) = (
            Arc::new(quorix_common::SystemClock::new()),
            Arc::new(quorix_plugins::PluginRegistry::with_compiled_plugins()),
        );

        let engine = Arc::new(Self {
            store,
            persistence,
            indices: RwLock::new(BTreeMap::new()),
            multi_shard_indices: RwLock::new(BTreeSet::new()),
            cluster_settings: RwLock::new(ClusterSettings::default()),
            node_auto_create_index: RwLock::new(None),
            allocation: crate::allocation::Ledger::new(),
            async_searches: crate::async_search::AsyncSearchStore::default(),
            coordinator: LocalSearchCoordinator::new(Arc::clone(&pools)),
            pools: Arc::clone(&pools),
            analyzers: Arc::new(AnalyzerRegistry::with_builtins()),
            index_analyzers: RwLock::new(BTreeMap::new()),
            knn_cache: Arc::new(quorix_index::KnnGraphCache::from_profile(
                quorix_common::MemoryProfile::Balanced,
            )),
            knn_models: RwLock::new(BTreeMap::new()),
            unreadable_knn_models: RwLock::new(BTreeMap::new()),
            search_pipelines: RwLock::new(BTreeMap::new()),
            unreadable_search_pipelines: RwLock::new(BTreeMap::new()),
            search_contexts: Arc::new(SnapshotContextRegistry::new(
                SnapshotRegistryConfig::default(),
            )),
            script_cache: Arc::new(quorix_search::quorix_painless::ScriptCache::new()),
            stored_scripts: RwLock::new(BTreeMap::new()),
            unreadable_stored_scripts: RwLock::new(BTreeMap::new()),
            unreadable_datasources: RwLock::new(BTreeMap::new()),
            unreadable_snapshot_repos: RwLock::new(BTreeMap::new()),
            neural_stats: Arc::new(crate::neural_handler::NeuralStats::default()),
            embedding_provider: RwLock::new(None),
            neural_provider: RwLock::new(None),
            dangling_indices: Arc::new(quorix_cluster::DanglingIndicesManager::new()),
            replication_hook: std::sync::OnceLock::new(),
            node_steps: crate::remote_search::Contexts::default(),
            remote_scroll_contexts: crate::remote_search::Contexts::default(),
            remote_pit_contexts: crate::remote_search::Contexts::default(),
            sql_scan_steps: crate::remote_search::Contexts::default(),
            request_stats: crate::request_phases::RequestStats::default(),
            node_steps_enabled: std::sync::atomic::AtomicBool::new(false),
            remote_writer: std::sync::OnceLock::new(),
            recoveries: Mutex::new(HashMap::new()),
            pending_noops: AtomicUsize::new(0),
            remote_clusters: Arc::new(RemoteClusterRegistry::new()),
            remote_cluster_runtime: Arc::new(crate::remote_clusters::RemoteClusterRuntime::new()),
            ccr_replication: Arc::new(CcrReplicationManager::new()),
            wlm: Arc::new(WlmManager::new()),
            cluster: RwLock::new(Arc::new(
                crate::cluster_service::StandaloneCluster::unnamed(),
            )),
            follow: crate::state_follow::FollowState::default(),
            cluster_admin: Arc::new(crate::cluster_extra_handler::ClusterAdminState::new()),
            shard_allocator: Arc::new(quorix_cluster::BalancedShardAllocator::default()),
            watermark_monitor: Arc::new(quorix_cluster::WatermarkMonitor::default()),
            remote_store_restore: RwLock::new(None),
            pull_ingestion: RwLock::new(BTreeMap::new()),
            pull_ingestion_storage: Arc::new(SimStorageIo::new()),
            flood_stage_blocked_indices: RwLock::new(std::collections::BTreeSet::new()),
            security_freshness_guard: RwLock::new(None),
            security_config_store: Arc::new(quorix_security::SecurityConfigStore::new()),
            http_security: RwLock::new(None),
            breakers: {
                let budget = MemoryBudget::from_total_bytes(
                    quorix_common::detect_memory_limit_bytes(),
                    MemoryProfile::Balanced,
                );
                RwLock::new(CircuitBreakerRegistry::from_budget(&budget))
            },
            ml_state: Arc::new(crate::ml_handler::MlHttpState::new()),
            ml_runtime: {
                let runtime = crate::ml_runtime::MlRuntime::new();
                runtime.set_max_sync_waiters(crate::ml_runtime::default_sync_waiters_for_pools(
                    &pools,
                ));
                Arc::new(runtime)
            },
            sql_ppl_service: Arc::new(quorix_plugins::quorix_sql_ppl::SqlPplService::new()),
            plugin_registry,
            job_round_lock: std::sync::Mutex::new(()),
            clock,
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            ism_clock,
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            ism_backend: Arc::clone(&ism_backend),
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            ism_engine,
            #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
            job_hooks: Arc::clone(&job_hooks),
            #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
            ltr_engine,
            #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
            top_queries_tracker: Arc::new(quorix_plugins::TopQueriesTracker::default()),
            snapshot_engine: Arc::new(quorix_plugins::SnapshotEngine::default()),
            filter_cache: Arc::new(RwLock::new(FilterCache::with_budget(
                &MemoryBudget::from_total_bytes(
                    quorix_common::detect_memory_limit_bytes(),
                    MemoryProfile::Balanced,
                ),
            ))),
            request_cache: Arc::new(RwLock::new(RequestCache::with_budget(
                &MemoryBudget::from_total_bytes(
                    quorix_common::detect_memory_limit_bytes(),
                    MemoryProfile::Balanced,
                ),
            ))),
            term_dict_caches: Arc::new(quorix_index::TermDictCaches::with_default_budget()),
            segment_filter_cache: quorix_query::SegmentFilterCache::for_memory_limit(
                quorix_common::detect_memory_limit_bytes(),
            ),
            rollup_flag_seen: AtomicU64::new(0),
            indexing_buffer_bytes: indexing_buffer_bytes.max(1024 * 1024),
            write_budget: quorix_index::NodeWriteBudget::new(
                indexing_buffer_bytes.max(1024 * 1024),
            ),
            started: Instant::now(),
        });
        #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
        {
            ism_backend.bind(&engine);
            job_hooks.bind(&engine);
        }
        engine.load_durable_state()?;
        Ok(engine)
    }

    /// Returns the shared [`ThreadPoolRegistry`].
    #[must_use]
    pub fn pools(&self) -> &Arc<ThreadPoolRegistry> {
        &self.pools
    }

    /// Returns the shared [`PluginRegistry`](quorix_plugins::PluginRegistry) backing
    /// `/_cat/plugins`, `/_nodes/plugins`, and dynamic `/_plugins/*` dispatch.
    #[must_use]
    pub fn plugin_registry(&self) -> &Arc<quorix_plugins::PluginRegistry> {
        &self.plugin_registry
    }

    /// Returns what the scheduled monitors and detectors of this node need.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) fn job_hooks(&self) -> &Arc<crate::alerting_jobs::JobHooks> {
        &self.job_hooks
    }

    /// Runs the monitors, workflows and anomaly detectors that are due at `now_ms`, and returns
    /// when the round is done. Does nothing on a node that is not the leader or has no jobs.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub fn run_scheduled_jobs(self: &Arc<Self>, now_ms: u64) {
        crate::alerting_jobs::run_due(self, now_ms);
        crate::detector_jobs::run_due(self, now_ms);
    }

    /// Returns the live ISM engine wired to this node's index/alias state.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn ism_engine(&self) -> Arc<quorix_plugins::IsmEngine> {
        Arc::clone(&self.ism_engine)
    }

    /// Returns the live ISM backend wired to this node.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn ism_backend(&self) -> Arc<crate::ism_live_backend::SingleNodeIsmBackend> {
        Arc::clone(&self.ism_backend)
    }

    /// Runs one ISM tick at the current live ISM clock.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn tick_ism(&self) -> quorix_plugins::IsmTickReport {
        self.ism_engine.tick()
    }

    /// Runs one ISM tick at an explicit Unix epoch timestamp in milliseconds.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    #[must_use]
    pub fn tick_ism_at(&self, now_ms: u64) -> quorix_plugins::IsmTickReport {
        self.ism_engine.tick_at(now_ms)
    }

    /// Advances the live ISM simulated clock by `delta_ms` milliseconds.
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub fn advance_ism_clock_ms(&self, delta_ms: u64) {
        self.ism_clock.advance_ms(delta_ms);
    }

    /// Returns the shared [`TopQueriesTracker`](quorix_plugins::TopQueriesTracker) backing
    /// `GET /_insights/top_queries`.
    #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
    #[must_use]
    pub fn top_queries_tracker(&self) -> &Arc<quorix_plugins::TopQueriesTracker> {
        &self.top_queries_tracker
    }

    /// Returns the shared [`SnapshotEngine`](quorix_plugins::SnapshotEngine) backing
    /// all 16 `/_snapshot*` REST operations.
    #[must_use]
    pub fn snapshot_engine(&self) -> &Arc<quorix_plugins::SnapshotEngine> {
        &self.snapshot_engine
    }

    /// Returns the shared atomic [`NeuralStats`](crate::neural_handler::NeuralStats) counters.
    #[must_use]
    pub fn neural_stats(&self) -> &Arc<crate::neural_handler::NeuralStats> {
        &self.neural_stats
    }

    /// Configures the [`EmbeddingProvider`](quorix_query::EmbeddingProvider) hook used to rewrite
    /// `neural` queries into `knn` before shard execution.
    pub fn set_embedding_provider(&self, provider: Arc<dyn quorix_query::EmbeddingProvider>) {
        *self
            .embedding_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Some(provider);
    }

    /// Removes the configured [`EmbeddingProvider`](quorix_query::EmbeddingProvider) hook.
    pub fn clear_embedding_provider(&self) {
        *self
            .embedding_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Returns the currently configured [`EmbeddingProvider`](quorix_query::EmbeddingProvider), if any.
    #[must_use]
    pub fn embedding_provider(&self) -> Option<Arc<dyn quorix_query::EmbeddingProvider>> {
        self.embedding_provider
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Configures the unified [`NeuralInferenceProvider`](quorix_search::NeuralInferenceProvider)
    /// backing neural ingest processors, `neural`/`neural_sparse` query rewriting, and `rerank` /
    /// `retrieval_augmented_generation` response processors.
    pub fn set_neural_provider(&self, provider: Arc<dyn quorix_search::NeuralInferenceProvider>) {
        *self
            .neural_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Some(provider);
    }

    /// Removes the explicitly configured [`NeuralInferenceProvider`](quorix_search::NeuralInferenceProvider).
    /// Operations requiring model inference will fail with HTTP 400 until a provider is set.
    pub fn clear_neural_provider(&self) {
        *self
            .neural_provider
            .write()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Returns the explicitly configured [`NeuralInferenceProvider`](quorix_search::NeuralInferenceProvider), if any.
    #[must_use]
    pub fn neural_provider(&self) -> Option<Arc<dyn quorix_search::NeuralInferenceProvider>> {
        self.neural_provider
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Resolves `(initial_pipeline, final_pipeline)` IDs for `index` with optional request override.
    #[must_use]
    pub(crate) fn resolve_ingest_pipelines(
        &self,
        index: &str,
        override_pipeline: Option<&str>,
    ) -> (Option<String>, Option<String>) {
        let state = self.store.current_state();
        let target_idx = state
            .data_stream(index)
            .and_then(|ds| ds.current_write_index())
            .unwrap_or(index);
        let Ok(meta) = self.index_metadata_from_state(target_idx) else {
            let from_template = resolve_template(&state, index)
                .filter(|tpl| tpl.data_stream.is_none())
                .and_then(|tpl| tpl.settings_json)
                .map(|json| template_pipelines(&json))
                .unwrap_or_default();
            let initial = match override_pipeline {
                Some("_none") => None,
                Some(p) => Some(p.to_owned()),
                None => from_template.0.filter(|p| p != "_none"),
            };
            return (initial, from_template.1.filter(|p| p != "_none"));
        };
        let default_p = meta.settings.extra.get("index.default_pipeline").cloned();
        let final_p = meta.settings.extra.get("index.final_pipeline").cloned();
        let initial = match override_pipeline {
            Some("_none") => None,
            Some(p) => Some(p.to_owned()),
            None => default_p.filter(|p| p != "_none"),
        };
        let final_eff = final_p.filter(|p| p != "_none");
        (initial, final_eff)
    }

    /// Fails when `query` needs model inference for `scope` and the node has no matching provider.
    pub(crate) fn require_embedding_provider_for_scope(
        &self,
        scope: &SearchScope,
        query: &Query,
    ) -> QuorixResult<()> {
        quorix_search::validate_neural_sparse_conflicts(query)?;
        if self.neural_provider().is_some() {
            return Ok(());
        }
        if quorix_search::contains_pending_neural_sparse(query) {
            let model_id = quorix_search::pending_neural_sparse_model_id(query);
            return Err(no_embedding_provider(model_id));
        }
        if !quorix_query::neural::contains_neural(query) {
            return Ok(());
        }
        if !scope.snapshot.shards.is_empty()
            && scope.snapshot.shards.iter().all(|shard| {
                let mapping = shard.mapping_snapshot.load();
                !crate::semantic::query_needs_model_for_mapping(query, &mapping)
            })
        {
            return Ok(());
        }
        if self.embedding_provider().is_some() {
            let needs_dense = scope.snapshot.shards.iter().any(|shard| {
                let mapping = shard.mapping_snapshot.load();
                crate::semantic::query_needs_dense_embedding_for_mapping(query, &mapping)
            });
            if needs_dense || scope.snapshot.shards.is_empty() {
                return Ok(());
            }
        }
        let model_id = scope
            .snapshot
            .shards
            .iter()
            .find_map(|shard| {
                let mapping = shard.mapping_snapshot.load();
                crate::semantic::first_neural_model_id(query, Some(&mapping))
            })
            .or_else(|| crate::semantic::first_neural_model_id(query, None));
        Err(no_embedding_provider(model_id.as_deref()))
    }

    pub(crate) fn rewrite_neural_for_search(
        &self,
        query: &Query,
        record_stats: bool,
    ) -> QuorixResult<Query> {
        self.rewrite_neural_for_search_with_mapping_and_analyzers(
            query,
            None,
            Some(&self.analyzers),
            record_stats,
        )
    }

    pub(crate) fn rewrite_neural_for_search_with_mapping_and_analyzers(
        &self,
        query: &Query,
        mapping: Option<&IndexMapping>,
        analyzers: Option<&AnalyzerRegistry>,
        record_stats: bool,
    ) -> QuorixResult<Query> {
        if record_stats {
            self.neural_stats.record_query_presence(query);
        }
        let mut current = query.clone();
        if let Some(mapping) = mapping
            && quorix_query::neural::contains_neural(&current)
            && quorix_index::mapping_has_semantic_fields(mapping)
        {
            let dense = crate::semantic::as_embedding_provider(
                self.embedding_provider(),
                self.neural_provider(),
            );
            let sparse = self.neural_provider();
            let mut cache = crate::semantic::SemanticQueryCache::default();
            let (rewritten, text_embeddings) =
                crate::semantic::rewrite_semantic_neural_for_mapping(
                    &current,
                    mapping,
                    dense.as_deref(),
                    sparse.as_deref(),
                    &mut cache,
                )?;
            if record_stats && text_embeddings > 0 {
                self.neural_stats
                    .text_embedding_requests
                    .fetch_add(text_embeddings as u64, Ordering::Relaxed);
            }
            current = rewritten;
        }
        if quorix_query::neural::contains_neural(&current) {
            let explicit = self.embedding_provider();
            let (rewritten, stats) = if let Some(ref provider) = explicit {
                quorix_query::rewrite_neural_queries(&current, provider.as_ref())?
            } else if let Some(neural) = self.neural_provider() {
                let adapter = quorix_search::NeuralEmbeddingAdapter(neural);
                quorix_query::rewrite_neural_queries(&current, &adapter)?
            } else {
                let model_id = crate::semantic::first_neural_model_id(&current, None);
                return Err(no_embedding_provider(model_id.as_deref()));
            };
            if record_stats {
                self.neural_stats.record_rewrite(stats);
            }
            current = rewritten;
        }
        let has_model_pending = quorix_search::contains_pending_neural_sparse(&current);
        let neural = self.neural_provider();
        if has_model_pending && neural.is_none() {
            let model_id = quorix_search::pending_neural_sparse_model_id(&current);
            return Err(no_embedding_provider(model_id));
        }
        let effective_analyzers = analyzers.unwrap_or(&self.analyzers);
        let (rewritten, _count) = quorix_search::rewrite_neural_sparse_queries_with_analyzers(
            &current,
            Some(effective_analyzers),
            neural.as_deref(),
        )?;
        Ok(rewritten)
    }

    /// Number of shards that a search over `targets` looks at: all shards of an index, or the
    /// ones its routing selects.
    pub(crate) fn shard_total_of(&self, targets: &ResolvedTarget) -> u32 {
        let state = self.store.current_state();
        let total: u64 = targets
            .indices
            .iter()
            .map(|name| match targets.index_shards.get(name) {
                Some(selected) => selected.len() as u64,
                None => state
                    .index_by_name(name)
                    .map_or(1, |meta| u64::from(meta.settings.number_of_shards.max(1))),
            })
            .sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    /// The cluster this node belongs to.
    #[must_use]
    pub fn cluster(&self) -> Arc<dyn crate::cluster_service::ClusterService> {
        Arc::clone(&self.cluster.read().unwrap_or_else(|p| p.into_inner()))
    }

    /// Connects the engine to its cluster. Called once at start, before the node serves requests.
    pub fn set_cluster(&self, cluster: Arc<dyn crate::cluster_service::ClusterService>) {
        *self.cluster.write().unwrap_or_else(|p| p.into_inner()) = cluster;
        crate::by_query::register_local_node(&self.local_node());
    }

    /// This node as the cluster state describes it.
    #[must_use]
    pub fn local_node(&self) -> Arc<quorix_common::ClusterNode> {
        let id = self.cluster().local_node_id();
        self.store
            .current_state()
            .node(&id)
            .cloned()
            .unwrap_or_else(|| crate::cluster_service::unknown_node(id))
    }

    /// Returns the backing cluster metadata store.
    #[must_use]
    pub fn metadata_store(&self) -> &Arc<EngineMetadataStore> {
        &self.store
    }

    /// Returns the node's S3-FIFO resident k-NN graph cache & memory circuit breaker.
    #[must_use]
    pub fn knn_cache(&self) -> &Arc<quorix_index::KnnGraphCache> {
        &self.knn_cache
    }

    // ----- index lifecycle ------------------------------------------------------------------

    /// Number of physical shard engines (units) for `meta`.
    ///
    /// Reads `meta.unit_count()` from cluster state; tests may also opt a single-unit index into
    /// `number_of_shards` physical units via [`Self::enable_multi_shard_for_test`] until the
    /// setting opens.
    pub(crate) fn unit_count_for(&self, meta: &IndexMetadata) -> u32 {
        if meta.is_split() {
            return meta.unit_count();
        }
        if self
            .multi_shard_indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&meta.name)
        {
            meta.settings.number_of_shards.max(1)
        } else {
            1
        }
    }

    /// Runs `index` with `number_of_shards` physical shard engines (tests only).
    #[doc(hidden)]
    pub fn enable_multi_shard_for_test(&self, index: &str) {
        self.multi_shard_indices
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(index.to_owned());
    }

    /// Sorted mapped field names per physical shard unit of `index` (tests only).
    #[doc(hidden)]
    pub fn unit_mapping_fields_for_test(&self, index: &str) -> QuorixResult<Vec<Vec<String>>> {
        let units = self.shard_units(index)?;
        Ok(units
            .iter()
            .map(|shard| {
                let state = Self::lock(shard);
                let mut names: Vec<String> =
                    state.metadata.mapping.fields.keys().cloned().collect();
                names.sort();
                names
            })
            .collect())
    }

    /// Maximum assigned sequence number per physical shard unit of `index` (tests only).
    #[doc(hidden)]
    pub fn unit_max_seq_nos_for_test(&self, index: &str) -> QuorixResult<Vec<i64>> {
        let units = self.shard_units(index)?;
        Ok(units
            .iter()
            .map(|shard| shard.pool.live_version_map().max_seq_no().as_i64())
            .collect())
    }

    /// Physical shard unit holding document `(id, routing)` for an index with `units` units.
    pub(crate) fn unit_of(
        meta: &IndexMetadata,
        units: u32,
        id: &str,
        routing: Option<&str>,
    ) -> u32 {
        if units <= 1 {
            0
        } else {
            let shard = crate::routing_ops::doc_shard(meta, id, routing);
            debug_assert!(shard < units);
            shard.min(units - 1)
        }
    }

    /// All local shard units of `name` (or of the unique index an alias points to).
    pub(crate) fn shard_units(&self, name: &str) -> QuorixResult<Vec<Arc<IndexShard>>> {
        if let Some(units) = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
            .cloned()
            && !units.is_empty()
        {
            return Ok(units);
        }
        // Resolve unique alias target (for single-index reads / writes).
        let state = self.store.current_state();
        let mut target = name;
        if let Some(bindings) = state.alias(name) {
            if bindings.len() == 1 {
                if let Some(idx_name) = bindings.keys().next() {
                    if let Some(units) = self
                        .indices
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                        .get(idx_name)
                        .cloned()
                        && !units.is_empty()
                    {
                        return Ok(units);
                    }
                    target = idx_name;
                }
            } else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "alias [{name}] has more than one index associated with it [{}], can't execute a single index op",
                        bindings.keys().cloned().collect::<Vec<_>>().join(", ")
                    ),
                });
            }
        }
        if state.index_by_name(target).is_some() {
            return Err(QuorixError::NoLocalCopy {
                index: target.to_owned(),
            });
        }
        Err(QuorixError::IndexNotFound {
            index: name.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        })
    }

    pub(crate) fn shard(&self, name: &str) -> QuorixResult<Arc<IndexShard>> {
        self.shard_units(name)?
            .into_iter()
            .next()
            .ok_or_else(|| QuorixError::NoLocalCopy {
                index: name.to_owned(),
            })
    }

    fn no_local_shard_error(name: &str, shard: u32) -> QuorixError {
        QuorixError::NoLocalCopy {
            index: format!("{name}[{shard}]"),
        }
    }

    pub(crate) fn shard_unit(&self, name: &str, unit: u32) -> QuorixResult<Arc<IndexShard>> {
        let units = self.shard_units(name)?;
        units
            .into_iter()
            .find(|s| s.key.shard == unit)
            .ok_or_else(|| Self::no_local_shard_error(name, unit))
    }

    fn shard_units_to_write(&self, name: &str) -> QuorixResult<Vec<Arc<IndexShard>>> {
        match self.shard_units(name) {
            Err(QuorixError::NoLocalCopy { .. }) => {
                self.apply_cluster_state()?;
                self.shard_units(name)
            }
            found => found,
        }
    }

    fn pick_unit_for_doc(
        units: &[Arc<IndexShard>],
        unit_count: u32,
        name: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<IndexShard>> {
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        if unit_count <= 1 {
            return units
                .iter()
                .find(|s| s.key.shard == 0)
                .cloned()
                .ok_or_else(|| Self::no_local_shard_error(name, 0));
        }
        let meta = Self::lock(first).metadata.clone();
        let wanted = Self::unit_of(&meta, unit_count, id, routing);
        units
            .iter()
            .find(|s| s.key.shard == wanted)
            .cloned()
            .ok_or_else(|| Self::no_local_shard_error(name, wanted))
    }

    /// Returns `true` if any target index in `scope` declares a `nested` field.
    pub(crate) fn scope_has_nested_fields(&self, scope: &SearchScope) -> bool {
        scope
            .snapshot
            .shards
            .iter()
            .any(|shard| mapping_has_nested_fields(&shard.mapping_snapshot.load()))
    }

    pub(crate) fn shard_for_doc(
        &self,
        name: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<IndexShard>> {
        let units = self.shard_units(name)?;
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        let meta = Self::lock(first).metadata.clone();
        let unit_count = self.unit_count_for(&meta);
        Self::pick_unit_for_doc(&units, unit_count, &meta.name, id, routing)
    }

    fn shard_for_doc_to_write(
        &self,
        name: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<IndexShard>> {
        let units = self.shard_units_to_write(name)?;
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        let meta = Self::lock(first).metadata.clone();
        let unit_count = self.unit_count_for(&meta);
        Self::pick_unit_for_doc(&units, unit_count, &meta.name, id, routing)
    }

    /// [`Self::shard`] for a write, called outside all engine locks. A new index is in the
    /// cluster state a moment before its copy is open here (a rollover makes it the write index
    /// at once), so a copy that is missing is looked for again after the engine followed the
    /// state.
    fn shard_to_write(&self, name: &str) -> QuorixResult<Arc<IndexShard>> {
        match self.shard(name) {
            Err(QuorixError::NoLocalCopy { .. }) => {
                self.apply_cluster_state()?;
                self.shard(name)
            }
            found => found,
        }
    }

    /// Metadata of an index, or of the one index an alias points to, from the cluster state.
    /// Works on every node, whether it holds a copy or not.
    pub(crate) fn index_metadata_from_state(&self, name: &str) -> QuorixResult<Arc<IndexMetadata>> {
        let state = self.store.current_state();
        if let Some(meta) = state.index_by_name(name) {
            return Ok(Arc::clone(meta));
        }
        if let Some(bindings) = state.alias(name) {
            if bindings.len() == 1
                && let Some(meta) = bindings
                    .keys()
                    .next()
                    .and_then(|index| state.index_by_name(index))
            {
                return Ok(Arc::clone(meta));
            }
            if bindings.len() > 1 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "alias [{name}] has more than one index associated with it [{}], can't execute a single index op",
                        bindings.keys().cloned().collect::<Vec<_>>().join(", ")
                    ),
                });
            }
        }
        Err(QuorixError::IndexNotFound {
            index: name.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        })
    }

    /// `opts` with the routing of the alias `index` names, when the alias has one.
    fn with_alias_routing<'a>(
        &self,
        index: &str,
        opts: &'a WriteOptions,
    ) -> QuorixResult<std::borrow::Cow<'a, WriteOptions>> {
        let state = self.store.current_state();
        if state.index_by_name(index).is_some() || state.alias(index).is_none() {
            return Ok(std::borrow::Cow::Borrowed(opts));
        }
        let routing =
            crate::routing_ops::alias_index_routing(&state, index, opts.routing.as_deref())?;
        if routing == opts.routing {
            return Ok(std::borrow::Cow::Borrowed(opts));
        }
        let mut with_routing = opts.clone();
        with_routing.routing = routing;
        Ok(std::borrow::Cow::Owned(with_routing))
    }

    /// The routing that a read through `index` uses: the one of the request, or the one the
    /// alias `index` adds.
    pub(crate) fn read_routing(
        &self,
        index: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Option<String>> {
        let state = self.store.current_state();
        if state.index_by_name(index).is_some() || state.alias(index).is_none() {
            return Ok(routing.map(str::to_owned));
        }
        crate::routing_ops::alias_index_routing(&state, index, routing)
    }

    /// Refuses a read, delete or update of `id` that names no routing where the mapping of the
    /// index requires one.
    pub(crate) fn check_routing_given(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<()> {
        let Ok(shard) = self.shard(index) else {
            return Ok(());
        };
        let meta = Self::lock(&shard).metadata.clone();
        crate::routing_ops::check_read(&meta, id, routing)
    }

    fn resolve_write_alias_target(&self, name: &str) -> QuorixResult<Option<String>> {
        let state = self.store.current_state();
        if state.alias(name).is_none() {
            return Ok(None);
        }
        match state.write_index_for_alias(name) {
            Some(target) => Ok(Some(target.to_owned())),
            None => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "no write index is defined for alias [{name}]. The write index may be explicitly disabled using is_write_index=false or the alias points to multiple indices without one being designated as a write index"
                ),
            }),
        }
    }

    /// Returns `true` when `name` exists.
    #[must_use]
    pub fn exists_index(&self, name: &str) -> bool {
        self.store.current_state().index_by_name(name).is_some()
    }

    pub(crate) fn list_index_names(&self) -> Vec<String> {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    pub(crate) fn build_index_analyzer_registry(
        &self,
        extra: &BTreeMap<String, String>,
    ) -> QuorixResult<Arc<AnalyzerRegistry>> {
        let mut registry = (*self.analyzers).clone();
        if let Some(raw) = extra.get("__quorix_analysis") {
            let value: serde_json::Value =
                serde_json::from_str(raw).map_err(|err| QuorixError::MapperParsing {
                    reason: format!("failed to parse index analysis settings: {err}"),
                    index: None,
                    caused_by: None,
                })?;
            registry
                .apply_index_settings_json(&value)
                .map_err(|err| match err {
                    QuorixError::IllegalArgument { reason }
                    | QuorixError::Parsing { reason, .. } => {
                        QuorixError::IllegalArgument { reason }
                    }
                    other @ QuorixError::Typed { .. } => other,
                    other => QuorixError::IllegalArgument {
                        reason: other.to_string(),
                    },
                })?;
        }
        Ok(Arc::new(registry))
    }

    pub(crate) fn analyzers_for_index(&self, name: &str) -> Arc<AnalyzerRegistry> {
        if let Some(registry) = self
            .index_analyzers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
        {
            return Arc::clone(registry);
        }
        Arc::clone(&self.analyzers)
    }

    pub(crate) fn analyzers_for_targets(&self, targets: &[String]) -> Arc<AnalyzerRegistry> {
        let guard = self
            .index_analyzers
            .read()
            .unwrap_or_else(|p| p.into_inner());
        for name in targets {
            if let Some(registry) = guard.get(name) {
                return Arc::clone(registry);
            }
        }
        Arc::clone(&self.analyzers)
    }

    pub(crate) fn validate_mapping_analyzers(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        registry: &AnalyzerRegistry,
    ) -> QuorixResult<()> {
        fn walk(
            index_name: &str,
            fields: &BTreeMap<String, FieldMapping>,
            registry: &AnalyzerRegistry,
        ) -> QuorixResult<()> {
            for field in fields.values() {
                if let Some(analyzer) = field.analyzer.as_deref()
                    && matches!(
                        field.field_type,
                        FieldType::Text
                            | FieldType::MatchOnlyText
                            | FieldType::SearchAsYouType
                            | FieldType::TokenCount
                    )
                    && !registry.contains_analyzer(analyzer)
                {
                    return Err(QuorixError::MapperParsing {
                        reason: format!(
                            "Failed to parse mapping [_doc]: analyzer [{analyzer}] has not been configured in mappings"
                        ),
                        index: Some(index_name.to_owned()),
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "illegal_argument_exception",
                            format!("analyzer [{analyzer}] has not been configured in mappings"),
                        ))),
                    });
                }
                if let Some(analyzer) = quorix_index::field_search_analyzer(field)
                    && !registry.contains_analyzer(analyzer)
                {
                    return Err(QuorixError::MapperParsing {
                        reason: format!(
                            "Failed to parse mapping [_doc]: analyzer [{analyzer}] has not been configured in mappings"
                        ),
                        index: Some(index_name.to_owned()),
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "illegal_argument_exception",
                            format!("analyzer [{analyzer}] has not been configured in mappings"),
                        ))),
                    });
                }
                if !field.sub_fields.is_empty() {
                    walk(index_name, &field.sub_fields, registry)?;
                }
            }
            Ok(())
        }
        walk(index_name, &mapping.fields, registry)
    }

    fn validate_mapping_normalizers(
        index_name: &str,
        fields: impl IntoIterator<Item = impl std::borrow::Borrow<FieldMapping>>,
        extra: &BTreeMap<String, String>,
    ) -> QuorixResult<()> {
        fn walk(
            index_name: &str,
            field: &FieldMapping,
            extra: &BTreeMap<String, String>,
        ) -> QuorixResult<()> {
            if let Some(normalizer) = quorix_index::field_normalizer(field) {
                let known = normalizer == "lowercase"
                    || extra.contains_key(&format!("__quorix_normalizer.{normalizer}"))
                    || extra.keys().any(|k| {
                        k.starts_with(&format!("index.analysis.normalizer.{normalizer}."))
                    });
                if !known {
                    let leaf = field.name.rsplit('.').next().unwrap_or(&field.name);
                    return Err(QuorixError::MapperParsing {
                        reason: format!(
                            "Failed to parse mapping [_doc]: normalizer [{normalizer}] not found for field [{leaf}]"
                        ),
                        index: Some(index_name.to_owned()),
                        caused_by: None,
                    });
                }
            }
            for sub in field.sub_fields.values() {
                walk(index_name, sub, extra)?;
            }
            Ok(())
        }
        for field in fields {
            walk(index_name, field.borrow(), extra)?;
        }
        Ok(())
    }

    /// Creates an index from an optional `PUT /{index}` body (`mappings` / `settings`).
    ///
    /// Automatically resolves matching composable `_index_template` (with `composed_of`
    /// components) or fallback legacy `_template` entries and merges them beneath explicit
    /// request settings, mappings, and aliases.
    pub fn create_index(&self, name: &str, body: &[u8]) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(name)?;
        // Only what the request itself brings: a template of an earlier version still works.
        if let Ok(own) = self.read_index_settings(body) {
            crate::template_checks::check_analysis(&own)?;
        }
        self.create_index_routed(name, body, None)
    }

    /// Creates an index; `routing_num_shards` takes over the routing slots of a resize source.
    pub(crate) fn create_index_routed(
        &self,
        name: &str,
        body: &[u8],
        routing_num_shards: Option<u32>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.create_index_routed_mode(name, body, routing_num_shards, true)
    }

    pub(crate) fn create_index_routed_lenient(
        &self,
        name: &str,
        body: &[u8],
        routing_num_shards: Option<u32>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.create_index_routed_mode(name, body, routing_num_shards, false)
    }

    fn create_index_routed_mode(
        &self,
        name: &str,
        body: &[u8],
        routing_num_shards: Option<u32>,
        strict: bool,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(name)?;
        let resolved = if strict {
            resolve_template(&self.store.current_state(), name)
        } else {
            None
        };
        let has_request_body = !body.iter().all(u8::is_ascii_whitespace);
        let now_ms = self.clock.now_unix_ms();
        let request_fields = if strict && resolved.is_some() && has_request_body {
            // Validate only what the request brings; stored templates from 1.0.2 must still
            // create indices after an upgrade.
            let req_mapping = parse_create_index_mapping(name, body)?;
            parse_create_settings_at(body, self.default_replicas(), now_ms)?;
            Some(req_mapping.fields)
        } else {
            None
        };
        let merged_body = match &resolved {
            Some(tpl) => merge_create_index_body(tpl, body)?,
            None => body.to_vec(),
        };
        let transformed_body = if strict {
            crate::semantic::transform_semantic_mapping(name, &merged_body, self.ml_state(), true)?
        } else {
            None
        };
        let mapping_body = transformed_body.as_deref().unwrap_or(&merged_body);
        let (mut mapping, mut settings) = if strict && resolved.is_none() {
            (
                parse_create_index_mapping(name, mapping_body)?,
                parse_create_settings_at(&merged_body, self.default_replicas(), now_ms)?,
            )
        } else if strict {
            (
                parse_create_index_mapping_from_template(name, mapping_body)?,
                parse_create_settings_lenient_at(&merged_body, self.default_replicas(), now_ms)?,
            )
        } else {
            (
                parse_create_index_mapping_lenient(name, &merged_body)?,
                parse_create_settings_lenient_at(&merged_body, self.default_replicas(), now_ms)?,
            )
        };
        crate::routing_ops::check_partitioned_mapping(name, &merged_body, &settings, &mapping)?;
        if let Some(routing) = routing_num_shards {
            settings.routing_num_shards = routing;
            settings.routing_factor = routing / settings.number_of_shards.max(1);
        }
        quorix_index::resolve_field_similarities(
            name,
            mapping.fields.values_mut(),
            &settings.extra,
        )?;
        if let Some(replicas) = crate::allocation::auto_expand_replicas(
            &settings.extra,
            self.node_passes_filters(&settings.extra),
        ) {
            settings.number_of_replicas = replicas;
        }
        crate::ingest::extract_pipeline_settings(&merged_body, &mut settings.extra);
        crate::search_pipeline_handler::extract_search_pipeline_settings(
            &merged_body,
            &mut settings.extra,
        );
        crate::knn_handler::extract_knn_index_settings(&merged_body, &mut settings.extra)?;
        extract_translog_settings(&merged_body, &mut settings.extra)?;
        crate::plugin_index_settings::extract_plugin_index_settings(
            &merged_body,
            &mut settings.extra,
        );
        let registry = self.build_index_analyzer_registry(&settings.extra)?;
        self.validate_mapping_analyzers(name, &mapping, &registry)?;
        if strict {
            if let Some(req_fields) = request_fields.as_ref() {
                Self::validate_mapping_normalizers(name, req_fields.values(), &settings.extra)?;
            } else if resolved.is_none() {
                Self::validate_mapping_normalizers(name, mapping.fields.values(), &settings.extra)?;
            }
        }
        let metadata = self.create_index_with(name, mapping, settings)?;
        let mut combined_aliases: BTreeMap<String, AliasDefinition> =
            resolved.map(|tpl| tpl.aliases).unwrap_or_default();
        if let Some(inline_aliases) = parse_inline_aliases(&merged_body)? {
            for (alias, def) in inline_aliases {
                combined_aliases.insert(alias, def);
            }
        }
        if !combined_aliases.is_empty() {
            let actions: Vec<AliasAction> = combined_aliases
                .into_iter()
                .map(|(alias, definition)| AliasAction::Add {
                    index: name.to_owned(),
                    alias,
                    definition,
                })
                .collect();
            self.update_aliases(actions)?;
        }
        Ok(metadata)
    }

    fn create_index_with(
        &self,
        name: &str,
        mapping: IndexMapping,
        settings: IndexSettings,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        crate::index_settings::validate_new_index(name, &mapping, &settings)?;
        if let Some(existing) = self.store.current_state().index_by_name(name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: name.to_owned(),
                index_uuid: Some(existing.uuid.to_hyphenated_string()),
                reason: format!(
                    "index [{name}/{}] already exists",
                    existing.uuid.to_hyphenated_string()
                ),
            });
        }
        self.check_shard_limit(
            &[name],
            u64::from(settings.number_of_shards) * (1 + u64::from(settings.number_of_replicas)),
        )?;
        let uuid = fresh_uuid();
        let delta = if self.should_split_here(settings.number_of_shards) {
            ClusterStateDelta::CreateSplitIndex {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                primary_terms: Vec::new(),
            }
        } else {
            ClusterStateDelta::CreateIndex {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms: Vec::new(),
            }
        };
        self.store
            .apply_delta_sync(delta)
            .map_err(normalize_mapping_limit_error)?;
        self.apply_cluster_state()?;
        let _ = self.placement();
        self.store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| internal("created index missing from cluster state"))
    }

    pub(crate) fn build_shard(
        &self,
        name: &str,
        uuid: IndexUuid,
        metadata: Arc<IndexMetadata>,
    ) -> QuorixResult<IndexShard> {
        self.build_shard_unit(name, ShardKey::whole(uuid), metadata, &[])
    }

    /// Returns `true` when every known node in the cluster advertises `compat_110=true`
    /// (always `true` when no nodes are registered yet, e.g. single-node mode).
    pub(crate) fn cluster_supports_110_features(&self) -> bool {
        self.metadata_store()
            .current_state()
            .nodes
            .values()
            .all(|n| quorix_common::node_supports_110_features(n))
    }

    /// Builds one physical shard unit whose field registry keeps the field ids that `stored` names.
    pub(crate) fn build_shard_unit(
        &self,
        name: &str,
        key: ShardKey,
        metadata: Arc<IndexMetadata>,
        stored: &[(u32, String)],
    ) -> QuorixResult<IndexShard> {
        let uuid = key.uuid;
        let file_store = match &self.persistence {
            Some(p) => p.segment_file_store(name, key)?,
            None => None,
        };
        let sink = Arc::new(match file_store {
            Some(store) => SearchSegmentSink::with_file_store(store),
            None => SearchSegmentSink::with_capture(self.persistence.is_some()),
        });
        sink.sync_mapping(&metadata.mapping);
        sink.set_index_sort(
            crate::index_settings::index_sort_plan(&metadata.settings.extra, None)
                .ok()
                .flatten(),
        );
        let metadata_store = Arc::clone(self.metadata_store());
        sink.set_id_doc_table_gate(Arc::new(move || {
            metadata_store
                .current_state()
                .nodes
                .values()
                .all(|n| quorix_common::node_supports_110_features(n))
        }));
        // Block-join (`has_child` / `has_parent`) requires parent and child docs to be
        // co-located in the same segment; keep a single active DWPT for join indices while
        // enabling full multi-DWPT parallelism for all other indices.
        let has_join_or_nested = mapping_has_join_or_nested_fields(&metadata.mapping);
        // One active DWPT per core (capped at 8) so concurrent bulk writers do not queue on
        // checkout; flush selection ignores tiny DWPTs, so the 256 MiB buffer still yields
        // segments of tens of MiB that tiered compaction folds together.
        // Indices with `join` or `nested` fields use 1 DWPT so parent+children stay contiguous.
        let max_dwpts = if has_join_or_nested {
            1
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 8))
                .unwrap_or(4)
        };
        let config = DwptPoolConfig::new(name, ShardId::new(key.shard), self.indexing_buffer_bytes)
            .with_index_uuid(uuid.to_hyphenated_string())
            .with_max_active_dwpts(max_dwpts)
            .with_node_budget(Arc::clone(&self.write_budget));
        let sink_dyn: Arc<dyn DwptFlushSink> = Arc::clone(&sink) as Arc<dyn DwptFlushSink>;
        #[cfg(not(miri))]
        let mut pool_inner = DwptPool::new(config, sink_dyn)?;
        // Miri forbids wall-clock / OS-RNG access under isolation: inject deterministic sources.
        #[cfg(miri)]
        let mut pool_inner = DwptPool::with_clock_and_rng(
            config,
            sink_dyn,
            Arc::new(quorix_common::SimClock::new(1_700_000_000_000)),
            Box::new(quorix_common::SimRng::from_seed(7)),
            Box::new(quorix_common::SimRng::from_seed(11)),
        )?;
        let index_analyzers = self.build_index_analyzer_registry(&metadata.settings.extra)?;
        let registry = FieldIdRegistry::seeded(stored, &metadata.mapping);
        {
            fn collect<'a>(
                prefix: &str,
                fields: &'a BTreeMap<String, FieldMapping>,
                out: &mut Vec<(String, &'a FieldMapping)>,
            ) {
                for (name, field) in fields {
                    let path = if prefix.is_empty() {
                        name.clone()
                    } else {
                        format!("{prefix}.{name}")
                    };
                    out.push((path.clone(), field));
                    if !field.sub_fields.is_empty() {
                        collect(&path, &field.sub_fields, out);
                    }
                }
            }
            let mut all_fields = Vec::new();
            collect("", &metadata.mapping.fields, &mut all_fields);
            for (path, field) in all_fields {
                if let Some(field_id) = registry.get(&path) {
                    if !field.doc_values
                        && !matches!(
                            field.field_type,
                            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint
                        )
                    {
                        pool_inner.set_field_doc_values(field_id, false);
                    }
                    if !field.indexed {
                        pool_inner.set_field_indexed(field_id, false);
                    }
                    if field.field_type == FieldType::Ip {
                        pool_inner.set_field_skip_term_dict(field_id, true);
                    }
                    let options = text_field_options_with_subfields(&path, field, &registry);
                    if options != quorix_index::TextFieldOptions::default() {
                        pool_inner.set_field_text_options(field_id, &options);
                    }
                    if matches!(
                        field.field_type,
                        FieldType::Text
                            | FieldType::MatchOnlyText
                            | FieldType::SearchAsYouType
                            | FieldType::TokenCount
                    ) && let Some(analyzer_name) = field.analyzer.as_deref()
                        && let Ok(analyzer) = index_analyzers.resolve(analyzer_name)
                    {
                        pool_inner.register_field_analyzer(field_id, analyzer_name, analyzer);
                    }
                }
            }
        }
        let pool = Arc::new(pool_inner);
        let readers = Arc::new(PublishedReaders::new());
        pool.live_version_map()
            .set_published_lookup(Arc::clone(&readers) as Arc<dyn PublishedIdLookup>);
        let translog_async = metadata
            .settings
            .extra
            .get("index.translog.durability")
            .is_some_and(|value| value.eq_ignore_ascii_case("async"));
        let search_idle_after_ms = effective_search_idle_after_ms(&metadata.settings);
        let gc_deletes_ms = effective_gc_deletes_ms(&metadata.settings);
        let mapping_snapshot = quorix_index::arc_swap::ArcSwap::from_pointee(
            quorix_index::mapping_with_normalizer_filters(
                &metadata.mapping,
                &metadata.settings.extra,
            ),
        );
        readers.set_scaled_fields(scaled_field_factors(&metadata.mapping));
        readers.set_field_aliases(alias_field_targets(&metadata.mapping));
        readers.set_date_formats(date_field_formats(&metadata.mapping));
        readers.set_keyword_normalizers(keyword_normalizer_filters(
            &metadata.mapping,
            &metadata.settings.extra,
        ));
        readers.set_constant_keywords(constant_keyword_values(&metadata.mapping));
        readers.set_random_score_salt(random_score_salt(name, key.shard));
        readers.set_term_dict_caches(Arc::clone(&self.term_dict_caches));
        readers.set_filter_cache_slot(Arc::new(self.segment_filter_cache.clone()));
        readers.set_request_cache(Arc::downgrade(&self.request_cache));
        readers.set_breakers(self.breaker_registry());
        self.index_analyzers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(name.to_owned(), index_analyzers);
        Ok(IndexShard {
            name: name.to_owned(),
            uuid,
            key,
            created_at_ms: self.clock.now_unix_ms(),
            mapping_snapshot,
            metadata_snapshot: quorix_index::arc_swap::ArcSwap::from(Arc::clone(&metadata)),
            pool,
            registry: RwLock::new(registry),
            refresh_lock: Mutex::new(()),
            state: Mutex::new(ShardState {
                metadata,
                scratch: MappingScratch::new(),
                arena: DocArenaPool::new(),
                sink,
                segments: Vec::new(),
                registered_flushes: HashSet::new(),
                pending: HashMap::new(),
                last_refresh_at: Instant::now(),
                durable_seq_floor: -1,
                commit_pending: false,
                last_committed_seq_no: None,
                deferred_retire: Vec::new(),
                last_live_docs_commit: Instant::now(),
            }),
            readers,
            has_unrefreshed_writes: std::sync::atomic::AtomicBool::new(false),
            last_search_ms: AtomicU64::new(monotonic_ms()),
            search_idle_after_ms: AtomicU64::new(search_idle_after_ms),
            gc_deletes_ms: AtomicU64::new(gc_deletes_ms),
            idle_refresh_pending: AtomicBool::new(false),
            idle_writes_seen: AtomicU64::new(0),
            idle_quiet_since_ms: AtomicU64::new(0),
            deletes_at_last_refresh: AtomicU64::new(0),
            compaction_in_progress: AtomicBool::new(false),
            running_merge_cancel: Mutex::new(None),
            force_merges_waiting: AtomicUsize::new(0),
            merges_stopped: Arc::new(AtomicBool::new(false)),
            detached: AtomicBool::new(false),
            translog_async: AtomicBool::new(translog_async),
            repl: ShardReplication::new(),
            index_total: AtomicU64::new(0),
            delete_total: AtomicU64::new(0),
            search_total: AtomicU64::new(0),
            refresh_total: AtomicU64::new(0),
            flush_total: AtomicU64::new(0),
            stats: crate::stats_counters::ShardCounters::default(),
        })
    }

    /// Deletes an index and all of its segments.
    pub fn delete_index(&self, name: &str) -> QuorixResult<()> {
        let state = self.store.current_state();
        let Some(meta) = state.index_by_name(name) else {
            return Err(QuorixError::IndexNotFound {
                index: name.to_owned(),
                index_uuid: Some("_na_".to_owned()),
            });
        };
        crate::indices_ops::check_delete_index_allowed(meta)?;
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteIndex {
                index_uuid: meta.uuid,
            })?;
        self.apply_cluster_state()
    }

    /// Restores an index from recovered metadata and on-disk `.qseg` files using an mmap-backed
    /// opener closure so recovered segments are NOT copied onto the Rust heap.
    ///
    /// `live_docs` holds the live docs that the last commit persisted, by segment. Each one
    /// must belong to a recovered segment of the same document count: a mismatch fails the
    /// restore instead of silently showing deleted documents.
    pub fn restore_index_from_storage<F>(
        &self,
        name: &str,
        uuid: IndexUuid,
        segments: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)>,
        live_docs: BTreeMap<SegmentUlid, LiveDocs>,
        open_qseg: F,
    ) -> QuorixResult<()>
    where
        F: Fn(&std::path::Path) -> QuorixResult<Arc<quorix_index::qseg::QsegReader>>,
    {
        self.restore_unit_from_storage(name, ShardKey::whole(uuid), segments, live_docs, open_qseg)
    }

    /// Restores one physical shard unit from recovered metadata and on-disk `.qseg` files.
    pub fn restore_unit_from_storage<F>(
        &self,
        name: &str,
        key: ShardKey,
        segments: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)>,
        mut live_docs: BTreeMap<SegmentUlid, LiveDocs>,
        open_qseg: F,
    ) -> QuorixResult<()>
    where
        F: Fn(&std::path::Path) -> QuorixResult<Arc<quorix_index::qseg::QsegReader>>,
    {
        let uuid = key.uuid;
        let metadata = self
            .store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| {
                internal(format!(
                    "recovered index [{name}] missing from cluster state"
                ))
            })?;
        let mut opened = Vec::with_capacity(segments.len());
        let mut stored: Vec<(u32, String)> = Vec::new();
        for (ulid, path, qseg_bytes_len, file_xxh3_128) in segments {
            let qseg = open_qseg(&path)?;
            if let Some(infos) = qseg.read_field_infos()? {
                stored.extend(infos.fields.into_iter().map(|f| (f.field_id, f.name)));
            }
            opened.push((ulid, qseg, qseg_bytes_len, file_xxh3_128));
        }
        let shard = Arc::new(self.build_shard_unit(name, key, metadata, &stored)?);
        {
            let mut state = Self::lock(&shard);
            let mut readers_snapshot = Vec::with_capacity(opened.len());
            for (ulid, qseg, qseg_bytes_len, file_xxh3_128) in opened {
                let doc_count = qseg.doc_count();
                state.sink.register_recovered(ulid, Arc::clone(&qseg));
                state.registered_flushes.insert(ulid);
                let live = live_docs.remove(&ulid).map(Arc::new);
                let persisted_del_gen = live.as_ref().map_or(0, |live| live.del_gen());
                // Validates the live docs against the segment (document count).
                let reader = Arc::new(QsegSegmentReader::from_qseg_with_breakers(
                    qseg,
                    live,
                    None,
                    Some(&self.breaker_registry()),
                )?);
                readers_snapshot.push(Arc::clone(&reader));
                state.segments.push(SegmentEntry {
                    ulid,
                    reader,
                    doc_count,
                    qseg_bytes_len,
                    file_xxh3_128,
                    del_floor: i64::MAX,
                    del_max_seq: i64::MIN,
                    persisted_del_gen,
                });
            }
            if let Some(orphan) = live_docs.keys().next() {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "live docs of segment [{orphan}] of index [{name}] do not belong to a recovered segment"
                    ),
                    caused_by: None,
                });
            }
            shard.readers.publish(readers_snapshot);
        }
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        let units = indices.entry(name.to_owned()).or_default();
        units.retain(|existing| existing.key.shard != key.shard);
        units.push(shard);
        units.sort_by_key(|s| s.key.shard);
        Ok(())
    }

    /// Restores an index from recovered metadata and `.qseg` bundles on disk.
    pub fn restore_index_from_disk(
        &self,
        name: &str,
        uuid: IndexUuid,
        segments: Vec<(SegmentUlid, Vec<u8>, u128)>,
    ) -> QuorixResult<()> {
        let metadata = self
            .store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| {
                internal(format!(
                    "recovered index [{name}] missing from cluster state"
                ))
            })?;
        let shard = Arc::new(self.build_shard(name, uuid, metadata)?);
        {
            let mut state = Self::lock(&shard);
            let mut readers_snapshot = Vec::with_capacity(segments.len());
            for (ulid, bytes, file_xxh3_128) in segments {
                let qseg_bytes_len = bytes.len() as u64;
                let qseg = Arc::new(quorix_index::qseg::QsegReader::open_bytes(
                    Arc::<[u8]>::from(bytes),
                )?);
                let doc_count = qseg.doc_count();
                state.sink.register_recovered(ulid, Arc::clone(&qseg));
                state.registered_flushes.insert(ulid);
                let reader = Arc::new(QsegSegmentReader::from_qseg_with_breakers(
                    qseg,
                    None,
                    None,
                    Some(&self.breaker_registry()),
                )?);
                readers_snapshot.push(Arc::clone(&reader));
                state.segments.push(SegmentEntry {
                    ulid,
                    reader,
                    doc_count,
                    qseg_bytes_len,
                    file_xxh3_128,
                    del_floor: i64::MAX,
                    del_max_seq: i64::MIN,
                    persisted_del_gen: 0,
                });
            }
            shard.readers.publish(readers_snapshot);
        }
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        indices.insert(name.to_owned(), vec![shard]);
        Ok(())
    }

    /// Returns every live segment entry for `id` across `state.segments` as
    /// `(segment_ulid, doc_id, version, seq_no)`. Uses the cached Bloom filter per segment so
    /// segments that do not hold `id` skip table parsing.
    fn live_recovered_segment_entries(
        state: &ShardState,
        id: &str,
    ) -> Vec<(SegmentUlid, u32, u64, i64)> {
        let privilege = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-http WAL replay version resolution",
        );
        let hash = quorix_index::id_index::hash_doc_id(id);
        let mut found = Vec::new();
        for segment in &state.segments {
            if let Some(entry) = segment.reader.lookup_live_id(&privilege, id, hash) {
                found.push((
                    segment.ulid,
                    entry.doc_id,
                    entry.version,
                    entry.seq_no.as_i64(),
                ));
            }
        }
        found
    }

    /// Applies batched tombstones discovered during WAL replay to the recovered segment live docs.
    fn apply_recovered_segment_deletes(
        shard: &IndexShard,
        state: &mut ShardState,
        pending_dels: BTreeMap<SegmentUlid, (Vec<u32>, i64, i64)>,
    ) -> QuorixResult<()> {
        if pending_dels.is_empty() {
            return Ok(());
        }
        let mut changed = false;
        for (ulid, (mut doc_ids, min_seq_no, max_seq_no)) in pending_dels {
            let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == ulid) else {
                continue;
            };
            doc_ids.sort_unstable();
            doc_ids.dedup();
            let mut live = match entry.reader.live_docs() {
                Some(existing) => (**existing).clone(),
                None => LiveDocs::new_all_live(ulid, entry.doc_count).map_err(internal)?,
            };
            let mut deleted_any = false;
            for doc_id in doc_ids {
                deleted_any |= live.delete(doc_id).map_err(internal)?;
            }
            if deleted_any {
                live.advance_del_gen().map_err(internal)?;
                entry.reader = Arc::new(entry.reader.try_with_live_docs(Some(Arc::new(live)))?);
                entry.del_floor = entry.del_floor.min(min_seq_no);
                entry.del_max_seq = entry.del_max_seq.max(max_seq_no);
                changed = true;
            }
        }
        if changed {
            state.commit_pending = true;
            shard.has_unrefreshed_writes.store(true, Ordering::Release);
            Self::publish_readers(shard, state);
        }
        Ok(())
    }

    /// The copy to write `name` to, created when the index does not exist. Called outside all
    /// engine locks: another request may have created the index a moment ago.
    fn ensure_index(&self, name: &str) -> QuorixResult<Arc<IndexShard>> {
        if let Some(target) = self.resolve_write_alias_target(name)? {
            return self.shard_to_write(&target);
        }
        if let Some(shard) = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
            .and_then(|units| units.first())
            .cloned()
        {
            return Ok(shard);
        }
        if self.exists_index(name) {
            return self.shard_to_write(name);
        }
        self.check_auto_create(name)?;
        let resolved = resolve_template(&self.store.current_state(), name);
        if let Some(tpl) = &resolved
            && !tpl.allow_auto_create
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "auto-creation of index [{name}] is disabled by template [{}]",
                    tpl.source_name.as_deref().unwrap_or("unknown")
                ),
            });
        }
        match self.create_index(name, b"") {
            Ok(_) | Err(QuorixError::ResourceAlreadyExists { .. }) => self.shard_to_write(name),
            Err(err) => Err(err),
        }
    }

    // ----- templates, aliases, data streams & rollover --------------------------------------

    /// Creates a new data stream backed by a matching composable `_index_template` with
    /// `data_stream: Some(...)`.
    pub fn create_data_stream(&self, name: &str) -> QuorixResult<Arc<DataStreamMetadata>> {
        if name.chars().any(char::is_uppercase) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("data_stream [{name}] must be lowercase"),
            });
        }
        validate_index_name(name)?;
        let now_u64 = self.clock.now_unix_ms();
        let now_ms = i64::try_from(now_u64).unwrap_or(i64::MAX);
        let state = self.store.current_state();
        if state.data_stream(name).is_some() {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "data_stream".to_owned(),
                resource_id: name.to_owned(),
                index_uuid: None,
                reason: format!("data_stream [{name}] already exists"),
            });
        }
        let (resolved, ds_spec) = validate_data_stream_template(&state, name)?;
        let timestamp_field = ds_spec
            .timestamp_field
            .clone()
            .unwrap_or_else(|| quorix_common::DEFAULT_DATA_STREAM_TIMESTAMP_FIELD.to_owned());
        let merged_body = merge_create_index_body(&resolved, b"")?;
        let mut mapping = parse_create_index_mapping_from_template(name, &merged_body)?;
        ensure_timestamp_field_mapping(&mut mapping, &timestamp_field);
        let mut settings =
            parse_create_settings_lenient_at(&merged_body, self.default_replicas(), now_u64)?;
        quorix_index::resolve_field_similarities(
            name,
            mapping.fields.values_mut(),
            &settings.extra,
        )?;
        settings
            .extra
            .insert("index.hidden".to_owned(), "true".to_owned());
        let backing_name = format_backing_index_name(name, now_ms, 1);
        let backing_uuid = fresh_uuid();
        let ds_meta = DataStreamMetadata {
            name: name.to_owned(),
            timestamp_field,
            generation: 1,
            backing_indices: vec![backing_name.clone()],
            template: resolved.source_name.unwrap_or_default(),
            hidden: ds_spec.hidden,
            allow_custom_routing: ds_spec.allow_custom_routing,
            created_at_ms: now_ms,
        };
        let delta = if self.should_split_here(settings.number_of_shards) {
            ClusterStateDelta::CreateSplitDataStream {
                data_stream: ds_meta,
                backing_uuid,
                settings,
                mapping,
                primary_terms: Vec::new(),
            }
        } else {
            ClusterStateDelta::CreateDataStream {
                data_stream: ds_meta,
                backing_uuid,
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms: Vec::new(),
            }
        };
        self.store
            .apply_delta_sync(delta)
            .map_err(normalize_mapping_limit_error)?;
        self.apply_cluster_state()?;
        self.store
            .current_state()
            .data_stream(name)
            .cloned()
            .ok_or_else(|| internal("created data stream missing from cluster state"))
    }

    /// Lists data streams matching an optional comma-separated wildcard pattern.
    #[must_use]
    pub fn get_data_streams(&self, pattern: Option<&str>) -> Vec<Arc<DataStreamMetadata>> {
        let state = self.store.current_state();
        let mut out: Vec<Arc<DataStreamMetadata>> = state
            .data_streams
            .values()
            .filter(|ds| matches_ds_pattern(&ds.name, pattern))
            .cloned()
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Deletes a data stream and all of its backing indices atomically.
    pub fn delete_data_stream(&self, name: &str) -> QuorixResult<()> {
        let state = self.store.current_state();
        if state.data_stream(name).is_none() {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "data_stream".to_owned(),
                resource_id: name.to_owned(),
                reason: format!("no such data stream [{name}]"),
            });
        }
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteDataStream {
                name: name.to_owned(),
            })?;
        self.apply_cluster_state()
    }

    /// Computes stats for all data streams matching `pattern`.
    #[must_use]
    pub fn data_stream_stats(&self, pattern: Option<&str>) -> Vec<DataStreamStats> {
        let streams = self.get_data_streams(pattern);
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        streams
            .into_iter()
            .map(|ds| {
                let mut store_size_bytes = 0u64;
                let mut max_ts: Option<i64> = None;
                for backing in &ds.backing_indices {
                    if let Some(units) = indices.get(backing) {
                        for shard in units {
                            let st = Self::lock(shard);
                            store_size_bytes =
                                store_size_bytes.saturating_add(st.store_size_bytes());
                            drop(st);
                            if let Some(ts) =
                                Self::max_timestamp_of_shard(shard, &ds.timestamp_field)
                            {
                                max_ts = Some(max_ts.map_or(ts, |cur| cur.max(ts)));
                            }
                        }
                    }
                }
                DataStreamStats {
                    name: ds.name.clone(),
                    backing_indices: ds.backing_indices.len(),
                    store_size_bytes,
                    maximum_timestamp: max_ts.unwrap_or(0),
                }
            })
            .collect()
    }

    /// Atomically executes `POST /{target}/_rollover` (or `/{target}/_rollover/{new_index}`) on
    /// either a data stream or a write alias (`is_write_index: true`).
    pub fn rollover(
        &self,
        target: &str,
        explicit_new_index: Option<&str>,
        conditions: &RolloverConditions,
        body: &[u8],
        dry_run: bool,
    ) -> QuorixResult<RolloverOutcome> {
        self.rollover_with_runtime(
            target,
            explicit_new_index,
            conditions,
            body,
            dry_run,
            tokio::runtime::Handle::try_current().ok(),
        )
    }

    pub(crate) fn rollover_with_runtime(
        &self,
        target: &str,
        explicit_new_index: Option<&str>,
        conditions: &RolloverConditions,
        body: &[u8],
        dry_run: bool,
        runtime: Option<tokio::runtime::Handle>,
    ) -> QuorixResult<RolloverOutcome> {
        const ROLLOVER_STATS_WAIT: Duration = Duration::from_secs(30);
        let now_u64 = self.clock.now_unix_ms();
        let now_ms = i64::try_from(now_u64).unwrap_or(i64::MAX);
        let state = self.store.current_state();

        // Case 1: Data stream rollover (CAS-fenced on `generation`).
        if let Some(ds) = state.data_stream(target).cloned() {
            let old_index = ds
                .current_write_index()
                .ok_or_else(|| internal("data stream has no backing indices"))?
                .to_owned();
            let old_created_at_ms = state
                .index_by_name(&old_index)
                .and_then(|meta| index_created_at_ms(meta))
                .unwrap_or(ds.created_at_ms);
            let expected_generation = ds.generation;
            let new_backing_index =
                format_backing_index_name(&ds.name, now_ms, expected_generation.saturating_add(1));
            let stats = if conditions.needs_shard_stats() {
                self.collect_rollover_stats_with_deadline(
                    &old_index,
                    old_created_at_ms,
                    now_ms,
                    Instant::now() + ROLLOVER_STATS_WAIT,
                    runtime.as_ref(),
                )?
            } else {
                RolloverIndexStats {
                    age_ms: age_since_ms(old_created_at_ms, now_ms),
                    ..RolloverIndexStats::default()
                }
            };
            let eval = evaluate_rollover_conditions(conditions, &stats);
            if !eval.should_rollover || dry_run {
                return Ok(RolloverOutcome {
                    acknowledged: false,
                    shards_acknowledged: false,
                    old_index,
                    new_index: new_backing_index,
                    rolled_over: false,
                    dry_run,
                    conditions: eval.conditions,
                });
            }

            let resolved = resolve_template(&state, &ds.name);
            let has_body = !body.iter().all(u8::is_ascii_whitespace);
            if resolved.is_some() && has_body {
                parse_create_index_mapping(&new_backing_index, body)?;
                parse_create_settings_at(body, self.default_replicas(), now_u64)?;
            }
            let merged_body = match &resolved {
                Some(tpl) => merge_create_index_body(tpl, body)?,
                None => body.to_vec(),
            };
            let (mut mapping, mut settings) = if resolved.is_some() {
                (
                    parse_create_index_mapping_from_template(&new_backing_index, &merged_body)?,
                    parse_create_settings_lenient_at(
                        &merged_body,
                        self.default_replicas(),
                        now_u64,
                    )?,
                )
            } else {
                (
                    parse_create_index_mapping(&new_backing_index, &merged_body)?,
                    parse_create_settings_at(&merged_body, self.default_replicas(), now_u64)?,
                )
            };
            ensure_timestamp_field_mapping(&mut mapping, &ds.timestamp_field);
            quorix_index::resolve_field_similarities(
                &new_backing_index,
                mapping.fields.values_mut(),
                &settings.extra,
            )?;
            settings
                .extra
                .insert("index.hidden".to_owned(), "true".to_owned());
            let new_backing_uuid = fresh_uuid();

            // The generation check inside the state change fences writers of the old backing
            // index; no engine lock is held while the change travels through the cluster.
            let delta = if self.should_split_here(settings.number_of_shards) {
                ClusterStateDelta::RolloverSplitDataStream {
                    name: ds.name.clone(),
                    expected_generation,
                    new_backing_index: new_backing_index.clone(),
                    new_backing_uuid,
                    settings,
                    mapping,
                    primary_terms: Vec::new(),
                }
            } else {
                ClusterStateDelta::RolloverDataStream {
                    name: ds.name.clone(),
                    expected_generation,
                    new_backing_index: new_backing_index.clone(),
                    new_backing_uuid,
                    settings,
                    mapping,
                    shards: Vec::new(),
                    primary_terms: Vec::new(),
                }
            };
            self.store
                .apply_delta_sync(delta)
                .map_err(normalize_mapping_limit_error)?;
            self.apply_cluster_state()?;
            self.record_rollover(&old_index, target, now_ms, &eval.conditions);

            return Ok(RolloverOutcome {
                acknowledged: true,
                shards_acknowledged: true,
                old_index,
                new_index: new_backing_index,
                rolled_over: true,
                dry_run: false,
                conditions: eval.conditions,
            });
        }

        // Case 2: Write alias rollover (`is_write_index: true`).
        if let Some(bindings) = state.alias(target).cloned() {
            let Some(old_index) = state.write_index_for_alias(target).map(str::to_owned) else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "rollover target [{target}] does not have a single write index defined"
                    ),
                });
            };
            let new_index = match explicit_new_index {
                Some(explicit) => explicit.to_owned(),
                None => format_rollover_alias_index_name(&old_index)?,
            };
            validate_index_name(&new_index)?;
            if let Some(existing) = state.index_by_name(&new_index) {
                return Err(QuorixError::ResourceAlreadyExists {
                    reason: format!("index [{new_index}/{}] already exists", existing.uuid),
                    resource_type: "index_or_alias".to_owned(),
                    resource_id: new_index.clone(),
                    index_uuid: Some(existing.uuid.to_string()),
                });
            }
            let old_created_at_ms = state
                .index_by_name(&old_index)
                .and_then(|meta| index_created_at_ms(meta))
                .unwrap_or(now_ms);
            let stats = if conditions.needs_shard_stats() {
                self.collect_rollover_stats_with_deadline(
                    &old_index,
                    old_created_at_ms,
                    now_ms,
                    Instant::now() + ROLLOVER_STATS_WAIT,
                    runtime.as_ref(),
                )?
            } else {
                RolloverIndexStats {
                    age_ms: age_since_ms(old_created_at_ms, now_ms),
                    ..RolloverIndexStats::default()
                }
            };
            let eval = evaluate_rollover_conditions(conditions, &stats);
            if !eval.should_rollover || dry_run {
                return Ok(RolloverOutcome {
                    acknowledged: false,
                    shards_acknowledged: false,
                    old_index,
                    new_index,
                    rolled_over: false,
                    dry_run,
                    conditions: eval.conditions,
                });
            }

            // Create new target index and atomically swap `is_write_index`.
            self.create_index(&new_index, body)?;
            let old_def = bindings.get(&old_index).cloned().unwrap_or_default();
            let explicit_write = old_def.is_write_index == Some(true);
            let mut new_def = old_def.clone();
            let mut actions = Vec::with_capacity(2);
            if explicit_write {
                let mut kept = old_def;
                kept.is_write_index = Some(false);
                actions.push(AliasAction::Add {
                    index: old_index.clone(),
                    alias: target.to_owned(),
                    definition: kept,
                });
                new_def.is_write_index = Some(true);
            } else {
                // Without an explicit write index the alias moves to the new index.
                actions.push(AliasAction::Remove {
                    index: old_index.clone(),
                    alias: target.to_owned(),
                });
            }
            actions.push(AliasAction::Add {
                index: new_index.clone(),
                alias: target.to_owned(),
                definition: new_def,
            });
            self.update_aliases(actions)?;
            self.record_rollover(&old_index, target, now_ms, &eval.conditions);
            return Ok(RolloverOutcome {
                acknowledged: true,
                shards_acknowledged: true,
                old_index,
                new_index,
                rolled_over: true,
                dry_run: false,
                conditions: eval.conditions,
            });
        }

        if state.index_by_name(target).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: "rollover target is a [concrete index] but one of [alias,data_stream] was expected"
                    .to_owned(),
            });
        }
        Err(QuorixError::IllegalArgument {
            reason: format!("rollover target [{target}] does not exist"),
        })
    }

    fn wait_for_state_version_blocking(
        store: &EngineMetadataStore,
        version: u64,
        timeout: Duration,
        runtime: Option<&tokio::runtime::Handle>,
    ) -> bool {
        let Some(runtime) = runtime else {
            return false;
        };
        let fut = store.wait_for_state_version(version, timeout);
        let res = match tokio::runtime::Handle::try_current() {
            Ok(_) if runtime.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(|| runtime.block_on(fut))
            }
            Ok(_) => return false,
            Err(_) => runtime.block_on(fut),
        };
        res.is_ok()
    }

    /// Keeps the rollover in the metadata of the index that was rolled away from. The rollover
    /// itself is done by then, so a failure here only loses the record.
    fn record_rollover(
        &self,
        old_index: &str,
        alias: &str,
        time_ms: i64,
        conditions: &BTreeMap<String, bool>,
    ) {
        let Some(meta) = self.store.current_state().index_by_name(old_index).cloned() else {
            return;
        };
        let (key, value) = crate::rollover_info::entry(alias, time_ms, conditions);
        let update = IndexSettingsUpdate {
            extra: BTreeMap::from([(key, Some(value))]),
            ..IndexSettingsUpdate::default()
        };
        let _ = self.apply_settings_update(old_index, meta, update);
    }

    #[cfg(test)]
    fn collect_rollover_stats(
        &self,
        index_name: &str,
        created_at_ms: i64,
        now_ms: i64,
    ) -> QuorixResult<RolloverIndexStats> {
        self.collect_rollover_stats_with_deadline(
            index_name,
            created_at_ms,
            now_ms,
            Instant::now() + Duration::from_secs(30),
            None,
        )
    }

    fn collect_rollover_stats_with_deadline(
        &self,
        index_name: &str,
        created_at_ms: i64,
        now_ms: i64,
        deadline: Instant,
        runtime: Option<&tokio::runtime::Handle>,
    ) -> QuorixResult<RolloverIndexStats> {
        let age_ms = u64::try_from(now_ms.saturating_sub(created_at_ms).max(0)).unwrap_or(0);
        loop {
            let state = self.store.current_state();
            let observed_version = state.state_version;
            match self.collect_rollover_stats_once(&state, index_name, age_ms, deadline) {
                Ok(stats) => return Ok(stats),
                Err(err) => {
                    let is_missing_primary =
                        matches!(err, crate::job_access::PrimaryStatsError::MissingPrimary(_));
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        return Err(err.into_error());
                    };
                    if remaining.is_zero() {
                        return Err(err.into_error());
                    }
                    if self.store.current_state().state_version > observed_version {
                        continue;
                    }
                    if is_missing_primary
                        && Self::wait_for_state_version_blocking(
                            &self.store,
                            observed_version.saturating_add(1),
                            remaining,
                            runtime,
                        )
                    {
                        continue;
                    }
                    return Err(err.into_error());
                }
            }
        }
    }

    fn collect_rollover_stats_once(
        &self,
        state: &ClusterState,
        index_name: &str,
        age_ms: u64,
        deadline: Instant,
    ) -> Result<RolloverIndexStats, crate::job_access::PrimaryStatsError> {
        let mut expected_split_units = None;
        if self.cluster().is_clustered()
            && let Some(meta) = state.index_by_name(index_name)
        {
            if let Some((shard, _)) = meta
                .unit_allocations()
                .find(|(_, alloc)| alloc.primary.is_none())
            {
                return Err(crate::job_access::PrimaryStatsError::MissingPrimary(
                    QuorixError::ServiceUnavailable {
                        reason: format!(
                            "rollover stats for [{index_name}] are incomplete: missing primary shard [{shard}]"
                        ),
                    },
                ));
            }
            let me = self.cluster().local_node_id();
            let all_primaries_local = meta
                .unit_allocations()
                .all(|(_, alloc)| alloc.primary.as_ref() == Some(&me));
            if !all_primaries_local {
                let remaining = deadline
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                    .ok_or_else(|| {
                        crate::job_access::PrimaryStatsError::Other(
                            QuorixError::ServiceUnavailable {
                                reason: format!(
                                    "rollover stats for [{index_name}] timed out before reading primary shard stats"
                                ),
                            },
                        )
                    })?;
                let expected_shards = if meta.is_split() {
                    meta.unit_count()
                } else {
                    meta.settings.number_of_shards
                };
                let (docs, size_bytes, max_primary_shard_size_bytes) =
                    crate::job_access::primary_shard_stats_with_timeout(
                        self,
                        index_name,
                        expected_shards,
                        remaining,
                    )?;
                return Ok(RolloverIndexStats {
                    age_ms,
                    docs,
                    size_bytes,
                    max_primary_shard_size_bytes,
                });
            }
            expected_split_units = meta.is_split().then_some(meta.unit_count());
        }
        let index_known_in_state = state.index_by_name(index_name).is_some();
        let units = self.shard_units(index_name).map_err(|err| {
            if self.cluster().is_clustered()
                && index_known_in_state
                && matches!(err, QuorixError::IndexNotFound { .. })
            {
                crate::job_access::PrimaryStatsError::MissingPrimary(err)
            } else {
                crate::job_access::PrimaryStatsError::Other(err)
            }
        })?;
        if let Some(expected) = expected_split_units
            && units.len() != expected as usize
        {
            return Err(crate::job_access::PrimaryStatsError::MissingPrimary(
                QuorixError::ServiceUnavailable {
                    reason: format!(
                        "rollover stats for [{index_name}] are incomplete: expected {expected} local primary shard(s), found {}",
                        units.len()
                    ),
                },
            ));
        }
        let mut docs = 0u64;
        let mut size_bytes = 0u64;
        let mut max_unit_bytes = 0u64;
        let mut num_shards = 1u64;
        let mut multi_unit = false;
        for (idx, shard) in units.iter().enumerate() {
            let st = Self::lock(shard);
            let (live, _) = Self::searchable_docs(shard);
            docs = docs.saturating_add(Self::rollover_doc_count(shard, &st, live));
            size_bytes = size_bytes.saturating_add(st.store_size_bytes());
            max_unit_bytes = max_unit_bytes.max(st.store_size_bytes());
            if idx == 0 {
                num_shards = u64::from(st.metadata.settings.number_of_shards.max(1));
                multi_unit = self.unit_count_for(&st.metadata) > 1;
            }
        }
        let max_primary_shard_size_bytes = if multi_unit {
            max_unit_bytes
        } else {
            size_bytes / num_shards
        };
        Ok(RolloverIndexStats {
            age_ms,
            docs,
            size_bytes,
            max_primary_shard_size_bytes,
        })
    }

    // ----- templates & aliases --------------------------------------------------------------

    /// Validates and persists a component template in the metadata WAL.
    pub fn put_component_template(&self, template: ComponentTemplate) -> QuorixResult<()> {
        self.check_component_template(&template)?;
        validate_alias_map_filters(&template.template.aliases)?;
        self.store
            .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(template))?;
        Ok(())
    }

    /// Deletes a component template (fails with 400 if referenced by a composable template).
    pub fn delete_component_template(&self, name: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteComponentTemplate {
                name: name.to_owned(),
            })?;
        Ok(())
    }

    /// Validates and persists a composable index template in the metadata WAL.
    pub fn put_index_template(&self, template: IndexTemplate) -> QuorixResult<()> {
        validate_alias_map_filters(&template.template.aliases)?;
        self.check_template_mapping_limits(&template)?;
        self.store
            .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(template))?;
        Ok(())
    }

    pub(crate) fn read_index_settings(&self, body: &[u8]) -> QuorixResult<IndexSettings> {
        parse_create_settings(body, self.default_replicas())
    }

    /// Refuses a template from which no index can be created or whose composed mapping breaks the
    /// mapping limits of its own settings.
    fn check_template_mapping_limits(&self, template: &IndexTemplate) -> QuorixResult<()> {
        let Some(pattern) = template.index_patterns.first() else {
            return Ok(());
        };
        let mut state = (*self.store.current_state()).clone();
        let mut map = (*state.index_templates).clone();
        map.insert(template.name.clone(), Arc::new(template.clone()));
        state.index_templates = Arc::new(map);
        let probe = pattern.replace('*', "x");
        let Some(resolved) = resolve_template(&state, &probe) else {
            return Ok(());
        };
        if resolved.source_name.as_deref() != Some(template.name.as_str()) {
            return Ok(());
        }
        let invalid = |cause: QuorixError| QuorixError::IllegalArgument {
            reason: match cause {
                QuorixError::IllegalArgument { reason } => format!(
                    "composable template [{}] template after composition is invalid: {reason}",
                    template.name
                ),
                other => other.to_string(),
            },
        };
        let merged = merge_create_index_body(&resolved, b"{}")?;
        let (mapping, settings) = self.check_composed_template(template, &merged)?;
        crate::mapping_limits::check_new_mapping(&mapping, &settings).map_err(invalid)
    }

    /// Deletes a composable index template.
    pub fn delete_index_template(&self, name: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteIndexTemplate {
                name: name.to_owned(),
            })?;
        Ok(())
    }

    /// Validates and persists a legacy `_template` entry in the metadata WAL.
    pub fn put_legacy_template(&self, template: LegacyIndexTemplate) -> QuorixResult<()> {
        self.check_legacy_template(&template)?;
        validate_alias_map_filters(&template.aliases)?;
        self.store
            .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(template))?;
        Ok(())
    }

    /// Deletes a legacy index template.
    pub fn delete_legacy_template(&self, name: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteLegacyTemplate {
                name: name.to_owned(),
            })?;
        Ok(())
    }

    /// Atomically validates and commits a batch of alias `add`/`remove`/`remove_index` actions.
    pub fn update_aliases(&self, actions: Vec<AliasAction>) -> QuorixResult<()> {
        let state = self.store.current_state();
        for action in &actions {
            match action {
                AliasAction::Add {
                    alias, definition, ..
                } => {
                    if definition
                        .index_routing
                        .as_deref()
                        .is_some_and(|routing| routing.contains(','))
                    {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "alias [{alias}] has several index routing values associated with it"
                            ),
                        });
                    }
                    validate_alias_filter(definition.filter.as_deref()).map_err(|_| {
                        QuorixError::IllegalArgument {
                            reason: format!("failed to parse filter for alias [{alias}]"),
                        }
                    })?;
                    let removed = actions
                        .iter()
                        .any(|a| matches!(a, AliasAction::RemoveIndex { index } if index == alias));
                    if !removed && state.index_by_name(alias).is_some() {
                        return Err(QuorixError::ResourceAlreadyExists {
                            resource_type: "index_or_alias".to_owned(),
                            resource_id: alias.clone(),
                            index_uuid: None,
                            reason: format!(
                                "__invalid_alias_name__: Invalid alias name [{alias}], an index exists with the same name as the alias"
                            ),
                        });
                    }
                }
                AliasAction::RemoveIndex { .. } | AliasAction::Remove { .. } => {}
            }
        }
        self.store
            .apply_delta_sync(ClusterStateDelta::UpdateAliases { actions })?;
        self.apply_cluster_state()
    }

    /// Returns the current [`IndexMetadata`] of `name`.
    pub fn get_index_metadata(&self, name: &str) -> QuorixResult<Arc<IndexMetadata>> {
        self.index_metadata_from_state(name)
    }

    /// Applies a `PUT /{index}/_mapping` body as a canonical `PutMappingDelta`.
    pub fn update_mapping(&self, name: &str, body: &[u8]) -> QuorixResult<Arc<IndexMetadata>> {
        let meta = self.index_metadata_from_state(name)?;
        crate::indices_ops::check_metadata_write_allowed(&meta)?;
        let index_knn = meta
            .settings
            .extra
            .get("index.knn")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"));
        let transformed_body =
            crate::semantic::transform_semantic_mapping(name, body, self.ml_state(), false)?;
        let effective_body = transformed_body.as_deref().unwrap_or(body);
        let mut delta = parse_put_mapping_delta_with_knn(
            name,
            meta.uuid,
            &meta.mapping,
            effective_body,
            index_knn,
        )?;
        for group in &delta.groups {
            Self::validate_mapping_normalizers(name, &group.fields, &meta.settings.extra)?;
            crate::mapping_limits::check_update(&group.fields, &meta.settings)?;
            crate::mapping_limits::check_update_nested(
                &meta.mapping,
                &group.fields,
                &meta.settings,
            )?;
        }
        for group in &mut delta.groups {
            quorix_index::resolve_field_similarities(
                name,
                group.fields.iter_mut(),
                &meta.settings.extra,
            )?;
        }
        let outcome = self
            .store
            .apply_delta_sync(ClusterStateDelta::PutMappingDelta(delta))?;
        if let Some(rej) = outcome.rejected_groups.first() {
            return Err(mapping_rejection_error(name, &rej.reason));
        }
        self.apply_cluster_state()?;
        self.current_index_metadata(&meta)
    }

    /// The current state's metadata of the index that `meta` describes.
    fn current_index_metadata(&self, meta: &IndexMetadata) -> QuorixResult<Arc<IndexMetadata>> {
        self.store
            .current_state()
            .index_by_uuid(&meta.uuid)
            .cloned()
            .ok_or_else(|| internal("index missing from cluster state"))
    }

    /// Applies a dynamic settings update.
    pub fn update_settings(
        &self,
        name: &str,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        let (meta, update) = self.checked_settings_update(name, update)?;
        self.apply_settings_update(name, meta, update)
    }

    /// Checks an update of the settings of `name` without applying it, so that a request over
    /// several indices can refuse before it changes any of them.
    pub(crate) fn check_settings_update(
        &self,
        name: &str,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<()> {
        self.checked_settings_update(name, update).map(|_| ())
    }

    fn checked_settings_update(
        &self,
        name: &str,
        mut update: IndexSettingsUpdate,
    ) -> QuorixResult<(Arc<IndexMetadata>, IndexSettingsUpdate)> {
        if let Some(value) = update.extra.remove("translog.durability") {
            update
                .extra
                .insert("index.translog.durability".to_owned(), value);
        }
        if let Some(Some(raw)) = update.extra.get("index.translog.durability") {
            crate::index_settings::validate_value("index.translog.durability", raw)?;
            let durability = raw.trim().to_ascii_lowercase();
            update
                .extra
                .insert("index.translog.durability".to_owned(), Some(durability));
        }
        if let Some(value) = update.extra.remove("search.idle.after") {
            update
                .extra
                .insert("index.search.idle.after".to_owned(), value);
        }
        if let Some(Some(raw)) = update.extra.get("index.search.idle.after") {
            parse_time_value_ms("index.search.idle.after", raw)?;
        }
        if let Some(value) = update.extra.remove("gc_deletes") {
            update.extra.insert("index.gc_deletes".to_owned(), value);
        }
        if let Some(Some(raw)) = update.extra.get("index.gc_deletes") {
            parse_gc_deletes_ms(raw)?;
        }
        let meta = self.index_metadata_from_state(name)?;
        if !crate::indices_ops::is_index_closed(&meta) {
            let static_keys: Vec<String> = update
                .extra
                .keys()
                .filter(|key| is_non_dynamic_index_setting(key))
                .map(|key| {
                    if key.starts_with("index.") {
                        key.clone()
                    } else {
                        format!("index.{key}")
                    }
                })
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            if !static_keys.is_empty() {
                let rendered = static_keys.join(", ");
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Can't update non dynamic settings [[{rendered}]] for open indices [[{}/{}]]",
                        meta.name,
                        meta.uuid.to_hyphenated_string()
                    ),
                });
            }
        } else {
            if let Some(key) = update
                .extra
                .keys()
                .find(|key| crate::index_settings::is_final(key))
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "final index setting [{}], not updateable",
                        if key.starts_with("index.") {
                            key.clone()
                        } else {
                            format!("index.{key}")
                        }
                    ),
                });
            }
            let codec = update
                .extra
                .get("index.codec")
                .or_else(|| update.extra.get("codec"))
                .and_then(Option::as_deref)
                .or_else(|| meta.settings.extra.get("index.codec").map(String::as_str));
            for (key, value) in &update.extra {
                if let Some(raw) = value.as_deref()
                    && !crate::index_settings::is_dynamic(key)
                    && !key.starts_with("__quorix_")
                {
                    let full = if key.starts_with("index.") {
                        key.clone()
                    } else {
                        format!("index.{key}")
                    };
                    crate::setting_values::validate_value_with_context(&full, raw, codec, false)?;
                    crate::knn_handler::validate_knn_index_setting(key, raw)?;
                }
            }
        }
        if update.number_of_replicas.is_none()
            && ["index.auto_expand_replicas", "auto_expand_replicas"]
                .iter()
                .any(|key| matches!(update.extra.get(*key), Some(Some(_))))
        {
            let mut merged = meta.settings.extra.clone();
            for (key, value) in &update.extra {
                match value {
                    Some(value) => merged.insert(key.clone(), value.clone()),
                    None => merged.remove(key),
                };
            }
            update.number_of_replicas =
                crate::allocation::auto_expand_replicas(&merged, self.node_passes_filters(&merged));
        }
        if let Some(replicas) = update.number_of_replicas
            && replicas > meta.settings.number_of_replicas
            && !crate::indices_ops::is_index_closed(&meta)
        {
            self.check_shard_limit(
                &[name],
                u64::from(meta.settings.number_of_shards)
                    * u64::from(replicas - meta.settings.number_of_replicas),
            )?;
        }
        let only_block_or_state = update.number_of_replicas.is_none()
            && update.total_fields_limit.is_none()
            && update.mapping_depth_limit.is_none()
            && update.ignore_malformed.is_none()
            && update.coerce.is_none()
            && update.refresh_interval_ms.is_none()
            && update
                .extra
                .keys()
                .all(|k| k.starts_with("index.blocks.") || k == "index.state");
        if !only_block_or_state {
            crate::indices_ops::check_metadata_write_allowed(&meta)?;
        }
        Ok((meta, update))
    }

    fn apply_settings_update(
        &self,
        name: &str,
        meta: Arc<IndexMetadata>,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        let prev_refresh_ms = meta.settings.refresh_interval_ms;
        let next_refresh_opt = update.refresh_interval_ms;
        // Shards that are placed under the old settings stay placed.
        let _ = self.placement();
        self.store
            .apply_delta_sync(ClusterStateDelta::UpdateSettings {
                index_uuid: meta.uuid,
                update,
            })?;
        self.apply_cluster_state()?;
        if let Some(new_ms) = next_refresh_opt
            && (prev_refresh_ms == u64::MAX || prev_refresh_ms == 0)
            && new_ms > 0
            && new_ms < u64::MAX
        {
            // Make the index immediately eligible on the next periodic refresh tick.
            let elapsed = Duration::from_millis(new_ms);
            if let Ok(units) = self.shard_units(name) {
                let target_time = Instant::now()
                    .checked_sub(elapsed)
                    .unwrap_or_else(Instant::now);
                for shard in units {
                    Self::lock(&shard).last_refresh_at = target_time;
                }
            }
        }
        self.current_index_metadata(&meta)
    }

    pub(crate) fn sync_metadata(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
    ) -> QuorixResult<()> {
        let cluster = self.store.current_state();
        let metadata = cluster
            .index_by_uuid(&shard.uuid)
            .cloned()
            .ok_or_else(|| internal("index missing from cluster state"))?;
        shard
            .registry
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .sync_from_mapping(&metadata.mapping);
        sync_doc_values_from_mapping(shard, &metadata.mapping);
        state.sink.sync_mapping(&metadata.mapping);
        state.sink.set_index_sort(
            crate::index_settings::index_sort_plan(&metadata.settings.extra, None)
                .ok()
                .flatten(),
        );
        let translog_async = metadata
            .settings
            .extra
            .get("index.translog.durability")
            .is_some_and(|value| value.eq_ignore_ascii_case("async"));
        shard
            .translog_async
            .store(translog_async, Ordering::Release);
        shard.search_idle_after_ms.store(
            effective_search_idle_after_ms(&metadata.settings),
            Ordering::Release,
        );
        shard.gc_deletes_ms.store(
            effective_gc_deletes_ms(&metadata.settings),
            Ordering::Release,
        );
        shard
            .mapping_snapshot
            .store(Arc::new(quorix_index::mapping_with_normalizer_filters(
                &metadata.mapping,
                &metadata.settings.extra,
            )));
        shard
            .readers
            .set_scaled_fields(scaled_field_factors(&metadata.mapping));
        shard
            .readers
            .set_field_aliases(alias_field_targets(&metadata.mapping));
        shard
            .readers
            .set_date_formats(date_field_formats(&metadata.mapping));
        shard
            .readers
            .set_keyword_normalizers(keyword_normalizer_filters(
                &metadata.mapping,
                &metadata.settings.extra,
            ));
        let closed = crate::indices_ops::is_index_closed(&metadata);
        shard.metadata_snapshot.store(Arc::clone(&metadata));
        state.metadata = metadata;
        if closed {
            self.evict_shard_caches(shard, &state.segments);
        }
        Ok(())
    }

    /// Drops cached filter, request, and term-dictionary entries for a closed shard whose readers
    /// remain open for realtime `GET`.
    fn evict_shard_caches(&self, shard: &IndexShard, segments: &[SegmentEntry]) {
        for seg in segments {
            let cache_id = seg.reader.cache_id();
            self.term_dict_caches.evict_segment(cache_id);
            self.segment_filter_cache.evict_segment(cache_id);
            self.filter_cache
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .evict_segment(cache_id);
        }
        self.request_cache
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .evict_index(shard.uuid);
    }

    /// Lists all indices in name order.
    #[must_use]
    pub fn list_indices(&self) -> Vec<IndexSummary> {
        let docs_by_uuid: BTreeMap<IndexUuid, u64> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .filter_map(|units| {
                let first = units.first()?;
                let total: u64 = units.iter().map(|s| Self::searchable_docs(s).0).sum();
                Some((first.uuid, total))
            })
            .collect();
        let cluster = self.store.current_state();
        let mut out: Vec<IndexSummary> = cluster
            .indices
            .values()
            .map(|meta| IndexSummary {
                name: meta.name.clone(),
                uuid: meta.uuid,
                docs_count: docs_by_uuid.get(&meta.uuid).copied().unwrap_or(0),
                primary_shards: meta.settings.number_of_shards,
                replicas: meta.settings.number_of_replicas,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Number of documents the index holds for rollover conditions: the live documents of the
    /// published segments, plus the live version map entries (documents searchers cannot see
    /// yet), minus the published documents those entries and pending deletes already superseded.
    /// Delete tombstone entries are not documents and do not count.
    fn rollover_doc_count(shard: &IndexShard, state: &ShardState, searchable_live: u64) -> u64 {
        let vmap = shard.pool.live_version_map();
        let unpublished = vmap.live_len() as u64;
        let superseded =
            vmap.tombstone_count_in(|ulid| state.segments.iter().any(|s| s.ulid == ulid)) as u64;
        searchable_live
            .saturating_add(unpublished)
            .saturating_sub(superseded)
            .max(state.pending.len() as u64)
    }

    fn searchable_docs(shard: &IndexShard) -> (u64, u64) {
        let readers = shard.readers.snapshot();
        let mut live = 0u64;
        let mut deleted = 0u64;
        for reader in readers.iter() {
            let total = u64::from(reader.doc_count_internal(
                &quorix_common::InternalSystemPrivilege::acquire_audited_internal(
                    "quorix-http engine stats",
                ),
            ));
            let dead = reader
                .live_docs()
                .map_or(0, |ld| u64::from(ld.deleted_count()));
            live += total.saturating_sub(dead);
            deleted += dead;
        }
        (live, deleted)
    }

    /// Returns per-index statistics summed across all local shard units.
    pub fn index_stats(&self, name: &str) -> QuorixResult<IndexStats> {
        let units = self.shard_units(name)?;
        let mut stats = IndexStats {
            docs_count: 0,
            docs_deleted: 0,
            pending_docs: 0,
            segments_count: 0,
            store_size_bytes: 0,
            indexing_index_total: 0,
            indexing_delete_total: 0,
            search_query_total: 0,
            refresh_total: 0,
            flush_total: 0,
            max_seq_no: -1,
            local_checkpoint: -1,
        };
        for (idx, shard) in units.iter().enumerate() {
            let state = Self::lock(shard);
            let (docs_count, docs_deleted) = Self::searchable_docs(shard);
            let vmap = shard.pool.live_version_map();
            stats.docs_count += docs_count;
            stats.docs_deleted += docs_deleted;
            let (pool_docs, _) = shard.pool.unflushed_docs_and_bytes();
            stats.pending_docs += (state.pending.len().max(pool_docs)) as u64;
            stats.segments_count += state.segments.len() as u64;
            stats.store_size_bytes = stats
                .store_size_bytes
                .saturating_add(state.store_size_bytes());
            stats.indexing_index_total += shard.index_total.load(Ordering::Relaxed);
            stats.indexing_delete_total += shard.delete_total.load(Ordering::Relaxed);
            stats.search_query_total += shard.search_total.load(Ordering::Relaxed);
            stats.refresh_total += shard.refresh_total.load(Ordering::Relaxed);
            stats.flush_total += shard.flush_total.load(Ordering::Relaxed);
            let seq = vmap.max_seq_no().as_i64();
            let cp = vmap.local_checkpoint().as_i64();
            if idx == 0 {
                stats.max_seq_no = seq;
                stats.local_checkpoint = cp;
            } else {
                stats.max_seq_no = stats.max_seq_no.max(seq);
                stats.local_checkpoint = stats.local_checkpoint.min(cp);
            }
        }
        Ok(stats)
    }

    /// One row per segment that a point in time keeps, with its index. Empty when the point in
    /// time is gone.
    pub fn pit_segment_rows(&self, pit_id: &str) -> Vec<(String, SegmentRow)> {
        let scope = self
            .search_contexts
            .pit_attachment(pit_id)
            .and_then(|a| a.downcast::<SearchScope>().ok());
        let Some(scope) = scope else {
            return Vec::new();
        };
        let mut rows = Vec::with_capacity(scope.snapshot.readers.len());
        for position in 0..scope.indices.len() {
            for (idx, reader) in scope.snapshot.readers[scope.segment_range(position)]
                .iter()
                .enumerate()
            {
                let row = segment_row(idx, reader, reader.file_len());
                rows.push((scope.indices[position].clone(), row));
            }
        }
        rows
    }

    /// Returns one row per live `.qseg` segment across all local shard units of `name`.
    pub fn segment_rows(&self, name: &str) -> QuorixResult<Vec<SegmentRow>> {
        let units = self.shard_units(name)?;
        let mut rows = Vec::new();
        for shard in units {
            let state = Self::lock(&shard);
            for (idx, seg) in state.segments.iter().enumerate() {
                rows.push(segment_row(idx, &seg.reader, seg.qseg_bytes_len));
            }
        }
        Ok(rows)
    }

    /// Returns node-level statistics.
    #[must_use]
    pub fn node_stats(&self) -> NodeStats {
        let names = self.list_index_names();
        let mut stats = NodeStats {
            indices_count: names.len() as u64,
            docs_count: 0,
            store_size_bytes: 0,
            indexing_index_total: 0,
            search_query_total: 0,
            uptime_ms: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            thread_pools: self.pools.stats(),
        };
        for name in names {
            if let Ok(s) = self.index_stats(&name) {
                stats.docs_count += s.docs_count;
                stats.store_size_bytes += s.store_size_bytes;
                stats.indexing_index_total += s.indexing_index_total;
                stats.search_query_total += s.search_query_total;
            }
        }
        stats
    }

    /// Executes `_analyze` (optionally against `index` for per-index analyzers).
    pub fn analyze_text(
        &self,
        index: Option<&str>,
        request: &AnalyzeRequest,
    ) -> QuorixResult<AnalyzeResponse> {
        if let Some(name) = index {
            let meta = self.index_metadata_from_state(name)?;
            crate::indices_ops::check_not_closed(&meta)?;
            let local = self
                .index_analyzers
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .get(&meta.name)
                .cloned();
            let registry = match local {
                Some(registry) => registry,
                None => self.build_index_analyzer_registry(&meta.settings.extra)?,
            };
            let mut effective = request.clone();
            if let Some(field) = request.field.as_deref()
                && effective.analyzer.is_none()
                && effective.tokenizer.is_none()
                && effective.filter.is_none()
                && effective.char_filter.is_none()
            {
                let analyzer_name = meta
                    .mapping
                    .get_field_path(field)
                    .map(|fm| {
                        fm.analyzer.clone().unwrap_or_else(|| {
                            if matches!(
                                fm.field_type,
                                FieldType::Keyword
                                    | FieldType::ConstantKeyword
                                    | FieldType::Wildcard
                            ) {
                                "keyword".to_owned()
                            } else {
                                "standard".to_owned()
                            }
                        })
                    })
                    .unwrap_or_else(|| "standard".to_owned());
                effective.analyzer = Some(analyzer_name);
                effective.field = None;
            }
            return registry.analyze(&effective);
        }
        if let Some(name) = request.analyzer.as_deref()
            && !self.analyzers.contains_analyzer(name)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!("failed to find global analyzer [{name}]"),
            });
        }
        self.analyzers.analyze_without_index(request)
    }

    // ----- refresh / flush ------------------------------------------------------------------

    pub(crate) fn lock(shard: &IndexShard) -> MutexGuard<'_, ShardState> {
        shard.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Refreshes the shard `unit` of `name`.
    pub(crate) fn refresh_unit_number(&self, name: &str, unit: u32) -> QuorixResult<()> {
        let shard = self.shard_unit(name, unit)?;
        self.refresh_shard(&shard)
    }

    pub(crate) fn refresh_shard(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        let needs_compaction = self.refresh_shard_unlocked(shard, false, |_state| Ok(true))?;
        if needs_compaction {
            self.maybe_spawn_background_compaction(shard);
        }
        Ok(())
    }

    /// Refreshes all local shard units of `name`, making all buffered writes and tombstones visible to search.
    pub fn refresh_index(&self, name: &str) -> QuorixResult<()> {
        for shard in self.shard_units(name)? {
            self.refresh_shard(&shard)?;
        }
        Ok(())
    }

    /// Refreshes every index.
    pub fn refresh_all(&self) -> QuorixResult<()> {
        for name in self.list_index_names() {
            match self.refresh_index(&name) {
                Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) if crate::indices_ops::is_closed_error(&err) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Refreshes a single physical shard unit identified by `key`.
    pub fn refresh_unit(&self, key: ShardKey, name: &str) -> QuorixResult<()> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.refresh_shard(&shard)
    }

    /// Flushes all local shard units of `name` (persists any newly flushed `.qseg` bundles and `commit_<gen>.qmeta`).
    pub fn flush_index(&self, name: &str) -> QuorixResult<()> {
        for shard in self.shard_units(name)? {
            self.flush_shard(&shard)?;
        }
        Ok(())
    }

    /// Flushes a single physical shard unit identified by `key`.
    pub fn flush_unit(&self, key: ShardKey, name: &str) -> QuorixResult<()> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.flush_shard(&shard)
    }

    pub(crate) fn flush_shard(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        let flush_started = Instant::now();
        let persists_live_docs = self
            .persistence
            .as_ref()
            .is_some_and(|p| p.persists_live_docs());
        let needs_compaction = self.refresh_shard_unlocked(shard, true, |state| {
            // Write a commit when the manifest was never written or seq_no advanced without a
            // new segment or dirty live-docs file (for example, a delete of a missing document),
            // while skipping redundant commits on unchanged repeated flushes.
            let max_seq_no = shard.pool.live_version_map().max_seq_no().as_i64();
            let full_coverage = Self::covered_seq_no(max_seq_no, []);
            if persists_live_docs && state.last_committed_seq_no != Some(full_coverage) {
                state.commit_pending = true;
            }
            Ok(true)
        })?;
        shard.flush_total.fetch_add(1, Ordering::Relaxed);
        shard.stats.on_flush(flush_started.elapsed());
        if needs_compaction {
            self.maybe_spawn_background_compaction(shard);
        }
        Ok(())
    }

    /// Flushes every live index (used during graceful `SIGTERM` / `SIGINT` shutdown).
    pub fn flush_all(&self) -> QuorixResult<()> {
        for name in self.list_index_names() {
            match self.flush_index(&name) {
                Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) if crate::indices_ops::is_closed_error(&err) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Stops every merge of the node: running ones are cancelled and discard their output, and
    /// none starts again. Called when the node shuts down.
    pub fn stop_merges(&self) {
        for shard in self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
        {
            shard.stop_merges();
        }
    }

    /// Samples write and merge activity across all local shards. Cheap enough for a periodic
    /// tick: one read lock on the shard map plus relaxed atomic loads.
    pub fn write_activity(&self) -> WriteActivity {
        let mut ops = MERGE_SLOT_RELEASES.load(Ordering::Acquire);
        let mut busy = BULK_REQUESTS_IN_FLIGHT.load(Ordering::Acquire) > 0;
        for shard in self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
        {
            ops = ops
                .wrapping_add(shard.index_total.load(Ordering::Relaxed))
                .wrapping_add(shard.delete_total.load(Ordering::Relaxed))
                .wrapping_add(shard.refresh_total.load(Ordering::Relaxed));
            busy |= shard.compaction_in_progress.load(Ordering::Acquire);
        }
        WriteActivity { ops, busy }
    }

    /// Refreshes every dirty index whose `index.refresh_interval` has elapsed.
    ///
    /// Indices with `refresh_interval` set to `-1` (`u64::MAX`) or `0` are skipped. A shard that
    /// has no explicit `refresh_interval` and received no search for `index.search.idle.after`
    /// (default 30 s) is search idle: its periodic refresh is skipped and the next search
    /// refreshes it first, unless the shard holds [`IDLE_DEFER_MAX_PENDING_DOCS`] unrefreshed
    /// documents (or [`IDLE_DEFER_MAX_PENDING_BYTES`] of their source, or
    /// [`IDLE_DEFER_MAX_UNREFRESHED_DELETES`] unpublished deletes) or saw no write for [`IDLE_DEFER_QUIESCENCE_MS`]. Returns the number of indices
    /// refreshed.
    pub fn refresh_due_indices(&self) -> QuorixResult<usize> {
        let shards: Vec<Arc<IndexShard>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .cloned()
            .collect();
        let mut refreshed = 0usize;
        for shard in shards {
            // Delete tombstones keep ageing whether or not the shard has something to publish
            // (an index with `refresh_interval: -1` never refreshes by itself). The pool only
            // forgets the deletes that no still-buffered document depends on.
            shard
                .pool
                .prune_deleted(shard.gc_deletes_ms.load(Ordering::Acquire));
            if !shard.has_unrefreshed_writes.load(Ordering::Acquire) {
                continue;
            }
            let Some(refresh_guard) = shard.try_lock_refresh() else {
                // Another refresh is already running on this shard; skip so sibling shards do
                // not stall behind it.
                continue;
            };
            let should_refresh = {
                let state = Self::lock(&shard);
                let interval_ms = state.metadata.settings.refresh_interval_ms;
                if interval_ms == 0
                    || interval_ms == u64::MAX
                    || state.last_refresh_at.elapsed() < Duration::from_millis(interval_ms)
                    || crate::indices_ops::check_not_closed(&state.metadata).is_err()
                {
                    false
                } else {
                    let now = monotonic_ms();
                    if is_search_idle(
                        now,
                        shard.last_search_ms.load(Ordering::Acquire),
                        shard.search_idle_after_ms.load(Ordering::Acquire),
                    ) {
                        // Nobody searches this shard: the writes stay buffered until the next search
                        // refreshes them (see `prepare_shard_for_search`), as long as the unrefreshed
                        // state is small and writes keep arriving.
                        let writes = shard
                            .index_total
                            .load(Ordering::Relaxed)
                            .wrapping_add(shard.delete_total.load(Ordering::Relaxed));
                        if shard.idle_writes_seen.swap(writes, Ordering::AcqRel) != writes {
                            shard.idle_quiet_since_ms.store(now, Ordering::Release);
                        }
                        let quiet_ms =
                            now.saturating_sub(shard.idle_quiet_since_ms.load(Ordering::Acquire));
                        let unrefreshed_deletes = shard
                            .delete_total
                            .load(Ordering::Relaxed)
                            .wrapping_sub(shard.deletes_at_last_refresh.load(Ordering::Relaxed));
                        let unreg = state.sink.unregistered_segments();
                        let unreg_docs: usize =
                            unreg.iter().map(|&(_, docs, _)| docs as usize).sum();
                        let unreg_bytes: usize = unreg
                            .iter()
                            .map(|&(_, _, bytes)| usize::try_from(bytes).unwrap_or(usize::MAX))
                            .sum();
                        let (pool_docs, pool_bytes) = shard.pool.unflushed_docs_and_bytes();
                        let pending_bytes: usize = state
                            .pending
                            .values()
                            .map(|doc| doc.source.len())
                            .sum::<usize>()
                            .max(pool_bytes)
                            .saturating_add(unreg_bytes);
                        if defer_idle_refresh(
                            state
                                .pending
                                .len()
                                .max(pool_docs)
                                .saturating_add(unreg_docs),
                            pending_bytes,
                            usize::try_from(unrefreshed_deletes).unwrap_or(usize::MAX),
                            quiet_ms,
                        ) {
                            shard.idle_refresh_pending.store(true, Ordering::Release);
                            false
                        } else {
                            true
                        }
                    } else {
                        true
                    }
                }
            };
            if !should_refresh {
                continue;
            }
            let needs_compaction = Self::run_refresh_with_guard(
                &shard,
                &refresh_guard,
                self.persistence.as_deref(),
                false,
            )?;
            refreshed += 1;
            if needs_compaction {
                self.maybe_spawn_background_compaction(&shard);
            }
        }
        Ok(refreshed)
    }

    /// Marks `shard` as searched and, when it is search idle with unrefreshed writes, refreshes it
    /// so the search sees every write acknowledged before it.
    ///
    /// A shard is search idle when `index.refresh_interval` is not set explicitly and no search
    /// reached it for `index.search.idle.after`. While it is, the periodic refresh leaves writes
    /// buffered and flags the shard; any search that finds the flag (or the idle time) refreshes
    /// under the shard lock, so concurrent searches wait for that refresh instead of reading a
    /// stale snapshot.
    pub(crate) fn prepare_shard_for_search(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        let now = monotonic_ms();
        let last_search = shard.last_search_ms.fetch_max(now, Ordering::AcqRel);
        if !shard.has_unrefreshed_writes.load(Ordering::Acquire) {
            return Ok(());
        }
        let idle_after = shard.search_idle_after_ms.load(Ordering::Acquire);
        if idle_after == u64::MAX
            || !(shard.idle_refresh_pending.load(Ordering::Acquire)
                || is_search_idle(now, last_search, idle_after))
        {
            return Ok(());
        }
        shard.idle_refresh_pending.store(true, Ordering::Release);
        let needs_compaction = {
            let refresh_guard = shard.lock_refresh();
            let should_refresh = {
                let state = Self::lock(shard);
                let run = shard.has_unrefreshed_writes.load(Ordering::Acquire)
                    && crate::indices_ops::check_not_closed(&state.metadata).is_ok();
                if !run {
                    shard.idle_refresh_pending.store(false, Ordering::Release);
                }
                run
            };
            if should_refresh {
                let needs = Self::run_refresh_with_guard(
                    shard,
                    &refresh_guard,
                    self.persistence.as_deref(),
                    false,
                )?;
                shard.idle_refresh_pending.store(false, Ordering::Release);
                needs
            } else {
                false
            }
        };
        if needs_compaction {
            self.maybe_spawn_background_compaction(shard);
        }
        Ok(())
    }

    /// Highest sequence number a commit of segments with `del_floors` may claim as covered, as the
    /// `max_seq_no` of [`NodePersistence::on_segments_flushed`], or [`NO_SEQ_NO_COVERAGE`].
    ///
    /// `settled_seq_no` is the pool's settled sequence number. `del_floors` are the floors of the
    /// segments whose live docs this commit does not persist: the WAL records of deletes (and
    /// overwrites) that only those live docs hold stay replayable until a later commit persists
    /// them or a merge rewrites the segment, so the claim stops below the lowest of them.
    fn covered_seq_no(settled_seq_no: i64, del_floors: impl IntoIterator<Item = i64>) -> u64 {
        let delete_floor = del_floors.into_iter().min().unwrap_or(i64::MAX);
        u64::try_from(settled_seq_no.min(delete_floor.saturating_sub(1)))
            .unwrap_or(NO_SEQ_NO_COVERAGE)
    }

    /// Writes the `.del` file of every segment whose live docs changed since a commit last
    /// persisted them and whose deletes are all backed by flushed segments (see
    /// [`SegmentEntry::live_docs_persistable`]). Returns the `(segment, del_gen)` pairs to hand
    /// to [`Self::mark_live_docs_persisted`] once the commit that references them succeeded.
    /// Costs nothing when no live docs changed.
    fn persist_dirty_live_docs(
        shard: &IndexShard,
        state: &ShardState,
        persistence: &dyn NodePersistence,
        durable_seq_floor: i64,
    ) -> QuorixResult<Vec<(SegmentUlid, u64)>> {
        if !persistence.persists_live_docs() {
            return Ok(Vec::new());
        }
        let mut files: Vec<Arc<LiveDocs>> = Vec::new();
        for entry in state
            .segments
            .iter()
            .filter(|s| s.live_docs_persistable(durable_seq_floor))
        {
            if let Some(live) = entry.reader.live_docs() {
                files.push(Arc::clone(live));
            }
        }
        if files.is_empty() {
            return Ok(Vec::new());
        }
        persistence.persist_live_docs(&shard.name, shard.key, &files)?;
        Ok(files
            .iter()
            .map(|live| (live.segment_ulid(), live.del_gen()))
            .collect())
    }

    /// `true` when deletes that only the live docs hold have waited for a commit for
    /// [`LIVE_DOCS_COMMIT_INTERVAL`].
    fn live_docs_commit_due(state: &ShardState) -> bool {
        state.last_live_docs_commit.elapsed() >= LIVE_DOCS_COMMIT_INTERVAL
    }

    /// Records that a commit succeeded and persisted the live docs written by
    /// [`Self::persist_dirty_live_docs`]: their deletes no longer pin the WAL. Must run under
    /// the same shard lock as the write, so the generations still match.
    fn mark_live_docs_persisted(state: &mut ShardState, persisted: &[(SegmentUlid, u64)]) {
        state.commit_pending = false;
        if !persisted.is_empty() {
            state.last_live_docs_commit = Instant::now();
        }
        for (ulid, del_gen) in persisted {
            if let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == *ulid)
                && entry.reader.del_gen() == *del_gen
            {
                entry.persisted_del_gen = *del_gen;
                entry.del_floor = i64::MAX;
                entry.del_max_seq = i64::MIN;
            }
        }
    }

    pub(crate) fn refresh_locked(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        persistence: Option<&dyn NodePersistence>,
    ) -> QuorixResult<()> {
        Self::refresh_locked_with(shard, refresh_guard, state, persistence, false)
    }

    /// Refreshes the shard. A commit is written when a segment was flushed; with
    /// `commit_live_docs` (explicit flush, shutdown) a commit is also written when only the live
    /// docs changed, so the deletes become durable without the WAL.
    pub(crate) fn refresh_locked_with(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
    ) -> QuorixResult<()> {
        // The marks are cleared before the cut, so a write that arrives during the refresh sets
        // them again and is not lost; a refresh that leaves work behind or fails restores them.
        let refresh_started = std::time::Instant::now();
        let had_unrefreshed_writes = shard.has_unrefreshed_writes.swap(false, Ordering::AcqRel);
        let had_idle_refresh_pending = shard.idle_refresh_pending.swap(false, Ordering::AcqRel);
        let deletes_before_cut = shard.delete_total.load(Ordering::Relaxed);
        match Self::refresh_at_cut(shard, refresh_guard, state, persistence, commit_live_docs) {
            Ok(work_left) => {
                shard
                    .deletes_at_last_refresh
                    .store(deletes_before_cut, Ordering::Relaxed);
                if work_left {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                shard.refresh_total.fetch_add(1, Ordering::Relaxed);
                shard.stats.on_refresh(refresh_started.elapsed());
                Ok(())
            }
            Err(err) => {
                if had_unrefreshed_writes {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                if had_idle_refresh_pending {
                    shard.idle_refresh_pending.store(true, Ordering::Release);
                }
                Err(err)
            }
        }
    }

    /// Refreshes a shard while holding `refresh_lock` instead of `state` across
    /// `pool.refresh_with_cut()`, preventing segment flushes and disk syncs from stalling
    /// concurrent writes, `prepare_bulk_targets`, and `begin_primary_write`.
    fn refresh_shard_unlocked(
        &self,
        shard: &IndexShard,
        commit_live_docs: bool,
        prepare: impl FnOnce(&mut ShardState) -> QuorixResult<bool>,
    ) -> QuorixResult<bool> {
        let refresh_guard = shard.lock_refresh();
        let should_run = {
            let mut state = Self::lock(shard);
            crate::indices_ops::check_not_closed(&state.metadata)?;
            prepare(&mut state)?
        };
        if !should_run {
            return Ok(false);
        }
        Self::run_refresh_with_guard(
            shard,
            &refresh_guard,
            self.persistence.as_deref(),
            commit_live_docs,
        )
    }

    /// Executes one refresh cut with `shard.refresh_lock` already held and `shard.state` NOT held.
    pub(crate) fn run_refresh_with_guard(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
    ) -> QuorixResult<bool> {
        let refresh_started = std::time::Instant::now();
        let had_unrefreshed_writes = shard.has_unrefreshed_writes.swap(false, Ordering::AcqRel);
        let had_idle_refresh_pending = shard.idle_refresh_pending.swap(false, Ordering::AcqRel);
        let deletes_before_cut = shard.delete_total.load(Ordering::Relaxed);
        let cut = shard.pool.refresh_with_cut();
        let (infos, cut_generation) = match cut {
            Ok(pair) => pair,
            Err(err) => {
                if had_unrefreshed_writes {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                if had_idle_refresh_pending {
                    shard.idle_refresh_pending.store(true, Ordering::Release);
                }
                return Err(err);
            }
        };
        let breakers = shard.readers.breakers();
        let mut prebuilt = match Self::build_unregistered_readers(shard, breakers.as_ref()) {
            Ok(map) => map,
            Err(err) => {
                if had_unrefreshed_writes {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                if had_idle_refresh_pending {
                    shard.idle_refresh_pending.store(true, Ordering::Release);
                }
                return Err(err);
            }
        };
        let (needs_compaction, deferred_mmap, post_commit_err) = {
            let mut state = Self::lock(shard);
            match Self::finish_refresh_at_cut(
                shard,
                refresh_guard,
                &mut state,
                persistence,
                commit_live_docs,
                infos,
                cut_generation,
                false,
                &mut prebuilt,
                true,
            ) {
                Ok((work_left, deferred, post_commit_err)) => {
                    shard
                        .deletes_at_last_refresh
                        .store(deletes_before_cut, Ordering::Relaxed);
                    if work_left {
                        shard.has_unrefreshed_writes.store(true, Ordering::Release);
                    }
                    shard.refresh_total.fetch_add(1, Ordering::Relaxed);
                    shard.stats.on_refresh(refresh_started.elapsed());
                    (
                        Self::background_merge_wanted(&state),
                        deferred,
                        post_commit_err,
                    )
                }
                Err(err) => {
                    if had_unrefreshed_writes {
                        shard.has_unrefreshed_writes.store(true, Ordering::Release);
                    }
                    if had_idle_refresh_pending {
                        shard.idle_refresh_pending.store(true, Ordering::Release);
                    }
                    return Err(err);
                }
            }
        };
        if let Some(p) = persistence
            && !deferred_mmap.is_empty()
        {
            Self::swap_segments_to_mmap(shard, p, &deferred_mmap, breakers.as_ref())?;
        }
        if let Some(err) = post_commit_err {
            return Err(err);
        }
        Ok(needs_compaction)
    }

    /// Builds readers for flushed segments not yet registered on `shard` without holding
    /// `shard.state` while validating sections.
    fn build_unregistered_readers(
        shard: &IndexShard,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<HashMap<SegmentUlid, Arc<QsegSegmentReader>>> {
        let pending: Vec<(SegmentUlid, Arc<quorix_index::qseg::QsegReader>)> = {
            let state = Self::lock(shard);
            let flushed = state.sink.flushed_ulids();
            let mut out = Vec::new();
            for ulid in flushed.iter() {
                if state.registered_flushes.contains(ulid) {
                    continue;
                }
                if let Some(qseg) = state.sink.reader(*ulid) {
                    out.push((*ulid, qseg));
                }
            }
            out
        };
        let mut built = HashMap::with_capacity(pending.len());
        for (ulid, qseg) in pending {
            let reader = QsegSegmentReader::from_qseg_with_breakers(qseg, None, None, breakers)?;
            built.insert(ulid, Arc::new(reader));
        }
        Ok(built)
    }

    /// Re-opens persisted segments as mmap readers and validates them without holding
    /// `shard.state`, then swaps only entries still present in `state.segments` while keeping
    /// any live-docs deletions attached in the meantime.
    fn swap_segments_to_mmap(
        shard: &IndexShard,
        persistence: &dyn NodePersistence,
        ulids: &[SegmentUlid],
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<()> {
        let mut reopened: Vec<(
            SegmentUlid,
            Arc<quorix_index::qseg::QsegReader>,
            QsegSegmentReader,
        )> = Vec::with_capacity(ulids.len());
        for &ulid in ulids {
            let Some(mmap_qseg) = persistence.open_segment_mmap(&shard.name, shard.key, ulid)?
            else {
                continue;
            };
            let reader = QsegSegmentReader::from_qseg_with_breakers(
                Arc::clone(&mmap_qseg),
                None,
                None,
                breakers,
            )?;
            reopened.push((ulid, mmap_qseg, reader));
        }
        if reopened.is_empty() {
            return Ok(());
        }
        let mut state = Self::lock(shard);
        let mut swapped = false;
        for (ulid, mmap_qseg, reader) in reopened {
            let Some(pos) = state.segments.iter().position(|s| s.ulid == ulid) else {
                continue;
            };
            state.sink.replace_reader(ulid, mmap_qseg);
            let live = state.segments[pos].reader.live_docs().cloned();
            state.segments[pos].reader = Arc::new(reader.try_with_live_docs(live)?);
            swapped = true;
        }
        if swapped {
            Self::publish_readers(shard, &state);
        }
        Ok(())
    }

    /// The refresh itself: publishes everything up to the pool's cut. Returns `true` when work
    /// is left for the next refresh: segments flushed or buffered after the cut, or tombstones
    /// of operations after it.
    fn refresh_at_cut(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
    ) -> QuorixResult<bool> {
        let (infos, cut_generation) = shard.pool.refresh_with_cut()?;
        let mut prebuilt = HashMap::new();
        let (work_left, _, post_commit_err) = Self::finish_refresh_at_cut(
            shard,
            refresh_guard,
            state,
            persistence,
            commit_live_docs,
            infos,
            cut_generation,
            true,
            &mut prebuilt,
            false,
        )?;
        if let Some(err) = post_commit_err {
            return Err(err);
        }
        Ok(work_left)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_refresh_at_cut(
        shard: &IndexShard,
        _refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
        infos: Vec<quorix_index::FlushedSegmentInfo>,
        cut_generation: u64,
        clear_all_pending: bool,
        prebuilt: &mut HashMap<SegmentUlid, Arc<QsegSegmentReader>>,
        defer_mmap_swap: bool,
    ) -> QuorixResult<(bool, Vec<SegmentUlid>, Option<QuorixError>)> {
        // Everything up to this sequence number is in a flushed segment. Documents that a
        // concurrent `_bulk` worker still holds in a checked-out buffer, or that an auto flush
        // has not finished, are above it. It has to be read before the flushed segments are
        // listed: a flush that ends in between only lowers it.
        let unflushed_seq_no = shard.pool.unflushed_floor();
        let flushed = state.sink.flushed_ulids();
        // Segments sealed after the cut hold operations that are not part of this refresh, even
        // when they are flushed already. They stay unregistered until the next refresh, and the
        // commit below must not claim the sequence numbers they hold. Read after the listing:
        // a segment that is listed was recorded when it was sealed.
        let sealed_after_cut = shard.pool.sealed_since_cut();
        let held_floor = sealed_after_cut
            .iter()
            .map(|(_, floor)| *floor)
            .min()
            .unwrap_or(i64::MAX);
        let unflushed_seq_no = unflushed_seq_no.min(held_floor);
        let held_back: HashSet<SegmentUlid> = sealed_after_cut
            .iter()
            .map(|(ulid, _)| *ulid)
            .filter(|ulid| flushed.contains(ulid))
            .collect();
        let file_backed = state.sink.file_store().is_some();
        let prev_durable_seq_floor = state.durable_seq_floor;
        let prev_commit_pending = state.commit_pending;
        let mut newly_flushed: Vec<(SegmentUlid, u32, Arc<[u8]>, u128)> = Vec::new();
        let mut added_flushes: Vec<(SegmentUlid, (u64, u128), bool)> = Vec::new();
        let mut newly_persisted = false;
        let vmap = shard.pool.live_version_map();
        let restore_added_flushes =
            |state: &mut ShardState,
             added: Vec<(SegmentUlid, (u64, u128), bool)>,
             captured_list: Vec<(SegmentUlid, u32, Arc<[u8]>, u128)>| {
                let mut captured_map: HashMap<SegmentUlid, (Arc<[u8]>, u128)> = captured_list
                    .into_iter()
                    .map(|(ulid, _, bytes, xxh3)| (ulid, (bytes, xxh3)))
                    .collect();
                let added_set: HashSet<SegmentUlid> = added.iter().map(|(u, _, _)| *u).collect();
                state.segments.retain(|s| !added_set.contains(&s.ulid));
                for (ulid, meta, had_meta) in added {
                    state.registered_flushes.remove(&ulid);
                    let cap = captured_map.remove(&ulid);
                    if had_meta || cap.is_some() {
                        state.sink.restore_flushed(ulid, meta, cap);
                    }
                }
            };
        for ulid in flushed.iter() {
            if state.registered_flushes.contains(ulid) || held_back.contains(ulid) {
                continue;
            }
            let Some(qseg) = state.sink.reader(*ulid) else {
                restore_added_flushes(state, added_flushes, newly_flushed);
                return Err(internal("flushed segment bundle missing from sink"));
            };
            let doc_count = qseg.doc_count();
            let captured = state.sink.take_captured(*ulid);
            let flushed_meta = state.sink.take_flushed_meta(*ulid);
            let had_meta = flushed_meta.is_some();
            let (qseg_bytes_len, file_xxh3_128) = match (&captured, flushed_meta) {
                (Some((bytes, xxh3)), _) => (bytes.len() as u64, *xxh3),
                (None, Some(meta)) => meta,
                (None, None) => {
                    let info = infos.iter().find(|i| i.segment_ulid == *ulid);
                    (
                        info.map_or(0, |i| i.qseg_bytes_len),
                        info.map_or(0, |i| i.file_xxh3_128),
                    )
                }
            };
            newly_persisted |= file_backed && captured.is_none();
            let reader = match prebuilt.remove(ulid) {
                Some(ready) => ready,
                None => match QsegSegmentReader::from_qseg_with_breakers(
                    qseg,
                    None,
                    None,
                    shard.readers.breakers().as_ref(),
                ) {
                    Ok(reader) => Arc::new(reader),
                    Err(err) => {
                        if had_meta || captured.is_some() {
                            state.sink.restore_flushed(
                                *ulid,
                                (qseg_bytes_len, file_xxh3_128),
                                captured,
                            );
                        }
                        restore_added_flushes(state, added_flushes, newly_flushed);
                        return Err(err);
                    }
                },
            };
            state.segments.push(SegmentEntry {
                ulid: *ulid,
                reader,
                doc_count,
                qseg_bytes_len,
                file_xxh3_128,
                del_floor: i64::MAX,
                del_max_seq: i64::MIN,
                persisted_del_gen: 0,
            });
            state.registered_flushes.insert(*ulid);
            added_flushes.push((*ulid, (qseg_bytes_len, file_xxh3_128), had_meta));
            if let Some((bytes, xxh3)) = captured {
                newly_flushed.push((*ulid, doc_count, bytes, xxh3));
            }
        }

        // The deletes reach the live docs before the commit below: a commit never claims a
        // delete that is not part of the segment set it writes (see `covered_seq_no`).
        // Tombstones of operations after the cut stay in the log: their new versions are not
        // published yet, so the old ones stay visible until the next refresh.
        let tombstones = vmap.drain_tombstones_through(cut_generation);
        let mut applied_tombstones: Vec<quorix_index::TombstoneRef> = Vec::new();
        let mut prev_readers: Vec<(SegmentUlid, Arc<QsegSegmentReader>, i64, i64)> = Vec::new();
        if !tombstones.is_empty() {
            let mut per_segment: BTreeMap<SegmentUlid, (Vec<u32>, i64, i64)> = BTreeMap::new();
            let mut deferred: Vec<quorix_index::TombstoneRef> = Vec::new();
            for t in tombstones {
                if state.segments.iter().any(|s| s.ulid == t.segment_ulid) {
                    let slot = per_segment
                        .entry(t.segment_ulid)
                        .or_insert_with(|| (Vec::new(), i64::MAX, i64::MIN));
                    slot.0.push(t.doc_id);
                    slot.1 = slot.1.min(t.seq_no.as_i64());
                    slot.2 = slot.2.max(t.seq_no.as_i64());
                    applied_tombstones.push(t);
                } else if state.sink.reader(t.segment_ulid).is_some() {
                    // Flushed after the segment list above was taken: apply it once published.
                    deferred.push(t);
                }
            }
            vmap.requeue_tombstones(deferred);
            let mut apply_err: Option<QuorixError> = None;
            for (ulid, (doc_ids, min_seq_no, max_seq_no)) in per_segment {
                let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == ulid) else {
                    continue;
                };
                let mut live = match entry.reader.live_docs() {
                    Some(existing) => (**existing).clone(),
                    None => match LiveDocs::new_all_live(ulid, entry.doc_count) {
                        Ok(l) => l,
                        Err(err) => {
                            apply_err = Some(internal(err));
                            break;
                        }
                    },
                };
                let mut bad = false;
                for doc_id in doc_ids {
                    if let Err(err) = live.delete(doc_id) {
                        apply_err = Some(internal(err));
                        bad = true;
                        break;
                    }
                }
                if bad {
                    break;
                }
                if let Err(err) = live.advance_del_gen() {
                    apply_err = Some(internal(err));
                    break;
                }
                let next_reader = match entry.reader.try_with_live_docs(Some(Arc::new(live))) {
                    Ok(r) => Arc::new(r),
                    Err(err) => {
                        apply_err = Some(err);
                        break;
                    }
                };
                prev_readers.push((
                    ulid,
                    Arc::clone(&entry.reader),
                    entry.del_floor,
                    entry.del_max_seq,
                ));
                entry.reader = next_reader;
                entry.del_floor = entry.del_floor.min(min_seq_no);
                entry.del_max_seq = entry.del_max_seq.max(max_seq_no);
            }
            if let Some(err) = apply_err {
                for (ulid, old_reader, old_floor, old_max) in prev_readers {
                    if let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == ulid) {
                        entry.reader = old_reader;
                        entry.del_floor = old_floor;
                        entry.del_max_seq = old_max;
                    }
                }
                restore_added_flushes(state, added_flushes, newly_flushed);
                vmap.requeue_tombstones(applied_tombstones);
                return Err(err);
            }
        }

        // Read after the drain, so that the deletes this refresh applied do not lower the claim:
        // they are in the live docs now, and `del_floor` holds the claim back when the commit
        // does not persist those. Every operation up to `unflushed_seq_no` had recorded its
        // tombstone when that floor was read, so one that is not applied (put back above, or
        // later than the cut) is still pending here and keeps the claim below it.
        let settled_seq_no = unflushed_seq_no.min(vmap.pending_tombstone_floor().saturating_sub(1));

        // Live docs that the commit below persists no longer pin the WAL: only the deletes that
        // stay in memory (no persistence of live docs, or no commit) hold the claim back.
        //
        // Every operation up to `unflushed_seq_no` is in a segment that is in `state.segments`
        // now (see above), so the commit below lists the segment of every overwrite that the
        // live docs it persists contain. Deletes above it may belong to a document that is
        // still buffered (and, for `_bulk`, not in the WAL yet): their live docs stay in
        // memory.
        state.durable_seq_floor = state.durable_seq_floor.max(unflushed_seq_no);
        let durable_seq_floor = state.durable_seq_floor;
        let persists_live_docs = persistence.is_some_and(|p| p.persists_live_docs());
        // Deletes alone never write a commit on their own schedule (no flushed segment moves),
        // so one is due after `LIVE_DOCS_COMMIT_INTERVAL` to bound the WAL a restart replays.
        let live_docs_due = commit_live_docs || Self::live_docs_commit_due(state);
        let live_docs_commit = live_docs_due
            && persists_live_docs
            && state
                .segments
                .iter()
                .any(|s| s.live_docs_persistable(durable_seq_floor));
        let commit_now = !newly_flushed.is_empty()
            || newly_persisted
            || live_docs_commit
            || (state.commit_pending && persistence.is_some());
        let persisting = persists_live_docs && commit_now;
        let covered_seq_no = Self::covered_seq_no(
            settled_seq_no,
            state
                .segments
                .iter()
                .filter(|s| !(persisting && s.live_docs_persistable(durable_seq_floor)))
                .map(|s| s.del_floor),
        );
        // Roll back uncommitted segment additions and drained tombstones only if persistence fails
        // before the manifest is exposed/durable. Errors after rename/durable keep the commit so
        // no later merge can discard files referenced by the manifest.
        let rollback_persist =
            |state: &mut ShardState,
             prev_readers: Vec<(SegmentUlid, Arc<QsegSegmentReader>, i64, i64)>,
             added: Vec<(SegmentUlid, (u64, u128), bool)>,
             captured_list: Vec<(SegmentUlid, u32, Arc<[u8]>, u128)>,
             applied: Vec<quorix_index::TombstoneRef>| {
                for (ulid, old_reader, old_floor, old_max) in prev_readers {
                    if let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == ulid) {
                        entry.reader = old_reader;
                        entry.del_floor = old_floor;
                        entry.del_max_seq = old_max;
                    }
                }
                restore_added_flushes(state, added, captured_list);
                state.durable_seq_floor = prev_durable_seq_floor;
                state.commit_pending = prev_commit_pending || commit_now;
                vmap.requeue_tombstones(applied);
            };
        let persisted_live_docs = match persistence {
            Some(p) if persisting => {
                match Self::persist_dirty_live_docs(shard, state, p, durable_seq_floor) {
                    Ok(persisted) => persisted,
                    Err(err) => {
                        rollback_persist(
                            state,
                            prev_readers,
                            added_flushes,
                            newly_flushed,
                            applied_tombstones,
                        );
                        return Err(err);
                    }
                }
            }
            _ => Vec::new(),
        };
        let mut post_commit_err: Option<QuorixError> = None;
        if let Some(p) = persistence
            && newly_flushed.is_empty()
            && commit_now
        {
            // Segment files were written durably when they were flushed; only the manifest
            // commit that references them (and the live docs written above) is left.
            let active_segments: Vec<(SegmentUlid, u32, u64, u128)> = state
                .segments
                .iter()
                .map(|s| (s.ulid, s.doc_count, s.qseg_bytes_len, s.file_xxh3_128))
                .collect();
            let outcome = match p.on_segments_replaced_with_outcome(
                &shard.name,
                shard.key,
                &active_segments,
                covered_seq_no,
                shard.repl.term(),
            ) {
                Ok(outcome) => outcome,
                Err(err) => {
                    rollback_persist(
                        state,
                        prev_readers,
                        added_flushes,
                        newly_flushed,
                        applied_tombstones,
                    );
                    return Err(err);
                }
            };
            Self::apply_refresh_commit_outcome(
                shard,
                state,
                p,
                outcome,
                covered_seq_no,
                &persisted_live_docs,
                &mut post_commit_err,
            );
        }

        let mut committed_newly_flushed = false;
        if let Some(p) = persistence
            && !newly_flushed.is_empty()
        {
            let active_segments: Vec<(SegmentUlid, u32, u64, u128)> = state
                .segments
                .iter()
                .map(|s| (s.ulid, s.doc_count, s.qseg_bytes_len, s.file_xxh3_128))
                .collect();
            let flush_res = {
                let seg_slices: Vec<(SegmentUlid, u32, &[u8], u128)> = newly_flushed
                    .iter()
                    .map(|(ulid, doc_count, bytes, xxh3)| {
                        (*ulid, *doc_count, bytes.as_ref(), *xxh3)
                    })
                    .collect();
                p.on_segments_flushed_with_outcome(
                    &shard.name,
                    shard.key,
                    &seg_slices,
                    &active_segments,
                    covered_seq_no,
                    shard.repl.term(),
                )
            };
            let outcome = match flush_res {
                Ok(outcome) => outcome,
                Err(err) => {
                    rollback_persist(
                        state,
                        prev_readers,
                        added_flushes,
                        newly_flushed,
                        applied_tombstones,
                    );
                    return Err(err);
                }
            };
            Self::apply_refresh_commit_outcome(
                shard,
                state,
                p,
                outcome,
                covered_seq_no,
                &persisted_live_docs,
                &mut post_commit_err,
            );
            committed_newly_flushed = true;
        }

        // Publish before swapping heap bundles to mmap so an mmap error cannot leave committed
        // segments unpublished.
        let snapshot: Vec<Arc<QsegSegmentReader>> = state
            .segments
            .iter()
            .map(|s| Arc::clone(&s.reader))
            .collect();
        shard.readers.publish(snapshot);
        // The published readers now serve every id of the segments below, so the version map no
        // longer has to track them.
        let published: HashSet<SegmentUlid> = state.segments.iter().map(|s| s.ulid).collect();
        vmap.retire_published(|ulid| published.contains(&ulid));
        // Deletes that are applied to the published live docs and older than `index.gc_deletes`
        // no longer have to keep their version.
        shard
            .pool
            .prune_deleted(shard.gc_deletes_ms.load(Ordering::Acquire));
        if clear_all_pending {
            state.pending.clear();
            if state.pending.capacity() > PENDING_RETAINED_CAPACITY {
                state.pending.shrink_to(PENDING_RETAINED_CAPACITY);
            }
        } else {
            // Preserve unrefreshed writes that landed after `cut()` while `state` was released,
            // but drop any pending source superseded by a newer sequence number in `vmap`.
            prune_pending_and_shrink(state, &vmap);
        }
        state.last_refresh_at = Instant::now();

        let mut deferred_mmap = Vec::new();
        if committed_newly_flushed && let Some(p) = persistence {
            // Release heap Arc<[u8]> immediately after disk durability and swap to OS mmap.
            if defer_mmap_swap {
                deferred_mmap.reserve(newly_flushed.len());
                for (ulid, _doc_count, bytes, _file_xxh3_128) in newly_flushed {
                    drop(bytes);
                    deferred_mmap.push(ulid);
                }
            } else {
                let mut swapped_mmap = false;
                let mut mmap_err = None;
                for (ulid, _doc_count, bytes, _file_xxh3_128) in newly_flushed {
                    drop(bytes);
                    match p.open_segment_mmap(&shard.name, shard.key, ulid) {
                        Ok(Some(mmap_qseg)) => {
                            match QsegSegmentReader::from_qseg_with_breakers(
                                Arc::clone(&mmap_qseg),
                                state
                                    .segments
                                    .iter()
                                    .find(|s| s.ulid == ulid)
                                    .and_then(|entry| entry.reader.live_docs().cloned()),
                                None,
                                shard.readers.breakers().as_ref(),
                            ) {
                                Ok(reader) => {
                                    state.sink.replace_reader(ulid, mmap_qseg);
                                    if let Some(entry) =
                                        state.segments.iter_mut().find(|s| s.ulid == ulid)
                                    {
                                        entry.reader = Arc::new(reader);
                                        swapped_mmap = true;
                                    }
                                }
                                Err(err) => {
                                    if mmap_err.is_none() {
                                        mmap_err = Some(err);
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            if mmap_err.is_none() {
                                mmap_err = Some(err);
                            }
                        }
                    }
                }
                if swapped_mmap {
                    Self::publish_readers(shard, state);
                }
                if let Some(err) = mmap_err
                    && post_commit_err.is_none()
                {
                    post_commit_err = Some(err);
                }
            }
        }
        Ok((
            !held_back.is_empty()
                || vmap.tombstone_count() > 0
                || shard.pool.has_unflushed_documents(),
            deferred_mmap,
            post_commit_err,
        ))
    }

    /// Applies the outcome of a refresh manifest commit, retiring any previously deferred
    /// segments only after `fsync_dir` made the manifest durable.
    fn apply_refresh_commit_outcome(
        shard: &IndexShard,
        state: &mut ShardState,
        p: &dyn NodePersistence,
        outcome: CommitOutcome,
        covered_seq_no: u64,
        persisted_live_docs: &[(SegmentUlid, u64)],
        post_commit_err: &mut Option<QuorixError>,
    ) {
        match outcome {
            CommitOutcome::Committed => {
                state.last_committed_seq_no = Some(covered_seq_no);
                Self::mark_live_docs_persisted(state, persisted_live_docs);
                if let Err(err) = Self::drain_deferred_retire(shard, state, p, &[]) {
                    state.commit_pending = true;
                    if post_commit_err.is_none() {
                        *post_commit_err = Some(err);
                    }
                }
            }
            CommitOutcome::DurableWithMaintenanceError(err) => {
                state.last_committed_seq_no = Some(covered_seq_no);
                Self::mark_live_docs_persisted(state, persisted_live_docs);
                state.commit_pending = true;
                if let Err(retire_err) = Self::drain_deferred_retire(shard, state, p, &[]) {
                    *post_commit_err = Some(retire_err);
                }
                if post_commit_err.is_none() {
                    *post_commit_err = Some(err);
                }
            }
            CommitOutcome::VisibleNotDurable(err) => {
                // Keep `commit_pending` set and do not retire old segments until a later commit
                // completes `fsync_dir`.
                state.commit_pending = true;
                if post_commit_err.is_none() {
                    *post_commit_err = Some(err);
                }
            }
        }
    }

    /// Retires `newly_retired` plus any ULIDs previously deferred after a non-durable commit,
    /// skipping any segment still listed in `state.segments`.
    fn drain_deferred_retire(
        shard: &IndexShard,
        state: &mut ShardState,
        p: &dyn NodePersistence,
        newly_retired: &[SegmentUlid],
    ) -> QuorixResult<()> {
        if state.deferred_retire.is_empty() && newly_retired.is_empty() {
            return Ok(());
        }
        let mut to_retire = std::mem::take(&mut state.deferred_retire);
        for &ulid in newly_retired {
            if !to_retire.contains(&ulid) {
                to_retire.push(ulid);
            }
        }
        to_retire.retain(|ulid| !state.segments.iter().any(|s| s.ulid == *ulid));
        if to_retire.is_empty() {
            return Ok(());
        }
        p.on_segments_retired(&shard.name, shard.key, &to_retire)
    }

    fn apply_merge_commit_outcome(
        shard: &IndexShard,
        state: &mut ShardState,
        p: &dyn NodePersistence,
        outcome: CommitOutcome,
        persisted: &[(SegmentUlid, u64)],
        retired_ulids: &[SegmentUlid],
    ) -> QuorixResult<Option<QuorixError>> {
        match outcome {
            CommitOutcome::Committed => {
                Self::mark_live_docs_persisted(state, persisted);
                Self::drain_deferred_retire(shard, state, p, retired_ulids)?;
                Ok(None)
            }
            CommitOutcome::DurableWithMaintenanceError(err) => {
                Self::mark_live_docs_persisted(state, persisted);
                state.commit_pending = true;
                Self::drain_deferred_retire(shard, state, p, retired_ulids)?;
                Ok(Some(err))
            }
            CommitOutcome::VisibleNotDurable(err) => {
                // The old manifest may still win on power loss, so keep all retired segment files
                // on disk until a later commit completes `fsync_dir`.
                state.commit_pending = true;
                for &ulid in retired_ulids {
                    if !state.deferred_retire.contains(&ulid) {
                        state.deferred_retire.push(ulid);
                    }
                }
                Ok(Some(err))
            }
        }
    }

    /// Captures the inputs of one merge. Must be called with the shard lock held; the merge
    /// itself then runs without it. Returns `None` when a source segment has no reader.
    fn snapshot_merge_inputs(
        shard: &IndexShard,
        state: &ShardState,
        selected_indices: &[usize],
    ) -> QuorixResult<Option<MergeSnapshot>> {
        let mut inputs: Vec<MergeSegmentInput> = Vec::with_capacity(selected_indices.len());
        let mut retired_ulids: Vec<SegmentUlid> = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            let seg = &state.segments[idx];
            let Some(qseg) = state.sink.reader(seg.ulid) else {
                return Ok(None);
            };
            let live_docs = match seg.reader.live_docs() {
                Some(existing) => (**existing).clone(),
                None => LiveDocs::new_all_live(seg.ulid, seg.doc_count).map_err(internal)?,
            };
            inputs.push(MergeSegmentInput::new(qseg, live_docs)?);
            retired_ulids.push(seg.ulid);
        }
        Ok(Some(MergeSnapshot {
            inputs,
            retired_ulids,
            knn_configs: state.sink.knn_configs(),
            nested_knn_parents: state.sink.nested_knn_parents(),
            index_sort: state.sink.index_sort(),
            file_store: state.sink.file_store(),
            // A delete that reaches a source later is either pending now, still running, or
            // allocated later: all of them are above the settled sequence number.
            carry_del_floor: shard.pool.settled_seq_no().saturating_add(1),
            unregistered: false,
        }))
    }

    /// Captures the inputs of a merge of flushed segments that no refresh has registered yet.
    /// Must be called with the shard lock held. Returns `None` when one of them is gone.
    fn snapshot_unregistered_inputs(
        shard: &IndexShard,
        state: &ShardState,
        ulids: &[SegmentUlid],
    ) -> QuorixResult<Option<MergeSnapshot>> {
        let unregistered = state.sink.unregistered_segments();
        let mut inputs: Vec<MergeSegmentInput> = Vec::with_capacity(ulids.len());
        for ulid in ulids {
            let Some(&(_, doc_count, _)) = unregistered.iter().find(|(u, _, _)| u == ulid) else {
                return Ok(None);
            };
            let Some(qseg) = state.sink.reader(*ulid) else {
                return Ok(None);
            };
            let live_docs = LiveDocs::new_all_live(*ulid, doc_count).map_err(internal)?;
            inputs.push(MergeSegmentInput::new(qseg, live_docs)?);
        }
        Ok(Some(MergeSnapshot {
            inputs,
            retired_ulids: ulids.to_vec(),
            knn_configs: state.sink.knn_configs(),
            nested_knn_parents: state.sink.nested_knn_parents(),
            index_sort: state.sink.index_sort(),
            file_store: state.sink.file_store(),
            // Their deletes are pending tombstones that the swap remaps; none reaches a live
            // docs of a source.
            carry_del_floor: shard.pool.settled_seq_no().saturating_add(1),
            unregistered: true,
        }))
    }

    /// Serialises a merged bundle. With a file store the sections stream straight to the
    /// durable file and the reader maps it; otherwise one owned buffer backs the reader, and a
    /// shared copy is kept only when persistence still needs the raw bytes.
    fn build_merged_segment(
        writer: QsegWriter,
        file_store: Option<&dyn SegmentFileStore>,
        keep_bytes_for_persistence: bool,
    ) -> QuorixResult<BuiltSegment> {
        if let Some(store) = file_store {
            let (summary, qseg) = store.write_segment(writer)?;
            return Ok(BuiltSegment {
                summary,
                qseg,
                heap_bytes: None,
            });
        }
        let (bytes, summary) = writer.into_bytes().map_err(internal)?;
        if keep_bytes_for_persistence {
            let shared: Arc<[u8]> = Arc::from(bytes);
            let qseg = Arc::new(QsegReader::open_bytes(Arc::clone(&shared))?);
            return Ok(BuiltSegment {
                summary,
                qseg,
                heap_bytes: Some(shared),
            });
        }
        let qseg = Arc::new(QsegReader::open_owned(bytes)?);
        Ok(BuiltSegment {
            summary,
            qseg,
            heap_bytes: None,
        })
    }

    /// Collects the deletes that reached the source segments while the merge ran, remapped to
    /// the merged segment. Must be called with the shard lock held.
    fn propagate_merge_deletes(
        state: &ShardState,
        inputs: &[MergeSegmentInput],
        remap: &quorix_index::DocIdRemap,
        merged: &QsegWriteSummary,
    ) -> QuorixResult<Option<LiveDocs>> {
        let mut merged_live: Option<LiveDocs> = None;
        for input in inputs {
            let old_ulid = input.qseg.segment_ulid();
            let Some(seg) = state.segments.iter().find(|s| s.ulid == old_ulid) else {
                continue;
            };
            let Some(current_live) = seg.reader.live_docs() else {
                continue;
            };
            if current_live.deleted_count() <= input.live_docs.deleted_count() {
                continue;
            }
            for old_doc in 0..input.live_docs.doc_count() {
                if input.live_docs.is_live(old_doc)
                    && current_live.is_deleted(old_doc)
                    && let Some(new_doc) = remap.map(old_ulid, old_doc)
                    && new_doc != quorix_index::DELETED_DOC_ID
                {
                    let ld = match merged_live.as_mut() {
                        Some(existing) => existing,
                        None => merged_live.insert(
                            LiveDocs::new_all_live(merged.segment_ulid, merged.doc_count)
                                .map_err(internal)?,
                        ),
                    };
                    ld.delete(new_doc).map_err(internal)?;
                }
            }
        }
        if let Some(ref mut ld) = merged_live {
            ld.advance_del_gen().map_err(internal)?;
        }
        Ok(merged_live)
    }

    /// Merges the snapshotted segments into one without holding the shard lock, then takes the
    /// lock only to swap the merged segment in.
    ///
    /// Deletes and updates that land while the merge runs are applied at the swap: deletes that
    /// reached the source segments are remapped onto the merged segment, and the version map
    /// moves its pending tombstones and its entries located in the sources to the merged
    /// segment while all of its stripes are locked. Returns `false` when a source segment
    /// disappeared in the meantime or the merge was cancelled; nothing is changed in that case
    /// and a written output file is removed.
    ///
    /// A merge of flushed segments that no refresh had registered when the snapshot was taken
    /// (see [`Self::snapshot_unregistered_inputs`]) replaces them in the sink, where the next
    /// refresh registers the result, unless a refresh registered them meanwhile: the swap then
    /// follows the registered path.
    ///
    /// The caller must hold the shard's merge exclusion so no other merge touches the sources.
    fn merge_snapshot(
        shard: &IndexShard,
        persistence: Option<&dyn NodePersistence>,
        snapshot: MergeSnapshot,
        options: &CompactionOptions,
    ) -> QuorixResult<bool> {
        let MergeSnapshot {
            inputs,
            retired_ulids,
            knn_configs,
            nested_knn_parents,
            index_sort,
            file_store,
            carry_del_floor,
            unregistered,
        } = snapshot;
        let output_ulid = fresh_segment_ulid();
        let mut owned_options;
        let effective_options = match file_store.as_deref().and_then(SegmentFileStore::spill_dir) {
            Some(dir) if options.spill_dir.is_none() => {
                owned_options = options.clone();
                owned_options.spill_dir = Some(dir.to_path_buf());
                &owned_options
            }
            _ => options,
        };
        let result = match &index_sort {
            Some(plan) => {
                let keys = inputs
                    .iter()
                    .map(|input| quorix_index::sort_keys_from_qseg(&input.qseg, plan))
                    .collect::<QuorixResult<Vec<_>>>()?;
                quorix_index::compact_segments_sorted(
                    &inputs,
                    output_ulid,
                    &plan.spec,
                    &keys,
                    effective_options,
                )?
            }
            None => quorix_index::compact_segments(&inputs, output_ulid, effective_options)?,
        };
        // Release mimalloc pages freed during compaction immediately even under continuous load.
        quorix_common::memory_trim::collect_now();
        let vmap = shard.pool.live_version_map();

        match result {
            CompactionResult::AllDeleted { .. } => {
                if options.is_cancelled() || shard.merges_stopped.load(Ordering::Acquire) {
                    return Ok(false);
                }
                let mut state = Self::lock(shard);
                if options.is_cancelled() || shard.merges_stopped.load(Ordering::Acquire) {
                    return Ok(false);
                }
                if !retired_ulids
                    .iter()
                    .all(|ulid| state.segments.iter().any(|s| s.ulid == *ulid))
                {
                    return Ok(false);
                }
                state.segments.retain(|s| !retired_ulids.contains(&s.ulid));
                state.sink.retire_segments(&retired_ulids);
                for ulid in &retired_ulids {
                    state.registered_flushes.remove(ulid);
                }
                {
                    // Every document of the retired segments was deleted; their pending
                    // tombstones are moot.
                    let mut swap = vmap.begin_segment_swap();
                    swap.remap_tombstones(&retired_ulids, |_, _| None);
                    Self::publish_readers(shard, &state);
                }
                if let Some(p) = persistence {
                    let active_segments: Vec<(SegmentUlid, u32, u64, u128)> = state
                        .segments
                        .iter()
                        .map(|s| (s.ulid, s.doc_count, s.qseg_bytes_len, s.file_xxh3_128))
                        .collect();
                    // The merge commit does not advance the coverage, but it persists the live
                    // docs that changed, so the next refresh commit no longer holds back for them.
                    // The segment set above is already swapped: a failure below leaves the next
                    // refresh to write the commit.
                    state.commit_pending = true;
                    let persisted =
                        Self::persist_dirty_live_docs(shard, &state, p, state.durable_seq_floor)?;
                    let outcome = p.on_segments_merged_with_outcome(
                        &shard.name,
                        shard.key,
                        &active_segments,
                        shard.repl.term(),
                    )?;
                    let post_commit_err = Self::apply_merge_commit_outcome(
                        shard,
                        &mut state,
                        p,
                        outcome,
                        &persisted,
                        &retired_ulids,
                    )?;
                    Self::publish_readers(shard, &state);
                    if let Some(err) = post_commit_err {
                        return Err(err);
                    }
                    return Ok(true);
                }
                Self::publish_readers(shard, &state);
                Ok(true)
            }
            CompactionResult::Merged {
                mut writer, remap, ..
            } => {
                // Building the output writes the whole file; a cancelled merge skips that work.
                if options.is_cancelled() {
                    return Ok(false);
                }
                if !knn_configs.is_empty() {
                    crate::segment_sink::add_merged_vectors_section(
                        &mut writer,
                        &inputs,
                        &remap,
                        &knn_configs,
                        &nested_knn_parents,
                    )?;
                }
                let built = match Self::build_merged_segment(
                    writer,
                    file_store.as_deref(),
                    persistence.is_some(),
                ) {
                    Ok(built) => {
                        quorix_common::memory_trim::collect_now();
                        built
                    }
                    Err(_)
                        if options.is_cancelled()
                            || shard.merges_stopped.load(Ordering::Acquire) =>
                    {
                        quorix_common::memory_trim::collect_now();
                        return Ok(false);
                    }
                    Err(err) => {
                        quorix_common::memory_trim::collect_now();
                        return Err(err);
                    }
                };
                let BuiltSegment {
                    summary,
                    qseg,
                    heap_bytes,
                } = built;
                let on_disk = file_store.is_some();
                let discard_output = || {
                    if let Some(store) = file_store.as_deref() {
                        store.discard_segment(summary.segment_ulid);
                    }
                };
                if options.is_cancelled() || shard.merges_stopped.load(Ordering::Acquire) {
                    discard_output();
                    return Ok(false);
                }
                let breakers = shard.readers.breakers();
                // Build and validate the merged reader outside `shard.state` so searches and
                // refreshes do not wait behind section verification.
                let base_reader = if !unregistered {
                    match QsegSegmentReader::from_qseg_with_breakers(
                        Arc::clone(&qseg),
                        None,
                        None,
                        breakers.as_ref(),
                    ) {
                        Ok(reader) => Some(reader),
                        Err(err) => {
                            discard_output();
                            return Err(err);
                        }
                    }
                } else {
                    None
                };

                let mut state = Self::lock(shard);
                if options.is_cancelled() || shard.merges_stopped.load(Ordering::Acquire) {
                    drop(state);
                    discard_output();
                    return Ok(false);
                }
                if !retired_ulids
                    .iter()
                    .all(|ulid| state.segments.iter().any(|s| s.ulid == *ulid))
                {
                    if unregistered {
                        if shard.pool.mixes_sealed_since_cut(&retired_ulids) {
                            drop(state);
                            discard_output();
                            return Ok(false);
                        }
                        if state.sink.replace_unregistered(
                            &retired_ulids,
                            summary.segment_ulid,
                            Arc::clone(&qseg),
                            (summary.file_len, summary.file_xxh3_128),
                            heap_bytes.clone(),
                        ) {
                            // Inherit post-cut holdback and lowest floor so the running refresh
                            // does not publish post-cut documents before their tombstones.
                            shard
                                .pool
                                .replace_sealed_since_cut(&retired_ulids, summary.segment_ulid);
                            Self::relocate_merged_documents(
                                &vmap,
                                &retired_ulids,
                                &remap,
                                summary.segment_ulid,
                                None,
                                || {},
                            );
                            // The sources never reached a commit: their files are only pinned.
                            if let Some(store) = file_store.as_deref() {
                                for ulid in &retired_ulids {
                                    store.discard_segment(*ulid);
                                }
                            }
                            return Ok(true);
                        }
                    }
                    drop(state);
                    discard_output();
                    return Ok(false);
                }

                let merged_live =
                    match Self::propagate_merge_deletes(&state, &inputs, &remap, &summary) {
                        Ok(live) => live,
                        Err(err) => {
                            drop(state);
                            discard_output();
                            return Err(err);
                        }
                    };
                let merged_live_arc = merged_live.map(Arc::new);
                let new_reader = match base_reader {
                    Some(base) => match base.try_with_live_docs(merged_live_arc.clone()) {
                        Ok(reader) => Arc::new(reader),
                        Err(err) => {
                            drop(state);
                            discard_output();
                            return Err(err);
                        }
                    },
                    None => match QsegSegmentReader::from_qseg_with_breakers(
                        Arc::clone(&qseg),
                        merged_live_arc.clone(),
                        None,
                        breakers.as_ref(),
                    ) {
                        Ok(reader) => Arc::new(reader),
                        Err(err) => {
                            drop(state);
                            discard_output();
                            return Err(err);
                        }
                    },
                };

                // The carried deletes are the ones the sources absorbed (and the ones that reach
                // the merged segment later raise it again).
                let merged_del_max_seq = state
                    .segments
                    .iter()
                    .filter(|s| retired_ulids.contains(&s.ulid))
                    .map(|s| s.del_max_seq)
                    .max()
                    .unwrap_or(i64::MIN);
                // The merged segment takes the place of the first source: the segment order is
                // the order of the documents, which a later merge keeps (locality compresses).
                let slot = state
                    .segments
                    .iter()
                    .position(|s| retired_ulids.contains(&s.ulid))
                    .unwrap_or(state.segments.len());

                // For persistence layers without a `SegmentFileStore`, write the merged `.qseg`
                // and manifest BEFORE swapping `state.segments` so a failed write leaves memory
                // pointing strictly at segments that exist on disk.
                struct PrePersistedMerge {
                    persisted: Vec<(SegmentUlid, u64)>,
                    outcome: CommitOutcome,
                }
                let mut pre_persisted: Option<PrePersistedMerge> = None;
                if !on_disk
                    && let Some(p) = persistence
                    && let Some(ref shared_bytes) = heap_bytes
                {
                    let mut active_segments: Vec<(SegmentUlid, u32, u64, u128)> =
                        Vec::with_capacity(
                            state.segments.len().saturating_sub(retired_ulids.len()) + 1,
                        );
                    let mut inserted = false;
                    for s in &state.segments {
                        if retired_ulids.contains(&s.ulid) {
                            if !inserted {
                                active_segments.push((
                                    summary.segment_ulid,
                                    summary.doc_count,
                                    summary.file_len,
                                    summary.file_xxh3_128,
                                ));
                                inserted = true;
                            }
                        } else {
                            active_segments.push((
                                s.ulid,
                                s.doc_count,
                                s.qseg_bytes_len,
                                s.file_xxh3_128,
                            ));
                        }
                    }
                    if !inserted {
                        active_segments.push((
                            summary.segment_ulid,
                            summary.doc_count,
                            summary.file_len,
                            summary.file_xxh3_128,
                        ));
                    }
                    state.commit_pending = true;
                    let persisted =
                        Self::persist_dirty_live_docs(shard, &state, p, state.durable_seq_floor)?;
                    let outcome = p.on_merged_segment_flushed_with_outcome(
                        &shard.name,
                        shard.key,
                        summary.segment_ulid,
                        summary.doc_count,
                        shared_bytes,
                        summary.file_xxh3_128,
                        &active_segments,
                        shard.repl.term(),
                    )?;
                    pre_persisted = Some(PrePersistedMerge { persisted, outcome });
                }

                state
                    .sink
                    .register_merged_segment(summary.segment_ulid, Arc::clone(&qseg));
                state.segments.retain(|s| !retired_ulids.contains(&s.ulid));
                let slot = slot.min(state.segments.len());
                state.segments.insert(
                    slot,
                    SegmentEntry {
                        ulid: summary.segment_ulid,
                        reader: new_reader,
                        doc_count: summary.doc_count,
                        qseg_bytes_len: summary.file_len,
                        file_xxh3_128: summary.file_xxh3_128,
                        // The merge dropped every delete it saw; only the carried ones remain.
                        del_floor: if merged_live_arc.is_some() {
                            carry_del_floor
                        } else {
                            i64::MAX
                        },
                        del_max_seq: merged_del_max_seq,
                        persisted_del_gen: 0,
                    },
                );
                state.sink.retire_segments(&retired_ulids);
                for ulid in &retired_ulids {
                    state.registered_flushes.remove(ulid);
                }
                state.registered_flushes.insert(summary.segment_ulid);

                // Hand the tombstones and entries that name a retired segment over to the merged
                // one and publish the new segment set while no writer can hold a stale location.
                Self::relocate_merged_documents(
                    &vmap,
                    &retired_ulids,
                    &remap,
                    summary.segment_ulid,
                    merged_live_arc.as_deref(),
                    || Self::publish_readers(shard, &state),
                );

                let mut needs_mmap_swap = false;
                let mut post_commit_err: Option<QuorixError> = None;
                if let Some(pre) = pre_persisted {
                    if let Some(p) = persistence {
                        post_commit_err = Self::apply_merge_commit_outcome(
                            shard,
                            &mut state,
                            p,
                            pre.outcome,
                            &pre.persisted,
                            &retired_ulids,
                        )?;
                    }
                    drop(heap_bytes);
                    needs_mmap_swap = true;
                } else if let Some(p) = persistence {
                    let active_segments: Vec<(SegmentUlid, u32, u64, u128)> = state
                        .segments
                        .iter()
                        .map(|s| (s.ulid, s.doc_count, s.qseg_bytes_len, s.file_xxh3_128))
                        .collect();
                    // The merge commit does not advance the coverage, but it persists the live
                    // docs that changed (the merged segment carries the deletes that arrived
                    // while the merge ran), so the next refresh commit does not hold back for them.
                    // The segment set above is already swapped: a failure below leaves the next
                    // refresh to write the commit.
                    state.commit_pending = true;
                    let persisted =
                        Self::persist_dirty_live_docs(shard, &state, p, state.durable_seq_floor)?;
                    if on_disk {
                        // The merged file is already durable and mapped; only the manifest
                        // that references it is left.
                        let outcome = p.on_segments_merged_with_outcome(
                            &shard.name,
                            shard.key,
                            &active_segments,
                            shard.repl.term(),
                        )?;
                        post_commit_err = Self::apply_merge_commit_outcome(
                            shard,
                            &mut state,
                            p,
                            outcome,
                            &persisted,
                            &retired_ulids,
                        )?;
                    } else {
                        Self::drain_deferred_retire(shard, &mut state, p, &retired_ulids)?;
                    }
                }
                Self::publish_readers(shard, &state);
                drop(state);
                if needs_mmap_swap && let Some(p) = persistence {
                    Self::swap_segments_to_mmap(
                        shard,
                        p,
                        &[summary.segment_ulid],
                        breakers.as_ref(),
                    )?;
                }
                if let Some(err) = post_commit_err {
                    return Err(err);
                }
                Ok(true)
            }
        }
    }

    /// Hands the version map's pending tombstones and its entries located in `retired` over to
    /// the merged segment `merged_ulid`, while every stripe of the map is locked so no writer
    /// can hold a stale location. `while_locked` runs before the stripes are released.
    fn relocate_merged_documents(
        vmap: &quorix_index::LiveVersionMap,
        retired: &[SegmentUlid],
        remap: &quorix_index::DocIdRemap,
        merged_ulid: SegmentUlid,
        merged_live: Option<&LiveDocs>,
        while_locked: impl FnOnce(),
    ) {
        let mut swap = vmap.begin_segment_swap();
        swap.remap_tombstones(retired, |ulid, doc| {
            remap
                .map(ulid, doc)
                .filter(|new_doc| *new_doc != quorix_index::DELETED_DOC_ID)
                .map(|new_doc| (merged_ulid, new_doc))
        });
        swap.relocate_entries(retired, |ulid, doc| {
            remap
                .map(ulid, doc)
                .filter(|new_doc| *new_doc != quorix_index::DELETED_DOC_ID)
                .filter(|new_doc| merged_live.is_none_or(|live| live.is_live(*new_doc)))
                .map(|new_doc| (merged_ulid, new_doc))
        });
        while_locked();
    }

    /// Publishes the shard's current segment readers to searchers.
    fn publish_readers(shard: &IndexShard, state: &ShardState) {
        let snapshot: Vec<Arc<QsegSegmentReader>> = state
            .segments
            .iter()
            .map(|s| Arc::clone(&s.reader))
            .collect();
        shard.readers.publish(snapshot);
    }

    /// Claims the shard's merge slot, waiting for a running background or force merge to
    /// finish. The slot is released when the returned guard drops.
    fn acquire_merge_exclusion(shard: &IndexShard) -> QuorixResult<MergeExclusion<'_>> {
        let deadline = Instant::now() + Self::MERGE_EXCLUSION_WAIT;
        loop {
            if shard
                .compaction_in_progress
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(MergeExclusion(&shard.compaction_in_progress));
            }
            if Instant::now() >= deadline {
                return Err(internal("timed out waiting for a running segment merge"));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Claims the shard's merge slot for a force merge without waiting for a background merge
    /// to finish: the running one is cancelled (it stops between terms and blocks and discards
    /// its output) and none starts meanwhile. Another force merge of the shard is waited for.
    fn claim_merge_exclusion_from_background(
        shard: &IndexShard,
    ) -> QuorixResult<MergeExclusion<'_>> {
        struct Waiting<'a>(&'a AtomicUsize);
        impl Drop for Waiting<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        // Counted before the running merge is asked to stop, so a background merge that
        // registers its cancel flag later sees the count and gives up on its own.
        shard.force_merges_waiting.fetch_add(1, Ordering::AcqRel);
        let _waiting = Waiting(&shard.force_merges_waiting);
        shard.cancel_running_merge();
        Self::acquire_merge_exclusion(shard)
    }

    /// Longest time a force merge waits for another merge of the same shard to finish.
    const MERGE_EXCLUSION_WAIT: Duration = Duration::from_secs(600);

    /// Size-tiered policy that selects background merges (see [`TieredMergePolicy::background`]).
    fn background_merge_policy() -> TieredMergePolicy {
        TieredMergePolicy::background_with_max_merged_bytes(
            quorix_index::background_max_merged_segment_bytes(merge_memory_limit_bytes()),
        )
    }

    /// Per-segment sizes and deletes as the merge policy sees them.
    fn merge_infos(state: &ShardState) -> Vec<SegmentMergeInfo> {
        state
            .segments
            .iter()
            .map(|seg| SegmentMergeInfo {
                segment_ulid: seg.ulid,
                size_bytes: seg.qseg_bytes_len,
                doc_count: seg.doc_count,
                deleted_count: seg
                    .reader
                    .live_docs()
                    .map_or(0, |ld| ld.deleted_count().min(seg.doc_count)),
            })
            .collect()
    }

    /// Selects the segments of the next background merge, as positions in `state.segments`.
    ///
    /// Segments of similar size are merged once a size tier holds more than its allowance, so a
    /// document is rewritten `O(log n)` times, the segment count stays bounded, and the output
    /// of one merge never exceeds [`quorix_index::BACKGROUND_MAX_MERGED_SEGMENT_BYTES`].
    fn plan_background_merge(state: &ShardState) -> QuorixResult<Option<Vec<usize>>> {
        let policy = Self::background_merge_policy();
        if !policy.may_need_merge(state.segments.len()) {
            return Ok(None);
        }
        let infos = Self::merge_infos(state);
        let Some(candidate) = policy.find_background_merge(&infos)? else {
            return Ok(None);
        };
        let mut positions: Vec<usize> = candidate
            .segments
            .iter()
            .filter_map(|ulid| state.segments.iter().position(|s| s.ulid == *ulid))
            .collect();
        positions.sort_unstable();
        Ok((positions.len() >= 2).then_some(positions))
    }

    /// Selects the flushed segments that no refresh has registered yet for the next background
    /// merge, in flush order. They are planned like registered ones, among themselves, so the
    /// segment count stays bounded while a refresh is deferred (a shard nobody searches does not
    /// refresh during an ingest). Segments sealed after the current cut are never mixed with
    /// pre-cut segments in the same merge.
    fn plan_unregistered_merge(
        state: &ShardState,
        held_after_cut: &HashSet<SegmentUlid>,
    ) -> QuorixResult<Option<Vec<SegmentUlid>>> {
        let policy = Self::background_merge_policy();
        let flushed = state.sink.unregistered_segments();
        if !policy.may_need_merge(flushed.len()) {
            return Ok(None);
        }
        let plan_group =
            |group: &[(SegmentUlid, u32, u64)]| -> QuorixResult<Option<Vec<SegmentUlid>>> {
                if !policy.may_need_merge(group.len()) {
                    return Ok(None);
                }
                let infos: Vec<SegmentMergeInfo> = group
                    .iter()
                    .map(|&(segment_ulid, doc_count, size_bytes)| SegmentMergeInfo {
                        segment_ulid,
                        size_bytes,
                        doc_count,
                        deleted_count: 0,
                    })
                    .collect();
                let Some(candidate) = policy.find_background_merge(&infos)? else {
                    return Ok(None);
                };
                let selected: Vec<SegmentUlid> = group
                    .iter()
                    .map(|&(ulid, _, _)| ulid)
                    .filter(|ulid| candidate.segments.contains(ulid))
                    .collect();
                Ok((selected.len() >= 2).then_some(selected))
            };
        if held_after_cut.is_empty() {
            return plan_group(&flushed);
        }
        let (post, pre): (Vec<_>, Vec<_>) = flushed
            .into_iter()
            .partition(|(ulid, _, _)| held_after_cut.contains(ulid));
        if let Some(selected) = plan_group(&pre)? {
            return Ok(Some(selected));
        }
        plan_group(&post)
    }

    /// The next background merge: registered segments first, then flushed ones that wait for a
    /// refresh.
    fn plan_next_merge(
        shard: &IndexShard,
        state: &ShardState,
    ) -> QuorixResult<Option<PlannedMerge>> {
        if let Some(positions) = Self::plan_background_merge(state)? {
            return Ok(Some(PlannedMerge::Registered(positions)));
        }
        let held = shard.pool.sealed_since_cut_ulids();
        Ok(Self::plan_unregistered_merge(state, &held)?.map(PlannedMerge::Unregistered))
    }

    /// Whether `state` has a background merge to start.
    fn background_merge_wanted(state: &ShardState) -> bool {
        if matches!(Self::plan_background_merge(state), Ok(Some(_))) {
            return true;
        }
        matches!(
            Self::plan_unregistered_merge(state, &HashSet::new()),
            Ok(Some(_))
        )
    }

    /// Spawns a single background compaction thread for `shard` if one is not already running.
    ///
    /// Must be called **after** `shard.state` is unlocked so segment merges never stall
    /// concurrent `_bulk` or `_search` requests.
    fn maybe_spawn_background_compaction(&self, shard: &Arc<IndexShard>) {
        if shard.merges_stopped.load(Ordering::Acquire)
            || shard.force_merges_waiting.load(Ordering::Acquire) > 0
        {
            return;
        }
        if shard
            .compaction_in_progress
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        struct CompactionGuard(Arc<IndexShard>);
        impl Drop for CompactionGuard {
            fn drop(&mut self) {
                self.0
                    .compaction_in_progress
                    .store(false, Ordering::Release);
                MERGE_SLOT_RELEASES.fetch_add(1, Ordering::AcqRel);
            }
        }

        let shard_clone = Arc::clone(shard);
        let persistence = self.persistence.clone();
        let thread_name = format!("quorix-compact-{}", shard.name);
        let spawned = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let _guard = CompactionGuard(Arc::clone(&shard_clone));
                let _watch = stats::MergeWatch::begin(&shard_clone);
                if let Err(err) =
                    Self::run_background_compaction(&shard_clone, persistence.as_deref())
                {
                    eprintln!(
                        "quorix: background compaction failed for {}: {err}",
                        shard_clone.name
                    );
                }
            });
        if let Err(err) = spawned {
            shard.compaction_in_progress.store(false, Ordering::Release);
            eprintln!(
                "quorix: failed to spawn background compaction thread for {}: {err}",
                shard.name
            );
        }
    }

    /// Runs tiered background segment compaction outside the shard mutex.
    ///
    /// Briefly locks `shard.state` to snapshot merge inputs, executes `compact_segments`
    /// completely lock-free, then re-locks to atomically install the merged segment while
    /// propagating any tombstones added during compaction.
    ///
    /// Each merge registers a cancel flag on the shard. A force merge, the deletion of the index
    /// and the shutdown of the node set it: the merge stops between terms and blocks, its output
    /// is discarded, and no further merge starts while a force merge waits.
    fn run_background_compaction(
        shard: &IndexShard,
        persistence: Option<&dyn NodePersistence>,
    ) -> QuorixResult<()> {
        struct RunningMerge<'a>(&'a IndexShard);
        impl Drop for RunningMerge<'_> {
            fn drop(&mut self) {
                *self
                    .0
                    .running_merge_cancel
                    .lock()
                    .unwrap_or_else(|p| p.into_inner()) = None;
            }
        }
        let interrupted = || {
            shard.merges_stopped.load(Ordering::Acquire)
                || shard.force_merges_waiting.load(Ordering::Acquire) > 0
        };
        loop {
            // Claimed for one merge at a time and before its snapshot, so waiting shards hold no
            // merge inputs and a shard with a steady stream of merges queues behind the others.
            let Some(_permit) =
                BACKGROUND_MERGES.acquire_unless(background_merge_permits(), interrupted)
            else {
                break;
            };
            // Registered before the waiting force merges are looked at: a force merge that
            // counts itself first and cancels afterwards either finds this flag or is seen here.
            let cancel = Arc::new(AtomicBool::new(false));
            *shard
                .running_merge_cancel
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&cancel));
            let _running = RunningMerge(shard);
            if interrupted() {
                break;
            }
            let mut options = CompactionOptions::default().with_cancel(cancel);
            options.breakers = shard.readers.breakers();
            let snapshot = {
                let state = Self::lock(shard);
                if crate::indices_ops::is_index_closed(&state.metadata) {
                    break;
                }
                options.id_doc_table = state.sink.id_doc_table_enabled();
                let snapshot = match Self::plan_next_merge(shard, &state)? {
                    None => break,
                    Some(PlannedMerge::Registered(selected)) => {
                        Self::snapshot_merge_inputs(shard, &state, &selected)?
                    }
                    Some(PlannedMerge::Unregistered(ulids)) => {
                        Self::snapshot_unregistered_inputs(shard, &state, &ulids)?
                    }
                };
                match snapshot {
                    Some(snapshot) => snapshot,
                    None => break,
                }
            };
            match Self::merge_snapshot(shard, persistence, snapshot, &options) {
                Ok(true) => {}
                Ok(false) => break,
                Err(QuorixError::TaskCancelled { .. }) => break,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Splits the segments, in shard order, into `target` runs of consecutive segments with
    /// about the same number of live documents, for forcemerge. Every run keeps the order of its
    /// segments, and the runs keep the order of the shard, so the merged documents stay in
    /// the order they were written in.
    fn partition_segment_groups(state: &ShardState, target: usize) -> Vec<Vec<SegmentUlid>> {
        let live: Vec<u64> = state
            .segments
            .iter()
            .map(|seg| {
                seg.reader
                    .live_docs()
                    .map_or(u64::from(seg.doc_count), |ld| {
                        u64::from(ld.live_doc_count())
                    })
            })
            .collect();
        consecutive_runs(&live, target)
            .into_iter()
            .map(|run| {
                run.into_iter()
                    .map(|idx| state.segments[idx].ulid)
                    .collect()
            })
            .collect()
    }

    /// Force-merges a single shard down to at most `max_num_segments` segments.
    ///
    /// The merge runs outside the shard lock (see [`Self::merge_snapshot`]), so indexing,
    /// deletes and searches continue meanwhile. The shard's merge exclusion keeps other merges
    /// of the same segments out.
    pub(crate) fn forcemerge_shard(
        &self,
        shard: &IndexShard,
        max_num_segments: Option<u64>,
        only_expunge_deletes: bool,
        flush: bool,
    ) -> QuorixResult<()> {
        let _exclusion = Self::claim_merge_exclusion_from_background(shard)?;
        let persistence = self.persistence.as_deref();
        let _watch = stats::MergeWatch::begin(shard);
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = Self::lock(shard);
            if crate::indices_ops::is_index_closed(&state.metadata) {
                return Ok(());
            }
            if flush {
                let flush_started = std::time::Instant::now();
                Self::refresh_locked(shard, &refresh_guard, &mut state, persistence)?;
                shard.flush_total.fetch_add(1, Ordering::Relaxed);
                shard.stats.on_flush(flush_started.elapsed());
            }
        }
        let mut options =
            CompactionOptions::for_force_merge().with_cancel(Arc::clone(&shard.merges_stopped));
        options.breakers = Some(self.breaker_registry());
        options.id_doc_table = self.cluster_supports_110_features();
        if only_expunge_deletes {
            let snapshot = {
                let state = Self::lock(shard);
                let selected: Vec<usize> = state
                    .segments
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, seg)| {
                        let dead = seg.reader.live_docs().map_or(0, |ld| ld.deleted_count());
                        (dead > 0).then_some(idx)
                    })
                    .collect();
                if selected.is_empty() {
                    None
                } else {
                    Self::snapshot_merge_inputs(shard, &state, &selected)?
                }
            };
            if let Some(snapshot) = snapshot {
                Self::merge_snapshot(shard, persistence, snapshot, &options)?;
            }
        } else {
            let groups = {
                let state = Self::lock(shard);
                let target = usize::try_from(max_num_segments.unwrap_or(1))
                    .unwrap_or(usize::MAX)
                    .max(1);
                if state.segments.len() > 1 && state.segments.len() > target {
                    Self::partition_segment_groups(&state, target)
                } else {
                    Vec::new()
                }
            };
            for group in groups {
                if group.len() < 2 {
                    continue;
                }
                let snapshot = {
                    let state = Self::lock(shard);
                    if crate::indices_ops::is_index_closed(&state.metadata) {
                        break;
                    }
                    let indices: Vec<usize> = group
                        .iter()
                        .filter_map(|ulid| state.segments.iter().position(|s| s.ulid == *ulid))
                        .collect();
                    if indices.len() >= 2 {
                        Self::snapshot_merge_inputs(shard, &state, &indices)?
                    } else {
                        None
                    }
                };
                if let Some(snapshot) = snapshot {
                    Self::merge_snapshot(shard, persistence, snapshot, &options)?;
                }
            }
        }
        let state = Self::lock(shard);
        Self::publish_readers(shard, &state);
        Ok(())
    }

    /// Resolves an index, write alias, or data stream into hoisted [`BulkIndexTarget`]s (one per
    /// physical shard unit) for the parallel `_bulk` fast path. Returns `Ok(None)` when the
    /// request must fall back to the sequential write path (missing index or unsupported rules).
    pub(crate) fn prepare_bulk_targets(
        &self,
        index: &str,
    ) -> QuorixResult<Option<Vec<Arc<BulkIndexTarget>>>> {
        let (target_name, data_stream) = {
            let state = self.store.current_state();
            if let Some(ds) = state.data_stream(index) {
                let Some(backing_index) = ds.current_write_index() else {
                    return Ok(None);
                };
                (
                    backing_index.to_owned(),
                    Some(Arc::new(DataStreamBulkTarget {
                        name: ds.name.clone(),
                        timestamp_field: ds.timestamp_field.clone(),
                        expected_generation: ds.generation,
                    })),
                )
            } else if crate::routing_ops::alias_sets_routing(&state, index) {
                return Ok(None);
            } else {
                drop(state);
                let name = match self.resolve_write_alias_target(index)? {
                    Some(target) => target,
                    None => index.to_owned(),
                };
                (name, None)
            }
        };
        let Some(units) = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&target_name)
            .cloned()
        else {
            return Ok(None);
        };
        if units.is_empty() {
            return Ok(None);
        }
        let metadata = units[0].metadata_snapshot.load_full();
        self.check_write_allowed(&metadata)?;
        let mapping = units[0].mapping_snapshot.load_full();
        // These indices answer to rules the sequential path checks per item.
        if crate::join_field::join_field(&mapping).is_some()
            || crate::doc_checks::is_append_only(&metadata.settings)
            || metadata.mapping.routing_required
            || metadata
                .settings
                .extra
                .contains_key("index.routing_partition_size")
        {
            return Ok(None);
        }
        let unit_count = self.unit_count_for(&metadata);
        let mut out = Vec::with_capacity(units.len());
        for shard in units {
            let unit_mapping = shard.mapping_snapshot.load_full();
            let registry = shard
                .registry
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            out.push(Arc::new(BulkIndexTarget {
                shard,
                metadata: Arc::clone(&metadata),
                settings: metadata.settings.clone(),
                mapping: unit_mapping,
                registry,
                unit_count,
                data_stream: data_stream.clone(),
            }));
        }
        Ok(Some(out))
    }

    fn data_stream_is_current(&self, target: &BulkIndexTarget) -> bool {
        let Some(ds_target) = target.data_stream.as_deref() else {
            return true;
        };
        self.store
            .current_state()
            .data_stream(&ds_target.name)
            .is_some_and(|ds| {
                ds.generation == ds_target.expected_generation
                    && ds.current_write_index() == Some(target.shard.name.as_str())
            })
    }

    /// Selects the hoisted bulk target for `(id, routing)`.
    /// Returns [`QuorixError::NoLocalCopy`] naming the missing shard when this node does not hold it.
    pub(crate) fn pick_bulk_target(
        targets: &[Arc<BulkIndexTarget>],
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<BulkIndexTarget>> {
        let Some(first) = targets.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: String::new(),
            });
        };
        let unit_count = first.unit_count;
        if unit_count <= 1 {
            return targets
                .iter()
                .find(|t| t.shard.key.shard == 0)
                .cloned()
                .ok_or_else(|| Self::no_local_shard_error(&first.shard.name, 0));
        }
        let wanted = Self::unit_of(&first.metadata, unit_count, id, routing);
        targets
            .iter()
            .find(|t| t.shard.key.shard == wanted)
            .cloned()
            .ok_or_else(|| Self::no_local_shard_error(&first.shard.name, wanted))
    }

    /// Commits a finished shard batch's stats and pending sources under one short `shard.state`
    /// lock and triggers background compaction when an auto-flush occurred.
    fn commit_bulk_outcomes(
        &self,
        target: &BulkIndexTarget,
        inputs: &[BulkIndexInput<'_>],
        batch_started: Instant,
        outcomes: &mut Vec<BulkIndexOutcome>,
    ) {
        // Numbers that failed writes consumed become no-ops.
        self.record_burned_seq_nos(&target.shard);
        // Join failure safety: ensure outcomes align 1:1 with inputs.
        if outcomes.len() != inputs.len() {
            outcomes.resize_with(inputs.len(), || {
                BulkIndexOutcome::Failed(internal("bulk indexing worker produced no outcome"))
            });
        }
        let needs_compaction = {
            let mut state = Self::lock(&target.shard);
            let mut flushed_any = false;
            let mut indexed_count = 0u64;
            let mut indexed_bytes = 0u64;
            let mut conflicts = 0u64;
            for (pos, outcome) in outcomes.iter().enumerate() {
                if matches!(
                    outcome,
                    BulkIndexOutcome::Failed(QuorixError::VersionConflict { .. })
                ) {
                    conflicts += 1;
                }
                if let BulkIndexOutcome::Indexed { flushed, .. } = outcome {
                    flushed_any |= *flushed;
                    indexed_count += 1;
                    indexed_bytes += inputs[pos].source.len() as u64;
                }
            }
            target
                .shard
                .stats
                .on_bulk_index(batch_started.elapsed(), indexed_count, indexed_bytes);
            if conflicts > 0 {
                target.shard.stats.on_index_failed(conflicts);
            }
            if flushed_any {
                // Bulk writes serve unrefreshed GETs straight from DWPT buffers rather than
                // duplicating `_source` and `_id` into `state.pending`; only single-doc/replica
                // entries left in `state.pending` need pruning after a flush.
                if !state.pending.is_empty() {
                    let vmap = target.shard.pool.live_version_map();
                    prune_pending_and_shrink(&mut state, &vmap);
                }
            }
            if indexed_count > 0 {
                target
                    .shard
                    .has_unrefreshed_writes
                    .store(true, Ordering::Release);
                target
                    .shard
                    .index_total
                    .fetch_add(indexed_count, Ordering::Relaxed);
            }
            // Flushed segments are merged without waiting for a refresh, which a shard nobody
            // searches defers for as long as the ingest runs.
            flushed_any && Self::background_merge_wanted(&state)
        };
        if needs_compaction {
            self.maybe_spawn_background_compaction(&target.shard);
        }
    }

    fn resolve_bulk_outcomes(
        &self,
        target: &BulkIndexTarget,
        inputs: &[BulkIndexInput<'_>],
        outcomes: Vec<BulkIndexOutcome>,
        mut wal_batch: Option<&mut WriteBatch>,
    ) -> Vec<(BulkIndexOutcome, usize)> {
        let mut resolved: Vec<(BulkIndexOutcome, usize)> = Vec::with_capacity(outcomes.len());
        for (input, outcome) in inputs.iter().zip(outcomes) {
            match outcome {
                BulkIndexOutcome::NeedsSequential => {
                    let opts = WriteOptions {
                        create_only: input.create_only,
                        if_seq_no: input.if_seq_no,
                        if_primary_term: input.if_primary_term,
                        version: input.version,
                        version_type: input.version_type.clone(),
                        refresh: RefreshPolicy::None,
                        routing: None,
                        pipeline: Some("_none".to_owned()),
                        pipeline_done: true,
                        generated_id: input.generated_id,
                        user: None,
                        wait_for_active_shards: None,
                        timeout: None,
                        ..Default::default()
                    };
                    let target_name = target
                        .data_stream
                        .as_deref()
                        .map_or(target.shard.name.as_str(), |ds| ds.name.as_str());
                    let result = self.index_doc_canonical_with_auto_id(
                        target_name,
                        input.id.as_deref(),
                        input.auto_id,
                        &input.source,
                        &opts,
                        wal_batch.as_deref_mut(),
                    );
                    let flush_gen = wal_batch.as_deref().map_or(0, |b| b.flushes.len());
                    resolved.push((
                        match result {
                            Ok(outcome) => BulkIndexOutcome::Done(outcome),
                            Err(err) => BulkIndexOutcome::Failed(err),
                        },
                        flush_gen,
                    ));
                }
                other => {
                    if let BulkIndexOutcome::Indexed {
                        outcome: out,
                        flushed,
                    } = other
                    {
                        let flush_gen = if let Some(batch) = wal_batch.as_deref_mut() {
                            batch
                                .touched
                                .insert((target.shard.name.clone(), target.shard.key.shard));
                            self.record_index_op_bytes(
                                batch,
                                &target.shard,
                                &out,
                                &input.source,
                                None,
                                true,
                            );
                            batch.flushes.len()
                        } else {
                            0
                        };
                        resolved.push((
                            BulkIndexOutcome::Indexed {
                                outcome: out,
                                flushed,
                            },
                            flush_gen,
                        ));
                    } else {
                        resolved.push((other, 0));
                    }
                }
            }
        }
        resolved
    }

    /// Runs `task(idx)` for every `idx` in `0..count` across at most `max_workers` workers
    /// sharing the bounded `Write` pool (including the calling thread), never spawning threads
    /// per shard and never touching the `Search` pool.
    fn run_indexed_on_write_pool<F>(&self, count: usize, max_workers: usize, task: F)
    where
        F: Fn(usize) + Send + Sync + 'static,
    {
        if count == 0 {
            return;
        }
        let task = Arc::new(task);
        let pool = self.pools.pool(PoolKind::Write);
        let extra = max_workers
            .min(pool.config().threads)
            .min(count)
            .saturating_sub(1);
        if extra == 0 {
            for idx in 0..count {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task(idx)));
            }
            return;
        }
        let next = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(extra);
        for _ in 0..extra {
            let next = Arc::clone(&next);
            let task = Arc::clone(&task);
            if let Ok(handle) = pool.try_execute(move || {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= count {
                        break;
                    }
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task(idx)));
                }
            }) {
                handles.push(handle);
            }
        }
        loop {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= count {
                break;
            }
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task(idx)));
        }
        for handle in handles {
            let _ = handle.wait();
        }
    }

    /// Indexes multiple shard groups of one `_bulk` request concurrently on the bounded `Write`
    /// pool. Permits are acquired in waves on the coordinator thread so a wait on one shard
    /// always flushes and releases previously held permits first (never blocking a drain).
    pub(crate) fn bulk_index_groups(
        &self,
        groups: Vec<BulkGroup<'_>>,
        wal_batch: &mut WriteBatch,
    ) -> Vec<Vec<(BulkIndexOutcome, usize)>> {
        struct InFlight;
        impl Drop for InFlight {
            fn drop(&mut self) {
                BULK_REQUESTS_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let mut results: Vec<Option<Vec<(BulkIndexOutcome, usize)>>> =
            (0..groups.len()).map(|_| None).collect();
        let mut next_group = 0usize;
        while next_group < groups.len() {
            let mut wave: Vec<usize> = Vec::new();
            let mut need_flush_before_wait = false;
            while next_group < groups.len() {
                let idx = next_group;
                if !self.data_stream_is_current(&groups[idx].target) {
                    let g = &groups[idx];
                    let fallback = (0..g.inputs.len())
                        .map(|_| BulkIndexOutcome::NeedsSequential)
                        .collect();
                    results[idx] = Some(self.resolve_bulk_outcomes(
                        &g.target,
                        &g.inputs,
                        fallback,
                        Some(wal_batch),
                    ));
                    next_group += 1;
                    continue;
                }
                let shard = &groups[idx].target.shard;
                if wal_batch.permits.is_empty() && wave.is_empty() {
                    match self.begin_primary_write(wal_batch, shard, &WriteOptions::default()) {
                        Ok(()) => {
                            wave.push(idx);
                            next_group += 1;
                        }
                        Err(err) => {
                            results[idx] = Some(
                                groups[idx]
                                    .inputs
                                    .iter()
                                    .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                                    .collect(),
                            );
                            next_group += 1;
                        }
                    }
                } else {
                    match self.try_begin_primary_write_now(wal_batch, shard) {
                        Ok(()) => {
                            wave.push(idx);
                            next_group += 1;
                        }
                        Err(QuorixError::UnavailableShards { .. }) => {
                            // Never wait for this shard while holding permits for earlier shards.
                            need_flush_before_wait = true;
                            break;
                        }
                        Err(err) => {
                            results[idx] = Some(
                                groups[idx]
                                    .inputs
                                    .iter()
                                    .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                                    .collect(),
                            );
                            next_group += 1;
                        }
                    }
                }
            }
            if !wave.is_empty() {
                let in_flight = BULK_REQUESTS_IN_FLIGHT.fetch_add(1, Ordering::AcqRel) + 1;
                let _in_flight = InFlight;
                let cores = quorix_query::parallel::available_cores().clamp(2, 8);
                let workers = (cores / in_flight).min(wave.len()).max(1);
                let wave_outcomes: Vec<Vec<BulkIndexOutcome>> = if workers <= 1 {
                    wave.iter()
                        .map(|&idx| {
                            let group = &groups[idx];
                            let started = Instant::now();
                            let _write = group.target.shard.pool.begin_write();
                            let mut out = run_bulk_worker(&group.target, &group.inputs, true);
                            self.commit_bulk_outcomes(
                                &group.target,
                                &group.inputs,
                                started,
                                &mut out,
                            );
                            out
                        })
                        .collect()
                } else {
                    let jobs: Arc<Vec<(Arc<BulkIndexTarget>, Vec<BulkIndexInput<'static>>)>> =
                        Arc::new(
                            wave.iter()
                                .map(|&idx| {
                                    let g = &groups[idx];
                                    (
                                        Arc::clone(&g.target),
                                        g.inputs.iter().map(BulkIndexInput::to_static).collect(),
                                    )
                                })
                                .collect(),
                        );
                    type WaveOutcomeSlot = Mutex<Option<(Instant, Vec<BulkIndexOutcome>)>>;
                    let slots: Arc<Vec<WaveOutcomeSlot>> =
                        Arc::new((0..wave.len()).map(|_| Mutex::new(None)).collect());
                    let job_ref = Arc::clone(&jobs);
                    let slot_ref = Arc::clone(&slots);
                    self.run_indexed_on_write_pool(wave.len(), workers, move |pos| {
                        let started = Instant::now();
                        let (target, inputs) = &job_ref[pos];
                        let _write = target.shard.pool.begin_write();
                        let out = run_bulk_worker(target, inputs, true);
                        *slot_ref[pos].lock().unwrap_or_else(|p| p.into_inner()) =
                            Some((started, out));
                    });
                    wave.iter()
                        .enumerate()
                        .map(|(pos, &idx)| {
                            let group = &groups[idx];
                            let (started, mut out) = slots[pos]
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .take()
                                .unwrap_or_else(|| {
                                    (
                                        Instant::now(),
                                        group
                                            .inputs
                                            .iter()
                                            .map(|_| {
                                                BulkIndexOutcome::Failed(internal(
                                                    "bulk indexing worker panicked",
                                                ))
                                            })
                                            .collect(),
                                    )
                                });
                            self.commit_bulk_outcomes(
                                &group.target,
                                &group.inputs,
                                started,
                                &mut out,
                            );
                            out
                        })
                        .collect()
                };
                for (&idx, out) in wave.iter().zip(wave_outcomes) {
                    let group = &groups[idx];
                    results[idx] = Some(self.resolve_bulk_outcomes(
                        &group.target,
                        &group.inputs,
                        out,
                        Some(wal_batch),
                    ));
                }
            }
            if need_flush_before_wait && let Err(err) = self.flush_partial_batch(wal_batch) {
                for rem in next_group..groups.len() {
                    if results[rem].is_none() {
                        results[rem] = Some(
                            groups[rem]
                                .inputs
                                .iter()
                                .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                                .collect(),
                        );
                    }
                }
                break;
            }
        }
        results
            .into_iter()
            .zip(&groups)
            .map(|(res, g)| {
                res.unwrap_or_else(|| {
                    g.inputs
                        .iter()
                        .map(|_| (BulkIndexOutcome::Failed(internal("bulk group missing")), 0))
                        .collect()
                })
            })
            .collect()
    }

    /// Refreshes multiple touched shard units on the shared bounded `Write` pool.
    pub(crate) fn refresh_units_parallel(&self, units: &[(String, u32)]) -> QuorixResult<()> {
        if units.len() <= 1 {
            for (index, unit) in units {
                match self.refresh_unit_number(index, *unit) {
                    Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                    Err(err) => return Err(err),
                }
            }
            return Ok(());
        }
        let mut shards = Vec::with_capacity(units.len());
        for (index, unit) in units {
            match self.shard_unit(index, *unit) {
                Ok(shard) => shards.push(shard),
                Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) => return Err(err),
            }
        }
        if shards.len() <= 1 {
            for shard in &shards {
                match self.refresh_shard(shard) {
                    Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                    Err(err) => return Err(err),
                }
            }
            return Ok(());
        }
        let cores = quorix_query::parallel::available_cores().clamp(2, 8);
        let first_err: Arc<Mutex<Option<QuorixError>>> = Arc::new(Mutex::new(None));
        let compact_shards: Arc<Mutex<Vec<Arc<IndexShard>>>> = Arc::new(Mutex::new(Vec::new()));
        let persistence = self.persistence.clone();
        let shards_arc = Arc::new(shards);
        let err_ref = Arc::clone(&first_err);
        let compact_ref = Arc::clone(&compact_shards);
        let count = shards_arc.len();
        self.run_indexed_on_write_pool(count, cores.min(count), move |idx| {
            let shard = &shards_arc[idx];
            let res = {
                let refresh_guard = shard.lock_refresh();
                let closed = {
                    let state = Self::lock(shard);
                    crate::indices_ops::check_not_closed(&state.metadata)
                };
                match closed {
                    Ok(()) => Self::run_refresh_with_guard(
                        shard,
                        &refresh_guard,
                        persistence.as_deref(),
                        false,
                    ),
                    Err(err) => Err(err),
                }
            };
            match res {
                Ok(needs_compaction) => {
                    if needs_compaction {
                        compact_ref
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .push(Arc::clone(shard));
                    }
                }
                Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) => {
                    let mut slot = err_ref.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.is_none() {
                        *slot = Some(err);
                    }
                }
            }
        });
        for shard in compact_shards
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .drain(..)
        {
            self.maybe_spawn_background_compaction(&shard);
        }
        if let Some(err) = first_err.lock().unwrap_or_else(|p| p.into_inner()).take() {
            return Err(err);
        }
        Ok(())
    }

    /// Indexes a `_bulk` group against one hoisted target: prepares documents and runs
    /// `DwptPool::index_document` concurrently across the long-lived `write` pool workers (no
    /// `ShardState` lock held), then commits state/pending/WAL metadata in item order. Documents
    /// that discover new dynamic mapping fields fall back to the sequential path.
    /// Each outcome is paired with the flush generation in `wal_batch.flushes` that will report
    /// its WAL error and replication ack.
    pub(crate) fn bulk_index_documents(
        &self,
        target: &Arc<BulkIndexTarget>,
        inputs: &[BulkIndexInput<'_>],
        mut wal_batch: Option<&mut WriteBatch>,
    ) -> Vec<(BulkIndexOutcome, usize)> {
        // Each worker needs enough documents to amortize the hand-off, and concurrent bulk
        // requests already saturate the shard's DWPT slots: fanning every small request out to
        // all cores only oversubscribes threads that then queue on DWPT checkout.
        const MIN_DOCS_PER_WORKER: usize = 128;
        struct InFlight;
        impl Drop for InFlight {
            fn drop(&mut self) {
                BULK_REQUESTS_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            }
        }
        if inputs.is_empty() {
            return Vec::new();
        }
        if !self.data_stream_is_current(target) {
            let fallback = (0..inputs.len())
                .map(|_| BulkIndexOutcome::NeedsSequential)
                .collect();
            return self.resolve_bulk_outcomes(target, inputs, fallback, wal_batch);
        }
        let batch_started = Instant::now();
        if let Some(batch) = wal_batch.as_deref_mut()
            && let Err(err) =
                self.begin_primary_write(batch, &target.shard, &WriteOptions::default())
        {
            return inputs
                .iter()
                .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                .collect();
        }
        let in_flight = BULK_REQUESTS_IN_FLIGHT.fetch_add(1, Ordering::AcqRel) + 1;
        let _in_flight = InFlight;
        let cores = quorix_query::parallel::available_cores().clamp(2, 8);
        let workers = (cores / in_flight)
            .min(inputs.len() / MIN_DOCS_PER_WORKER)
            .max(1);
        let mut outcomes: Vec<BulkIndexOutcome> = if workers <= 1 {
            let _write = target.shard.pool.begin_write();
            run_bulk_worker(target, inputs, true)
        } else {
            self.run_bulk_chunks(target, inputs, workers)
        };
        self.commit_bulk_outcomes(target, inputs, batch_started, &mut outcomes);
        self.resolve_bulk_outcomes(target, inputs, outcomes, wal_batch)
    }

    /// Splits `inputs` into `workers` contiguous chunks and runs them concurrently: all chunks
    /// but the last go to the `write` pool, the calling thread processes the last one itself, and
    /// a chunk the pool rejects (queue full) also runs on the calling thread. Outcomes are
    /// concatenated in chunk order, so they stay aligned with `inputs`; a panicking chunk fails
    /// only its own items.
    fn run_bulk_chunks(
        &self,
        target: &Arc<BulkIndexTarget>,
        inputs: &[BulkIndexInput<'_>],
        workers: usize,
    ) -> Vec<BulkIndexOutcome> {
        enum Part {
            Pooled(quorix_common::TaskHandle<Vec<BulkIndexOutcome>>, usize),
            Ready(Vec<BulkIndexOutcome>),
        }
        let pool = self.pools.pool(PoolKind::Write);
        let workers = workers.min(pool.config().threads + 1).max(1);
        let chunk_size = inputs.len().div_ceil(workers);
        let chunks: Vec<&[BulkIndexInput<'_>]> = inputs.chunks(chunk_size).collect();
        let last = chunks.len() - 1;
        let mut parts: Vec<Option<Part>> = Vec::with_capacity(chunks.len());
        for chunk in &chunks[..last] {
            let owned: Vec<BulkIndexInput<'static>> =
                chunk.iter().map(BulkIndexInput::to_static).collect();
            let worker_target = Arc::clone(target);
            parts.push(
                pool.try_execute(move || run_bulk_worker(&worker_target, &owned, false))
                    .ok()
                    .map(|handle| Part::Pooled(handle, chunk.len())),
            );
        }
        parts.push(None);
        // Rejected chunks and the last chunk run here while the pool works on the others.
        for (part, chunk) in parts.iter_mut().zip(&chunks) {
            if part.is_none() {
                *part = Some(Part::Ready(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_bulk_worker(target, chunk, false)
                    }))
                    .unwrap_or_else(|_| {
                        (0..chunk.len())
                            .map(|_| {
                                BulkIndexOutcome::Failed(internal("bulk indexing worker panicked"))
                            })
                            .collect()
                    }),
                ));
            }
        }
        let mut merged = Vec::with_capacity(inputs.len());
        for part in parts.into_iter().flatten() {
            match part {
                Part::Ready(done) => merged.extend(done),
                Part::Pooled(handle, len) => match handle.wait() {
                    Ok(done) => merged.extend(done),
                    Err(_) => {
                        for _ in 0..len {
                            merged.push(BulkIndexOutcome::Failed(internal(
                                "bulk indexing worker panicked",
                            )));
                        }
                    }
                },
            }
        }
        merged
    }

    // ----- writes ---------------------------------------------------------------------------

    fn resolve_write_target(
        &self,
        name: &str,
        effective_create_only: bool,
    ) -> QuorixResult<WriteTarget> {
        let state = self.store.current_state();
        if let Some(ds) = state.data_stream(name) {
            if !effective_create_only {
                return Err(QuorixError::IllegalArgument {
                    reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
                });
            }
            let backing_index = ds
                .current_write_index()
                .ok_or_else(|| internal("data stream has no backing indices"))?
                .to_owned();
            return Ok(WriteTarget::DataStream {
                data_stream: ds.name.clone(),
                timestamp_field: ds.timestamp_field.clone(),
                backing_index,
                expected_generation: ds.generation,
            });
        }
        if let Some(target) = self.resolve_write_alias_target(name)? {
            return Ok(WriteTarget::Index { name: target });
        }
        if self.exists_index(name) {
            return Ok(WriteTarget::Index {
                name: name.to_owned(),
            });
        }
        if let Some(tpl) = resolve_template(&state, name)
            && tpl.data_stream.is_some()
        {
            self.check_auto_create_in_state(&state, name)?;
            if !effective_create_only {
                return Err(QuorixError::IllegalArgument {
                    reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
                });
            }
            match self.create_data_stream(name) {
                Ok(_) | Err(QuorixError::ResourceAlreadyExists { .. }) => {}
                Err(err) => return Err(err),
            }
            let next_state = self.store.current_state();
            if let Some(ds) = next_state.data_stream(name) {
                let backing_index = ds
                    .current_write_index()
                    .ok_or_else(|| internal("data stream has no backing indices"))?
                    .to_owned();
                return Ok(WriteTarget::DataStream {
                    data_stream: ds.name.clone(),
                    timestamp_field: ds.timestamp_field.clone(),
                    backing_index,
                    expected_generation: ds.generation,
                });
            }
        }
        let shard = self.ensure_index(name)?;
        Ok(WriteTarget::Index {
            name: shard.name.clone(),
        })
    }

    /// Indexes (or creates) a document from raw JSON, auto-creating the index or data stream on
    /// first write. Automatically retries on [`QuorixError::StaleWriteIndex`] during concurrent
    /// data stream rollover.
    pub fn index_doc(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.index_doc_here(index, id, source, opts);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id,
                source: Some(source),
                opts,
            },
        )
    }

    /// [`Self::index_doc`] that never hands the write to another node: a node that is not the
    /// primary refuses it with a replication fault. Used by the node that received a write
    /// from another node, so a write cannot travel in a circle.
    pub fn index_doc_here(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let mut batch = WriteBatch::default();
        let result = self.index_doc_into(index, id, source, opts, &mut batch, false);
        self.finish_single_write(batch, result, opts.refresh.refreshes())
    }

    /// [`Self::index_doc_here`] verifying that this node holds physical shard unit `key`.
    pub fn index_unit_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.index_doc_here(name, id, source, opts)
    }

    /// [`Self::index_doc`] that leaves the WAL record and the operation for the other copies in
    /// `batch`; the caller writes the batch with [`Self::flush_wal_batch`] before it reports the
    /// document as written.
    pub(crate) fn index_doc_with_wal_batch(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
        batch: &mut WriteBatch,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.index_doc_into(index, id, source, opts, batch, true);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id,
                source: Some(source),
                opts,
            },
        )
    }

    fn index_doc_into(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
        batch: &mut WriteBatch,
        defer_wal: bool,
    ) -> QuorixResult<WriteOutcome> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        let effective_create_only = opts.create_only || id.is_none();
        match self.pipelines_before_creation(index, id, source, opts)? {
            Some(reroute::Rerouted::Dropped(outcome)) => return Ok(*outcome),
            Some(reroute::Rerouted::To {
                index,
                id,
                source,
                opts,
            }) => {
                return self.index_doc_into(
                    &index,
                    id.as_deref(),
                    &source,
                    &opts,
                    batch,
                    defer_wal,
                );
            }
            None => {}
        }
        for attempt in 0..=MAX_STALE_WRITE_INDEX_RETRIES {
            let target = self.resolve_write_target(index, effective_create_only)?;
            let target_name = match &target {
                WriteTarget::Index { name } => name.clone(),
                WriteTarget::DataStream { backing_index, .. } => backing_index.clone(),
            };
            let canonical = {
                let shard = match self.shard_to_write(&target_name) {
                    Ok(s) => s,
                    Err(_) if attempt < MAX_STALE_WRITE_INDEX_RETRIES => continue,
                    Err(e) => return Err(e),
                };
                let mut state = Self::lock(&shard);
                canonical_source(&mut state.arena, source)?
            };
            match self.execute_write_target(&target, id, None, &canonical, opts, batch, defer_wal) {
                Err(err) if err.is_retryable() && attempt < MAX_STALE_WRITE_INDEX_RETRIES => {
                    continue;
                }
                res => return res,
            }
        }
        Err(internal("exceeded max StaleWriteIndex retries"))
    }

    /// Indexes a document whose `canonical` bytes were already deduplicated (`_bulk` fast path).
    /// Automatically retries on [`QuorixError::StaleWriteIndex`] during concurrent data stream
    /// rollover.
    pub fn index_doc_canonical_by_name(
        &self,
        index: &str,
        id: Option<&str>,
        canonical: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        self.index_doc_canonical_by_name_with_wal_batch(index, id, canonical, opts, None)
    }

    /// [`Self::index_doc_canonical_by_name`] for a `_bulk` item: with a `batch` the WAL record is
    /// queued for the group commit and the operation is collected for replication. Without one
    /// the write is complete, WAL and replication included, when the call returns.
    pub(crate) fn index_doc_canonical_by_name_with_wal_batch(
        &self,
        index: &str,
        id: Option<&str>,
        canonical: &[u8],
        opts: &WriteOptions,
        wal_batch: Option<&mut WriteBatch>,
    ) -> QuorixResult<WriteOutcome> {
        self.index_doc_canonical_with_auto_id(index, id, None, canonical, opts, wal_batch)
    }

    fn index_doc_canonical_with_auto_id(
        &self,
        index: &str,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        canonical: &[u8],
        opts: &WriteOptions,
        wal_batch: Option<&mut WriteBatch>,
    ) -> QuorixResult<WriteOutcome> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        let mut local = WriteBatch::default();
        let defer_wal = wal_batch.is_some();
        let batch = wal_batch.unwrap_or(&mut local);
        let effective_create_only = opts.create_only || id.is_none();
        let mut result = Err(internal("exceeded max StaleWriteIndex retries"));
        for attempt in 0..=MAX_STALE_WRITE_INDEX_RETRIES {
            let target = match self.resolve_write_target(index, effective_create_only) {
                Ok(target) => target,
                Err(err) => {
                    result = Err(err);
                    break;
                }
            };
            match self.execute_write_target(&target, id, auto_id, canonical, opts, batch, defer_wal)
            {
                Err(err) if err.is_retryable() && attempt < MAX_STALE_WRITE_INDEX_RETRIES => {
                    continue;
                }
                res => {
                    result = res;
                    break;
                }
            }
        }
        if defer_wal {
            result
        } else {
            self.finish_single_write(local, result, opts.refresh.refreshes())
        }
    }

    /// Group-commits the WAL records that a `_bulk` request queued (one call per shard unit) and
    /// then replicates every unit, including units whose WAL append failed. Because a bulk writes
    /// into memory before the WAL append, the primary keeps those documents and must send them to
    /// replicas so all copies stay equal without sequence gaps; [`FlushOutcome::wal_errors`] only
    /// turns that unit's items into errors while sibling units answer normally.
    pub(crate) fn flush_wal_batch(&self, mut batch: WriteBatch) -> QuorixResult<FlushOutcome> {
        let wal = std::mem::take(&mut batch.wal);
        let mut wal_errors = BTreeMap::new();
        if let Some(p) = &self.persistence
            && !wal.is_empty()
        {
            if wal.len() == 1 {
                let (key, (index, primary_term, mut records)) =
                    wal.into_iter().next().expect("single wal entry");
                if !records.is_empty() {
                    let async_durability = self
                        .indices
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&index)
                        .and_then(|units| units.iter().find(|s| s.key.shard == key.shard))
                        .is_some_and(|shard| shard.translog_async.load(Ordering::Relaxed));
                    records.sort_unstable_by_key(|entry| entry.seq_no);
                    let appended = if async_durability {
                        p.on_wal_records_batch_async(&index, key, primary_term, records)
                    } else {
                        p.on_wal_records_batch(&index, key, primary_term, records)
                    };
                    if let Err(err) = appended {
                        wal_errors.insert(key, err);
                    }
                }
            } else {
                let mut durable = Vec::with_capacity(wal.len());
                let mut async_batches = Vec::new();
                // Read translog durability flags under one short lock; never hold `indices` during I/O.
                {
                    let indices = self.indices.read().unwrap_or_else(|e| e.into_inner());
                    for (key, (index, primary_term, records)) in wal {
                        if records.is_empty() {
                            continue;
                        }
                        let async_durability = indices
                            .get(&index)
                            .and_then(|units| units.iter().find(|s| s.key.shard == key.shard))
                            .is_some_and(|shard| shard.translog_async.load(Ordering::Relaxed));
                        let target = ShardWalBatch {
                            index,
                            key,
                            primary_term,
                            records,
                        };
                        if async_durability {
                            async_batches.push(target);
                        } else {
                            durable.push(target);
                        }
                    }
                }
                for mut b in async_batches {
                    b.records.sort_unstable_by_key(|entry| entry.seq_no);
                    if let Err(err) =
                        p.on_wal_records_batch_async(&b.index, b.key, b.primary_term, b.records)
                    {
                        wal_errors.insert(b.key, err);
                    }
                }
                for b in &mut durable {
                    b.records.sort_unstable_by_key(|entry| entry.seq_no);
                }
                if durable.len() == 1 {
                    let b = durable.pop().expect("single durable batch");
                    if let Err(err) =
                        p.on_wal_records_batch(&b.index, b.key, b.primary_term, b.records)
                    {
                        wal_errors.insert(b.key, err);
                    }
                } else if durable.len() > 1 {
                    wal_errors.extend(p.on_wal_records_batches(durable));
                }
            }
        }
        let acks = self.replicate_batch_excluding(batch, &wal_errors);
        Ok(FlushOutcome { acks, wal_errors })
    }

    /// Returns the backing metadata store (used by ingest & admin handlers).
    #[must_use]
    pub(crate) const fn store(&self) -> &Arc<EngineMetadataStore> {
        &self.store
    }

    fn route_write_unit(
        &self,
        name: &str,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        routing: Option<&str>,
        ensure: bool,
    ) -> QuorixResult<(Arc<IndexShard>, Option<quorix_index::id_index::FlakeId>)> {
        let units = if ensure {
            match self.shard_units(name) {
                Ok(units) => units,
                Err(QuorixError::IndexNotFound { .. } | QuorixError::NoLocalCopy { .. }) => {
                    let first = self.ensure_index(name)?;
                    self.shard_units(&first.name)?
                }
                Err(err) => return Err(err),
            }
        } else {
            self.shard_units_to_write(name)?
        };
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        let meta = Self::lock(first).metadata.clone();
        let unit_count = self.unit_count_for(&meta);
        if unit_count <= 1 {
            let shard = units
                .into_iter()
                .find(|s| s.key.shard == 0)
                .ok_or_else(|| Self::no_local_shard_error(&meta.name, 0))?;
            return Ok((shard, auto_id));
        }
        let (unit, chosen_auto) = match id {
            Some(doc_id) => (Self::unit_of(&meta, unit_count, doc_id, routing), None),
            None => {
                let flake = auto_id.unwrap_or_else(|| first.pool.next_auto_id());
                let id_str = flake.to_base64_url_string();
                (
                    Self::unit_of(&meta, unit_count, &id_str, routing),
                    Some(flake),
                )
            }
        };
        let shard = units
            .into_iter()
            .find(|s| s.key.shard == unit)
            .ok_or_else(|| Self::no_local_shard_error(&meta.name, unit))?;
        Ok((shard, chosen_auto))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_write_target(
        &self,
        target: &WriteTarget,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        canonical: &[u8],
        opts: &WriteOptions,
        batch: &mut WriteBatch,
        defer_wal: bool,
    ) -> QuorixResult<WriteOutcome> {
        let concurrency = opts.concurrency()?;
        let state_snapshot = self.store.current_state();
        match target {
            WriteTarget::Index { name } => {
                let (default_pipeline, final_pipeline) = {
                    let shard = self.shard_to_write(name)?;
                    let guard = Self::lock(&shard);
                    self.check_write_allowed_for_opts(&guard.metadata, opts.allow_resize_copy)?;
                    (
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.default_pipeline")
                            .cloned(),
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.final_pipeline")
                            .cloned(),
                    )
                };
                let (initial, final_p) = if opts.pipeline_done {
                    (None, None)
                } else {
                    (
                        match opts.pipeline.as_deref() {
                            Some("_none") => None,
                            Some(p) => Some(p),
                            None => default_pipeline.as_deref().filter(|p| *p != "_none"),
                        },
                        final_pipeline.as_deref().filter(|p| *p != "_none"),
                    )
                };

                let target_has_semantic = !opts.pipeline_done
                    && crate::semantic::index_has_semantic_fields(&state_snapshot, name);
                let (eff_index, eff_id, eff_bytes, patched_opts): (
                    String,
                    Option<String>,
                    Vec<u8>,
                    Option<WriteOptions>,
                ) = if initial.is_some() || final_p.is_some() || target_has_semantic {
                    let mut ingest_doc = crate::ingest::IngestDoc::from_json_source(
                        name.clone(),
                        id.map(str::to_owned),
                        opts.routing.clone(),
                        canonical,
                    )?;
                    ingest_doc.seed_write_options(opts);
                    let neural = self.neural_provider();
                    let dropped = if initial.is_some() || final_p.is_some() {
                        crate::ml_handler::with_optional_ml_caller_security(
                            opts.user.as_ref(),
                            || {
                                crate::ingest::PipelineExecutor::execute_chain_with_neural(
                                    &state_snapshot,
                                    initial,
                                    final_p,
                                    &mut ingest_doc,
                                    neural.as_deref(),
                                )
                            },
                        )?
                    } else {
                        false
                    };
                    if dropped {
                        return Ok(WriteOutcome {
                            index: ingest_doc.index,
                            shard: 0,
                            id: ingest_doc.id.unwrap_or_default(),
                            version: 0,
                            result: WriteResult::Noop,
                            seq_no: -1,
                            primary_term: 0,
                            forced_refresh: false,
                            shards: ShardAck::single(),
                        });
                    }
                    if !opts.pipeline_done
                        && let Some(resolved_target) =
                            crate::semantic::resolve_semantic_target_index(
                                &state_snapshot,
                                &ingest_doc.index,
                            )
                        && let Some(meta) = state_snapshot.index_by_name(resolved_target)
                        && quorix_index::mapping_has_semantic_fields(&meta.mapping)
                    {
                        let mut docs = [ingest_doc];
                        let mut errs = [None];
                        crate::ml_handler::with_optional_ml_caller_security(
                            opts.user.as_ref(),
                            || {
                                crate::semantic::apply_semantic_fields_batch(
                                    &meta.mapping,
                                    self.ml_state(),
                                    &mut docs,
                                    &mut errs,
                                    neural.as_deref(),
                                );
                            },
                        );
                        if let Some(err) = errs[0].take() {
                            return Err(err);
                        }
                        ingest_doc = docs.into_iter().next().expect("single semantic doc");
                    }
                    let new_bytes = ingest_doc.source_to_json_bytes();
                    let patched = ingest_doc.write_options(opts);
                    (ingest_doc.index, ingest_doc.id, new_bytes, patched)
                } else {
                    (name.clone(), id.map(str::to_owned), Vec::new(), None)
                };
                let opts = patched_opts.as_ref().unwrap_or(opts);
                let concurrency = if patched_opts.is_some() {
                    opts.concurrency()?
                } else {
                    concurrency
                };
                let (target_shard, chosen_auto) = if eff_index != *name {
                    if let Some(user) = &opts.user {
                        crate::access::check_bulk_item(
                            self,
                            user,
                            &eff_index,
                            crate::sax::BulkOp::Index,
                        )?;
                    }
                    self.route_write_unit(
                        &eff_index,
                        eff_id.as_deref(),
                        auto_id,
                        opts.routing.as_deref(),
                        true,
                    )?
                } else {
                    self.route_write_unit(
                        name,
                        eff_id.as_deref(),
                        auto_id,
                        opts.routing.as_deref(),
                        false,
                    )?
                };
                let write_bytes = if eff_bytes.is_empty() {
                    canonical
                } else {
                    eff_bytes.as_slice()
                };
                if let Err(err) = self.begin_primary_write(batch, &target_shard, opts) {
                    // The pipeline sent the document to an index that another node leads; the
                    // pipeline is not run again there.
                    if eff_index != *name
                        && crate::remote_write::not_executed(&err)
                        && let Some(writer) = self.remote_writer.get()
                    {
                        let remote_opts = WriteOptions {
                            pipeline: Some("_none".to_owned()),
                            ..opts.clone()
                        };
                        return writer.write(&crate::remote_write::RemoteWrite {
                            index: &eff_index,
                            id: eff_id.as_deref(),
                            source: Some(write_bytes),
                            opts: &remote_opts,
                        });
                    }
                    return Err(err);
                }
                let (guard, outcome) = self.write_releasing_for_mapping(
                    &target_shard,
                    true,
                    opts.allow_resize_copy,
                    eff_id.as_deref(),
                    chosen_auto,
                    opts.generated_id && eff_index == *name,
                    write_bytes,
                    opts.routing.as_deref(),
                    opts.create_only,
                    concurrency,
                    !defer_wal,
                )?;
                if outcome.result != WriteResult::Noop {
                    batch
                        .touched
                        .insert((target_shard.name.clone(), target_shard.key.shard));
                }
                self.record_index_op(
                    batch,
                    &target_shard,
                    &outcome,
                    write_bytes,
                    opts.routing.as_deref(),
                    defer_wal,
                );
                let needs_compaction = if opts.refresh.refreshes() {
                    drop(guard);
                    let (_, needs) = self.finish_write(&target_shard, opts.refresh)?;
                    needs
                } else {
                    drop(guard);
                    false
                };
                if needs_compaction {
                    self.maybe_spawn_background_compaction(&target_shard);
                }
                Ok(WriteOutcome {
                    forced_refresh: opts.refresh == RefreshPolicy::Immediate,
                    ..outcome
                })
            }
            WriteTarget::DataStream {
                data_stream,
                timestamp_field,
                backing_index,
                expected_generation,
            } => {
                let current_state = self.store.current_state();
                let Some(ds) = current_state.data_stream(data_stream) else {
                    return Err(QuorixError::ResourceNotFound {
                        resource_type: "data_stream".to_owned(),
                        resource_id: data_stream.clone(),
                        reason: format!("no such data stream [{data_stream}]"),
                    });
                };
                if ds.generation != *expected_generation {
                    return Err(QuorixError::StaleWriteIndex {
                        data_stream: data_stream.clone(),
                        expected_generation: *expected_generation,
                        current_generation: ds.generation,
                        current_write_index: ds
                            .current_write_index()
                            .unwrap_or_default()
                            .to_owned(),
                    });
                }
                let shard = self.shard_to_write(backing_index)?;
                let (default_pipeline, final_pipeline) = {
                    let guard = Self::lock(&shard);
                    (
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.default_pipeline")
                            .cloned(),
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.final_pipeline")
                            .cloned(),
                    )
                };
                let (initial, final_p) = if opts.pipeline_done {
                    (None, None)
                } else {
                    (
                        match opts.pipeline.as_deref() {
                            Some("_none") => None,
                            Some(p) => Some(p),
                            None => default_pipeline.as_deref().filter(|p| *p != "_none"),
                        },
                        final_pipeline.as_deref().filter(|p| *p != "_none"),
                    )
                };
                let target_has_semantic = !opts.pipeline_done
                    && crate::semantic::index_has_semantic_fields(&current_state, backing_index);
                let (eff_id, eff_bytes): (Option<String>, Vec<u8>) =
                    if initial.is_some() || final_p.is_some() || target_has_semantic {
                        let mut ingest_doc = crate::ingest::IngestDoc::from_json_source(
                            backing_index.clone(),
                            id.map(str::to_owned),
                            opts.routing.clone(),
                            canonical,
                        )?;
                        let neural = self.neural_provider();
                        let dropped = if initial.is_some() || final_p.is_some() {
                            crate::ml_handler::with_optional_ml_caller_security(
                                opts.user.as_ref(),
                                || {
                                    crate::ingest::PipelineExecutor::execute_chain_with_neural(
                                        &current_state,
                                        initial,
                                        final_p,
                                        &mut ingest_doc,
                                        neural.as_deref(),
                                    )
                                },
                            )?
                        } else {
                            false
                        };
                        if dropped {
                            return Ok(WriteOutcome {
                                index: backing_index.clone(),
                                shard: 0,
                                id: ingest_doc.id.unwrap_or_default(),
                                version: 0,
                                result: WriteResult::Noop,
                                seq_no: -1,
                                primary_term: 0,
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            });
                        }
                        if target_has_semantic
                            && let Some(meta) = current_state.index_by_name(backing_index)
                            && quorix_index::mapping_has_semantic_fields(&meta.mapping)
                        {
                            let mut docs = [ingest_doc];
                            let mut errs = [None];
                            crate::ml_handler::with_optional_ml_caller_security(
                                opts.user.as_ref(),
                                || {
                                    crate::semantic::apply_semantic_fields_batch(
                                        &meta.mapping,
                                        self.ml_state(),
                                        &mut docs,
                                        &mut errs,
                                        neural.as_deref(),
                                    );
                                },
                            );
                            if let Some(err) = errs[0].take() {
                                return Err(err);
                            }
                            ingest_doc = docs.into_iter().next().expect("single semantic doc");
                        }
                        let new_bytes = ingest_doc.source_to_json_bytes();
                        (ingest_doc.id, new_bytes)
                    } else {
                        (id.map(str::to_owned), Vec::new())
                    };
                let write_bytes = if eff_bytes.is_empty() {
                    canonical
                } else {
                    eff_bytes.as_slice()
                };
                // Validate mandatory timestamp field after ingest pipelines (e.g. `date` processor) run.
                validate_data_stream_timestamp(write_bytes, timestamp_field, data_stream)?;
                let (target_shard, chosen_auto) = self.route_write_unit(
                    backing_index,
                    eff_id.as_deref(),
                    auto_id,
                    opts.routing.as_deref(),
                    false,
                )?;
                self.begin_primary_write(batch, &target_shard, opts)?;
                let (guard, outcome) = self.write_releasing_for_mapping(
                    &target_shard,
                    false,
                    false,
                    eff_id.as_deref(),
                    chosen_auto,
                    opts.generated_id,
                    write_bytes,
                    opts.routing.as_deref(),
                    true,
                    concurrency,
                    !defer_wal,
                )?;
                if outcome.result != WriteResult::Noop {
                    batch
                        .touched
                        .insert((target_shard.name.clone(), target_shard.key.shard));
                }
                self.record_index_op(
                    batch,
                    &target_shard,
                    &outcome,
                    write_bytes,
                    opts.routing.as_deref(),
                    defer_wal,
                );
                let needs_compaction = if opts.refresh.refreshes() {
                    drop(guard);
                    let (_, needs) = self.finish_write(&target_shard, opts.refresh)?;
                    needs
                } else {
                    drop(guard);
                    false
                };
                if needs_compaction {
                    self.maybe_spawn_background_compaction(&target_shard);
                }
                Ok(WriteOutcome {
                    forced_refresh: opts.refresh == RefreshPolicy::Immediate,
                    ..outcome
                })
            }
        }
    }

    /// Refreshes `shard` under `refresh_lock` when requested by `refresh`. Callers must NOT hold
    /// `shard.state` so `refresh_lock -> shard.state` ordering is preserved.
    fn finish_write(
        &self,
        shard: &IndexShard,
        refresh: RefreshPolicy,
    ) -> QuorixResult<(bool, bool)> {
        if refresh.refreshes() {
            let refresh_guard = shard.lock_refresh();
            let mut state = Self::lock(shard);
            Self::refresh_locked(
                shard,
                &refresh_guard,
                &mut state,
                self.persistence.as_deref(),
            )?;
            let needs_compaction = Self::background_merge_wanted(&state);
            // `wait_for` makes the write visible but does not force a refresh.
            return Ok((refresh == RefreshPolicy::Immediate, needs_compaction));
        }
        Ok((false, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_locked(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: Option<&str>,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<WriteOutcome> {
        self.write_locked_inner(
            shard,
            state,
            id,
            canonical,
            routing,
            create_only,
            concurrency,
            WriteMode::Primary { persist_wal: true },
        )
    }

    /// Runs [`Self::write_locked_step`] and commits discovered mappings while the caller keeps
    /// the shard lock. For paths that cannot release the lock between steps.
    #[allow(clippy::too_many_arguments)]
    fn write_locked_inner(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: Option<&str>,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
        mode: WriteMode,
    ) -> QuorixResult<WriteOutcome> {
        for _ in 0..MAPPING_RETRIES {
            match self
                .write_locked_step(
                    shard,
                    state,
                    id,
                    None,
                    false,
                    canonical,
                    routing,
                    create_only,
                    concurrency,
                    mode,
                )
                .inspect_err(|err| note_index_failure(shard, err))?
            {
                WriteStep::Done(outcome) => return Ok(outcome),
                WriteStep::Mapping(group) => {
                    self.commit_discovered_mapping(shard, group)?;
                    self.sync_metadata(shard, state)?;
                }
            }
        }
        Err(internal("the mapping of a document did not settle"))
    }

    /// Writes one document under the shard lock. A dynamic mapping change is committed with
    /// the lock released: the follower of the cluster state needs that lock, and the change may
    /// take a round trip through the cluster. Returns the guard of the shard with the outcome.
    #[allow(clippy::too_many_arguments)]
    fn write_releasing_for_mapping<'a>(
        &self,
        shard: &'a IndexShard,
        check_blocks: bool,
        allow_resize_copy: bool,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        generated_id: bool,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
        persist_wal: bool,
    ) -> QuorixResult<(MutexGuard<'a, ShardState>, WriteOutcome)> {
        for _ in 0..MAPPING_RETRIES {
            let mut guard = Self::lock(shard);
            if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
                && !Arc::ptr_eq(&guard.metadata, latest)
            {
                self.sync_metadata(shard, &mut guard)?;
            }
            if check_blocks {
                self.check_write_allowed_for_opts(&guard.metadata, allow_resize_copy)?;
                Self::check_routing_rules(shard, &guard.metadata, id, auto_id, routing)?;
                crate::join_field::check_routing(&guard.metadata.mapping, canonical, routing)?;
            }
            match self
                .write_locked_step(
                    shard,
                    &mut guard,
                    id,
                    auto_id,
                    generated_id,
                    canonical,
                    routing,
                    create_only,
                    concurrency,
                    WriteMode::Primary { persist_wal },
                )
                .inspect_err(|err| note_index_failure(shard, err))?
            {
                WriteStep::Done(outcome) => return Ok((guard, outcome)),
                WriteStep::Mapping(group) => {
                    drop(guard);
                    self.commit_discovered_mapping(shard, group)?;
                    self.apply_cluster_state()?;
                }
            }
        }
        Err(internal("the mapping of a document did not settle"))
    }

    /// Commits the fields a document discovered into the mapping of the index.
    fn commit_discovered_mapping(
        &self,
        shard: &IndexShard,
        group: DocMappingGroup,
    ) -> QuorixResult<()> {
        let delta = PutMappingDelta::new(shard.uuid, vec![group]);
        let outcome = self
            .store
            .apply_delta_sync(ClusterStateDelta::PutMappingDelta(delta))?;
        if let Some(rej) = outcome.rejected_groups.first() {
            return Err(mapping_rejection_error(&shard.name, &rej.reason));
        }
        Ok(())
    }

    /// The rules of the mapping and settings for the routing of a write.
    fn check_routing_rules(
        shard: &IndexShard,
        meta: &IndexMetadata,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        routing: Option<&str>,
    ) -> QuorixResult<()> {
        if !meta.mapping.routing_required
            && !meta
                .settings
                .extra
                .contains_key("index.routing_partition_size")
        {
            return Ok(());
        }
        let auto;
        let doc_id = match id {
            Some(id) => id,
            None => {
                let flake = auto_id.unwrap_or_else(|| shard.pool.next_auto_id());
                auto = DocumentId::auto_generated(flake).to_id_string();
                auto.as_str()
            }
        };
        crate::routing_ops::check_write(meta, doc_id, routing)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_locked_step(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        generated_id: bool,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
        mode: WriteMode,
    ) -> QuorixResult<WriteStep> {
        if matches!(mode, WriteMode::Primary { .. }) && !create_only {
            crate::doc_checks::check_append_only(&state.metadata, "INDEX", id)?;
        }
        if matches!(mode, WriteMode::Primary { .. }) {
            Self::check_routing_rules(shard, &state.metadata, id, auto_id, routing)?;
        }
        let started = std::time::Instant::now();
        // The term is read once per operation.
        let primary_term = match mode {
            WriteMode::Replicated { term, .. } => PrimaryTerm::new(term.max(1)),
            WriteMode::Primary { .. } => PrimaryTerm::new(shard.repl.term()),
        };
        // 1. Dynamic / strict mapping preparation.
        let has_nested = mapping_has_nested_fields(&state.metadata.mapping);
        let (parent_canonical_owned, extracted_nested_children) = if has_nested {
            crate::nested_split::split_nested_document(canonical, &state.metadata.mapping)
        } else {
            (None, Vec::new())
        };
        crate::nested_split::check_nested_limit(
            extracted_nested_children.len(),
            &state.metadata.settings,
        )?;
        let validate_percolator = matches!(mode, WriteMode::Primary { .. });
        let parent_input = parent_canonical_owned.as_deref().unwrap_or(canonical);
        let prepared = MappingEngine::new()
            .with_validate_percolator(validate_percolator)
            .prepare_document_with_scratch_and_settings(
                &shard.name,
                &state.metadata.mapping,
                &state.metadata.settings,
                0,
                parent_input,
                &mut state.scratch,
            )
            .map_err(normalize_mapping_limit_error)
            .map_err(|err| name_document(shard, id, err))?;
        let mut prepared_nested: Vec<(Vec<u8>, u8, String, PreparedDocument<'static>)> =
            Vec::with_capacity(extracted_nested_children.len());
        // Each nested object is read with the fields that the parts before it added.
        let mut discovered = DiscoveredFields::default();
        if !extracted_nested_children.is_empty()
            && let Some(group) = &prepared.discovered_delta
        {
            discovered.add(&shard.name, &state.metadata, group)?;
        }
        for part in extracted_nested_children {
            let wrapped = crate::nested_split::wrap_in_path(
                &part.path,
                part.own.as_deref().unwrap_or(&part.source),
            );
            let child_prep = MappingEngine::new()
                .with_validate_percolator(validate_percolator)
                .prepare_document_with_scratch_and_settings(
                    &shard.name,
                    discovered
                        .mapping
                        .as_ref()
                        .unwrap_or(&state.metadata.mapping),
                    &state.metadata.settings,
                    0,
                    &wrapped,
                    &mut state.scratch,
                )
                .map_err(normalize_mapping_limit_error)
                .map_err(|err| name_document(shard, id, err))?;
            if let Some(group) = &child_prep.discovered_delta {
                discovered.add(&shard.name, &state.metadata, group)?;
            }
            prepared_nested.push((part.source, part.depth, part.path, child_prep.into_owned()));
        }
        if let Some(group) = discovered
            .group
            .or_else(|| prepared.discovered_delta.clone())
        {
            if matches!(mode, WriteMode::Replicated { replica: true, .. }) {
                return Err(replica::mapping_missing_error(&shard.name));
            }
            crate::mapping_limits::check_dynamic(&group.fields, &state.metadata.settings)?;
            return Ok(WriteStep::Mapping(group));
        }

        // 2. Index through the DWPT pool. Unflushed overwrites are recorded in
        //    `LiveVersionMap::superseded` and tombstoned when their buffer flushes, so writing
        //    does not force a refresh (which would also publish uncommitted docs when
        //    `index.refresh_interval` is `-1`). For single-document writes the durable WAL append
        //    happens inside the pool pre-commit hook strictly BEFORE the in-memory live version
        //    map/DWPT mutation, so a failed WAL write never leaves phantom un-persisted data.
        let doc_id = doc_id_for_write(id, auto_id, generated_id, &shard.pool)?;
        let doc_id_string = doc_id.to_id_string();
        let pool = Arc::clone(&shard.pool);
        let join_values =
            crate::join_field::join_values(&state.metadata.mapping, canonical, &doc_id_string)?;
        let mut fields = resolve_dwpt_fields(&shard.registry, &prepared);
        if let Some(join) = &join_values {
            fields.retain(|(_, name, _)| *name != join.field.as_str());
            let mut registry = shard.registry.write().unwrap_or_else(|p| p.into_inner());
            fields.push((
                registry.get_or_assign(&join.field),
                join.field.as_str(),
                DwptFieldValue::Keyword(join.relation.as_str()),
            ));
            for (link, value) in &join.links {
                fields.push((
                    registry.get_or_assign(link),
                    link.as_str(),
                    DwptFieldValue::Keyword(value.as_str()),
                ));
            }
        }
        if let Some(routing) = routing {
            // Kept for every routed document: reads and hits show `_routing` after a refresh.
            let fid = shard
                .registry
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_assign(crate::join_field::ROUTING_FIELD);
            fields.push((
                fid,
                crate::join_field::ROUTING_FIELD,
                DwptFieldValue::Keyword(routing),
            ));
        }
        if has_nested {
            let root_fid = shard
                .registry
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_assign(QUORIX_ROOT_FIELD);
            fields.push((root_fid, QUORIX_ROOT_FIELD, DwptFieldValue::Keyword("1")));
        }
        let path_fid = (!prepared_nested.is_empty()).then(|| {
            shard
                .registry
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_assign(quorix_query::NESTED_PATH_FIELD)
        });
        let nested_field_vecs: Vec<Vec<(FieldId, &str, DwptFieldValue<'_>)>> = prepared_nested
            .iter()
            .map(|(_, _, path, child_prep)| {
                let mut fields = resolve_dwpt_fields(&shard.registry, child_prep);
                if let Some(fid) = path_fid {
                    fields.push((
                        fid,
                        quorix_query::NESTED_PATH_FIELD,
                        DwptFieldValue::Keyword(path.as_str()),
                    ));
                }
                fields
            })
            .collect();
        let nested_slices: Vec<quorix_index::dwpt::NestedChild<'_>> = prepared_nested
            .iter()
            .zip(nested_field_vecs.iter())
            .map(|((raw, depth, _, _), fvec)| (raw.as_slice(), *depth, fvec.as_slice()))
            .collect();
        let stored_buf: Option<Bytes> = {
            let m = shard.mapping_snapshot.load();
            if m.source_includes.is_empty() && m.source_excludes.is_empty() {
                None
            } else {
                let filter = quorix_search::SourceFilter::Filtered {
                    includes: m.source_includes.clone(),
                    excludes: m.source_excludes.clone(),
                };
                crate::core_handler::project(&filter, &Bytes::copy_from_slice(canonical))?
            }
        };
        let stored_source: &[u8] = stored_buf.as_deref().unwrap_or(canonical);
        let doc = DwptDocument {
            id: doc_id,
            op_type: if create_only {
                DocOpType::Create
            } else {
                DocOpType::Index
            },
            concurrency,
            primary_term,
            fields: &fields,
            raw_source: stored_source,
        };
        let _write = pool.begin_write();
        let wal_record = |seq_no: SeqNo, term: PrimaryTerm, version: u64| -> QuorixResult<()> {
            let Some(p) = &self.persistence else {
                return Ok(());
            };
            p.on_wal_record(
                &shard.name,
                shard.key,
                &WalOp {
                    seq_no: u64::try_from(seq_no.as_i64().max(0)).unwrap_or(0),
                    primary_term: term.as_u64(),
                    version,
                    kind: WalOpKind::Index,
                    routing,
                    id: &doc_id_string,
                    source: canonical,
                },
            )
        };
        let outcome = match mode {
            WriteMode::Replicated { stamp, .. } => {
                if nested_slices.is_empty() {
                    pool.apply_replicated_document(&doc, stamp)
                } else {
                    pool.apply_replicated_document_with_nested_children(&doc, &nested_slices, stamp)
                }
            }
            WriteMode::Primary { persist_wal: true } if self.persistence.is_some() => {
                if nested_slices.is_empty() {
                    pool.index_document_with_pre_wal(&doc, wal_record)
                } else {
                    pool.index_document_with_nested_children_and_pre_wal(
                        &doc,
                        &nested_slices,
                        wal_record,
                    )
                }
            }
            WriteMode::Primary { .. } => {
                if nested_slices.is_empty() {
                    pool.index_document(&doc)
                } else {
                    pool.index_document_with_nested_children(&doc, &nested_slices)
                }
            }
        };
        let res = match outcome {
            Ok(res) => res,
            Err(err) => {
                self.record_burned_seq_nos(shard);
                return Err(err);
            }
        };
        if res.stale {
            drop(nested_slices);
            drop(nested_field_vecs);
            drop(prepared_nested);
            drop(fields);
            drop(prepared);
            return Ok(WriteStep::Done(WriteOutcome {
                index: shard.name.clone(),
                shard: shard.key.shard,
                id: res.id,
                version: res.version,
                result: WriteResult::Noop,
                seq_no: res.seq_no.as_i64(),
                primary_term: res.primary_term.as_u64(),
                forced_refresh: false,
                shards: ShardAck::single(),
            }));
        }
        drop(nested_slices);
        drop(nested_field_vecs);
        drop(prepared_nested);
        drop(fields);
        drop(prepared);

        if res.auto_flushed_bytes > 0 {
            let vmap = shard.pool.live_version_map();
            prune_pending_and_shrink(state, &vmap);
            if vmap.get(&res.id).is_some_and(|entry| {
                !entry.deleted
                    && entry.segment_ulid.is_none()
                    && entry.seq_no.as_i64() == res.seq_no.as_i64()
            }) {
                state.pending.insert(
                    res.id.clone(),
                    PendingDoc {
                        seq_no: res.seq_no.as_i64(),
                        source: stored_buf.unwrap_or_else(|| Bytes::copy_from_slice(canonical)),
                        routing: routing.map(str::to_owned),
                    },
                );
            }
        } else {
            state.pending.insert(
                res.id.clone(),
                PendingDoc {
                    seq_no: res.seq_no.as_i64(),
                    source: stored_buf.unwrap_or_else(|| Bytes::copy_from_slice(canonical)),
                    routing: routing.map(str::to_owned),
                },
            );
        }
        shard.has_unrefreshed_writes.store(true, Ordering::Release);
        shard.index_total.fetch_add(1, Ordering::Relaxed);
        shard
            .stats
            .on_index(started.elapsed(), canonical.len() as u64);
        Ok(WriteStep::Done(WriteOutcome {
            index: shard.name.clone(),
            shard: shard.key.shard,
            id: res.id,
            version: res.version,
            result: match res.result {
                IndexResultKind::Created => WriteResult::Created,
                IndexResultKind::Updated => WriteResult::Updated,
            },
            seq_no: res.seq_no.as_i64(),
            primary_term: res.primary_term.as_u64(),
            forced_refresh: false,
            shards: ShardAck::single(),
        }))
    }

    /// Deletes a document.
    pub fn delete_doc(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.delete_doc_here(index, id, opts);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id: Some(id),
                source: None,
                opts,
            },
        )
    }

    /// [`Self::delete_doc`] that never hands the write to another node (see
    /// [`Self::index_doc_here`]).
    pub fn delete_doc_here(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        self.delete_doc_with_wal_batch(index, id, opts, None)
    }

    /// [`Self::delete_doc_here`] verifying that this node holds physical shard unit `key`.
    pub fn delete_unit_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.delete_doc_here(name, id, opts)
    }

    /// [`Self::delete_doc`] for a `_bulk` item: with a `batch` the WAL record is queued for the
    /// group commit and the operation is collected for replication.
    pub(crate) fn delete_doc_with_wal_batch(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
        wal_batch: Option<&mut WriteBatch>,
    ) -> QuorixResult<WriteOutcome> {
        let mut local = WriteBatch::default();
        let defer_wal = wal_batch.is_some();
        let batch = wal_batch.unwrap_or(&mut local);
        let result = self.delete_doc_into(index, id, opts, batch, defer_wal);
        if defer_wal {
            result
        } else {
            self.finish_single_write(local, result, opts.refresh.refreshes())
        }
    }

    /// [`Self::delete_doc`] that leaves the WAL record in `batch` (see
    /// [`Self::index_doc_with_wal_batch`]).
    pub(crate) fn delete_doc_in_batch(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
        batch: &mut WriteBatch,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.delete_doc_into(index, id, opts, batch, true);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id: Some(id),
                source: None,
                opts,
            },
        )
    }

    fn delete_doc_into(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
        batch: &mut WriteBatch,
        defer_wal: bool,
    ) -> QuorixResult<WriteOutcome> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        if self.store.current_state().data_stream(index).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
            });
        }
        let target = self.resolve_write_alias_target(index)?;
        let shard = self.shard_for_doc_to_write(
            target.as_deref().unwrap_or(index),
            id,
            opts.routing.as_deref(),
        )?;
        let concurrency = opts.concurrency()?;
        self.begin_primary_write(batch, &shard, opts)?;
        let mut state = Self::lock(&shard);
        self.check_write_allowed(&state.metadata)?;
        crate::routing_ops::check_read(&state.metadata, id, opts.routing.as_deref())?;
        crate::doc_checks::check_append_only(&state.metadata, "DELETE", Some(id))?;
        if self.unit_count_for(&state.metadata) <= 1
            && state.metadata.settings.number_of_shards > 1
            && let Some(doc) = Self::read_locked(
                &shard,
                &mut state,
                id,
                true,
                &SecurityContext::unrestricted(),
            )?
            && crate::doc_checks::misrouted(
                &state.metadata,
                id,
                doc.routing.as_deref(),
                opts.routing.as_deref(),
            )
        {
            // The delete reaches a shard that does not hold the document.
            return Ok(WriteOutcome {
                index: shard.name.clone(),
                shard: shard.key.shard,
                id: id.to_owned(),
                version: 1,
                result: WriteResult::NotFound,
                seq_no: 0,
                primary_term: shard.repl.term(),
                forced_refresh: false,
                shards: ShardAck::single(),
            });
        }
        let (outcome, sequenced) =
            self.delete_locked_inner(&shard, &mut state, id, concurrency, !defer_wal)?;
        if sequenced {
            batch.touched.insert((shard.name.clone(), shard.key.shard));
            self.record_delete_op(batch, &shard, &outcome, defer_wal);
        }
        drop(state);
        let (refreshed, needs_compaction) = self.finish_write(&shard, opts.refresh)?;
        if needs_compaction {
            self.maybe_spawn_background_compaction(&shard);
        }
        Ok(WriteOutcome {
            forced_refresh: refreshed,
            ..outcome
        })
    }

    fn delete_locked(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: &str,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<(WriteOutcome, bool)> {
        self.delete_locked_inner(shard, state, id, concurrency, true)
    }

    fn delete_locked_inner(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: &str,
        concurrency: ConcurrencyCheck,
        persist_wal: bool,
    ) -> QuorixResult<(WriteOutcome, bool)> {
        let started = std::time::Instant::now();
        let primary_term = PrimaryTerm::new(shard.repl.term());
        let vmap = shard.pool.live_version_map();
        let pool = Arc::clone(&shard.pool);
        let res = match &self.persistence {
            Some(p) if persist_wal => pool.delete_document_with_pre_wal(
                id,
                primary_term,
                concurrency,
                |seq_no, term, version| {
                    p.on_wal_record(
                        &shard.name,
                        shard.key,
                        &WalOp {
                            seq_no: u64::try_from(seq_no.as_i64().max(0)).unwrap_or(0),
                            primary_term: term.as_u64(),
                            version,
                            kind: WalOpKind::Delete,
                            routing: None,
                            id,
                            source: &[],
                        },
                    )
                },
            ),
            _ => pool.delete_document(id, primary_term, concurrency),
        };
        let res = match res {
            Ok(res) => res,
            Err(err) => {
                self.record_burned_seq_nos(shard);
                return Err(err);
            }
        };
        state.pending.remove(id);
        shard.has_unrefreshed_writes.store(true, Ordering::Release);
        shard.delete_total.fetch_add(1, Ordering::Relaxed);
        shard
            .stats
            .on_delete(started.elapsed(), id.len() as u64 + 32);
        let seq_no = if res.seq_no.is_assigned() {
            res.seq_no.as_i64()
        } else {
            vmap.max_seq_no()
                .as_i64()
                .max(SeqNo::NO_OPS_PERFORMED.as_i64())
        };
        Ok((
            WriteOutcome {
                index: shard.name.clone(),
                shard: shard.key.shard,
                id: id.to_owned(),
                version: res.version,
                result: match res.result {
                    DeleteResultKind::Deleted => WriteResult::Deleted,
                    DeleteResultKind::NotFound => WriteResult::NotFound,
                },
                seq_no,
                primary_term: res.primary_term.as_u64(),
                forced_refresh: false,
                shards: ShardAck::single(),
            },
            res.seq_no.is_assigned(),
        ))
    }

    /// Executes a partial / upsert update. Returns the write outcome plus the post-update snapshot.
    pub fn update_doc(
        &self,
        index: &str,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        self.update_doc_with_batch(index, id, request, opts, None)
    }

    /// [`Self::update_doc`] that collects its operation for replication in the `_bulk` request's
    /// `batch`; without one the update is replicated before the call returns.
    pub(crate) fn update_doc_with_batch(
        &self,
        index: &str,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
        shared: Option<&mut WriteBatch>,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        let mut local = WriteBatch::default();
        let own = shared.is_none();
        let batch = shared.unwrap_or(&mut local);
        let result =
            crate::ml_handler::with_optional_ml_caller_security(opts.user.as_ref(), || {
                self.update_doc_into(index, id, request, opts, batch)
            });
        if !own {
            return result;
        }
        let (outcome, snapshot) = match result {
            Ok(done) => done,
            Err(err) => {
                drop(self.replicate_batch(local));
                return Err(err);
            }
        };
        let outcome = self.finish_single_write(local, Ok(outcome), opts.refresh.refreshes())?;
        Ok((outcome, snapshot))
    }

    fn update_doc_into(
        &self,
        index: &str,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
        batch: &mut WriteBatch,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        if self.store.current_state().data_stream(index).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
            });
        }
        let target = self.resolve_write_alias_target(index)?;
        if target.is_none() && !self.exists_index(index) {
            self.ensure_index(index)?;
        }
        let shard = self.shard_for_doc_to_write(
            target.as_deref().unwrap_or(index),
            id,
            opts.routing.as_deref(),
        )?;
        let user_concurrency = opts.concurrency()?;
        let pipes = self.update_pipelines(&shard.name, opts.pipeline.as_deref());
        let pre_has_semantic =
            crate::semantic::index_has_semantic_fields(&self.store.current_state(), &shard.name);
        if pre_has_semantic {
            return self.update_doc_semantic(
                &shard,
                id,
                request,
                opts,
                user_concurrency,
                &pipes,
                batch,
            );
        }
        let had_permit = batch.permits.contains_key(&shard.key);
        self.begin_primary_write(batch, &shard, opts)?;
        let mut guard = Self::lock(&shard);
        if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
            && !Arc::ptr_eq(&guard.metadata, latest)
        {
            self.sync_metadata(&shard, &mut guard)?;
        }
        self.check_write_allowed(&guard.metadata)?;
        crate::routing_ops::check_read(&guard.metadata, id, opts.routing.as_deref())?;
        crate::doc_checks::check_append_only(&guard.metadata, "UPDATE", Some(id))?;
        if quorix_index::mapping_has_semantic_fields(&guard.metadata.mapping) {
            drop(guard);
            if !had_permit {
                batch.permits.remove(&shard.key);
            }
            return self.update_doc_semantic(
                &shard,
                id,
                request,
                opts,
                user_concurrency,
                &pipes,
                batch,
            );
        }
        let initial_meta = Arc::clone(&guard.metadata);
        let state = &mut *guard;

        let unrestricted = SecurityContext::unrestricted();
        let split = self.unit_count_for(&state.metadata) > 1;
        let existing = Self::read_locked(&shard, state, id, true, &unrestricted)?.filter(|doc| {
            split
                || !crate::doc_checks::misrouted(
                    &state.metadata,
                    id,
                    doc.routing.as_deref(),
                    opts.routing.as_deref(),
                )
        });
        // An update keeps the routing of the document unless the request names one.
        let update_routing = opts
            .routing
            .clone()
            .or_else(|| existing.as_ref().and_then(|d| d.routing.clone()));
        let (outcome, snapshot_source): (WriteOutcome, Vec<u8>) = match existing {
            None => {
                let upsert_source: Vec<u8> = if request.scripted_upsert
                    && let Some(ref script_spec) = request.script
                {
                    let seed = match &request.upsert {
                        Some(upsert) => canonical_source(&mut state.arena, upsert)?,
                        None => b"{}".to_vec(),
                    };
                    // A bulk item runs the pipelines on the upsert document before the script.
                    let seed = match (&pipes, request.via_bulk, &request.upsert) {
                        (Some(p), true, Some(_)) => {
                            match self.run_update_pipelines(
                                p,
                                &shard.name,
                                id,
                                update_routing.clone(),
                                &seed,
                            )? {
                                Some(piped) => piped,
                                None => return Ok((dropped_update_outcome(&shard.name, id), None)),
                            }
                        }
                        _ => seed,
                    };
                    let mut mutator =
                        quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                    let now_millis = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                    let mutation = mutator.apply(&quorix_query::SourceMutationInput {
                        source_json: &seed,
                        id,
                        index: &shard.name,
                        now_millis,
                    })?;
                    match mutation.op {
                        quorix_query::CtxOp::Noop | quorix_query::CtxOp::Delete => {
                            let noop_out = WriteOutcome {
                                index: shard.name.clone(),
                                shard: shard.key.shard,
                                id: id.to_owned(),
                                version: 0,
                                result: WriteResult::Noop,
                                seq_no: -1,
                                primary_term: shard.repl.term(),
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            };
                            return Ok((noop_out, None));
                        }
                        quorix_query::CtxOp::Index => mutation.updated_source.unwrap_or(seed),
                    }
                } else if let Some(upsert) = &request.upsert {
                    let source = canonical_source(&mut state.arena, upsert)?;
                    match &pipes {
                        Some(p) if request.via_bulk => {
                            match self.run_update_pipelines(
                                p,
                                &shard.name,
                                id,
                                update_routing.clone(),
                                &source,
                            )? {
                                Some(piped) => piped,
                                None => return Ok((dropped_update_outcome(&shard.name, id), None)),
                            }
                        }
                        _ => source,
                    }
                } else if request.doc_as_upsert {
                    match &request.doc {
                        Some(doc) => {
                            let source = canonical_source(&mut state.arena, doc)?;
                            match &pipes {
                                Some(p) if request.via_bulk => {
                                    match self.run_update_pipelines(
                                        p,
                                        &shard.name,
                                        id,
                                        update_routing.clone(),
                                        &source,
                                    )? {
                                        Some(piped) => piped,
                                        None => {
                                            return Ok((
                                                dropped_update_outcome(&shard.name, id),
                                                None,
                                            ));
                                        }
                                    }
                                }
                                _ => source,
                            }
                        }
                        None => {
                            return Err(QuorixError::ActionRequestValidation {
                                reason: "Validation Failed: 1: script or doc is missing;"
                                    .to_owned(),
                            });
                        }
                    }
                } else {
                    return Err(QuorixError::DocumentMissing {
                        index: shard.name.clone(),
                        index_uuid: Some(shard.uuid.to_hyphenated_string()),
                        shard: Some(ShardId::new(shard.key.shard)),
                        doc_id: id.to_owned(),
                    });
                };
                // A single update indexes its final document through the pipelines.
                let upsert_source = match &pipes {
                    Some(p) if !request.via_bulk => {
                        match self.run_update_pipelines(
                            p,
                            &shard.name,
                            id,
                            update_routing.clone(),
                            &upsert_source,
                        )? {
                            Some(piped) => piped,
                            None => return Ok((dropped_update_outcome(&shard.name, id), None)),
                        }
                    }
                    _ => upsert_source,
                };
                let out = self.write_locked(
                    &shard,
                    state,
                    Some(id),
                    &upsert_source,
                    update_routing.as_deref(),
                    true,
                    ConcurrencyCheck::None,
                )?;
                (out, upsert_source)
            }
            Some(current) => {
                if let ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no,
                    if_primary_term,
                } = user_concurrency
                    && (if_seq_no != current.seq_no || if_primary_term != current.primary_term)
                {
                    return Err(QuorixError::VersionConflict {
                        index: shard.name.clone(),
                        index_uuid: Some(shard.uuid.to_hyphenated_string()),
                        shard: Some(ShardId::new(shard.key.shard)),
                        reason: format!(
                            "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. current document has seqNo [{}] and primary term [{}]",
                            current.seq_no, current.primary_term
                        ),
                    });
                }
                if let Some(ref script_spec) = request.script {
                    let mut mutator =
                        quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                    let now_millis = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                    let mutation = mutator.apply(&quorix_query::SourceMutationInput {
                        source_json: &current.source,
                        id,
                        index: &shard.name,
                        now_millis,
                    })?;
                    let guard_check = ConcurrencyCheck::IfSeqNoAndTerm {
                        if_seq_no: current.seq_no,
                        if_primary_term: current.primary_term,
                    };
                    match mutation.op {
                        quorix_query::CtxOp::Noop => {
                            let vmap = shard.pool.live_version_map();
                            let entry = vmap.get(id);
                            (
                                WriteOutcome {
                                    index: shard.name.clone(),
                                    shard: shard.key.shard,
                                    id: id.to_owned(),
                                    version: current.version,
                                    result: WriteResult::Noop,
                                    seq_no: entry.map_or(current.seq_no, |e| e.seq_no.as_i64()),
                                    primary_term: current.primary_term,
                                    forced_refresh: false,
                                    shards: ShardAck::single(),
                                },
                                current.source.to_vec(),
                            )
                        }
                        quorix_query::CtxOp::Delete => {
                            let (out, sequenced) =
                                self.delete_locked(&shard, state, id, guard_check)?;
                            if sequenced {
                                self.record_delete_op(batch, &shard, &out, false);
                            }
                            (out, current.source.to_vec())
                        }
                        quorix_query::CtxOp::Index => {
                            if !mutation.mutated && request.detect_noop {
                                let vmap = shard.pool.live_version_map();
                                let entry = vmap.get(id);
                                (
                                    WriteOutcome {
                                        index: shard.name.clone(),
                                        shard: shard.key.shard,
                                        id: id.to_owned(),
                                        version: current.version,
                                        result: WriteResult::Noop,
                                        seq_no: entry.map_or(current.seq_no, |e| e.seq_no.as_i64()),
                                        primary_term: current.primary_term,
                                        forced_refresh: false,
                                        shards: ShardAck::single(),
                                    },
                                    current.source.to_vec(),
                                )
                            } else {
                                let updated = mutation
                                    .updated_source
                                    .unwrap_or_else(|| current.source.to_vec());
                                let updated = match &pipes {
                                    Some(p) if !request.via_bulk => {
                                        match self.run_update_pipelines(
                                            p,
                                            &shard.name,
                                            id,
                                            update_routing.clone(),
                                            &updated,
                                        )? {
                                            Some(piped) => piped,
                                            None => {
                                                return Ok((
                                                    dropped_update_outcome(&shard.name, id),
                                                    None,
                                                ));
                                            }
                                        }
                                    }
                                    _ => updated,
                                };
                                let out = self.write_locked(
                                    &shard,
                                    state,
                                    Some(id),
                                    &updated,
                                    update_routing.as_deref(),
                                    false,
                                    guard_check,
                                )?;
                                (out, updated)
                            }
                        }
                    }
                } else {
                    let Some(patch) = &request.doc else {
                        return Err(QuorixError::ActionRequestValidation {
                            reason: "Validation Failed: 1: script or doc is missing;".to_owned(),
                        });
                    };
                    let mut patch_pool = DocArenaPool::new();
                    let patch_doc = parse_document_dedup(patch, &mut patch_pool)?;
                    let mut base_pool = DocArenaPool::new();
                    let base_doc = parse_document_dedup(&current.source, &mut base_pool)?;
                    let mut merged = Vec::with_capacity(current.source.len() + patch.len());
                    merge_objects(&mut merged, &base_doc.root, &patch_doc.root);
                    let mut base_canonical = Vec::with_capacity(current.source.len());
                    crate::json_out::write_dedup_object(&mut base_canonical, &base_doc.root);
                    drop(patch_doc);
                    drop(base_doc);
                    if request.detect_noop && merged == base_canonical {
                        let vmap = shard.pool.live_version_map();
                        let entry = vmap.get(id);
                        (
                            WriteOutcome {
                                index: shard.name.clone(),
                                shard: shard.key.shard,
                                id: id.to_owned(),
                                version: current.version,
                                result: WriteResult::Noop,
                                seq_no: entry.map_or(current.seq_no, |e| e.seq_no.as_i64()),
                                primary_term: current.primary_term,
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            },
                            merged,
                        )
                    } else {
                        let guard_check = ConcurrencyCheck::IfSeqNoAndTerm {
                            if_seq_no: current.seq_no,
                            if_primary_term: current.primary_term,
                        };
                        let merged = match &pipes {
                            Some(p) if !request.via_bulk => {
                                match self.run_update_pipelines(
                                    p,
                                    &shard.name,
                                    id,
                                    update_routing.clone(),
                                    &merged,
                                )? {
                                    Some(piped) => piped,
                                    None => {
                                        return Ok((dropped_update_outcome(&shard.name, id), None));
                                    }
                                }
                            }
                            _ => merged,
                        };
                        let out = self.write_locked(
                            &shard,
                            state,
                            Some(id),
                            &merged,
                            update_routing.as_deref(),
                            false,
                            guard_check,
                        )?;
                        (out, merged)
                    }
                }
            }
        };
        if outcome.result == WriteResult::Noop {
            shard.stats.noop_update.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(outcome.result, WriteResult::Created | WriteResult::Updated) {
            batch.touched.insert((shard.name.clone(), shard.key.shard));
            self.record_index_op(
                batch,
                &shard,
                &outcome,
                &snapshot_source,
                update_routing.as_deref(),
                false,
            );
        }
        let mapping_changed = self.unit_count_for(&state.metadata) > 1
            && !Arc::ptr_eq(&initial_meta, &state.metadata);
        drop(guard);
        let refreshed = if outcome.result == WriteResult::Noop {
            false
        } else {
            self.finish_write(&shard, opts.refresh)?.0
        };
        if mapping_changed {
            self.apply_cluster_state()?;
        }
        let snapshot = DocSnapshot {
            index: shard.name.clone(),
            id: id.to_owned(),
            version: outcome.version,
            seq_no: outcome.seq_no,
            primary_term: outcome.primary_term,
            source: Bytes::from(snapshot_source),
            routing: update_routing,
        };
        Ok((
            WriteOutcome {
                forced_refresh: refreshed,
                ..outcome
            },
            Some(snapshot),
        ))
    }

    /// Optimistic read -> release -> pipeline/semantic generation -> CAS write loop for indices
    /// with `semantic` fields so remote model calls never hold the exclusive shard mutex.
    #[allow(clippy::too_many_arguments)]
    fn update_doc_semantic(
        &self,
        shard: &Arc<IndexShard>,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
        user_concurrency: ConcurrencyCheck,
        pipes: &Option<crate::ingest_update::UpdatePipelines>,
        batch: &mut WriteBatch,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        let max_retries = if user_concurrency.has_precondition() {
            0
        } else if request.retry_on_conflict_given {
            request.retry_on_conflict
        } else {
            MAX_SEMANTIC_UPDATE_RETRIES
        };
        let unrestricted = SecurityContext::unrestricted();
        let mut retries: u32 = 0;

        loop {
            // Phase A: read snapshot under the shard mutex and release immediately.
            let (meta, existing, update_routing) = {
                let mut guard = Self::lock(shard);
                if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
                    && !Arc::ptr_eq(&guard.metadata, latest)
                {
                    self.sync_metadata(shard, &mut guard)?;
                }
                self.check_write_allowed(&guard.metadata)?;
                crate::routing_ops::check_read(&guard.metadata, id, opts.routing.as_deref())?;
                crate::doc_checks::check_append_only(&guard.metadata, "UPDATE", Some(id))?;
                let split = self.unit_count_for(&guard.metadata) > 1;
                let existing = Self::read_locked(shard, &mut guard, id, true, &unrestricted)?
                    .filter(|doc| {
                        split
                            || !crate::doc_checks::misrouted(
                                &guard.metadata,
                                id,
                                doc.routing.as_deref(),
                                opts.routing.as_deref(),
                            )
                    });
                let update_routing = opts
                    .routing
                    .clone()
                    .or_else(|| existing.as_ref().and_then(|d| d.routing.clone()));
                (Arc::clone(&guard.metadata), existing, update_routing)
            };

            // Phase B: merge/script, run user pipelines, and generate embeddings without holding
            // the shard mutex.
            let mut arena = DocArenaPool::new();
            let neural = self.neural_provider();
            let (is_create, expected, candidate_bytes, prev_source, run_user_pipes) = match existing
            {
                None => {
                    let (seed, run_after) = if request.scripted_upsert
                        && let Some(ref script_spec) = request.script
                    {
                        let raw_seed = match &request.upsert {
                            Some(upsert) => canonical_source(&mut arena, upsert)?,
                            None => b"{}".to_vec(),
                        };
                        let raw_seed = match (pipes, request.via_bulk, &request.upsert) {
                            (Some(p), true, Some(_)) => {
                                match self.run_update_pipelines(
                                    p,
                                    &shard.name,
                                    id,
                                    update_routing.clone(),
                                    &raw_seed,
                                )? {
                                    Some(piped) => piped,
                                    None => {
                                        if self.semantic_drop_matches(shard, id, None) {
                                            return Ok((
                                                dropped_update_outcome(&shard.name, id),
                                                None,
                                            ));
                                        }
                                        if !user_concurrency.has_precondition()
                                            && retries < max_retries
                                        {
                                            retries += 1;
                                            continue;
                                        }
                                        return Err(self.semantic_conflict_err(shard, id));
                                    }
                                }
                            }
                            _ => raw_seed,
                        };
                        let mut mutator =
                            quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                        let now_millis = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                        let mutation = mutator.apply(&quorix_query::SourceMutationInput {
                            source_json: &raw_seed,
                            id,
                            index: &shard.name,
                            now_millis,
                        })?;
                        match mutation.op {
                            quorix_query::CtxOp::Noop | quorix_query::CtxOp::Delete => {
                                let noop_out = WriteOutcome {
                                    index: shard.name.clone(),
                                    shard: shard.key.shard,
                                    id: id.to_owned(),
                                    version: 0,
                                    result: WriteResult::Noop,
                                    seq_no: -1,
                                    primary_term: shard.repl.term(),
                                    forced_refresh: false,
                                    shards: ShardAck::single(),
                                };
                                return Ok((noop_out, None));
                            }
                            quorix_query::CtxOp::Index => (
                                mutation.updated_source.unwrap_or(raw_seed),
                                !request.via_bulk,
                            ),
                        }
                    } else if let Some(upsert) = &request.upsert {
                        (canonical_source(&mut arena, upsert)?, true)
                    } else if request.doc_as_upsert {
                        let Some(doc) = &request.doc else {
                            return Err(QuorixError::ActionRequestValidation {
                                reason: "Validation Failed: 1: script or doc is missing;"
                                    .to_owned(),
                            });
                        };
                        (canonical_source(&mut arena, doc)?, true)
                    } else {
                        return Err(QuorixError::DocumentMissing {
                            index: shard.name.clone(),
                            index_uuid: Some(shard.uuid.to_hyphenated_string()),
                            shard: Some(ShardId::new(shard.key.shard)),
                            doc_id: id.to_owned(),
                        });
                    };
                    (true, None, seed, None, run_after && pipes.is_some())
                }
                Some(current) => {
                    if let ConcurrencyCheck::IfSeqNoAndTerm {
                        if_seq_no,
                        if_primary_term,
                    } = user_concurrency
                        && (if_seq_no != current.seq_no || if_primary_term != current.primary_term)
                    {
                        return Err(QuorixError::VersionConflict {
                            index: shard.name.clone(),
                            index_uuid: Some(shard.uuid.to_hyphenated_string()),
                            shard: Some(ShardId::new(shard.key.shard)),
                            reason: format!(
                                "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. current document has seqNo [{}] and primary term [{}]",
                                current.seq_no, current.primary_term
                            ),
                        });
                    }
                    let guard_check = ConcurrencyCheck::IfSeqNoAndTerm {
                        if_seq_no: current.seq_no,
                        if_primary_term: current.primary_term,
                    };
                    if let Some(ref script_spec) = request.script {
                        let mut mutator =
                            quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                        let now_millis = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                        let mutation = mutator.apply(&quorix_query::SourceMutationInput {
                            source_json: &current.source,
                            id,
                            index: &shard.name,
                            now_millis,
                        })?;
                        match mutation.op {
                            quorix_query::CtxOp::Noop => {
                                shard.stats.noop_update.fetch_add(1, Ordering::Relaxed);
                                let outcome = WriteOutcome {
                                    index: shard.name.clone(),
                                    shard: shard.key.shard,
                                    id: id.to_owned(),
                                    version: current.version,
                                    result: WriteResult::Noop,
                                    seq_no: current.seq_no,
                                    primary_term: current.primary_term,
                                    forced_refresh: false,
                                    shards: ShardAck::single(),
                                };
                                return Ok((
                                    outcome,
                                    Some(DocSnapshot {
                                        index: shard.name.clone(),
                                        id: id.to_owned(),
                                        version: current.version,
                                        seq_no: current.seq_no,
                                        primary_term: current.primary_term,
                                        source: current.source,
                                        routing: update_routing,
                                    }),
                                ));
                            }
                            quorix_query::CtxOp::Delete => {
                                let had_permit = batch.permits.contains_key(&shard.key);
                                self.begin_primary_write(batch, shard, opts)?;
                                let mut guard = Self::lock(shard);
                                if let Some(latest) =
                                    self.store.current_state().index_by_uuid(&shard.uuid)
                                    && !Arc::ptr_eq(&guard.metadata, latest)
                                {
                                    self.sync_metadata(shard, &mut guard)?;
                                }
                                self.check_write_allowed(&guard.metadata)?;
                                crate::routing_ops::check_read(
                                    &guard.metadata,
                                    id,
                                    opts.routing.as_deref(),
                                )?;
                                crate::doc_checks::check_append_only(
                                    &guard.metadata,
                                    "UPDATE",
                                    Some(id),
                                )?;
                                let initial_meta = Arc::clone(&guard.metadata);
                                let (out, sequenced) =
                                    match self.delete_locked(shard, &mut guard, id, guard_check) {
                                        Ok(done) => done,
                                        Err(QuorixError::VersionConflict { .. })
                                            if !user_concurrency.has_precondition()
                                                && retries < max_retries =>
                                        {
                                            drop(guard);
                                            if !had_permit {
                                                batch.permits.remove(&shard.key);
                                            }
                                            retries += 1;
                                            continue;
                                        }
                                        Err(err) => return Err(err),
                                    };
                                if sequenced {
                                    self.record_delete_op(batch, shard, &out, false);
                                }
                                let mapping_changed = self.unit_count_for(&guard.metadata) > 1
                                    && !Arc::ptr_eq(&initial_meta, &guard.metadata);
                                drop(guard);
                                let (refreshed, _) = self.finish_write(shard, opts.refresh)?;
                                if mapping_changed {
                                    self.apply_cluster_state()?;
                                }
                                let snapshot = DocSnapshot {
                                    index: shard.name.clone(),
                                    id: id.to_owned(),
                                    version: out.version,
                                    seq_no: out.seq_no,
                                    primary_term: out.primary_term,
                                    source: current.source,
                                    routing: update_routing,
                                };
                                return Ok((
                                    WriteOutcome {
                                        forced_refresh: refreshed,
                                        ..out
                                    },
                                    Some(snapshot),
                                ));
                            }
                            quorix_query::CtxOp::Index => {
                                if !mutation.mutated && request.detect_noop {
                                    shard.stats.noop_update.fetch_add(1, Ordering::Relaxed);
                                    let outcome = WriteOutcome {
                                        index: shard.name.clone(),
                                        shard: shard.key.shard,
                                        id: id.to_owned(),
                                        version: current.version,
                                        result: WriteResult::Noop,
                                        seq_no: current.seq_no,
                                        primary_term: current.primary_term,
                                        forced_refresh: false,
                                        shards: ShardAck::single(),
                                    };
                                    return Ok((
                                        outcome,
                                        Some(DocSnapshot {
                                            index: shard.name.clone(),
                                            id: id.to_owned(),
                                            version: current.version,
                                            seq_no: current.seq_no,
                                            primary_term: current.primary_term,
                                            source: current.source,
                                            routing: update_routing,
                                        }),
                                    ));
                                }
                                let updated = mutation
                                    .updated_source
                                    .unwrap_or_else(|| current.source.to_vec());
                                (
                                    false,
                                    Some((current.seq_no, current.primary_term)),
                                    updated,
                                    Some(current.source),
                                    pipes.is_some() && !request.via_bulk,
                                )
                            }
                        }
                    } else {
                        let Some(patch) = &request.doc else {
                            return Err(QuorixError::ActionRequestValidation {
                                reason: "Validation Failed: 1: script or doc is missing;"
                                    .to_owned(),
                            });
                        };
                        let mut patch_pool = DocArenaPool::new();
                        let patch_doc = parse_document_dedup(patch, &mut patch_pool)?;
                        let mut base_pool = DocArenaPool::new();
                        let base_doc = parse_document_dedup(&current.source, &mut base_pool)?;
                        let mut merged = Vec::with_capacity(current.source.len() + patch.len());
                        merge_objects(&mut merged, &base_doc.root, &patch_doc.root);
                        let mut base_canonical = Vec::with_capacity(current.source.len());
                        crate::json_out::write_dedup_object(&mut base_canonical, &base_doc.root);
                        drop(patch_doc);
                        drop(base_doc);
                        if request.detect_noop && merged == base_canonical {
                            shard.stats.noop_update.fetch_add(1, Ordering::Relaxed);
                            let outcome = WriteOutcome {
                                index: shard.name.clone(),
                                shard: shard.key.shard,
                                id: id.to_owned(),
                                version: current.version,
                                result: WriteResult::Noop,
                                seq_no: current.seq_no,
                                primary_term: current.primary_term,
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            };
                            return Ok((
                                outcome,
                                Some(DocSnapshot {
                                    index: shard.name.clone(),
                                    id: id.to_owned(),
                                    version: current.version,
                                    seq_no: current.seq_no,
                                    primary_term: current.primary_term,
                                    source: Bytes::from(merged),
                                    routing: update_routing,
                                }),
                            ));
                        }
                        (
                            false,
                            Some((current.seq_no, current.primary_term)),
                            merged,
                            Some(current.source),
                            pipes.is_some() && !request.via_bulk,
                        )
                    }
                }
            };

            let mut candidate_doc = crate::ingest::IngestDoc::from_json_source(
                shard.name.clone(),
                Some(id.to_owned()),
                update_routing.clone(),
                &candidate_bytes,
            )?;
            let mut ran_user_pipeline = false;
            if run_user_pipes && let Some(p) = pipes {
                ran_user_pipeline = true;
                let state_snap = self.store.current_state();
                let dropped = crate::ml_handler::with_optional_ml_caller_security(
                    opts.user.as_ref(),
                    || {
                        crate::ingest::PipelineExecutor::execute_chain_with_neural(
                            &state_snap,
                            p.0.as_deref(),
                            p.1.as_deref(),
                            &mut candidate_doc,
                            neural.as_deref(),
                        )
                    },
                )?;
                if dropped {
                    if self.semantic_drop_matches(shard, id, expected) {
                        return Ok((dropped_update_outcome(&shard.name, id), None));
                    }
                    if !user_concurrency.has_precondition() && retries < max_retries {
                        retries += 1;
                        continue;
                    }
                    return Err(self.semantic_conflict_err(shard, id));
                }
            }
            let prev_doc = match &prev_source {
                Some(src) => Some(crate::ingest::IngestDoc::from_json_source(
                    shard.name.clone(),
                    Some(id.to_owned()),
                    update_routing.clone(),
                    src,
                )?),
                None => None,
            };
            let mut before_model = || -> QuorixResult<()> {
                if !batch.permits.is_empty() {
                    self.flush_partial_batch(batch)?;
                }
                Ok(())
            };
            let sem_modified =
                crate::ml_handler::with_optional_ml_caller_security(opts.user.as_ref(), || {
                    crate::semantic::apply_semantic_fields_update(
                        &meta.mapping,
                        self.ml_state(),
                        &mut candidate_doc,
                        prev_doc.as_ref().map(|d| &d.source),
                        neural.as_deref(),
                        Some(&mut before_model),
                    )
                })?;
            let final_source = if ran_user_pipeline || sem_modified {
                candidate_doc.source_to_json_bytes()
            } else {
                candidate_bytes
            };

            // Phase C: re-lock and commit with optimistic concurrency check.
            let had_permit = batch.permits.contains_key(&shard.key);
            self.begin_primary_write(batch, shard, opts)?;
            let mut guard = Self::lock(shard);
            if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
                && !Arc::ptr_eq(&guard.metadata, latest)
            {
                self.sync_metadata(shard, &mut guard)?;
            }
            self.check_write_allowed(&guard.metadata)?;
            crate::routing_ops::check_read(&guard.metadata, id, opts.routing.as_deref())?;
            crate::doc_checks::check_append_only(&guard.metadata, "UPDATE", Some(id))?;
            let initial_meta = Arc::clone(&guard.metadata);
            let write_concurrency = match expected {
                Some((if_seq_no, if_primary_term)) => ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no,
                    if_primary_term,
                },
                None => ConcurrencyCheck::None,
            };
            let outcome = match self.write_locked(
                shard,
                &mut guard,
                Some(id),
                &final_source,
                update_routing.as_deref(),
                is_create,
                write_concurrency,
            ) {
                Ok(out) => out,
                Err(QuorixError::VersionConflict { .. })
                    if !user_concurrency.has_precondition() && retries < max_retries =>
                {
                    drop(guard);
                    if !had_permit {
                        batch.permits.remove(&shard.key);
                    }
                    retries += 1;
                    continue;
                }
                Err(err) => return Err(err),
            };
            if matches!(outcome.result, WriteResult::Created | WriteResult::Updated) {
                batch.touched.insert((shard.name.clone(), shard.key.shard));
                self.record_index_op(
                    batch,
                    shard,
                    &outcome,
                    &final_source,
                    update_routing.as_deref(),
                    false,
                );
            }
            let mapping_changed = self.unit_count_for(&guard.metadata) > 1
                && !Arc::ptr_eq(&initial_meta, &guard.metadata);
            drop(guard);
            let (refreshed, _) = self.finish_write(shard, opts.refresh)?;
            if mapping_changed {
                self.apply_cluster_state()?;
            }
            let snapshot = DocSnapshot {
                index: shard.name.clone(),
                id: id.to_owned(),
                version: outcome.version,
                seq_no: outcome.seq_no,
                primary_term: outcome.primary_term,
                source: Bytes::from(final_source),
                routing: update_routing,
            };
            return Ok((
                WriteOutcome {
                    forced_refresh: refreshed,
                    ..outcome
                },
                Some(snapshot),
            ));
        }
    }

    fn semantic_drop_matches(
        &self,
        shard: &IndexShard,
        id: &str,
        expected: Option<(i64, u64)>,
    ) -> bool {
        let _guard = Self::lock(shard);
        let vmap = shard.pool.live_version_map();
        match expected {
            Some((seq, term)) => vmap.get(id).is_some_and(|e| {
                !e.deleted && e.seq_no.as_i64() == seq && e.primary_term.as_u64() == term
            }),
            None => vmap.get(id).is_none_or(|e| e.deleted),
        }
    }

    fn semantic_conflict_err(&self, shard: &IndexShard, id: &str) -> QuorixError {
        QuorixError::VersionConflict {
            index: shard.name.clone(),
            index_uuid: Some(shard.uuid.to_hyphenated_string()),
            shard: Some(ShardId::new(shard.key.shard)),
            reason: format!("[{id}]: version conflict, document changed while updating"),
        }
    }

    // ----- reads ----------------------------------------------------------------------------

    /// Real-time (or refreshed-only) document fetch.
    pub fn get_doc(
        &self,
        index: &str,
        id: &str,
        realtime: bool,
        refresh: bool,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let unrestricted = SecurityContext::unrestricted();
        self.get_doc_with_security(index, id, realtime, refresh, &unrestricted)
    }

    /// Real-time (or refreshed-only) document fetch scoped by request [`SecurityContext`].
    ///
    /// The source of the result holds only what the user may see. When a rule limits the index, a
    /// document can be read after the next refresh only: rules are applied to segments.
    /// Refuses a request on one document or one index, `what` of it, when none of the primaries
    /// of `index` is allocated.
    pub(crate) fn check_primaries_of(
        &self,
        index: &str,
        what: impl FnOnce(&str) -> String,
    ) -> QuorixResult<()> {
        let state = self.store.current_state();
        let meta = state.index_by_name(index).or_else(|| {
            let options = TargetOptions {
                ignore_unavailable: true,
                allow_no_indices: true,
            };
            match resolve_targets(&state, Some(index), options)
                .ok()?
                .indices
                .as_slice()
            {
                [only] => state.index_by_name(only),
                _ => None,
            }
        });
        match meta {
            Some(meta) if self.placement().none_active(meta.uuid) => {
                Err(QuorixError::NoShardAvailable {
                    reason: format!("No shard available for [{}]", what(&meta.name)),
                })
            }
            _ => Ok(()),
        }
    }

    pub fn get_doc_with_security(
        &self,
        index: &str,
        id: &str,
        realtime: bool,
        refresh: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        self.get_doc_with_routing(index, id, None, realtime, refresh, sec)
    }

    /// Real-time (or refreshed-only) document fetch routed to the shard unit of `(id, routing)`.
    pub fn get_doc_with_routing(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        realtime: bool,
        refresh: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let started = std::time::Instant::now();
        let shard = self.shard_for_doc(index, id, routing)?;
        let sec = self.index_security(sec, &shard.name);
        let limited = sec.access.is_some() && !sec.hides_nothing();
        let (doc, needs_compaction) = {
            // Acquire `refresh_lock` before `shard.state` so `GET ?refresh=true` never starts a
            // second cut while another refresh is between `cut()` and `finish_refresh_at_cut()`.
            let refresh_guard = refresh.then(|| shard.lock_refresh());
            let mut guard = Self::lock(&shard);
            crate::indices_ops::check_read_allowed(&guard.metadata)?;
            if self.placement().none_active(guard.metadata.uuid) {
                return Err(QuorixError::NoShardAvailable {
                    reason: format!(
                        "No shard available for [get [{}][{id}]: routing [null]]",
                        guard.metadata.name
                    ),
                });
            }
            let needs = if let Some(refresh_guard) = refresh_guard.as_ref() {
                Self::refresh_locked(
                    &shard,
                    refresh_guard,
                    &mut guard,
                    self.persistence.as_deref(),
                )?;
                Self::background_merge_wanted(&guard)
            } else {
                false
            };
            let doc = if limited {
                None
            } else {
                Self::read_locked(&shard, &mut guard, id, realtime, &sec)?
            };
            (doc, needs)
        };
        if needs_compaction {
            self.maybe_spawn_background_compaction(&shard);
        }
        if limited {
            return self.get_limited_doc_with_routing(&shard.name, id, routing, &sec);
        }
        shard.stats.on_get(doc.is_some(), started.elapsed());
        self.pools().pool(PoolKind::Get).note_inline();
        Ok(doc)
    }

    pub(crate) fn read_locked(
        shard: &IndexShard,
        state: &mut ShardState,
        id: &str,
        realtime: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let vmap = shard.pool.live_version_map();
        if let Some(mut entry) = vmap.get(id) {
            if entry.deleted {
                return Ok(None);
            }
            let make_snapshot =
                |entry: &quorix_index::LiveVersionEntry, source: Bytes, routing: Option<String>| {
                    DocSnapshot {
                        index: shard.name.clone(),
                        id: id.to_owned(),
                        version: entry.version,
                        seq_no: entry.seq_no.as_i64(),
                        primary_term: entry.primary_term.as_u64(),
                        source,
                        routing,
                    }
                };
            if let Some(pending) = state.pending.get(id)
                && pending.seq_no == entry.seq_no.as_i64()
            {
                return Ok(realtime.then(|| {
                    make_snapshot(&entry, pending.source.clone(), pending.routing.clone())
                }));
            }
            if entry.segment_ulid.is_none() {
                if !realtime {
                    return Ok(None);
                }
                if let Some(raw) = shard.pool.read_unflushed_source(id, entry.seq_no) {
                    return Ok(Some(make_snapshot(&entry, Bytes::from(raw), None)));
                }
                // A flush may have attached the document while waiting; re-check once.
                entry = match vmap.get(id) {
                    Some(updated) if !updated.deleted => updated,
                    _ => return Ok(None),
                };
            }
            let (Some(ulid), Some(doc_id)) = (entry.segment_ulid, entry.doc_id) else {
                return Ok(None);
            };
            let reader = if let Some(segment) = state.segments.iter().find(|s| s.ulid == ulid) {
                Arc::clone(&segment.reader)
            } else {
                // The document sits in a segment a DWPT auto-flush wrote that no refresh has
                // registered yet: only a realtime read may see it.
                if !realtime {
                    return Ok(None);
                }
                let Some(flushed) = state.sink.reader(ulid) else {
                    return Ok(None);
                };
                Arc::new(QsegSegmentReader::from_qseg_with_breakers(
                    flushed,
                    None,
                    None,
                    shard.readers.breakers().as_ref(),
                )?)
            };
            let ids = [doc_id];
            let fetched = block_on_ready(reader.fetch_stored_sources(&ids, sec))?;
            let routing = crate::join_field::routing_of(&*reader, doc_id, sec);
            return Ok(fetched
                .into_iter()
                .next()
                .flatten()
                .map(|source| make_snapshot(&entry, source, routing)));
        }

        // Fallback for segments recovered from disk before LiveVersionMap contains this _id.
        let mut best: Option<(Arc<QsegSegmentReader>, quorix_index::id_index::IdEntry)> = None;
        for segment in state.segments.iter().rev() {
            if let Some(found) = segment.reader.id_primary_index(sec).lookup(id) {
                let replace = match &best {
                    None => true,
                    Some((_, prev)) => found.seq_no.as_i64() > prev.seq_no.as_i64(),
                };
                if replace {
                    best = Some((Arc::clone(&segment.reader), found));
                }
            }
        }
        let Some((reader, found)) = best else {
            return Ok(None);
        };
        let ids = [found.doc_id];
        let fetched = block_on_ready(reader.fetch_stored_sources(&ids, sec))?;
        let routing = crate::join_field::routing_of(&*reader, found.doc_id, sec);
        Ok(fetched
            .into_iter()
            .next()
            .flatten()
            .map(|source| DocSnapshot {
                index: shard.name.clone(),
                id: id.to_owned(),
                version: found.version,
                seq_no: found.seq_no.as_i64(),
                primary_term: found.primary_term.as_u64(),
                source,
                routing,
            }))
    }

    // ----- search ---------------------------------------------------------------------------

    /// Resolves a comma-separated / wildcard / exclusion / `_all` / `_none` / alias expression
    /// into concrete index names (without rejecting closed indices — used by metadata/admin ops).
    pub fn resolve_indices(
        &self,
        expr: Option<&str>,
        ignore_unavailable: bool,
        allow_no_indices: bool,
    ) -> QuorixResult<Vec<String>> {
        let state = self.store.current_state();
        let resolved = resolve_targets(
            &state,
            expr,
            TargetOptions {
                ignore_unavailable,
                allow_no_indices,
            },
        )?;
        Ok(resolved.indices)
    }

    /// Resolves a target expression into concrete index names plus any per-index alias filters,
    /// enforcing closed-index (`400 index_closed_exception`) and `index.blocks.read` checks.
    pub fn resolve_search_targets(
        &self,
        expr: Option<&str>,
        ignore_unavailable: bool,
        allow_no_indices: bool,
    ) -> QuorixResult<ResolvedTarget> {
        self.resolve_search_targets_expanding(expr, ignore_unavailable, allow_no_indices, false)
    }

    /// Like [`Self::resolve_search_targets`]; a wildcard skips closed indices unless
    /// `expand_closed` (`expand_wildcards` has `closed` or `all`).
    pub fn resolve_search_targets_expanding(
        &self,
        expr: Option<&str>,
        ignore_unavailable: bool,
        allow_no_indices: bool,
        expand_closed: bool,
    ) -> QuorixResult<ResolvedTarget> {
        let state = self.store.current_state();
        let components: Vec<&str> = expr
            .map(|e| {
                e.split(',')
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let wildcard_only = !expand_closed
            && (components.is_empty()
                || components.iter().any(|c| c.contains('*') || *c == "_all"));
        let named = |name: &str| {
            components.iter().any(|c| {
                !c.contains('*') && *c != "_all" && (*c == name || state.index_by_name(c).is_none())
            })
        };
        let mut resolved = resolve_targets(
            &state,
            expr,
            TargetOptions {
                ignore_unavailable,
                allow_no_indices,
            },
        )?;
        let had_indices = !resolved.indices.is_empty();
        let mut kept = Vec::with_capacity(resolved.indices.len());
        let mut unassigned: Option<QuorixError> = None;
        for name in resolved.indices {
            if let Some(meta) = state.index_by_name(&name) {
                match crate::indices_ops::check_read_allowed(meta).and_then(|()| {
                    // In a cluster, the coordinator reports unassigned shards as failed shards
                    // (and honors `allow_partial_search_results=false`) instead of dropping them
                    // here into `unassigned_shards`.
                    if self.cluster().is_clustered() {
                        Ok(())
                    } else {
                        self.check_primaries_for_read(meta)
                    }
                }) {
                    Ok(()) => kept.push(name),
                    Err(err)
                        if wildcard_only
                            && crate::indices_ops::is_closed_error(&err)
                            && !named(&name) =>
                    {
                        resolved.index_filters.remove(&name);
                    }
                    Err(err) if ignore_unavailable && crate::indices_ops::is_closed_error(&err) => {
                        resolved.index_filters.remove(&name);
                    }
                    Err(err @ QuorixError::SearchPhase { .. }) => {
                        resolved.index_filters.remove(&name);
                        resolved.unassigned_shards = resolved
                            .unassigned_shards
                            .saturating_add(meta.settings.number_of_shards.max(1));
                        unassigned.get_or_insert(err);
                    }
                    Err(err) => return Err(err),
                }
            } else {
                kept.push(name);
            }
        }
        if kept.is_empty()
            && let Some(err) = unassigned
        {
            return Err(err);
        }
        if kept.is_empty()
            && had_indices
            && !allow_no_indices
            && let Some(first) = expr
        {
            return Err(QuorixError::IndexNotFound {
                index: first.to_owned(),
                index_uuid: Some("_na_".to_owned()),
            });
        }
        resolved.indices = kept;
        Ok(resolved)
    }

    /// Limits `resolved` to the shards that the `routing` and `preference` of a request, and the
    /// search routing of the aliases it names, select.
    pub fn restrict_search_routing(
        &self,
        resolved: &mut ResolvedTarget,
        expr: Option<&str>,
        params: &BTreeMap<String, String>,
    ) -> QuorixResult<()> {
        crate::routing_ops::restrict_with(
            &self.store.current_state(),
            expr,
            params.get("routing").map(String::as_str),
            params.get("preference").map(String::as_str),
            resolved,
            |meta| self.unit_count_for(meta) > 1,
        )
        .map(drop)
    }

    /// Generates an auto-generated document ID for the given index (or a UUID fallback if the
    /// index does not exist yet).
    pub(crate) fn next_auto_id(&self, index: Option<&str>) -> String {
        if let Some(name) = index
            && let Ok(shard) = self.shard(name)
        {
            return DocumentId::auto_generated(shard.pool.next_auto_id()).to_string();
        }
        fresh_uuid().to_hyphenated_string()
    }

    /// Pins only the referenced indices of `resolved` for SQL/PPL execution.
    ///
    /// A failed refresh leaves the previous snapshot in place; the error resurfaces on the next
    /// refresh or search. Unreferenced indices are neither refreshed nor pinned.
    pub(crate) fn open_sql_tables(
        &self,
        resolved: &ResolvedTarget,
        sec: &SecurityContext,
    ) -> QuorixResult<(Arc<SearchScope>, SecurityContext)> {
        let open = || {
            let scope = self.pin_targets(resolved.clone(), |_, shard| {
                let _ = self.prepare_shard_for_search(shard);
                Ok(())
            })?;
            self.limit_scope(Arc::new(scope), sec)
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(open)
            }
            _ => open(),
        }
    }

    /// Pins the current segments of `resolved` for one search.
    pub fn open_search_scope(&self, resolved: ResolvedTarget) -> QuorixResult<SearchScope> {
        self.pin_targets(resolved, |_, shard| self.prepare_shard_for_search(shard))
    }

    /// Verifies that this node holds every requested physical unit locally and in sync.
    /// Returns [`QuorixError::NoLocalCopy`] listing all missing or out-of-sync `index[shard]`
    /// entries so the coordinator can retry only those units on another copy.
    pub(crate) fn check_local_in_sync_units(
        &self,
        indices: &[String],
        units: &BTreeMap<String, Vec<u32>>,
    ) -> QuorixResult<()> {
        if units.is_empty() {
            return Ok(());
        }
        let state = self.store.current_state();
        let me = self.cluster().local_node_id();
        let mut missing = Vec::new();
        for name in indices {
            let Some(requested) = units.get(name) else {
                continue;
            };
            let meta = state.index_by_name(name);
            for &unit in requested {
                let in_sync = meta.and_then(|m| m.unit_allocation(unit)).is_some_and(|a| {
                    (a.primary.is_none() && a.in_sync.is_empty() && a.recovering.is_empty())
                        || a.in_sync.contains(&me)
                });
                let has_engine = self.shard_unit(name, unit).is_ok();
                if !in_sync || !has_engine {
                    missing.push(format!("{name}[{unit}]"));
                }
            }
        }
        if !missing.is_empty() {
            return Err(QuorixError::NoLocalCopy {
                index: missing.join(","),
            });
        }
        Ok(())
    }

    /// Pins the segments of `resolved` after `prepare` ran for every selected shard unit.
    /// Single-unit indices leave `TargetSnapshot::units` empty so they keep today's path.
    fn pin_targets(
        &self,
        resolved: ResolvedTarget,
        prepare: impl Fn(&str, &Arc<IndexShard>) -> QuorixResult<()>,
    ) -> QuorixResult<SearchScope> {
        let mut snapshot = TargetSnapshot {
            segments: Vec::new(),
            readers: Vec::new(),
            owners: Vec::new(),
            shards: Vec::with_capacity(resolved.indices.len()),
            del_gens: Vec::new(),
            ulids: Vec::new(),
            rules: Vec::new(),
            units: Vec::new(),
        };
        let mut target_units: Vec<(Vec<Arc<IndexShard>>, bool)> =
            Vec::with_capacity(resolved.indices.len());
        let mut any_split = false;
        for name in &resolved.indices {
            let mut local = self.shard_units(name)?;
            let meta = local[0].metadata_snapshot.load_full();
            let split = self.unit_count_for(&meta) > 1
                || local.len() > 1
                || local.iter().any(|s| s.key.shard != 0);
            if split {
                local.sort_by_key(|s| s.key.shard);
            }
            any_split |= split;
            target_units.push((local, split));
        }
        // Prepare every selected unit before taking snapshots so PIT/scroll observe all units
        // as closely together as possible.
        let mut selected_units: Vec<(usize, Arc<IndexShard>)> = Vec::new();
        for (idx, (name, (local, split))) in resolved.indices.iter().zip(target_units).enumerate() {
            let repr = Arc::clone(&local[0]);
            let selected = resolved.index_shards.get(name);
            let mut found_units = BTreeSet::new();
            for shard in local {
                let wanted = if split {
                    selected.is_none_or(|set| set.contains(&shard.key.shard))
                } else {
                    true
                };
                if !wanted {
                    continue;
                }
                if split {
                    found_units.insert(shard.key.shard);
                }
                prepare(name, &shard)?;
                selected_units.push((idx, shard));
            }
            if split && let Some(expected) = selected {
                let missing: Vec<String> = expected
                    .iter()
                    .filter(|unit| !found_units.contains(unit))
                    .map(|unit| format!("{name}[{unit}]"))
                    .collect();
                if !missing.is_empty() {
                    return Err(QuorixError::NoLocalCopy {
                        index: missing.join(","),
                    });
                }
            }
            snapshot.shards.push(repr);
        }
        if any_split {
            snapshot.units.reserve(selected_units.len());
        }
        for (idx, shard) in selected_units {
            let start = snapshot.segments.len();
            for reader in shard.readers.snapshot().iter() {
                snapshot.del_gens.push(reader.del_gen());
                snapshot.ulids.push(reader.segment_ulid());
                snapshot
                    .segments
                    .push(Arc::clone(reader) as Arc<dyn SegmentReader>);
                snapshot.readers.push(Arc::clone(reader));
                snapshot.owners.push(idx);
            }
            let end = snapshot.segments.len();
            if any_split {
                snapshot.units.push(UnitSlice {
                    target: idx,
                    shard,
                    segments: start..end,
                });
            }
        }
        Ok(SearchScope {
            resolved,
            snapshot: Arc::new(snapshot),
            request_derived: Arc::default(),
            stats_groups: Vec::new(),
            counted: Vec::new(),
            shard_bases: BTreeMap::new(),
            slice_shards: BTreeMap::new(),
        })
    }

    pub(crate) fn open_targets(&self, targets: &[String]) -> QuorixResult<SearchScope> {
        self.open_search_scope(ResolvedTarget {
            indices: targets.to_vec(),
            ..ResolvedTarget::default()
        })
    }

    /// Identity of the pinned segments of every index, part of the request cache key; `None` when
    /// the request cache of one of the indices is disabled.
    #[allow(clippy::type_complexity)]
    pub(crate) fn request_cache_snapshot(
        &self,
        scope: &SearchScope,
    ) -> Option<Vec<(IndexUuid, Vec<(SegmentUlid, u64)>)>> {
        let snapshot = scope.snapshot.as_ref();
        let count = scope.group_count();
        let mut shard_generations = Vec::with_capacity(count);
        for group in 0..count {
            let Some(shard) = scope.group_shard(group) else {
                continue;
            };
            {
                let state = Self::lock(shard);
                let extra = &state.metadata.settings.extra;
                let disabled = extra
                    .get("index.requests.cache.enable")
                    .or_else(|| extra.get("requests.cache.enable"))
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("false"));
                if disabled {
                    return None;
                }
            }
            let range = scope.group_segment_range(group);
            let mut segs: Vec<(SegmentUlid, u64)> = snapshot.ulids[range.clone()]
                .iter()
                .copied()
                .zip(snapshot.del_gens[range].iter().copied())
                .collect();
            segs.sort_unstable();
            shard_generations.push((shard.uuid, segs));
        }
        shard_generations.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Some(shard_generations)
    }

    pub(crate) fn get_request_cache(&self, key: &RequestCacheKey) -> Option<Bytes> {
        let cache = self.request_cache.read().unwrap_or_else(|p| p.into_inner());
        cache.get(key)
    }

    pub(crate) fn put_request_cache(&self, key: RequestCacheKey, value: Bytes) {
        let mut cache = self
            .request_cache
            .write()
            .unwrap_or_else(|p| p.into_inner());
        cache.insert(key, value);
    }

    pub(crate) fn request_cache_bytes_of(&self, uuid: IndexUuid) -> u64 {
        self.request_cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .bytes_of(uuid)
    }

    pub(crate) fn clear_request_cache(&self) {
        let mut cache = self
            .request_cache
            .write()
            .unwrap_or_else(|p| p.into_inner());
        cache.clear();
    }

    /// Evaluates filter docs per segment, grouping join queries (`has_child`/`has_parent`) by
    /// shard unit on split indices so relatives never match across different units.
    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_scope_filter_docs(
        &self,
        scope: &SearchScope,
        segments: &[Arc<dyn SegmentReader>],
        seg_del_gens: &[u64],
        owners: &[usize],
        per_target_queries: &[Query],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        needs_scores: bool,
    ) -> QuorixResult<(
        Vec<quorix_agg::SegmentMatches>,
        Vec<hashbrown::HashMap<u32, f32>>,
    )> {
        if scope.has_unit_groups()
            && per_target_queries
                .iter()
                .any(quorix_query::join_scope::contains_join)
        {
            let mut unit_owners = Vec::with_capacity(segments.len());
            let mut unit_queries = Vec::with_capacity(scope.snapshot.units.len());
            for (unit_idx, unit) in scope.snapshot.units.iter().enumerate() {
                unit_queries.push(per_target_queries[unit.target].clone());
                unit_owners.resize(unit_owners.len() + unit.segments.len(), unit_idx);
            }
            return self.evaluate_filter_docs_per_segment(
                segments,
                seg_del_gens,
                &unit_owners,
                &unit_queries,
                analyzers,
                sec,
                needs_scores,
            );
        }
        self.evaluate_filter_docs_per_segment(
            segments,
            seg_del_gens,
            owners,
            per_target_queries,
            analyzers,
            sec,
            needs_scores,
        )
    }

    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_filter_docs_per_segment(
        &self,
        segments: &[Arc<dyn SegmentReader>],
        seg_del_gens: &[u64],
        owners: &[usize],
        per_target_queries: &[Query],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
        needs_scores: bool,
    ) -> QuorixResult<(
        Vec<quorix_agg::SegmentMatches>,
        Vec<hashbrown::HashMap<u32, f32>>,
    )> {
        if needs_scores {
            return scored_matches_per_segment(
                segments,
                owners,
                per_target_queries,
                analyzers,
                sec,
                &self.breaker_registry(),
            );
        }
        // The relatives of a document sit in any segment of its index, and a new segment changes
        // what an older one matches: such matches are found first and never cached.
        let mut joined = vec![false; per_target_queries.len()];
        let mut resolved_queries = std::borrow::Cow::Borrowed(per_target_queries);
        for (target, query) in per_target_queries.iter().enumerate() {
            if !quorix_query::join_scope::contains_join(query) {
                continue;
            }
            joined[target] = true;
            let shard: Vec<&dyn SegmentReader> = segments
                .iter()
                .enumerate()
                .filter(|&(i, _)| owners.get(i).copied().unwrap_or(0) == target)
                .map(|(_, segment)| segment.as_ref())
                .collect();
            resolved_queries.to_mut()[target] = quorix_query::join_scope::resolve_joins(
                query.clone(),
                &shard,
                sec,
                analyzers,
                quorix_query::QueryExecOptions::default().bm25,
            )?;
        }
        let per_target_queries: &[Query] = &resolved_queries;
        let can_cache = !sec.has_dls() && !sec.has_fls() && !sec.has_masking();
        let query_keys: Vec<Option<String>> = per_target_queries
            .iter()
            .zip(&joined)
            .map(|(q, &joined)| (can_cache && !joined).then(|| format!("{q:?}")))
            .collect();

        let mut per_seg_docs: Vec<Option<quorix_agg::SegmentMatches>> = vec![None; segments.len()];
        let mut uncached: Vec<usize> = Vec::new();
        if can_cache {
            let cache = self.filter_cache.read().unwrap_or_else(|p| p.into_inner());
            for (seg_idx, seg) in segments.iter().enumerate() {
                let owner = owners.get(seg_idx).copied().unwrap_or(0);
                if let Some(Some(q_key)) = query_keys.get(owner) {
                    let key = (
                        seg.cache_id(),
                        seg.segment_ulid(),
                        seg_del_gens[seg_idx],
                        q_key.clone(),
                    );
                    if let Some(hit) = cache.get(&key) {
                        per_seg_docs[seg_idx] = Some(hit);
                        continue;
                    }
                }
                uncached.push(seg_idx);
            }
        } else {
            uncached.extend(0..segments.len());
        }

        let bitset_bytes: u64 = uncached
            .iter()
            .map(|&seg_idx| {
                u64::from(segments[seg_idx].effective_live_docs(sec).max_doc()).div_ceil(8)
            })
            .sum();
        let _bitset_res = self
            .breaker_registry()
            .reserve(quorix_common::BreakerKind::Request, bitset_bytes)?;
        let opts = quorix_query::QueryExecOptions::default();
        let eval_segment = |seg_idx: usize| -> QuorixResult<SegmentFilterEval> {
            let seg = &segments[seg_idx];
            let owner = owners.get(seg_idx).copied().unwrap_or(0);
            let q = &per_target_queries[owner];
            // Only the match set is needed: no per-hit state, no scores, and no bitset when
            // the whole segment matches or is disjoint.
            let (matched, exec_stats) =
                quorix_query::execute_query_filter_match(q, seg.as_ref(), sec, analyzers, opts)?;
            Ok((matched, usize::try_from(exec_stats.docs_matched).ok()))
        };
        let computed: Vec<(usize, QuorixResult<SegmentFilterEval>)> = if uncached.len() > 1 {
            let results =
                quorix_query::parallel_map_indices(uncached.len(), |i| eval_segment(uncached[i]));
            uncached.iter().copied().zip(results).collect()
        } else {
            uncached
                .iter()
                .map(|&seg_idx| (seg_idx, eval_segment(seg_idx)))
                .collect()
        };

        let mut new_cache_entries: Vec<(FilterCacheKey, CachedFilter)> = Vec::new();
        for (seg_idx, res) in computed {
            let (matched, match_count) = res?;
            let (cached, seg_matches) = match matched {
                quorix_query::SegmentFilterMatch::Empty => {
                    (CachedFilter::Empty, quorix_agg::SegmentMatches::none())
                }
                quorix_query::SegmentFilterMatch::All => {
                    (CachedFilter::All, quorix_agg::SegmentMatches::all())
                }
                quorix_query::SegmentFilterMatch::Bitset(docs) => {
                    let cached = match match_count {
                        Some(count) => CachedFilter::from_bitset_counted(&docs, count),
                        None => CachedFilter::from_bitset(&docs),
                    };
                    let seg_matches = cached.to_matches();
                    (cached, seg_matches)
                }
            };
            if can_cache {
                let owner = owners.get(seg_idx).copied().unwrap_or(0);
                if let Some(Some(q_key)) = query_keys.get(owner) {
                    new_cache_entries.push((
                        (
                            segments[seg_idx].cache_id(),
                            segments[seg_idx].segment_ulid(),
                            seg_del_gens[seg_idx],
                            q_key.clone(),
                        ),
                        cached,
                    ));
                }
            }
            per_seg_docs[seg_idx] = Some(seg_matches);
        }
        if !new_cache_entries.is_empty() {
            let token = Arc::as_ptr(&self.filter_cache) as usize;
            let mut cache = self.filter_cache.write().unwrap_or_else(|p| p.into_inner());
            for (k, v) in new_cache_entries {
                let cache_id = k.0;
                cache.insert(k, v);
                if cache_id != 0
                    && let Some(seg) = segments.iter().find(|s| s.cache_id() == cache_id)
                {
                    let weak = Arc::downgrade(&self.filter_cache);
                    seg.register_drop_hook(
                        token,
                        Box::new(move || {
                            if let Some(c) = weak.upgrade()
                                && let Ok(mut g) = c.write()
                            {
                                g.evict_segment(cache_id);
                            }
                        }),
                    );
                }
            }
        }

        let docs_out = per_seg_docs
            .into_iter()
            .map(|opt| opt.unwrap_or_else(quorix_agg::SegmentMatches::none))
            .collect();
        Ok((docs_out, Vec::new()))
    }

    /// The failure of a specific shard unit of `index` with `cause`.
    pub(crate) fn unit_failure(
        &self,
        index: &str,
        shard: u32,
        cause: QuorixError,
    ) -> ShardSearchFailure {
        ShardSearchFailure {
            index: index.to_owned(),
            index_uuid: self.shard(index).ok().map(|shard| shard.uuid.to_string()),
            shard,
            node: Some(self.local_node().id.as_str().to_owned()),
            cause: Box::new(cause),
        }
    }

    /// The failure of the shard of `index` with `cause`.
    pub(crate) fn shard_failure(&self, index: &str, cause: QuorixError) -> ShardSearchFailure {
        self.unit_failure(index, 0, cause)
    }

    /// Runs `run` over `scope`. When it fails on a shard error and the scope has several indices
    /// (or several physical units), each index/unit runs alone to isolate failures; the others
    /// run again without the failing ones. The run fails when all fail, when `allow_partial` is
    /// not set and one fails, or when the error does not come from a single target.
    pub(crate) fn run_partial<T>(
        &self,
        scope: &SearchScope,
        allow_partial: bool,
        run: impl Fn(&SearchScope) -> QuorixResult<T>,
    ) -> QuorixResult<PartialRun<T>> {
        if scope.has_unit_groups() {
            let total = scope.snapshot.units.len();
            let all: Vec<usize> = (0..scope.indices.len()).collect();
            let err = match run(scope) {
                Ok(value) => {
                    return Ok(PartialRun {
                        value,
                        scope: scope.clone(),
                        kept: all,
                        failures: Vec::new(),
                    });
                }
                Err(err) => err,
            };
            if total == 0 || !is_shard_error(&err) {
                return Err(err);
            }
            if total < 2 {
                let unit = &scope.snapshot.units[0];
                let failures =
                    vec![self.unit_failure(&scope.indices[unit.target], unit.shard.key.shard, err)];
                return Err(failed_phase(1, failures));
            }
            let mut failures = Vec::new();
            let mut kept_units = Vec::new();
            let mut counted = Vec::new();
            for (unit_idx, unit) in scope.snapshot.units.iter().enumerate() {
                match run(&scope.restrict_units(&[unit_idx])) {
                    Ok(_) => kept_units.push(unit_idx),
                    Err(alone) if is_shard_error(&alone) => {
                        if crate::search_phase::fails_after_statistics(&alone) {
                            counted
                                .extend_from_slice(&scope.snapshot.segments[unit.segments.clone()]);
                        }
                        failures.push(self.unit_failure(
                            &scope.indices[unit.target],
                            unit.shard.key.shard,
                            alone,
                        ));
                    }
                    Err(alone) => return Err(alone),
                }
            }
            if failures.is_empty() {
                return Err(err);
            }
            if kept_units.is_empty() || !allow_partial {
                return Err(failed_phase(total, failures));
            }
            let mut restricted = scope.restrict_units(&kept_units);
            restricted.counted = counted;
            let value = run(&restricted)?;
            let kept: Vec<usize> = (0..restricted.indices.len()).collect();
            return Ok(PartialRun {
                value,
                scope: restricted,
                kept,
                failures,
            });
        }
        let total = scope.indices.len();
        let all: Vec<usize> = (0..total).collect();
        let err = match run(scope) {
            Ok(value) => {
                return Ok(PartialRun {
                    value,
                    scope: scope.clone(),
                    kept: all,
                    failures: Vec::new(),
                });
            }
            Err(err) => err,
        };
        if total == 0 || !is_shard_error(&err) {
            return Err(err);
        }
        if total < 2 {
            let failures = scope
                .indices
                .iter()
                .map(|index| self.shard_failure(index, err.clone()))
                .collect();
            return Err(failed_phase(total.max(1), failures));
        }
        let mut failures = Vec::new();
        let mut kept = Vec::new();
        let mut counted = Vec::new();
        for (position, index) in scope.indices.iter().enumerate() {
            match run(&scope.restrict(&[position])) {
                Ok(_) => kept.push(position),
                Err(alone) if is_shard_error(&alone) => {
                    if crate::search_phase::fails_after_statistics(&alone) {
                        let own = scope.segment_range(position);
                        counted.extend_from_slice(&scope.snapshot.segments[own]);
                    }
                    failures.push(self.shard_failure(index, alone));
                }
                Err(alone) => return Err(alone),
            }
        }
        if failures.is_empty() {
            // Every index runs alone: the error comes from merging their results.
            return Err(err);
        }
        if kept.is_empty() || !allow_partial {
            return Err(failed_phase(total, failures));
        }
        let mut restricted = scope.restrict(&kept);
        restricted.counted = counted;
        let value = run(&restricted)?;
        Ok(PartialRun {
            value,
            scope: restricted,
            kept,
            failures,
        })
    }

    /// Executes a search across `targets` using the refreshed segment snapshots.
    pub fn search(
        &self,
        targets: &[String],
        request: &SearchRequest,
    ) -> QuorixResult<EngineSearchResult> {
        let unrestricted = SecurityContext::unrestricted();
        self.search_with_security(targets, request, &unrestricted)
    }

    /// Executes a search across `targets` scoped by request [`SecurityContext`].
    pub fn search_with_security(
        &self,
        targets: &[String],
        request: &SearchRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineSearchResult> {
        let (scope, sec) = self.scope_for_user(Arc::new(self.open_targets(targets)?), sec)?;
        self.search_scope(&scope, request, &sec, false)
    }

    /// Adapts `request` to the index at `position`: alias filters, derived fields, field aliases and
    /// the query rules of its mapping.
    fn request_for_target(
        &self,
        scope: &SearchScope,
        position: usize,
        request: &SearchRequest,
        _analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
    ) -> QuorixResult<SearchRequest> {
        let mut req = request.clone();
        let (Some(name), Some(shard)) = (
            scope.indices.get(position),
            scope.snapshot.shards.get(position),
        ) else {
            return Ok(req);
        };
        req.index_name.clone_from(name);
        let filters = scope.filters_for(name);
        if !filters.is_empty() {
            req.query = wrap_query_with_alias_filters(&request.query, filters)?;
        }
        let loaded = shard.mapping_snapshot.load();
        // Derived fields are indexed as the type of their values.
        let mut derived = extract_mapped_derived_fields(&loaded);
        derived.extend(
            scope
                .request_derived
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        derived.extend(request.derived.iter().map(|(k, v)| (k.clone(), v.clone())));
        let mapping: Arc<IndexMapping> = if derived.is_empty() {
            Arc::clone(&loaded)
        } else {
            Arc::new(crate::derived_overlay::mapping_with_derived_types(
                &loaded, &derived,
            ))
        };
        req.query = self.resolve_terms_lookups(&req.query, sec)?;
        crate::search_after_dates::convert_date_search_after(&mut req, &mapping);
        req.query = rewrite_query_for_index(&req.query, &mapping)?;
        self.rewrite_index_field(scope, position, &mut req.query, sec)?;
        if let Some(meta) = self.store.current_state().index_by_name(name)
            && meta.settings.number_of_shards > 1
        {
            let searched: Vec<u32> = match scope.slice_shards.get(name) {
                Some(full) => full.clone(),
                None => match scope.resolved.index_shards.get(name) {
                    Some(selected) => selected.iter().copied().collect(),
                    None => (0..meta.settings.number_of_shards).collect(),
                },
            };
            crate::routing_ops::annotate_shards(
                &mut req.query,
                crate::routing_ops::math_of(meta),
                &searched,
            );
        }
        if scope.segment_range(position).is_empty() {
            check_values_against_mapping(&req.query, &mapping, sec)?;
        }
        for clause in &mut req.rescore {
            clause.query = rewrite_query_for_index(&clause.query, &mapping)?;
            self.rewrite_index_field(scope, position, &mut clause.query, sec)?;
        }
        if let Some((_, boost)) = request.index_boosts.iter().find(|(index, _)| index == name)
            && !matches!(req.query, Query::Hybrid(_))
        {
            req.query = Query::Bool(BoolQuery {
                must: vec![req.query],
                filter: Vec::new(),
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: *boost,
            });
        }
        for spec in &mut req.sort {
            if let quorix_search::SortField::Field(name) = &mut spec.field {
                let target = resolve_field_alias(&mapping, name)?;
                if target != name.as_str() {
                    *name = target.to_owned();
                }
            }
        }
        annotate_scaled_float_sorts(&mut req.sort, &mapping);
        convert_sort_missing(&mut req.sort, &mapping);
        if let Some(field) = &mut req.collapse {
            *field = resolve_field_alias(&mapping, field)?.to_owned();
        }
        Ok(req)
    }

    /// Executes a search over the pinned segments of `scope`. Every index runs the query adapted to
    /// its own mapping. `force_shard_doc` adds the `_shard_doc` tie-breaker that point in time and
    /// scroll searches need to continue after the last hit.
    pub fn search_scope(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<EngineSearchResult> {
        if !request.derived.is_empty() {
            let wrapped = self.with_derived_overlays(Arc::new(scope.clone()), &request.derived);
            let mut inner = request.clone();
            inner.derived.clear();
            return self.search_scope(&wrapped, &inner, sec, force_shard_doc);
        }
        let started = std::time::Instant::now();
        let result = self.search_scope_inner(scope, request, sec, force_shard_doc);
        let took = started.elapsed();
        let fetched = result.as_ref().is_ok_and(|r| !r.response.hits.is_empty());
        let search_pool = self.pools().pool(PoolKind::Search);
        scope.for_each_shard(|shard| {
            shard
                .stats
                .on_search(took, result.is_err(), fetched, &scope.stats_groups);
            search_pool.note_inline();
        });
        result
    }

    fn search_scope_inner(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<EngineSearchResult> {
        scope.for_each_shard(|shard| {
            shard.search_total.fetch_add(1, Ordering::Relaxed);
        });
        let started = std::time::Instant::now();
        let (mut answer, context) = crate::request_phases::run(
            &self.request_stats,
            crate::request_phases::Phase::Query,
            || self.query_scope(scope, request, sec, force_shard_doc),
        )?;
        // Every group carries the same window.
        let (from, size) = context
            .groups
            .first()
            .map_or((0, 0), |g| (g.request.from, g.request.size));
        let page: Vec<Candidate> = answer.hits.drain(..).skip(from).take(size).collect();
        let hits = crate::request_phases::run(
            &self.request_stats,
            crate::request_phases::Phase::Fetch,
            || self.fetch_scope(scope, &context, page, sec),
        )?;
        let max_score = context
            .groups
            .first()
            .and_then(|g| g.request.shown_max_score(answer.max_score));
        let mut response = SearchResponse {
            took_ms: started.elapsed().as_millis() as u64,
            timed_out: answer.timed_out,
            total_hits: answer.total_hits,
            max_score,
            hits,
            rag_answer: None,
        };
        let mut hit_indices = Vec::with_capacity(response.hits.len());
        for hit in &mut response.hits {
            let name = scope.index_of_segment(hit.segment_index);
            name.clone_into(&mut hit.index);
            hit_indices.push(name.to_owned());
        }
        Ok(EngineSearchResult {
            response,
            hit_indices,
            shards_total: self.shard_total_of(&scope.resolved),
            aggregations_json: None,
            pipeline_telemetry: None,
            profile: None,
            hit_extras: Vec::new(),
            terminated_early: None,
            omit_hit_id: false,
            suggest_json: None,
            failures: Vec::new(),
            shards_skipped: 0,
            num_reduce_phases: 1,
            shards_unavailable: 0,
        })
    }

    /// The query step over the segments of `scope`: the best hits without reading them. Whoever
    /// runs the fetch step keeps `scope` alive until then, which keeps its segments.
    fn query_scope(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<(QueryAnswer, QueryContext)> {
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let group_count = scope.group_count();
        let mut groups = Vec::with_capacity(group_count.max(1));
        if group_count == 0 {
            groups.push(quorix_search::SearchGroup {
                segments: 0..0,
                request: request.clone(),
            });
        } else {
            let cache_templates = group_count > scope.indices.len();
            let mut per_target_req: Vec<Option<SearchRequest>> = if cache_templates {
                vec![None; scope.indices.len()]
            } else {
                Vec::new()
            };
            let local_bases: Vec<u32> = if !scope.shard_bases.is_empty() {
                scope
                    .indices
                    .iter()
                    .map(|name| scope.shard_bases.get(name).copied().unwrap_or(0))
                    .collect()
            } else {
                let state = self.store.current_state();
                let mut acc = 0u32;
                scope
                    .indices
                    .iter()
                    .map(|name| {
                        let base = acc;
                        let units = state
                            .index_by_name(name)
                            .map_or(1, |meta| self.unit_count_for(meta));
                        acc = acc.saturating_add(units);
                        base
                    })
                    .collect()
            };
            for group in 0..group_count {
                let target = scope.group_target(group);
                let mut req = if cache_templates && let Some(template) = &per_target_req[target] {
                    template.clone()
                } else {
                    let mut req =
                        self.request_for_target(scope, target, request, &analyzers, sec)?;
                    let target_mapping = scope
                        .snapshot
                        .shards
                        .get(target)
                        .map(|s| s.mapping_snapshot.load());
                    let target_analyzers = scope
                        .indices
                        .get(target)
                        .map(|n| self.analyzers_for_index(n));
                    req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                        &req.query,
                        target_mapping.as_deref().map(|v| &**v),
                        target_analyzers.as_deref(),
                        target == 0,
                    )?;
                    req.counted_segments = quorix_search::CountedSegments(scope.counted.clone());
                    for clause in &mut req.rescore {
                        clause.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                            &clause.query,
                            target_mapping.as_deref().map(|v| &**v),
                            target_analyzers.as_deref(),
                            false,
                        )?;
                    }
                    if cache_templates {
                        per_target_req[target] = Some(req.clone());
                    }
                    req
                };
                let shard_num = scope.group_shard(group).map_or(0, |s| s.key.shard);
                req.shard_ordinal = local_bases
                    .get(target)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(shard_num);
                groups.push(quorix_search::SearchGroup {
                    segments: scope.group_segment_range(group),
                    request: req,
                });
            }
        }
        let (answer, state) = self.coordinator.query(
            &scope.snapshot.segments,
            &groups,
            &analyzers,
            sec,
            CancellationToken::new(),
            force_shard_doc,
        )?;
        let context = QueryContext {
            groups,
            analyzers,
            state,
            force_shard_doc,
        };
        Ok((answer, context))
    }

    /// The fetch step: reads `hits` of [`Self::query_scope`] over the same `scope`.
    fn fetch_scope(
        &self,
        scope: &SearchScope,
        context: &QueryContext,
        hits: Vec<Candidate>,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<SearchHitDocument>> {
        self.coordinator.fetch(
            &scope.snapshot.segments,
            &context.groups,
            &context.state,
            hits,
            &context.analyzers,
            sec,
            context.force_shard_doc,
        )
    }

    /// Explains how the query of `request` scores each `(segment_index, doc_id)` of `scope`.
    pub(crate) fn explain_search_hits(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        docs: &[(usize, u32)],
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<quorix_search::ScoreExplanation>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        if !request.derived.is_empty() {
            let wrapped = self.with_derived_overlays(Arc::new(scope.clone()), &request.derived);
            let mut inner = request.clone();
            inner.derived.clear();
            return self.explain_search_hits(&wrapped, &inner, docs, sec);
        }
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let mut req = self.request_for_target(scope, 0, request, &analyzers, sec)?;
        let target_mapping = scope
            .snapshot
            .shards
            .first()
            .map(|s| s.mapping_snapshot.load());
        req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
            &req.query,
            target_mapping.as_deref().map(|v| &**v),
            Some(&analyzers),
            true,
        )?;
        let seg_refs: Vec<&dyn SegmentReader> =
            scope.snapshot.segments.iter().map(AsRef::as_ref).collect();
        let plan = quorix_query::PreparedShardPlan::prepare_unfolded(
            &req.query, &seg_refs, &seg_refs, sec, &analyzers, req.bm25,
        )?;
        let cancel = CancellationToken::new();
        let mut scores = vec![None; docs.len()];
        let mut windows: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (pos, &(seg_idx, doc_id)) in docs.iter().enumerate() {
            windows
                .entry((seg_idx, doc_id as usize / quorix_query::MICRO_BATCH_DOCS))
                .or_default()
                .push(pos);
        }
        for ((seg_idx, window), positions) in windows {
            let Some(segment) = scope.snapshot.segments.get(seg_idx) else {
                continue;
            };
            plan.eval_segment_window_range_public(
                segment.as_ref(),
                seg_idx,
                window,
                window + 1,
                sec,
                &analyzers,
                &cancel,
                true,
                |_base_doc, mask, window_scores| {
                    for &pos in &positions {
                        let rel = docs[pos].1 as usize % quorix_query::MICRO_BATCH_DOCS;
                        if mask.is_set(rel) {
                            scores[pos] = Some(window_scores.0[rel]);
                        }
                    }
                    Ok(())
                },
            )?;
        }
        Ok(docs
            .iter()
            .zip(scores)
            .map(|(&(seg_idx, doc_id), score)| {
                quorix_search::explain_document(
                    &plan,
                    scope.snapshot.segments[seg_idx].as_ref(),
                    doc_id,
                    score,
                    None,
                    sec,
                    &analyzers,
                )
            })
            .collect())
    }

    /// The phase times of the searches this node received.
    pub fn request_stats(&self) -> &crate::request_phases::RequestStats {
        &self.request_stats
    }

    /// Whether a search tells the time of its phases when the request does not say.
    pub(crate) fn default_phase_took(&self) -> bool {
        self.cluster_setting("search.phase_took_enabled").as_deref() == Some("true")
    }

    /// Makes this node answer the query and fetch steps of searches of other nodes.
    pub fn enable_search_steps(&self) {
        self.node_steps_enabled.store(true, Ordering::Release);
    }

    pub(crate) fn search_steps_enabled(&self) -> bool {
        self.node_steps_enabled.load(Ordering::Acquire)
    }

    /// Frees the search and SQL/PPL scan contexts whose keep-alive has passed.
    pub fn sweep_search_steps(&self) {
        let now = std::time::Instant::now();
        self.node_steps.sweep(now);
        self.remote_scroll_contexts.sweep(now);
        self.remote_pit_contexts.sweep(now);
        self.sql_scan_steps.sweep(now);
    }

    /// Returns the coordinator-held multi-cluster scroll context table.
    pub(crate) fn remote_scroll_contexts(
        &self,
    ) -> &crate::remote_search::Contexts<
        Arc<tokio::sync::Mutex<crate::remote_clusters::RemoteScrollState>>,
    > {
        &self.remote_scroll_contexts
    }

    /// Returns the number of open coordinator-held multi-cluster scroll buffers.
    #[must_use]
    pub fn remote_scroll_context_count(&self) -> usize {
        self.remote_scroll_contexts.len()
    }

    /// Returns the coordinator-held remote PIT owner record table.
    pub(crate) fn remote_pit_contexts(
        &self,
    ) -> &crate::remote_search::Contexts<crate::remote_clusters::RemotePitState> {
        &self.remote_pit_contexts
    }

    /// Returns the number of open coordinator-held remote PIT owner records.
    #[must_use]
    pub fn remote_pit_context_count(&self) -> usize {
        self.remote_pit_contexts.len()
    }

    /// How long the context of a query step waits for its fetch step.
    pub(crate) fn search_step_keep_alive(&self) -> std::time::Duration {
        let millis = self
            .cluster_setting("search.default_keep_alive")
            .and_then(|raw| parse_time_value_ms("search.default_keep_alive", &raw).ok())
            .filter(|&millis| millis > 0)
            .unwrap_or(300_000);
        std::time::Duration::from_millis(millis)
    }

    /// Collects DFS field/term needs and local statistics across all indices of `scope`.
    pub(crate) fn dfs_step(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        post_filter: Option<&Query>,
        sec: &SecurityContext,
    ) -> QuorixResult<(quorix_query::GlobalDfsStats, crate::remote_search::DfsNeeds)> {
        let mut request = request.clone();
        let mut scope = Arc::new(scope.clone());
        if !request.derived.is_empty() {
            scope = self.with_derived_overlays(scope, &request.derived);
            request.derived.clear();
        }
        if let Some(pf) = post_filter {
            request.query = Query::Bool(BoolQuery {
                must: vec![request.query.clone()],
                filter: vec![pf.clone()],
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: 1.0,
            });
        }
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let mut fields = std::collections::BTreeSet::new();
        let mut terms = std::collections::BTreeSet::new();
        for position in 0..scope.indices.len().max(1) {
            let mut req = self.request_for_target(&scope, position, &request, &analyzers, sec)?;
            let target_mapping = scope
                .snapshot
                .shards
                .get(position)
                .map(|s| s.mapping_snapshot.load());
            req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                &req.query,
                target_mapping.as_deref().map(|v| &**v),
                scope
                    .indices
                    .get(position)
                    .map(|n| self.analyzers_for_index(n))
                    .as_deref(),
                false,
            )?;
            let range = scope.segment_range(position);
            let (group_fields, group_terms) = self.coordinator.collect_dfs_needs(
                &scope.snapshot.segments[range],
                &req,
                &analyzers,
                sec,
            )?;
            fields.extend(group_fields);
            terms.extend(group_terms);
        }
        let field_list: Vec<String> = fields.into_iter().collect();
        let term_list: Vec<(String, Vec<u8>)> = terms.into_iter().collect();
        let seg_refs: Vec<&dyn SegmentReader> =
            scope.snapshot.segments.iter().map(Arc::as_ref).collect();
        let stats = quorix_query::GlobalDfsStats::collect_from_segments(
            &seg_refs,
            sec,
            &field_list,
            &term_list,
            true,
        )?;
        Ok((
            stats,
            crate::remote_search::DfsNeeds {
                fields: field_list,
                terms: term_list,
            },
        ))
    }

    /// Collects local statistics only for the requested `needs` without adding `max_doc` or
    /// `root_doc_count` (used for the follow-up DFS fill round).
    pub(crate) fn dfs_fill_step(
        &self,
        scope: &SearchScope,
        needs: &crate::remote_search::DfsNeeds,
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_query::GlobalDfsStats> {
        let seg_refs: Vec<&dyn SegmentReader> =
            scope.snapshot.segments.iter().map(Arc::as_ref).collect();
        quorix_query::GlobalDfsStats::collect_from_segments(
            &seg_refs,
            sec,
            &needs.fields,
            &needs.terms,
            false,
        )
    }

    /// The query step of a search that another node received: like
    /// [`Self::search_scope_with_aggs`] without aggregations and without reading the hits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn query_step(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        post_filter: Option<&Query>,
        sec: &SecurityContext,
        several: bool,
        scroll: bool,
        global_stats: Option<Arc<quorix_query::GlobalDfsStats>>,
        hybrid_fetch_depth: Option<usize>,
    ) -> QuorixResult<QueryStepRun> {
        let mut request = request.clone();
        request.global_stats = global_stats;
        let mut scope = Arc::new(scope.clone());
        if !request.derived.is_empty() {
            scope = self.with_derived_overlays(scope, &request.derived);
            request.derived.clear();
        }
        if let Some(pf) = post_filter {
            request.query = Query::Bool(BoolQuery {
                must: vec![request.query.clone()],
                filter: vec![pf.clone()],
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: 1.0,
            });
        }
        scope.for_each_shard(|shard| {
            shard.search_total.fetch_add(1, Ordering::Relaxed);
        });
        let started = std::time::Instant::now();
        if let Some(fetch_depth) = hybrid_fetch_depth {
            let analyzers = self.analyzers_for_targets(&scope.indices);
            let group_count = scope.group_count();
            let mut groups = Vec::with_capacity(group_count.max(1));
            if group_count == 0 {
                groups.push(quorix_search::SearchGroup {
                    segments: 0..0,
                    request: request.clone(),
                });
            } else {
                let cache_templates = group_count > scope.indices.len();
                let mut per_target_req: Vec<Option<SearchRequest>> = if cache_templates {
                    vec![None; scope.indices.len()]
                } else {
                    Vec::new()
                };
                for group in 0..group_count {
                    let target = scope.group_target(group);
                    let req = if cache_templates && let Some(template) = &per_target_req[target] {
                        template.clone()
                    } else {
                        let mut req =
                            self.request_for_target(&scope, target, &request, &analyzers, sec)?;
                        let target_mapping = scope
                            .snapshot
                            .shards
                            .get(target)
                            .map(|s| s.mapping_snapshot.load());
                        req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                            &req.query,
                            target_mapping.as_deref().map(|v| &**v),
                            scope
                                .indices
                                .get(target)
                                .map(|n| self.analyzers_for_index(n))
                                .as_deref(),
                            target == 0,
                        )?;
                        if cache_templates {
                            per_target_req[target] = Some(req.clone());
                        }
                        req
                    };
                    groups.push(quorix_search::SearchGroup {
                        segments: scope.group_segment_range(group),
                        request: req,
                    });
                }
            }
            let result = self.coordinator.query_hybrid(
                &scope.snapshot.segments,
                &groups,
                &analyzers,
                sec,
                CancellationToken::new(),
                fetch_depth,
            );
            let took = started.elapsed();
            let search_pool = self.pools().pool(PoolKind::Search);
            scope.for_each_shard(|shard| {
                shard
                    .stats
                    .on_search(took, result.is_err(), false, &scope.stats_groups);
                search_pool.note_inline();
            });
            let (mut candidates, subqueries, state) = result?;
            if several && let [group] = groups.as_slice() {
                quorix_search::unscale_candidates(&mut candidates, &group.request);
            }
            let mut candidate_groups: Vec<Option<Vec<u8>>> = vec![None; candidates.len()];
            for (idx, cand) in candidates.iter().enumerate() {
                let g = cand.doc.group as usize;
                let field = groups
                    .get(g)
                    .and_then(|grp| grp.request.collapse.as_deref());
                if let Some(field) = field {
                    candidate_groups[idx] = Some(quorix_search::collapse_group(
                        &scope.snapshot.segments,
                        &cand.doc,
                        field,
                        sec,
                    )?);
                }
            }
            let mut seen_meta: hashbrown::HashSet<u32> =
                hashbrown::HashSet::with_capacity(candidates.len());
            let hybrid_subqueries = subqueries
                .into_iter()
                .map(|list| {
                    list.into_iter()
                        .map(|h| {
                            let (sort, group) = if seen_meta.insert(h.candidate) {
                                let cand = candidates.get(h.candidate as usize);
                                (
                                    cand.map(|c| c.sort_keys.iter().map(Into::into).collect())
                                        .unwrap_or_default(),
                                    candidate_groups
                                        .get(h.candidate as usize)
                                        .and_then(Clone::clone),
                                )
                            } else {
                                (Vec::new(), None)
                            };
                            crate::remote_search::HybridSubHit {
                                index: scope
                                    .indices
                                    .get(scope.group_target(h.group as usize))
                                    .cloned()
                                    .unwrap_or_default(),
                                shard: scope
                                    .group_shard(h.group as usize)
                                    .map_or(0, |s| s.key.shard),
                                score: h.score.to_bits(),
                                candidate: h.candidate,
                                sort,
                                group,
                            }
                        })
                        .collect()
                })
                .collect();
            let hybrid_total_hits = state.hybrid_total_hits().unwrap_or(TotalHits {
                value: 0,
                relation: TotalHitsRelation::Eq,
            });
            let context = QueryContext {
                groups,
                analyzers,
                state,
                force_shard_doc: scroll,
            };
            return Ok(QueryStepRun {
                scope,
                context,
                candidates,
                hits: Vec::new(),
                total_hits: hybrid_total_hits,
                max_score: None,
                timed_out: false,
                positions: Vec::new(),
                hybrid_subqueries: Some(hybrid_subqueries),
            });
        }
        let result = self.query_scope(&scope, &request, sec, scroll);
        let took = started.elapsed();
        let search_pool = self.pools().pool(PoolKind::Search);
        scope.for_each_shard(|shard| {
            shard
                .stats
                .on_search(took, result.is_err(), false, &scope.stats_groups);
            search_pool.note_inline();
        });
        let (mut answer, context) = result?;
        // Taken before the values are changed for showing: the segments compare these.
        let positions = if scroll {
            answer.hits.iter().map(|h| h.sort_keys.clone()).collect()
        } else {
            Vec::new()
        };
        // With one index here the query step does not know that the search has several.
        if several && let [group] = context.groups.as_slice() {
            quorix_search::unscale_candidates(&mut answer.hits, &group.request);
        }
        let mut hits = Vec::with_capacity(answer.hits.len());
        for hit in &answer.hits {
            let group = hit.doc.group as usize;
            let field = context
                .groups
                .get(group)
                .and_then(|g| g.request.collapse.as_deref());
            let value = match field {
                Some(field) => Some(quorix_search::collapse_group(
                    &scope.snapshot.segments,
                    &hit.doc,
                    field,
                    sec,
                )?),
                None => None,
            };
            hits.push(crate::remote_search::WireHit {
                index: scope
                    .indices
                    .get(scope.group_target(group))
                    .cloned()
                    .unwrap_or_default(),
                shard: scope.group_shard(group).map_or(0, |s| s.key.shard),
                score: hit.score.to_bits(),
                sort: hit.sort_keys.iter().map(Into::into).collect(),
                group: value,
            });
        }
        let max_score = context
            .groups
            .first()
            .and_then(|g| g.request.shown_max_score(answer.max_score));
        Ok(QueryStepRun {
            scope,
            context,
            candidates: answer.hits,
            hits,
            total_hits: answer.total_hits,
            max_score,
            timed_out: answer.timed_out,
            positions,
            hybrid_subqueries: None,
        })
    }

    /// Reads hits of a [`Self::query_step`], in the order given.
    pub(crate) fn fetch_step(
        &self,
        scope: &SearchScope,
        context: &QueryContext,
        page: Vec<Candidate>,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineSearchResult> {
        let mut hits = self.fetch_scope(scope, context, page, sec)?;
        let mut hit_indices = Vec::with_capacity(hits.len());
        for hit in &mut hits {
            let name = scope.index_of_segment(hit.segment_index);
            name.clone_into(&mut hit.index);
            hit_indices.push(name.to_owned());
        }
        Ok(EngineSearchResult {
            response: SearchResponse {
                took_ms: 0,
                timed_out: false,
                total_hits: TotalHits {
                    value: 0,
                    relation: TotalHitsRelation::Eq,
                },
                max_score: None,
                hits,
                rag_answer: None,
            },
            hit_indices,
            shards_total: self.shard_total_of(&scope.resolved),
            aggregations_json: None,
            pipeline_telemetry: None,
            profile: None,
            hit_extras: Vec::new(),
            terminated_early: None,
            omit_hit_id: false,
            suggest_json: None,
            failures: Vec::new(),
            shards_skipped: 0,
            num_reduce_phases: 1,
            shards_unavailable: 0,
        })
    }

    /// Runs aggregations over `scope`: on split scopes with partial-aggregation support, each
    /// shard unit collects its own `shard_size` partial state before reducing and finalizing.
    fn execute_scope_aggs(
        &self,
        scope: &SearchScope,
        tree: &quorix_agg::AggTree,
        sec: &SecurityContext,
        breakers: &CircuitBreakerRegistry,
        matches: Option<&quorix_agg::MatchSource>,
        score_of: impl Fn(usize, u32) -> f32 + Sync,
    ) -> QuorixResult<BTreeMap<String, quorix_agg::AggResult>> {
        let TargetSnapshot {
            segments,
            owners,
            shards,
            ..
        } = scope.snapshot.as_ref();
        if (scope.has_unit_groups() || scope.indices.len() > 1)
            && quorix_agg::supports_partial(tree).is_ok()
        {
            let unit_grouping = scope
                .has_unit_groups()
                .then(|| scope.unit_owners_and_names());
            let (agg_owners, agg_names): (&[usize], &[String]) = match &unit_grouping {
                Some((unit_owners, unit_names)) => (unit_owners.as_slice(), unit_names.as_slice()),
                None => (owners.as_slice(), scope.indices.as_slice()),
            };
            let partial = quorix_agg::execute_partial(
                tree,
                segments,
                sec,
                Some(breakers),
                agg_owners,
                agg_names,
                matches,
                score_of,
            )?;
            let declared = declared_fields(shards, sec);
            let declared = (!declared.is_empty()).then_some(&declared);
            return quorix_agg::finalize(partial, tree, Some(breakers), declared);
        }
        if scope.indices.len() > 1 || quorix_agg::needs_index_names(tree) {
            return quorix_agg::execute_aggs_per_index(
                tree,
                segments,
                sec,
                Some(breakers),
                owners,
                &scope.indices,
                matches,
                score_of,
            );
        }
        match matches {
            Some(match_source) => quorix_agg::execute_aggs_with_matches_and_scores(
                tree,
                segments,
                sec,
                Some(breakers),
                match_source,
                score_of,
            ),
            None => quorix_agg::execute_aggs(tree, segments, sec, Some(breakers)),
        }
    }

    /// Executes a search over `scope` with optional aggregations and `post_filter`, enforcing
    /// `search.max_buckets` and request/aggregation circuit breaker accounting.
    ///
    /// `post_filter` filters returned hits only: aggregations run over the documents matched by
    /// `request.query` (plus any alias filters).
    pub fn search_scope_with_aggs(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        aggs: Option<&quorix_agg::AggTree>,
        post_filter: Option<&Query>,
        sec: &SecurityContext,
        force_shard_doc: bool,
    ) -> QuorixResult<EngineSearchResult> {
        if !request.derived.is_empty() {
            let wrapped = self.with_derived_overlays(Arc::new(scope.clone()), &request.derived);
            let mut inner = request.clone();
            inner.derived.clear();
            return self.search_scope_with_aggs(
                &wrapped,
                &inner,
                aggs,
                post_filter,
                sec,
                force_shard_doc,
            );
        }
        let resolved = &scope.resolved;
        let TargetSnapshot {
            segments,
            owners,
            shards,
            del_gens,
            ..
        } = scope.snapshot.as_ref();
        let max_buckets = self.max_buckets();
        if let Some(tree) = aggs
            && !tree.is_empty()
        {
            let declared = declared_bucket_count(tree);
            if declared > max_buckets {
                return Err(too_many_buckets_error(max_buckets, declared));
            }
        }
        // Fast path for filtered `size: 0` aggregation queries with no `post_filter`:
        // evaluate segment queries ONCE, derive `total_hits` directly, and only collect
        // per-doc scores when the aggregation tree actually consumes scores.
        if let Some(tree) = aggs
            && !tree.is_empty()
            && request.size == 0
            && post_filter.is_none()
        {
            let started = Instant::now();
            let breakers = self.breaker_registry();
            let tree = &self.agg_tree_of_scope(scope, tree, &request.derived, sec)?;
            let needs_scores = agg_tree_needs_scores(tree);

            let (per_target_queries, all_match_all) =
                self.queries_of_scope(scope, &request.query, needs_scores, sec)?;

            let mut total_matched = 0u64;
            let agg_results = if segments.is_empty() {
                quorix_agg::execute_aggs_without_documents(
                    tree,
                    sec,
                    Some(&breakers),
                    &resolved.indices,
                    &declared_fields(shards, sec),
                )?
            } else if all_match_all && !resolved.has_any_filter() {
                for segment in segments {
                    total_matched = total_matched.saturating_add(u64::from(
                        quorix_common::BitsetView::count_ones(&segment.effective_live_docs(sec)),
                    ));
                }
                let results =
                    self.execute_scope_aggs(scope, tree, sec, &breakers, None, |_, _| 1.0)?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            } else {
                let analyzers = self.analyzers_for_targets(&resolved.indices);
                let (per_seg_docs, per_seg_scores) = self.eval_scope_filter_docs(
                    scope,
                    segments,
                    del_gens,
                    owners,
                    &per_target_queries,
                    &analyzers,
                    sec,
                    needs_scores,
                )?;
                for (matches, segment) in per_seg_docs.iter().zip(segments.iter()) {
                    total_matched = total_matched
                        .saturating_add(matches.count_live(&segment.effective_live_docs(sec)));
                }
                let match_source = quorix_agg::MatchSource::new(per_seg_docs);

                let score_of = |seg_idx: usize, doc_id: u32| -> f32 {
                    if !needs_scores {
                        return 0.0;
                    }
                    per_seg_scores
                        .get(seg_idx)
                        .and_then(|m| m.get(&doc_id).copied())
                        .unwrap_or(0.0)
                };
                let results = self.execute_scope_aggs(
                    scope,
                    tree,
                    sec,
                    &breakers,
                    Some(&match_source),
                    score_of,
                )?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            };

            let (total_value, total_relation) = match request.track_total_hits {
                quorix_query::TrackTotalHits::Accurate => (total_matched, TotalHitsRelation::Eq),
                quorix_query::TrackTotalHits::Count(limit) if total_matched > limit => {
                    (limit, TotalHitsRelation::Gte)
                }
                quorix_query::TrackTotalHits::Count(_) => (total_matched, TotalHitsRelation::Eq),
            };
            let json = quorix_agg::format_aggregations_json_with_meta(&agg_results, tree).map_err(
                |err| QuorixError::Internal {
                    reason: format!("failed to serialize aggregations response: {err}"),
                    caused_by: None,
                },
            )?;
            return Ok(EngineSearchResult {
                response: SearchResponse {
                    took_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    timed_out: false,
                    total_hits: TotalHits {
                        value: total_value,
                        relation: total_relation,
                    },
                    max_score: None,
                    hits: Vec::new(),
                    rag_answer: None,
                },
                hit_indices: Vec::new(),
                shards_total: self.shard_total_of(resolved),
                aggregations_json: Some(json),
                pipeline_telemetry: None,
                profile: None,
                hit_extras: Vec::new(),
                terminated_early: None,
                omit_hit_id: false,
                suggest_json: None,
                failures: Vec::new(),
                shards_skipped: 0,
                num_reduce_phases: 1,
                shards_unavailable: 0,
            });
        }

        let mut hit_request = request.clone();
        if let Some(pf) = post_filter {
            hit_request.query = Query::Bool(BoolQuery {
                must: vec![request.query.clone()],
                filter: vec![pf.clone()],
                should: Vec::new(),
                must_not: Vec::new(),
                minimum_should_match: None,
                boost: 1.0,
            });
        }
        let mut result = self.search_scope(scope, &hit_request, sec, force_shard_doc)?;

        if let Some(tree) = aggs
            && !tree.is_empty()
        {
            let breakers = self.breaker_registry();
            let tree = &self.agg_tree_of_scope(scope, tree, &request.derived, sec)?;
            let needs_scores = agg_tree_needs_scores(tree);

            // Merge request-level and mapped `derived` fields for aggregation evaluation.
            let merged_derived = request.derived.clone();
            let has_derived_agg = !merged_derived.is_empty()
                && tree.aggs.values().any(|spec| {
                    matches!(
                        &spec.kind,
                        quorix_agg::AggKind::Metric(m)
                            if merged_derived.contains_key(m.primary_field())
                    )
                });

            // Rewrite aliases for each target index and combine with any alias filters.
            let mut per_target_queries: Vec<Query> = Vec::with_capacity(resolved.indices.len());
            let mut all_match_all = true;
            for (idx_pos, idx_name) in resolved.indices.iter().enumerate() {
                let filters = resolved.filters_for(idx_name);
                let mut q = if filters.is_empty() {
                    request.query.clone()
                } else {
                    wrap_query_with_alias_filters(&request.query, filters)?
                };
                if !merged_derived.is_empty()
                    && let Some(field_name) =
                        quorix_search::derived::derived_query_field(&q, &merged_derived)
                            .map(str::to_owned)
                    && let Some(spec) = merged_derived.get(&field_name).cloned()
                {
                    let analyzers = self.analyzers_for_targets(&resolved.indices);
                    let mapping_guard = shards.get(idx_pos).map(|s| s.mapping_snapshot.load());
                    let matching_ids = evaluate_derived_query_ids(
                        &segments[scope.segment_range(idx_pos)],
                        mapping_guard.as_deref().map(Arc::as_ref),
                        &field_name,
                        &spec,
                        &q,
                        sec,
                        &analyzers,
                    )?;
                    q = Query::Ids(quorix_query::IdsQuery {
                        values: matching_ids,
                        boost: 1.0,
                    });
                }
                if let Some(shard) = shards.get(idx_pos) {
                    let mapping = shard.mapping_snapshot.load();
                    q = self.resolve_terms_lookups(&q, sec)?;
                    q = rewrite_query_for_index(&q, &mapping)?;
                    self.rewrite_index_field(scope, idx_pos, &mut q, sec)?;
                    if scope.segment_range(idx_pos).is_empty() {
                        check_values_against_mapping(&q, &mapping, sec)?;
                    }
                    q = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                        &q,
                        Some(&mapping),
                        Some(&self.analyzers_for_index(&shard.name)),
                        false,
                    )?;
                } else {
                    q = self.rewrite_neural_for_search(&q, false)?;
                }
                if !matches!(&q, Query::MatchAll(m) if !needs_scores || m.boost.to_bits() == 1.0_f32.to_bits())
                {
                    all_match_all = false;
                }
                per_target_queries.push(q);
            }

            let mut derived_per_seg_docs: Option<Vec<Vec<u32>>> = None;
            let agg_results = if segments.is_empty() {
                quorix_agg::execute_aggs_without_documents(
                    tree,
                    sec,
                    Some(&breakers),
                    &resolved.indices,
                    &declared_fields(shards, sec),
                )?
            } else if all_match_all && !resolved.has_any_filter() && !has_derived_agg {
                let results =
                    self.execute_scope_aggs(scope, tree, sec, &breakers, None, |_, _| 1.0)?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            } else {
                let analyzers = self.analyzers_for_targets(&resolved.indices);
                let (per_seg_docs, per_seg_scores) = self.eval_scope_filter_docs(
                    scope,
                    segments,
                    del_gens,
                    owners,
                    &per_target_queries,
                    &analyzers,
                    sec,
                    needs_scores,
                )?;
                if has_derived_agg {
                    derived_per_seg_docs = Some(
                        per_seg_docs
                            .iter()
                            .zip(segments.iter())
                            .map(|(m, segment)| {
                                let live = segment.effective_live_docs(sec);
                                if m.is_all() {
                                    (0..live.max_doc()).filter(|&d| live.is_live(d)).collect()
                                } else {
                                    m.doc_ids(live.max_doc()).into_owned()
                                }
                            })
                            .collect(),
                    );
                }
                let match_source = quorix_agg::MatchSource::new(per_seg_docs);

                let score_of = |seg_idx: usize, doc_id: u32| -> f32 {
                    if !needs_scores {
                        return 0.0;
                    }
                    per_seg_scores
                        .get(seg_idx)
                        .and_then(|m| m.get(&doc_id).copied())
                        .unwrap_or(0.0)
                };
                let results = self.execute_scope_aggs(
                    scope,
                    tree,
                    sec,
                    &breakers,
                    Some(&match_source),
                    score_of,
                )?;
                enforce_returned_bucket_limit(&results, max_buckets)?;
                results
            };

            let mut json = quorix_agg::format_aggregations_json_with_meta(&agg_results, tree)
                .map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize aggregations response: {err}"),
                    caused_by: None,
                })?;
            if has_derived_agg
                && let Some(ref per_seg_docs) = derived_per_seg_docs
                && let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&json)
                && let Some(obj) = val.as_object_mut()
            {
                for (agg_name, agg_spec) in &tree.aggs {
                    let quorix_agg::AggKind::Metric(metric) = &agg_spec.kind else {
                        continue;
                    };
                    let field_name = metric.primary_field();
                    let Some(derived_spec) = merged_derived.get(field_name) else {
                        continue;
                    };
                    let mut total_count = 0u64;
                    let mut total_sum = 0.0f64;
                    let mut total_min: Option<f64> = None;
                    let mut total_max: Option<f64> = None;
                    for (seg_idx, seg) in segments.iter().enumerate() {
                        let Some(docs) = per_seg_docs.get(seg_idx) else {
                            continue;
                        };
                        if docs.is_empty() {
                            continue;
                        }
                        if let Ok(stats) = quorix_search::derived::agg_derived_stats(
                            seg.as_ref(),
                            docs,
                            field_name,
                            derived_spec,
                            sec,
                        ) {
                            total_count += stats.count;
                            total_sum += stats.sum;
                            if let Some(mn) = stats.min {
                                total_min = Some(total_min.map_or(mn, |c| c.min(mn)));
                            }
                            if let Some(mx) = stats.max {
                                total_max = Some(total_max.map_or(mx, |c| c.max(mx)));
                            }
                        }
                    }
                    let avg = (total_count > 0).then(|| total_sum / (total_count as f64));
                    let replacement = match metric {
                        quorix_agg::MetricAggSpec::Avg(_) => {
                            Some(serde_json::json!({ "value": avg }))
                        }
                        quorix_agg::MetricAggSpec::Sum(_) => {
                            Some(serde_json::json!({ "value": total_sum }))
                        }
                        quorix_agg::MetricAggSpec::Min(_) => {
                            Some(serde_json::json!({ "value": total_min }))
                        }
                        quorix_agg::MetricAggSpec::Max(_) => {
                            Some(serde_json::json!({ "value": total_max }))
                        }
                        quorix_agg::MetricAggSpec::ValueCount(_) => {
                            Some(serde_json::json!({ "value": total_count }))
                        }
                        quorix_agg::MetricAggSpec::Stats(_) => Some(serde_json::json!({
                            "count": total_count,
                            "min": total_min,
                            "max": total_max,
                            "avg": avg,
                            "sum": total_sum
                        })),
                        _ => None,
                    };
                    if let Some(rep) = replacement {
                        obj.insert(agg_name.clone(), rep);
                    }
                }
                json = quorix_agg::write_in_order_of(&json, &val).unwrap_or(json);
            }
            result.aggregations_json = Some(json);
        }

        Ok(result)
    }

    /// Populates `hit_extras[idx]["_ignored"]` for any returned hit whose segment stores
    /// `_ignored` doc values. Fast-exits in O(1) per index when `_ignored` is absent.
    pub fn populate_ignored_metadata(
        &self,
        scope: &SearchScope,
        result: &mut EngineSearchResult,
        sec: &SecurityContext,
    ) {
        for (pos, hit) in result.response.hits.iter().enumerate() {
            let Some(segment) = scope.snapshot.segments.get(hit.segment_index) else {
                continue;
            };
            let Some(fid) = segment.field_id_by_name("_ignored", sec) else {
                continue;
            };
            let Some(Ok(terms)) = segment
                .doc_values(fid, sec)
                .map(|dv| dv.doc_terms(hit.doc_id))
            else {
                continue;
            };
            let ignored: Vec<serde_json::Value> = terms
                .into_iter()
                .filter_map(|b| String::from_utf8(b).ok())
                .map(serde_json::Value::String)
                .collect();
            if ignored.is_empty() {
                continue;
            }
            if result.hit_extras.len() <= pos {
                result.hit_extras.resize_with(pos + 1, || None);
            }
            result.hit_extras[pos]
                .get_or_insert_with(serde_json::Map::new)
                .insert("_ignored".to_owned(), serde_json::Value::Array(ignored));
        }
    }

    /// Version, sequence number and primary term of a hit, read from the searched segment.
    #[must_use]
    pub fn hit_version(
        &self,
        scope: &SearchScope,
        hit: &quorix_search::SearchHitDocument,
        sec: &SecurityContext,
    ) -> Option<quorix_index::IdEntry> {
        scope
            .snapshot
            .segments
            .get(hit.segment_index)?
            .id_primary_index(sec)
            .lookup(&hit.id)
    }

    /// Returns the first `limit` matching document `_id`s in segment `doc_id` order
    /// (used to match OpenSearch `terminate_after` semantics when sorting is requested).
    pub fn first_n_matching_ids(
        &self,
        scope: &SearchScope,
        query: &Query,
        limit: usize,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<String>> {
        let resolved = &scope.resolved;
        let TargetSnapshot {
            segments,
            owners,
            shards,
            del_gens,
            ..
        } = scope.snapshot.as_ref();
        let mut per_target_queries = Vec::with_capacity(resolved.indices.len());
        for (idx_pos, idx_name) in resolved.indices.iter().enumerate() {
            let filters = resolved.filters_for(idx_name);
            let mut q = if filters.is_empty() {
                query.clone()
            } else {
                wrap_query_with_alias_filters(query, filters)?
            };
            if let Some(shard) = shards.get(idx_pos) {
                let mapping = shard.mapping_snapshot.load();
                q = self.resolve_terms_lookups(&q, sec)?;
                q = rewrite_query_for_index(&q, &mapping)?;
                self.rewrite_index_field(scope, idx_pos, &mut q, sec)?;
                q = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &q,
                    Some(&mapping),
                    Some(&self.analyzers_for_index(&shard.name)),
                    false,
                )?;
            } else {
                q = self.rewrite_neural_for_search(&q, false)?;
            }
            per_target_queries.push(q);
        }
        let analyzers = self.analyzers_for_targets(&resolved.indices);
        let (per_seg_docs, _) = self.eval_scope_filter_docs(
            scope,
            segments,
            del_gens,
            owners,
            &per_target_queries,
            &analyzers,
            sec,
            false,
        )?;
        let mut out = Vec::with_capacity(limit);
        for (seg_idx, docs) in per_seg_docs.into_iter().enumerate() {
            if out.len() >= limit {
                break;
            }
            let Some(seg) = segments.get(seg_idx) else {
                continue;
            };
            let id_idx = seg.id_primary_index(sec);
            let mut by_doc: HashMap<u32, String> = HashMap::new();
            for (id, entry) in id_idx.iter().flatten() {
                by_doc.insert(entry.doc_id, id.to_owned());
            }
            let max_doc = seg.effective_live_docs(sec).max_doc();
            for &doc_id in docs.doc_ids(max_doc).iter() {
                if out.len() >= limit {
                    break;
                }
                if let Some(id_str) = by_doc.remove(&doc_id) {
                    out.push(id_str);
                }
            }
        }
        Ok(out)
    }

    /// Restricts `scope` to the first `limit` matching documents of each shard unit (or target
    /// index when not split) using per-segment doc-id bitsets (never `_id`), so the same `_id`
    /// under two routings does not collide across units and query scoring is preserved.
    /// Returns `Ok(None)` when no unit exceeded `limit`.
    pub(crate) fn cap_scope_to_first_n_per_unit(
        &self,
        scope: &SearchScope,
        query: &Query,
        limit: usize,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<SearchScope>> {
        let resolved = &scope.resolved;
        let TargetSnapshot {
            segments,
            readers,
            owners,
            shards,
            del_gens,
            rules,
            ..
        } = scope.snapshot.as_ref();
        let mut per_target_queries = Vec::with_capacity(resolved.indices.len());
        for (idx_pos, idx_name) in resolved.indices.iter().enumerate() {
            let filters = resolved.filters_for(idx_name);
            let mut q = if filters.is_empty() {
                query.clone()
            } else {
                wrap_query_with_alias_filters(query, filters)?
            };
            if let Some(shard) = shards.get(idx_pos) {
                let mapping = shard.mapping_snapshot.load();
                q = self.resolve_terms_lookups(&q, sec)?;
                q = rewrite_query_for_index(&q, &mapping)?;
                self.rewrite_index_field(scope, idx_pos, &mut q, sec)?;
                q = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &q,
                    Some(&mapping),
                    Some(&self.analyzers_for_index(&shard.name)),
                    false,
                )?;
            } else {
                q = self.rewrite_neural_for_search(&q, false)?;
            }
            per_target_queries.push(q);
        }
        let analyzers = self.analyzers_for_targets(&resolved.indices);
        let (per_seg_docs, _) = self.eval_scope_filter_docs(
            scope,
            segments,
            del_gens,
            owners,
            &per_target_queries,
            &analyzers,
            sec,
            false,
        )?;
        let mut allowed_per_seg: Vec<Option<Arc<quorix_common::FixedBitset>>> =
            vec![None; segments.len()];
        let mut any_exceeded = false;
        for group in 0..scope.group_count() {
            let range = scope.group_segment_range(group);
            let mut unit_count = 0usize;
            for seg_idx in range {
                let (Some(seg), Some(docs)) = (segments.get(seg_idx), per_seg_docs.get(seg_idx))
                else {
                    continue;
                };
                let max_doc = seg.effective_live_docs(sec).max_doc();
                let mut bits = quorix_common::FixedBitset::new_empty(max_doc);
                for &doc_id in docs.doc_ids(max_doc).iter() {
                    if unit_count >= limit {
                        any_exceeded = true;
                        break;
                    }
                    bits.set(doc_id);
                    unit_count += 1;
                }
                allowed_per_seg[seg_idx] = Some(Arc::new(bits));
            }
        }
        if !any_exceeded {
            return Ok(None);
        }
        let capped_segments: Vec<Arc<dyn SegmentReader>> = readers
            .iter()
            .zip(owners)
            .zip(allowed_per_seg)
            .map(|((reader, &owner), allowed)| {
                let mut rule = rules
                    .get(owner)
                    .map(|r| (**r).clone())
                    .unwrap_or_else(|| sec.clone());
                // `RestrictedSegment` applies `allowed` only when `has_dls()` is true; `bits`
                // already intersected the user's real DLS rule via `eval_scope_filter_docs`.
                rule.dls = quorix_common::DlsFilter::Predicate {
                    expr_hash: 0,
                    raw_query_json: r#"{"match_all":{}}"#.to_owned(),
                    has_user_substitution: true,
                };
                Arc::new(quorix_search::RestrictedSegment::new(
                    reader,
                    Arc::new(rule),
                    allowed,
                )) as Arc<dyn SegmentReader>
            })
            .collect();
        Ok(Some(SearchScope {
            resolved: scope.resolved.clone(),
            snapshot: Arc::new(TargetSnapshot {
                segments: capped_segments,
                ..scope.snapshot.as_ref().clone()
            }),
            request_derived: Arc::clone(&scope.request_derived),
            stats_groups: scope.stats_groups.clone(),
            counted: scope.counted.clone(),
            shard_bases: scope.shard_bases.clone(),
            slice_shards: scope.slice_shards.clone(),
        }))
    }

    /// Runs `request` capped to the first `limit` matching documents of each shard unit using
    /// per-segment doc-id bitsets (never `_id`), so the same `_id` under two routings does not
    /// collide across units. Returns `Ok(None)` when no unit exceeded `limit`.
    pub(crate) fn terminate_after_units(
        &self,
        scope: &SearchScope,
        request: &SearchRequest,
        limit: usize,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<EngineSearchResult>> {
        let Some(capped_scope) =
            self.cap_scope_to_first_n_per_unit(scope, &request.query, limit, sec)?
        else {
            return Ok(None);
        };
        self.search_scope(&capped_scope, request, sec, false)
            .map(Some)
    }

    /// Populates `hit_extras[idx]["matched_queries"]` for named sub-queries (`_name`).
    pub fn populate_matched_queries(
        &self,
        scope: &SearchScope,
        named_queries: &[(String, Query)],
        with_scores: bool,
        result: &mut EngineSearchResult,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        if named_queries.is_empty() || result.response.hits.is_empty() {
            return Ok(());
        }
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let mut matched_per_hit: Vec<Vec<(String, f32)>> =
            vec![Vec::new(); result.response.hits.len()];
        for (target, group) in scope.hits_by_target(&result.response.hits) {
            let Some(shard) = scope.snapshot.shards.get(target) else {
                continue;
            };
            let mapping = shard.mapping_snapshot.load();
            let range = scope.segment_range(target);
            let docs: Vec<(usize, u32)> = group
                .iter()
                .map(|&(_, segment, doc_id)| (segment - range.start, doc_id))
                .collect();
            for (name, query) in named_queries {
                let query = self.resolve_terms_lookups(query, sec)?;
                let mut query = rewrite_query_for_index(&query, &mapping)?;
                self.rewrite_index_field(scope, target, &mut query, sec)?;
                let query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &query,
                    Some(&mapping),
                    scope
                        .indices
                        .get(target)
                        .map(|n| self.analyzers_for_index(n))
                        .as_deref(),
                    false,
                )?;
                let scores = self.coordinator.score_docs(
                    &scope.snapshot.segments[range.clone()],
                    &query,
                    &docs,
                    &analyzers,
                    sec,
                    CancellationToken::new(),
                )?;
                for (&(pos, _, _), score) in group.iter().zip(scores) {
                    if let Some(score) = score {
                        matched_per_hit[pos].push((name.clone(), score));
                    }
                }
            }
        }
        for (idx, names) in matched_per_hit.into_iter().enumerate() {
            if names.is_empty() {
                continue;
            }
            if result.hit_extras.len() <= idx {
                result.hit_extras.resize_with(idx + 1, || None);
            }
            let map = result.hit_extras[idx].get_or_insert_with(serde_json::Map::new);
            map.insert(
                "matched_queries".to_owned(),
                if with_scores {
                    serde_json::Value::Object(
                        names
                            .into_iter()
                            .map(|(name, score)| {
                                // The shortest text of the 32-bit score, as OpenSearch prints it.
                                let number = score
                                    .to_string()
                                    .parse::<f64>()
                                    .ok()
                                    .and_then(serde_json::Number::from_f64)
                                    .map_or(serde_json::Value::Null, serde_json::Value::Number);
                                (name, number)
                            })
                            .collect(),
                    )
                } else {
                    serde_json::Value::Array(
                        names
                            .into_iter()
                            .map(|(name, _)| serde_json::Value::String(name))
                            .collect(),
                    )
                },
            );
        }
        Ok(())
    }

    /// Returns the shared search snapshot context registry (PIT + Scroll).
    #[must_use]
    pub fn search_contexts(&self) -> &Arc<SnapshotContextRegistry> {
        &self.search_contexts
    }

    /// Targets and pinned segments of an open point in time; refreshes its keep-alive.
    pub fn open_pit_scope(
        &self,
        pit: &quorix_search::PitReference,
        sec: &SecurityContext,
    ) -> QuorixResult<Arc<SearchScope>> {
        self.search_contexts
            .checkout_pit_and_refresh(&pit.id, pit.keep_alive.as_deref(), sec)?;
        self.search_contexts
            .pit_attachment(&pit.id)
            .and_then(|a| a.downcast::<SearchScope>().ok())
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "pit".to_owned(),
                resource_id: pit.id.clone(),
                reason: format!("No search context found for id [{}]", pit.id),
            })
    }

    /// Runs the `suggest` section of a search over the segments of `scope` and returns the
    /// structured response, any pre-projected completion `_source` documents (keyed by
    /// `index\0id`), and shard failures.
    pub fn suggest_step(
        &self,
        scope: &SearchScope,
        request: &quorix_search::SuggestRequest,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) -> QuorixResult<(
        crate::remote_search::SuggestStepReply,
        Vec<ShardSearchFailure>,
    )> {
        let labels: Vec<String> = (0..scope.snapshot.segments.len())
            .map(|segment| scope.index_of_segment(segment).to_owned())
            .collect();
        let targets = &scope.indices;
        let analyzers = self.analyzers_for_targets(targets);
        let is_masked = |field: &str| {
            scope
                .snapshot
                .rules
                .iter()
                .any(|rules| rules.masking_rule_for(field).is_some())
        };
        let (response, failures) = if scope.has_unit_groups() {
            let mut responses = Vec::with_capacity(scope.snapshot.units.len());
            let mut unit_failures = Vec::new();
            for unit in &scope.snapshot.units {
                let unit_name = scope.indices[unit.target].clone();
                let segs = &scope.snapshot.segments[unit.segments.clone()];
                let unit_labels = vec![unit_name.clone(); segs.len()];
                let mut part = quorix_search::execute_search_suggest(
                    request,
                    segs,
                    &unit_labels,
                    &analyzers,
                    sec,
                    &|field| {
                        self.field_type_for_targets(std::slice::from_ref(&unit_name), field)
                            .is_some()
                            && !is_masked(field)
                    },
                    &|index, field| self.completion_field_of_index(index, field),
                    &|field| {
                        self.search_analyzer_for_targets(std::slice::from_ref(&unit_name), field)
                    },
                )
                .map_err(|e| match e {
                    QuorixError::ShardFailed { phase, mut failure } => {
                        failure.shard = unit.shard.key.shard;
                        QuorixError::ShardFailed { phase, failure }
                    }
                    other => QuorixError::ShardFailed {
                        phase: "query".to_owned(),
                        failure: Box::new(self.unit_failure(
                            &unit_name,
                            unit.shard.key.shard,
                            other,
                        )),
                    },
                })?;
                unit_failures.extend(
                    std::mem::take(&mut part.shard_failures)
                        .into_iter()
                        .map(|(index, cause)| {
                            self.unit_failure(&index, unit.shard.key.shard, cause)
                        }),
                );
                responses.push(part);
            }
            (
                quorix_search::merge_suggest_responses(request, responses),
                unit_failures,
            )
        } else {
            let resp = quorix_search::execute_search_suggest(
                request,
                &scope.snapshot.segments,
                &labels,
                &analyzers,
                sec,
                &|field| self.field_type_for_targets(targets, field).is_some() && !is_masked(field),
                &|index, field| self.completion_field_of_index(index, field),
                &|field| self.search_analyzer_for_targets(targets, field),
            )
            .map_err(|e| self.suggest_shard_failure(targets, e))?;
            let failures = resp
                .shard_failures
                .iter()
                .map(|(index, cause)| self.shard_failure(index, cause.clone()))
                .collect();
            (resp, failures)
        };
        let mut sources = std::collections::BTreeMap::new();
        if !matches!(source, quorix_search::SourceFilter::None) {
            for (name, entries) in &response.suggest {
                let is_completion = request
                    .suggest
                    .get(name)
                    .and_then(quorix_search::suggester_kind)
                    == Some("completion");
                if !is_completion {
                    continue;
                }
                for entry in entries {
                    for option in &entry.options {
                        if let (Some(index), Some(id)) = (&option.index, &option.id) {
                            let key = format!("{index}\0{id}");
                            if !sources.contains_key(&key)
                                && let Some(bytes) =
                                    self.projected_suggest_source(index, id, source, sec)
                                && let Ok(text) = String::from_utf8(bytes)
                            {
                                sources.insert(key, text);
                            }
                        }
                    }
                }
            }
        }
        Ok((
            crate::remote_search::SuggestStepReply {
                suggest: response.suggest,
                cutoffs: response.phrase_cutoffs,
                sources,
            },
            failures,
        ))
    }

    /// Renders a merged [`quorix_search::SuggestResponse`] using pre-projected completion
    /// `_source` JSON objects produced by the data nodes.
    ///
    /// # Errors
    ///
    /// Returns an error if the output is not valid UTF-8.
    pub fn render_suggest_json(
        request: &quorix_search::SuggestRequest,
        response: &quorix_search::SuggestResponse,
        typed_keys: bool,
        sources: &std::collections::BTreeMap<String, String>,
    ) -> QuorixResult<String> {
        let mut out = Vec::with_capacity(256);
        out.push(b'{');
        for (i, (name, entries)) in response.suggest.iter().enumerate() {
            let kind = request
                .suggest
                .get(name)
                .and_then(quorix_search::suggester_kind)
                .unwrap_or("term");
            if i > 0 {
                out.push(b',');
            }
            let key = if typed_keys {
                format!("{kind}#{name}")
            } else {
                name.clone()
            };
            crate::json_out::write_json_str(&mut out, &key);
            out.extend_from_slice(b":[");
            for (j, entry) in entries.iter().enumerate() {
                if j > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"text\":");
                crate::json_out::write_json_str(&mut out, &entry.text);
                out.extend_from_slice(b",\"offset\":");
                crate::json_out::write_u64(&mut out, entry.offset as u64);
                out.extend_from_slice(b",\"length\":");
                crate::json_out::write_u64(&mut out, entry.length as u64);
                out.extend_from_slice(b",\"options\":[");
                for (k, option) in entry.options.iter().enumerate() {
                    if k > 0 {
                        out.push(b',');
                    }
                    let pre = match (&option.index, &option.id) {
                        (Some(index), Some(id)) => {
                            sources.get(&format!("{index}\0{id}")).map(String::as_bytes)
                        }
                        _ => None,
                    };
                    Self::write_suggest_option_raw(&mut out, kind, option, pre);
                }
                out.extend_from_slice(b"]}");
            }
            out.push(b']');
        }
        out.push(b'}');
        String::from_utf8(out).map_err(|e| QuorixError::Internal {
            reason: format!("suggest response is not valid UTF-8: {e}"),
            caused_by: None,
        })
    }

    fn projected_suggest_source(
        &self,
        index: &str,
        id: &str,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) -> Option<Vec<u8>> {
        let doc = self
            .get_doc_with_security(index, id, false, false, sec)
            .ok()??;
        let projected = match source {
            quorix_search::SourceFilter::Filtered { .. } => {
                quorix_search::SourceProjector::compile(source, &SecurityContext::unrestricted())
                    .ok()
                    .and_then(|p| p.project(&doc.source).ok().flatten())
            }
            _ => Some(doc.source.clone()),
        };
        projected.map(|bytes| bytes.to_vec())
    }

    /// Runs the `suggest` section of a search over the segments of `scope` and renders it as the
    /// JSON object of the response `suggest` member (`typed_keys` prefixes every name with its
    /// suggester type).
    pub fn suggest_json(
        &self,
        scope: &SearchScope,
        request: &quorix_search::SuggestRequest,
        typed_keys: bool,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) -> QuorixResult<(String, Vec<ShardSearchFailure>)> {
        let labels: Vec<String> = (0..scope.snapshot.segments.len())
            .map(|segment| scope.index_of_segment(segment).to_owned())
            .collect();
        self.suggest_over_segments(
            &scope.indices,
            &scope.snapshot.segments,
            &labels,
            request,
            typed_keys,
            source,
            sec,
            &|field| {
                let mut rules = scope.snapshot.rules.iter();
                rules.any(|rules| rules.masking_rule_for(field).is_some())
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn suggest_over_segments(
        &self,
        targets: &[String],
        segments: &[Arc<dyn SegmentReader>],
        labels: &[String],
        request: &quorix_search::SuggestRequest,
        typed_keys: bool,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
        is_masked: &dyn Fn(&str) -> bool,
    ) -> QuorixResult<(String, Vec<ShardSearchFailure>)> {
        let analyzers = self.analyzers_for_targets(targets);
        let response = quorix_search::execute_search_suggest(
            request,
            segments,
            labels,
            &analyzers,
            sec,
            &|field| self.field_type_for_targets(targets, field).is_some() && !is_masked(field),
            &|index, field| self.completion_field_of_index(index, field),
            &|field| self.search_analyzer_for_targets(targets, field),
        )
        .map_err(|e| self.suggest_shard_failure(targets, e))?;
        let mut out = Vec::with_capacity(256);
        out.push(b'{');
        // `suggest` is a BTreeMap, so names come out sorted exactly like OpenSearch orders them.
        for (i, (name, entries)) in response.suggest.iter().enumerate() {
            let kind = request
                .suggest
                .get(name)
                .and_then(quorix_search::suggester_kind)
                .unwrap_or("term");
            if i > 0 {
                out.push(b',');
            }
            let key = if typed_keys {
                format!("{kind}#{name}")
            } else {
                name.clone()
            };
            crate::json_out::write_json_str(&mut out, &key);
            out.extend_from_slice(b":[");
            for (j, entry) in entries.iter().enumerate() {
                if j > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"text\":");
                crate::json_out::write_json_str(&mut out, &entry.text);
                out.extend_from_slice(b",\"offset\":");
                crate::json_out::write_u64(&mut out, entry.offset as u64);
                out.extend_from_slice(b",\"length\":");
                crate::json_out::write_u64(&mut out, entry.length as u64);
                out.extend_from_slice(b",\"options\":[");
                for (k, option) in entry.options.iter().enumerate() {
                    if k > 0 {
                        out.push(b',');
                    }
                    self.write_suggest_option(&mut out, kind, option, source, sec);
                }
                out.extend_from_slice(b"]}");
            }
            out.push(b']');
        }
        out.push(b'}');
        let json = String::from_utf8(out).map_err(|e| QuorixError::Internal {
            reason: format!("suggest response is not valid UTF-8: {e}"),
            caused_by: None,
        })?;
        let failures = response
            .shard_failures
            .into_iter()
            .map(|(index, cause)| self.shard_failure(&index, cause))
            .collect();
        Ok((json, failures))
    }

    /// Writes one suggestion option in the member order OpenSearch uses for its suggester kind.
    fn write_suggest_option(
        &self,
        out: &mut Vec<u8>,
        kind: &str,
        option: &quorix_search::SuggestOption,
        source: &quorix_search::SourceFilter,
        sec: &SecurityContext,
    ) {
        let projected = if kind == "completion"
            && !matches!(source, quorix_search::SourceFilter::None)
            && let (Some(index), Some(id)) = (&option.index, &option.id)
        {
            self.projected_suggest_source(index, id, source, sec)
        } else {
            None
        };
        Self::write_suggest_option_raw(out, kind, option, projected.as_deref());
    }

    /// Writes one suggestion option in the member order OpenSearch uses for its suggester kind,
    /// using pre-projected `_source` bytes when present.
    fn write_suggest_option_raw(
        out: &mut Vec<u8>,
        kind: &str,
        option: &quorix_search::SuggestOption,
        source_bytes: Option<&[u8]>,
    ) {
        use crate::json_out::{write_bool, write_f32, write_json_str, write_u64};
        out.extend_from_slice(b"{\"text\":");
        write_json_str(out, &option.text);
        if kind == "completion" {
            if let Some(index) = &option.index {
                out.extend_from_slice(b",\"_index\":");
                write_json_str(out, index);
            }
            if let Some(id) = &option.id {
                out.extend_from_slice(b",\"_id\":");
                write_json_str(out, id);
            }
            out.extend_from_slice(b",\"_score\":");
            write_f32(out, option.score);
            if let Some(bytes) = source_bytes {
                out.extend_from_slice(b",\"_source\":");
                out.extend_from_slice(bytes);
            }
            if let Some(contexts) = &option.contexts {
                out.extend_from_slice(b",\"contexts\":{");
                for (i, (name, values)) in contexts.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_json_str(out, name);
                    out.extend_from_slice(b":[");
                    for (j, value) in values.iter().enumerate() {
                        if j > 0 {
                            out.push(b',');
                        }
                        write_json_str(out, value);
                    }
                    out.push(b']');
                }
                out.push(b'}');
            }
        } else {
            if let Some(highlighted) = &option.highlighted {
                out.extend_from_slice(b",\"highlighted\":");
                write_json_str(out, highlighted);
            }
            out.extend_from_slice(b",\"score\":");
            write_f32(out, option.score);
            if let Some(freq) = option.freq {
                out.extend_from_slice(b",\"freq\":");
                write_u64(out, freq);
            }
            if let Some(matched) = option.collate_match {
                out.extend_from_slice(b",\"collate_match\":");
                write_bool(out, matched);
            }
        }
        out.push(b'}');
    }

    /// Keeps the segments of `scope` open for the following pages of a scroll search.
    pub(crate) fn register_scroll(
        &self,
        scope: &SearchScope,
        keep_alive: &str,
        cursor: quorix_search::ScrollCursorState,
        sec: &SecurityContext,
    ) -> QuorixResult<String> {
        self.search_contexts.register_scroll(
            Arc::new(scope.snapshot.segments.clone()),
            quorix_search::parse_keep_alive(keep_alive)?,
            cursor,
            sec,
        )
    }

    /// Clears one or more scroll contexts.
    pub fn clear_scroll_ids(
        &self,
        scroll_ids: &[String],
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_search::ClearScrollResponse> {
        quorix_search::clear_scroll(&self.search_contexts, scroll_ids, sec)
    }

    /// Clears every scroll context (`/_search/scroll/_all`).
    pub fn clear_all_scroll_ids(&self) -> quorix_search::ClearScrollResponse {
        quorix_search::clear_all_scrolls(&self.search_contexts)
    }

    /// Creates a point in time that pins the refreshed segments of `resolved`.
    pub fn create_pit_snapshot(
        &self,
        resolved: ResolvedTarget,
        keep_alive: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<CreatePitResponse> {
        let scope = self.open_search_scope(resolved)?;
        let created = quorix_search::create_pit(
            &self.search_contexts,
            scope.indices.clone(),
            scope.snapshot.segments.clone(),
            keep_alive,
            sec,
        )?;
        self.search_contexts
            .attach_to_pit(&created.pit_id, Arc::new(scope));
        Ok(created)
    }

    /// Deletes the specified PIT contexts.
    pub fn delete_pit_ids(
        &self,
        pit_ids: &[String],
        sec: &SecurityContext,
    ) -> QuorixResult<quorix_search::DeletePitResponse> {
        quorix_search::delete_pit(&self.search_contexts, pit_ids, sec)
    }

    /// Deletes every open PIT context (`DELETE /_search/point_in_time/_all`).
    pub fn delete_all_pit_ids(&self) -> quorix_search::DeletePitResponse {
        quorix_search::delete_all_pits(&self.search_contexts)
    }

    /// Lists all open PIT contexts (`GET /_search/point_in_time/_all`).
    pub fn list_pit_snapshots(&self) -> Vec<PitListEntry> {
        quorix_search::list_all_pits(&self.search_contexts).pits
    }

    /// Type of `field` in one index, looking through field aliases.
    fn resolved_field_type(&self, index: &str, field: &str) -> Option<FieldType> {
        let meta = self.index_metadata_from_state(index).ok()?;
        let target = resolve_field_alias(&meta.mapping, field).ok()?;
        Some(meta.mapping.get_field_path(target)?.field_type)
    }

    /// Rejects a `collapse` field whose type OpenSearch cannot collapse on: only keywords and
    /// integral numbers are accepted, a `scaled_float` is not.
    pub fn validate_collapse_field(&self, targets: &[String], field: &str) -> QuorixResult<()> {
        let mut mapped = targets.is_empty();
        let metadata = matches!(
            field,
            "_id" | "_index" | "_routing" | "_seq_no" | "_version" | "_ignored" | "_field_names"
        );
        for target in targets {
            let resolved = self.resolved_field_type(target, field);
            // An object has no type of its own to collapse on, a metadata field a wrong one.
            let Some(field_type) = resolved
                .filter(|t| !matches!(t, FieldType::Object | FieldType::Nested))
                .or_else(|| metadata.then_some(FieldType::Binary))
            else {
                continue;
            };
            mapped = true;
            if !matches!(
                field_type,
                FieldType::Keyword
                    | FieldType::Long
                    | FieldType::Integer
                    | FieldType::Short
                    | FieldType::Byte
                    | FieldType::UnsignedLong
                    | FieldType::Double
                    | FieldType::Float
                    | FieldType::HalfFloat
                    | FieldType::TokenCount
            ) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "unknown type for collapse field `{field}`, only keywords and numbers are accepted"
                    ),
                });
            }
        }
        if mapped {
            Ok(())
        } else {
            Err(QuorixError::IllegalArgument {
                reason: format!("no mapping found for `{field}` in order to collapse on"),
            })
        }
    }

    /// Number of the shard that OpenSearch keeps document `id` of `index` in, without a custom
    /// routing.
    pub(crate) fn shard_of_document(&self, index: &str, id: &str) -> u32 {
        /// Routing slots of an index that can still be split.
        const MIN_ROUTING_SLOTS: u32 = 1_024;
        let shards = self
            .get_index_metadata(index)
            .map_or(1, |meta| meta.settings.number_of_shards.max(1));
        let mut factor = 1;
        while shards.saturating_mul(factor * 2) <= MIN_ROUTING_SLOTS {
            factor *= 2;
        }
        // A split into at least two parts is always possible.
        let factor = factor.max(2);
        quorix_common::calculate_shard_id(id, shards.saturating_mul(factor), factor)
            .map_or(0, |shard| shard.as_u32())
    }

    /// Validates sort clauses against target mappings (unmapped/text fields rejected with 400).
    pub fn validate_sort_specs(
        &self,
        targets: &[String],
        sort: &[quorix_search::SortSpec],
        unmapped_ok: &std::collections::BTreeSet<String>,
    ) -> QuorixResult<()> {
        if sort.is_empty() {
            return Ok(());
        }
        if sort
            .iter()
            .any(|spec| matches!(&spec.field, quorix_search::SortField::Field(name) if name == "_routing"))
        {
            return Err(crate::routing_ops::fielddata_error());
        }
        for spec in sort {
            match &spec.field {
                quorix_search::SortField::Score
                | quorix_search::SortField::Doc
                | quorix_search::SortField::ShardDoc
                | quorix_search::SortField::Script(_) => {}
                quorix_search::SortField::GeoDistance(geo) => {
                    let unsupported = match spec.mode {
                        quorix_search::SortMode::Sum => Some("sum"),
                        quorix_search::SortMode::Avg => Some("avg"),
                        quorix_search::SortMode::Median => Some("median"),
                        _ => None,
                    };
                    if let Some(mode) = unsupported {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "sort_mode [{mode}] isn't supported for sorting by geo distance"
                            ),
                        });
                    }
                    if geo.ignore_unmapped || unmapped_ok.contains(&geo.field) {
                        continue;
                    }
                    let mut found = false;
                    for idx in targets {
                        let Ok(shard) = self.shard(idx) else {
                            continue;
                        };
                        let state = Self::lock(&shard);
                        if let Some(field) = state.metadata.mapping.get_field_path(&geo.field) {
                            found = true;
                            if field.field_type != FieldType::GeoPoint {
                                return Err(QuorixError::IllegalArgument {
                                    reason: format!(
                                        "failed to find geo_point field [{}] in order to sort on _geo_distance",
                                        geo.field
                                    ),
                                });
                            }
                        }
                    }
                    if !found {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "no mapping found for [{}] in order to sort on _geo_distance",
                                geo.field
                            ),
                        });
                    }
                }
                quorix_search::SortField::Field(name) => {
                    if matches!(name.as_str(), "_id" | "_index" | "_seq_no") {
                        continue;
                    }
                    if unmapped_ok.contains(name) && spec.unmapped_type.is_none() {
                        continue;
                    }
                    let mut mapped: Option<FieldType> = None;
                    let mut fielddata = false;
                    for idx in targets {
                        let Ok(shard) = self.shard(idx) else {
                            continue;
                        };
                        let state = Self::lock(&shard);
                        if let Some(field) = state.metadata.mapping.get_field_path(name) {
                            // An object has no values to sort on: it counts as unmapped.
                            if matches!(field.field_type, FieldType::Object | FieldType::Nested) {
                                continue;
                            }
                            mapped = Some(field.field_type);
                            fielddata = quorix_index::field_params(field).fielddata;
                            if fielddata
                                && matches!(
                                    field.field_type,
                                    FieldType::Text
                                        | FieldType::MatchOnlyText
                                        | FieldType::SearchAsYouType
                                )
                            {
                                shard.stats.note_fielddata(name);
                            }
                            break;
                        }
                        // A path below a `flat_object` is a keyword leaf of it.
                        if quorix_index::is_flat_object_ancestor(&state.metadata.mapping, name)
                            .is_some()
                        {
                            mapped = Some(FieldType::Keyword);
                            break;
                        }
                    }
                    if let quorix_search::SortMissing::Custom(missing) = &spec.missing {
                        let type_name = match (&mapped, &spec.unmapped_type) {
                            (Some(kind), _) => Some(kind.as_str().to_owned()),
                            (None, Some(t)) => Some(t.clone()),
                            _ => None,
                        };
                        if let Some(type_name) = type_name {
                            crate::sort_unmapped::check_numeric_missing(&type_name, missing)?;
                        }
                    }
                    if mapped.is_none()
                        && let Some(type_name) = &spec.unmapped_type
                    {
                        crate::sort_unmapped::check_unmapped_type(type_name)?;
                        continue;
                    }
                    if mapped.is_some()
                        && let Some(nested) = &spec.nested
                    {
                        let is_nested = targets.iter().any(|idx| {
                            self.shard(idx).is_ok_and(|shard| {
                                Self::lock(&shard)
                                    .metadata
                                    .mapping
                                    .get_field_path(&nested.path)
                                    .is_some_and(|f| f.field_type == FieldType::Nested)
                            })
                        });
                        if !is_nested {
                            return Err(QuorixError::QueryShard {
                                reason: format!(
                                    "[nested] failed to find nested object under path [{}]",
                                    nested.path
                                ),
                                cause: None,
                            });
                        }
                    }
                    match mapped {
                        None => {
                            return Err(QuorixError::QueryShard {
                                reason: format!(
                                    "No mapping found for [{name}] in order to sort on"
                                ),
                                cause: None,
                            });
                        }
                        Some(
                            FieldType::Text
                            | FieldType::MatchOnlyText
                            | FieldType::SearchAsYouType
                            | FieldType::Semantic,
                        ) if !fielddata => {
                            return Err(QuorixError::IllegalArgument {
                                reason: crate::field_query_checks::no_text_fielddata(name),
                            });
                        }
                        Some(kind @ (FieldType::GeoPoint | FieldType::GeoShape)) => {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "can't sort on {} field without using specific sorting feature, like geo_distance",
                                    kind.as_str()
                                ),
                            });
                        }
                        Some(FieldType::FlatObject) => {
                            return Err(flat_object_root_doc_values_error(name));
                        }
                        Some(kind @ (FieldType::RankFeature | FieldType::RankFeatures)) => {
                            return Err(rank_feature_fielddata_error(kind));
                        }
                        Some(FieldType::Binary) => {
                            return Err(QuorixError::IllegalArgument {
                                reason: "can't sort on binary field".to_owned(),
                            });
                        }
                        Some(FieldType::Completion) => {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "Fielddata is not supported on field [{name}] of type [completion]"
                                ),
                            });
                        }
                        Some(kind) => {
                            let numeric = matches!(
                                kind,
                                FieldType::Long
                                    | FieldType::Integer
                                    | FieldType::Short
                                    | FieldType::Byte
                                    | FieldType::Double
                                    | FieldType::Float
                                    | FieldType::HalfFloat
                                    | FieldType::ScaledFloat
                                    | FieldType::UnsignedLong
                                    | FieldType::Date
                                    | FieldType::DateNanos
                                    | FieldType::Boolean
                            );
                            if let Some(numeric_type) = spec.numeric_type.as_deref() {
                                if !numeric {
                                    return Err(QuorixError::QueryShard {
                                        reason: format!(
                                            "[numeric_type] option cannot be set on a non-numeric field, got {}",
                                            kind.as_str()
                                        ),
                                        cause: None,
                                    });
                                }
                                if numeric_type == "date_nanos"
                                    && !matches!(kind, FieldType::Date | FieldType::DateNanos)
                                {
                                    return Err(QuorixError::IllegalArgument {
                                        reason: "trying to convert a known date time formatter to a nanosecond one, wrong field used?".to_owned(),
                                    });
                                }
                            }
                            if !numeric
                                && matches!(
                                    spec.mode,
                                    quorix_search::SortMode::Sum
                                        | quorix_search::SortMode::Avg
                                        | quorix_search::SortMode::Median
                                )
                            {
                                return Err(QuorixError::QueryShard {
                                    reason:
                                        "we only support AVG, MEDIAN and SUM on number based fields"
                                            .to_owned(),
                                    cause: None,
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Rejects `docvalue_fields` over `text` fields without `fielddata` and over the root of a
    /// `flat_object`.
    pub fn validate_docvalue_fields(
        &self,
        targets: &[String],
        fields: &[quorix_search::DocValueFieldSpec],
    ) -> QuorixResult<()> {
        for spec in fields {
            if spec.field == "_routing" {
                return Err(crate::routing_ops::fielddata_error());
            }
            if spec.field.contains('*') {
                continue;
            }
            if spec.field == "_seq_no"
                && spec
                    .format
                    .as_deref()
                    .is_some_and(|format| format != "use_field_mapping")
            {
                return Err(QuorixError::IllegalArgument {
                    reason: "Field [_seq_no] of type [_seq_no] does not support custom formats"
                        .to_owned(),
                });
            }
            let Some(ft) = self.field_type_for_targets(targets, &spec.field) else {
                continue;
            };
            if matches!(ft, FieldType::Date | FieldType::DateNanos)
                && let Some(format) = spec.format.as_deref()
                && format != "use_field_mapping"
            {
                quorix_index::mapping::date_format_check::validate_date_format(format)
                    .map_err(|reason| QuorixError::IllegalArgument { reason })?;
            }
            match ft {
                FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                    if !self.fielddata_enabled_for_targets(targets, &spec.field) =>
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: crate::field_query_checks::no_text_fielddata(&spec.field),
                    });
                }
                FieldType::FlatObject => {
                    return Err(flat_object_root_doc_values_error(&spec.field));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Lowest value of the numeric index setting `index.<name>` among `targets`; `default` for
    /// indices that do not set it.
    /// Effective `index.max_terms_count` for `targets`.
    #[must_use]
    pub fn max_terms_count(&self, targets: &[String]) -> usize {
        self.index_limit(
            targets,
            "max_terms_count",
            crate::index_settings::DEFAULT_MAX_TERMS_COUNT,
        )
    }

    pub(crate) fn index_limit(&self, targets: &[String], name: &str, default: usize) -> usize {
        targets
            .iter()
            .filter_map(|index| self.index_metadata_from_state(index).ok())
            .map(|meta| crate::index_settings::limit(&meta.settings.extra, name, default))
            .min()
            .unwrap_or(default)
    }

    /// `index.query.default_field` when every index of `targets` sets the same fields.
    pub(crate) fn index_default_fields(&self, targets: &[String]) -> Option<Vec<String>> {
        let mut found: Option<Vec<String>> = None;
        for index in targets {
            let meta = self.index_metadata_from_state(index).ok()?;
            let fields = crate::index_settings::default_fields(&meta.settings.extra)?;
            if found.as_ref().is_some_and(|f| *f != fields) {
                return None;
            }
            found = Some(fields);
        }
        found
    }

    /// Documents can be split into slices by `_id` and by numeric fields with doc values.
    pub fn validate_slice_field(&self, targets: &[String], field: &str) -> QuorixResult<()> {
        if field == "_id" {
            return Ok(());
        }
        for target in targets {
            let Some(field_type) = self.resolved_field_type(target, field) else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("field {field} not found"),
                });
            };
            if !matches!(
                field_type,
                FieldType::Long
                    | FieldType::Integer
                    | FieldType::Short
                    | FieldType::Byte
                    | FieldType::UnsignedLong
                    | FieldType::Double
                    | FieldType::Float
                    | FieldType::HalfFloat
                    | FieldType::ScaledFloat
                    | FieldType::Date
                    | FieldType::DateNanos
                    | FieldType::Boolean
            ) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("cannot load numeric doc values on {field}"),
                });
            }
        }
        Ok(())
    }

    /// Rejects `script_fields` scripts that read `doc[...]` of an unmapped field or of a `text`
    /// field without fielddata; OpenSearch fails these at runtime for every hit.
    pub fn validate_script_fields(
        &self,
        targets: &[String],
        script_fields: &std::collections::BTreeMap<String, quorix_query::ScriptSpec>,
    ) -> QuorixResult<()> {
        if script_fields.is_empty() {
            return Ok(());
        }
        for field in quorix_search::sort::script_fields_doc_references(script_fields)? {
            if field.starts_with('_') || field.contains('*') {
                continue;
            }
            let reason = match self.field_or_flat_leaf_type_for_targets(targets, &field) {
                None => format!("No field found for [{field}] in mapping"),
                Some(FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType)
                    if !self.fielddata_enabled_for_targets(targets, &field) =>
                {
                    format!("Fielddata is disabled on [{field}]")
                }
                Some(_) => continue,
            };
            let spec = script_fields
                .values()
                .find(|spec| spec.source.contains(field.as_str()))
                .or_else(|| script_fields.values().next());
            let (source, lang) =
                spec.map_or(("", "painless"), |s| (s.source.as_str(), s.lang.as_str()));
            return Err(quorix_search::quorix_painless::script_failure(
                "runtime error",
                source,
                lang,
                None,
                Some(quorix_common::CausedBy::new(
                    "illegal_argument_exception",
                    reason,
                )),
            ));
        }
        Ok(())
    }

    /// Rejects aggregations over `text` fields without `fielddata: true`.
    pub fn validate_agg_fielddata(
        &self,
        targets: &[String],
        aggs: &quorix_agg::AggTree,
    ) -> QuorixResult<()> {
        for idx in targets {
            if let Ok(shard) = self.shard(idx) {
                crate::flat_object_aggs::check(&Self::lock(&shard).metadata.mapping, aggs)?;
            }
        }
        let mut fields = Vec::new();
        collect_agg_field_names(aggs, &mut fields);
        if fields.iter().any(|field| field == "_routing") {
            return Err(crate::routing_ops::fielddata_error());
        }
        let mut restricted = Vec::new();
        collect_derived_restricted_aggs(aggs, &mut restricted);
        for (field, agg) in restricted {
            let root = field.split('.').next().unwrap_or(&field);
            for idx in targets {
                let Ok(shard) = self.shard(idx) else {
                    continue;
                };
                let state = Self::lock(&shard);
                let derived = [field.as_str(), root].iter().any(|name| {
                    state
                        .metadata
                        .mapping
                        .get_field_path(name)
                        .is_some_and(|fm| fm.field_type == FieldType::Derived)
                });
                if !derived {
                    continue;
                }
                let reason = format!(
                    "Field [{field}] of type [derived] is not supported for aggregation [{agg}]"
                );
                return Err(if agg == "geo_distance" {
                    QuorixError::AggregationExecution { reason }
                } else {
                    QuorixError::IllegalArgument { reason }
                });
            }
        }
        let mut global_ordinal_fields = Vec::new();
        collect_global_ordinal_fields(aggs, &mut global_ordinal_fields);
        for field in fields {
            for idx in targets {
                let Ok(shard) = self.shard(idx) else {
                    continue;
                };
                let state = Self::lock(&shard);
                if let Some(fm) = state.metadata.mapping.get_field_path(&field) {
                    // Global ordinals of a keyword field are kept in field data.
                    if fm.field_type == FieldType::Keyword && global_ordinal_fields.contains(&field)
                    {
                        shard.stats.note_fielddata(&field);
                    }
                    if matches!(
                        fm.field_type,
                        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                    ) && quorix_index::field_params(fm).fielddata
                    {
                        shard.stats.note_fielddata(&field);
                    }
                    if matches!(
                        fm.field_type,
                        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                    ) && !quorix_index::field_params(fm).fielddata
                    {
                        return Err(QuorixError::IllegalArgument {
                            reason: crate::field_query_checks::no_text_fielddata(&field),
                        });
                    }
                    if fm.field_type == FieldType::FlatObject {
                        return Err(flat_object_root_doc_values_error(&field));
                    }
                    if fm.field_type == FieldType::Completion {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "Fielddata is not supported on field [{field}] of type [completion]"
                            ),
                        });
                    }
                    if matches!(
                        fm.field_type,
                        FieldType::RankFeature | FieldType::RankFeatures
                    ) {
                        return Err(rank_feature_fielddata_error(fm.field_type));
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    /// Like [`Self::field_type_for_targets`], and a path below a `flat_object` reads as the
    /// `keyword` leaf it is.
    pub fn field_or_flat_leaf_type_for_targets(
        &self,
        targets: &[String],
        field: &str,
    ) -> Option<FieldType> {
        if let Some(found) = self.field_type_for_targets(targets, field) {
            return Some(found);
        }
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        targets.iter().find_map(|name| {
            let shard = indices.get(name)?.first()?;
            let state = Self::lock(shard);
            quorix_index::is_flat_object_ancestor(&state.metadata.mapping, field)
                .map(|_| FieldType::Keyword)
        })
    }

    /// Whether `fielddata` is enabled on `field` in the first target index that maps it.
    fn fielddata_enabled_for_targets(&self, targets: &[String], field: &str) -> bool {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        targets.iter().any(|name| {
            let Some(shard) = indices.get(name).and_then(|units| units.first()) else {
                return false;
            };
            let state = Self::lock(shard);
            state
                .metadata
                .mapping
                .get_field_path(field)
                .is_some_and(|fm| quorix_index::field_params(fm).fielddata)
        })
    }

    /// Looks up the mapping type of `field` in the first target index that maps it.
    #[must_use]
    pub fn field_type_for_targets(&self, targets: &[String], field: &str) -> Option<FieldType> {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        for name in targets {
            let Some(shard) = indices.get(name).and_then(|units| units.first()) else {
                continue;
            };
            let state = Self::lock(shard);
            if let Some(fm) = state.metadata.mapping.get_field_path(field) {
                return Some(fm.field_type);
            }
        }
        None
    }

    /// Name of the analyzer a search over `field` uses in the first target index that maps it.
    fn search_analyzer_for_targets(&self, targets: &[String], field: &str) -> Option<String> {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        for name in targets {
            let Some(shard) = indices.get(name).and_then(|units| units.first()) else {
                continue;
            };
            let state = Self::lock(shard);
            if let Some(fm) = state.metadata.mapping.get_field_path(field) {
                return Some(match quorix_index::field_search_analyzer(fm) {
                    Some(search) => search.to_owned(),
                    None => match (&fm.analyzer, fm.field_type) {
                        (Some(analyzer), _) => analyzer.clone(),
                        (None, FieldType::Keyword) => "keyword".to_owned(),
                        (None, _) => "standard".to_owned(),
                    },
                });
            }
        }
        None
    }

    /// Completes the shard failure of a suggester with the uuid and the node of its index.
    fn suggest_shard_failure(&self, targets: &[String], err: QuorixError) -> QuorixError {
        let (phase, failure) = match err {
            QuorixError::ShardFailed { phase, failure } => (phase, failure),
            QuorixError::SearchPhase {
                phase,
                reason,
                failures,
            } => {
                let failures = failures
                    .into_iter()
                    .map(|f| self.shard_failure(&f.index, *f.cause))
                    .collect();
                return QuorixError::SearchPhase {
                    phase,
                    reason,
                    failures,
                };
            }
            other => return other,
        };
        let index = if failure.index.is_empty() {
            targets.first().cloned().unwrap_or_default()
        } else {
            failure.index.clone()
        };
        QuorixError::ShardFailed {
            phase,
            failure: Box::new(self.shard_failure(&index, *failure.cause)),
        }
    }

    /// What `field` is in `index`, with the mapping facts a completion lookup needs.
    fn completion_field_of_index(
        &self,
        index: &str,
        field: &str,
    ) -> quorix_search::CompletionFieldLookup {
        use quorix_search::{CompletionFieldInfo, CompletionFieldLookup};
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        let Some(shard) = indices.get(index).and_then(|units| units.first()) else {
            return CompletionFieldLookup::Unmapped;
        };
        let state = Self::lock(shard);
        let Some(fm) = state.metadata.mapping.get_field_path(field) else {
            return CompletionFieldLookup::Unmapped;
        };
        if fm.field_type != FieldType::Completion {
            return CompletionFieldLookup::NotCompletion;
        }
        let analyzer = fm.analyzer.clone().unwrap_or_else(|| "simple".to_owned());
        CompletionFieldLookup::Completion(CompletionFieldInfo {
            contexts: quorix_index::completion_contexts(fm),
            search_analyzer: quorix_index::field_search_analyzer(fm)
                .map_or_else(|| analyzer.clone(), str::to_owned),
            analyzer,
            preserve_separators: quorix_index::completion_preserve_separators(fm),
            preserve_position_increments: quorix_index::completion_preserve_position_increments(fm),
        })
    }

    /// Executes `_count` across `targets`.
    pub fn count(
        &self,
        targets: &[String],
        request: &CountRequest,
    ) -> QuorixResult<EngineCountResult> {
        let unrestricted = SecurityContext::unrestricted();
        self.count_with_security(targets, request, &unrestricted)
    }

    /// Executes `_count` across `targets` scoped by request [`SecurityContext`].
    pub fn count_with_security(
        &self,
        targets: &[String],
        request: &CountRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineCountResult> {
        let (scope, sec) = self.scope_for_user(Arc::new(self.open_targets(targets)?), sec)?;
        self.count_scope(&scope, request, &sec)
    }

    /// Executes `_count` over `scope`; every index counts with the query adapted to its mapping.
    /// A failing index fails the count.
    pub fn count_scope(
        &self,
        scope: &SearchScope,
        request: &CountRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<EngineCountResult> {
        self.count_scope_partial(scope, request, sec, false)
    }

    /// Like [`Self::count_scope`]; with `allow_partial` the documents of the indices that run
    /// are counted and the others are listed as failures, unless all of them fail.
    pub fn count_scope_partial(
        &self,
        scope: &SearchScope,
        request: &CountRequest,
        sec: &SecurityContext,
        allow_partial: bool,
    ) -> QuorixResult<EngineCountResult> {
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let mut response = CountResponse {
            count: 0,
            timed_out: false,
        };
        self.require_embedding_provider_for_scope(scope, &request.query)?;
        let mut failures = Vec::new();
        let allow_expensive = self.allow_expensive_queries();
        for (position, shard) in scope.snapshot.shards.iter().enumerate() {
            shard.search_total.fetch_add(1, Ordering::Relaxed);
            let part = (|| {
                let limits =
                    crate::search_limits::Limits::of(self, std::slice::from_ref(&shard.name));
                crate::search_limits::check_query(&request.query, &limits)?;
                if !allow_expensive {
                    let index = std::slice::from_ref(&shard.name);
                    let string_field = |field: &str| self.field_kind(index, field);
                    crate::search_limits::check_expensive(&request.query, &string_field)
                        .map_err(QuorixError::query_creation_failed)?;
                }
                let mapping = shard.mapping_snapshot.load();
                let mut req = request.clone();
                if !allow_expensive {
                    crate::search_limits::forbid_expensive_query_strings(&mut req.query);
                }
                if let Some(name) = scope.indices.get(position) {
                    let filters = scope.filters_for(name);
                    if !filters.is_empty() {
                        req.query = wrap_query_with_alias_filters(&req.query, filters)?;
                    }
                }
                req.query = self.resolve_terms_lookups(&req.query, sec)?;
                req.query = rewrite_query_for_index(&req.query, &mapping)?;
                self.rewrite_index_field(scope, position, &mut req.query, sec)?;
                if scope.segment_range(position).is_empty() {
                    check_values_against_mapping(&req.query, &mapping, sec)?;
                }
                req.query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
                    &req.query,
                    Some(&mapping),
                    Some(&self.analyzers_for_index(&shard.name)),
                    position == 0,
                )?;
                self.coordinator.count(
                    &scope.snapshot.segments[scope.segment_range(position)],
                    &req,
                    &analyzers,
                    sec,
                    CancellationToken::new(),
                )
            })();
            match part {
                Ok(part) => {
                    response.count = response.count.saturating_add(part.count);
                    response.timed_out |= part.timed_out;
                }
                Err(err) if is_shard_error(&err) => {
                    failures.push(self.shard_failure(&shard.name, err));
                }
                Err(err) => return Err(err),
            }
        }
        let total = scope.indices.len();
        if !failures.is_empty() && (failures.len() == total || !allow_partial) {
            return Err(failed_phase(total, failures));
        }
        Ok(EngineCountResult {
            response,
            shards_total: self.shard_total_of(&scope.resolved),
            failures,
            terminated_early: false,
        })
    }

    /// Returns the shared analyzer registry.
    #[must_use]
    pub fn analyzers(&self) -> &Arc<AnalyzerRegistry> {
        &self.analyzers
    }

    /// Returns a snapshot of the current persistent and transient cluster settings.
    #[must_use]
    pub fn cluster_settings(&self) -> ClusterSettings {
        self.cluster_settings
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Applies persistent and transient cluster setting updates (`None` deletes a key). An
    /// update that is refused leaves the settings as they are.
    pub fn update_cluster_settings(
        &self,
        persistent: &[(String, Option<String>)],
        transient: &[(String, Option<String>)],
    ) -> ClusterSettings {
        self.try_update_cluster_settings(persistent, transient)
            .unwrap_or_else(|_| self.cluster_settings())
    }

    /// Validates and applies persistent and transient cluster setting updates (`None` deletes a
    /// key); the settings that other components read are handed over to them.
    pub fn try_update_cluster_settings(
        &self,
        persistent: &[(String, Option<String>)],
        transient: &[(String, Option<String>)],
    ) -> QuorixResult<ClusterSettings> {
        self.apply_cluster_settings(persistent, transient)
    }

    /// Returns the live effective `indices.query.bool.max_clause_count` limit
    /// (`transient` > `persistent` > default `1024`).
    #[must_use]
    pub fn bool_max_clause_count(&self) -> usize {
        self.cluster_setting(BOOL_MAX_CLAUSE_COUNT_SETTING)
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_BOOL_MAX_CLAUSE_COUNT)
    }

    /// Returns the live effective `search.max_buckets` limit
    /// (`transient` > `persistent` > default `65_535`).
    #[must_use]
    pub fn max_buckets(&self) -> u64 {
        self.cluster_setting(MAX_BUCKETS_SETTING)
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_MAX_BUCKETS)
    }

    /// Whether searches may return the results of the shards that run when others fail, unless
    /// a request says otherwise (`search.default_allow_partial_results`, default `true`).
    #[must_use]
    pub fn default_allow_partial_results(&self) -> bool {
        self.cluster_setting(ALLOW_PARTIAL_RESULTS_SETTING)
            .as_deref()
            != Some("false")
    }

    /// Synchronizes every resident shard's metadata, field registry, and segment sink with the
    /// latest committed cluster metadata state (used by replica nodes after Raft commits).
    pub fn sync_all_metadata(&self) -> QuorixResult<()> {
        let shards: Vec<Arc<IndexShard>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .cloned()
            .collect();
        for shard in shards {
            let mut state = Self::lock(&shard);
            self.sync_metadata(&shard, &mut state)?;
        }
        Ok(())
    }

    /// Builds an empty local shard for every index present in the committed metadata state that
    /// this engine has not yet hydrated (multi-node replica/index bootstrap helper).
    pub fn hydrate_indices_from_metadata(&self) -> QuorixResult<usize> {
        let state = self.store.current_state();
        let missing: Vec<(String, IndexUuid)> = state
            .indices
            .iter()
            .filter(|(_, meta)| !self.exists_index(&meta.name))
            .map(|(uuid, meta)| (meta.name.clone(), *uuid))
            .collect();
        let mut hydrated = 0usize;
        for (name, uuid) in missing {
            self.restore_index_from_disk(&name, uuid, Vec::new())?;
            hydrated += 1;
        }
        if hydrated > 0 {
            self.sync_all_metadata()?;
        }
        Ok(hydrated)
    }

    /// Preloads `.qseg` Section 6 vector graphs for matching index(es) into the resident S3-FIFO
    /// k-NN graph cache. Returns `(total_shards, successful_shards, failed_shards)`.
    pub fn warmup_knn_indices(
        &self,
        index_expr: Option<&str>,
        sec: &SecurityContext,
    ) -> QuorixResult<(u64, u64, u64)> {
        let targets = self.resolve_indices(index_expr, false, true)?;
        let mut total = 0u64;
        let mut successful = 0u64;
        let clustered = self.cluster().is_clustered();
        for name in targets {
            let sec = self.index_security(sec, &name);
            let units = match self.shard_units(&name) {
                Ok(units) => units,
                Err(QuorixError::NoLocalCopy { .. }) if clustered => continue,
                Err(err) => return Err(err),
            };
            for shard in units {
                total += 1;
                let segments: Vec<(SegmentUlid, Arc<QsegSegmentReader>)> = {
                    let state = Self::lock(&shard);
                    state
                        .segments
                        .iter()
                        .map(|s| (s.ulid, Arc::clone(&s.reader)))
                        .collect()
                };
                for (ulid, reader) in segments {
                    let seg_id = ulid.to_string();
                    let start = Instant::now();
                    for (field, breakdown) in reader.vector_cache_entries(&sec) {
                        let key =
                            quorix_index::KnnCacheKey::new(name.as_str(), seg_id.as_str(), field);
                        let elapsed_ns =
                            start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                        self.knn_cache.insert_or_touch(key, breakdown, elapsed_ns)?;
                    }
                }
                successful += 1;
            }
        }
        Ok((total, successful, 0))
    }

    /// Evicts unpinned cached k-NN graph entries for matching index(es).
    /// Returns `(total_shards, successful_shards, failed_shards)`.
    pub fn clear_knn_cache(&self, index_expr: Option<&str>) -> QuorixResult<(u64, u64, u64)> {
        let targets = self.resolve_indices(index_expr, false, true)?;
        let view = self
            .cluster()
            .is_clustered()
            .then(|| crate::cluster_view::ClusterView::of(self));
        let mut total = 0u64;
        for name in targets {
            if let Some(view) = &view
                && !view.holds_copy(&name)
            {
                continue;
            }
            total += 1;
            let _ = self.knn_cache.clear_index(&name);
        }
        Ok((total, total, 0))
    }

    /// Registers a trained k-NN model record.
    pub fn register_knn_model(
        &self,
        model: crate::knn_handler::KnnModelRecord,
    ) -> QuorixResult<()> {
        let state = self.store.current_state();
        if state
            .custom_value(crate::durable_state::KIND_KNN_MODEL, &model.model_id)
            .is_some()
        {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "knn_model".to_owned(),
                resource_id: model.model_id,
                index_uuid: None,
                reason: "model id already exists".to_owned(),
            });
        }
        self.persist_custom(
            crate::durable_state::KIND_KNN_MODEL,
            &model.model_id,
            crate::state_follow::knn_model_to_json(&model),
        )
    }

    /// Retrieves a registered k-NN model by ID.
    pub fn get_knn_model(
        &self,
        model_id: &str,
    ) -> QuorixResult<crate::knn_handler::KnnModelRecord> {
        if let Some((_, err)) = self
            .unreadable_knn_models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(model_id)
        {
            return Err(QuorixError::StorageCorruption {
                reason: format!("k-NN model [{model_id}] cannot be read by this version: {err}"),
                caused_by: None,
            });
        }
        let models = self.knn_models.read().unwrap_or_else(|p| p.into_inner());
        models
            .get(model_id)
            .cloned()
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "knn_model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            })
    }

    /// Deletes a registered k-NN model by ID.
    pub fn delete_knn_model(&self, model_id: &str) -> QuorixResult<()> {
        let state = self.store.current_state();
        if state
            .custom_value(crate::durable_state::KIND_KNN_MODEL, model_id)
            .is_none()
        {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "knn_model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            });
        }
        self.remove_custom(crate::durable_state::KIND_KNN_MODEL, model_id)
    }

    /// Lists all registered k-NN models in deterministic ID order.
    #[must_use]
    pub fn list_knn_models(&self) -> Vec<crate::knn_handler::KnnModelRecord> {
        self.knn_models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect()
    }

    // -----------------------------------------------------------------------------------------
    // Painless compiled script cache & stored scripts
    // -----------------------------------------------------------------------------------------

    /// Returns the shared S3-FIFO compiled script cache and compilation rate limiter.
    #[must_use]
    pub fn script_cache(&self) -> &Arc<quorix_search::quorix_painless::ScriptCache> {
        &self.script_cache
    }

    /// Durably stores and then inserts or replaces a stored script definition.
    pub fn put_stored_script(
        &self,
        record: crate::scripts_handler::StoredScriptRecord,
    ) -> QuorixResult<()> {
        let json = crate::durable_state::stored_script_to_json(&record);
        self.persist_custom(crate::durable_state::KIND_STORED_SCRIPT, &record.id, json)
    }

    /// Returns a stored script by ID, if present.
    #[must_use]
    pub fn get_stored_script(
        &self,
        id: &str,
    ) -> Option<crate::scripts_handler::StoredScriptRecord> {
        self.stored_scripts
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .cloned()
    }

    /// Deletes a stored script by ID durably, returning `true` when it existed.
    pub fn delete_stored_script(&self, id: &str) -> QuorixResult<bool> {
        let exists = self
            .store
            .current_state()
            .custom_value(crate::durable_state::KIND_STORED_SCRIPT, id)
            .is_some();
        if !exists {
            return Ok(false);
        }
        self.remove_custom(crate::durable_state::KIND_STORED_SCRIPT, id)?;
        Ok(true)
    }

    // -----------------------------------------------------------------------------------------
    // Search pipelines
    // -----------------------------------------------------------------------------------------

    /// Durably stores and then inserts or replaces a validated search pipeline definition.
    pub fn put_search_pipeline(
        &self,
        def: quorix_search::SearchPipelineDefinition,
    ) -> QuorixResult<()> {
        self.persist_custom(
            crate::durable_state::KIND_SEARCH_PIPELINE,
            &def.id,
            def.definition_json.clone(),
        )
    }

    /// Returns a registered search pipeline by ID, if present.
    #[must_use]
    pub fn get_search_pipeline(
        &self,
        id: &str,
    ) -> Option<Arc<quorix_search::SearchPipelineDefinition>> {
        self.search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .cloned()
    }

    /// Returns a stored script by ID, failing if the stored definition cannot be read by this
    /// version.
    pub fn try_get_stored_script(
        &self,
        id: &str,
    ) -> QuorixResult<Option<crate::scripts_handler::StoredScriptRecord>> {
        if let Some((_, err)) = self
            .unreadable_stored_scripts
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
        {
            return Err(QuorixError::StorageCorruption {
                reason: format!("stored script [{id}] cannot be read by this version: {err}"),
                caused_by: None,
            });
        }
        Ok(self.get_stored_script(id))
    }

    /// Returns a search pipeline by ID, failing if the stored definition cannot be read by this
    /// version.
    pub fn try_get_search_pipeline(
        &self,
        id: &str,
    ) -> QuorixResult<Option<Arc<quorix_search::SearchPipelineDefinition>>> {
        if let Some((_, err)) = self
            .unreadable_search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
        {
            return Err(QuorixError::StorageCorruption {
                reason: format!("search pipeline [{id}] cannot be read by this version: {err}"),
                caused_by: None,
            });
        }
        Ok(self.get_search_pipeline(id))
    }

    /// Lists `(id, raw_json)` pairs of search pipelines kept raw because this version cannot parse
    /// them.
    #[must_use]
    pub fn list_unreadable_search_pipelines(&self) -> Vec<(String, String)> {
        self.unreadable_search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|(id, (raw, _))| (id.clone(), raw.clone()))
            .collect()
    }

    /// Returns the parse error for a snapshot repository that was kept raw because this version
    /// could not register it.
    #[must_use]
    pub fn unreadable_snapshot_repo_error(&self, name: &str) -> Option<String> {
        self.unreadable_snapshot_repos
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
            .map(|(_, err)| err.clone())
    }

    /// Lists all registered search pipelines in deterministic ID order.
    #[must_use]
    pub fn list_search_pipelines(&self) -> Vec<Arc<quorix_search::SearchPipelineDefinition>> {
        self.search_pipelines
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect()
    }

    /// Deletes a search pipeline by ID, returning `404 resource_not_found_exception` if absent.
    pub fn delete_search_pipeline(&self, id: &str) -> QuorixResult<()> {
        let exists = self
            .store
            .current_state()
            .custom_value(crate::durable_state::KIND_SEARCH_PIPELINE, id)
            .is_some();
        if !exists {
            return Err(QuorixError::ResourceNotFound {
                resource_type: String::new(),
                resource_id: id.to_owned(),
                reason: format!("pipeline [{id}] is missing"),
            });
        }
        self.remove_custom(crate::durable_state::KIND_SEARCH_PIPELINE, id)
    }

    /// Resolves `index.search.default_pipeline` from the target indices (returns the first
    /// configured value across `targets`).
    #[must_use]
    pub fn resolve_default_search_pipeline(&self, targets: &[String]) -> Option<String> {
        let state = self.store.current_state();
        for name in targets {
            let Some(meta) = state.index_by_name(name) else {
                continue;
            };
            let extra = &meta.settings.extra;
            if let Some(p) = extra
                .get("index.search.default_pipeline")
                .or_else(|| extra.get("search.default_pipeline"))
            {
                let trimmed = p.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
        None
    }
}

fn extract_translog_settings(
    body: &[u8],
    extra: &mut BTreeMap<String, String>,
) -> QuorixResult<()> {
    #[derive(serde::Deserialize, Default)]
    struct TranslogBlock {
        durability: Option<String>,
    }
    #[derive(serde::Deserialize, Default)]
    struct IndexBlock {
        translog: Option<TranslogBlock>,
        #[serde(rename = "index.translog.durability", alias = "translog.durability")]
        durability: Option<String>,
    }
    #[derive(serde::Deserialize, Default)]
    struct SettingsBlock {
        translog: Option<TranslogBlock>,
        #[serde(rename = "index.translog.durability", alias = "translog.durability")]
        durability: Option<String>,
        index: Option<IndexBlock>,
    }
    #[derive(serde::Deserialize, Default)]
    struct Body {
        settings: Option<SettingsBlock>,
    }
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    let parsed: Body = serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
        reason: format!("failed to parse create-index translog settings: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    let Some(settings) = parsed.settings else {
        return Ok(());
    };
    let mut requested: Option<String> = None;
    if let Some(value) = settings.durability {
        requested = Some(value);
    }
    if let Some(block) = settings.translog
        && let Some(value) = block.durability
    {
        requested = Some(value);
    }
    if let Some(index) = settings.index {
        if let Some(value) = index.durability {
            requested = Some(value);
        }
        if let Some(block) = index.translog
            && let Some(value) = block.durability
        {
            requested = Some(value);
        }
    }
    if let Some(raw) = requested {
        let durability = raw.trim().to_ascii_lowercase();
        if durability != "request" && durability != "async" {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid index.translog.durability [{raw}]: expected [request] or [async]"
                ),
            });
        }
        extra.insert("index.translog.durability".to_owned(), durability);
    }
    Ok(())
}

/// Default `index.search.idle.after`.
const DEFAULT_SEARCH_IDLE_AFTER_MS: u64 = 30_000;

/// Default `index.gc_deletes` (60 s).
const DEFAULT_GC_DELETES_MS: u64 = 60_000;

/// A search-idle shard stops deferring its periodic refresh once this many unrefreshed documents
/// are tracked (their sources and version entries stay in memory until a refresh publishes them).
const IDLE_DEFER_MAX_PENDING_DOCS: usize = 65_536;

/// ... or once the sources of those documents add up to this many bytes.
const IDLE_DEFER_MAX_PENDING_BYTES: usize = 32 * 1024 * 1024;

/// ... or once this many deletes are unpublished (their tombstones and pending live-doc updates
/// are held until a refresh applies them).
const IDLE_DEFER_MAX_UNREFRESHED_DELETES: usize = 65_536;

/// A search-idle shard publishes its buffered writes after this long without any write, so the
/// memory they hold is released even if no search ever arrives.
const IDLE_DEFER_QUIESCENCE_MS: u64 = 5_000;

/// Milliseconds elapsed on a process-wide monotonic clock.
fn monotonic_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    u64::try_from(EPOCH.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Parses an OpenSearch time value (`<n>ms`, `<n>s`, `<n>m`, `<n>h`, `<n>d`, or a bare `0`) into
/// milliseconds.
fn parse_time_value_ms(setting: &str, raw: &str) -> QuorixResult<u64> {
    crate::setting_values::parse_time_ms(setting, raw).map(|v| v.unwrap_or(0))
}

/// Parses `index.gc_deletes`: a time value, or `-1` (OpenSearch's minimum), which retains
/// nothing and is treated like `0`.
fn parse_gc_deletes_ms(raw: &str) -> QuorixResult<u64> {
    parse_time_value_ms("index.gc_deletes", raw)
}

/// Returns `index.gc_deletes` in milliseconds for a shard whose settings are `settings`.
fn effective_gc_deletes_ms(settings: &IndexSettings) -> u64 {
    settings
        .extra
        .get("index.gc_deletes")
        .or_else(|| settings.extra.get("gc_deletes"))
        .and_then(|raw| parse_gc_deletes_ms(raw).ok())
        .unwrap_or(DEFAULT_GC_DELETES_MS)
}

/// Returns `index.search.idle.after` in milliseconds for a shard whose settings are `settings`,
/// or `u64::MAX` when the shard never becomes search idle because `index.refresh_interval` is
/// set explicitly.
fn effective_search_idle_after_ms(settings: &IndexSettings) -> u64 {
    if settings
        .extra
        .contains_key("__quorix_refresh_interval_explicit")
    {
        return u64::MAX;
    }
    settings
        .extra
        .get("index.search.idle.after")
        .or_else(|| settings.extra.get("search.idle.after"))
        .and_then(|raw| parse_time_value_ms("index.search.idle.after", raw).ok())
        .unwrap_or(DEFAULT_SEARCH_IDLE_AFTER_MS)
}

/// Whether the periodic refresh of a search-idle shard is still deferred to the next search. The
/// shard holds `pending_docs` unrefreshed documents with `pending_bytes` of source and
/// `unrefreshed_deletes` unpublished deletes, and saw no write for `quiet_ms`.
fn defer_idle_refresh(
    pending_docs: usize,
    pending_bytes: usize,
    unrefreshed_deletes: usize,
    quiet_ms: u64,
) -> bool {
    pending_docs < IDLE_DEFER_MAX_PENDING_DOCS
        && pending_bytes < IDLE_DEFER_MAX_PENDING_BYTES
        && unrefreshed_deletes < IDLE_DEFER_MAX_UNREFRESHED_DELETES
        && quiet_ms < IDLE_DEFER_QUIESCENCE_MS
}

/// Whether a shard last searched at `last_search_ms` is search idle at `now_ms`.
fn is_search_idle(now_ms: u64, last_search_ms: u64, idle_after_ms: u64) -> bool {
    idle_after_ms != u64::MAX && now_ms.saturating_sub(last_search_ms) >= idle_after_ms
}

fn parse_refresh_interval_setting(raw: &str) -> QuorixResult<u64> {
    crate::setting_values::parse_time_ms("index.refresh_interval", raw)
        .map(|v| v.unwrap_or(u64::MAX))
}

/// Parses `refresh_interval` as 1.0.2 did for stored templates/snapshots/resized indices:
/// bare integers like `"5"` are milliseconds and unparseable values are ignored.
fn parse_refresh_interval_legacy(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s == "-1" {
        return Some(u64::MAX);
    }
    let parse_num = |text: &str, mult: u64| {
        text.trim()
            .parse::<u64>()
            .ok()
            .map(|v| v.saturating_mul(mult))
    };
    if let Some(num) = s.strip_suffix("ms") {
        return parse_num(num, 1);
    }
    if let Some(num) = s.strip_suffix('s') {
        return parse_num(num, 1_000);
    }
    if let Some(num) = s.strip_suffix('m') {
        return parse_num(num, 60_000);
    }
    if let Some(num) = s.strip_suffix('h') {
        return parse_num(num, 3_600_000);
    }
    parse_num(s, 1)
}

/// Fields of the aggregations that cannot read a derived field, with the aggregation name.
fn collect_derived_restricted_aggs(
    tree: &quorix_agg::AggTree,
    out: &mut Vec<(String, &'static str)>,
) {
    use quorix_agg::AggKind;
    for (_, spec) in tree.iter() {
        match &spec.kind {
            AggKind::SignificantTerms(s) => out.push((s.field.clone(), "significant_terms")),
            AggKind::SignificantText(s) => out.push((s.field.clone(), "significant_text")),
            AggKind::GeoDistance(s) => out.push((s.field.clone(), "geo_distance")),
            _ => {}
        }
        collect_derived_restricted_aggs(&spec.sub_aggs, out);
    }
}

/// Fields of `terms` aggregations that ask for the `global_ordinals` execution hint.
fn collect_global_ordinal_fields(tree: &quorix_agg::AggTree, out: &mut Vec<String>) {
    for (_, spec) in tree.iter() {
        if let quorix_agg::AggKind::Terms(terms) = &spec.kind
            && terms.global_ordinals
        {
            out.push(terms.field.clone());
        }
        collect_global_ordinal_fields(&spec.sub_aggs, out);
    }
}

fn collect_agg_field_names(tree: &quorix_agg::AggTree, out: &mut Vec<String>) {
    use quorix_agg::{AggKind, CompositeSourceSpec, MetricAggSpec};
    for (_, spec) in tree.iter() {
        match &spec.kind {
            AggKind::Terms(s) => out.push(s.field.clone()),
            AggKind::MultiTerms(s) => {
                for term in &s.terms {
                    out.push(term.field.clone());
                }
            }
            AggKind::RareTerms(s) => out.push(s.field.clone()),
            AggKind::SignificantTerms(s) => out.push(s.field.clone()),
            AggKind::Histogram(s) => out.push(s.field.clone()),
            AggKind::DateHistogram(s) => out.push(s.field.clone()),
            AggKind::AutoDateHistogram(s) => out.push(s.field.clone()),
            AggKind::Range(s) => out.push(s.field.clone()),
            AggKind::DateRange(s) => out.push(s.field.clone()),
            AggKind::IpRange(s) => out.push(s.field.clone()),
            AggKind::Composite(s) => {
                for source in &s.sources {
                    match &source.spec {
                        CompositeSourceSpec::Terms(x) => out.push(x.field.clone()),
                        CompositeSourceSpec::Histogram(x) => out.push(x.field.clone()),
                        CompositeSourceSpec::DateHistogram(x) => out.push(x.field.clone()),
                        CompositeSourceSpec::GeotileGrid(x) => out.push(x.field.clone()),
                    }
                }
            }
            AggKind::Missing(s) => out.push(s.field.clone()),
            AggKind::GeoDistance(s) => out.push(s.field.clone()),
            AggKind::GeohashGrid(s) => out.push(s.field.clone()),
            AggKind::GeotileGrid(s) => out.push(s.field.clone()),
            AggKind::GeohexGrid(s) => out.push(s.field.clone()),
            AggKind::DiversifiedSampler(s) => {
                if let Some(field) = &s.field {
                    out.push(field.clone());
                }
            }
            AggKind::Metric(metric) => match metric {
                MetricAggSpec::Avg(s)
                | MetricAggSpec::Sum(s)
                | MetricAggSpec::Min(s)
                | MetricAggSpec::Max(s)
                | MetricAggSpec::ValueCount(s)
                | MetricAggSpec::Stats(s) => out.push(s.field.clone()),
                MetricAggSpec::ExtendedStats(s) => out.push(s.field_spec.field.clone()),
                MetricAggSpec::WeightedAvg(s) => {
                    out.push(s.value.field.clone());
                    out.push(s.weight.field.clone());
                }
                MetricAggSpec::Cardinality(s) => out.push(s.field.clone()),
                MetricAggSpec::Percentiles(s) => out.push(s.field.clone()),
                MetricAggSpec::PercentileRanks(s) => out.push(s.field.clone()),
                MetricAggSpec::GeoBounds(s) => out.push(s.field.clone()),
                MetricAggSpec::GeoCentroid(s) => out.push(s.field.clone()),
                MetricAggSpec::MatrixStats(s) => out.extend(s.fields.iter().cloned()),
                _ => {}
            },
            _ => {}
        }
        collect_agg_field_names(&spec.sub_aggs, out);
    }
}

fn is_known_create_setting(short: &str) -> bool {
    crate::index_settings::is_known(short)
}

fn validate_create_settings_keys(body: &[u8]) -> QuorixResult<()> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    quorix_index::mapping::schema::check_json_depth(
        None,
        body,
        quorix_index::mapping::schema::MAX_MAPPING_JSON_DEPTH,
    )?;
    let root: serde_json::Value = quorix_index::mapping::schema::deserialize_mapping_json(body)
        .map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse create-index settings: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let Some(settings) = root.get("settings").and_then(serde_json::Value::as_object) else {
        return Ok(());
    };
    fn collect_keys(
        prefix: &str,
        obj: &serde_json::Map<String, serde_json::Value>,
        out: &mut Vec<String>,
    ) {
        for (key, value) in obj {
            let full = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            match value.as_object() {
                Some(child) if !child.is_empty() => collect_keys(&full, child, out),
                // An empty group sets nothing.
                Some(_) => {}
                None => out.push(full),
            }
        }
    }
    let mut keys = Vec::new();
    collect_keys("", settings, &mut keys);
    for raw in keys {
        let short = raw.strip_prefix("index.").unwrap_or(&raw);
        if !is_known_create_setting(short) {
            return Err(crate::index_settings::unknown_setting(&raw));
        }
    }
    Ok(())
}

fn index_created_at_ms(meta: &IndexMetadata) -> Option<i64> {
    meta.settings
        .extra
        .get("index.creation_date")?
        .parse::<i64>()
        .ok()
}

fn age_since_ms(created_at_ms: i64, now_ms: i64) -> u64 {
    u64::try_from(now_ms.saturating_sub(created_at_ms).max(0)).unwrap_or(0)
}

fn parse_create_settings(body: &[u8], default_replicas: u32) -> QuorixResult<IndexSettings> {
    parse_create_settings_mode(
        body,
        default_replicas,
        true,
        crate::stats_counters::now_epoch_ms(),
    )
}

fn parse_create_settings_at(
    body: &[u8],
    default_replicas: u32,
    default_creation_date_ms: u64,
) -> QuorixResult<IndexSettings> {
    parse_create_settings_mode(body, default_replicas, true, default_creation_date_ms)
}

fn parse_create_settings_lenient_at(
    body: &[u8],
    default_replicas: u32,
    default_creation_date_ms: u64,
) -> QuorixResult<IndexSettings> {
    parse_create_settings_mode(body, default_replicas, false, default_creation_date_ms)
}

fn parse_create_settings_mode(
    body: &[u8],
    default_replicas: u32,
    strict: bool,
    default_creation_date_ms: u64,
) -> QuorixResult<IndexSettings> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Count {
        Num(u32),
        Text(String),
    }
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Flag {
        Bool(bool),
        Text(String),
    }
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Scalar {
        Num(i64),
        Text(String),
    }
    #[derive(serde::Deserialize, Default)]
    struct BlocksBlock {
        #[serde(default)]
        read: Option<Flag>,
        #[serde(default)]
        write: Option<Flag>,
        #[serde(default)]
        read_only: Option<Flag>,
        #[serde(default)]
        read_only_allow_delete: Option<Flag>,
        #[serde(default)]
        metadata: Option<Flag>,
    }

    #[derive(serde::Deserialize, Default)]
    struct LimitBlock {
        #[serde(default)]
        limit: Option<Count>,
    }
    #[derive(serde::Deserialize, Default)]
    struct MappingSettingsBlock {
        #[serde(default)]
        total_fields: Option<LimitBlock>,
        #[serde(default)]
        depth: Option<LimitBlock>,
        #[serde(default)]
        ignore_malformed: Option<Flag>,
        #[serde(default)]
        coerce: Option<Flag>,
    }
    #[derive(serde::Deserialize, Default)]
    struct SettingsBlock {
        #[serde(default, alias = "index.number_of_shards")]
        number_of_shards: Option<Count>,
        #[serde(default, alias = "index.number_of_replicas")]
        number_of_replicas: Option<Count>,
        #[serde(
            default,
            alias = "index.mapping.total_fields.limit",
            alias = "mapping.total_fields.limit"
        )]
        total_fields_limit: Option<Count>,
        #[serde(
            default,
            alias = "index.mapping.depth.limit",
            alias = "mapping.depth.limit"
        )]
        mapping_depth_limit: Option<Count>,
        #[serde(
            default,
            alias = "index.mapping.ignore_malformed",
            alias = "mapping.ignore_malformed"
        )]
        ignore_malformed: Option<Flag>,
        #[serde(default, alias = "index.mapping.coerce", alias = "mapping.coerce")]
        coerce: Option<Flag>,
        #[serde(default)]
        mapping: Option<MappingSettingsBlock>,
        #[serde(default, alias = "index.refresh_interval")]
        refresh_interval: Option<Scalar>,
        #[serde(default, alias = "index.search.idle.after")]
        search_idle_after: Option<Scalar>,
        #[serde(default, alias = "index.gc_deletes")]
        gc_deletes: Option<Scalar>,
        #[serde(default)]
        search: Option<serde_json::Value>,
        #[serde(default, alias = "index.blocks.read")]
        blocks_read: Option<Flag>,
        #[serde(default, alias = "index.blocks.write")]
        blocks_write: Option<Flag>,
        #[serde(default, alias = "index.blocks.read_only")]
        blocks_read_only: Option<Flag>,
        #[serde(default, alias = "index.blocks.read_only_allow_delete")]
        blocks_read_only_allow_delete: Option<Flag>,
        #[serde(default, alias = "index.blocks.metadata")]
        blocks_metadata: Option<Flag>,
        #[serde(default)]
        blocks: Option<BlocksBlock>,
        #[serde(default)]
        analysis: Option<serde_json::Value>,
        #[serde(default)]
        index: Option<Box<SettingsBlock>>,
        /// Settings given as flat dotted keys, such as `index.analysis.analyzer.default.type`.
        #[serde(flatten)]
        flat: std::collections::BTreeMap<String, serde_json::Value>,
    }
    /// The analysis settings of a block: the nested object plus flat `analysis.*` keys.
    fn analysis_of(b: &SettingsBlock) -> Option<serde_json::Value> {
        let mut root = match b.analysis.as_ref() {
            Some(serde_json::Value::Object(map)) => map.clone(),
            _ => serde_json::Map::new(),
        };
        let mut any = !root.is_empty();
        for (key, value) in &b.flat {
            let Some(path) = key
                .strip_prefix("index.analysis.")
                .or_else(|| key.strip_prefix("analysis."))
            else {
                continue;
            };
            let mut cur = &mut root;
            let mut parts = path.split('.').peekable();
            while let Some(part) = parts.next() {
                if parts.peek().is_none() {
                    cur.insert(part.to_owned(), value.clone());
                    any = true;
                } else {
                    let entry = cur
                        .entry(part.to_owned())
                        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
                    if !entry.is_object() {
                        *entry = serde_json::Value::Object(serde_json::Map::new());
                    }
                    let Some(next) = entry.as_object_mut() else {
                        break;
                    };
                    cur = next;
                }
            }
        }
        any.then_some(serde_json::Value::Object(root))
    }
    #[derive(serde::Deserialize, Default)]
    struct Body {
        #[serde(default)]
        settings: Option<SettingsBlock>,
    }
    fn as_u32(v: &Count) -> Option<u32> {
        match v {
            Count::Num(n) => Some(*n),
            Count::Text(s) => s.parse().ok(),
        }
    }
    fn as_bool(v: &Flag) -> Option<bool> {
        match v {
            Flag::Bool(b) => Some(*b),
            Flag::Text(s) => s.parse().ok(),
        }
    }
    let mut shards = 1u32;
    let mut replicas = default_replicas;
    let mut total_fields_limit: Option<usize> = None;
    let mut mapping_depth_limit: Option<usize> = None;
    let mut ignore_malformed: Option<bool> = None;
    let mut coerce: Option<bool> = None;
    let mut refresh_interval_ms: Option<u64> = None;
    let mut extra: BTreeMap<String, String> = BTreeMap::new();
    let mut flat_analysis: Option<serde_json::Value> = None;
    if !body.iter().all(u8::is_ascii_whitespace) {
        if strict {
            // Validate keys and values before typed deserialization so invalid scalars return
            // OpenSearch's setting error instead of a serde variant mismatch.
            validate_create_settings_keys(body)?;
        }
        quorix_index::mapping::schema::check_json_depth(
            None,
            body,
            quorix_index::mapping::schema::MAX_MAPPING_JSON_DEPTH,
        )?;
        if let Ok(root) =
            quorix_index::mapping::schema::deserialize_mapping_json::<serde_json::Value>(body)
            && let Some(settings) = root.get("settings").and_then(serde_json::Value::as_object)
        {
            if strict {
                crate::index_settings::store_create_settings(settings, &mut extra)?;
            } else {
                crate::index_settings::store_create_settings_lenient(settings, &mut extra);
            }
            if let Some(flat) = crate::analysis_flat::expand_flat_analysis(settings) {
                flat_analysis = Some(flat);
            }
        }
        let parsed: Body =
            quorix_index::mapping::schema::deserialize_mapping_json(body).map_err(|err| {
                let msg = err.to_string();
                if msg.contains("invalid value")
                    || msg.contains("invalid type")
                    || msg.contains("data did not match any variant")
                {
                    QuorixError::IllegalArgument {
                        reason: format!("failed to parse create-index settings: {msg}"),
                    }
                } else {
                    QuorixError::Parsing {
                        reason: format!("failed to parse create-index settings: {msg}"),
                        line: None,
                        col: None,
                        caused_by: None,
                    }
                }
            })?;
        if let Some(block) = parsed.settings {
            let mut blocks = vec![&block];
            if let Some(inner) = block.index.as_deref() {
                blocks.push(inner);
            }
            for b in blocks {
                if let Some(n) = b.number_of_shards.as_ref().and_then(as_u32) {
                    shards = n;
                }
                if let Some(n) = b.number_of_replicas.as_ref().and_then(as_u32) {
                    replicas = n;
                }
                if let Some(n) = b.total_fields_limit.as_ref().and_then(as_u32) {
                    total_fields_limit = Some(n as usize);
                }
                if let Some(n) = b.mapping_depth_limit.as_ref().and_then(as_u32) {
                    mapping_depth_limit = Some(n as usize);
                }
                if let Some(flag) = b.ignore_malformed.as_ref().and_then(as_bool) {
                    ignore_malformed = Some(flag);
                }
                if let Some(flag) = b.coerce.as_ref().and_then(as_bool) {
                    coerce = Some(flag);
                }
                if let Some(raw) = b.refresh_interval.as_ref() {
                    let text = match raw {
                        Scalar::Num(n) => n.to_string(),
                        Scalar::Text(s) => s.clone(),
                    };
                    if strict {
                        refresh_interval_ms = Some(parse_refresh_interval_setting(&text)?);
                    } else if let Some(ms) = parse_refresh_interval_legacy(&text) {
                        refresh_interval_ms = Some(ms);
                    }
                }
                let idle_after = b
                    .search_idle_after
                    .as_ref()
                    .map(|raw| match raw {
                        Scalar::Num(n) => n.to_string(),
                        Scalar::Text(s) => s.clone(),
                    })
                    .or_else(|| {
                        let after = b.search.as_ref()?.get("idle")?.get("after")?;
                        Some(
                            after
                                .as_str()
                                .map_or_else(|| after.to_string(), str::to_owned),
                        )
                    });
                if let Some(text) = idle_after {
                    if strict {
                        parse_time_value_ms("index.search.idle.after", &text)?;
                    }
                    extra.insert("index.search.idle.after".to_owned(), text);
                }
                if let Some(raw) = b.gc_deletes.as_ref() {
                    let text = match raw {
                        Scalar::Num(n) => n.to_string(),
                        Scalar::Text(s) => s.clone(),
                    };
                    if strict {
                        parse_gc_deletes_ms(&text)?;
                    }
                    extra.insert("index.gc_deletes".to_owned(), text);
                }
                for (name, flag) in [
                    ("read", b.blocks_read.as_ref()),
                    ("write", b.blocks_write.as_ref()),
                    ("read_only", b.blocks_read_only.as_ref()),
                    (
                        "read_only_allow_delete",
                        b.blocks_read_only_allow_delete.as_ref(),
                    ),
                    ("metadata", b.blocks_metadata.as_ref()),
                ] {
                    if let Some(flag) = flag.and_then(as_bool) {
                        extra.insert(format!("index.blocks.{name}"), flag.to_string());
                    }
                }
                if let Some(blocks) = b.blocks.as_ref() {
                    for (name, flag) in [
                        ("read", blocks.read.as_ref()),
                        ("write", blocks.write.as_ref()),
                        ("read_only", blocks.read_only.as_ref()),
                        (
                            "read_only_allow_delete",
                            blocks.read_only_allow_delete.as_ref(),
                        ),
                        ("metadata", blocks.metadata.as_ref()),
                    ] {
                        if let Some(flag) = flag.and_then(as_bool) {
                            extra.insert(format!("index.blocks.{name}"), flag.to_string());
                        }
                    }
                }
                if let Some(serde_json::Value::Object(analysis)) = analysis_of(b).as_ref() {
                    if let Ok(serialized) =
                        serde_json::to_string(&serde_json::Value::Object(analysis.clone()))
                    {
                        extra.insert("__quorix_analysis".to_owned(), serialized);
                    }
                    if let Some(normalizers) = analysis
                        .get("normalizer")
                        .and_then(serde_json::Value::as_object)
                    {
                        for (name, def) in normalizers {
                            let filters = match def.get("filter") {
                                Some(serde_json::Value::String(s)) => s.clone(),
                                Some(serde_json::Value::Array(items)) => items
                                    .iter()
                                    .filter_map(serde_json::Value::as_str)
                                    .collect::<Vec<_>>()
                                    .join(","),
                                _ => String::new(),
                            };
                            extra.insert(format!("__quorix_normalizer.{name}"), filters);
                        }
                    }
                }
                if let Some(m) = b.mapping.as_ref() {
                    if let Some(n) = m
                        .total_fields
                        .as_ref()
                        .and_then(|tf| tf.limit.as_ref())
                        .and_then(as_u32)
                    {
                        total_fields_limit = Some(n as usize);
                    }
                    if let Some(n) = m
                        .depth
                        .as_ref()
                        .and_then(|d| d.limit.as_ref())
                        .and_then(as_u32)
                    {
                        mapping_depth_limit = Some(n as usize);
                    }
                    if let Some(flag) = m.ignore_malformed.as_ref().and_then(as_bool) {
                        ignore_malformed = Some(flag);
                    }
                    if let Some(flag) = m.coerce.as_ref().and_then(as_bool) {
                        coerce = Some(flag);
                    }
                }
            }
        }
    }
    if let Some(flat) = flat_analysis {
        let mut base = extra
            .get("__quorix_analysis")
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        crate::analysis_flat::merge_json(&mut base, flat);
        if let Ok(serialized) = serde_json::to_string(&base) {
            extra.insert("__quorix_analysis".to_owned(), serialized);
        }
    }
    let mut settings = IndexSettings::new(shards, replicas);
    if let Some(limit) = total_fields_limit {
        settings.total_fields_limit = limit;
    }
    if let Some(depth_limit) = mapping_depth_limit {
        settings.mapping_depth_limit = depth_limit;
    }
    if let Some(flag) = ignore_malformed {
        settings.ignore_malformed = flag;
    }
    if let Some(flag) = coerce {
        settings.coerce = flag;
    }
    if let Some(ms) = refresh_interval_ms {
        settings.refresh_interval_ms = ms;
        settings.extra.insert(
            "__quorix_refresh_interval_explicit".to_owned(),
            "true".to_owned(),
        );
    }
    crate::index_settings::validate_analysis_limits(&extra)?;
    let routing_shards = match extra.get("index.number_of_routing_shards") {
        Some(raw) => raw
            .trim()
            .parse::<u32>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!(
                    "Failed to parse value [{raw}] for setting [index.number_of_routing_shards]"
                ),
            })?,
        None => default_routing_shards(shards),
    };
    if routing_shards < shards {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "index.number_of_routing_shards [{routing_shards}] must be >= index.number_of_shards [{shards}]"
            ),
        });
    }
    if routing_shards != shards && !routing_shards.is_multiple_of(shards) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "the number of source shards [{shards}] must be a factor of [{routing_shards}]"
            ),
        });
    }
    settings.routing_num_shards = routing_shards;
    settings.routing_factor = routing_shards / shards.max(1);
    settings.extra.extend(extra);
    settings.extra.extend(collect_similarity_settings(body));
    settings
        .extra
        .entry("index.creation_date".to_owned())
        .or_insert_with(|| default_creation_date_ms.to_string());
    quorix_index::validate_similarity_settings(&settings.extra)?;
    settings.validate()?;
    Ok(settings)
}

/// The routing shards of a new index: the largest `shards * 2^n` up to 1024, at least one split.
pub(crate) fn default_routing_shards(shards: u32) -> u32 {
    let shards = shards.max(1);
    let log2_shards = 32 - (shards - 1).leading_zeros();
    let splits = 10u32.saturating_sub(log2_shards).max(1);
    shards.saturating_mul(1u32 << splits.min(20))
}

/// Collects the `index.similarity.<name>.<key>` entries of a create-index body as flat settings.
fn collect_similarity_settings(body: &[u8]) -> BTreeMap<String, String> {
    fn walk(prefix: &str, value: &serde_json::Value, out: &mut BTreeMap<String, String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, child) in map {
                    let full = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    walk(&full, child, out);
                }
            }
            serde_json::Value::String(text) => {
                out.insert(prefix.to_owned(), text.clone());
            }
            serde_json::Value::Null => {}
            other => {
                out.insert(prefix.to_owned(), other.to_string());
            }
        }
    }
    let mut out = BTreeMap::new();
    if let Ok(root) = serde_json::from_slice::<serde_json::Value>(body)
        && let Some(settings) = root.get("settings")
    {
        let mut flat = BTreeMap::new();
        walk("", settings, &mut flat);
        for (key, value) in flat {
            let full = if key.starts_with("index.") {
                key
            } else {
                format!("index.{key}")
            };
            if full.starts_with("index.similarity.") {
                out.insert(full, value);
            }
        }
    }
    out
}

const QUORIX_ROOT_FIELD: &str = "_quorix_root";

fn mapping_has_nested_fields(mapping: &IndexMapping) -> bool {
    fn walk(fields: &BTreeMap<String, FieldMapping>) -> bool {
        fields
            .values()
            .any(|f| f.field_type == FieldType::Nested || walk(&f.sub_fields))
    }
    walk(&mapping.fields)
}

fn mapping_has_join_or_nested_fields(mapping: &IndexMapping) -> bool {
    fn walk(fields: &BTreeMap<String, FieldMapping>) -> bool {
        fields.values().any(|f| {
            matches!(f.field_type, FieldType::Join | FieldType::Nested) || walk(&f.sub_fields)
        })
    }
    walk(&mapping.fields)
}

pub(crate) fn lookup_mapping_field<'a>(
    mapping: &'a IndexMapping,
    path: &str,
) -> Option<&'a FieldMapping> {
    if path.ends_with('.')
        && let Some(exact) = mapping.fields.get(path)
    {
        return Some(exact);
    }
    let mut parts = path.split('.');
    let first = parts.next()?;
    let mut cur = mapping.fields.get(first)?;
    for part in parts {
        cur = cur.sub_fields.get(part)?;
    }
    Some(cur)
}

/// Collects `field path -> scaling_factor` for every `scaled_float` field of `mapping`,
/// including object properties and multi-fields.
fn scaled_field_factors(mapping: &IndexMapping) -> BTreeMap<String, f64> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, f64>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::ScaledFloat {
                out.insert(path.clone(), field.scaling_factor.unwrap_or(1.0));
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

/// Collects `field path -> explicit date format` for every `date` field of `mapping` that maps a
/// `format`, including object properties and multi-fields.
fn date_field_formats(mapping: &IndexMapping) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if matches!(
                field.field_type,
                FieldType::Date | FieldType::DateNanos | FieldType::DateRange
            ) && let Some(fmt) = quorix_index::field_date_format(field)
            {
                out.insert(path.clone(), fmt.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

/// Collects `field path -> normalizer filter list` of every normalized `keyword` field,
/// including multi-fields.
fn keyword_normalizer_filters(
    mapping: &IndexMapping,
    extra: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if matches!(field.field_type, FieldType::Keyword | FieldType::Wildcard)
                && quorix_index::field_normalizer(field).is_some()
                && let Some(filters) = quorix_index::field_normalizer_filters(field)
            {
                out.insert(path.clone(), filters.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let snapshot = quorix_index::mapping_with_normalizer_filters(mapping, extra);
    let mut out = BTreeMap::new();
    walk("", &snapshot.fields, &mut out);
    out
}

/// Collects `field path -> value` of every `constant_keyword` field with a value.
fn constant_keyword_values(mapping: &IndexMapping) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::ConstantKeyword
                && let Some(value) = field.constant_value.as_deref()
            {
                out.insert(path.clone(), value.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

fn flat_object_root_doc_values_error(field: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "Field [{field}] of type [flat_object] does not support doc_value in root field"
        ),
    }
}

/// Collects `alias path -> target path` for every `alias` field of `mapping`, including object
/// properties and multi-fields.
fn alias_field_targets(mapping: &IndexMapping) -> BTreeMap<String, String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut BTreeMap<String, String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if field.field_type == FieldType::Alias
                && let Some(target) = field.alias_path.as_deref()
            {
                out.insert(path.clone(), target.to_owned());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = BTreeMap::new();
    walk("", &mapping.fields, &mut out);
    out
}

/// Records the mapped `scaling_factor` on every sort clause over a `scaled_float` field so the
/// search layer can exchange its sort values and `search_after` cursors as decoded doubles.
pub(crate) fn annotate_scaled_float_sorts(
    sort: &mut [quorix_search::SortSpec],
    mapping: &IndexMapping,
) {
    for spec in sort {
        if let quorix_search::SortField::Field(name) = &spec.field
            && let Some(f) = lookup_mapping_field(mapping, name)
            && f.field_type == FieldType::ScaledFloat
        {
            spec.scaled_float_factor = Some(f.scaling_factor.unwrap_or(1.0));
        }
    }
}

/// Turns the `missing` value of a sort over a `date` field into epoch milliseconds, the way the
/// field reads its own values.
pub(crate) fn convert_sort_missing(sort: &mut [quorix_search::SortSpec], mapping: &IndexMapping) {
    use quorix_search::SortValue;
    for spec in sort {
        let quorix_search::SortField::Field(name) = &spec.field else {
            continue;
        };
        let quorix_search::SortMissing::Custom(value) = &spec.missing else {
            continue;
        };
        let Some(field) = lookup_mapping_field(mapping, name) else {
            continue;
        };
        let converted = match (field.field_type, value) {
            (FieldType::Date, SortValue::Keyword(text)) => {
                quorix_index::mapping::date::parse_explicit_date_str(text).map(SortValue::I64)
            }
            // A boolean column sorts `false` before `true`; numbers and text read as booleans.
            (FieldType::Boolean, SortValue::I64(n)) => Some(SortValue::Bool(*n != 0)),
            (FieldType::Boolean, SortValue::U64(n)) => Some(SortValue::Bool(*n != 0)),
            (FieldType::Boolean, SortValue::F64(n)) => Some(SortValue::Bool(*n != 0.0)),
            (FieldType::Boolean, SortValue::Keyword(text)) => match text.as_str() {
                "true" => Some(SortValue::Bool(true)),
                "false" | "" => Some(SortValue::Bool(false)),
                _ => None,
            },
            _ => None,
        };
        if let Some(converted) = converted {
            spec.missing = quorix_search::SortMissing::Custom(converted);
        }
    }
}

fn is_under_nested_path(mapping: &IndexMapping, path: &str) -> bool {
    let mut cur_map = &mapping.fields;
    let mut chain = Vec::new();
    let parts: Vec<&str> = path.split('.').collect();
    for (at, part) in parts.iter().enumerate() {
        let Some(field) = cur_map.get(*part) else {
            break;
        };
        if field.field_type == FieldType::Nested {
            if at + 1 == parts.len() {
                return true;
            }
            chain.push((
                field.include_in_parent == Some(true),
                field.include_in_root == Some(true),
            ));
        }
        cur_map = &field.sub_fields;
    }
    // The root document carries copies of what the `include_in_*` flags pass up.
    !chain.is_empty() && !crate::nested_split::reaches_root(&chain)
}

/// The `search_as_you_type` field that `field` is, or whose `_<n>gram` sub-field it is.
fn search_as_you_type_parent<'a>(mapping: &IndexMapping, field: &'a str) -> Option<&'a str> {
    let is_sayt = |path: &str| {
        lookup_mapping_field(mapping, path)
            .is_some_and(|f| f.field_type == FieldType::SearchAsYouType)
    };
    if is_sayt(field) {
        return Some(field);
    }
    let (parent, suffix) = field.rsplit_once("._")?;
    let size = suffix.strip_suffix("gram")?;
    (matches!(size, "2" | "3" | "4") && is_sayt(parent)).then_some(parent)
}

/// Returns the mapping of `path` when it is a keyword field with a `normalizer`.
fn normalized_keyword_field<'a>(mapping: &'a IndexMapping, path: &str) -> Option<&'a FieldMapping> {
    lookup_mapping_field(mapping, path).filter(|f| {
        matches!(f.field_type, FieldType::Keyword | FieldType::Wildcard)
            && quorix_index::field_normalizer(f).is_some()
    })
}

/// Turns the single-token text of a phrase-like query on a `keyword` or `boolean` field into
/// the `term` query on it: neither field type indexes positions, so the phrase is a term.
fn single_token_term_on_exact_field(
    mapping: &IndexMapping,
    path: &str,
    text: &str,
    boost: f32,
) -> Option<quorix_query::Query> {
    let field = lookup_mapping_field(mapping, path)?;
    if !matches!(field.field_type, FieldType::Keyword | FieldType::Boolean) {
        return None;
    }
    let token = text.trim();
    if token.is_empty() || token.chars().any(char::is_whitespace) {
        return None;
    }
    let value = if field.field_type == FieldType::Boolean {
        match token {
            "true" | "false" => token.to_owned(),
            _ => return None,
        }
    } else {
        token.to_owned()
    };
    Some(quorix_query::Query::Term(quorix_query::TermQuery {
        doc_freq: None,
        field: path.to_owned(),
        value: quorix_query::TermValue::String(value),
        boost,
    }))
}

/// Answers a leaf query on a `constant_keyword` field: every document carries the mapped value,
/// so the query matches all documents or none, with the query boost as the score.
fn constant_keyword_leaf(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
) -> Option<quorix_query::Query> {
    let field = quorix_query::constant_keyword_leaf_field(query)?;
    let mapped = lookup_mapping_field(mapping, field)
        .filter(|f| f.field_type == FieldType::ConstantKeyword)?;
    let value = mapped.constant_value.as_deref()?;
    quorix_query::constant_keyword_answer(query, value)
}

/// Applies the `boost` mapping parameter of the field to `term` and `match` queries on it; `terms`
/// and `range` queries ignore it, as in OpenSearch.
fn rewrite_scaled_and_root_nested(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    in_nested: bool,
) -> QuorixResult<quorix_query::Query> {
    use quorix_query::Query;
    let mut out = rewrite_scaled_and_root_nested_inner(query, mapping, in_nested)?;
    split_keyword_match(mapping, &mut out);
    let field = match &out {
        Query::Term(q) => &q.field,
        Query::Match(q) => &q.field,
        _ => return Ok(out),
    };
    let boost = lookup_mapping_field(mapping, field).map_or(1.0, |f| {
        let params = quorix_index::field_params(f);
        if params.boost.to_bits() == 1.0_f32.to_bits() {
            1.0
        } else {
            params.boost
        }
    });
    if boost.to_bits() == 1.0_f32.to_bits() {
        return Ok(out);
    }
    match &mut out {
        Query::Term(q) => q.boost *= boost,
        Query::Match(q) => q.boost *= boost,
        _ => {}
    }
    Ok(out)
}

/// Makes `match` on a keyword field with `split_queries_on_whitespace` analyze the query text
/// into whitespace separated terms.
fn split_keyword_match(mapping: &IndexMapping, out: &mut quorix_query::Query) {
    let splits = |field: &str| {
        let name = field.split('^').next().unwrap_or(field);
        lookup_mapping_field(mapping, name).is_some_and(|f| {
            f.field_type == FieldType::Keyword
                && quorix_index::field_params(f).split_queries_on_whitespace
        })
    };
    match out {
        quorix_query::Query::Match(q) if q.analyzer.is_none() && splits(&q.field) => {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::MatchPhrase(q) if q.analyzer.is_none() && splits(&q.field) => {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::MatchBoolPrefix(q) if q.analyzer.is_none() && splits(&q.field) => {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::MultiMatch(q)
            if q.analyzer.is_none()
                && !q.fields.is_empty()
                && q.fields.iter().all(|f| splits(f)) =>
        {
            q.analyzer = Some("whitespace".to_owned());
        }
        quorix_query::Query::QueryString(q) if q.analyzer.is_none() => {
            let targets: Vec<&str> = if q.fields.is_empty() {
                q.default_field.iter().map(String::as_str).collect()
            } else {
                q.fields.iter().map(String::as_str).collect()
            };
            if !targets.is_empty() && targets.iter().all(|f| splits(f)) {
                q.analyzer = Some("whitespace".to_owned());
            }
        }
        quorix_query::Query::SimpleQueryString(q)
            if q.analyzer.is_none()
                && !q.fields.is_empty()
                && q.fields.iter().all(|f| splits(f)) =>
        {
            q.analyzer = Some("whitespace".to_owned());
        }
        _ => {}
    }
}

fn rewrite_scaled_and_root_nested_inner(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    in_nested: bool,
) -> QuorixResult<quorix_query::Query> {
    use quorix_query::{MatchNoneQuery, Query};
    let match_none = || Query::MatchNone(MatchNoneQuery);
    if let Some(answer) = constant_keyword_leaf(query, mapping) {
        return Ok(answer);
    }
    if let Some(with_boosts) = crate::mapping_boost::attach(query, mapping) {
        return Ok(with_boosts);
    }
    match query {
        Query::Term(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                let sf = f.scaling_factor.unwrap_or(1.0);
                let mut out = q.clone();
                out.value = quorix_query::scaled::encode_term_value(&q.value, sf)?;
                return Ok(Query::Term(out));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field)
                && let quorix_query::TermValue::String(text) = &q.value
            {
                let mut out = q.clone();
                out.value = quorix_query::TermValue::String(
                    quorix_index::normalize_keyword_query_value(f, text).into_owned(),
                );
                return Ok(Query::Term(out));
            }
            Ok(query.clone())
        }
        Query::Terms(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                let sf = f.scaling_factor.unwrap_or(1.0);
                let mut out = q.clone();
                out.values = q
                    .values
                    .iter()
                    .map(|v| quorix_query::scaled::encode_term_value(v, sf))
                    .collect::<QuorixResult<_>>()?;
                return Ok(Query::Terms(out));
            }
            if q.values.len() == 1
                && lookup_mapping_field(mapping, &q.field)
                    .is_some_and(|f| f.field_type == FieldType::Boolean)
            {
                return Ok(Query::Term(quorix_query::TermQuery {
                    doc_freq: None,
                    field: q.field.clone(),
                    value: q.values[0].clone(),
                    boost: q.boost,
                }));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                for v in &mut out.values {
                    if let quorix_query::TermValue::String(text) = v {
                        *text = quorix_index::normalize_keyword_query_value(f, text).into_owned();
                    }
                }
                return Ok(Query::Terms(out));
            }
            Ok(query.clone())
        }
        Query::Range(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                let sf = f.scaling_factor.unwrap_or(1.0);
                let mut out = q.clone();
                out.lower = quorix_query::scaled::encode_range_bound(&q.lower, sf)?;
                out.upper = quorix_query::scaled::encode_range_bound(&q.upper, sf)?;
                return Ok(Query::Range(out));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let norm = |b: &quorix_query::RangeBound| match b {
                    quorix_query::RangeBound::Included(quorix_query::RangeValue::Keyword(t)) => {
                        quorix_query::RangeBound::Included(quorix_query::RangeValue::Keyword(
                            quorix_index::normalize_keyword_query_value(f, t).into_owned(),
                        ))
                    }
                    quorix_query::RangeBound::Excluded(quorix_query::RangeValue::Keyword(t)) => {
                        quorix_query::RangeBound::Excluded(quorix_query::RangeValue::Keyword(
                            quorix_index::normalize_keyword_query_value(f, t).into_owned(),
                        ))
                    }
                    other => other.clone(),
                };
                let mut out = q.clone();
                out.lower = norm(&q.lower);
                out.upper = norm(&q.upper);
                return Ok(Query::Range(out));
            }
            Ok(query.clone())
        }
        Query::Exists(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            Ok(query.clone())
        }
        Query::Match(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if q.fuzzy.is_none()
                && let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
            {
                match quorix_query::scaled::single_token_term(
                    &q.field,
                    &q.query,
                    q.boost,
                    f.scaling_factor.unwrap_or(1.0),
                ) {
                    Ok(Some(term)) => return Ok(term),
                    Ok(None) => {}
                    Err(_) if q.lenient => return Ok(match_none()),
                    Err(err) => return Err(err),
                }
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.query = quorix_index::normalize_keyword_query_value(f, &q.query).into_owned();
                return Ok(Query::Match(out));
            }
            if q.analyzer.is_none()
                && let Some(field) = lookup_mapping_field(mapping, &q.field)
                && let Some(sa) = quorix_index::field_search_analyzer(field)
            {
                let mut out = q.clone();
                out.analyzer = Some(sa.to_owned());
                return Ok(Query::Match(out));
            }
            Ok(query.clone())
        }
        Query::MatchPhrase(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::ScaledFloat
                && let Some(term) = quorix_query::scaled::single_token_term(
                    &q.field,
                    &q.query,
                    q.boost,
                    f.scaling_factor.unwrap_or(1.0),
                )?
            {
                return Ok(term);
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.query = quorix_index::normalize_keyword_query_value(f, &q.query).into_owned();
                return Ok(Query::MatchPhrase(out));
            }
            if let Some(term) =
                single_token_term_on_exact_field(mapping, &q.field, &q.query, q.boost)
            {
                return Ok(term);
            }
            if q.analyzer.is_none()
                && let Some(field) = lookup_mapping_field(mapping, &q.field)
                && let Some(sa) = quorix_index::field_search_analyzer(field)
            {
                let mut out = q.clone();
                out.analyzer = Some(sa.to_owned());
                return Ok(Query::MatchPhrase(out));
            }
            Ok(query.clone())
        }
        Query::MatchPhrasePrefix(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if q.analyzer.is_none()
                && let Some(field) = lookup_mapping_field(mapping, &q.field)
                && let Some(sa) = quorix_index::field_search_analyzer(field)
            {
                let mut out = q.clone();
                out.analyzer = Some(sa.to_owned());
                return Ok(Query::MatchPhrasePrefix(out));
            }
            Ok(query.clone())
        }
        Query::MatchBoolPrefix(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = lookup_mapping_field(mapping, &q.field)
                && f.field_type == FieldType::Boolean
                && let Some(term) =
                    single_token_term_on_exact_field(mapping, &q.field, &q.query, q.boost)
            {
                return Ok(term);
            }
            let mut out = q.clone();
            if let Some(field) = lookup_mapping_field(mapping, &q.field) {
                if q.analyzer.is_none()
                    && let Some(sa) = quorix_index::field_search_analyzer(field)
                {
                    out.analyzer = Some(sa.to_owned());
                }
                if let Some(boost) = crate::mapping_boost::field_boost(mapping, &q.field) {
                    out.mapping_boost *= boost;
                }
            }
            Ok(Query::MatchBoolPrefix(out))
        }
        Query::Prefix(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(parent) = search_as_you_type_parent(mapping, &q.field)
                && (1..=20).contains(&q.value.chars().count())
            {
                // A prefix of a `search_as_you_type` field is a term of its `_index_prefix` field.
                return Ok(Query::ConstantScore(quorix_query::ConstantScoreQuery {
                    filter: Box::new(Query::Term(quorix_query::TermQuery {
                        field: format!("{parent}._index_prefix"),
                        value: quorix_query::TermValue::String(q.value.clone()),
                        doc_freq: None,
                        boost: 1.0,
                    })),
                    boost: q.boost,
                }));
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.value = quorix_index::normalize_keyword_query_value(f, &q.value).into_owned();
                return Ok(Query::Prefix(out));
            }
            Ok(query.clone())
        }
        Query::Wildcard(q) => {
            if !in_nested && is_under_nested_path(mapping, &q.field) {
                return Ok(match_none());
            }
            if let Some(f) = normalized_keyword_field(mapping, &q.field) {
                let mut out = q.clone();
                out.value = quorix_index::normalize_keyword_query_value(f, &q.value).into_owned();
                return Ok(Query::Wildcard(out));
            }
            Ok(query.clone())
        }
        Query::Regexp(q) if !in_nested && is_under_nested_path(mapping, &q.field) => {
            Ok(match_none())
        }
        Query::Regexp(q)
            if normalized_keyword_field(mapping, &q.field)
                .is_some_and(|f| f.field_type == FieldType::Wildcard) =>
        {
            // Only a `wildcard` field normalizes the pattern of a regexp query.
            let f = normalized_keyword_field(mapping, &q.field).expect("checked above");
            let mut out = q.clone();
            out.value = quorix_index::normalize_keyword_query_value(f, &q.value).into_owned();
            Ok(Query::Regexp(out))
        }
        Query::Fuzzy(q) if !in_nested && is_under_nested_path(mapping, &q.field) => {
            Ok(match_none())
        }
        Query::Bool(q) => {
            let mut out = q.clone();
            out.must = q
                .must
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            out.filter = q
                .filter
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            out.should = q
                .should
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            out.must_not = q
                .must_not
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::Bool(out))
        }
        Query::ConstantScore(q) => {
            let mut out = q.clone();
            out.filter = Box::new(rewrite_scaled_and_root_nested(
                &q.filter, mapping, in_nested,
            )?);
            Ok(Query::ConstantScore(out))
        }
        Query::Boosting(q) => {
            let mut out = q.clone();
            out.positive = Box::new(rewrite_scaled_and_root_nested(
                &q.positive,
                mapping,
                in_nested,
            )?);
            out.negative = Box::new(rewrite_scaled_and_root_nested(
                &q.negative,
                mapping,
                in_nested,
            )?);
            Ok(Query::Boosting(out))
        }
        Query::DisMax(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::DisMax(out))
        }
        Query::FunctionScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            for f in &mut out.functions {
                if let Some(filter) = &f.filter {
                    f.filter = Some(rewrite_scaled_and_root_nested(filter, mapping, in_nested)?);
                }
            }
            Ok(Query::FunctionScore(out))
        }
        Query::ScriptScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            Ok(Query::ScriptScore(out))
        }
        Query::Sltr(q) => Ok(Query::Sltr(q.try_map_queries(|inner| {
            rewrite_scaled_and_root_nested(inner, mapping, in_nested)
        })?)),
        Query::Pinned(q) => {
            let mut out = q.clone();
            out.organic = Box::new(rewrite_scaled_and_root_nested(
                &q.organic, mapping, in_nested,
            )?);
            Ok(Query::Pinned(out))
        }
        Query::HasChild(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            Ok(Query::HasChild(out))
        }
        Query::HasParent(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(
                &q.query, mapping, in_nested,
            )?);
            Ok(Query::HasParent(out))
        }
        Query::Knn(q) => {
            let mut out = q.clone();
            if let Some(filter) = &q.filter {
                out.filter = Some(Box::new(rewrite_scaled_and_root_nested(
                    filter, mapping, in_nested,
                )?));
            }
            Ok(Query::Knn(out))
        }
        Query::Hybrid(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|c| rewrite_scaled_and_root_nested(c, mapping, in_nested))
                .collect::<QuorixResult<_>>()?;
            if let Some(filter) = &q.filter {
                out.filter = Some(Box::new(rewrite_scaled_and_root_nested(
                    filter, mapping, in_nested,
                )?));
            }
            Ok(Query::Hybrid(out))
        }
        Query::Nested(q) => {
            let is_nested = lookup_mapping_field(mapping, &q.path)
                .is_some_and(|f| f.field_type == FieldType::Nested);
            if !is_nested {
                if q.ignore_unmapped {
                    return Ok(match_none());
                }
                return Err(QuorixError::QueryShard {
                    reason: format!(
                        "failed to create query: [nested] failed to find nested object under path [{}]",
                        q.path
                    ),
                    cause: None,
                });
            }
            let mut out = q.clone();
            out.query = Box::new(rewrite_scaled_and_root_nested(&q.query, mapping, true)?);
            Ok(Query::Nested(out))
        }
        Query::GeoBoundingBox(q) => check_geo_field(
            query,
            mapping,
            &q.field,
            q.ignore_unmapped,
            "geo_bounding_box",
        ),
        Query::GeoDistance(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_distance")
        }
        Query::GeoPolygon(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_polygon")
        }
        Query::GeoGrid(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_grid")
        }
        Query::GeoShape(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "geo_shape")
        }
        Query::XyShape(q) => {
            check_geo_field(query, mapping, &q.field, q.ignore_unmapped, "xy_shape")
        }
        _ => Ok(query.clone()),
    }
}

/// Checks that the field of a spatial query is mapped with a type the query can read. An unmapped
/// field matches nothing with `ignore_unmapped` and fails the request without it.
fn check_geo_field(
    query: &Query,
    mapping: &IndexMapping,
    field: &str,
    ignore_unmapped: bool,
    query_name: &str,
) -> QuorixResult<Query> {
    let Some(mapped) = lookup_mapping_field(mapping, field) else {
        if ignore_unmapped {
            return Ok(Query::MatchNone(quorix_query::MatchNoneQuery));
        }
        if field == "_id" && matches!(query_name, "geo_shape" | "xy_shape") {
            return Err(QuorixError::QueryShard {
                reason: format!(
                    "Field [_id] is of unsupported type [_id] for [{query_name}] query"
                ),
                cause: None,
            });
        }
        let reason = match query_name {
            "geo_polygon" => format!("failed to find geo_point field [{field}]"),
            "geo_shape" | "xy_shape" => format!("failed to find type for field [{field}]"),
            _ => format!("failed to find geo field [{field}]"),
        };
        return Err(QuorixError::QueryShard {
            reason,
            cause: None,
        });
    };
    let field_type = mapped.field_type;
    let supported = match query_name {
        "geo_polygon" => field_type == FieldType::GeoPoint,
        "xy_shape" => matches!(field_type, FieldType::XyPoint | FieldType::XyShape),
        // A derived field computes its geometry from a script.
        _ => matches!(
            field_type,
            FieldType::GeoPoint | FieldType::GeoShape | FieldType::Derived
        ),
    };
    if supported {
        return Ok(query.clone());
    }
    let type_name = field_type.as_str();
    Err(QuorixError::QueryShard {
        reason: match query_name {
            "geo_polygon" => format!("field [{field}] is not a geo_point field"),
            "geo_shape" | "xy_shape" => format!(
                "Field [{field}] is of unsupported type [{type_name}] for [{query_name}] query"
            ),
            _ => format!(
                "type [{type_name}] for field [{field}] is not supported for [{query_name}] queries. Must be one of [geo_point] or [geo_shape]"
            ),
        },
        cause: None,
    })
}

pub(crate) fn extract_mapped_derived_fields(
    mapping: &IndexMapping,
) -> BTreeMap<String, quorix_index::DerivedFieldSpec> {
    use quorix_index::mapping::schema::{
        FIELD_META_DERIVED_FORMAT, FIELD_META_DERIVED_IGNORE_MALFORMED,
        FIELD_META_DERIVED_PREFILTER_FIELD, FIELD_META_DERIVED_PROPERTIES,
        FIELD_META_DERIVED_SCRIPT_LANG, FIELD_META_DERIVED_SCRIPT_SOURCE, FIELD_META_DERIVED_TYPE,
    };
    let mut out = BTreeMap::new();
    for (name, fm) in &mapping.fields {
        if fm.field_type != FieldType::Derived {
            continue;
        }
        let Some(meta) = fm.meta.as_ref() else {
            continue;
        };
        let Some(type_str) = meta.get(FIELD_META_DERIVED_TYPE).map(String::as_str) else {
            continue;
        };
        let Some(source) = meta.get(FIELD_META_DERIVED_SCRIPT_SOURCE).cloned() else {
            continue;
        };
        let Ok(field_type) = quorix_index::DerivedFieldType::parse(type_str) else {
            continue;
        };
        let mut spec = quorix_index::DerivedFieldSpec::new(field_type, source);
        if let Some(lang) = meta.get(FIELD_META_DERIVED_SCRIPT_LANG) {
            spec.script.lang.clone_from(lang);
        }
        spec.prefilter_field = meta.get(FIELD_META_DERIVED_PREFILTER_FIELD).cloned();
        spec.format = meta.get(FIELD_META_DERIVED_FORMAT).cloned();
        if let Some(ign) = meta.get(FIELD_META_DERIVED_IGNORE_MALFORMED) {
            spec.ignore_malformed = ign.eq_ignore_ascii_case("true");
        }
        if let Some(raw) = meta.get(FIELD_META_DERIVED_PROPERTIES) {
            spec.properties = serde_json::from_str(raw).unwrap_or_default();
        }
        out.insert(name.clone(), spec);
    }
    out
}

/// Evaluates a top-level `derived` query across `segments`, restricting candidates to root
/// documents (`_quorix_root = "1"`) when the index mapping contains `nested` fields so child
/// documents without parent fields do not trigger Painless missing-field errors.
fn evaluate_derived_query_ids(
    segments: &[Arc<dyn SegmentReader>],
    mapping: Option<&IndexMapping>,
    field_name: &str,
    spec: &quorix_index::DerivedFieldSpec,
    query: &Query,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Vec<String>> {
    let has_nested = mapping.is_some_and(mapping_has_nested_fields);
    let mut matching_ids = Vec::new();
    for seg in segments {
        let matching_docs: Vec<u32> = if has_nested {
            let mut eval = quorix_query::DerivedFieldEvaluator::compile(field_name, spec.clone())?;
            let root_q = Query::Term(quorix_query::TermQuery {
                doc_freq: None,
                field: QUORIX_ROOT_FIELD.to_owned(),
                value: quorix_query::TermValue::String("1".to_owned()),
                boost: 1.0,
            });
            let opts = quorix_query::QueryExecOptions::default();
            let root_hits = quorix_query::execute_query_on_segment(
                &root_q,
                seg.as_ref(),
                sec,
                analyzers,
                opts,
            )?;
            let candidates: Vec<u32> = root_hits.hits.into_iter().map(|h| h.doc_id).collect();
            let sources: Vec<Option<Vec<u8>>> =
                if eval.references_source() && !candidates.is_empty() {
                    let raw = block_on_ready(seg.fetch_stored_sources(&candidates, sec))?;
                    raw.into_iter()
                        .map(|maybe| {
                            maybe
                                .map(|b| quorix_search::derived::project_source_for_script(&b, sec))
                                .transpose()
                        })
                        .collect::<QuorixResult<Vec<_>>>()?
                } else {
                    vec![None; candidates.len()]
                };
            let mut docs = Vec::new();
            for (&doc_id, maybe_src) in candidates.iter().zip(sources.iter()) {
                let emitted = quorix_search::derived::eval_derived_for_doc(
                    seg.as_ref(),
                    doc_id,
                    &mut eval,
                    sec,
                    maybe_src.as_deref(),
                )?;
                if quorix_query::emitted_values_match_query(&emitted, query) {
                    docs.push(doc_id);
                }
            }
            docs
        } else {
            quorix_search::derived::execute_derived_query_on_segment(
                seg.as_ref(),
                field_name,
                spec,
                query,
                sec,
                analyzers,
            )?
            .matching_docs
        };
        if matching_docs.is_empty() {
            continue;
        }
        let id_idx = seg.id_primary_index(sec);
        let mut by_doc: HashMap<u32, String> = HashMap::new();
        for (id, entry) in id_idx.iter().flatten() {
            by_doc.insert(entry.doc_id, id.to_owned());
        }
        for doc_id in matching_docs {
            matching_ids.push(by_doc.remove(&doc_id).unwrap_or_else(|| doc_id.to_string()));
        }
    }
    Ok(matching_ids)
}

/// Encodes `scaled_float` literals inside the queries of `filter` / `filters`
/// aggregations (recursively through sub-aggregations), which never pass
/// through [`rewrite_query_for_index`].
fn rewrite_agg_tree_scaled(
    tree: &quorix_agg::AggTree,
    mapping: &IndexMapping,
) -> QuorixResult<quorix_agg::AggTree> {
    use quorix_agg::{AggKind, FiltersInput};
    let mut out = tree.clone();
    for spec in out.aggs.values_mut() {
        match &mut spec.kind {
            AggKind::Terms(t) => {
                // An `ip` terms aggregation can only substitute a valid IP literal for missing.
                if let Some(quorix_agg::TermsMissing::String(m)) = &t.missing
                    && lookup_mapping_field(mapping, &t.field)
                        .is_some_and(|f| f.field_type == FieldType::Ip)
                    && m.parse::<std::net::IpAddr>().is_err()
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("'{m}' is not an IP string literal."),
                    });
                }
            }
            AggKind::Filter(f) => {
                f.filter = rewrite_scaled_and_root_nested(&f.filter, mapping, true)?;
            }
            AggKind::Filters(f) => match &mut f.filters {
                FiltersInput::Keyed(m) => {
                    for q in m.values_mut() {
                        *q = rewrite_scaled_and_root_nested(q, mapping, true)?;
                    }
                }
                FiltersInput::Anonymous(v) => {
                    for q in v.iter_mut() {
                        *q = rewrite_scaled_and_root_nested(q, mapping, true)?;
                    }
                }
            },
            _ => {}
        }
        if !spec.sub_aggs.is_empty() {
            spec.sub_aggs = rewrite_agg_tree_scaled(&spec.sub_aggs, mapping)?;
        }
    }
    Ok(out)
}

/// Column kinds of the date and boolean fields of the targets, for aggregations over indices
/// without a document. Fields that `sec` hides stay unknown.
fn declared_fields(
    shards: &[Arc<IndexShard>],
    sec: &SecurityContext,
) -> quorix_agg::DeclaredFields {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        sec: &SecurityContext,
        out: &mut quorix_agg::DeclaredFields,
    ) {
        for (name, field) in fields {
            let path = format!("{prefix}{name}");
            let kind = match field.field_type {
                FieldType::Date | FieldType::DateNanos => {
                    Some(quorix_index::ColumnKind::DateMillis)
                }
                FieldType::Boolean => Some(quorix_index::ColumnKind::Boolean),
                _ => None,
            };
            if let Some(kind) = kind
                && sec.is_field_allowed(&path)
            {
                let format = quorix_index::field_date_format(field).map(str::to_owned);
                out.entry(path.clone()).or_insert((kind, format));
            }
            walk(&format!("{path}."), &field.sub_fields, sec, out);
        }
    }
    let mut out = quorix_agg::DeclaredFields::new();
    for shard in shards {
        walk("", &shard.mapping_snapshot.load().fields, sec, &mut out);
    }
    out
}

/// Refuses a sort of `top_hits` that would have to calculate with text.
fn check_top_hits_modes(
    hits: &quorix_agg::TopHitsSpec,
    mapping: &IndexMapping,
) -> QuorixResult<()> {
    use quorix_search::SortMode;
    for sort in &hits.sort {
        let calculated = matches!(
            sort.mode,
            Some(SortMode::Sum | SortMode::Avg | SortMode::Median)
        );
        if calculated
            && lookup_mapping_field(mapping, &sort.field).is_some_and(|field| {
                matches!(
                    field.field_type,
                    FieldType::Keyword
                        | FieldType::ConstantKeyword
                        | FieldType::Wildcard
                        | FieldType::Ip
                )
            })
        {
            return Err(QuorixError::QueryShard {
                reason: "we only support AVG, MEDIAN and SUM on number based fields".to_owned(),
                cause: None,
            });
        }
    }
    Ok(())
}

/// Refuses an aggregation on a field type it cannot read, also where no document holds the field.
fn check_agg_field_type(
    spec: &quorix_agg::AggSpec,
    mapping: &IndexMapping,
    derived: &BTreeMap<String, quorix_index::DerivedFieldSpec>,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    use FieldType as T;
    use quorix_agg::{AggKind, MetricAggSpec};
    if let AggKind::Metric(
        MetricAggSpec::Avg(m)
        | MetricAggSpec::Sum(m)
        | MetricAggSpec::Min(m)
        | MetricAggSpec::Max(m),
    ) = &spec.kind
        && let Some(serde_json::Value::String(raw)) = spec
            .value_sources
            .first()
            .and_then(|vs| vs.missing.as_ref())
        && let Some(fm) = lookup_mapping_field(mapping, &m.field)
        && matches!(
            fm.field_type,
            T::Byte
                | T::Short
                | T::Integer
                | T::Long
                | T::UnsignedLong
                | T::Float
                | T::Double
                | T::HalfFloat
                | T::ScaledFloat
        )
        && raw.trim().parse::<f64>().is_err()
    {
        return Err(QuorixError::Parsing {
            reason: format!("__number_format: For input string: \"{raw}\""),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let (agg, field) = match &spec.kind {
        AggKind::Terms(t) => ("terms", &t.field),
        AggKind::RareTerms(t) => ("rare_terms", &t.field),
        AggKind::SignificantTerms(t) => ("significant_terms", &t.field),
        AggKind::Histogram(h) => ("histogram", &h.field),
        AggKind::Metric(MetricAggSpec::Percentiles(m)) => ("percentiles", &m.field),
        AggKind::Metric(MetricAggSpec::PercentileRanks(m)) => ("percentile_ranks", &m.field),
        AggKind::Metric(MetricAggSpec::GeoBounds(m)) => ("geo_bounds", &m.field),
        AggKind::GeohashGrid(g) => ("geohash_grid", &g.field),
        AggKind::GeotileGrid(g) => ("geotile_grid", &g.field),
        AggKind::GeohexGrid(g) => ("geohex_grid", &g.field),
        AggKind::Metric(MetricAggSpec::MedianAbsoluteDeviation(m)) => {
            ("median_absolute_deviation", &m.field)
        }
        _ => return Ok(()),
    };
    if !spec.value_sources.is_empty() || derived.contains_key(field) || !sec.is_field_allowed(field)
    {
        return Ok(());
    }
    let Some(field_mapping) = lookup_mapping_field(mapping, field) else {
        return Ok(());
    };
    let kind = field_mapping.field_type;
    if agg == "median_absolute_deviation" {
        // The other types are refused with those of the plain metrics.
        if matches!(kind, T::Text | T::MatchOnlyText | T::SearchAsYouType)
            && !quorix_index::field_params(field_mapping).fielddata
        {
            return Err(QuorixError::IllegalArgument {
                reason: crate::field_query_checks::no_text_fielddata(field),
            });
        }
        return Ok(());
    }
    let geo = matches!(kind, T::GeoPoint | T::GeoShape);
    let range = matches!(
        kind,
        T::IntegerRange | T::FloatRange | T::LongRange | T::DoubleRange | T::DateRange | T::IpRange
    );
    let refused = match agg {
        "geo_bounds" => !geo && !matches!(kind, T::Text | T::MatchOnlyText | T::Binary),
        "geohash_grid" | "geotile_grid" | "geohex_grid" => !geo,
        "histogram" => geo,
        _ => geo || range,
    };
    if refused {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Field [{field}] of type [{}] is not supported for aggregation [{agg}]",
                kind.as_str()
            ),
        });
    }
    Ok(())
}

/// Refuses what the mapping alone decides: a metric over a field without numbers, also where no
/// document holds the field, and `variable_width_histogram` below a `missing` of an unmapped
/// field, which collects like several buckets.
fn check_aggs_against_mapping(
    tree: &quorix_agg::AggTree,
    mapping: &IndexMapping,
    derived: &BTreeMap<String, quorix_index::DerivedFieldSpec>,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    use quorix_agg::{AggKind, MetricAggSpec};
    for (_, spec) in tree.iter() {
        let metric = match &spec.kind {
            AggKind::Metric(metric) => match metric {
                MetricAggSpec::Min(f) => Some(("min", &f.field, f.script.is_some())),
                MetricAggSpec::Max(f) => Some(("max", &f.field, f.script.is_some())),
                MetricAggSpec::Sum(f) => Some(("sum", &f.field, f.script.is_some())),
                MetricAggSpec::Avg(f) => Some(("avg", &f.field, f.script.is_some())),
                MetricAggSpec::Stats(f) => Some(("stats", &f.field, f.script.is_some())),
                MetricAggSpec::ExtendedStats(e) => Some((
                    "extended_stats",
                    &e.field_spec.field,
                    e.field_spec.script.is_some(),
                )),
                MetricAggSpec::MedianAbsoluteDeviation(m) => {
                    Some(("median_absolute_deviation", &m.field, false))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((agg, field, false)) = metric
            && !derived.contains_key(field)
            && sec.is_field_allowed(field)
            && let Some(kind) = lookup_mapping_field(mapping, field).map(|f| f.field_type)
        {
            use FieldType as T;
            let no_numbers = matches!(
                kind,
                T::Keyword
                    | T::ConstantKeyword
                    | T::Wildcard
                    | T::Ip
                    | T::GeoPoint
                    | T::GeoShape
                    | T::IntegerRange
                    | T::FloatRange
                    | T::LongRange
                    | T::DoubleRange
                    | T::DateRange
                    | T::IpRange
            ) || (agg == "median_absolute_deviation"
                && matches!(kind, T::Boolean | T::Date | T::DateNanos));
            if kind == T::Binary {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Can't load fielddata on [{field}] because fielddata is unsupported on fields of type [binary]. Use doc values instead."
                    ),
                });
            }
            if no_numbers {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Field [{field}] of type [{}] is not supported for aggregation [{agg}]",
                        kind.as_str()
                    ),
                });
            }
        }
        check_agg_field_type(spec, mapping, derived, sec)?;
        if let AggKind::Metric(MetricAggSpec::TopHits(hits)) = &spec.kind {
            check_top_hits_modes(hits, mapping)?;
        }
        if let AggKind::Metric(MetricAggSpec::GeoCentroid(gc)) = &spec.kind
            && let Some(meta) = lookup_mapping_field(mapping, &gc.field)
            && !matches!(meta.field_type, FieldType::GeoPoint)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Field [{}] of type [{}] is not supported for aggregation [geo_centroid]",
                    gc.field,
                    meta.field_type.as_str()
                ),
            });
        }
        if let AggKind::Missing(missing) = &spec.kind
            // A `missing` value or script would give the field values.
            && spec.value_sources.is_empty()
            && !missing.field.is_empty()
            && !missing.field.starts_with('_')
            && !derived.contains_key(&missing.field)
            && lookup_mapping_field(mapping, &missing.field).is_none()
            && !below_flat_object(mapping, &missing.field)
            && spec.sub_aggs.iter().any(|(_, sub)| {
                matches!(
                    sub.kind,
                    AggKind::Metric(MetricAggSpec::VariableWidthHistogram(_))
                )
            })
        {
            return Err(QuorixError::IllegalArgument {
                reason: "[variable_width_histogram] cannot be nested inside an aggregation that collects more than a single bucket.".to_owned(),
            });
        }
        check_aggs_against_mapping(&spec.sub_aggs, mapping, derived, sec)?;
    }
    Ok(())
}

/// Whether `path` names a value inside a `flat_object`, which the mapping does not list.
fn below_flat_object(mapping: &IndexMapping, path: &str) -> bool {
    path.match_indices('.').any(|(at, _)| {
        lookup_mapping_field(mapping, &path[..at])
            .is_some_and(|f| f.field_type == FieldType::FlatObject)
    })
}

/// Fails a query with a value its field cannot take, for an index without segments, where the
/// execution does not see the mapping. Fields that `sec` hides count as unmapped.
fn check_values_against_mapping(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    quorix_query::reject_unfit_values(query, &|field| {
        if !sec.is_field_allowed(field) {
            return None;
        }
        lookup_mapping_field(mapping, field).map(|f| f.field_type.as_str().to_owned())
    })
}

pub(crate) fn rewrite_query_for_index(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
) -> QuorixResult<quorix_query::Query> {
    let aliased = rewrite_query_aliases(query, mapping)?;
    let rewritten = rewrite_scaled_and_root_nested(&aliased, mapping, false)?;
    if mapping_has_nested_fields(mapping) {
        let root_filter = quorix_query::Query::Term(quorix_query::TermQuery {
            doc_freq: None,
            field: QUORIX_ROOT_FIELD.to_owned(),
            value: quorix_query::TermValue::String("1".to_owned()),
            boost: 1.0,
        });
        let wrapped = quorix_query::Query::Bool(quorix_query::BoolQuery {
            must: vec![rewritten],
            filter: vec![root_filter],
            should: Vec::new(),
            must_not: Vec::new(),
            minimum_should_match: None,
            boost: 1.0,
        });
        Ok(wrapped)
    } else {
        Ok(rewritten)
    }
}

fn rank_feature_fielddata_error(kind: FieldType) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "[{}] fields do not support sorting, scripting or aggregating",
            kind.as_str()
        ),
    }
}

fn rewrite_query_aliases(
    query: &quorix_query::Query,
    mapping: &IndexMapping,
) -> QuorixResult<quorix_query::Query> {
    use quorix_query::Query;
    let resolve = |field: &str| -> QuorixResult<String> {
        // `_routing` is answered from the hidden field that holds the routing of a document.
        if field == "_routing" {
            return Ok(crate::join_field::ROUTING_FIELD.to_owned());
        }
        resolve_field_alias(mapping, field).map(str::to_owned)
    };
    let resolve_field_spec = |spec: &str| -> QuorixResult<String> {
        if let Some((pat, boost)) = spec.rsplit_once('^') {
            if pat.contains(['*', '?']) {
                return Ok(spec.to_owned());
            }
            let target = resolve(pat)?;
            Ok(format!("{target}^{boost}"))
        } else if spec.contains(['*', '?']) {
            Ok(spec.to_owned())
        } else {
            resolve(spec)
        }
    };
    Ok(match query {
        Query::MatchAll(_) | Query::MatchNone(_) | Query::Ids(_) | Query::Script(_) => {
            query.clone()
        }
        Query::Slice(q) => {
            let mut out = q.clone();
            if out.field != "_id" {
                out.field = resolve(&q.field)?;
            }
            Query::Slice(out)
        }
        Query::ScriptScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_query_aliases(&q.query, mapping)?);
            Query::ScriptScore(out)
        }
        Query::Sltr(q) => {
            Query::Sltr(q.try_map_queries(|inner| rewrite_query_aliases(inner, mapping))?)
        }
        Query::Term(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Term(out)
        }
        Query::Terms(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Terms(out)
        }
        Query::Exists(q) => {
            if let Some(expanded) = crate::exists_expand::expand(q, mapping)? {
                return Ok(expanded);
            }
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            out.is_leaf = mapping.get_field_path(&out.field).is_some_and(|field| {
                !matches!(
                    field.field_type,
                    FieldType::Object | FieldType::Nested | FieldType::FlatObject
                )
            });
            Query::Exists(out)
        }
        Query::Prefix(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Prefix(out)
        }
        Query::Range(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Range(out)
        }
        Query::Match(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Match(out)
        }
        Query::MatchPhrase(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::MatchPhrase(out)
        }
        Query::MatchPhrasePrefix(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::MatchPhrasePrefix(out)
        }
        Query::MatchBoolPrefix(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::MatchBoolPrefix(out)
        }
        Query::MultiMatch(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::MultiMatch(out)
        }
        Query::CombinedFields(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::CombinedFields(out)
        }
        Query::CommonTerms(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::CommonTerms(out)
        }
        Query::TermsSet(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            if let Some(ref msm_field) = q.minimum_should_match_field {
                out.minimum_should_match_field = Some(resolve(msm_field)?);
            }
            Query::TermsSet(out)
        }
        Query::Wildcard(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Wildcard(out)
        }
        Query::Regexp(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Regexp(out)
        }
        Query::Fuzzy(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::Fuzzy(out)
        }
        Query::QueryString(q) => {
            let mut out = q.clone();
            if let Some(ref df) = q.default_field
                && df != "*"
                && !df.contains(['*', '?'])
            {
                out.default_field = Some(resolve(df)?);
            }
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::QueryString(out)
        }
        Query::SimpleQueryString(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve_field_spec(f))
                .collect::<QuorixResult<_>>()?;
            Query::SimpleQueryString(out)
        }
        Query::Bool(q) => {
            let mut out = q.clone();
            out.must = q
                .must
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping))
                .collect::<QuorixResult<_>>()?;
            out.filter = q
                .filter
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping))
                .collect::<QuorixResult<_>>()?;
            out.should = q
                .should
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping))
                .collect::<QuorixResult<_>>()?;
            out.must_not = q
                .must_not
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping))
                .collect::<QuorixResult<_>>()?;
            Query::Bool(out)
        }
        Query::ConstantScore(q) => {
            let mut out = q.clone();
            out.filter = Box::new(rewrite_query_aliases(&q.filter, mapping)?);
            Query::ConstantScore(out)
        }
        Query::Boosting(q) => {
            let mut out = q.clone();
            out.positive = Box::new(rewrite_query_aliases(&q.positive, mapping)?);
            out.negative = Box::new(rewrite_query_aliases(&q.negative, mapping)?);
            Query::Boosting(out)
        }
        Query::DisMax(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|c| rewrite_query_aliases(c, mapping))
                .collect::<QuorixResult<_>>()?;
            Query::DisMax(out)
        }
        Query::FunctionScore(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_query_aliases(&q.query, mapping)?);
            Query::FunctionScore(out)
        }
        Query::Intervals(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            rewrite_interval_rule_aliases(&mut out.rule, &resolve)?;
            Query::Intervals(out)
        }
        Query::Span(q) => Query::Span(q.try_map_fields(&resolve)?),
        Query::GeoBoundingBox(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoBoundingBox(out)
        }
        Query::GeoDistance(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoDistance(out)
        }
        Query::GeoPolygon(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoPolygon(out)
        }
        Query::GeoGrid(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoGrid(out)
        }
        Query::GeoShape(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::GeoShape(out)
        }
        Query::XyShape(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::XyShape(out)
        }
        Query::MoreLikeThis(q) => {
            let mut out = q.clone();
            out.fields = q
                .fields
                .iter()
                .map(|f| resolve(f))
                .collect::<QuorixResult<_>>()?;
            Query::MoreLikeThis(out)
        }
        Query::Pinned(q) => {
            let mut out = q.clone();
            out.organic = Box::new(rewrite_query_aliases(&q.organic, mapping)?);
            Query::Pinned(out)
        }
        Query::DistanceFeature(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::DistanceFeature(out)
        }
        Query::RankFeature(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::RankFeature(out)
        }
        Query::RankFeatures(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::RankFeatures(out)
        }
        Query::Nested(q) => {
            let mut out = q.clone();
            out.query = Box::new(rewrite_query_aliases(&q.query, mapping)?);
            Query::Nested(out)
        }
        Query::HasChild(q) => {
            let mut out = q.clone();
            *out.query = rewrite_query_aliases(&q.query, mapping)?;
            crate::join_field::resolve_has_child(mapping, &out)?
        }
        Query::HasParent(q) => {
            let mut out = q.clone();
            *out.query = rewrite_query_aliases(&q.query, mapping)?;
            crate::join_field::resolve_has_parent(mapping, &out)?
        }
        Query::ParentId(q) => crate::join_field::resolve_parent_id(mapping, q)?,
        Query::Knn(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_query_aliases(filter, mapping)?));
            }
            Query::Knn(out)
        }
        Query::Neural(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_query_aliases(filter, mapping)?));
            }
            Query::Neural(out)
        }
        Query::TermsLookup(_) => query.clone(),
        Query::Hybrid(q) => {
            let mut out = q.clone();
            out.queries = q
                .queries
                .iter()
                .map(|sub| rewrite_query_aliases(sub, mapping))
                .collect::<QuorixResult<Vec<_>>>()?;
            if let Some(filter) = q.filter.as_deref() {
                out.filter = Some(Box::new(rewrite_query_aliases(filter, mapping)?));
            }
            Query::Hybrid(out)
        }
        Query::NeuralSparse(q) => {
            let mut out = q.clone();
            out.field = resolve(&q.field)?;
            Query::NeuralSparse(out)
        }
    })
}

fn rewrite_interval_rule_aliases(
    rule: &mut quorix_query::IntervalRule,
    resolve: &impl Fn(&str) -> QuorixResult<String>,
) -> QuorixResult<()> {
    use quorix_query::IntervalRule;
    match rule {
        IntervalRule::Match(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
            if let Some(ref mut f) = r.filter
                && let Some(inner) = f.rule_mut()
            {
                rewrite_interval_rule_aliases(inner, resolve)?;
            }
        }
        IntervalRule::Prefix(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::Wildcard(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::Fuzzy(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::Regexp(r) => {
            if let Some(ref mut uf) = r.use_field {
                *uf = resolve(uf)?;
            }
        }
        IntervalRule::AllOf(r) => {
            for child in &mut r.intervals {
                rewrite_interval_rule_aliases(child, resolve)?;
            }
            if let Some(ref mut f) = r.filter
                && let Some(inner) = f.rule_mut()
            {
                rewrite_interval_rule_aliases(inner, resolve)?;
            }
        }
        IntervalRule::AnyOf(r) => {
            for child in &mut r.intervals {
                rewrite_interval_rule_aliases(child, resolve)?;
            }
            if let Some(ref mut f) = r.filter
                && let Some(inner) = f.rule_mut()
            {
                rewrite_interval_rule_aliases(inner, resolve)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn filter_bitset_round_trips_hits_into_windows_and_counts() {
        use quorix_common::{BitsetView, SegmentUlid};
        let hit = |doc_id: u32| quorix_query::SearchHit {
            segment_index: 0,
            segment_ulid: SegmentUlid::from_bytes([1; 16]),
            doc_id,
            score: 1.0,
        };
        // Unsorted with a duplicate: set semantics dedupe and order is irrelevant.
        let hits = [
            hit(2000),
            hit(3),
            hit(1024),
            hit(3),
            hit(1023),
            hit(63),
            hit(64),
        ];
        let bits = bitset_from_hits(2100, &hits);
        assert_eq!(bits.count_ones(), 6);
        let matches = quorix_agg::SegmentMatches::bitset(Arc::new(bits));
        assert_eq!(&*matches.doc_ids(2100), &[3, 63, 64, 1023, 1024, 2000][..]);

        let mut mask = quorix_query::SelectionMask::new_empty();
        let mut cursor = matches.cursor();
        assert!(cursor.fill(0, 2100, &mut mask));
        let set: Vec<usize> = (0..quorix_query::MICRO_BATCH_DOCS)
            .filter(|&i| mask.is_set(i))
            .collect();
        assert_eq!(set, vec![3, 63, 64, 1023]);
        // The previous window content must be overwritten, and a window past the end is empty.
        assert!(cursor.fill(1024, 2100, &mut mask));
        assert!(mask.is_set(0) && mask.is_set(2000 - 1024) && !mask.is_set(3));
        assert!(!cursor.fill(4096, 2100, &mut mask));
        assert!((0..quorix_query::MICRO_BATCH_DOCS).all(|i| !mask.is_set(i)));
    }

    #[test]
    fn sparse_filter_results_are_cached_compactly_and_roundtrip() {
        let mut bits = quorix_common::FixedBitset::new_empty(100_000);
        for d in [3_u32, 70, 99_999] {
            bits.set(d);
        }
        let bits = Arc::new(bits);
        let cached = CachedFilter::from_bitset(&bits);
        assert!(matches!(cached, CachedFilter::Sparse { .. }));
        assert_eq!(cached.heap_bytes(), 12);
        // A cache hit hands the sorted ids out directly; nothing is expanded into a bitset.
        let back = cached.to_matches();
        assert_eq!(back.count(100_000), 3);
        assert_eq!(&*back.doc_ids(100_000), &[3, 70, 99_999][..]);
        let mut mask = quorix_query::SelectionMask::new_empty();
        let mut cursor = back.cursor();
        assert!(!cursor.fill(1024, 100_000, &mut mask));
        assert!(cursor.fill(0, 100_000, &mut mask) && mask.is_set(70));
        assert!(cursor.fill(99_328, 100_000, &mut mask) && mask.is_set(99_999 - 99_328));
        let mut dense = quorix_common::FixedBitset::new_empty(64);
        for d in 0..40 {
            dense.set(d);
        }
        assert!(matches!(
            CachedFilter::from_bitset(&Arc::new(dense)),
            CachedFilter::Dense { .. }
        ));
    }

    #[test]
    fn request_cache_enforces_byte_budget_and_tracks_overwrites() {
        let key = |n: u8| RequestCacheKey {
            shard_generations: Vec::new(),
            security_epoch: 0,
            principal_id: String::new(),
            tenant: quorix_common::Tenant::Global,
            body: vec![n],
            query_params: String::new(),
        };
        let mut cache = RequestCache::with_budget(&MemoryBudget::from_total_bytes(
            64 * 1024 * 1024,
            MemoryProfile::Balanced,
        ));
        cache.max_bytes = 200;
        cache.max_entry_bytes = 120;
        cache.insert(key(1), Bytes::from(vec![b'a'; 80]));
        cache.insert(key(2), Bytes::from(vec![b'b'; 80]));
        assert_eq!(cache.bytes, 162);
        cache.insert(key(3), Bytes::from(vec![b'c'; 80]));
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(2)).is_some() && cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, 162);
        // Overwriting adjusts tracked bytes accurately.
        cache.insert(key(3), Bytes::from(vec![b'd'; 40]));
        assert_eq!(cache.bytes, 122);
        // Oversized entry is rejected without disturbing existing entries.
        cache.insert(key(4), Bytes::from(vec![b'x'; 150]));
        assert!(cache.get(&key(4)).is_none());
        assert_eq!(cache.bytes, 122);
    }

    #[test]
    fn filter_cache_evicts_oldest_and_rejects_oversized_entries() {
        use quorix_common::SegmentUlid;
        let key = |n: u8| {
            (
                0_u64,
                SegmentUlid::from_bytes([n; 16]),
                0_u64,
                String::new(),
            )
        };
        let sparse = |n: usize| CachedFilter::Sparse {
            // Sparse ids are strictly ascending by contract.
            ids: (0..n as u32).collect::<Vec<u32>>().into(),
        };
        let mut cache = FilterCache::default();
        let entry_ids = MAX_FILTER_CACHE_BYTES / 4 / 5 * 2; // two entries fit, three do not
        cache.insert(key(1), sparse(entry_ids));
        cache.insert(key(2), sparse(entry_ids));
        cache.insert(key(3), sparse(entry_ids));
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(2)).is_some() && cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, 2 * entry_ids * 4);
        // Oversized entry leaves everything else untouched.
        cache.insert(key(4), sparse(MAX_FILTER_CACHE_BYTES / 4 + 1));
        assert!(cache.get(&key(4)).is_none());
        assert!(cache.get(&key(2)).is_some() && cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, 2 * entry_ids * 4);
    }

    #[test]
    fn filter_bitset_grows_to_cover_hits_beyond_max_doc() {
        use quorix_common::{BitsetView, SegmentUlid};
        let hits = [quorix_query::SearchHit {
            segment_index: 0,
            segment_ulid: SegmentUlid::from_bytes([2; 16]),
            doc_id: 70,
            score: 0.5,
        }];
        let bits = bitset_from_hits(10, &hits);
        assert!(bits.contains(70));
        assert_eq!(filter_bitset_bytes(&bits), 16);
    }

    use super::*;
    use quorix_query::parse_query_dsl;

    fn engine() -> Arc<SingleNodeEngine> {
        SingleNodeEngine::new().expect("engine")
    }

    fn match_all() -> SearchRequest {
        SearchRequest::new("t", parse_query_dsl(r#"{"match_all":{}}"#).expect("query"))
    }

    #[test]
    fn glob_matching_supports_star() {
        assert!(glob_match("logs-*", "logs-2026"));
        assert!(glob_match("*", "x"));
        assert!(!glob_match("logs-*", "metrics-1"));
        assert!(glob_match("a*c*e", "abcde"));
    }

    #[test]
    fn index_name_validation_rejects_bad_names() {
        assert!(validate_index_name("good-name_1").is_ok());
        assert!(validate_index_name("Upper").is_err());
        assert!(validate_index_name("_hidden").is_err());
        assert!(validate_index_name("a b").is_err());
    }

    #[test]
    fn write_get_refresh_search_delete_roundtrip() {
        let engine = engine();
        let created = engine
            .index_doc(
                "t",
                Some("1"),
                br#"{"title":"hello world","n":1}"#,
                &WriteOptions::default(),
            )
            .expect("index");
        assert_eq!(created.result, WriteResult::Created);
        assert_eq!(created.version, 1);

        // Real-time GET sees the unrefreshed write; _search does not.
        let got = engine
            .get_doc("t", "1", true, false)
            .expect("get")
            .expect("found");
        assert_eq!(&got.source[..], br#"{"title":"hello world","n":1}"#);
        let targets = engine
            .resolve_indices(Some("t"), false, true)
            .expect("resolve");
        let before = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(before.response.total_hits.value, 0);

        engine.refresh_index("t").expect("refresh");
        let after = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(after.response.total_hits.value, 1);
        assert_eq!(after.hit_indices, vec!["t".to_owned()]);

        // Overwrite then delete advance version / seq_no.
        let updated = engine
            .index_doc(
                "t",
                Some("1"),
                br#"{"title":"bye","n":2}"#,
                &WriteOptions::default(),
            )
            .expect("overwrite");
        assert_eq!(updated.result, WriteResult::Updated);
        assert_eq!(updated.version, 2);
        let deleted = engine
            .delete_doc("t", "1", &WriteOptions::default())
            .expect("delete");
        assert_eq!(deleted.result, WriteResult::Deleted);
        assert!(deleted.version > updated.version);
        assert!(
            engine
                .get_doc("t", "1", true, false)
                .expect("get")
                .is_none()
        );
        let missing = engine
            .delete_doc("t", "1", &WriteOptions::default())
            .expect("delete");
        assert_eq!(missing.result, WriteResult::NotFound);

        engine.refresh_index("t").expect("refresh");
        let gone = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(gone.response.total_hits.value, 0);
    }

    #[test]
    fn match_term_range_queries_hit_real_flushed_segments() {
        let engine = engine();
        for (id, src) in [
            (
                "1",
                r#"{"title":"quick brown fox","tag":"animal","price":10,"ok":true}"#,
            ),
            (
                "2",
                r#"{"title":"lazy dog","tag":"animal","price":20,"ok":false}"#,
            ),
            (
                "3",
                r#"{"title":"quick car","tag":"vehicle","price":30,"ok":true}"#,
            ),
        ] {
            engine
                .index_doc("q", Some(id), src.as_bytes(), &WriteOptions::default())
                .expect("index");
        }
        engine.refresh_index("q").expect("refresh");
        let targets = vec!["q".to_owned()];
        let count = |dsl: &str| {
            let req = SearchRequest::new("q", parse_query_dsl(dsl).expect("dsl"));
            engine
                .search(&targets, &req)
                .expect("search")
                .response
                .total_hits
                .value
        };
        assert_eq!(count(r#"{"match":{"title":"quick"}}"#), 2);
        assert_eq!(count(r#"{"term":{"tag.keyword":"vehicle"}}"#), 1);
        assert_eq!(count(r#"{"range":{"price":{"gte":15}}}"#), 2);
        assert_eq!(count(r#"{"term":{"ok":true}}"#), 2);
        let stats = engine.index_stats("q").expect("stats");
        assert_eq!((stats.docs_count, stats.segments_count), (3, 1));
    }

    #[test]
    fn create_only_conflicts_and_if_seq_no_mismatch_return_409() {
        let engine = engine();
        let opts = WriteOptions {
            create_only: true,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"x":1}"#, &opts)
            .expect("first create");
        let err = engine
            .index_doc("t", Some("a"), br#"{"x":2}"#, &opts)
            .expect_err("duplicate create");
        assert_eq!(err.status_code(), 409);
        let stale = WriteOptions {
            if_seq_no: Some(99),
            if_primary_term: Some(1),
            ..WriteOptions::default()
        };
        let err = engine
            .index_doc("t", Some("a"), br#"{"x":3}"#, &stale)
            .expect_err("stale seq_no");
        assert_eq!(err.status_code(), 409);
    }

    #[test]
    fn update_merges_detects_noop_and_upserts() {
        let engine = engine();
        engine
            .index_doc(
                "t",
                Some("1"),
                br#"{"a":1,"o":{"x":1,"y":2}}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let req = UpdateRequest {
            doc: Some(Bytes::from_static(br#"{"o":{"y":3},"b":true}"#)),
            ..UpdateRequest::default()
        };
        let (out, snap) = engine
            .update_doc("t", "1", &req, &WriteOptions::default())
            .expect("update");
        assert_eq!(out.result, WriteResult::Updated);
        assert_eq!(
            &snap.expect("snapshot").source[..],
            br#"{"a":1,"o":{"x":1,"y":3},"b":true}"#
        );
        let (noop, _) = engine
            .update_doc("t", "1", &req, &WriteOptions::default())
            .expect("noop");
        assert_eq!(noop.result, WriteResult::Noop);
        let missing = engine
            .update_doc("t", "nope", &req, &WriteOptions::default())
            .expect_err("missing");
        assert_eq!(missing.status_code(), 404);
        let upsert = UpdateRequest {
            doc: Some(Bytes::from_static(br#"{"z":1}"#)),
            doc_as_upsert: true,
            ..UpdateRequest::default()
        };
        let (created, _) = engine
            .update_doc("t", "nope", &upsert, &WriteOptions::default())
            .expect("upsert");
        assert_eq!(created.result, WriteResult::Created);
    }

    #[test]
    fn forcemerge_merges_sixteen_flushed_segments_down_to_two() {
        let engine = engine();
        engine
            .create_index(
                "fm16",
                br#"{"mappings":{"properties":{"msg":{"type":"text"},"n":{"type":"long"}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("fm16").expect("shard");
        for i in 0..16u32 {
            let source = format!(r#"{{"msg":"alpha segment {i}","n":{i}}}"#);
            engine
                .index_doc(
                    "fm16",
                    Some(&format!("d{i}")),
                    source.as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index");
            let mut state = SingleNodeEngine::lock(&shard);
            let _ = shard.pool.refresh().expect("refresh");
            let flushed = state.sink.flushed_ulids();
            for ulid in flushed.iter() {
                if state.registered_flushes.contains(ulid) {
                    continue;
                }
                let qseg = state.sink.reader(*ulid).expect("qseg");
                let doc_count = qseg.doc_count();
                let reader =
                    Arc::new(QsegSegmentReader::from_qseg(qseg, None, None).expect("reader"));
                state.segments.push(SegmentEntry {
                    ulid: *ulid,
                    reader,
                    doc_count,
                    qseg_bytes_len: 0,
                    file_xxh3_128: 0,
                    del_floor: i64::MAX,
                    del_max_seq: i64::MIN,
                    persisted_del_gen: 0,
                });
                state.registered_flushes.insert(*ulid);
            }
            let snapshot: Vec<Arc<QsegSegmentReader>> = state
                .segments
                .iter()
                .map(|segment| Arc::clone(&segment.reader))
                .collect();
            shard.readers.publish(snapshot);
            state.pending.clear();
        }
        let before = engine.index_stats("fm16").expect("stats");
        assert_eq!(before.segments_count, 16);
        assert_eq!(before.docs_count, 16);

        let outcome = engine
            .forcemerge_indices(&["fm16".to_owned()], Some(2), false, false)
            .expect("forcemerge");
        assert_eq!(outcome.shards_successful, 1);
        let after = engine.index_stats("fm16").expect("stats");
        assert!(
            after.segments_count <= 2 && after.segments_count >= 1,
            "expected <= 2 segments, got {}",
            after.segments_count
        );
        assert_eq!(after.docs_count, 16);

        let targets = vec!["fm16".to_owned()];
        let search = engine
            .search(
                &targets,
                &SearchRequest::new(
                    "fm16",
                    parse_query_dsl(r#"{"match_all":{}}"#).expect("query"),
                ),
            )
            .expect("search");
        assert_eq!(search.response.total_hits.value, 16);
        let alpha = engine
            .search(
                &targets,
                &SearchRequest::new(
                    "fm16",
                    parse_query_dsl(r#"{"match":{"msg":"alpha"}}"#).expect("query"),
                ),
            )
            .expect("search");
        assert_eq!(alpha.response.total_hits.value, 16);
    }

    #[test]
    fn strict_mapping_rejects_unknown_fields() {
        let engine = engine();
        engine
            .create_index(
                "s",
                br#"{"mappings":{"dynamic":"strict","properties":{"a":{"type":"long"}}}}"#,
            )
            .expect("create");
        engine
            .index_doc("s", Some("1"), br#"{"a":1}"#, &WriteOptions::default())
            .expect("ok");
        let err = engine
            .index_doc("s", Some("2"), br#"{"b":1}"#, &WriteOptions::default())
            .expect_err("strict");
        assert_eq!(err.status_code(), 400);
        assert!(matches!(err, QuorixError::StrictDynamicMapping { .. }));
    }
    struct FailingWalPersistence {
        fail: std::sync::atomic::AtomicBool,
    }

    impl NodePersistence for FailingWalPersistence {
        fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            Ok(())
        }

        fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            Ok(())
        }

        fn on_wal_record(&self, index: &str, _key: ShardKey, _op: &WalOp<'_>) -> QuorixResult<()> {
            if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(QuorixError::Io {
                    reason: format!("simulated WAL failure for [{index}]"),
                    caused_by: None,
                });
            }
            Ok(())
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
            _ulid: SegmentUlid,
            _doc_count: u32,
            _qseg_bytes: &[u8],
            _file_xxh3_128: u128,
            _active_segments: &[(SegmentUlid, u32, u64, u128)],
            _max_seq_no: u64,
            _primary_term: u64,
        ) -> QuorixResult<()> {
            Ok(())
        }
    }

    fn small_buffer_engine() -> Arc<SingleNodeEngine> {
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "small-buffer-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        SingleNodeEngine::with_store_and_persistence(store, pools, 1024 * 1024, None)
            .expect("engine")
    }

    #[test]
    fn realtime_get_reads_documents_of_an_auto_flushed_unregistered_segment() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed registers the dynamic fields");
        let target = engine
            .prepare_bulk_targets("t")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies: Vec<Vec<u8>> = (0..6_000)
            .map(|i| {
                format!(
                    r#"{{"title":"document number {i} {}","n":{i}}}"#,
                    "x".repeat(400)
                )
                .into_bytes()
            })
            .collect();
        let inputs: Vec<BulkIndexInput<'_>> = bodies
            .iter()
            .enumerate()
            .map(|(i, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("d-{i}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes = engine.bulk_index_documents(&target, &inputs, None);
        assert!(
            outcomes
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
        );
        let shard = engine.shard("t").expect("shard");
        assert!(
            shard.pool.stats().auto_flushes > 0,
            "the 1 MiB buffer must have flushed during the bulk"
        );
        for i in 0..6_000 {
            let id = format!("d-{i}");
            let got = engine
                .get_doc("t", &id, true, false)
                .expect("get")
                .unwrap_or_else(|| panic!("realtime get of acknowledged [{id}] must find it"));
            assert_eq!(got.id, id);
        }
    }

    /// Overwrites that run concurrently with refreshes must never change what a search sees:
    /// the old version stays visible until the new one is published.
    #[test]
    fn overwrites_racing_refreshes_never_change_the_visible_count() {
        const IDS: usize = 200;
        #[cfg(not(miri))]
        const ROUNDS: usize = 25;
        #[cfg(miri)]
        const ROUNDS: usize = 2;
        let engine = small_buffer_engine();
        for i in 0..IDS {
            engine
                .index_doc(
                    "t",
                    Some(&format!("d-{i}")),
                    br#"{"title":"seed","n":0}"#,
                    &WriteOptions::default(),
                )
                .expect("seed");
        }
        engine.refresh_index("t").expect("refresh");
        assert_eq!(count_hits(&engine, "t", r#"{"match_all":{}}"#), IDS as u64);
        let target = engine
            .prepare_bulk_targets("t")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");

        let writers_left = AtomicUsize::new(2);
        std::thread::scope(|scope| {
            for writer in 0..2usize {
                let engine = &engine;
                let target = &target;
                let writers_left = &writers_left;
                scope.spawn(move || {
                    for round in 0..ROUNDS {
                        let bodies: Vec<Vec<u8>> = (0..IDS)
                            .map(|i| {
                                format!(
                                    r#"{{"title":"round {round} writer {writer} {}","n":{i}}}"#,
                                    "x".repeat(300)
                                )
                                .into_bytes()
                            })
                            .collect();
                        let inputs: Vec<BulkIndexInput<'_>> = bodies
                            .iter()
                            .enumerate()
                            .map(|(i, body)| BulkIndexInput {
                                source: Bytes::copy_from_slice(body),
                                source_str: None,
                                id: Some(Cow::Owned(format!("d-{i}"))),
                                auto_id: None,
                                generated_id: false,
                                create_only: false,
                                if_seq_no: None,
                                if_primary_term: None,
                                version: None,
                                version_type: None,
                                concurrency: ConcurrencyCheck::None,
                            })
                            .collect();
                        let outcomes = engine.bulk_index_documents(target, &inputs, None);
                        assert!(
                            outcomes
                                .iter()
                                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
                        );
                    }
                    writers_left.fetch_sub(1, Ordering::AcqRel);
                });
            }
            let searcher = scope.spawn(|| {
                while writers_left.load(Ordering::Acquire) > 0 {
                    assert_eq!(
                        count_hits(&engine, "t", r#"{"match_all":{}}"#),
                        IDS as u64,
                        "a search saw a refresh that hid a version before its replacement"
                    );
                }
            });
            while writers_left.load(Ordering::Acquire) > 0 {
                engine.refresh_index("t").expect("refresh");
            }
            searcher.join().expect("searcher");
        });
        engine.refresh_index("t").expect("refresh");
        engine.refresh_index("t").expect("refresh");
        assert_eq!(count_hits(&engine, "t", r#"{"match_all":{}}"#), IDS as u64);
        let shard = engine.shard("t").expect("shard");
        assert_eq!(shard.pool.live_version_map().superseded_len(), 0);
    }

    #[test]
    fn a_failed_refresh_keeps_the_unrefreshed_marks_and_a_clean_one_clears_them() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &WriteOptions::default())
            .expect("index a");
        let shard = engine.shard("t").expect("shard");
        assert!(shard.has_unrefreshed_writes.load(Ordering::Acquire));
        shard.idle_refresh_pending.store(true, Ordering::Release);

        recorder
            .fail_flushed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::refresh_locked(
                &shard,
                &refresh_guard,
                &mut state,
                engine.persistence.as_deref(),
            )
            .expect_err("the commit fails");
        }
        assert!(shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(shard.idle_refresh_pending.load(Ordering::Acquire));

        recorder
            .fail_flushed
            .store(false, std::sync::atomic::Ordering::Relaxed);
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::refresh_locked(
                &shard,
                &refresh_guard,
                &mut state,
                engine.persistence.as_deref(),
            )
            .expect("refresh");
        }
        assert!(!shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(!shard.idle_refresh_pending.load(Ordering::Acquire));
    }

    #[test]
    fn rollover_doc_count_ignores_tombstones_and_superseded_documents() {
        let engine = engine();
        for i in 0..10 {
            engine
                .index_doc(
                    "t",
                    Some(&format!("d-{i}")),
                    br#"{"title":"x"}"#,
                    &WriteOptions::default(),
                )
                .expect("index");
        }
        engine.refresh_index("t").expect("refresh");
        let docs = |engine: &SingleNodeEngine| {
            engine
                .collect_rollover_stats("t", 0, 0)
                .expect("stats")
                .docs
        };
        assert_eq!(docs(&engine), 10);

        // Deleting five published documents leaves five tombstone entries in the version map.
        for i in 0..5 {
            engine
                .delete_doc("t", &format!("d-{i}"), &WriteOptions::default())
                .expect("delete");
        }
        assert_eq!(docs(&engine), 5, "pending deletes are not documents");
        engine.refresh_index("t").expect("refresh");
        assert_eq!(docs(&engine), 5, "tombstone entries are not documents");

        // Overwriting published documents must not count both versions.
        for i in 5..8 {
            engine
                .index_doc(
                    "t",
                    Some(&format!("d-{i}")),
                    br#"{"title":"y"}"#,
                    &WriteOptions::default(),
                )
                .expect("overwrite");
        }
        assert_eq!(docs(&engine), 5);
        engine.refresh_index("t").expect("refresh");
        assert_eq!(docs(&engine), 5);
    }

    #[test]
    fn wal_failure_does_not_mutate_in_memory_document_state() {
        let persistence = Arc::new(FailingWalPersistence {
            fail: std::sync::atomic::AtomicBool::new(false),
        });
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "wal-failure-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            2 * 1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");

        let first = engine
            .index_doc(
                "durable",
                Some("1"),
                br#"{"value":"original"}"#,
                &WriteOptions::default(),
            )
            .expect("initial write");
        assert_eq!(first.seq_no, 0);

        persistence
            .fail
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let err = engine
            .index_doc(
                "durable",
                Some("1"),
                br#"{"value":"phantom"}"#,
                &WriteOptions::default(),
            )
            .expect_err("WAL failure must fail write");
        assert_eq!(err.status_code(), 500);

        let current = engine
            .get_doc("durable", "1", true, false)
            .expect("get")
            .expect("original doc still present");
        assert_eq!(&current.source[..], br#"{"value":"original"}"#);
        assert_eq!(current.version, 1);
        assert_eq!(current.seq_no, first.seq_no);

        let err = engine
            .delete_doc("durable", "1", &WriteOptions::default())
            .expect_err("WAL failure must fail delete");
        assert_eq!(err.status_code(), 500);
        assert!(
            engine
                .get_doc("durable", "1", true, false)
                .expect("get")
                .is_some(),
            "failed delete must not remove in-memory doc"
        );

        engine.refresh_index("durable").expect("refresh");
        let targets = engine
            .resolve_indices(Some("durable"), false, true)
            .expect("resolve");
        let result = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(result.response.total_hits.value, 1);
    }

    fn count_hits(engine: &SingleNodeEngine, index: &str, query: &str) -> u64 {
        let targets = vec![index.to_owned()];
        let request = SearchRequest::new(index, parse_query_dsl(query).expect("query"));
        engine
            .search(&targets, &request)
            .expect("search")
            .response
            .total_hits
            .value
    }

    /// Like [`count_hits`] with exact total tracking, so counts above the default `10000`
    /// cap are not clamped.
    fn count_hits_exact(engine: &SingleNodeEngine, index: &str, query: &str) -> u64 {
        let targets = vec![index.to_owned()];
        let mut request = SearchRequest::new(index, parse_query_dsl(query).expect("query"));
        request.track_total_hits = quorix_query::TrackTotalHits::Accurate;
        engine
            .search(&targets, &request)
            .expect("search")
            .response
            .total_hits
            .value
    }

    #[test]
    fn version_map_only_tracks_unpublished_documents() {
        let engine = engine();
        engine
            .create_index(
                "vm",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("vm").expect("shard");
        let vmap = shard.pool.live_version_map();
        let opts = WriteOptions::default();
        for i in 0..40u32 {
            let source = format!(r#"{{"n":{i}}}"#);
            engine
                .index_doc("vm", Some(&format!("d{i}")), source.as_bytes(), &opts)
                .expect("index");
        }
        assert_eq!(vmap.len(), 40, "unpublished documents are tracked");
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(
            vmap.len(),
            0,
            "published documents are resolved from segments"
        );
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);

        // Realtime GET resolves version, seq_no and primary term from the segment id table.
        let got = engine
            .get_doc("vm", "d7", true, false)
            .expect("get")
            .expect("d7 exists");
        assert_eq!(got.version, 1);

        // if_seq_no / if_primary_term against a document the map no longer tracks.
        let stale = WriteOptions {
            if_seq_no: Some(got.seq_no + 1_000),
            if_primary_term: Some(got.primary_term),
            ..WriteOptions::default()
        };
        let err = engine
            .index_doc("vm", Some("d7"), br#"{"n":70}"#, &stale)
            .expect_err("stale seq_no");
        assert_eq!(err.status_code(), 409);
        let matching = WriteOptions {
            if_seq_no: Some(got.seq_no),
            if_primary_term: Some(got.primary_term),
            ..WriteOptions::default()
        };
        let updated = engine
            .index_doc("vm", Some("d7"), br#"{"n":70}"#, &matching)
            .expect("matching seq_no");
        assert_eq!((updated.version, updated.result), (2, WriteResult::Updated));
        let create = WriteOptions {
            create_only: true,
            ..WriteOptions::default()
        };
        let err = engine
            .index_doc("vm", Some("d8"), br#"{"n":80}"#, &create)
            .expect_err("create over a published document");
        assert_eq!(err.status_code(), 409);

        // The overwritten copy disappears at the next refresh, leaving exactly one live copy.
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(vmap.len(), 0);
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":70}}"#), 1);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":7}}"#), 0);

        // Delete, then re-index before and after a refresh; the tombstone keeps the version.
        let deleted = engine.delete_doc("vm", "d9", &opts).expect("delete");
        assert_eq!((deleted.result, deleted.version), (WriteResult::Deleted, 2));
        let missing = engine.delete_doc("vm", "d9", &opts).expect("second delete");
        assert_eq!(missing.result, WriteResult::NotFound);
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(vmap.len(), 1, "only the delete tombstone is kept");
        assert!(
            engine
                .get_doc("vm", "d9", true, false)
                .expect("get")
                .is_none()
        );
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 39);
        let reborn = engine
            .index_doc("vm", Some("d9"), br#"{"n":9}"#, &opts)
            .expect("re-index");
        assert_eq!((reborn.result, reborn.version), (WriteResult::Created, 4));
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(vmap.len(), 0);
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);

        // A merge relocates the documents; versions and overwrites stay exact afterwards, and
        // the pending tombstone of the overwritten d11 follows its document into the merged
        // segment.
        engine
            .index_doc("vm", Some("d11"), br#"{"n":110}"#, &opts)
            .expect("update before merge");
        engine
            .forcemerge_indices(&["vm".to_owned()], Some(1), false, false)
            .expect("forcemerge");
        assert_eq!(vmap.len(), 1, "the unpublished d11 stays tracked");
        assert_eq!(engine.index_stats("vm").expect("stats").segments_count, 1);
        let merged = engine
            .get_doc("vm", "d7", true, false)
            .expect("get")
            .expect("d7 survives the merge");
        assert_eq!(merged.version, 2);
        let after_merge = WriteOptions {
            if_seq_no: Some(merged.seq_no),
            if_primary_term: Some(merged.primary_term),
            ..WriteOptions::default()
        };
        let again = engine
            .index_doc("vm", Some("d7"), br#"{"n":71}"#, &after_merge)
            .expect("overwrite after merge");
        assert_eq!(again.version, 3);
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":71}}"#), 1);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":70}}"#), 0);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":110}}"#), 1);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":11}}"#), 0);
        assert_eq!(vmap.len(), 0);
    }

    #[test]
    fn time_values_parse_with_units_only() {
        let parse = |raw: &str| parse_time_value_ms("index.search.idle.after", raw);
        assert_eq!(parse("30s").expect("30s"), 30_000);
        assert_eq!(parse("500ms").expect("500ms"), 500);
        assert_eq!(parse("2m").expect("2m"), 120_000);
        assert_eq!(parse("1h").expect("1h"), 3_600_000);
        assert_eq!(parse("1d").expect("1d"), 86_400_000);
        assert_eq!(parse("0").expect("0"), 0);
        assert!(parse("30").is_err());
        assert!(parse("-1").is_err());
        assert!(parse("banana").is_err());
        assert!(parse("").is_err());
    }

    #[test]
    fn gc_deletes_defaults_to_sixty_seconds_and_accepts_time_values() {
        let mut settings = IndexSettings::new(1, 0);
        assert_eq!(effective_gc_deletes_ms(&settings), 60_000);
        settings
            .extra
            .insert("index.gc_deletes".to_owned(), "5m".to_owned());
        assert_eq!(effective_gc_deletes_ms(&settings), 300_000);
        settings
            .extra
            .insert("index.gc_deletes".to_owned(), "-1".to_owned());
        assert_eq!(effective_gc_deletes_ms(&settings), 0);
        assert_eq!(parse_gc_deletes_ms("0").expect("0"), 0);
        assert!(parse_gc_deletes_ms("-5s").is_err());
        assert!(parse_gc_deletes_ms("60").is_err());
        assert!(parse_gc_deletes_ms("soon").is_err());
    }

    #[test]
    fn search_idle_requires_an_idle_period_and_no_explicit_interval() {
        assert!(!is_search_idle(10_000, 0, 30_000));
        assert!(is_search_idle(30_000, 0, 30_000));
        assert!(is_search_idle(5, 5, 0));
        assert!(!is_search_idle(u64::MAX - 1, 0, u64::MAX));

        let mut settings = IndexSettings::new(1, 0);
        assert_eq!(
            effective_search_idle_after_ms(&settings),
            DEFAULT_SEARCH_IDLE_AFTER_MS
        );
        settings
            .extra
            .insert("index.search.idle.after".to_owned(), "5s".to_owned());
        assert_eq!(effective_search_idle_after_ms(&settings), 5_000);
        settings.extra.insert(
            "__quorix_refresh_interval_explicit".to_owned(),
            "true".to_owned(),
        );
        assert_eq!(effective_search_idle_after_ms(&settings), u64::MAX);
    }

    #[test]
    fn idle_deferral_is_bounded_by_pending_state_and_write_quiescence() {
        assert!(defer_idle_refresh(1, 1, 0, 0));
        assert!(defer_idle_refresh(
            IDLE_DEFER_MAX_PENDING_DOCS - 1,
            IDLE_DEFER_MAX_PENDING_BYTES - 1,
            IDLE_DEFER_MAX_UNREFRESHED_DELETES - 1,
            IDLE_DEFER_QUIESCENCE_MS - 1
        ));
        assert!(!defer_idle_refresh(IDLE_DEFER_MAX_PENDING_DOCS, 0, 0, 0));
        assert!(!defer_idle_refresh(1, IDLE_DEFER_MAX_PENDING_BYTES, 0, 0));
        assert!(!defer_idle_refresh(
            0,
            0,
            IDLE_DEFER_MAX_UNREFRESHED_DELETES,
            0
        ));
        assert!(!defer_idle_refresh(1, 1, 0, IDLE_DEFER_QUIESCENCE_MS));
    }

    #[test]
    fn idle_shard_refreshes_before_the_next_search_sees_its_writes() {
        let engine = engine();
        engine
            .create_index(
                "idle",
                br#"{"settings":{"index":{"search":{"idle":{"after":"0ms"}}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("idle").expect("shard");
        assert_eq!(shard.search_idle_after_ms.load(Ordering::Acquire), 0);
        engine
            .index_doc("idle", Some("1"), br#"{"n":1}"#, &WriteOptions::default())
            .expect("index");

        // The periodic tick leaves the buffered write alone and flags the shard.
        SingleNodeEngine::lock(&shard).last_refresh_at = Instant::now() - Duration::from_secs(5);
        assert_eq!(engine.refresh_due_indices().expect("tick"), 0);
        assert!(shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(shard.idle_refresh_pending.load(Ordering::Acquire));
        assert_eq!(shard.refresh_total.load(Ordering::Relaxed), 0);

        // The search refreshes first and sees the write.
        assert_eq!(count_hits(&engine, "idle", r#"{"match_all":{}}"#), 1);
        assert!(!shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(!shard.idle_refresh_pending.load(Ordering::Acquire));
        assert_eq!(shard.refresh_total.load(Ordering::Relaxed), 1);

        // A write made after the idle refresh is picked up by the next search again.
        engine
            .index_doc("idle", Some("2"), br#"{"n":2}"#, &WriteOptions::default())
            .expect("index");
        assert_eq!(count_hits(&engine, "idle", r#"{"match_all":{}}"#), 2);
    }

    #[test]
    fn explicit_refresh_interval_disables_search_idle_skipping() {
        let engine = engine();
        engine
            .create_index(
                "explicit",
                br#"{"settings":{"index":{"refresh_interval":"1s","search":{"idle":{"after":"0ms"}}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("explicit").expect("shard");
        assert_eq!(shard.search_idle_after_ms.load(Ordering::Acquire), u64::MAX);
        engine
            .index_doc(
                "explicit",
                Some("1"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
            .expect("index");

        // No refresh on search: the write stays invisible until the interval elapses.
        assert_eq!(count_hits(&engine, "explicit", r#"{"match_all":{}}"#), 0);
        SingleNodeEngine::lock(&shard).last_refresh_at = Instant::now() - Duration::from_secs(5);
        assert_eq!(engine.refresh_due_indices().expect("tick"), 1);
        assert_eq!(count_hits(&engine, "explicit", r#"{"match_all":{}}"#), 1);
    }

    #[test]
    fn active_shard_keeps_its_periodic_refresh() {
        let engine = engine();
        // A long idle period keeps the shard active however long the test thread is stopped.
        engine
            .create_index(
                "busy",
                br#"{"settings":{"index":{"search":{"idle":{"after":"365d"}}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("busy").expect("shard");
        engine
            .index_doc("busy", Some("1"), br#"{"n":1}"#, &WriteOptions::default())
            .expect("index");
        // Searched just now, so the idle period has not elapsed.
        assert_eq!(count_hits(&engine, "busy", r#"{"match_all":{}}"#), 0);
        SingleNodeEngine::lock(&shard).last_refresh_at = Instant::now() - Duration::from_secs(5);
        assert_eq!(engine.refresh_due_indices().expect("tick"), 1);
        assert_eq!(count_hits(&engine, "busy", r#"{"match_all":{}}"#), 1);
    }

    #[test]
    fn search_idle_after_setting_is_validated_and_applied_dynamically() {
        let engine = engine();
        engine.create_index("dyn", b"").expect("create");
        let shard = engine.shard("dyn").expect("shard");
        assert_eq!(
            shard.search_idle_after_ms.load(Ordering::Acquire),
            DEFAULT_SEARCH_IDLE_AFTER_MS
        );
        assert!(
            engine
                .update_settings(
                    "dyn",
                    IndexSettingsUpdate::default().set_extra("search.idle.after", "banana"),
                )
                .is_err()
        );
        engine
            .update_settings(
                "dyn",
                IndexSettingsUpdate::default().set_extra("search.idle.after", "7s"),
            )
            .expect("update");
        assert_eq!(shard.search_idle_after_ms.load(Ordering::Acquire), 7_000);
        assert!(
            engine
                .create_index(
                    "bad",
                    br#"{"settings":{"index.search.idle.after":"banana"}}"#
                )
                .is_err()
        );
    }

    #[test]
    fn background_compaction_bounds_the_segment_count() {
        let engine = engine();
        engine.create_index("tiers", b"").expect("create");
        for i in 0..40u32 {
            engine
                .index_doc(
                    "tiers",
                    Some(&i.to_string()),
                    format!(r#"{{"n":{i}}}"#).as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index");
            engine.refresh_index("tiers").expect("refresh");
        }
        let bound = quorix_index::BACKGROUND_SEGMENTS_PER_TIER as u64;
        let deadline = Instant::now() + Duration::from_secs(60);
        let segments = loop {
            let segments = engine.index_stats("tiers").expect("stats").segments_count;
            if segments <= bound || Instant::now() >= deadline {
                break segments;
            }
            std::thread::sleep(Duration::from_millis(25));
        };
        assert!(segments <= bound, "segments {segments} above {bound}");
        assert_eq!(count_hits(&engine, "tiers", r#"{"match_all":{}}"#), 40);
    }

    struct CoverageRecorder {
        covered: Mutex<Vec<u64>>,
        /// Whether the recorder claims to persist live docs.
        persists: bool,
        /// `(segment, del_gen)` of every live-docs file handed over.
        persisted: Mutex<Vec<(SegmentUlid, u64)>>,
        /// Coverage claimed by commits that carry no segment bytes.
        replaced: Mutex<Vec<u64>>,
        /// Makes [`NodePersistence::on_segment_flushed`] fail while set.
        fail_flushed: std::sync::atomic::AtomicBool,
    }

    impl CoverageRecorder {
        fn new(persists: bool) -> Arc<Self> {
            Arc::new(Self {
                covered: Mutex::new(Vec::new()),
                persists,
                persisted: Mutex::new(Vec::new()),
                replaced: Mutex::new(Vec::new()),
                fail_flushed: std::sync::atomic::AtomicBool::new(false),
            })
        }
    }

    impl NodePersistence for CoverageRecorder {
        fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            Ok(())
        }

        fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            Ok(())
        }

        fn on_wal_record(&self, _index: &str, _key: ShardKey, _op: &WalOp<'_>) -> QuorixResult<()> {
            Ok(())
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
            _ulid: SegmentUlid,
            _doc_count: u32,
            _qseg_bytes: &[u8],
            _file_xxh3_128: u128,
            _active_segments: &[(SegmentUlid, u32, u64, u128)],
            max_seq_no: u64,
            _primary_term: u64,
        ) -> QuorixResult<()> {
            if self.fail_flushed.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(internal("injected commit failure"));
            }
            self.covered
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(max_seq_no);
            Ok(())
        }

        fn on_segments_replaced(
            &self,
            _index: &str,
            _key: ShardKey,
            _active_segments: &[(SegmentUlid, u32, u64, u128)],
            max_seq_no: u64,
            _primary_term: u64,
        ) -> QuorixResult<()> {
            self.replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(max_seq_no);
            Ok(())
        }

        fn persists_live_docs(&self) -> bool {
            self.persists
        }

        fn persist_live_docs(
            &self,
            _index: &str,
            _key: ShardKey,
            live_docs: &[Arc<LiveDocs>],
        ) -> QuorixResult<()> {
            self.persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .extend(live_docs.iter().map(|l| (l.segment_ulid(), l.del_gen())));
            Ok(())
        }
    }

    fn coverage_engine(recorder: &Arc<CoverageRecorder>) -> Arc<SingleNodeEngine> {
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "coverage-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            8 * 1024 * 1024,
            Some(Arc::clone(recorder) as Arc<dyn NodePersistence>),
        )
        .expect("engine")
    }

    #[test]
    fn live_docs_with_a_delete_of_a_buffered_overwrite_are_not_persisted() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        let shard = engine.shard("t").expect("shard");
        {
            // The delete stands for an overwrite whose new document is still buffered.
            let mut state = SingleNodeEngine::lock(&shard);
            let entry = &mut state.segments[0];
            assert!(entry.live_docs_persistable(entry.del_max_seq));
            entry.del_max_seq = i64::MAX;
            assert!(!entry.live_docs_persistable(2));
        }
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        assert!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "the live docs of a delete above the durable floor stay in memory"
        );
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(
            covered.last(),
            Some(&0),
            "the delete must stay replayable from the WAL: {covered:?}"
        );
        {
            let mut state = SingleNodeEngine::lock(&shard);
            state.segments[0].del_max_seq = 1;
        }
        engine
            .index_doc("t", Some("c"), br#"{"n":3}"#, &refresh)
            .expect("index c");
        assert_eq!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1,
            "persisted once everything the delete depends on is flushed"
        );
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(covered.last(), Some(&3));
    }

    #[test]
    fn delete_only_refreshes_write_a_commit_once_the_interval_passed() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        assert!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "a delete-only refresh right after a commit writes none"
        );
        let shard = engine.shard("t").expect("shard");
        let refresh_guard = shard.lock_refresh();
        let mut state = SingleNodeEngine::lock(&shard);
        state.last_live_docs_commit = Instant::now()
            .checked_sub(LIVE_DOCS_COMMIT_INTERVAL + Duration::from_secs(1))
            .expect("instant in the past");
        SingleNodeEngine::refresh_locked(
            &shard,
            &refresh_guard,
            &mut state,
            engine.persistence.as_deref(),
        )
        .expect("refresh");
        drop(state);
        drop(refresh_guard);
        assert_eq!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1,
            "the overdue refresh persisted the delete"
        );
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .last(),
            Some(&1),
            "and its commit covers the delete"
        );
    }

    #[test]
    fn a_failed_merge_commit_is_repaired_by_the_next_refresh() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        let shard = engine.shard("t").expect("shard");
        recorder
            .fail_flushed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(
            engine
                .forcemerge_shard(&shard, Some(1), false, false)
                .is_err(),
            "the merge commit fails after the in-memory swap"
        );
        assert!(SingleNodeEngine::lock(&shard).commit_pending);
        recorder
            .fail_flushed
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let replaced_before = recorder
            .replaced
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        let refresh_guard = shard.lock_refresh();
        let mut state = SingleNodeEngine::lock(&shard);
        SingleNodeEngine::refresh_locked(
            &shard,
            &refresh_guard,
            &mut state,
            engine.persistence.as_deref(),
        )
        .expect("refresh");
        assert!(!state.commit_pending);
        drop(state);
        drop(refresh_guard);
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            replaced_before + 1,
            "the refresh wrote the commit that the merge could not"
        );
    }

    #[test]
    fn covered_seq_no_stops_below_deletes_that_only_live_docs_hold() {
        assert_eq!(SingleNodeEngine::covered_seq_no(7, [i64::MAX, i64::MAX]), 7);
        assert_eq!(SingleNodeEngine::covered_seq_no(7, [i64::MAX, 5]), 4);
        assert_eq!(SingleNodeEngine::covered_seq_no(3, [5]), 3);
        assert_eq!(SingleNodeEngine::covered_seq_no(7, []), 7);
        assert_eq!(
            SingleNodeEngine::covered_seq_no(7, [0]),
            NO_SEQ_NO_COVERAGE,
            "a delete at seq 0 leaves nothing to claim"
        );
        assert_eq!(SingleNodeEngine::covered_seq_no(-1, []), NO_SEQ_NO_COVERAGE);
    }

    #[test]
    fn explicit_flush_commits_manifest_without_new_segments_or_dirty_live_docs() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        engine.create_index("empty-flush", b"{}").expect("create");
        engine.flush_index("empty-flush").expect("flush empty");
        assert!(
            !recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "explicit flush on an empty index must write a commit manifest"
        );
        recorder
            .replaced
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        let _ = engine
            .delete_doc("empty-flush", "missing", &WriteOptions::default())
            .expect("delete missing");
        engine
            .flush_index("empty-flush")
            .expect("flush after missing delete");
        assert!(
            !recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "explicit flush after a missing delete must write a commit manifest"
        );
    }

    #[test]
    fn unlocked_refresh_drops_stale_pending_source_and_preserves_matching_post_cut_doc() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .index_doc(
                "pending-cut",
                Some("a"),
                br#"{"v":1}"#,
                &WriteOptions::default(),
            )
            .expect("index a v1");
        let shard = engine.shard("pending-cut").expect("shard");
        // Split refresh_with_cut() from finish_refresh_at_cut() to reproduce the unlocked gap.
        let (infos, cut_generation) = shard.pool.refresh_with_cut().expect("cut");

        let v2_res = shard
            .pool
            .index_document(&DwptDocument {
                id: DocumentId::user_provided("a").expect("id a"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::new(1),
                fields: &[],
                raw_source: br#"{"v":2}"#,
            })
            .expect("index a v2 into pool");
        let b_res = shard
            .pool
            .index_document(&DwptDocument {
                id: DocumentId::user_provided("b").expect("id b"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::new(1),
                fields: &[],
                raw_source: br#"{"v":10}"#,
            })
            .expect("index b into pool");
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
            // Simulate writer "b" finishing its state.pending update before finish_refresh_at_cut,
            // while writer "a" v2 has not updated state.pending yet (still holds v1 source).
            state.pending.insert(
                "b".to_owned(),
                PendingDoc {
                    seq_no: b_res.seq_no.as_i64(),
                    source: Bytes::from_static(br#"{"v":10}"#),
                    routing: None,
                },
            );
            let mut prebuilt = HashMap::new();
            SingleNodeEngine::finish_refresh_at_cut(
                &shard,
                &refresh_guard,
                &mut state,
                engine.persistence.as_deref(),
                false,
                infos,
                cut_generation,
                false,
                &mut prebuilt,
                false,
            )
            .expect("finish refresh");
            assert!(
                !state.pending.contains_key("a"),
                "stale v1 source must not be retained for v2 seq_no {}",
                v2_res.seq_no.as_i64()
            );
            assert!(
                state.pending.contains_key("b"),
                "matching post-cut pending doc must be preserved"
            );
            let read_a = SingleNodeEngine::read_locked(
                &shard,
                &mut state,
                "a",
                true,
                &SecurityContext::unrestricted(),
            )
            .expect("read a")
            .expect("doc a v2 visible from DWPT");
            assert_eq!(read_a.seq_no, v2_res.seq_no.as_i64());
            assert_eq!(
                read_a.source.as_ref(),
                br#"{"v":2}"#,
                "realtime GET must never pair v2 metadata with stale v1 source"
            );
            let read_b = SingleNodeEngine::read_locked(
                &shard,
                &mut state,
                "b",
                true,
                &SecurityContext::unrestricted(),
            )
            .expect("read b")
            .expect("doc b visible");
            assert_eq!(read_b.source.as_ref(), br#"{"v":10}"#);
        }
    }

    #[test]
    fn set_flood_stage_block_updates_metadata_snapshot_for_bulk_fast_path() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine.create_index("flood-bulk", b"{}").expect("create");
        engine
            .set_flood_stage_block("flood-bulk", true)
            .expect("block");
        let err = match engine.prepare_bulk_targets("flood-bulk") {
            Ok(_) => panic!("blocked index must reject prepare_bulk_targets"),
            Err(err) => err,
        };
        assert!(matches!(err, QuorixError::ClusterBlock { .. }), "{err:?}");
        engine
            .set_flood_stage_block("flood-bulk", false)
            .expect("unblock");
        assert!(
            engine
                .prepare_bulk_targets("flood-bulk")
                .expect("unblocked prepare")
                .is_some()
        );
    }

    #[test]
    fn refresh_units_parallel_rejects_closed_shard_after_poisoned_refresh_lock() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine.enable_multi_shard_for_test("poison-closed");
        engine
            .create_index("poison-closed", br#"{"settings":{"number_of_shards":2}}"#)
            .expect("create");
        let shard0 = engine.shard_unit("poison-closed", 0).expect("shard 0");
        let _ = std::thread::spawn(move || {
            let _guard = shard0.refresh_lock.lock().expect("lock");
            panic!("poison refresh_lock");
        })
        .join();
        engine.close_index("poison-closed").expect("close");
        let err = engine
            .refresh_units_parallel(&[
                ("poison-closed".to_owned(), 0),
                ("poison-closed".to_owned(), 1),
            ])
            .expect_err("closed shard must still be rejected");
        assert!(matches!(err, QuorixError::IndexClosed { .. }), "{err:?}");
    }

    #[test]
    fn prepare_shard_for_search_keeps_idle_refresh_pending_on_error() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        engine
            .index_doc(
                "idle-err",
                Some("a"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
            .expect("index a");
        let shard = engine.shard("idle-err").expect("shard");
        shard.search_idle_after_ms.store(0, Ordering::Release);
        shard.has_unrefreshed_writes.store(true, Ordering::Release);
        shard.idle_refresh_pending.store(true, Ordering::Release);
        recorder
            .fail_flushed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(engine.prepare_shard_for_search(&shard).is_err());
        assert!(
            shard.idle_refresh_pending.load(Ordering::Acquire),
            "failed refresh must leave idle_refresh_pending set"
        );
    }

    #[test]
    fn refresh_commit_does_not_claim_a_delete_that_only_the_live_docs_hold() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        // The delete (seq 1) hides a document of the committed segment; the live docs are
        // not persisted, so the next commit may not cover it.
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(covered.first(), Some(&0), "the first commit covers seq 0");
        assert_eq!(
            covered.last(),
            Some(&0),
            "the commit after the delete must keep the delete replayable: {covered:?}"
        );
    }

    #[test]
    fn refresh_commit_claims_the_overwrite_that_it_applies() {
        for (persists, claim) in [(true, 1), (false, 0)] {
            let recorder = CoverageRecorder::new(persists);
            let engine = coverage_engine(&recorder);
            let refresh = WriteOptions {
                refresh: RefreshPolicy::Immediate,
                ..WriteOptions::default()
            };
            for body in [br#"{"n":1}"#, br#"{"n":2}"#] {
                engine
                    .index_doc("t", Some("a"), body, &refresh)
                    .expect("index a");
            }
            // The overwrite (seq 1) hides the document of the first segment. Only a commit that
            // persists those live docs covers it.
            assert_eq!(
                *recorder.covered.lock().unwrap_or_else(|p| p.into_inner()),
                vec![0, claim],
                "live docs persisted: {persists}"
            );
        }
    }

    #[test]
    fn refresh_commit_claims_a_delete_that_it_persisted() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        assert!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "a refresh that writes no commit persists nothing"
        );
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(
            covered,
            vec![0, 2],
            "the commit persisted the delete (seq 1), so it covers it"
        );
        let persisted = recorder
            .persisted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(persisted.len(), 1, "one file for the one changed segment");
        assert_eq!(persisted[0].1, 1);
        // Writes without deletes do no live-docs IO.
        engine
            .index_doc("t", Some("c"), br#"{"n":3}"#, &refresh)
            .expect("index c");
        assert_eq!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1
        );
    }

    #[test]
    fn explicit_flush_commits_deletes_once_and_only_when_they_changed() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        engine.flush_index("t").expect("flush with a delete");
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
            vec![1],
            "the flush commits the delete and claims it"
        );
        engine.flush_index("t").expect("flush without changes");
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1,
            "nothing changed: no further commit"
        );
        // A recorder that does not persist live docs never commits for them.
        let plain = CoverageRecorder::new(false);
        let engine = coverage_engine(&plain);
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        engine.flush_index("t").expect("flush");
        assert!(
            plain
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty()
        );
    }

    #[test]
    fn consecutive_runs_keep_the_shard_order_and_balance_the_documents() {
        let runs = consecutive_runs(&[10, 10, 10, 10, 10, 10, 10, 10], 2);
        assert_eq!(runs, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
        // Unequal sizes: no run is out of order and every segment is in exactly one run.
        let live = [3, 90, 5, 7, 6, 4, 80, 2, 1];
        for group_count in 1..=5 {
            let runs = consecutive_runs(&live, group_count);
            let flat: Vec<usize> = runs.iter().flatten().copied().collect();
            assert_eq!(flat, (0..live.len()).collect::<Vec<_>>());
        }
        // One huge segment cannot make a run of its own bigger than the target count.
        let runs = consecutive_runs(&[1000, 1, 1], 2);
        assert_eq!(runs.iter().filter(|r| !r.is_empty()).count(), 2);
        // No live documents at all: spread by position.
        assert_eq!(
            consecutive_runs(&[0, 0, 0, 0], 2),
            vec![vec![0, 1], vec![2, 3]]
        );
        // More runs than segments: one segment per run.
        assert_eq!(consecutive_runs(&[4, 4], 8), vec![vec![0], vec![1]]);
    }

    #[test]
    fn merge_permits_skip_a_waiter_that_gave_up() {
        static PERMITS: MergePermits = MergePermits {
            state: Mutex::new(MergePermitState {
                running: 0,
                next_ticket: 0,
                serving: 0,
                abandoned: BTreeSet::new(),
            }),
            released: Condvar::new(),
        };
        let ticket_count = || {
            PERMITS
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .next_ticket
        };
        let first = PERMITS.acquire(1);
        let give_up = Arc::new(AtomicBool::new(false));
        let quitter = {
            let give_up = Arc::clone(&give_up);
            std::thread::spawn(move || {
                PERMITS
                    .acquire_unless(1, || give_up.load(Ordering::Acquire))
                    .is_none()
            })
        };
        while ticket_count() < 2 {
            std::thread::yield_now();
        }
        let patient = std::thread::spawn(move || {
            let _permit = PERMITS.acquire(1);
        });
        while ticket_count() < 3 {
            std::thread::yield_now();
        }
        give_up.store(true, Ordering::Release);
        assert!(quitter.join().expect("quitter"), "the waiter gave up");
        drop(first);
        patient
            .join()
            .expect("the next waiter is not blocked by the one that left");
        let state = PERMITS.state.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(state.serving, state.next_ticket);
        assert_eq!(state.running, 0);
        assert!(state.abandoned.is_empty());
    }

    #[test]
    fn a_force_merge_cancels_the_running_background_merge_and_blocks_new_ones() {
        let engine = engine();
        engine.create_index("fm_cancel", b"").expect("create");
        let shard = engine.shard("fm_cancel").expect("shard");
        let flag = Arc::new(AtomicBool::new(false));
        *shard
            .running_merge_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&flag));
        // Nothing holds the merge slot, so the claim returns at once and cancels the flag.
        let exclusion = SingleNodeEngine::claim_merge_exclusion_from_background(&shard)
            .expect("claim the slot");
        assert!(
            flag.load(Ordering::Acquire),
            "the running merge was asked to stop"
        );
        assert_eq!(shard.force_merges_waiting.load(Ordering::Acquire), 0);
        drop(exclusion);
        // Deleting the index cancels a merge that runs then and stops all further merges.
        let flag = Arc::new(AtomicBool::new(false));
        *shard
            .running_merge_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&flag));
        engine.delete_index("fm_cancel").expect("delete");
        assert!(flag.load(Ordering::Acquire));
        assert!(shard.merges_stopped.load(Ordering::Acquire));
    }

    #[test]
    fn merge_snapshot_stops_silently_when_file_store_fails_after_stop_merges() {
        struct MissingDirStore;
        impl SegmentFileStore for MissingDirStore {
            fn write_segment(
                &self,
                _writer: QsegWriter,
            ) -> QuorixResult<(QsegWriteSummary, Arc<QsegReader>)> {
                Err(std::io::Error::from(std::io::ErrorKind::NotFound).into())
            }
            fn discard_segment(&self, _ulid: SegmentUlid) {}
        }

        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "stopped_merge",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index");
        let shard = engine.shard_units("stopped_merge").expect("units")[0].clone();
        engine
            .index_doc(
                "stopped_merge",
                Some("a"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
            .expect("doc a");
        engine.refresh_index("stopped_merge").expect("refresh a");
        engine
            .index_doc(
                "stopped_merge",
                Some("b"),
                br#"{"n":2}"#,
                &WriteOptions::default(),
            )
            .expect("doc b");
        engine.refresh_index("stopped_merge").expect("refresh b");

        let mut snapshot = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                .expect("snapshot")
                .expect("two segments")
        };
        snapshot.file_store = Some(Arc::new(MissingDirStore));
        shard.detach();
        let options = CompactionOptions::default().with_cancel(Arc::new(AtomicBool::new(false)));
        let merged = SingleNodeEngine::merge_snapshot(&shard, None, snapshot, &options)
            .expect("stopped merge must not error on missing dir");
        assert!(!merged);
        assert_eq!(SingleNodeEngine::lock(&shard).segments.len(), 2);
    }

    #[test]
    fn flushed_segments_merge_while_the_refresh_is_deferred() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed registers the dynamic fields");
        let target = engine
            .prepare_bulk_targets("t")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let total = 24_000usize;
        let bodies: Vec<Vec<u8>> = (0..total)
            .map(|i| {
                format!(
                    r#"{{"title":"document number {i} {}","n":{i}}}"#,
                    "x".repeat(400)
                )
                .into_bytes()
            })
            .collect();
        let inputs: Vec<BulkIndexInput<'_>> = bodies
            .iter()
            .enumerate()
            .map(|(i, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("d-{i}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes = engine.bulk_index_documents(&target, &inputs, None);
        assert!(
            outcomes
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
        );
        let shard = engine.shard("t").expect("shard");
        let flushes = shard.pool.stats().auto_flushes;
        let bound = quorix_index::BACKGROUND_SEGMENTS_PER_TIER;
        assert!(
            flushes as usize > bound,
            "the 1 MiB buffer must flush more than {bound} times, flushed {flushes}"
        );
        // No refresh ran: every flushed segment is still unregistered, and merging brings
        // their number down to the tier allowance.
        let deadline = Instant::now() + Duration::from_secs(60);
        let unregistered = loop {
            let (count, wanted) = {
                let state = SingleNodeEngine::lock(&shard);
                (
                    state.sink.unregistered_segments().len(),
                    SingleNodeEngine::background_merge_wanted(&state),
                )
            };
            let running = shard.compaction_in_progress.load(Ordering::Acquire);
            if !wanted && !running {
                break count;
            }
            if wanted && !running {
                engine.maybe_spawn_background_compaction(&shard);
            }
            assert!(Instant::now() < deadline, "merges did not settle");
            std::thread::sleep(Duration::from_millis(25));
        };
        assert!(
            unregistered <= bound,
            "{unregistered} unregistered segments above the allowance {bound}"
        );
        // Documents of merged segments stay readable and searchable, and the refresh registers
        // the merged segments.
        for i in (0..total).step_by(997) {
            let id = format!("d-{i}");
            let got = engine
                .get_doc("t", &id, true, false)
                .expect("get")
                .unwrap_or_else(|| panic!("acknowledged [{id}] must be found after the merge"));
            assert_eq!(got.id, id);
        }
        engine
            .delete_doc("t", "d-17", &WriteOptions::default())
            .expect("delete");
        engine.refresh_index("t").expect("refresh");
        assert_eq!(
            count_hits_exact(&engine, "t", r#"{"match_all":{}}"#),
            total as u64
        );
        assert!(
            engine
                .get_doc("t", "d-17", true, false)
                .expect("get")
                .is_none()
        );
    }

    #[test]
    fn merge_permits_hand_out_slots_in_arrival_order() {
        static PERMITS: MergePermits = MergePermits {
            state: Mutex::new(MergePermitState {
                running: 0,
                next_ticket: 0,
                serving: 0,
                abandoned: BTreeSet::new(),
            }),
            released: Condvar::new(),
        };
        let first = PERMITS.acquire(1);
        let order = Arc::new(Mutex::new(Vec::new()));
        let waiter = {
            let order = Arc::clone(&order);
            std::thread::spawn(move || {
                let _permit = PERMITS.acquire(1);
                order
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push("waiter");
            })
        };
        // Wait until the waiter has taken its ticket.
        while PERMITS
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .next_ticket
            < 2
        {
            std::thread::yield_now();
        }
        drop(first);
        waiter.join().expect("waiter");
        // The slot that was just released goes to the waiter before a later arrival.
        let _again = PERMITS.acquire(1);
        assert_eq!(*order.lock().unwrap_or_else(|p| p.into_inner()), ["waiter"]);
        let state = PERMITS.state.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(state.serving, state.next_ticket);
        assert_eq!(state.running, 1);
    }

    #[test]
    fn rollover_stats_retries_on_newer_state_and_skips_stats_without_conditions() {
        use std::collections::VecDeque;
        use std::sync::mpsc;

        use crate::cluster_service::{ClusterService, NodeHttpRequest, NodeHttpResponse};
        use quorix_common::{BoxFuture, ClusterNode, ClusterState, MetadataStore, NodeId};

        struct ControlledStore {
            state: Mutex<Arc<ClusterState>>,
            tx: tokio::sync::watch::Sender<u64>,
        }

        impl ControlledStore {
            fn new(initial: ClusterState) -> Arc<Self> {
                let (tx, _) = tokio::sync::watch::channel(initial.state_version);
                Arc::new(Self {
                    state: Mutex::new(Arc::new(initial)),
                    tx,
                })
            }
        }

        impl MetadataStore for ControlledStore {
            fn current_state(&self) -> Arc<ClusterState> {
                Arc::clone(&self.state.lock().unwrap_or_else(|p| p.into_inner()))
            }

            fn last_leader_contact_ms(&self) -> u64 {
                0
            }

            fn wait_for_security_epoch(
                &self,
                _epoch: u64,
                _timeout: Duration,
            ) -> BoxFuture<'_, QuorixResult<()>> {
                Box::pin(std::future::ready(Ok(())))
            }

            fn apply_delta(
                &self,
                delta: ClusterStateDelta,
            ) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
                let res = self.apply_delta_sync(delta);
                Box::pin(std::future::ready(res))
            }

            fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
                self.tx.subscribe()
            }
        }

        impl SyncMetadataStore for ControlledStore {
            fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
                let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let applied = guard.apply_delta_pure(delta)?;
                let version = applied.next_state.state_version;
                *guard = Arc::new(applied.next_state);
                let _ = self.tx.send(version);
                Ok(applied.outcome)
            }
        }

        type ReplyFn = Box<dyn FnOnce() -> QuorixResult<NodeHttpResponse> + Send>;

        struct ScriptedCluster {
            me: NodeId,
            calls: AtomicUsize,
            replies: Mutex<VecDeque<ReplyFn>>,
        }

        impl ClusterService for ScriptedCluster {
            fn local_node_id(&self) -> NodeId {
                self.me.clone()
            }

            fn cluster_manager(&self) -> Option<NodeId> {
                Some(self.me.clone())
            }

            fn is_clustered(&self) -> bool {
                true
            }

            fn node_http(
                &self,
                _node: &NodeId,
                _request: NodeHttpRequest,
            ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
                Box::pin(std::future::ready(Err(QuorixError::ServiceUnavailable {
                    reason: "unexpected node_http".to_owned(),
                })))
            }

            fn job_http(
                &self,
                node: Option<&NodeId>,
                _request: NodeHttpRequest,
            ) -> QuorixResult<NodeHttpResponse> {
                assert!(node.is_none(), "expected routed stats request");
                self.calls.fetch_add(1, Ordering::Relaxed);
                let reply = self
                    .replies
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .pop_front()
                    .expect("scripted reply");
                reply()
            }
        }

        let json_resp = |status: u16, body: &str| {
            Ok(NodeHttpResponse {
                status,
                headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                body: Bytes::from(body.to_owned()),
            })
        };

        let mk_node = |id: &NodeId, raft_id: u64, roles: Vec<&str>| ClusterNode {
            id: id.clone(),
            raft_id,
            name: id.as_str().to_owned(),
            control_addr: "127.0.0.1:1".to_owned(),
            data_addr: "127.0.0.1:2".to_owned(),
            http_addr: "127.0.0.1:3".to_owned(),
            roles: roles.into_iter().map(str::to_owned).collect(),
            version: "1.0.7".to_owned(),
            attributes: BTreeMap::new(),
            present: true,
            placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
            process_id: id.as_str().to_owned(),
        };

        let node_a: NodeId = "node-a".parse().expect("id");
        let node_b: NodeId = "node-b".parse().expect("id");
        let node_c: NodeId = "node-c".parse().expect("id");
        let raw_store = ControlledStore::new(ClusterState::empty(fresh_uuid(), "rollover-test"));
        let store =
            EngineMetadataStore::from_sync(Arc::clone(&raw_store) as Arc<dyn SyncMetadataStore>);
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(&node_a, 1, vec!["data", "cluster_manager"]),
            })
            .expect("join a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(&node_b, 2, vec!["data", "cluster_manager"]),
            })
            .expect("join b");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(&node_c, 3, vec!["cluster_manager"]),
            })
            .expect("join c");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![node_a.clone(), node_b.clone(), node_c.clone()],
            })
            .expect("placement v1");
        for (id, raft_id, roles) in [
            (&node_a, 1, vec!["data", "cluster_manager"]),
            (&node_b, 2, vec!["data", "cluster_manager"]),
            (&node_c, 3, vec!["cluster_manager"]),
        ] {
            store
                .apply_delta_sync(ClusterStateDelta::NodeJoined {
                    node: mk_node(id, raft_id, roles),
                })
                .expect("rejoin v4");
        }
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::HISTORY_PLACEMENT_VERSION,
                nodes: vec![node_a.clone(), node_b.clone(), node_c.clone()],
            })
            .expect("placement v4");

        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_engine_store_and_persistence(
            Arc::clone(&store),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("engine");
        let cluster = Arc::new(ScriptedCluster {
            me: node_c.clone(),
            calls: AtomicUsize::new(0),
            replies: Mutex::new(VecDeque::new()),
        });
        engine.set_cluster(Arc::clone(&cluster) as Arc<dyn ClusterService>);

        engine
            .put_index_template(quorix_common::IndexTemplate {
                name: "logs-tpl".to_owned(),
                index_patterns: vec!["logs*".to_owned()],
                priority: 1,
                composed_of: Vec::new(),
                template: quorix_common::TemplateBody {
                    settings_json: Some(
                        r#"{"number_of_shards":1,"number_of_replicas":0}"#.to_owned(),
                    ),
                    mappings_json: Some(
                        r#"{"properties":{"@timestamp":{"type":"date"}}}"#.to_owned(),
                    ),
                    aliases: BTreeMap::new(),
                },
                version: None,
                meta_json: None,
                allow_auto_create: None,
                data_stream: Some(quorix_common::DataStreamSpec::default()),
            })
            .expect("template");
        engine.create_data_stream("logs").expect("create stream");

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_time()
            .build()
            .expect("runtime");

        // 1. max_age-only and unconditional rollovers skip shard stats completely.
        cluster.replies.lock().unwrap().push_back(Box::new(move || {
            Err(QuorixError::ServiceUnavailable {
                reason: "should not be called".to_owned(),
            })
        }));
        let age_only = RolloverConditions {
            max_age: Some(("1h".to_owned(), 3_600_000)),
            ..RolloverConditions::default()
        };
        let dry = engine
            .rollover_with_runtime(
                "logs",
                None,
                &age_only,
                b"",
                true,
                Some(rt.handle().clone()),
            )
            .expect("max_age dry_run");
        assert!(!dry.rolled_over);
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 0);
        let unconditional = engine
            .rollover_with_runtime(
                "logs",
                None,
                &RolloverConditions::default(),
                b"",
                false,
                Some(rt.handle().clone()),
            )
            .expect("unconditional rollover");
        assert!(unconditional.rolled_over);
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            2
        );
        cluster.replies.lock().unwrap().clear();

        // 2. State already moved to a new primary while the first stats call was in flight.
        let ds_now = store.current_state().data_stream("logs").unwrap().clone();
        let gen2_name = ds_now.current_write_index().unwrap().to_owned();
        let gen2_meta = store
            .current_state()
            .index_by_name(&gen2_name)
            .unwrap()
            .clone();
        let gen2_primary = gen2_meta.allocation.primary.clone().expect("primary");
        let gen2_other = if gen2_primary == node_a {
            node_b.clone()
        } else {
            node_a.clone()
        };
        {
            let store = Arc::clone(&store);
            let gen2_uuid = gen2_meta.uuid;
            let gen2_primary = gen2_primary.clone();
            let gen2_other = gen2_other.clone();
            cluster.replies.lock().unwrap().push_back(Box::new(move || {
                store
                    .apply_delta_sync(ClusterStateDelta::NodeLeft {
                        node_id: gen2_primary,
                    })
                    .expect("primary left");
                store
                    .apply_delta_sync(ClusterStateDelta::AllocatePrimary {
                        index_uuid: gen2_uuid,
                        shard: 0,
                        node_id: gen2_other,
                        empty: true,
                        accept_data_loss: true,
                        defer_replicas: false,
                    })
                    .expect("allocate new primary");
                json_resp(
                    200,
                    r#"{"_shards":{"total":0,"successful":0,"failed":0},"indices":{}}"#,
                )
            }));
        }
        let gen2_ok_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen2_name}":{{"shards":{{"0":[{{"routing":{{"primary":true}},"docs":{{"count":2}},"store":{{"size_in_bytes":120}}}}]}}}}}}}}"#
        );
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Box::new(move || json_resp(200, &gen2_ok_body)));
        let max_docs_2 = RolloverConditions {
            max_docs: Some(2),
            ..RolloverConditions::default()
        };
        let rolled2 = engine
            .rollover_with_runtime(
                "logs",
                None,
                &max_docs_2,
                b"",
                false,
                Some(rt.handle().clone()),
            )
            .expect("retry after in-flight state move");
        assert!(rolled2.rolled_over);
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            3
        );

        // 3. Peer answered without primary before this node saw the newer state; waits on watch
        //    and ignores the misleading non-primary doc count (999).
        let gen3_name = store
            .current_state()
            .data_stream("logs")
            .unwrap()
            .current_write_index()
            .unwrap()
            .to_owned();
        let (entered_tx, entered_rx) = mpsc::channel();
        let stale_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen3_name}":{{"shards":{{"0":[{{"routing":{{"primary":false}},"docs":{{"count":999}},"store":{{"size_in_bytes":999}}}}]}}}}}}}}"#
        );
        let gen3_low_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen3_name}":{{"shards":{{"0":[{{"routing":{{"primary":true}},"docs":{{"count":1}},"store":{{"size_in_bytes":50}}}}]}}}}}}}}"#
        );
        cluster.replies.lock().unwrap().push_back(Box::new(move || {
            let _ = entered_tx.send(());
            json_resp(200, &stale_body)
        }));
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Box::new(move || json_resp(200, &gen3_low_body)));
        let engine_bg = Arc::clone(&engine);
        let handle = rt.handle().clone();
        let cond_bg = max_docs_2.clone();
        let waiter = std::thread::spawn(move || {
            engine_bg.rollover_with_runtime("logs", None, &cond_bg, b"", false, Some(handle))
        });
        entered_rx.recv().expect("first stats call entered");
        let gen2_primary_raft = if gen2_primary == node_a { 1 } else { 2 };
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(
                    &gen2_primary,
                    gen2_primary_raft,
                    vec!["data", "cluster_manager"],
                ),
            })
            .expect("advance cluster state");
        let gen3_outcome = waiter.join().expect("join").expect("wait retry outcome");
        assert!(
            !gen3_outcome.rolled_over,
            "must judge max_docs from the real primary (1), not stale non-primary (999)"
        );
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 4);
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            3
        );

        // 4. Concurrent rollover during stats retry must not roll over twice.
        {
            let store = Arc::clone(&store);
            let gen3_name = gen3_name.clone();
            cluster.replies.lock().unwrap().push_back(Box::new(move || {
                store
                    .apply_delta_sync(ClusterStateDelta::RolloverDataStream {
                        name: "logs".to_owned(),
                        expected_generation: 3,
                        new_backing_index: ".ds-logs-2026.12.25-000004".to_owned(),
                        new_backing_uuid: fresh_uuid(),
                        settings: IndexSettings {
                            number_of_shards: 1,
                            number_of_replicas: 0,
                            ..IndexSettings::default()
                        },
                        mapping: IndexMapping::default(),
                        shards: Vec::new(),
                        primary_terms: Vec::new(),
                    })
                    .expect("concurrent rollover");
                json_resp(
                    200,
                    r#"{"_shards":{"total":0,"successful":0,"failed":0},"indices":{}}"#,
                )
            }));
            let _ = gen3_name;
        }
        let gen3_high_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen3_name}":{{"shards":{{"0":[{{"routing":{{"primary":true}},"docs":{{"count":2}},"store":{{"size_in_bytes":120}}}}]}}}}}}}}"#
        );
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Box::new(move || json_resp(200, &gen3_high_body)));
        let conflict = engine.rollover_with_runtime(
            "logs",
            None,
            &max_docs_2,
            b"",
            false,
            Some(rt.handle().clone()),
        );
        assert!(conflict.is_err(), "expected generation conflict");
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            4
        );
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 6);

        // 5. Hard shard failure fails closed without retrying.
        cluster.replies.lock().unwrap().push_back(Box::new(move || {
            json_resp(
                200,
                r#"{"_shards":{"total":1,"successful":0,"failed":1,"failures":[{"shard":0}]}}"#,
            )
        }));
        let failed = engine.rollover_with_runtime(
            "logs",
            None,
            &max_docs_2,
            b"",
            false,
            Some(rt.handle().clone()),
        );
        assert!(matches!(
            failed,
            Err(QuorixError::ServiceUnavailable { .. })
        ));
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn rollover_max_age_uses_write_index_creation_date_for_aliases_and_data_streams() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "logs-000001",
                br#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"aliases":{"logs":{"is_write_index":true}}}"#,
            )
            .expect("create alias index");

        // Fresh alias write index does not meet max_age either alone or alongside a doc condition.
        let age_1h = RolloverConditions {
            max_age: Some(("1h".to_owned(), 3_600_000)),
            ..RolloverConditions::default()
        };
        let age_and_docs = RolloverConditions {
            max_age: Some(("1h".to_owned(), 3_600_000)),
            max_docs: Some(1_000),
            ..RolloverConditions::default()
        };
        let fresh_dry_1 = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run fresh");
        assert_eq!(fresh_dry_1.conditions.get("[max_age: 1h]"), Some(&false));

        // Advancing the engine clock past max_age satisfies the condition in both stats and
        // non-stats paths.
        engine.ism_clock.advance_ms(3_600_000);
        let dry_old = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run old");
        assert_eq!(dry_old.conditions.get("[max_age: 1h]"), Some(&true));

        let rolled = engine
            .rollover("logs", None, &age_and_docs, b"", false)
            .expect("rollover old alias");
        assert!(rolled.rolled_over);
        assert_eq!(rolled.old_index, "logs-000001");
        assert_eq!(rolled.new_index, "logs-000002");
        assert_eq!(rolled.conditions.get("[max_age: 1h]"), Some(&true));
        assert_eq!(rolled.conditions.get("[max_docs: 1000]"), Some(&false));

        // The new write index starts with a fresh creation_date, so max_age is unmet again.
        let fresh_dry = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run new");
        assert_eq!(fresh_dry.old_index, "logs-000002");
        assert_eq!(fresh_dry.conditions.get("[max_age: 1h]"), Some(&false));
        let fresh_stats_dry = engine
            .rollover("logs", None, &age_and_docs, b"", true)
            .expect("dry run new with stats");
        assert_eq!(
            fresh_stats_dry.conditions.get("[max_age: 1h]"),
            Some(&false)
        );

        // Advancing the engine clock makes the fresh write index satisfy max_age.
        engine.ism_clock.advance_ms(3_600_000);
        let aged_dry = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run aged");
        assert_eq!(aged_dry.conditions.get("[max_age: 1h]"), Some(&true));

        // Data stream rollover measures max_age from the current write backing index, not the
        // data stream's original creation time.
        engine
            .put_index_template(quorix_common::IndexTemplate {
                name: "ds-age-tpl".to_owned(),
                index_patterns: vec!["ds-age*".to_owned()],
                priority: 10,
                composed_of: Vec::new(),
                template: quorix_common::TemplateBody {
                    settings_json: Some(
                        r#"{"number_of_shards":1,"number_of_replicas":0}"#.to_owned(),
                    ),
                    mappings_json: None,
                    aliases: BTreeMap::new(),
                },
                version: None,
                meta_json: None,
                allow_auto_create: None,
                data_stream: Some(quorix_common::DataStreamSpec::default()),
            })
            .expect("template");
        engine
            .create_data_stream("ds-age")
            .expect("create data stream");
        let ds_initial = engine
            .rollover("ds-age", None, &age_1h, b"", true)
            .expect("ds initial");
        assert_eq!(ds_initial.conditions.get("[max_age: 1h]"), Some(&false));
        engine.ism_clock.advance_ms(3_600_000);
        let ds_rolled = engine
            .rollover("ds-age", None, &age_1h, b"", false)
            .expect("ds rollover");
        assert!(ds_rolled.rolled_over);
        let ds_gen2 = engine
            .rollover("ds-age", None, &age_1h, b"", true)
            .expect("ds gen2 dry run");
        assert_eq!(ds_gen2.conditions.get("[max_age: 1h]"), Some(&false));
        let ds_gen2_stats = engine
            .rollover("ds-age", None, &age_and_docs, b"", true)
            .expect("ds gen2 dry run with stats");
        assert_eq!(ds_gen2_stats.conditions.get("[max_age: 1h]"), Some(&false));

        // Cloned index receives a fresh index.creation_date rather than copying the source's.
        engine
            .update_settings(
                "logs-000001",
                IndexSettingsUpdate::default().set_extra("index.blocks.write", "true"),
            )
            .expect("block writes");
        engine
            .clone_index("logs-000001", "logs-clone", b"")
            .expect("clone index");
        let state = engine.store.current_state();
        let src_created = index_created_at_ms(state.index_by_name("logs-000001").unwrap()).unwrap();
        let clone_created =
            index_created_at_ms(state.index_by_name("logs-clone").unwrap()).unwrap();
        assert!(
            clone_created > src_created,
            "clone creation_date {clone_created} must exceed source {src_created}"
        );
    }

    #[derive(Default)]
    struct FaultyStoreState {
        segments: BTreeMap<SegmentUlid, Arc<[u8]>>,
        del_files: BTreeMap<SegmentUlid, LiveDocs>,
        committed_segments: Vec<SegmentUlid>,
        covered: Vec<u64>,
        replaced: Vec<u64>,
        fail_write_shards: HashSet<u32>,
        fail_write_all: bool,
        /// Segment writes that still succeed before every later one fails.
        writes_until_failure: Option<usize>,
        fail_persist_live_docs: bool,
        fail_on_flushed: bool,
        fail_on_replaced: bool,
        fail_open_mmap: bool,
        maintenance_err_on_flushed: bool,
        on_write: Option<Arc<dyn Fn(SegmentUlid) + Send + Sync>>,
    }

    struct FaultyFileStore {
        key: ShardKey,
        state: Arc<Mutex<FaultyStoreState>>,
    }

    impl SegmentFileStore for FaultyFileStore {
        fn write_segment(
            &self,
            writer: QsegWriter,
        ) -> QuorixResult<(QsegWriteSummary, Arc<QsegReader>)> {
            let ulid = writer.segment_ulid();
            let hook = {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let disk_full = match st.writes_until_failure.as_mut() {
                    Some(0) => true,
                    Some(left) => {
                        *left -= 1;
                        false
                    }
                    None => false,
                };
                if disk_full || st.fail_write_all || st.fail_write_shards.contains(&self.key.shard)
                {
                    return Err(QuorixError::Io {
                        reason: "injected write_segment failure".to_owned(),
                        caused_by: None,
                    });
                }
                st.on_write.clone()
            };
            if let Some(f) = hook {
                f(ulid);
            }
            let (bytes, summary) = writer.into_bytes()?;
            let shared: Arc<[u8]> = Arc::from(bytes);
            let reader = Arc::new(QsegReader::open_bytes(Arc::clone(&shared))?);
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .segments
                .insert(summary.segment_ulid, shared);
            Ok((summary, reader))
        }

        fn discard_segment(&self, ulid: SegmentUlid) {
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .segments
                .remove(&ulid);
        }
    }

    struct FaultyPersistence {
        use_file_store: bool,
        state: Arc<Mutex<FaultyStoreState>>,
    }

    impl FaultyPersistence {
        fn new(use_file_store: bool) -> Arc<Self> {
            Arc::new(Self {
                use_file_store,
                state: Arc::new(Mutex::new(FaultyStoreState::default())),
            })
        }

        fn state(&self) -> MutexGuard<'_, FaultyStoreState> {
            self.state.lock().unwrap_or_else(|p| p.into_inner())
        }

        /// Bytes of all segment files that were written and not discarded.
        fn bytes_on_disk(&self) -> u64 {
            self.state().segments.values().map(|b| b.len() as u64).sum()
        }
    }

    impl NodePersistence for FaultyPersistence {
        fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            Ok(())
        }

        fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            Ok(())
        }

        fn on_wal_record(&self, _index: &str, _key: ShardKey, _op: &WalOp<'_>) -> QuorixResult<()> {
            Ok(())
        }

        fn segment_file_store(
            &self,
            _index: &str,
            key: ShardKey,
        ) -> QuorixResult<Option<Arc<dyn SegmentFileStore>>> {
            if self.use_file_store {
                Ok(Some(Arc::new(FaultyFileStore {
                    key,
                    state: Arc::clone(&self.state),
                })))
            } else {
                Ok(None)
            }
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
            ulid: SegmentUlid,
            _doc_count: u32,
            qseg_bytes: &[u8],
            _file_xxh3_128: u128,
            active_segments: &[(SegmentUlid, u32, u64, u128)],
            max_seq_no: u64,
            _primary_term: u64,
        ) -> QuorixResult<()> {
            let mut st = self.state();
            if st.fail_on_flushed {
                return Err(QuorixError::Io {
                    reason: "injected on_segment_flushed failure".to_owned(),
                    caused_by: None,
                });
            }
            st.segments.insert(ulid, Arc::from(qseg_bytes));
            st.committed_segments = active_segments.iter().map(|s| s.0).collect();
            st.covered.push(max_seq_no);
            Ok(())
        }

        fn on_segments_flushed_with_outcome(
            &self,
            _index: &str,
            _key: ShardKey,
            segs: &[(SegmentUlid, u32, &[u8], u128)],
            active_segments: &[(SegmentUlid, u32, u64, u128)],
            max_seq_no: u64,
            _primary_term: u64,
        ) -> QuorixResult<CommitOutcome> {
            let mut st = self.state();
            if st.fail_on_flushed {
                return Err(QuorixError::Io {
                    reason: "injected on_segments_flushed failure".to_owned(),
                    caused_by: None,
                });
            }
            for &(ulid, _, bytes, _) in segs {
                st.segments.insert(ulid, Arc::from(bytes));
            }
            st.committed_segments = active_segments.iter().map(|s| s.0).collect();
            st.covered.push(max_seq_no);
            if st.maintenance_err_on_flushed {
                st.maintenance_err_on_flushed = false;
                return Ok(CommitOutcome::DurableWithMaintenanceError(
                    QuorixError::Io {
                        reason: "injected post-commit cleanup failure".to_owned(),
                        caused_by: None,
                    },
                ));
            }
            Ok(CommitOutcome::Committed)
        }

        fn on_segments_replaced(
            &self,
            _index: &str,
            _key: ShardKey,
            active_segments: &[(SegmentUlid, u32, u64, u128)],
            max_seq_no: u64,
            _primary_term: u64,
        ) -> QuorixResult<()> {
            let mut st = self.state();
            if st.fail_on_replaced {
                return Err(QuorixError::Io {
                    reason: "injected on_segments_replaced failure".to_owned(),
                    caused_by: None,
                });
            }
            st.committed_segments = active_segments.iter().map(|s| s.0).collect();
            st.replaced.push(max_seq_no);
            Ok(())
        }

        fn open_segment_mmap(
            &self,
            _index: &str,
            _key: ShardKey,
            ulid: SegmentUlid,
        ) -> QuorixResult<Option<Arc<QsegReader>>> {
            let st = self.state();
            if st.fail_open_mmap {
                return Err(QuorixError::Io {
                    reason: "injected open_segment_mmap failure".to_owned(),
                    caused_by: None,
                });
            }
            let Some(bytes) = st.segments.get(&ulid).cloned() else {
                return Ok(None);
            };
            Ok(Some(Arc::new(QsegReader::open_bytes(bytes)?)))
        }

        fn persists_live_docs(&self) -> bool {
            true
        }

        fn persist_live_docs(
            &self,
            _index: &str,
            _key: ShardKey,
            live_docs: &[Arc<LiveDocs>],
        ) -> QuorixResult<()> {
            let mut st = self.state();
            if st.fail_persist_live_docs {
                return Err(QuorixError::Io {
                    reason: "injected persist_live_docs failure".to_owned(),
                    caused_by: None,
                });
            }
            for live in live_docs {
                st.del_files.insert(live.segment_ulid(), (**live).clone());
            }
            Ok(())
        }
    }

    fn faulty_engine(persistence: &Arc<FaultyPersistence>) -> Arc<SingleNodeEngine> {
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "faulty-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            8 * 1024 * 1024,
            Some(Arc::clone(persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine")
    }

    #[test]
    fn failed_flush_keeps_docs_visible_to_realtime_reads_and_recovers_on_next_refresh() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "a",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let target = engine
            .prepare_bulk_targets("a")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies1: Vec<Vec<u8>> = (0..100)
            .map(|k| format!(r#"{{"n":{k}}}"#).into_bytes())
            .collect();
        let inputs1: Vec<BulkIndexInput<'_>> = bodies1
            .iter()
            .enumerate()
            .map(|(k, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("o{k}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes1 = engine.bulk_index_documents(&target, &inputs1, None);
        assert!(
            outcomes1
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_))),
            "initial bulk"
        );
        engine.flush_index("a").expect("initial flush");
        engine.refresh_index("a").expect("initial refresh");
        assert_eq!(count_hits(&engine, "a", r#"{"match_all":{}}"#), 100);

        let bodies2: Vec<Vec<u8>> = (0..100)
            .map(|k| format!(r#"{{"n":{k}}}"#).into_bytes())
            .collect();
        let inputs2: Vec<BulkIndexInput<'_>> = bodies2
            .iter()
            .enumerate()
            .map(|(k, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("n{k}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes2 = engine.bulk_index_documents(&target, &inputs2, None);
        assert!(
            outcomes2
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_))),
            "second bulk"
        );
        for k in 0..10 {
            engine
                .delete_doc("a", &format!("o{k}"), &WriteOptions::default())
                .expect("delete old doc");
        }

        p.state().fail_write_all = true;
        assert!(engine.refresh_index("a").is_err(), "first refresh fails");
        assert!(engine.refresh_index("a").is_err(), "second refresh fails");

        // Realtime reads and version checks must all see the kept buffer and deletes.
        let n5 = engine
            .get_doc("a", "n5", true, false)
            .expect("get n5")
            .expect("n5 visible");
        assert_eq!(n5.source.as_ref(), br#"{"n":5}"#);
        assert!(
            engine
                .get_doc("a", "o5", true, false)
                .expect("get o5")
                .is_none(),
            "deleted o5 must stay gone"
        );
        let tv = engine
            .term_vectors(
                &crate::term_vectors::TermVectorsRequest {
                    index: Some("a".to_owned()),
                    id: Some("n5".to_owned()),
                    realtime: true,
                    ..crate::term_vectors::TermVectorsRequest::default()
                },
                &SecurityContext::unrestricted(),
            )
            .expect("termvectors");
        assert!(tv.found);
        assert!(matches!(
            engine.index_doc(
                "a",
                Some("n5"),
                br#"{"n":999}"#,
                &WriteOptions {
                    create_only: true,
                    ..WriteOptions::default()
                }
            ),
            Err(QuorixError::VersionConflict { .. })
        ));
        let n8 = engine
            .get_doc("a", "n8", true, false)
            .expect("get n8")
            .expect("n8 visible");
        assert!(matches!(
            engine.index_doc(
                "a",
                Some("n8"),
                br#"{"n":999}"#,
                &WriteOptions {
                    if_seq_no: Some(n8.seq_no - 1),
                    if_primary_term: Some(n8.primary_term),
                    ..WriteOptions::default()
                }
            ),
            Err(QuorixError::VersionConflict { .. })
        ));
        engine
            .update_doc(
                "a",
                "n6",
                &UpdateRequest {
                    doc: Some(Bytes::from_static(br#"{"n":600}"#)),
                    ..UpdateRequest::default()
                },
                &WriteOptions::default(),
            )
            .expect("update n6");
        engine
            .delete_doc("a", "n7", &WriteOptions::default())
            .expect("delete n7");
        assert!(
            engine
                .get_doc("a", "n7", true, false)
                .expect("get n7")
                .is_none()
        );

        p.state().fail_write_all = false;
        engine.refresh_index("a").expect("recovery refresh 1");
        engine.refresh_index("a").expect("recovery refresh 2");
        assert_eq!(count_hits(&engine, "a", r#"{"match_all":{}}"#), 189);
        assert_eq!(
            engine
                .get_doc("a", "n6", false, false)
                .expect("get n6")
                .expect("n6 present")
                .source
                .as_ref(),
            br#"{"n":600}"#
        );
        assert!(
            engine
                .get_doc("a", "o5", false, false)
                .expect("o5")
                .is_none()
        );
        assert!(
            engine
                .get_doc("a", "n7", false, false)
                .expect("n7")
                .is_none()
        );
        let last_replaced = *p.state().replaced.last().expect("commit coverage");
        assert!(last_replaced >= 211, "coverage advanced: {last_replaced}");
    }

    #[test]
    fn refresh_failure_at_each_post_flush_step_preserves_acknowledged_state() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "s",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let imm = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("s", Some("a"), br#"{"v":1}"#, &imm)
            .expect("index a");
        engine
            .index_doc("s", Some("b"), br#"{"v":1}"#, &imm)
            .expect("index b");

        let shard = engine.shard("s").expect("shard");
        let seg0 = SingleNodeEngine::lock(&shard).segments[0].ulid;

        // 1. Tombstone apply failure (invalid doc_id) must requeue valid tombstones.
        engine
            .delete_doc("s", "a", &WriteOptions::default())
            .expect("delete a");
        shard
            .pool
            .live_version_map()
            .requeue_tombstones([quorix_index::TombstoneRef {
                segment_ulid: seg0,
                doc_id: u32::MAX,
                seq_no: SeqNo::from_raw(999).expect("seq"),
                nrt_generation: 0,
            }]);
        {
            let refresh_guard = shard.lock_refresh();
            let mut st = SingleNodeEngine::lock(&shard);
            assert!(
                SingleNodeEngine::refresh_locked(
                    &shard,
                    &refresh_guard,
                    &mut st,
                    engine.persistence.as_deref(),
                )
                .is_err()
            );
        }
        // Drain only the bogus tombstone so the valid delete of `a` can be tested cleanly.
        let kept = shard.pool.live_version_map().drain_tombstones();
        let valid: Vec<_> = kept.into_iter().filter(|t| t.doc_id != u32::MAX).collect();
        assert!(!valid.is_empty(), "valid tombstone must have been requeued");
        shard.pool.live_version_map().requeue_tombstones(valid);

        // 2. persist_live_docs failure rolls back segment additions and tombstones.
        engine
            .index_doc("s", Some("c"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("index c");
        p.state().fail_persist_live_docs = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 2);
        p.state().fail_persist_live_docs = false;

        // 3. on_segments_flushed failure rolls back without double-counting on retry.
        p.state().fail_on_flushed = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 2);
        p.state().fail_on_flushed = false;

        // 4. open_segment_mmap failure still publishes the already-committed segment.
        p.state().fail_open_mmap = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(
            count_hits(&engine, "s", r#"{"match_all":{}}"#),
            2,
            "b and c must be visible and a deleted even though mmap swap failed"
        );
        p.state().fail_open_mmap = false;

        // 5. on_segments_replaced failure rolls back delete-only commit and retries cleanly.
        engine
            .delete_doc("s", "b", &WriteOptions::default())
            .expect("delete b");
        SingleNodeEngine::lock(&shard).last_live_docs_commit = Instant::now()
            .checked_sub(LIVE_DOCS_COMMIT_INTERVAL + Duration::from_secs(1))
            .expect("past instant");
        p.state().fail_on_replaced = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 2);
        p.state().fail_on_replaced = false;
        engine.refresh_index("s").expect("final refresh");
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 1);
        assert!(engine.get_doc("s", "c", false, false).expect("c").is_some());
        assert!(engine.get_doc("s", "a", false, false).expect("a").is_none());
        assert!(engine.get_doc("s", "b", false, false).expect("b").is_none());
    }

    #[test]
    fn post_commit_maintenance_error_keeps_commit_across_merge_and_retries_cleanup() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "m",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        engine
            .index_doc("m", Some("a"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("index a");
        p.state().maintenance_err_on_flushed = true;
        assert!(
            engine.refresh_index("m").is_err(),
            "post-commit error is reported"
        );
        let shard = engine.shard("m").expect("shard");
        assert!(
            SingleNodeEngine::lock(&shard).commit_pending,
            "commit_pending stays set so cleanup repeats"
        );
        assert_eq!(
            count_hits(&engine, "m", r#"{"match_all":{}}"#),
            1,
            "committed segment is published"
        );
        let seg_ulid = SingleNodeEngine::lock(&shard).segments[0].ulid;
        assert!(p.state().segments.contains_key(&seg_ulid));
        assert!(p.state().committed_segments.contains(&seg_ulid));

        // Force merge must keep committed segment data intact (never discard as unregistered).
        engine
            .index_doc("m", Some("b"), br#"{"v":2}"#, &WriteOptions::default())
            .expect("index b");
        engine
            .refresh_index("m")
            .expect("second refresh clears pending");
        assert!(!SingleNodeEngine::lock(&shard).commit_pending);
        engine
            .forcemerge_shard(&shard, Some(1), false, false)
            .expect("forcemerge");
        assert_eq!(count_hits(&engine, "m", r#"{"match_all":{}}"#), 2);
    }

    #[test]
    fn failed_flush_on_replica_split_index_and_data_stream_recovers() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);

        // Split index with 2 shards: fail only shard 1.
        engine
            .create_index(
                "sp",
                br#"{"settings":{"number_of_shards":2,"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create split");
        for i in 0..20 {
            engine
                .index_doc(
                    "sp",
                    Some(&format!("id-{i}")),
                    format!(r#"{{"n":{i}}}"#).as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index split");
        }
        p.state().fail_write_shards.insert(1);
        assert!(engine.refresh_index("sp").is_err());
        for i in 0..20 {
            assert!(
                engine
                    .get_doc("sp", &format!("id-{i}"), true, false)
                    .expect("get")
                    .is_some(),
                "id-{i} must remain visible"
            );
        }
        p.state().fail_write_shards.clear();
        engine.refresh_index("sp").expect("split recovery");
        assert_eq!(count_hits(&engine, "sp", r#"{"match_all":{}}"#), 20);

        // Replica apply + failed refresh + recovery.
        let r_uuid = engine
            .create_index(
                "rep",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"v":{"type":"long"}}}}"#,
            )
            .expect("create rep")
            .uuid;
        p.state().fail_write_all = true;
        let op = ReplicatedOp {
            seq_no: 0,
            primary_term: 1,
            version: 1,
            id: "r1".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"v":42}"#),
                routing: None,
            },
        };
        let rep_err = engine
            .apply_replicated_ops_of(ShardKey::whole(r_uuid), 1, vec![op], true)
            .expect_err("replica refresh must fail");
        assert!(
            rep_err
                .to_string()
                .contains("injected write_segment failure"),
            "unexpected replica error: {rep_err}"
        );
        assert_eq!(
            engine
                .get_doc("rep", "r1", true, false)
                .expect("get r1")
                .expect("r1 visible")
                .source
                .as_ref(),
            br#"{"v":42}"#
        );
        p.state().fail_write_all = false;
        engine.refresh_index("rep").expect("rep recovery");
        assert_eq!(count_hits(&engine, "rep", r#"{"match_all":{}}"#), 1);

        // Data stream failed refresh + recovery.
        engine
            .put_index_template(quorix_common::IndexTemplate {
                name: "ds-fail-tpl".to_owned(),
                index_patterns: vec!["ds-fail*".to_owned()],
                priority: 10,
                composed_of: Vec::new(),
                template: quorix_common::TemplateBody {
                    settings_json: Some(
                        r#"{"number_of_shards":1,"number_of_replicas":0,"refresh_interval":"-1"}"#
                            .to_owned(),
                    ),
                    mappings_json: None,
                    aliases: BTreeMap::new(),
                },
                version: None,
                meta_json: None,
                allow_auto_create: None,
                data_stream: Some(quorix_common::DataStreamSpec::default()),
            })
            .expect("template");
        engine.create_data_stream("ds-fail").expect("create ds");
        p.state().fail_write_all = true;
        let ds_doc = engine
            .index_doc(
                "ds-fail",
                None,
                br#"{"@timestamp":"2026-12-27T12:00:00Z","m":"hi"}"#,
                &WriteOptions::default(),
            )
            .expect("index ds");
        let ds_err = engine
            .refresh_index(&ds_doc.index)
            .expect_err("data stream refresh must fail");
        assert!(
            ds_err
                .to_string()
                .contains("injected write_segment failure"),
            "unexpected ds error: {ds_err}"
        );
        assert!(
            engine
                .get_doc(&ds_doc.index, &ds_doc.id, true, false)
                .expect("get ds doc")
                .is_some()
        );
        p.state().fail_write_all = false;
        engine.refresh_index(&ds_doc.index).expect("ds recovery");
        assert_eq!(count_hits(&engine, &ds_doc.index, r#"{"match_all":{}}"#), 1);
    }

    #[test]
    fn collect_index_docs_waits_for_concurrent_refresh_instead_of_dropping_cut_docs() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "src",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("create");
        let target = engine
            .prepare_bulk_targets("src")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies: Vec<Vec<u8>> = (0..25)
            .map(|k| format!(r#"{{"n":{k}}}"#).into_bytes())
            .collect();
        let inputs: Vec<BulkIndexInput<'_>> = bodies
            .iter()
            .enumerate()
            .map(|(k, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("d{k}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes = engine.bulk_index_documents(&target, &inputs, None);
        assert!(
            outcomes
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
        );
        assert!(
            SingleNodeEngine::lock(&target.shard).pending.is_empty(),
            "bulk fast path must keep sources in DWPT buffers so the test exercises cut() exclusion"
        );

        let (paused_tx, paused_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let rel = Arc::clone(&release_rx);
        p.state().on_write = Some(Arc::new(move |_| {
            paused_tx.send(()).ok();
            rel.lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv_timeout(Duration::from_secs(30))
                .expect("release refresh");
        }));

        let refresher_engine = Arc::clone(&engine);
        let refresher = std::thread::spawn(move || refresher_engine.refresh_index("src"));
        paused_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("refresh paused inside write_segment after cut");

        // On t3/v110, collect_index_docs acquires only shard.state, bypasses the refresh, and
        // completes immediately with 0 docs because cut() already drained the DWPT buffers.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let collector_engine = Arc::clone(&engine);
        let collector = std::thread::spawn(move || {
            let res = collector_engine.collect_index_docs("src");
            done_tx.send(res).ok();
        });

        let early = done_rx.recv_timeout(Duration::from_millis(500));
        p.state().on_write = None;
        release_tx.send(()).ok();
        refresher.join().expect("refresher").expect("refresh ok");
        let docs = match early {
            Ok(res) => res.expect("collect ok"),
            Err(_) => done_rx
                .recv_timeout(Duration::from_secs(30))
                .expect("collect finished")
                .expect("collect ok"),
        };
        collector.join().expect("collector");
        assert_eq!(
            docs.len(),
            25,
            "collect_index_docs must not drop documents held in an in-flight refresh cut"
        );
    }

    #[test]
    fn unregistered_merge_of_post_cut_segments_inherits_holdback_and_floor() {
        let p = FaultyPersistence::new(true);
        let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "hb-test"));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            pools,
            8 * 1024 * 1024,
            Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let meta = engine
            .create_index(
                "hb",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let uuid = meta.uuid;
        let imm = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("hb", Some("x"), br#"{"v":1}"#, &imm)
            .expect("x v1");
        engine
            .index_doc("hb", Some("y"), br#"{"v":1}"#, &imm)
            .expect("y v1");
        // seq 2 sits before R1's cut and flushes into B1 inside refresh_with_cut().
        engine
            .index_doc("hb", Some("a"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("a");

        let shard = engine.shard("hb").expect("shard");
        let (infos, cut_generation) = shard.pool.refresh_with_cut().expect("cut R1");
        assert_eq!(infos.len(), 1);
        let b1 = infos[0].segment_ulid;

        // Post-cut overwrite x->v2 (seq 3) into B2 and z->v1 (seq 4) into B3.
        engine
            .index_doc("hb", Some("x"), br#"{"v":2}"#, &WriteOptions::default())
            .expect("x v2");
        let b2 = shard
            .pool
            .flush_largest()
            .expect("flush b2")
            .expect("b2 segment")
            .segment_ulid;
        engine
            .index_doc("hb", Some("z"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("z v1");
        let b3 = shard
            .pool
            .flush_largest()
            .expect("flush b3")
            .expect("b3 segment")
            .segment_ulid;

        // Mixing pre-cut B1 with post-cut B2 must be refused without losing either segment.
        let mixed_snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_unregistered_inputs(&shard, &state, &[b1, b2])
                .expect("snapshot mixed")
                .expect("mixed inputs")
        };
        assert!(
            !SingleNodeEngine::merge_snapshot(
                &shard,
                engine.persistence.as_deref(),
                mixed_snap,
                &CompactionOptions::default(),
            )
            .expect("mixed merge result"),
            "merge mixing pre-cut and post-cut segments must be rejected"
        );

        // Merging post-cut [B2, B3] -> M succeeds and M must inherit holdback + floor 2.
        let post_snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_unregistered_inputs(&shard, &state, &[b2, b3])
                .expect("snapshot post")
                .expect("post inputs")
        };
        assert!(
            SingleNodeEngine::merge_snapshot(
                &shard,
                engine.persistence.as_deref(),
                post_snap,
                &CompactionOptions::default(),
            )
            .expect("post merge ok"),
            "post-cut merge must succeed"
        );
        let merged_ulid = {
            let state = SingleNodeEngine::lock(&shard);
            state
                .sink
                .unregistered_segments()
                .into_iter()
                .map(|(u, _, _)| u)
                .find(|u| *u != b1)
                .expect("merged unregistered segment M")
        };
        let sealed = shard.pool.sealed_since_cut();
        assert_eq!(
            sealed,
            vec![(merged_ulid, 2)],
            "M must inherit holdback and lowest floor (seq 3 - 1 = 2)"
        );

        // Finish R1: must publish only B1 + S0 (x:v1, y:v1, a) and hold back M completely.
        let mut prebuilt =
            SingleNodeEngine::build_unregistered_readers(&shard, shard.readers.breakers().as_ref())
                .expect("prebuilt");
        let (work_left, _, post_err) = {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::finish_refresh_at_cut(
                &shard,
                &refresh_guard,
                &mut state,
                engine.persistence.as_deref(),
                false,
                infos,
                cut_generation,
                false,
                &mut prebuilt,
                false,
            )
            .expect("finish R1")
        };
        assert!(post_err.is_none());
        assert!(work_left, "held-back M leaves refresh work pending");
        assert_eq!(
            count_hits(&engine, "hb", r#"{"match_all":{}}"#),
            3,
            "search after R1 must show x:v1, y:v1, a with no duplicate x"
        );
        let covered_after_r1 = *p.state().replaced.last().expect("commit after R1");
        assert!(
            covered_after_r1 < 3,
            "commit must stay below post-cut seq 3: {covered_after_r1}"
        );

        // Simulate restart right after R1 from the committed manifest + WAL ops above covered.
        let committed_segs: Vec<(SegmentUlid, Vec<u8>, u128)> = {
            let st = p.state();
            st.committed_segments
                .iter()
                .map(|u| (*u, st.segments.get(u).expect("seg bytes").to_vec(), 0))
                .collect()
        };
        let restart_pools =
            Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("restart pools"));
        let restart_engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            restart_pools,
            8 * 1024 * 1024,
            None,
        )
        .expect("restart engine");
        restart_engine
            .restore_index_from_disk("hb", uuid, committed_segs)
            .expect("restore");
        restart_engine
            .finish_unit_recovery(
                "hb",
                0,
                i64::try_from(covered_after_r1).expect("i64"),
                1,
                None,
                vec![
                    ReplicatedOp {
                        seq_no: 3,
                        primary_term: 1,
                        version: 2,
                        id: "x".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"v":2}"#),
                            routing: None,
                        },
                    },
                    ReplicatedOp {
                        seq_no: 4,
                        primary_term: 1,
                        version: 1,
                        id: "z".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"v":1}"#),
                            routing: None,
                        },
                    },
                ],
                true,
            )
            .expect("finish recovery");
        assert_eq!(
            count_hits(&restart_engine, "hb", r#"{"match_all":{}}"#),
            4,
            "restart right after R1 must show single-version x:v2, y:v1, a, z"
        );
        assert_eq!(
            restart_engine
                .get_doc("hb", "x", false, false)
                .expect("get x")
                .expect("x present")
                .source
                .as_ref(),
            br#"{"v":2}"#
        );

        // Next refresh R2 on the live engine publishes M and deletes x:v1 cleanly.
        engine.refresh_index("hb").expect("R2");
        assert_eq!(count_hits(&engine, "hb", r#"{"match_all":{}}"#), 4);
        assert_eq!(
            engine
                .get_doc("hb", "x", false, false)
                .expect("get x")
                .expect("x present")
                .source
                .as_ref(),
            br#"{"v":2}"#
        );
    }

    #[test]
    fn get_with_refresh_waits_for_refresh_lock_so_sealed_since_cut_is_not_cleared() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "getcut",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let imm = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("getcut", Some("x"), br#"{"v":1}"#, &imm)
            .expect("x v1");
        engine
            .index_doc("getcut", Some("y"), br#"{"v":1}"#, &imm)
            .expect("y v1");
        engine
            .index_doc("getcut", Some("a"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("a");

        let (paused_tx, paused_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let rel = Arc::clone(&release_rx);
        p.state().on_write = Some(Arc::new(move |_| {
            paused_tx.send(()).ok();
            rel.lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv_timeout(Duration::from_secs(30))
                .expect("release refresh A");
        }));

        let eng_a = Arc::clone(&engine);
        let refresh_a = std::thread::spawn(move || eng_a.refresh_index("getcut"));
        paused_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("refresh A paused inside write_segment after cut");
        p.state().on_write = None;

        // Post-cut overwrite x -> v2 is auto-flushed while refresh A is paused after its cut.
        let shard = engine.shard("getcut").expect("shard");
        engine
            .index_doc("getcut", Some("x"), br#"{"v":2}"#, &WriteOptions::default())
            .expect("x v2");
        shard
            .pool
            .flush_largest()
            .expect("flush x v2")
            .expect("flushed segment");
        // Put another doc in the buffer and make subsequent writes fail so if GET ?refresh=true
        // bypasses `refresh_lock`, it clears `sealed_since_cut` and exits on flush failure.
        engine
            .index_doc(
                "getcut",
                Some("faildoc"),
                br#"{"v":1}"#,
                &WriteOptions::default(),
            )
            .expect("faildoc");
        p.state().fail_write_all = true;

        let (get_done_tx, get_done_rx) = std::sync::mpsc::channel();
        let eng_b = Arc::clone(&engine);
        let get_b = std::thread::spawn(move || {
            let res = eng_b.get_doc("getcut", "y", true, true);
            get_done_tx.send(res).ok();
        });
        let early = get_done_rx.recv_timeout(Duration::from_millis(500));
        release_tx.send(()).ok();
        refresh_a.join().expect("refresh A").expect("refresh A ok");
        let get_res = match early {
            Ok(res) => res,
            Err(_) => get_done_rx
                .recv_timeout(Duration::from_secs(30))
                .expect("get B finished"),
        };
        get_b.join().expect("get B");
        assert!(get_res.is_err(), "get B must still fail on faildoc");

        // Refresh A must NOT have published x:v2 without x:v1's tombstone (would show 4 hits).
        // Because get B ran after A, x:v2's segment could still be unregistered until we retry.
        assert_eq!(
            count_hits(&engine, "getcut", r#"{"match_all":{}}"#),
            3,
            "refresh A must keep x:v2 held back (x:v1, y:v1, a:v1 only)"
        );

        p.state().fail_write_all = false;
        engine.refresh_index("getcut").expect("final refresh");
        assert_eq!(count_hits(&engine, "getcut", r#"{"match_all":{}}"#), 4);
        assert_eq!(
            engine
                .get_doc("getcut", "x", false, false)
                .expect("get x")
                .expect("x present")
                .source
                .as_ref(),
            br#"{"v":2}"#
        );
    }

    #[test]
    fn bulk_post_write_auto_flush_error_still_indexes_wal_and_returns_ok() {
        let p = FaultyPersistence::new(true);
        let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "bw-test"));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            512 * 1024,
            Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine
            .create_index(
                "bw",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let target = engine
            .prepare_bulk_targets("bw")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let shard = Arc::clone(&target.shard);
        engine
            .index_doc(
                "bw",
                Some("seed"),
                br#"{"t":"seed"}"#,
                &WriteOptions::default(),
            )
            .expect("seed mapping for bulk fast path");
        let target = engine
            .prepare_bulk_targets("bw")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        p.state().fail_write_all = true;

        // Index modest docs with unique text tokens until post-write auto-flush fires and fails.
        let mut wal_batch = WriteBatch::default();
        let mut triggered_id: Option<String> = None;
        let bodies: Vec<Vec<u8>> = (0..200)
            .map(|i| {
                let words: String = (0..120).map(|j| format!("t{i}_{j} ")).collect();
                format!(r#"{{"t":"{words}"}}"#).into_bytes()
            })
            .collect();
        for (i, body) in bodies.iter().enumerate() {
            let id = format!("b{i}");
            let input = [BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Borrowed(&id)),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            }];
            let before = shard.pool.stats().auto_flush_failures;
            let outcomes = engine.bulk_index_documents(&target, &input, Some(&mut wal_batch));
            if shard.pool.stats().auto_flush_failures > before {
                assert!(
                    matches!(outcomes[0].0, BulkIndexOutcome::Indexed { .. }),
                    "item triggering post-write auto-flush error must still be Indexed and WAL-recorded: {}",
                    match &outcomes[0].0 {
                        BulkIndexOutcome::Failed(err) => format!("Failed({err})"),
                        BulkIndexOutcome::NeedsSequential => "NeedsSequential".to_owned(),
                        BulkIndexOutcome::Indexed { .. } | BulkIndexOutcome::Done(_) => {
                            "unexpected".to_owned()
                        }
                    }
                );
                assert!(
                    wal_batch.touched.contains(&("bw".to_owned(), 0)),
                    "WAL batch must record the indexed item"
                );
                triggered_id = Some(id);
                break;
            }
        }
        let triggered_id = triggered_id.expect("expected post-write auto-flush failure");
        p.state().fail_write_all = false;
        engine.refresh_index("bw").expect("recovery refresh");
        assert!(
            engine
                .get_doc("bw", &triggered_id, false, false)
                .expect("get triggered")
                .is_some()
        );
    }

    #[test]
    fn commit_rollback_and_retry_keeps_exact_store_size_bytes() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "sz",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        engine
            .index_doc("sz", Some("d0"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("index d0");
        p.state().fail_on_flushed = true;
        assert!(engine.refresh_index("sz").is_err(), "commit fails");
        p.state().fail_on_flushed = false;
        engine.refresh_index("sz").expect("retry succeeds");
        let shard = engine.shard("sz").expect("shard");
        let state = SingleNodeEngine::lock(&shard);
        let expected: u64 = state.segments.iter().map(|s| s.qseg_bytes_len).sum();
        assert!(expected > 0);
        assert_eq!(
            state.store_size_bytes(),
            expected,
            "store_size_bytes must equal registered segment bytes after rollback + retry"
        );
    }

    #[test]
    fn store_size_counts_the_segments_a_failed_refresh_has_written() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "part",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let store_size = || engine.index_stats("part").expect("stats").store_size_bytes;
        let index = |id: &str| {
            engine
                .index_doc("part", Some(id), br#"{"v":1}"#, &WriteOptions::default())
                .expect("index");
        };

        // The buffer of the first refresh is kept, so the second refresh writes two segments.
        index("d0");
        p.state().writes_until_failure = Some(0);
        assert!(
            engine.refresh_index("part").is_err(),
            "no segment is written"
        );
        assert_eq!(store_size(), 0);
        index("d1");
        p.state().writes_until_failure = Some(1);
        assert!(
            engine.refresh_index("part").is_err(),
            "one segment is written"
        );
        assert_eq!(p.state().segments.len(), 1);
        assert_eq!(store_size(), p.bytes_on_disk());

        p.state().writes_until_failure = None;
        engine.refresh_index("part").expect("refresh");
        assert_eq!(p.state().segments.len(), 2);
        assert_eq!(store_size(), p.bytes_on_disk());
        assert_eq!(count_hits(&engine, "part", r#"{"match_all":{}}"#), 2);
    }

    #[test]
    fn bulk_auto_flush_interleaved_with_refresh_does_not_double_count_store_size() {
        let p = FaultyPersistence::new(true);
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "sz-bulk-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            512 * 1024,
            Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine
            .create_index(
                "sz_bulk",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        engine
            .index_doc(
                "sz_bulk",
                Some("seed"),
                br#"{"t":"seed"}"#,
                &WriteOptions::default(),
            )
            .expect("seed mapping");
        let target = engine
            .prepare_bulk_targets("sz_bulk")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies: Vec<Vec<u8>> = (0..200)
            .map(|i| {
                let words: String = (0..120).map(|j| format!("w{i}_{j} ")).collect();
                format!(r#"{{"t":"{words}"}}"#).into_bytes()
            })
            .collect();
        let mut flushed_batch: Option<(Vec<BulkIndexInput<'_>>, Vec<BulkIndexOutcome>)> = None;
        for (i, body) in bodies.iter().enumerate() {
            let id = format!("b{i}");
            let input = vec![BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(id)),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            }];
            let _write = target.shard.pool.begin_write();
            let mut outcomes = run_bulk_worker(&target, &input, true);
            if outcomes
                .iter()
                .any(|o| matches!(o, BulkIndexOutcome::Indexed { flushed: true, .. }))
            {
                flushed_batch = Some((input, outcomes));
                break;
            }
            engine.commit_bulk_outcomes(&target, &input, Instant::now(), &mut outcomes);
        }
        let (input, mut outcomes) =
            flushed_batch.expect("expected bulk worker auto-flush before commit_bulk_outcomes");
        assert!(p.bytes_on_disk() > 0);
        assert_eq!(
            engine
                .index_stats("sz_bulk")
                .expect("stats")
                .store_size_bytes,
            p.bytes_on_disk(),
            "an auto-flushed segment counts before its bulk request is finished"
        );
        // Simulate a refresh registering the auto-flushed segment before commit_bulk_outcomes runs.
        engine
            .refresh_index("sz_bulk")
            .expect("intervening refresh");
        let expected = {
            let state = SingleNodeEngine::lock(&target.shard);
            let sum: u64 = state.segments.iter().map(|s| s.qseg_bytes_len).sum();
            assert!(sum > 0, "refresh must have registered the flushed segment");
            assert_eq!(state.sink.unregistered_bytes(), 0);
            assert_eq!(state.store_size_bytes(), sum);
            sum
        };
        engine.commit_bulk_outcomes(&target, &input, Instant::now(), &mut outcomes);
        let state = SingleNodeEngine::lock(&target.shard);
        assert_eq!(
            state.store_size_bytes(),
            expected,
            "commit_bulk_outcomes must not count a segment already registered by refresh twice"
        );
    }

    #[test]
    fn fielddata_breaker_drops_to_zero_on_delete_close_merge_and_isolates_engines() {
        let make_engine = |tag: &str| {
            let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), tag));
            let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
            let engine =
                SingleNodeEngine::with_store_and_persistence(store, pools, 8 * 1024 * 1024, None)
                    .expect("eng");
            let breakers = CircuitBreakerRegistry::from_budget(&MemoryBudget::from_total_bytes(
                64 * 1024 * 1024,
                MemoryProfile::Balanced,
            ));
            engine.set_breakers(breakers.clone());
            (engine, breakers)
        };
        let (eng_a, br_a) = make_engine("brk-a");
        let (eng_b, br_b) = make_engine("brk-b");
        let run_search = |eng: &SingleNodeEngine, name: &str| {
            let req = SearchRequest::new(
                name,
                parse_query_dsl(
                    r#"{"bool":{"filter":[{"term":{"k":"k1"}},{"range":{"n":{"gte":5}}}]}}"#,
                )
                .expect("query"),
            );
            let _ = eng.search(&[name.to_owned()], &req).expect("search");
            let _ = eng.search(&[name.to_owned()], &req).expect("search cached");
        };
        let populate_and_search = |eng: &SingleNodeEngine, name: &str| {
            eng.create_index(
                name,
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"k":{"type":"keyword"},"n":{"type":"integer"},"t":{"type":"text"}}}}"#,
            )
            .expect("create");
            let target = eng
                .prepare_bulk_targets(name)
                .expect("target")
                .expect("exists")
                .into_iter()
                .next()
                .expect("unit 0");
            for batch in 0..2 {
                let bodies: Vec<Vec<u8>> = (0..400)
                    .map(|i| {
                        let id = batch * 400 + i;
                        format!(r#"{{"k":"k{}","n":{id},"t":"red fox"}}"#, id % 7).into_bytes()
                    })
                    .collect();
                let inputs: Vec<BulkIndexInput<'_>> = bodies
                    .iter()
                    .enumerate()
                    .map(|(i, b)| BulkIndexInput {
                        source: Bytes::copy_from_slice(b),
                        source_str: None,
                        id: Some(Cow::Owned((batch * 400 + i).to_string())),
                        auto_id: None,
                        generated_id: false,
                        create_only: false,
                        if_seq_no: None,
                        if_primary_term: None,
                        version: None,
                        version_type: None,
                        concurrency: ConcurrencyCheck::None,
                    })
                    .collect();
                let _ = eng.bulk_index_documents(&target, &inputs, None);
                eng.refresh_index(name).expect("refresh");
            }
            run_search(eng, name);
            // Also verify request cache entry referencing a live segment is dropped on segment drop.
            let seg_ulids: Vec<(SegmentUlid, u64)> = {
                let state = SingleNodeEngine::lock(&target.shard);
                state.segments.iter().map(|s| (s.ulid, 0)).collect()
            };
            eng.put_request_cache(
                RequestCacheKey {
                    shard_generations: vec![(target.shard.uuid, seg_ulids)],
                    security_epoch: 0,
                    principal_id: String::new(),
                    tenant: quorix_common::Tenant::Global,
                    body: b"q".to_vec(),
                    query_params: String::new(),
                },
                Bytes::from(vec![b'{'; 512]),
            );
        };

        let exact_fielddata = |br: &CircuitBreakerRegistry| {
            br.flush_all_cached_credits();
            br.estimated_bytes(quorix_common::BreakerKind::Fielddata)
        };
        let start_a = exact_fielddata(&br_a);
        let start_b = exact_fielddata(&br_b);
        assert_eq!(start_a, 0);
        assert_eq!(start_b, 0);

        populate_and_search(&eng_a, "a");
        let after_a = exact_fielddata(&br_a);
        assert!(after_a > 0, "node A must bill its own filter/term caches");
        assert_eq!(exact_fielddata(&br_b), 0, "the work of A is billed to B");
        populate_and_search(&eng_b, "b");
        let after_b = exact_fielddata(&br_b);
        assert!(after_b > 0, "node B must bill its own filter/term caches");
        assert_eq!(
            exact_fielddata(&br_a),
            after_a,
            "the work of B is billed to A"
        );

        // Merging retired segments drops their cached filter/request/term-dict entries.
        let shard_a = eng_a.shard("a").expect("shard a");
        eng_a
            .forcemerge_shard(&shard_a, Some(1), false, false)
            .expect("forcemerge a");
        let after_merge_a = exact_fielddata(&br_a);
        assert_eq!(
            after_merge_a, 0,
            "merge must drop retired segments' cached entries ({after_merge_a} vs {after_a})"
        );
        assert_eq!(
            eng_a.request_cache_bytes_of(shard_a.uuid),
            0,
            "request cache entry referencing merged-away segment must be evicted"
        );

        // Closing releases cached bytes even while readers stay open for realtime GET.
        run_search(&eng_a, "a");
        assert!(exact_fielddata(&br_a) > 0);
        eng_a.close_index("a").expect("close a");
        assert_eq!(
            exact_fielddata(&br_a),
            0,
            "close_index must release fielddata breaker bytes"
        );
        assert_eq!(exact_fielddata(&br_b), after_b);

        // Re-opening, searching, and deleting returns both cache stats and breaker bytes to 0.
        drop(shard_a);
        eng_a.open_index("a").expect("open a");
        run_search(&eng_a, "a");
        assert!(exact_fielddata(&br_a) > 0);
        eng_a.delete_index("a").expect("delete a");
        assert_eq!(
            exact_fielddata(&br_a),
            0,
            "delete_index must release fielddata breaker bytes"
        );
        assert_eq!(eng_a.query_cache_stats().memory_size_in_bytes, 0);

        eng_b.delete_index("b").expect("delete b");
        assert_eq!(exact_fielddata(&br_b), 0);
    }
}
