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

mod access_check;
pub(crate) use access_check::{ACCESS_GET, ACCESS_SEARCH, check_access_expression};
mod analysis_check;
pub(crate) use analysis_check::check_analysis;
mod bulk;
use bulk::{BULK_REQUESTS_IN_FLIGHT, MAPPING_RETRIES, note_index_failure};
pub(crate) use bulk::{
    BulkDeleteInput, BulkGroup, BulkIndexInput, BulkIndexOutcome, BulkIndexTarget,
};
mod caches;
use caches::{
    CachedFilter, FilterCache, FilterCacheKey, SegmentFilterEval, knn_ef_search_setting,
    scored_matches_per_segment,
};
pub(crate) use caches::{RequestCache, RequestCacheKey};
mod data_streams;
mod derived_types;
pub(crate) use derived_types::{
    derived_typed_field, derived_typed_field_with, mapping_with_derived_types,
};
mod field_validation;
mod flushed_readers;
pub(crate) use flushed_readers::{
    FlushedReadersBudget, MAX_FLUSHED_UNPUBLISHED_SEGMENTS, PublishedReaders,
};
use flushed_readers::{
    MAX_REFUSED_UNREGISTERED_CACHE, NON_FLUSHED_FILE_META_ESTIMATE_BYTES,
    NON_FLUSHED_HEAP_OVERHEAD_BYTES, PENDING_RETAINED_CAPACITY, READ_REALTIME_DEADLINE,
    maybe_request_retire_trim, prune_pending_and_shrink,
};
mod index_lifecycle;
mod lifecycle;
mod lookups;
mod mapping_settings;
#[cfg(test)]
use mapping_settings::glob_match;
pub use mapping_settings::validate_index_name;
use mapping_settings::{
    DiscoveredFields, age_since_ms, ensure_timestamp_field_mapping, extract_translog_settings,
    index_created_at_ms, is_non_dynamic_index_setting, matches_ds_pattern,
    normalize_mapping_limit_error, parse_create_settings, parse_create_settings_at,
    parse_create_settings_lenient_at, prefix_xcontent_parse_error, sync_doc_values_from_mapping,
    text_field_options_with_subfields, validate_alias_filter, validate_alias_map_filters,
    validate_data_stream_timestamp,
};
pub(crate) use mapping_settings::{mapping_rejection_error, parse_inline_aliases};
mod merge;
use merge::MergeSnapshot;
mod merge_policy;
use merge_policy::{MERGE_SLOT_RELEASES, MergeStep};
mod metadata_store;
pub use metadata_store::{EngineMetadataStore, SyncMetadataStore};
mod persistence;
pub use persistence::NodePersistence;
mod pull_ingest;
use pull_ingest::engine_ingest_sink;
mod query_rewrite;
use query_rewrite::{
    QUORIX_ROOT_FIELD, agg_tree_needs_scores, alias_field_targets, check_aggs_against_mapping,
    check_values_against_mapping, collect_agg_field_names, collect_derived_restricted_aggs,
    collect_global_ordinal_fields, constant_keyword_values, date_field_formats,
    declared_bucket_count, declared_fields, flat_object_root_doc_values_error,
    keyword_normalizer_filters, mapping_has_join_or_nested_fields, mapping_has_nested_fields,
    mark_mapped_significant_fields, mark_mapped_sort_fields, random_score_salt,
    rank_feature_fielddata_error, rewrite_agg_tree_scaled, scaled_field_factors,
    too_many_buckets_error,
};
pub(crate) use query_rewrite::{
    annotate_mapped_sorts, convert_sort_missing, enforce_returned_bucket_limit,
    extract_mapped_derived_fields, lookup_mapping_field, resolve_alias_with_rules,
    rewrite_query_for_index, rewrite_query_for_index_with_rules,
    wrap_json_query_with_alias_filters, wrap_query_with_alias_filters,
};
mod refresh;
mod search;
mod search_idle;
use search_idle::{
    effective_gc_deletes_ms, effective_search_idle_after_ms, parse_gc_deletes_ms,
    parse_refresh_interval_legacy, parse_refresh_interval_setting,
};
mod search_scope;
pub use search_scope::SearchScope;
pub(crate) use search_scope::{
    PartialRun, PreparedSearch, QueryContext, TargetSnapshot, current_search_cancel,
    with_search_cancel,
};
mod shard;
use shard::RefreshState;
pub use shard::WriteActivity;
pub(crate) use shard::{
    IndexShard, PendingDoc, RefreshGuard, SegmentEntry, ShardState, retire_shard,
};
mod source_helpers;
pub(crate) use source_helpers::{fallback_nested_paths, project};
mod suggest;
#[cfg(test)]
mod test_helpers;
#[cfg(test)]
use test_helpers::*;
mod types;
pub use types::{
    ALLOW_PARTIAL_RESULTS_SETTING, BOOL_MAX_CLAUSE_COUNT_SETTING, ClusterSettings, CommitOutcome,
    DEFAULT_BOOL_MAX_CLAUSE_COUNT, DEFAULT_INDEXING_BUFFER_BYTES, DEFAULT_MAX_BUCKETS,
    DataStreamStats, DocSnapshot, EngineCountResult, EngineSearchResult, IndexStats, IndexSummary,
    MAX_BUCKETS_SETTING, NO_SEQ_NO_COVERAGE, NodeStats, RefreshPolicy, ResizeOwnerSpec,
    RolloverOutcome, SegmentRow, ShardWalBatch, TEST_PERSISTENCE_EPOCH, UpdateRequest,
    WalBatchEntry, WalOp, WalOpKind, WriteOptions, WriteOutcome, WriteResult,
};
pub(crate) use types::{
    BatchAcks, FlushOutcome, QueryStepRun, TOO_MANY_BUCKETS_MARKER, WriteBatch, WriteMode,
    block_on_ready, failed_phase, fresh_segment_ulid, fresh_uuid, internal,
};
use types::{
    DATA_STREAM_CREATE_ONLY_ERR, MAX_SEMANTIC_UPDATE_RETRIES, MAX_STALE_WRITE_INDEX_RETRIES,
    WriteTarget, monotonic_ms, no_embedding_provider, parse_time_value_ms, segment_row,
    template_pipelines,
};
mod update;
mod wal_batch;
#[cfg(test)]
pub(crate) use wal_batch::MAX_PRESSURE_WAITERS;
pub(crate) use wal_batch::MemoryPressureAction;
mod writes;
use writes::{
    build_completion_companion_terms, canonical_source, doc_id_for_write,
    mapping_has_completion_fields, merge_objects, name_document, resolve_dwpt_fields_snapshot,
};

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

use crate::json_out::write_arena_value;

use crate::recovery::{CommitPin, RecoveredIndexData, RecoveryStore};

use crate::replication::{
    OpBatch, OpKind, ReplicatedOp, ReplicationHook, ShardAck, ShardReplication, WritePermit,
};

use crate::sax::{ArenaValue, DedupObject, DocArenaPool, SourceCodecPath, parse_document_dedup};

use crate::segment_sink::{SearchSegmentSink, SegmentFileStore};

mod closed;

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

#[cfg(test)]
mod shard_replace_tests;

pub(crate) use reroute::{
    index_has_semantic_fields, resolve_ml_caller_security, resolve_semantic_target_index,
};

mod snapshot_restore;

mod stats;

pub(crate) use recovery::RecoveryStage;

pub(crate) use snapshot_restore::RestoredStream;

pub use reroute::{RoutedPipelineJob, RoutedPipelineOutput};

pub(crate) use crate::search_phase::is_shard_error;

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
    /// Low, high and flood-stage watermark of the node's configuration.
    pub(crate) node_disk_watermarks: std::sync::OnceLock<[String; 3]>,
    pub(crate) allocation: crate::allocation::Ledger,
    pub(crate) async_searches: crate::async_search::AsyncSearchStore,
    pub(crate) coordinator: LocalSearchCoordinator,
    pub(crate) pools: Arc<ThreadPoolRegistry>,
    pub(crate) analyzers: Arc<AnalyzerRegistry>,
    pub(crate) legacy_analyzers: Arc<AnalyzerRegistry>,
    pub(crate) index_analyzers: RwLock<BTreeMap<String, Arc<AnalyzerRegistry>>>,
    pub(crate) knn_cache: Arc<quorix_index::KnnGraphCache>,
    pub(crate) hnsw_thread_budget: Arc<quorix_index::HnswThreadBudget>,
    pub(crate) knn_models: RwLock<BTreeMap<String, crate::engine_state::KnnModelRecord>>,
    pub(crate) unreadable_knn_models: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) search_pipelines:
        RwLock<BTreeMap<String, Arc<quorix_search::SearchPipelineDefinition>>>,
    pub(crate) unreadable_search_pipelines: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) search_contexts: Arc<SnapshotContextRegistry>,
    pub(crate) script_cache: Arc<quorix_search::quorix_painless::ScriptCache>,
    pub(crate) stored_scripts: RwLock<BTreeMap<String, crate::engine_state::StoredScriptRecord>>,
    pub(crate) unreadable_stored_scripts: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) unreadable_datasources: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) unreadable_snapshot_repos: RwLock<BTreeMap<String, (String, String)>>,
    pub(crate) neural_stats: Arc<crate::engine_state::NeuralStats>,
    pub(crate) embedding_provider: RwLock<Option<Arc<dyn quorix_query::EmbeddingProvider>>>,
    pub(crate) neural_provider: RwLock<Option<Arc<dyn quorix_search::NeuralInferenceProvider>>>,
    pub(crate) dangling_indices: Arc<quorix_cluster::DanglingIndicesManager>,
    /// Sends the operations of this node's primaries to the other copies; unset on a node
    /// that runs alone.
    pub(crate) replication_hook: std::sync::OnceLock<Arc<dyn ReplicationHook>>,
    /// Query steps of searches that another node received, waiting for their fetch step.
    pub(crate) node_steps: crate::engine_state::Contexts<Box<crate::core_handler::HeldSearch>>,
    /// Coordinator-held lookahead buffers for multi-cluster HTTP scroll searches.
    pub(crate) remote_scroll_contexts: crate::engine_state::Contexts<
        Arc<tokio::sync::Mutex<crate::remote_clusters::RemoteScrollState>>,
    >,
    pub(crate) remote_pit_contexts:
        crate::engine_state::Contexts<crate::remote_clusters::RemotePitState>,
    /// Open point-in-time SQL/PPL remote scan contexts waiting for page or close steps.
    pub(crate) sql_scan_steps: crate::engine_state::Contexts<crate::sql_remote::SqlScanContext>,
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
    /// Shards currently running a background reopen after a tragic primary WAL append error.
    reopening_wal: Mutex<std::collections::HashSet<ShardKey>>,
    /// Self weak reference used to spawn per-shard recovery retries from `&self` methods.
    self_weak: std::sync::OnceLock<std::sync::Weak<Self>>,
    pub(crate) remote_clusters: Arc<RemoteClusterRegistry>,
    pub(crate) remote_cluster_runtime: Arc<crate::remote_clusters::RemoteClusterRuntime>,
    pub(crate) ccr_replication: Arc<CcrReplicationManager>,
    pub(crate) wlm: Arc<WlmManager>,
    cluster: RwLock<Arc<dyn crate::cluster_service::ClusterService>>,
    pub(crate) follow: crate::state_follow::FollowState,
    pub(crate) cluster_admin: Arc<crate::engine_state::ClusterAdminState>,
    pub(crate) shard_allocator: Arc<quorix_cluster::BalancedShardAllocator>,
    pub(crate) watermark_monitor: Arc<quorix_cluster::WatermarkMonitor>,
    pub(crate) remote_store_restore: RwLock<Option<Arc<dyn RemoteStoreRestoreCoordinator>>>,
    pub(crate) pull_ingestion: RwLock<BTreeMap<String, Arc<quorix_cluster::PullIngestionIndex>>>,
    pub(crate) pull_ingestion_storage: Arc<SimStorageIo>,
    pub(crate) security_freshness_guard:
        RwLock<Option<Arc<quorix_security::CoordinatorFreshnessGuard>>>,
    pub(crate) security_config_store: Arc<quorix_security::SecurityConfigStore>,
    http_security: RwLock<Option<Arc<crate::security_gate::HttpSecurityState>>>,
    breakers: RwLock<CircuitBreakerRegistry>,
    pub(crate) ml_state: Arc<crate::ml_state::MlHttpState>,
    pub(crate) ml_runtime: Arc<crate::ml_runtime::MlRuntime>,
    pub(crate) sql_ppl_service: Arc<quorix_plugins::quorix_sql_ppl::SqlPplService>,
    pub(crate) plugin_registry: Arc<quorix_plugins::PluginRegistry>,
    /// Serializes background and test-driven job rounds on this node so two rounds never overlap.
    pub(crate) job_round_lock: std::sync::Mutex<()>,
    /// Tracks active resize target UUIDs on this node for the level-triggered orphan reconciler.
    pub(crate) resize_tracker: Arc<crate::indices_ops::ResizeTracker>,
    pub(crate) clock: Arc<dyn QuorixClock>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) ism_clock: Arc<crate::engine_state::SingleNodeIsmClock>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) ism_backend: Arc<crate::ism_live_backend::SingleNodeIsmBackend>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    pub(crate) ism_engine: Arc<quorix_plugins::IsmEngine>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    job_hooks: Arc<crate::alerting_jobs::JobHooks>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
    scheduled_jobs_hook: Arc<dyn crate::engine_state::ScheduledJobsHook>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
    pub(crate) ltr_engine: Arc<quorix_plugins::LtrEngine>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
    pub(crate) top_queries_tracker: Arc<quorix_plugins::TopQueriesTracker>,
    pub(crate) snapshot_engine: Arc<quorix_plugins::SnapshotEngine>,
    pub(crate) indexing_buffer_bytes: usize,
    /// Write-buffer memory shared by the DWPT pools of all indices of this node.
    pub(crate) write_budget: Arc<quorix_index::NodeWriteBudget>,
    /// Node-wide `docIdLock` table shared by all shards (avoids `128 KiB` per empty index).
    pub(crate) doc_locks: Arc<quorix_index::DocIdLockTable>,
    /// Memory budget shared by all shards' `PublishedReaders::flushed` readers and summary Blooms.
    pub(crate) flushed_budget: Arc<FlushedReadersBudget>,
    /// Node-wide memory budget for operations retained after recovery without a global checkpoint.
    pub(crate) untracked_retained_budget: Arc<crate::replication::UntrackedBudget>,
    /// Number of `_bulk` requests currently waiting under real-memory pressure.
    pressure_waiters: AtomicUsize,
    #[cfg(test)]
    test_pressure_override: Mutex<Option<(quorix_common::MemoryPressureLevel, u64, u64)>>,
    #[cfg(test)]
    test_pressure_gate: Mutex<Option<tokio::sync::watch::Receiver<bool>>>,
    #[cfg(test)]
    test_pressure_waiters_full: tokio::sync::Notify,
    #[cfg(test)]
    test_before_pressure_flush: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    started: Instant,
    /// Shards that could not be opened when the node started, with the reason. Their files stay
    /// as they are, and no empty shard takes their place.
    closed_shards: RwLock<BTreeMap<(IndexUuid, u32), closed::ClosedShard>>,
    /// Held by a try to open a closed shard and by the removal of its files.
    closed_attempt: Mutex<()>,
    /// Once-bound upward hooks for handler-owned behavior.
    pub(crate) hooks: crate::engine_hooks::EngineHooks,
}

impl std::fmt::Debug for SingleNodeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleNodeEngine")
            .field("indices", &self.list_index_names())
            .finish_non_exhaustive()
    }
}
