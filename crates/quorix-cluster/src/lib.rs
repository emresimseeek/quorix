//! Segment/document replication, pinning leases, ARS, tree-reduce scatter-gather, and remote storage.

pub mod allocator;
pub mod ars;
pub mod ccr_ccs;
pub mod dangling;
pub mod distributed_tasks;
pub mod doc_repl;
pub mod failover;
pub mod peer_recovery;
pub mod pinning_lease;
pub mod pull_ingestion;
pub mod remote_manifest;
pub mod remote_segments;
pub mod remote_translog;
pub mod repl_stats;
pub mod replica_pull;
pub mod routing;
pub mod scatter_gather;
pub mod segment_repl;
pub mod tree_reduce;
pub mod wal_repl;
pub mod watermark_monitor;
pub mod wlm;

pub use allocator::{
    AllocationBalanceConfig, AllocationExplanation, AllocationFilter, BalancedShardAllocator,
    DeciderDecision, DeciderResult, NodeAllocationDecision, NodeAllocationInfo, RerouteCommand,
    RerouteRequest, RerouteResponse, ShardPlacement,
};
pub use ars::{AdaptiveReplicaSelector, ArsConfig, InFlightGuard, NodeArsSnapshot};
pub use ccr_ccs::{
    AutofollowRule, AutofollowStats, CcrReplicationManager, FollowerReplication, FollowerState,
    FollowerStats, LeaderStats, RemoteClusterConfig, RemoteClusterRegistry, RemoteClusterStatus,
    parse_ccs_target, resolve_ccs_target,
};
pub use dangling::{DanglingIndexInfo, DanglingIndicesManager};
pub use distributed_tasks::{
    AsyncSearchRecord, AsyncSearchState, CancelTaskReport, DistributedAsyncSearchManager,
    DistributedPitManager, DistributedPitRecord, DistributedScrollContext,
    DistributedScrollManager, DistributedTaskCoordinator, PitPinBackend, ShardPinHandle,
    ShardScrollCursor, TaskId, TaskInfo, TaskListFilter,
};
pub use doc_repl::{
    DocReplicationStats, DwptReplicaApplier, ReplicaDocApplier, ReplicatedFieldSpec,
};
pub use failover::{
    FailoverDecision, FailoverMetadataHook, PrimaryFailoverCoordinator, PrimaryPromotionReport,
    PromoteReplicaParams, ReplicaCandidate, ShardAllocationState, StandaloneFailoverMetadataHook,
    fence_stale_term, promote_replica_to_primary, select_best_in_sync_candidate,
};
pub use peer_recovery::{
    LocalIntegrityOutcome, PeerRecoveryCoordinator, PeerRecoveryParams, PeerRecoveryReport,
    PeerRecoveryStage, QuarantineRecord, ShardIntegrityVerifier,
};
pub use pinning_lease::{
    DEFAULT_FLOOD_WATERMARK, DEFAULT_HIGH_WATERMARK, DEFAULT_LOW_WATERMARK,
    DEFAULT_STALL_TIMEOUT_MS, DiskWatermarkConfig, DiskWatermarkState, LEASE_EVICTED_MARKER,
    LeaseId, LeaseState, PinningLeaseStats, ReclaimReport, SegmentPinningLease,
    SegmentPinningLeaseManager, is_lease_evicted_error, lease_evicted_error,
};
pub use pull_ingestion::{
    BackpressureSignal, DEFAULT_HIGH_WATERMARK_RATIO, DEFAULT_MAX_BUFFER_RATIO,
    DEFAULT_POLL_BATCH_SIZE, IngestionErrorStrategy, IngestionSourceType,
    MAX_PULL_OFFSET_FILE_BYTES, ObjectStorePullSource, PULL_OFFSET_PREFIX, PULL_OFFSET_SUFFIX,
    PointerInitReset, PollOutcome, PollerState, PullCheckpoint, PullIngestionConfig,
    PullIngestionIndex, PullIngestionShard, PullIngestionSink, PullIngestionSource,
    ShardIngestionState, ShardOffsetPointer, ShardPullPoller, SourceBatch, SourceRecord,
    load_latest_checkpoint, pull_offset_filename, validate_json_object,
};
pub use remote_manifest::{
    FencedPrimaryHandle, MAX_REMOTE_MANIFEST_BYTES, ManifestDecodeError, ManifestError,
    ManifestFenceError, ManifestLease, ManifestValidationError, PrimaryFenceState,
    ROOT_MANIFEST_FILE_NAME, RemoteManifestManager, RemoteRootManifest, RemoteSegmentEntry,
    RemoteTranslogPointer, SEGMENTS_DIR_NAME, SHARDS_KEY_PREFIX, TRANSLOG_DIR_NAME, TermGcReport,
    TermGcTask, compute_xxh3_128_halves, root_manifest_key, run_term_gc, segment_object_key,
    terms_prefix, translog_object_key,
};
pub use remote_segments::{
    DEFAULT_MAX_CONCURRENT_TRANSFERS, RegisteredRemoteStoreRestoreCoordinator,
    RemoteRestoreShardRegistration, RemoteSegmentDownloadResult, RemoteSegmentDownloader,
    RemoteSegmentError, RemoteSegmentUploadResult, RemoteSegmentUploader,
    RemoteStoreRestoreCoordinator, RemoteStoreRestoreReport, RemoteStoreRestoreRequest,
    RemoteStoreRestoreShardResult, RemoteStoreStats, SharedRemoteStoreStats,
    remote_commit_meta_filename, shard_uuid_bytes,
};
pub use remote_translog::{
    DEFAULT_ASYNC_BATCH_INTERVAL_MS, DEFAULT_ASYNC_BATCH_MAX_BYTES,
    DEFAULT_SYNC_GROUP_COMMIT_WINDOW_MS, EXPRESS_SYNC_GROUP_COMMIT_WINDOW_MS,
    EffectiveRemoteDurabilityPath, REMOTE_TRANSLOG_FORMAT_VERSION, REMOTE_TRANSLOG_MAGIC,
    RemoteTranslogAck, RemoteTranslogBlob, RemoteTranslogConfig, RemoteTranslogError,
    RemoteTranslogFlushResult, RemoteTranslogOpKind, RemoteTranslogRecord,
    RemoteTranslogReplayResult, RemoteTranslogStats, RemoteTranslogUploader,
    SYNC_GROUP_COMMIT_MAX_RECORDS, TranslogDurabilityMode, decode_remote_translog_blob,
    encode_remote_translog_blob, replay_remote_translogs,
};
pub use repl_stats::{
    CatSegmentReplicationRow, ReplicationStage, SegmentReplicationLagStats, SegmentReplicationStats,
};
pub use replica_pull::{ReplicaPullConfig, ReplicaPullCoordinator, ReplicaPullOutcome};
pub use routing::{
    BulkNodeBatch, BulkRouteItem, CoordinatorRouter, MgetRouteItem, MgetShardBatch,
    MsearchSubRequest, MsearchSubRoute, ROUTING_PARTITION_SIZE_SETTING, compute_doc_shard_id,
    compute_index_doc_shard_id, compute_shard_id,
};
pub use scatter_gather::{
    CollectionStatistics, DEFAULT_PERCENTILE_SCALE, DistributedSearchHit, DistributedSearchRequest,
    DistributedSearchResponse, FetchedDoc, PartialAggResult, PartialAggSpec, PercentileSketch,
    ScatterGatherCoordinator, ScatterGatherStats, SearchType, ShardDocHit, ShardFetchRequest,
    ShardFetchResponse, ShardQueryRequest, ShardQueryResponse, ShardSearchExecutor,
    compare_shard_hits, merge_partial_aggs,
};
pub use segment_repl::{
    PrimaryCheckpointPublisher, ReplicationCheckpoint, SegmentFileKind, SegmentFileServer,
    SegmentFileSpec, compute_segment_file_spec,
};
pub use tree_reduce::{
    DEFAULT_BATCHED_REDUCE_SIZE, DEFAULT_MAX_INTERMEDIATE_BATCH_BYTES,
    DEFAULT_TREE_REDUCE_THRESHOLD, HopContext, HopTelemetry, IntermediateReduceResult,
    TreeReduceConfig, TreeReduceCoordinator, TreeReduceResponse, TreeReduceTelemetry,
    derive_span_id,
};
pub use wal_repl::{
    BulkWalOpInput, FailedReplicaAction, PrimaryWriteConfig, PrimaryWriteCoordinator,
    ReplicaEvictionKind, ReplicaWalAck, ReplicaWalReceiver, ReplicaWalReceiverConfig,
    ReplicationType, ShardCheckpoints, WaitForActiveShards, WriteQuorumAck,
};
pub use watermark_monitor::{
    DEFAULT_FLOOD_STAGE_RELEASE_WATERMARK, IndexShardHosting, WatermarkAction, WatermarkActionPlan,
    WatermarkEvictionReport, WatermarkLevel, WatermarkMonitor, WatermarkMonitorConfig,
};
pub use wlm::{
    QueryGroup, QueryGroupStats, ResiliencyMode, ResourceLimits, WlmManager, WlmNodeStats,
    WlmQueryGuard, WlmRejection, WlmRejectionDetail, WlmUsage,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-cluster";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_storage::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_search::CRATE_NAME,
    quorix_transport::CRATE_NAME,
    quorix_raft::CRATE_NAME,
];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-cluster");
    }
}
