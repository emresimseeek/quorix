//! XXH3-128 incremental Snapshot/Restore engine (16 ops), Repository Registry, and Snapshot
//! Management (8 ops).

#![deny(unsafe_code)]

pub mod data;
pub mod engine;
pub mod json;
pub mod manifest;
pub mod repo;
pub mod sm;

pub use data::{
    CHUNK_BYTES, ChunkRef, RestoreSink, ShardFile, SnapshotFileRef, SnapshotShardSource,
    UploadedIndex, restore_files, upload_shard,
};
pub use engine::{
    CreateSnapshotRequest, InMemoryIndex, InMemorySnapshotCluster, RestoreNote, RestoreRequest,
    RestoreResult, RestoredDataStream, RestoredIndexData, RestoredUnitData, SnapshotClusterBackend,
    SnapshotEngine, SnapshotError, SnapshotIndexMeta, SnapshotState, xxh3_128_digest, xxh3_128_hex,
};
pub use manifest::{
    SnapshotDataStream, SnapshotFailure, SnapshotIndexLayout, SnapshotIndexRecord,
    SnapshotManifest, SnapshotStats, SnapshotUnitRecord,
};
pub use repo::{
    RepositoryCleanupResult, RepositoryError, RepositoryRegistry, RepositoryType,
    RepositoryVerifyResult, SnapshotRepository, VerifiedNode,
};
pub use sm::{
    SM_API_OPERATIONS, SmDeletionPolicy, SmEngine, SmError, SmExplainEntry, SmExtra, SmHost,
    SmPolicy, SmRunReport, SmSchedule, SmSnapshotInfo, SmTickReport, format_java_date, sm_job_id,
};

/// Exact 16 OpenSearch `snapshot` REST operations matching `routes_table.rs`.
pub const SNAPSHOT_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_snapshot"),
    ("GET", "/_snapshot/_status"),
    ("GET", "/_snapshot/{repository}"),
    ("POST", "/_snapshot/{repository}"),
    ("PUT", "/_snapshot/{repository}"),
    ("DELETE", "/_snapshot/{repository}"),
    ("POST", "/_snapshot/{repository}/_cleanup"),
    ("GET", "/_snapshot/{repository}/_status"),
    ("POST", "/_snapshot/{repository}/_verify"),
    ("GET", "/_snapshot/{repository}/{snapshot}"),
    ("POST", "/_snapshot/{repository}/{snapshot}"),
    ("PUT", "/_snapshot/{repository}/{snapshot}"),
    ("DELETE", "/_snapshot/{repository}/{snapshot}"),
    (
        "PUT",
        "/_snapshot/{repository}/{snapshot}/_clone/{target_snapshot}",
    ),
    ("POST", "/_snapshot/{repository}/{snapshot}/_restore"),
    ("GET", "/_snapshot/{repository}/{snapshot}/_status"),
];
