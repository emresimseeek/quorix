//! Live per-shard segment replication lag and throughput metrics.
//!
//! Exposes [`SegmentReplicationStats`] and [`CatSegmentReplicationRow`] so HTTP handlers
//! (e.g. `/_cat/segment_replication`) can render replication progress without coupling
//! `quorix-cluster` to `quorix-http`.

use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Current lifecycle stage of a replica shard's segment replication pull loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReplicationStage {
    /// No active replication cycle is running.
    #[default]
    Idle,
    /// Waiting for `quorix_raft::MappingVersionBarrier` to catch up to the checkpoint's schema.
    WaitingForMapping,
    /// Streaming missing segment files over Plane 2 in 64 KiB chunks.
    FetchingSegments,
    /// Verifying per-chunk and whole-file `XXH3-128` checksums before commit.
    Verifying,
    /// Fsyncing downloaded files, committing `commit_<gen>.qmeta`, and pruning obsolete files.
    Committing,
    /// Latest received checkpoint is durably committed and live on the replica.
    Done,
    /// Most recent pull attempt failed.
    Failed,
}

impl ReplicationStage {
    /// Returns the canonical OpenSearch-style stage label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::WaitingForMapping => "WAITING_FOR_MAPPING",
            Self::FetchingSegments => "FETCHING_SEGMENTS",
            Self::Verifying => "VERIFYING",
            Self::Committing => "COMMITTING",
            Self::Done => "DONE",
            Self::Failed => "FAILED",
        }
    }
}

impl fmt::Display for ReplicationStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Serializable row backing `/_cat/segment_replication` for a single replica shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatSegmentReplicationRow {
    /// Index name owning this shard.
    pub index: String,
    /// Shard identifier within the index.
    pub shard: u32,
    /// Estimated wall-clock lag between the primary checkpoint timestamp and receipt (ms).
    pub time_lag_ms: u64,
    /// Missing bytes remaining to fetch for the latest announced checkpoint.
    pub bytes_behind: u64,
    /// Missing immutable segment files remaining to fetch for the latest announced checkpoint.
    pub files_behind: u64,
    /// Number of checkpoint generations the replica trails the primary.
    pub checkpoints_behind: u64,
    /// Current replication stage.
    pub stage: ReplicationStage,
    /// Latest announced primary checkpoint generation.
    pub primary_checkpoint: u64,
    /// Latest durably committed replica checkpoint generation.
    pub replica_checkpoint: u64,
    /// Cumulative payload bytes fetched from the primary across all syncs.
    pub bytes_fetched_total: u64,
    /// Cumulative immutable files fetched from the primary across all syncs.
    pub files_fetched_total: u64,
    /// Cumulative retry count triggered by corrupted chunks, truncation, or digest mismatches.
    pub corrupted_chunk_retries: u64,
    /// Document indexing operations executed on the replica (strictly `0` in segment replication).
    pub replica_indexing_ops: u64,
}

#[derive(Debug, Default)]
struct LagState {
    stage: ReplicationStage,
    time_lag_ms: u64,
    bytes_behind: u64,
    files_behind: u64,
    checkpoints_behind: u64,
    primary_checkpoint: u64,
    replica_checkpoint: u64,
}

/// Thread-safe per-shard tracker for segment replication lag, retries, and throughput.
#[derive(Debug)]
pub struct SegmentReplicationStats {
    index: String,
    shard: u32,
    lag: Mutex<LagState>,
    bytes_fetched_total: AtomicU64,
    files_fetched_total: AtomicU64,
    corrupted_chunk_retries: AtomicU64,
}

/// Alias matching callers that refer to per-shard lag metrics as `SegmentReplicationLagStats`.
pub type SegmentReplicationLagStats = SegmentReplicationStats;

impl SegmentReplicationStats {
    /// Creates a new tracker initialized at `IDLE` with zero lag and zero replica indexing ops.
    #[must_use]
    pub fn new(index: impl Into<String>, shard: u32) -> Self {
        Self {
            index: index.into(),
            shard,
            lag: Mutex::new(LagState::default()),
            bytes_fetched_total: AtomicU64::new(0),
            files_fetched_total: AtomicU64::new(0),
            corrupted_chunk_retries: AtomicU64::new(0),
        }
    }

    /// Updates the current [`ReplicationStage`].
    pub fn set_stage(&self, stage: ReplicationStage) {
        let mut guard = self
            .lag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.stage = stage;
    }

    /// Records receipt of a newer primary checkpoint and its computed lag metrics.
    pub fn on_checkpoint_received(
        &self,
        primary_checkpoint: u64,
        bytes_behind: u64,
        files_behind: u64,
        checkpoints_behind: u64,
        time_lag_ms: u64,
    ) {
        let mut guard = self
            .lag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.primary_checkpoint = guard.primary_checkpoint.max(primary_checkpoint);
        guard.bytes_behind = bytes_behind;
        guard.files_behind = files_behind;
        guard.checkpoints_behind = checkpoints_behind;
        guard.time_lag_ms = time_lag_ms;
    }

    /// Decrements pending file/byte lag counters after a single file is verified and staged.
    pub fn on_file_staged(&self, file_bytes: u64) {
        let mut guard = self
            .lag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.bytes_behind = guard.bytes_behind.saturating_sub(file_bytes);
        guard.files_behind = guard.files_behind.saturating_sub(1);
    }

    /// Records durable commit of `checkpoint_gen`, clearing lag counters and setting `DONE`.
    pub fn on_checkpoint_committed(&self, checkpoint_gen: u64) {
        let mut guard = self
            .lag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.replica_checkpoint = guard.replica_checkpoint.max(checkpoint_gen);
        guard.primary_checkpoint = guard.primary_checkpoint.max(checkpoint_gen);
        guard.bytes_behind = 0;
        guard.files_behind = 0;
        guard.checkpoints_behind = 0;
        guard.time_lag_ms = 0;
        guard.stage = ReplicationStage::Done;
    }

    /// Records verified payload bytes fetched from the primary.
    pub fn record_bytes_fetched(&self, bytes: u64) {
        self.bytes_fetched_total.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Records a single immutable file successfully fetched and verified.
    pub fn record_file_fetched(&self) {
        self.files_fetched_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments the corrupted-chunk / verification retry counter.
    pub fn record_corrupted_chunk_retry(&self) {
        self.corrupted_chunk_retries.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns a consistent [`CatSegmentReplicationRow`] snapshot.
    ///
    /// `replica_indexing_ops` is always `0` under Segment Replication.
    #[must_use]
    pub fn snapshot(&self) -> CatSegmentReplicationRow {
        let guard = self
            .lag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CatSegmentReplicationRow {
            index: self.index.clone(),
            shard: self.shard,
            time_lag_ms: guard.time_lag_ms,
            bytes_behind: guard.bytes_behind,
            files_behind: guard.files_behind,
            checkpoints_behind: guard.checkpoints_behind,
            stage: guard.stage,
            primary_checkpoint: guard.primary_checkpoint,
            replica_checkpoint: guard.replica_checkpoint,
            bytes_fetched_total: self.bytes_fetched_total.load(Ordering::Relaxed),
            files_fetched_total: self.files_fetched_total.load(Ordering::Relaxed),
            corrupted_chunk_retries: self.corrupted_chunk_retries.load(Ordering::Relaxed),
            replica_indexing_ops: 0,
        }
    }
}
