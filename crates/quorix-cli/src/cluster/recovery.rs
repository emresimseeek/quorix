//! Recovery of a copy: the source on the primary and the driver on the node that recovers.
//!
//! Filled by person B.
//!
//! Source ([`RecoveryService`], on the primary):
//! - `recovery.start`: check term and primary; `ShardTracker::add_recovering_target` first, then
//!   wait until `writes_before_have_ended(epoch)` (use `ShardTracker::subscribe`), then
//!   `Engine::open_recovery_source`. The order matters: the proof is in the text of
//!   `super::tracker`. Keep the source under a random handle.
//! - `recovery.read`: pieces of at most [`super::repl_wire::MAX_READ_BYTES`].
//! - `recovery.finalize`: block new writes for a moment (`block_writes`, bounded), wait for the
//!   writes in flight, check that the local checkpoint of the copy reaches the global
//!   checkpoint of the primary, commit `CopyStarted`, answer. A copy that is behind gets
//!   `needed_checkpoint` and fetches more.
//! - `recovery.release` and expiry: sources are released on success, failure, disconnect, a term
//!   change, and after [`SOURCE_IDLE_EXPIRY`] without activity; the target leaves the set of
//!   copies on failure (`cancel_recovering_target`).
//!
//! Driver ([`RecoveryDriver`], on the node that recovers):
//! - For every entry of `EnginePort::pending_recoveries` after each state change, at most
//!   `cluster.routing.allocation.node_concurrent_recoveries` at once, not at all while
//!   `cluster.routing.allocation.enable` forbids it.
//! - `engine.recovery_target(metadata)`; `recovery.start`; files that are missing or differ
//!   (parallel, resumable by offset, hash checked, throttled by `indices.recovery.max_bytes_per_sec`);
//!   the operations between `committed_seq_no` and the first buffered one come from the primary
//!   (`ops_above`) into `buffer_ops` (`OpsNotRetained` means a new file recovery); `finish`;
//!   `recovery.finalize`. Local files that exist and are valid are reused.
//! - Every error: drop the target, back off ([`BACKOFF_MIN`] to [`BACKOFF_MAX`]), start again
//!   when the state still wants it. A failed install after the directory swap leaves the
//!   engine without a shard: the copy is pending again and the driver starts over. A deleted
//!   index ends it.

use std::sync::Arc;
use std::time::Duration;

use quorix_common::{IndexUuid, QuorixResult};
use quorix_http::SingleNodeEngine;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::core::ClusterCore;
use super::engine_port::EnginePort;
use super::repl_wire::{
    RecoveryFinalizeReply, RecoveryFinalizeRequest, RecoveryReadReply, RecoveryReadRequest,
    RecoveryReleaseReply, RecoveryReleaseRequest, RecoveryStartReply, RecoveryStartRequest,
    not_implemented,
};
use super::tracker::Trackers;

/// A source that sees no call for this long is released.
pub const SOURCE_IDLE_EXPIRY: Duration = Duration::from_secs(300);
/// Shortest wait before a failed recovery starts again.
pub const BACKOFF_MIN: Duration = Duration::from_secs(1);
/// Longest wait before a failed recovery starts again.
pub const BACKOFF_MAX: Duration = Duration::from_secs(60);

/// Settings of recoveries on this node.
#[derive(Debug, Clone)]
pub struct RecoverySettings {
    /// `cluster.routing.allocation.node_concurrent_recoveries` (default 2).
    pub node_concurrent_recoveries: usize,
    /// `indices.recovery.max_bytes_per_sec` (default 40 MiB); `None` is unlimited (`0` or `-1`).
    pub max_bytes_per_sec: Option<u64>,
    /// Bytes of one `recovery.read`.
    pub chunk_bytes: u32,
    /// Files fetched at the same time by one recovery.
    pub parallel_files: usize,
}

impl Default for RecoverySettings {
    fn default() -> Self {
        Self {
            node_concurrent_recoveries: 2,
            max_bytes_per_sec: Some(40 * 1024 * 1024),
            chunk_bytes: super::repl_wire::MAX_READ_BYTES,
            parallel_files: 2,
        }
    }
}

/// Where a recovery is, for `_cat/recovery` and `_recovery`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryStageKind {
    /// Waiting for a free slot or for the backoff.
    Queued,
    /// Asking the primary to start.
    Init,
    /// Fetching files.
    Files,
    /// Applying the buffered operations and checking with the primary.
    Translog,
    /// Finishing.
    Finalize,
    /// Done.
    Done,
}

/// Progress of one recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryProgress {
    /// Index being recovered.
    pub uuid: IndexUuid,
    /// Index name.
    pub index: String,
    /// Stage.
    pub stage: RecoveryStageKind,
    /// Files to fetch.
    pub files_total: u64,
    /// Files fetched.
    pub files_done: u64,
    /// Bytes to fetch.
    pub bytes_total: u64,
    /// Bytes fetched.
    pub bytes_done: u64,
    /// Number of tries so far.
    pub attempt: u32,
}

/// The sources that this node serves, keyed by recovery handle.
pub struct RecoveryService {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
}

impl RecoveryService {
    /// Creates the service.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        trackers: Arc<Trackers>,
    ) -> Arc<Self> {
        Arc::new(Self {
            core,
            engine,
            trackers,
        })
    }

    /// `recovery.start`.
    pub async fn start(
        &self,
        _request: RecoveryStartRequest,
        _deadline: Instant,
    ) -> QuorixResult<RecoveryStartReply> {
        Err(not_implemented("serving the start of a recovery"))
    }

    /// `recovery.read`.
    pub async fn read(
        &self,
        _request: RecoveryReadRequest,
        _deadline: Instant,
    ) -> QuorixResult<RecoveryReadReply> {
        Err(not_implemented("serving a file of a recovery"))
    }

    /// `recovery.finalize`.
    pub async fn finalize(
        &self,
        _request: RecoveryFinalizeRequest,
        _deadline: Instant,
    ) -> QuorixResult<RecoveryFinalizeReply> {
        Err(not_implemented("finalizing a recovery"))
    }

    /// `recovery.release`.
    pub async fn release(
        &self,
        _request: RecoveryReleaseRequest,
        _deadline: Instant,
    ) -> QuorixResult<RecoveryReleaseReply> {
        Err(not_implemented("releasing a recovery"))
    }

    /// Releases the sources that are idle for [`SOURCE_IDLE_EXPIRY`] or whose term is over.
    /// Called by the driver loop of the node, not by a timer of its own.
    pub fn expire_sources(&self) {}
}

/// Starts and watches the recoveries of the copies this node must obtain.
pub struct RecoveryDriver {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub port: Arc<dyn EnginePort>,
    pub settings: RecoverySettings,
}

impl RecoveryDriver {
    /// Creates the driver; [`Self::spawn`] runs it.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        port: Arc<dyn EnginePort>,
        settings: RecoverySettings,
    ) -> Arc<Self> {
        Arc::new(Self {
            core,
            engine,
            port,
            settings,
        })
    }

    /// The recoveries that run or wait, with their progress.
    #[must_use]
    pub fn progress(&self) -> Vec<RecoveryProgress> {
        Vec::new()
    }

    /// Runs the driver until `shutdown` turns `true`; it wakes on every change of the cluster
    /// state and when a recovery ends, never on a timer of its own for idle nodes.
    pub fn spawn(self: Arc<Self>, _shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
        tokio::spawn(async {})
    }
}
