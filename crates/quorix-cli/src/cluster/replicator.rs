//! The primary side of replication.
//!
//! Filled by person A. [`Replicator`] is the [`ReplicationHook`] of the engine: it checks that
//! this node may write (primary in the applied state, tracker active for exactly this term,
//! contact to a leader within the election timeout, `wait_for_active_shards`), counts the
//! write in flight, sends the operations to every copy that the tracker names AFTER the local
//! write, collects the checkpoints, fails copies through the leader, and advances the global
//! checkpoint. [`WriteForwardService`] answers `write.ops` on the primary.
//!
//! Rules that the bodies must keep (from the contract and the engine):
//! - `replicate` runs on an engine thread, outside all engine locks. It must not be called on
//!   a tokio worker; it enters the runtime with `runtime.block_on` only from blocking threads.
//! - An answer of a copy in recovery (`ApplyReply::buffered`) is no acknowledgement of an
//!   in-sync copy and does not count in `ShardAck::successful`.
//! - A batch of no-ops for burned sequence numbers can arrive for an index without a
//!   `begin_write` (it travels with the next call of any request): accept it, using the term
//!   of the tracker.
//! - A copy of the in-sync set that fails or times out: commit `CopyFailed` (retry over leader
//!   changes until the request timeout), `ShardTracker::mark_failed`, then acknowledge. A commit
//!   that cannot be made, or an answer with `FaultKind::StalePrimaryTerm`, answers the client
//!   with an error and calls `ShardTracker::suspend`.
//! - A failure of a copy in recovery cancels its recovery
//!   (`ShardTracker::cancel_recovering_target`); the write goes on.
//! - Large batches go in frames of at most [`super::repl_wire::MAX_APPLY_BYTES`].

use std::sync::Arc;
use std::time::Duration;

use quorix_common::{IndexUuid, NodeId, QuorixResult};
use quorix_http::replication::{OpBatch, ReplicationHook, ShardAck, WritePermit};
use quorix_http::SingleNodeEngine;
use tokio::runtime::Handle;
use tokio::time::Instant;

use super::core::ClusterCore;
use super::repl_wire::{WriteOpsReply, WriteOpsRequest, not_implemented};
use super::tracker::{ShardTracker, Trackers};

/// Limits and timeouts of the primary side.
#[derive(Debug, Clone)]
pub struct ReplicationSettings {
    /// Longest wait of a write for an active primary and for `wait_for_active_shards` when the
    /// request has no `timeout` of its own (OpenSearch: one minute).
    pub write_timeout: Duration,
    /// Longest time a node may be without contact to a leader and still accept writes (the
    /// election timeout).
    pub lease: Duration,
    /// Longest time for one call to one copy.
    pub copy_call_timeout: Duration,
    /// Largest size of the operations in one `replica.apply` call.
    pub max_apply_bytes: usize,
}

impl ReplicationSettings {
    /// The defaults of the cluster: one minute for writes, the election timeout of the node as
    /// lease, thirty seconds for a call to a copy.
    #[must_use]
    pub fn for_core(core: &ClusterCore) -> Self {
        Self {
            write_timeout: super::settings::WRITE_TIMEOUT,
            lease: Duration::from_millis(core.settings.raft_timing.election_timeout_max_ms),
            copy_call_timeout: Duration::from_secs(30),
            max_apply_bytes: super::repl_wire::MAX_APPLY_BYTES,
        }
    }
}

/// The hook of the engine that replicates writes of this node's primaries.
pub struct Replicator {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
    pub runtime: Handle,
    pub settings: ReplicationSettings,
}

impl Replicator {
    /// Creates the replicator; nothing runs until the engine gets it as its hook.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        trackers: Arc<Trackers>,
        runtime: Handle,
        settings: ReplicationSettings,
    ) -> Arc<Self> {
        Arc::new(Self {
            core,
            engine,
            trackers,
            runtime,
            settings,
        })
    }

    /// The trackers this replicator works with.
    #[must_use]
    pub fn trackers(&self) -> &Arc<Trackers> {
        &self.trackers
    }

    /// Sends `batch` to the copies the tracker names now and returns who confirmed. Reads the
    /// set of copies after the local write, which is the order recovery relies on.
    pub async fn replicate_to_copies(
        &self,
        _tracker: &Arc<ShardTracker>,
        _batch: OpBatch,
    ) -> QuorixResult<ShardAck> {
        Err(not_implemented("replicating operations to the copies"))
    }

    /// Commits `CopyFailed` for `node` in term `term`, retrying over leader changes until
    /// `deadline`.
    pub async fn commit_copy_failed(
        &self,
        _uuid: IndexUuid,
        _node: &NodeId,
        _term: u64,
        _deadline: Instant,
    ) -> QuorixResult<()> {
        Err(not_implemented("failing a copy"))
    }

    /// Sends the global checkpoint alone to the copies when writes pause. One small task per
    /// index with an outstanding difference; it ends when the copies have the value.
    pub fn spawn_checkpoint_sync(self: &Arc<Self>, _tracker: &Arc<ShardTracker>) {}
}

impl ReplicationHook for Replicator {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Err(not_implemented("the permission to write as primary"))
    }

    fn replicate(&self, _batch: OpBatch) -> QuorixResult<ShardAck> {
        Err(not_implemented("replication of a write"))
    }
}

/// Answers `write.ops`: an engine-level write that another node sends because it is not the
/// primary (by-query, reindex, a single write of the engine).
///
/// Runs the operation with the original preconditions on the engine of this node and answers
/// with seq_no, term, version and `_shards`. When this node is not the primary the answer is
/// a `FaultKind::NotPrimary` fault: nothing was executed, the sender routes again.
pub struct WriteForwardService {
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
}

impl WriteForwardService {
    /// Creates the service.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, trackers: Arc<Trackers>) -> Arc<Self> {
        Arc::new(Self { engine, trackers })
    }

    /// Runs the write.
    pub async fn write_ops(
        &self,
        _request: WriteOpsRequest,
        _deadline: Instant,
    ) -> QuorixResult<WriteOpsReply> {
        Err(not_implemented("a write sent to the primary"))
    }
}
