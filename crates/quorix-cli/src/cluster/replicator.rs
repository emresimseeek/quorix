//! The primary side of replication.
//!
//! [`Replicator`] is the [`ReplicationHook`] of the engine: it checks that this node may write
//! (primary in the applied state, tracker active for exactly this term, contact to a leader
//! within the election timeout, `wait_for_active_shards`), counts the write in flight, sends the
//! operations to every copy that the tracker names AFTER the local write, collects the
//! checkpoints, fails copies through the leader, and advances the global checkpoint.
//!
//! The error of a write that was refused before it ran is a `NotPrimary` fault or a "lease
//! expired" answer: the sender may route the request again. Every error after the local write
//! says that the write was executed, so nobody repeats it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use quorix_common::{
    ClusterStateDelta, IndexUuid, NodeId, QuorixError, QuorixResult, ReplicationFault, ShardKey,
};
use quorix_http::replication::{OpBatch, ReplicationHook, ShardAck, WritePermit};
use quorix_http::{CopyFailure, SingleNodeEngine};
use tokio::runtime::Handle;
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::apply_frames::{ApplyHead, send_frames, split_frames};
use super::blocking::{block_on, in_place};
use super::checkpoint_sync::ShardSync;
use super::copy_outcomes::{CopyReport, settle};
use super::core::ClusterCore;
use super::engine_port::ShardEngineOps;
use super::repl_wire::index_ref_for_placement;
use super::tracker::{ShardTracker, TrackerRefusal, Trackers};
use super::write_gate::{ActiveShards, active_enough, check_lease};
use super::write_settings::{effective_active_shards, stored_value};

pub use super::write_forward::WriteForwardService;

/// Limits and timeouts of the primary side.
#[derive(Debug, Clone)]
pub struct ReplicationSettings {
    /// Longest wait of a write for an active primary and for `wait_for_active_shards` when the
    /// request has no `timeout` of its own (OpenSearch: one minute).
    pub write_timeout: Duration,
    /// Longest time a node may be without contact to a leader and still accept writes (the
    /// election timeout).
    pub lease: Duration,
    /// Longest time for one call to one copy: the time in which fault detection declares a
    /// silent node dead, at most thirty seconds. A copy that swallows packets is failed after it.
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
            copy_call_timeout: copy_call_timeout(&core.settings.follower_check),
            max_apply_bytes: super::repl_wire::MAX_APPLY_BYTES,
        }
    }
}

/// Time a copy may stay silent before a write fails it.
fn copy_call_timeout(check: &crate::config::FollowerCheckConfig) -> Duration {
    const LONGEST: Duration = Duration::from_secs(30);
    const SHORTEST: Duration = Duration::from_secs(1);
    check
        .timeout
        .saturating_mul(check.retry_count.max(1))
        .clamp(SHORTEST, LONGEST)
}

/// Time for one call to a copy: the request's own `timeout` when it is shorter than the limit
/// of the node, but never below one second, so that a short timeout does not fail healthy copies.
fn within_request(limit: Duration, request: Option<Duration>) -> Duration {
    match request {
        Some(wanted) => wanted.max(Duration::from_secs(1)).min(limit),
        None => limit,
    }
}

/// The error of a write that ran on this node and could not be confirmed. It must not look
/// like a refusal before the write, or the sender would run it again.
#[must_use]
pub fn unconfirmed(index: &str, why: &str) -> QuorixError {
    QuorixError::ServiceUnavailable {
        reason: format!(
            "the write to [{index}] was executed on this node but could not be confirmed on the other copies ({why}); its outcome is unknown"
        ),
    }
}

/// The refusal of a node that is not the primary: nothing was executed.
#[must_use]
pub fn not_primary(index: &str) -> QuorixError {
    QuorixError::Replication {
        fault: ReplicationFault::NotPrimary,
        reason: format!("this node is not the primary of [{index}]"),
    }
}

/// The hook of the engine that replicates writes of this node's primaries.
pub struct Replicator {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
    pub runtime: Handle,
    pub settings: ReplicationSettings,
    pub(super) syncs: Mutex<HashMap<ShardKey, Arc<ShardSync>>>,
    this: Weak<Replicator>,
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
        Arc::new_cyclic(|this| Self {
            core,
            engine,
            trackers,
            runtime,
            settings,
            syncs: Mutex::new(HashMap::new()),
            this: this.clone(),
        })
    }

    /// The trackers this replicator works with.
    #[must_use]
    pub fn trackers(&self) -> &Arc<Trackers> {
        &self.trackers
    }

    /// Sends `batch` to the copies the tracker names now and returns who confirmed. Reads the
    /// set of copies after the local write, which is the order recovery relies on.
    ///
    /// A copy of the in-sync set that does not confirm is failed through the leader first; a
    /// failure that cannot be committed, or a copy that knows a higher term, ends the write with
    /// an error and suspends the tracker.
    pub async fn replicate_to_copies(
        &self,
        tracker: &Arc<ShardTracker>,
        batch: OpBatch,
    ) -> QuorixResult<ShardAck> {
        let index = batch.index.clone();
        // Read after the local write: a copy that starts its recovery from now on either is in
        // this set or finds the operation in the commit it copies.
        let Some(targets) = tracker.active_targets() else {
            return Err(unconfirmed(
                &index,
                "this node is no longer the active primary",
            ));
        };
        let recovering_listed = tracker.recovering_copies().len();
        let key = tracker.key();
        let frames = Arc::new(split_frames(&batch.ops, self.settings.max_apply_bytes));
        let head = Arc::new(ApplyHead {
            index: index_ref_for_placement(key, &batch.index, self.core.state().placement_version)?,
            primary_term: targets.term,
            state_version: targets.state_version,
            global_checkpoint: targets.global_checkpoint,
            refresh: batch.refresh,
            sender: self.core.node_id.to_string(),
        });
        let call_timeout = within_request(self.settings.copy_call_timeout, batch.timeout);
        let mut set = JoinSet::new();
        let copies = targets
            .in_sync
            .iter()
            .map(|node| (node, true))
            .chain(targets.recovering.iter().map(|node| (node, false)));
        for (node, in_sync) in copies {
            let joining = targets.joining.contains(node);
            let network = Arc::clone(&self.core.network);
            let (node, head, frames) = (node.clone(), Arc::clone(&head), Arc::clone(&frames));
            let timeout = call_timeout;
            set.spawn_on(
                async move {
                    let result = send_frames(&network, &node, &head, &frames, timeout).await;
                    CopyReport {
                        node,
                        in_sync,
                        joining,
                        result,
                    }
                },
                &self.runtime,
            );
        }
        let mut reports = Vec::new();
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok(report) => reports.push(report),
                Err(_) => return Err(unconfirmed(&index, "a replication task failed")),
            }
        }
        let verdict = settle(tracker, reports);
        if let Some(known) = verdict.higher_term {
            tracker.suspend();
            self.core.logger.warn(
                "replication",
                "deposed",
                &[
                    ("index", &index),
                    ("term", &targets.term.to_string()),
                    ("copy_term", &known.to_string()),
                ],
            );
            return Err(unconfirmed(
                &index,
                "a copy knows a newer primary term, so this node is no longer the primary",
            ));
        }
        let all_confirmed = verdict.failed.is_empty()
            && usize::try_from(verdict.confirmed).is_ok_and(|n| n == targets.in_sync.len());
        let mut failures = Vec::new();
        let deadline = Instant::now() + batch.timeout.unwrap_or(self.settings.write_timeout);
        for (node, error) in verdict.failed {
            self.core.logger.warn(
                "replication",
                "copy_failed",
                &[
                    ("index", &index),
                    ("node", node.as_str()),
                    ("error", &error.to_string()),
                ],
            );
            let version = match self
                .commit_copy_failed_at(key, &node, targets.term, deadline)
                .await
            {
                Ok(version) => version,
                Err(err) => {
                    tracker.suspend();
                    self.core.logger.warn(
                        "replication",
                        "copy_failure_not_committed",
                        &[("index", &index), ("error", &err.to_string())],
                    );
                    return Err(unconfirmed(
                        &index,
                        "the failure of a copy could not be recorded, so this node stops acting as the primary",
                    ));
                }
            };
            tracker.mark_failed(&node, version);
            failures.push(CopyFailure {
                node: node.to_string(),
                error,
                primary: false,
            });
        }
        for (node, error) in verdict.missed_joining {
            self.core.logger.warn(
                "replication",
                "copy_failed",
                &[
                    ("index", &index),
                    ("node", node.as_str()),
                    ("error", &error.to_string()),
                ],
            );
            match self
                .fail_joining_copy(key, &node, targets.term, deadline)
                .await
            {
                Ok(version) => tracker.mark_failed(&node, version),
                Err(err) => {
                    // No suspension: the copy stays needed by every write of this term. It
                    // lacks these operations, so it must fail if the state lists it anyway.
                    tracker.cancel_recovering_target(&node);
                    self.core.logger.warn(
                        "replication",
                        "copy_failure_not_committed",
                        &[("index", &index), ("error", &err.to_string())],
                    );
                    return Err(unconfirmed(
                        &index,
                        "the failure of a copy that was about to be in sync could not be recorded",
                    ));
                }
            };
            failures.push(CopyFailure {
                node: node.to_string(),
                error,
                primary: false,
            });
        }
        if all_confirmed {
            self.sync_for(tracker).note_sent(targets.global_checkpoint);
        }
        let in_sync = u32::try_from(targets.in_sync.len()).unwrap_or(u32::MAX);
        let listed = u32::try_from(recovering_listed).unwrap_or(u32::MAX);
        Ok(ShardAck {
            total: 1u32.saturating_add(in_sync).saturating_add(listed),
            successful: 1u32.saturating_add(verdict.confirmed),
            failed: failures,
        })
    }

    /// Fails a copy whose `CopyStarted` was proposed and may or may not be committed. A
    /// `CopyFailed` of a copy that is still recovering changes nothing, so the proposal is
    /// settled first: with a placement version the copy is listed anew, which refuses the
    /// proposal; without it the copy is put in sync for good. Returns the version of the state
    /// with the failure.
    async fn fail_joining_copy(
        &self,
        key: ShardKey,
        node: &NodeId,
        term: u64,
        deadline: Instant,
    ) -> QuorixResult<u64> {
        let delta = if self.core.state().placement_version > 0 {
            ClusterStateDelta::RenewRecoveries {
                index_uuid: key.uuid,
                shard: key.shard,
                primary_term: term,
            }
        } else {
            ClusterStateDelta::CopyStarted {
                index_uuid: key.uuid,
                shard: key.shard,
                node_id: node.clone(),
                primary_term: term,
                recovery_id: None,
            }
        };
        let timeout = deadline.saturating_duration_since(Instant::now());
        match self
            .core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, timeout)
            .await
        {
            // A conflict: the copy is not recovering any more, or the term is over, which the
            // failure below finds out.
            Ok(_) | Err(QuorixError::VersionConflict { .. }) => {}
            Err(err) => return Err(err),
        }
        self.commit_copy_failed_at(key, node, term, deadline).await
    }

    /// Commits `CopyFailed` for `node` in term `term`, retrying over leader changes until
    /// `deadline`.
    pub async fn commit_copy_failed(
        &self,
        key: ShardKey,
        node: &NodeId,
        term: u64,
        deadline: Instant,
    ) -> QuorixResult<()> {
        self.commit_copy_failed_at(key, node, term, deadline)
            .await
            .map(|_| ())
    }

    /// [`Self::commit_copy_failed`] that returns the version of the state with the change.
    pub async fn commit_copy_failed_at(
        &self,
        key: ShardKey,
        node: &NodeId,
        term: u64,
        deadline: Instant,
    ) -> QuorixResult<u64> {
        let timeout = deadline.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return Err(QuorixError::Timeout {
                reason: "no time is left to record the failure of a copy".to_owned(),
            });
        }
        let delta = ClusterStateDelta::CopyFailed {
            index_uuid: key.uuid,
            shard: key.shard,
            node_id: node.clone(),
            primary_term: term,
        };
        self.core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, timeout)
            .await
            .map(|outcome| outcome.state_version)
    }

    /// Waits until `wanted` copies are active, at most the write timeout.
    fn wait_for_active(
        &self,
        tracker: &ShardTracker,
        index: &str,
        wanted: ActiveShards,
        wait: Duration,
    ) -> QuorixResult<()> {
        let key = tracker.key();
        let active = |t: &ShardTracker| 1 + t.in_sync_copies().len() as u64;
        let total = |t: &ShardTracker| {
            self.core
                .state()
                .index_by_uuid(&key.uuid)
                .and_then(|meta| meta.unit_allocation(key.shard))
                .map_or_else(
                    || active(t) + t.recovering_copies().len() as u64,
                    |alloc| (alloc.in_sync.len() + alloc.recovering.len()) as u64,
                )
        };
        let met = tracker.wait_until(wait, |t| active_enough(wanted, active(t), total(t)));
        if met {
            return Ok(());
        }
        Err(QuorixError::UnavailableShards {
            index: index.to_owned(),
            index_uuid: Some(key.uuid.to_string()),
            shard: Some(quorix_common::ShardId::new(key.shard)),
            reason: format!(
                "[{index}][{}] Not enough active copies to meet shard count of [{}] (have {}, needed {}). Timeout: [{:?}]",
                key.shard,
                match wanted {
                    ActiveShards::All => "all".to_owned(),
                    ActiveShards::Count(n) => n.to_string(),
                },
                active(tracker),
                wanted.needed(total(tracker)),
                wait
            ),
        })
    }

    /// After a write: the engine of this node gets the global checkpoint, and the copies are
    /// told about it when no later write will.
    fn after_replication(&self, tracker: &Arc<ShardTracker>) {
        let global = tracker.global_checkpoint();
        if global >= 0 {
            // The engine caps it at its own local checkpoint.
            let _ = self
                .engine
                .shard_set_global_checkpoint(tracker.key(), global);
        }
        if let Some(this) = self.this.upgrade() {
            this.spawn_checkpoint_sync(tracker);
        }
    }

    /// Starts a write on shard unit `key` on this node.
    pub fn begin_write_shard(
        &self,
        key: ShardKey,
        index: &str,
        wait_for_active_shards: Option<&str>,
        timeout: Option<Duration>,
    ) -> QuorixResult<WritePermit> {
        let wait = timeout.unwrap_or(self.settings.write_timeout);
        let Some(tracker) = self.trackers.get(&key) else {
            return Err(not_primary(index));
        };
        let setting = self
            .core
            .state()
            .index_by_uuid(&key.uuid)
            .and_then(|meta| stored_value(&meta.settings.extra).map(str::to_owned));
        let wanted = effective_active_shards(wait_for_active_shards, setting.as_deref())?;
        // A write that can start at once does not leave the thread it runs on; one that has to
        // wait for a promotion or a block does so without holding a worker of the runtime.
        let guard = match tracker.begin_write(Duration::ZERO) {
            Ok(guard) => guard,
            Err(TrackerRefusal::NotActive(_)) => in_place(|| tracker.begin_write(wait))
                .map_err(|refusal| refusal.into_error(index))?,
            Err(refusal) => return Err(refusal.into_error(index)),
        };
        // The lease is read after the wait: a promotion can take long.
        check_lease(&self.core, self.settings.lease)?;
        if let Some(wanted) = wanted {
            in_place(|| self.wait_for_active(&tracker, index, wanted, wait))?;
        }
        Ok(WritePermit {
            term: guard.term(),
            guard: Box::new(guard),
        })
    }

    /// Replicates `batch` for shard unit `key`.
    pub fn replicate_shard(&self, key: ShardKey, batch: OpBatch) -> QuorixResult<ShardAck> {
        // A batch of no-ops for burned sequence numbers can come for a shard that this request
        // did not write to; it needs no permit, only an active tracker.
        let Some(tracker) = self.trackers.get(&key) else {
            return Err(unconfirmed(
                &batch.index,
                "this node has no tracker for the shard",
            ));
        };
        if let Ok(checkpoints) = self.engine.shard_checkpoints(key) {
            tracker.record_primary_checkpoint(checkpoints.local);
        }
        let result = block_on(&self.runtime, self.replicate_to_copies(&tracker, batch));
        self.after_replication(&tracker);
        result
    }
}

impl ReplicationHook for Replicator {
    fn begin_write(
        &self,
        uuid: &IndexUuid,
        index: &str,
        wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        self.begin_write_within(uuid, index, wait_for_active_shards, None)
    }

    fn begin_write_within(
        &self,
        uuid: &IndexUuid,
        index: &str,
        wait_for_active_shards: Option<&str>,
        timeout: Option<Duration>,
    ) -> QuorixResult<WritePermit> {
        self.begin_write_shard(
            ShardKey::whole(*uuid),
            index,
            wait_for_active_shards,
            timeout,
        )
    }

    fn begin_write_shard(
        &self,
        key: ShardKey,
        index: &str,
        wait_for_active_shards: Option<&str>,
        timeout: Option<Duration>,
    ) -> QuorixResult<WritePermit> {
        Self::begin_write_shard(self, key, index, wait_for_active_shards, timeout)
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        let key = batch.key;
        self.replicate_shard(key, batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FollowerCheckConfig;

    fn check(timeout_secs: u64, retries: u32) -> FollowerCheckConfig {
        FollowerCheckConfig {
            interval: Duration::from_secs(1),
            timeout: Duration::from_secs(timeout_secs),
            retry_count: retries,
        }
    }

    #[test]
    fn a_silent_copy_is_failed_when_fault_detection_would_drop_it() {
        assert_eq!(copy_call_timeout(&check(2, 2)), Duration::from_secs(4));
        assert_eq!(copy_call_timeout(&check(10, 3)), Duration::from_secs(30));
        assert_eq!(copy_call_timeout(&check(60, 3)), Duration::from_secs(30));
        assert_eq!(copy_call_timeout(&check(0, 1)), Duration::from_secs(1));
    }
}
