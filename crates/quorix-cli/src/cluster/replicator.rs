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
            resync: false,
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
        let mut changes = tracker.subscribe();
        let reports =
            collect_reports(tracker, targets.term, &index, &mut changes, &mut set).await?;
        let verdict = settle(tracker, reports);
        if self.core.is_shutting_down() {
            for (node, _) in &verdict.missed_joining {
                tracker.cancel_recovering_target(node);
            }
            if !verdict.failed.is_empty()
                || !verdict.missed_joining.is_empty()
                || verdict.higher_term.is_some()
            {
                tracker.suspend();
            }
            return Err(unconfirmed(&index, "this node is shutting down"));
        }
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
            if self.core.is_shutting_down() {
                tracker.suspend();
                return Err(unconfirmed(&index, "this node is shutting down"));
            }
            self.core.logger.warn(
                "replication",
                "copy_failed",
                &[
                    ("index", &index),
                    ("node", node.as_str()),
                    ("error", &error.to_string()),
                ],
            );
            let version = match wait_for_term_or(
                tracker,
                targets.term,
                &index,
                &mut changes,
                self.commit_copy_failed_at(key, &node, targets.term, deadline),
            )
            .await
            {
                Ok(version) => version,
                Err(err) => {
                    if tracker.serves_term(targets.term) {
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
                    return Err(term_lost_error(&index));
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
            if self.core.is_shutting_down() {
                tracker.cancel_recovering_target(&node);
                tracker.suspend();
                return Err(unconfirmed(&index, "this node is shutting down"));
            }
            self.core.logger.warn(
                "replication",
                "copy_failed",
                &[
                    ("index", &index),
                    ("node", node.as_str()),
                    ("error", &error.to_string()),
                ],
            );
            match wait_for_term_or(
                tracker,
                targets.term,
                &index,
                &mut changes,
                self.fail_joining_copy(key, &node, targets.term, deadline),
            )
            .await
            {
                Ok(version) => tracker.mark_failed(&node, version),
                Err(err) => {
                    if tracker.serves_term(targets.term) {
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
                    return Err(term_lost_error(&index));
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
        if self.core.is_shutting_down() {
            return Err(QuorixError::ServiceUnavailable {
                reason: "this node is shutting down".to_owned(),
            });
        }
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
        if self.core.is_shutting_down() {
            return Err(QuorixError::ServiceUnavailable {
                reason: "this node is shutting down".to_owned(),
            });
        }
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

    /// Atomically hands primary ownership from `node` to an explicit in-sync `successor`
    /// (`StepAsidePrimary`, requires placement version 6).
    pub async fn commit_step_aside_at(
        &self,
        key: ShardKey,
        node: &NodeId,
        successor: &NodeId,
        term: u64,
        deadline: Instant,
    ) -> QuorixResult<u64> {
        if self.core.is_shutting_down() {
            return Err(QuorixError::ServiceUnavailable {
                reason: "this node is shutting down".to_owned(),
            });
        }
        let timeout = deadline.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return Err(QuorixError::Timeout {
                reason: "no time is left to step aside from primary".to_owned(),
            });
        }
        let delta = ClusterStateDelta::StepAsidePrimary {
            index_uuid: key.uuid,
            shard: key.shard,
            node_id: node.clone(),
            successor: successor.clone(),
            primary_term: term,
        };
        self.core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, timeout)
            .await
            .map(|outcome| outcome.state_version)
    }

    /// Commits `RaiseHistoryFloor` (idempotent max) before a promotion pulls, fails, fills gaps,
    /// or activates. Requires placement version 6.
    pub async fn commit_history_floor_at(
        &self,
        key: ShardKey,
        term: u64,
        floor: i64,
        holder: &NodeId,
        deadline: Instant,
    ) -> QuorixResult<u64> {
        if self.core.is_shutting_down() {
            return Err(QuorixError::ServiceUnavailable {
                reason: "this node is shutting down".to_owned(),
            });
        }
        let timeout = deadline.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return Err(QuorixError::Timeout {
                reason: "no time is left to raise history_floor".to_owned(),
            });
        }
        let delta = ClusterStateDelta::RaiseHistoryFloor {
            index_uuid: key.uuid,
            shard: key.shard,
            primary_term: term,
            floor,
            holder: holder.clone(),
        };
        self.core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, timeout)
            .await
            .map(|outcome| outcome.state_version)
    }

    fn total_copies_for(&self, tracker: &ShardTracker) -> u64 {
        let key = tracker.key();
        let active = 1 + tracker.in_sync_copies().len() as u64;
        self.core
            .state()
            .index_by_uuid(&key.uuid)
            .and_then(|meta| meta.unit_allocation(key.shard))
            .map_or_else(
                || active + tracker.recovering_copies().len() as u64,
                |alloc| (alloc.in_sync.len() + alloc.recovering.len()) as u64,
            )
    }

    /// After a write: the engine of this node gets the global checkpoint, and the copies are
    /// told about it when no later write will.
    fn after_replication(&self, tracker: &Arc<ShardTracker>) {
        if tracker.phase() != super::tracker::Phase::Active || self.core.is_shutting_down() {
            return;
        }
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
        if self.core.is_shutting_down() {
            return Err(not_primary(index));
        }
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
        let guard =
            acquire_write_guard(&tracker, index, wanted, wait, |t| self.total_copies_for(t))?;
        // The lease is read after the wait: a promotion can take long.
        check_lease(&self.core, self.settings.lease)?;
        if self.core.is_shutting_down() {
            return Err(not_primary(index));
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
        if tracker.phase() == super::tracker::Phase::Active
            && let Ok(checkpoints) = self.engine.shard_checkpoints(key)
        {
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

    fn replicate_batches(
        &self,
        batches: Vec<(OpBatch, Option<WritePermit>)>,
    ) -> std::collections::BTreeMap<ShardKey, QuorixResult<ShardAck>> {
        let mut acks = std::collections::BTreeMap::new();
        if batches.is_empty() {
            return acks;
        }
        let Some(this) = self.this.upgrade() else {
            for (batch, permit) in batches {
                let key = batch.key;
                let res = self.replicate_shard(key, batch);
                drop(permit);
                acks.insert(key, res);
            }
            return acks;
        };
        let results = block_on(&self.runtime, async move {
            let mut set = JoinSet::new();
            let mut in_flight: HashMap<tokio::task::Id, (ShardKey, String)> =
                HashMap::with_capacity(batches.len());
            let mut immediate = Vec::new();
            for (batch, permit) in batches {
                let key = batch.key;
                let Some(tracker) = this.trackers.get(&key) else {
                    drop(permit);
                    immediate.push((
                        key,
                        Err(unconfirmed(
                            &batch.index,
                            "this node has no tracker for the shard",
                        )),
                    ));
                    continue;
                };
                if tracker.phase() == super::tracker::Phase::Active
                    && let Ok(checkpoints) = this.engine.shard_checkpoints(key)
                {
                    tracker.record_primary_checkpoint(checkpoints.local);
                }
                let index = batch.index.clone();
                let repl = Arc::clone(&this);
                let abort = set.spawn_on(
                    async move {
                        let res = repl.replicate_to_copies(&tracker, batch).await;
                        repl.after_replication(&tracker);
                        // Release this shard's write permit as soon as its own replication settles.
                        drop(permit);
                        (key, res)
                    },
                    &self.runtime,
                );
                in_flight.insert(abort.id(), (key, index));
            }
            while let Some(joined) = set.join_next().await {
                match joined {
                    Ok(entry) => {
                        immediate.push(entry);
                    }
                    Err(err) => {
                        if let Some(entry) = join_error_entry(&mut in_flight, err) {
                            immediate.push(entry);
                        }
                    }
                }
            }
            immediate
        });
        for (key, res) in results {
            acks.insert(key, res);
        }
        acks
    }

    fn fail_primary_shard(&self, key: ShardKey, index: &str, error: &QuorixError) {
        let Some(this) = self.this.upgrade() else {
            return;
        };
        let term = this
            .trackers
            .get(&key)
            .and_then(|tracker| tracker.active_targets().map(|targets| targets.term))
            .or_else(|| {
                this.engine
                    .shard_checkpoints(key)
                    .ok()
                    .map(|cp| cp.primary_term)
            })
            .unwrap_or(1);
        let index = index.to_owned();
        let error = error.to_string();
        let node = this.core.node_id.clone();
        this.core.logger.error(
            "replication",
            "primary_wal_failed",
            &[
                ("index", &index),
                ("shard", &key.shard.to_string()),
                ("node", node.as_str()),
                ("term", &term.to_string()),
                ("error", &error),
            ],
        );
        if this.core.is_shutting_down() {
            return;
        }
        let state = this.core.state();
        let successor = if state.placement_version >= quorix_common::STEP_ASIDE_PLACEMENT_VERSION {
            state
                .index_by_uuid(&key.uuid)
                .and_then(|meta| meta.unit_allocation(key.shard))
                .and_then(|alloc| {
                    alloc
                        .in_sync
                        .iter()
                        .find(|n| **n != node && !alloc.converting.contains(n))
                        .cloned()
                })
        } else {
            None
        };
        if let Some(successor) = successor {
            let deadline = Instant::now() + this.settings.write_timeout;
            let runtime = this.runtime.clone();
            runtime.spawn(async move {
                if let Err(err) = this
                    .commit_step_aside_at(key, &node, &successor, term, deadline)
                    .await
                {
                    this.core.logger.error(
                        "replication",
                        "primary_step_aside_rejected",
                        &[
                            ("index", &index),
                            ("shard", &key.shard.to_string()),
                            ("node", node.as_str()),
                            ("successor", successor.as_str()),
                            ("term", &term.to_string()),
                            ("error", &err.to_string()),
                        ],
                    );
                    this.engine.spawn_reopen_wal_failed(key);
                }
            });
        } else {
            // Sole in-sync copy (or cluster below STEP_ASIDE_PLACEMENT_VERSION): reopen the
            // shard from its durable state on disk with growing pauses so writes can resume
            // once the disk issue clears without exposing unconfirmed operations.
            this.engine.spawn_reopen_wal_failed(key);
        }
    }
}

fn join_error_entry(
    in_flight: &mut HashMap<tokio::task::Id, (ShardKey, String)>,
    err: tokio::task::JoinError,
) -> Option<(ShardKey, QuorixResult<ShardAck>)> {
    let (key, index) = in_flight.remove(&err.id())?;
    Some((
        key,
        Err(unconfirmed(
            &index,
            &format!("replication task failed: {err}"),
        )),
    ))
}

enum WaitActive {
    Met,
    NotPrimary,
    TimedOut,
}

fn active_copies(tracker: &ShardTracker) -> u64 {
    1 + tracker.in_sync_copies().len() as u64
}

fn not_enough_active(
    tracker: &ShardTracker,
    index: &str,
    wanted: ActiveShards,
    total: u64,
    wait: Duration,
) -> QuorixError {
    let key = tracker.key();
    QuorixError::UnavailableShards {
        index: index.to_owned(),
        index_uuid: Some(key.uuid.to_string()),
        shard: Some(quorix_common::ShardId::new(key.shard)),
        reason: format!(
            "[{index}][{}] Not enough active copies to meet shard count of [{}] (have {}, needed {}). Timeout: [{wait:?}]",
            key.shard,
            match wanted {
                ActiveShards::All => "all".to_owned(),
                ActiveShards::Count(n) => n.to_string(),
            },
            active_copies(tracker),
            wanted.needed(total),
        ),
    }
}

/// Acquires a write guard for `tracker` without holding an in-flight slot while waiting for
/// `wanted` active copies, a promotion, a write block, or a layout conversion.
fn acquire_write_guard(
    tracker: &Arc<ShardTracker>,
    index: &str,
    wanted: Option<ActiveShards>,
    wait: Duration,
    total_of: impl Fn(&ShardTracker) -> u64,
) -> QuorixResult<super::tracker::WriteGuard> {
    let deadline = Instant::now() + wait;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        // A write that can start at once does not leave the thread it runs on; one that has to
        // wait for a promotion or a block does so without holding a worker of the runtime.
        let guard = match tracker.begin_write(Duration::ZERO) {
            Ok(guard) => guard,
            Err(TrackerRefusal::NotActive(_)) if !left.is_zero() => {
                in_place(|| tracker.begin_write(left))
                    .map_err(|refusal| refusal.into_error(index))?
            }
            Err(refusal) => return Err(refusal.into_error(index)),
        };
        let Some(wanted) = wanted else {
            return Ok(guard);
        };
        let total = total_of(tracker);
        if active_enough(wanted, active_copies(tracker), total) {
            return Ok(guard);
        }
        // Drop the in-flight slot before waiting so promotion, recovery finalize, move finish,
        // and shard conversion drains never wait on a writer that waits on them.
        drop(guard);
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(match tracker.phase() {
                super::tracker::Phase::Idle => TrackerRefusal::NotPrimary.into_error(index),
                super::tracker::Phase::Active => {
                    not_enough_active(tracker, index, wanted, total, wait)
                }
                phase => TrackerRefusal::NotActive(phase).into_error(index),
            });
        }
        let ready = in_place(|| {
            if tracker.wait_until(left, |t| {
                t.phase() == super::tracker::Phase::Idle
                    || (t.can_begin_write() && active_enough(wanted, active_copies(t), total_of(t)))
            }) {
                if tracker.phase() == super::tracker::Phase::Idle {
                    WaitActive::NotPrimary
                } else {
                    WaitActive::Met
                }
            } else {
                WaitActive::TimedOut
            }
        });
        match ready {
            WaitActive::Met => {}
            WaitActive::NotPrimary => return Err(TrackerRefusal::NotPrimary.into_error(index)),
            WaitActive::TimedOut => {
                return Err(not_enough_active(
                    tracker,
                    index,
                    wanted,
                    total_of(tracker),
                    wait,
                ));
            }
        }
    }
}

/// Completes when `tracker` stops actively serving `term`.
async fn wait_term_lost(
    changes: &mut tokio::sync::watch::Receiver<u64>,
    tracker: &ShardTracker,
    term: u64,
) {
    while tracker.serves_term(term) {
        if changes.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

fn term_lost_error(index: &str) -> QuorixError {
    unconfirmed(
        index,
        "this node is no longer the active primary of this term",
    )
}

/// Runs `work`, returning [`term_lost_error`] immediately if `tracker` stops serving `term`.
pub(super) async fn wait_for_term_or<T>(
    tracker: &ShardTracker,
    term: u64,
    index: &str,
    changes: &mut tokio::sync::watch::Receiver<u64>,
    work: impl std::future::Future<Output = QuorixResult<T>>,
) -> QuorixResult<T> {
    tokio::select! {
        biased;
        () = wait_term_lost(changes, tracker, term) => Err(term_lost_error(index)),
        result = work => result,
    }
}

/// Collects copy replication reports, aborting outstanding calls immediately if `tracker`
/// stops actively serving `term`.
async fn collect_reports(
    tracker: &ShardTracker,
    term: u64,
    index: &str,
    changes: &mut tokio::sync::watch::Receiver<u64>,
    set: &mut JoinSet<CopyReport>,
) -> QuorixResult<Vec<CopyReport>> {
    let mut reports = Vec::with_capacity(set.len());
    while !set.is_empty() {
        tokio::select! {
            biased;
            () = wait_term_lost(changes, tracker, term) => {
                set.abort_all();
                return Err(term_lost_error(index));
            }
            joined = set.join_next() => {
                let Some(joined) = joined else {
                    break;
                };
                match joined {
                    Ok(report) => reports.push(report),
                    Err(_) => return Err(unconfirmed(index, "a replication task failed")),
                }
            }
        }
    }
    if !tracker.serves_term(term) {
        return Err(term_lost_error(index));
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FollowerCheckConfig;
    use quorix_common::IndexAllocation;

    fn check(timeout_secs: u64, retries: u32) -> FollowerCheckConfig {
        FollowerCheckConfig {
            interval: Duration::from_secs(1),
            timeout: Duration::from_secs(timeout_secs),
            retry_count: retries,
        }
    }

    fn node(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    fn active_tracker(term: u64, in_sync: Vec<NodeId>) -> Arc<ShardTracker> {
        let tracker = ShardTracker::new(IndexUuid::from_bytes([7; 16]), "logs", node("a"));
        let alloc = IndexAllocation {
            primary_term: term,
            primary: Some(node("a")),
            in_sync,
            ..IndexAllocation::default()
        };
        tracker.apply_state(&alloc, term);
        tracker
            .activate(term, &alloc, term, 0, 0)
            .expect("activate");
        tracker
    }

    #[test]
    fn a_silent_copy_is_failed_when_fault_detection_would_drop_it() {
        assert_eq!(copy_call_timeout(&check(2, 2)), Duration::from_secs(4));
        assert_eq!(copy_call_timeout(&check(10, 3)), Duration::from_secs(30));
        assert_eq!(copy_call_timeout(&check(60, 3)), Duration::from_secs(30));
        assert_eq!(copy_call_timeout(&check(0, 1)), Duration::from_secs(1));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn waiting_for_active_copies_does_not_hold_an_in_flight_slot() {
        let tracker = active_tracker(1, vec![node("a")]);
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let waiting_tx = Mutex::new(Some(waiting_tx));
        let writer_tracker = Arc::clone(&tracker);
        let writer = tokio::task::spawn_blocking(move || {
            acquire_write_guard(
                &writer_tracker,
                "logs",
                Some(ActiveShards::Count(2)),
                Duration::from_secs(60),
                move |_| {
                    // Call 0 checks immediately before drop(guard); call 1 runs inside
                    // `wait_until` right before waiting on the condvar.
                    if calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel) == 1
                        && let Some(tx) =
                            waiting_tx.lock().unwrap_or_else(|p| p.into_inner()).take()
                    {
                        let _ = tx.send(());
                    }
                    2
                },
            )
        });
        waiting_rx.recv().expect("writer entered wait");
        assert_eq!(
            tracker.writes_in_flight(),
            0,
            "must not hold an in-flight write slot while waiting for active copies"
        );
        let promoting = IndexAllocation {
            primary_term: 2,
            primary: Some(node("a")),
            in_sync: vec![node("a"), node("b")],
            ..IndexAllocation::default()
        };
        tracker.apply_state(&promoting, 2);
        assert!(
            super::super::recovery_source::wait_for_no_writes(
                &tracker,
                Instant::now() + Duration::from_secs(5),
            )
            .await
        );
        tracker
            .activate(2, &promoting, 2, 0, 0)
            .expect("activate term 2");
        let guard = writer.await.expect("join").expect("write guard");
        assert_eq!(guard.term(), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn waiting_for_active_copies_stops_when_deposed() {
        let tracker = active_tracker(1, vec![node("a")]);
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let waiting_tx = Mutex::new(Some(waiting_tx));
        let writer_tracker = Arc::clone(&tracker);
        let writer = tokio::task::spawn_blocking(move || {
            acquire_write_guard(
                &writer_tracker,
                "logs",
                Some(ActiveShards::Count(2)),
                Duration::from_secs(60),
                move |_| {
                    if calls.fetch_add(1, std::sync::atomic::Ordering::AcqRel) == 1
                        && let Some(tx) =
                            waiting_tx.lock().unwrap_or_else(|p| p.into_inner()).take()
                    {
                        let _ = tx.send(());
                    }
                    2
                },
            )
        });
        waiting_rx.recv().expect("writer entered wait");
        let deposed = IndexAllocation {
            primary_term: 2,
            primary: Some(node("b")),
            in_sync: vec![node("b")],
            ..IndexAllocation::default()
        };
        tracker.apply_state(&deposed, 2);
        let err = writer.await.expect("join").expect_err("must fail deposed");
        assert!(matches!(
            err,
            QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn collect_reports_aborts_immediately_when_term_changes() {
        let tracker = active_tracker(1, vec![node("a"), node("b")]);
        let mut changes = tracker.subscribe();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let mut set = JoinSet::new();
        set.spawn(async move {
            let _ = started_tx.send(());
            std::future::pending::<CopyReport>().await
        });
        started_rx.await.expect("copy task started");

        let waiter_tracker = Arc::clone(&tracker);
        let waiter = tokio::spawn(async move {
            collect_reports(&waiter_tracker, 1, "logs", &mut changes, &mut set).await
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished(), "must wait while term 1 stays active");

        let promoting = IndexAllocation {
            primary_term: 2,
            primary: Some(node("a")),
            in_sync: vec![node("a"), node("b")],
            ..IndexAllocation::default()
        };
        tracker.apply_state(&promoting, 2);
        let err = waiter.await.expect("join").expect_err("must abort");
        assert!(
            matches!(err, QuorixError::ServiceUnavailable { ref reason } if reason.contains("outcome is unknown")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn wait_for_term_or_aborts_immediately_when_suspended() {
        let tracker = active_tracker(1, vec![node("a"), node("b")]);
        let mut changes = tracker.subscribe();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let waiter_tracker = Arc::clone(&tracker);
        let waiter = tokio::spawn(async move {
            wait_for_term_or(&waiter_tracker, 1, "logs", &mut changes, async move {
                let _ = started_tx.send(());
                std::future::pending::<QuorixResult<u64>>().await
            })
            .await
        });
        started_rx.await.expect("work started");
        tracker.suspend();
        let err = waiter.await.expect("join").expect_err("must abort");
        assert!(
            matches!(err, QuorixError::ServiceUnavailable { ref reason } if reason.contains("outcome is unknown")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn join_error_entry_reports_unconfirmed_for_panicked_shard_task() {
        let key = ShardKey::new(IndexUuid::from_bytes([21u8; 16]), 2);
        let mut set = JoinSet::new();
        let mut in_flight = HashMap::new();
        let abort = set.spawn(async move {
            panic!("simulated replication task panic");
        });
        in_flight.insert(abort.id(), (key, "logs".to_owned()));
        let joined = set.join_next().await.expect("task joined");
        let err = joined.expect_err("task must report join error");
        let (got_key, res) = join_error_entry(&mut in_flight, err).expect("entry returned");
        assert_eq!(got_key, key);
        assert!(matches!(
            res,
            Err(QuorixError::ServiceUnavailable { ref reason })
                if reason.contains("replication task failed")
        ));
    }
}
