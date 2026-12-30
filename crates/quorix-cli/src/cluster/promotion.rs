//! Promotion of a node to primary.
//!
//! When the applied state names this node primary for a term above the one it serves (a
//! failover, a planned hand-over, or a restart of the primary: the tracker is gone), the primary
//! does not write before the promotion ended:
//!
//! 1. `set_primary_term(term)` takes the operation permit alone, so a batch of the old primary
//!    that passed its term check is applied before it returns and every later one is refused.
//! 2. Every other in-sync copy is asked for its checkpoints (the question also raises the term of
//!    the copy, so it refuses the old primary from now on) and for its operations above the
//!    highest global checkpoint any copy knows. What is missing here is applied page by page. A
//!    copy that does not answer, or no longer keeps what is asked, is failed with `CopyFailed`.
//! 3. `fill_gaps` closes the holes below the highest sequence number (also after the restart of
//!    a primary without other copies: its own holes would hold the checkpoints back), then every
//!    copy gets what it lacks, and the answers are awaited.
//! 4. The tracker is activated from the state that was read after the failures were committed.
//!
//! Writes that arrive meanwhile wait in `begin_write`. A planned hand-over ends the old primary
//! when it applies the state: its tracker becomes `Idle`, and a write of it that ran but was not
//! confirmed gets an error that says so.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{
    ClusterStateDelta, IndexAllocation, MetadataStore, NodeId, QuorixError, QuorixResult,
    ReplicationFault, ShardKey,
};
use quorix_http::{ReplicatedOp, SingleNodeEngine};
use tokio::runtime::Handle;
use tokio::task::{AbortHandle, JoinError, JoinSet};
use tokio::time::Instant;

use super::apply_frames::{ApplyHead, send_frames, split_frames};
use super::core::ClusterCore;
use super::engine_port::ShardEngineOps;
use super::recovery_source::wait_for_no_writes;
use super::repl_calls::{CopyCallError, call_checkpoints, call_ops};
use super::repl_wire::{
    CheckpointsReply, CheckpointsRequest, OpsRequest, index_ref_for_placement, ops_from_wire,
};
use super::replicator::{ReplicationSettings, Replicator};
use super::resync::{next_page, promoted_checkpoint, start_checkpoint};
use super::tracker::{Phase, ShardTracker, StateEffect, TrackerRefusal, Trackers};

/// Most bytes of operations that one `replica.ops` answer carries during a promotion.
const OPS_PAGE_BYTES: u64 = 16 * 1024 * 1024;
/// First pause before a failed promotion is tried again, and the longest one.
const RETRY_FIRST: Duration = Duration::from_millis(100);
const RETRY_LONGEST: Duration = Duration::from_secs(5);
/// Longest pause when a node holds no local copy of the shard it was asked to promote.
const NO_COPY_RETRY_LONGEST: Duration = Duration::from_secs(30);
/// Longest pause between two looks at the state while the tracker waits for a newer one.
const STATE_SLICE: Duration = Duration::from_millis(250);
/// How often the activation reads the state again when a newer state arrived meanwhile.
const ACTIVATE_TRIES: usize = 40;

/// What a promotion did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotionOutcome {
    /// Term the node serves now.
    pub term: u64,
    /// Copies that were failed because they did not answer or could not catch up.
    pub failed_copies: Vec<NodeId>,
    /// Operations that were sent to copies that lacked them.
    pub operations_resent: usize,
    /// Global checkpoint after the promotion.
    pub global_checkpoint: i64,
}

/// Why reading the operations of a copy stopped.
enum Pull {
    /// The copy failed: it is failed in the state and the promotion goes on.
    Copy(QuorixError),
    /// This node cannot go on (it was overtaken, or its own engine failed): the attempt ends.
    Local(QuorixError),
}

/// What sending the missing operations to one copy came to.
enum Sent {
    Reached(i64),
    HigherTerm,
    Failed(QuorixError),
}

/// A copy that stays in sync, with the local checkpoint it reported last.
#[derive(Debug, Clone)]
struct Survivor {
    node: NodeId,
    local: i64,
}

/// Runs the promotions of this node.
pub struct Promoter {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
    pub replicator: Arc<Replicator>,
    pub runtime: Handle,
    pub settings: ReplicationSettings,
    /// The promotion that runs for a shard unit: its term and the way to stop it.
    running: Mutex<HashMap<ShardKey, (u64, AbortHandle)>>,
    /// Term-raise proposals that heal stuck indices whose commit term exceeds cluster state.
    raising: Mutex<HashMap<ShardKey, (u64, AbortHandle)>>,
}

impl Promoter {
    /// Creates the promoter.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        replicator: Arc<Replicator>,
        runtime: Handle,
        settings: ReplicationSettings,
    ) -> Arc<Self> {
        let trackers = Arc::clone(replicator.trackers());
        Arc::new(Self {
            core,
            engine,
            trackers,
            replicator,
            runtime,
            settings,
            running: Mutex::new(HashMap::new()),
            raising: Mutex::new(HashMap::new()),
        })
    }

    /// Reacts to what a new state meant for each tracker: starts a promotion task for every
    /// [`StateEffect::NeedsPromotion`] (a task for a shard runs once at a time; a newer term
    /// replaces it), and ends the writes of a shard with [`StateEffect::Deposed`]. Called by
    /// the follower of the cluster state after the engine applied the state.
    pub fn on_effects(self: &Arc<Self>, effects: Vec<(Arc<ShardTracker>, StateEffect)>) {
        for (tracker, effect) in effects {
            match effect {
                StateEffect::NeedsPromotion { term } => self.start(&tracker, term),
                StateEffect::Deposed => self.stop(&tracker.key()),
                StateEffect::Updated { global_checkpoint } => {
                    if let Some(global) = global_checkpoint {
                        let _ = self
                            .engine
                            .shard_set_global_checkpoint(tracker.key(), global);
                    }
                    if self.core.state().placement_version
                        >= quorix_common::PRIMARY_TERM_PLACEMENT_VERSION
                        && let Ok(own) = self.engine.shard_checkpoints(tracker.key())
                        && own.primary_term > tracker.term()
                    {
                        self.start_term_raise(&tracker, own.primary_term);
                    }
                    self.replicator.spawn_stale_failures(&tracker);
                    self.replicator.spawn_checkpoint_sync(&tracker);
                    self.replicator.spawn_move_finish(&tracker);
                }
                StateEffect::Unchanged => {}
            }
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<ShardKey, (u64, AbortHandle)>> {
        self.running.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn start(self: &Arc<Self>, tracker: &Arc<ShardTracker>, term: u64) {
        let key = tracker.key();
        let mut running = self.lock();
        if let Some((running_term, handle)) = running.get(&key) {
            if *running_term >= term && !handle.is_finished() {
                return;
            }
            handle.abort();
        }
        let this = Arc::clone(self);
        let tracker = Arc::clone(tracker);
        let task = self.runtime.spawn(async move {
            this.run(&tracker, term).await;
        });
        running.insert(key, (term, task.abort_handle()));
    }

    fn stop(&self, key: &ShardKey) {
        if let Some((_, handle)) = self.lock().remove(key) {
            handle.abort();
        }
        if let Some((_, handle)) = self
            .raising
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(key)
        {
            handle.abort();
        }
    }

    fn start_term_raise(self: &Arc<Self>, tracker: &Arc<ShardTracker>, target_term: u64) {
        let key = tracker.key();
        let mut raising = self.raising.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((running_term, handle)) = raising.get(&key) {
            if *running_term >= target_term && !handle.is_finished() {
                return;
            }
            handle.abort();
        }
        let this = Arc::clone(self);
        let tracker = Arc::clone(tracker);
        let task = self.runtime.spawn(async move {
            let mut pause = RETRY_FIRST;
            while tracker.phase() == Phase::Active
                && tracker.term() < target_term
                && !this.core.is_shutting_down()
                && this.core.state().placement_version
                    >= quorix_common::PRIMARY_TERM_PLACEMENT_VERSION
            {
                match this.propose_term_raise(key, target_term).await {
                    Ok(()) => break,
                    Err(err) => {
                        this.core.logger.warn(
                            "promotion",
                            "raise_term_failed",
                            &[
                                ("index", tracker.name()),
                                ("shard", &key.shard.to_string()),
                                ("target_term", &target_term.to_string()),
                                ("error", &err.to_string()),
                            ],
                        );
                        tokio::time::sleep(pause).await;
                        pause = (pause * 2).min(RETRY_LONGEST);
                    }
                }
            }
            let mut raising = this.raising.lock().unwrap_or_else(|p| p.into_inner());
            if raising.get(&key).is_some_and(|(t, _)| *t == target_term) {
                raising.remove(&key);
            }
        });
        raising.insert(key, (target_term, task.abort_handle()));
    }

    async fn propose_term_raise(&self, key: ShardKey, target_term: u64) -> QuorixResult<()> {
        let delta = ClusterStateDelta::RaisePrimaryTerm {
            index_uuid: key.uuid,
            shard: key.shard,
            node_id: self.core.node_id.clone(),
            primary_term: target_term,
        };
        self.core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, self.settings.copy_call_timeout)
            .await
            .map(|_| ())
    }

    fn forget(&self, key: &ShardKey, term: u64) {
        let mut running = self.lock();
        if running.get(key).is_some_and(|(t, _)| *t == term) {
            running.remove(key);
        }
    }

    /// Promotes until it worked or the state wants something else.
    async fn run(&self, tracker: &Arc<ShardTracker>, term: u64) {
        let mut pause = RETRY_FIRST;
        let mut no_copy_pause: Option<Duration> = None;
        let mut logged_no_copy = false;
        while self.still_wanted(tracker, term) {
            // Before the cluster knows this process the term is the one of the former life; the
            // join raises it and starts this again.
            if !self.joined() {
                tokio::time::sleep(pause).await;
                pause = (pause * 2).min(RETRY_LONGEST);
                continue;
            }
            match self.promote(tracker, term).await {
                Ok(outcome) => {
                    self.core.logger.info(
                        "promotion",
                        "promoted",
                        &[
                            ("index", tracker.name()),
                            ("term", &outcome.term.to_string()),
                            ("failed_copies", &outcome.failed_copies.len().to_string()),
                            ("operations_resent", &outcome.operations_resent.to_string()),
                            ("global_checkpoint", &outcome.global_checkpoint.to_string()),
                        ],
                    );
                    break;
                }
                Err(err) => {
                    let is_no_copy = matches!(err, QuorixError::NoLocalCopy { .. });
                    if !is_no_copy || !logged_no_copy {
                        self.core.logger.warn(
                            "promotion",
                            "attempt_failed",
                            &[
                                ("index", tracker.name()),
                                ("term", &term.to_string()),
                                ("error", &err.to_string()),
                            ],
                        );
                        if is_no_copy {
                            logged_no_copy = true;
                        }
                    }
                    let sleep_for = if is_no_copy {
                        pause = RETRY_FIRST;
                        let current = no_copy_pause.unwrap_or(RETRY_FIRST);
                        no_copy_pause = Some((current * 2).min(NO_COPY_RETRY_LONGEST));
                        current
                    } else {
                        no_copy_pause = None;
                        logged_no_copy = false;
                        let current = pause;
                        pause = (pause * 2).min(RETRY_LONGEST);
                        current
                    };
                    tokio::time::sleep(sleep_for).await;
                }
            }
        }
        self.forget(&tracker.key(), term);
    }

    fn joined(&self) -> bool {
        let state = self.core.state();
        state.placement_version == 0
            || state
                .node(&self.core.node_id)
                .is_some_and(|node| node.process_id == self.core.describe().process_id)
    }

    fn still_wanted(&self, tracker: &ShardTracker, term: u64) -> bool {
        tracker.phase() == Phase::Promoting
            && tracker.wanted_term() == term
            && !self.core.is_shutting_down()
            && self
                .core
                .state()
                .index_by_uuid(&tracker.uuid())
                .is_some_and(|meta| meta.unit_allocation(tracker.shard()).is_some())
    }

    /// Runs the promotion of `tracker` for `term` and activates the tracker at its end.
    pub async fn promote(
        &self,
        tracker: &Arc<ShardTracker>,
        term: u64,
    ) -> QuorixResult<PromotionOutcome> {
        let key = tracker.key();
        let (alloc, version) = self.allocation(key, term)?;
        // Wait until this node finishes converting its local shard files before touching unit > 0.
        if alloc.converting.contains(&self.core.node_id) {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "cannot promote [{}][{}] while this node is converting its shard files",
                    tracker.name(),
                    key.shard
                ),
            });
        }
        // Drain writes admitted under the previous term before raising the shard term, closing
        // gaps, or resending operations; otherwise a lingering write can land in the local WAL
        // after `resend` reads `retained` and fail replication with `active_targets() == None`,
        // leaving a permanent sequence-number hole on the replicas.
        let drain_deadline = Instant::now() + self.settings.copy_call_timeout;
        if !wait_for_no_writes(tracker, drain_deadline).await {
            return Err(QuorixError::Timeout {
                reason: format!(
                    "in-flight writes on [{}][{}] did not drain before promotion to term [{term}]",
                    tracker.name(),
                    key.shard
                ),
            });
        }
        // A copy restored by an older version can carry a commit term above cluster state.
        // Raise cluster state first so primary writes and replicas agree on the term.
        if let Ok(own) = self
            .with_engine(move |engine| engine.shard_checkpoints(key))
            .await
            && own.primary_term > term
            && self.core.state().placement_version >= quorix_common::PRIMARY_TERM_PLACEMENT_VERSION
        {
            self.core.logger.info(
                "promotion",
                "raising_primary_term",
                &[
                    ("index", tracker.name()),
                    ("shard", &key.shard.to_string()),
                    ("state_term", &term.to_string()),
                    ("copy_term", &own.primary_term.to_string()),
                ],
            );
            self.propose_term_raise(key, own.primary_term).await?;
            return Err(superseded(tracker.name()));
        }
        self.with_engine(move |engine| engine.shard_set_primary_term(key, term))
            .await?;
        let mut failed: Vec<(NodeId, QuorixError)> = Vec::new();

        // 2. Own durable checkpoints first; if our own persisted global checkpoint already exceeds
        // our local checkpoint, commit that lower bound into `history_floor` before anything else.
        let (own, own_history) = self
            .with_engine(move |engine| {
                let cp = engine.shard_checkpoints(key)?;
                let history = engine.shard_history_id(key);
                Ok((cp, history))
            })
            .await?;
        let mut floor = alloc.history_floor.unwrap_or(-1);
        if own.global > own.local && own.global > floor {
            self.raise_floor(key, tracker.name(), term, own.global, &self.core.node_id)
                .await?;
            floor = own.global;
        }
        // Ask every in-sync copy; when a `history_floor` is committed, also ask the holder and
        // any other present wanted/recovering copy so a returning node that is no longer in
        // `in_sync` can still supply the missing confirmed operations.
        let mut others: Vec<NodeId> = alloc
            .in_sync
            .iter()
            .filter(|node| **node != self.core.node_id && !alloc.converting.contains(node))
            .cloned()
            .collect();
        if floor >= 0 {
            let state = self.core.state();
            let extra = alloc
                .history_floor_holder
                .iter()
                .chain(alloc.wanted.iter())
                .chain(alloc.recovering.iter());
            for node in extra {
                if *node != self.core.node_id
                    && !alloc.converting.contains(node)
                    && !others.contains(node)
                    && state.nodes.get(node).is_some_and(|n| n.present)
                {
                    others.push(node.clone());
                }
            }
        }
        let (mut survivors, unreachable) = self
            .ask_checkpoints(tracker, &others, term, version)
            .await?;
        // First action upon hearing a global checkpoint above our local checkpoint: commit
        // `RaiseHistoryFloor` (idempotent max) BEFORE pulling, failing, filling gaps, or
        // activating. Window: if this node crashes after receiving the reply and before
        // `RaiseHistoryFloor` commits, that is equivalent to never having heard it.
        if let Some((holder, reply)) = survivors
            .iter()
            .filter(|(_, r)| r.global_checkpoint > own.local && r.global_checkpoint > floor)
            .max_by_key(|(_, r)| r.global_checkpoint)
        {
            self.raise_floor(key, tracker.name(), term, reply.global_checkpoint, holder)
                .await?;
            floor = reply.global_checkpoint;
        }
        // Returning non-`in_sync` copies may serve as pull sources, never as `CopyFailed` /
        // `resend` targets. Never fail `history_floor_holder` on timeout while our own local
        // checkpoint is still below `floor`.
        let in_sync_set: std::collections::BTreeSet<&NodeId> = alloc.in_sync.iter().collect();
        for (node, err) in unreachable {
            let protect_holder = floor >= 0
                && own.local < floor
                && alloc.history_floor_holder.as_ref() == Some(&node);
            if in_sync_set.contains(&node) && !protect_holder {
                failed.push((node, err));
            }
        }
        // Visit the most ahead copies first so we pull confirmed operations from the strongest
        // survivor and name it as the explicit successor if we must step aside.
        survivors.sort_by(|(_, a), (_, b)| {
            (b.global_checkpoint, b.local_checkpoint, b.max_seq_no).cmp(&(
                a.global_checkpoint,
                a.local_checkpoint,
                a.max_seq_no,
            ))
        });
        let known: Vec<i64> = survivors
            .iter()
            .filter(|(node, _)| in_sync_set.contains(node))
            .map(|(_, reply)| reply.global_checkpoint)
            .collect();
        let started_from = start_checkpoint(own.global, &known);
        // Track the highest sequence number seen by any in-sync copy that answered so promotion
        // fills the entire range through it with no-ops before accepting new writes.
        let highest_peer_max = survivors
            .iter()
            .filter(|(node, _)| in_sync_set.contains(node))
            .map(|(_, reply)| reply.max_seq_no)
            .max();

        // Pull from our OWN local checkpoint (not the highest global checkpoint): if our WAL lost
        // operations that a peer still has and even counted in its global checkpoint, starting at
        // `started_from` would leave those numbers missing locally and let new writes reuse them.
        let mut broken: Vec<NodeId> = Vec::new();
        for (node, reply) in &survivors {
            // Copies restored by 1.1.0/1.1.1 start with an empty WAL and `global_checkpoint == -1`
            // while already sharing the exact same contiguous history and sequence range; skip
            // pulling below `max_seq_no` so `forget_through(max)` does not drop them.
            if same_untracked_files(&own, own_history, reply) {
                continue;
            }
            match self.pull_operations(node, tracker, term, own.local).await {
                Ok(()) => {}
                Err(Pull::Local(err)) => return Err(err),
                Err(Pull::Copy(err)) => {
                    if reply.global_checkpoint > own.local {
                        let ops_evicted = matches!(
                            err,
                            QuorixError::Replication {
                                fault: ReplicationFault::OpsNotRetained,
                                ..
                            }
                        );
                        // Step aside ONLY to an in-sync copy that proved `local >= floor` in THIS
                        // attempt; otherwise retry without failing a copy whose global exceeds ours.
                        if ops_evicted
                            && in_sync_set.contains(node)
                            && !alloc.converting.contains(node)
                            && reply.local_checkpoint >= floor
                        {
                            return self
                                .step_aside(key, tracker.name(), node, term, &own, reply)
                                .await;
                        }
                        if in_sync_set.contains(node) {
                            self.core.logger.warn(
                                "promotion",
                                "ahead_copy_pull_failed",
                                &[
                                    ("index", tracker.name()),
                                    ("shard", &key.shard.to_string()),
                                    ("peer", node.as_str()),
                                    ("term", &term.to_string()),
                                    ("own_local", &own.local.to_string()),
                                    ("floor", &floor.to_string()),
                                    ("error", &err.to_string()),
                                ],
                            );
                            return Err(err);
                        }
                        continue;
                    }
                    // Non-`in_sync` returning copies are pull sources only; never fail them here.
                    if in_sync_set.contains(node) {
                        failed.push((node.clone(), err));
                        broken.push(node.clone());
                    }
                }
            }
        }
        survivors.retain(|(node, _)| in_sync_set.contains(node) && !broken.contains(node));

        // 3. Commit failures from `ask_checkpoints` and `pull_operations` before closing local
        // gaps: otherwise a crash after writing a gap-filling no-op (term N) leaves a copy holding
        // a real operation at that seq (term < N) in `in_sync`, and the next promotion skips
        // pulling the older op while `resend` sends nothing above the peer's hole-free local
        // checkpoint.
        if self.core.is_shutting_down() {
            return Err(shutting_down(tracker.name()));
        }
        let mut failed_nodes = self.commit_failures(key, term, &failed).await?;

        // Re-check term before filling gaps, resending, and activating so an overtaken promotion
        // never mutates state or publishes checkpoints under a newer term.
        self.allocation(key, term)?;
        // Close every hole up through the highest `max_seq_no` reported by any answering copy
        // using WAL-persisted no-ops so `local_checkpoint` advances across the full range.
        let fill_to = highest_peer_max.unwrap_or(-1);
        self.with_engine(move |engine| engine.shard_fill_gaps_through(key, term, fill_to))
            .await?;
        self.allocation(key, term)?;
        let (latest_alloc, _) = self.allocation(key, term)?;
        let effective_floor = latest_alloc.history_floor.unwrap_or(-1).max(floor);
        let mine = self
            .with_engine(move |engine| engine.shard_checkpoints(key))
            .await?;
        // The single promotion invariant: a primary may NEVER activate while its own contiguous
        // local checkpoint is below the committed `history_floor`.
        if effective_floor >= 0 && mine.local < effective_floor {
            let holder = latest_alloc
                .history_floor_holder
                .as_ref()
                .map_or("unknown", NodeId::as_str);
            self.core.logger.error(
                "promotion",
                "below_history_floor",
                &[
                    ("index", tracker.name()),
                    ("shard", &key.shard.to_string()),
                    ("term", &term.to_string()),
                    ("own_local", &mine.local.to_string()),
                    ("history_floor", &effective_floor.to_string()),
                    ("holder", holder),
                ],
            );
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "cannot activate [{}][{}]: own local checkpoint [{}] is below history_floor [{effective_floor}] (holder [{holder}])",
                    tracker.name(),
                    key.shard,
                    mine.local
                ),
            });
        }
        let resend_global = started_from.min(mine.local);
        let (reached, resent, lagging) = self
            .resend(tracker, &survivors, term, version, resend_global)
            .await?;

        // 4. Commit any resend failures before the copy list is read for the activation.
        // Recoveries that began before are refused from now on: this node may have forgotten that
        // it proposed their `CopyStarted` (a restart in the same term).
        if self.core.is_shutting_down() {
            return Err(shutting_down(tracker.name()));
        }
        self.allocation(key, term)?;
        self.renew_recoveries(tracker, term).await?;
        if !lagging.is_empty() {
            failed_nodes.extend(self.commit_failures(key, term, &lagging).await?);
        }
        if self.core.is_shutting_down() {
            return Err(shutting_down(tracker.name()));
        }
        self.allocation(key, term)?;
        let copy_locals: Vec<i64> = reached.iter().map(|copy| copy.local).collect();
        let global = promoted_checkpoint(started_from, mine.local, &copy_locals);
        self.activate(tracker, term, &failed_nodes, mine.local, global, &reached)
            .await?;
        self.replicator.raise_engine_global(tracker).await;
        self.replicator.spawn_checkpoint_sync(tracker);
        self.replicator.spawn_move_finish(tracker);
        Ok(PromotionOutcome {
            term,
            failed_copies: failed_nodes,
            operations_resent: resent,
            global_checkpoint: tracker.global_checkpoint(),
        })
    }

    /// The allocation of the shard unit in the applied state, when it still names this node
    /// primary for `term`.
    fn allocation(&self, key: ShardKey, term: u64) -> QuorixResult<(IndexAllocation, u64)> {
        let state = self.core.state();
        let meta = state
            .index_by_uuid(&key.uuid)
            .ok_or_else(|| QuorixError::IndexNotFound {
                index: key.uuid.to_string(),
                index_uuid: Some(key.uuid.to_string()),
            })?;
        let alloc =
            meta.unit_allocation(key.shard)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!(
                        "shard [{}] does not exist in index [{}]",
                        key.shard, meta.name
                    ),
                })?;
        if alloc.primary.as_ref() != Some(&self.core.node_id) || alloc.primary_term != term {
            return Err(superseded(&meta.name));
        }
        Ok((alloc.clone(), state.state_version))
    }

    /// Runs `work` with the engine on a blocking thread.
    async fn with_engine<T: Send + 'static>(
        &self,
        work: impl FnOnce(&SingleNodeEngine) -> QuorixResult<T> + Send + 'static,
    ) -> QuorixResult<T> {
        let engine = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || work(&engine))
            .await
            .map_err(join_error)?
    }

    /// Asks every copy for its checkpoints. Returns the copies that answered and, with the
    /// reason, those that did not. A copy that knows a higher term ends the promotion.
    async fn ask_checkpoints(
        &self,
        tracker: &ShardTracker,
        nodes: &[NodeId],
        term: u64,
        version: u64,
    ) -> QuorixResult<(Vec<(NodeId, CheckpointsReply)>, Vec<(NodeId, QuorixError)>)> {
        let index = index_ref_for_placement(
            tracker.key(),
            tracker.name(),
            self.core.state().placement_version,
        )?;
        let request = Arc::new(CheckpointsRequest {
            index: Some(index),
            primary_term: term,
            state_version: version,
            sender: self.core.node_id.to_string(),
        });
        let mut set = JoinSet::new();
        for node in nodes {
            let network = Arc::clone(&self.core.network);
            let (node, request) = (node.clone(), Arc::clone(&request));
            let timeout = self.settings.copy_call_timeout;
            set.spawn_on(
                async move {
                    let result = call_checkpoints(&network, &node, &request, timeout).await;
                    (node, result)
                },
                &self.runtime,
            );
        }
        let mut answered = Vec::new();
        let mut failed = Vec::new();
        while let Some(joined) = set.join_next().await {
            let (node, result) = joined.map_err(join_error)?;
            match result {
                Ok(reply) => answered.push((node, reply)),
                Err(err) if err.is_higher_term() => return Err(superseded(tracker.name())),
                Err(err) => failed.push((node, err.into_error())),
            }
        }
        Ok((answered, failed))
    }

    /// Reads the operations that `node` holds above `above` and applies them here.
    async fn pull_operations(
        &self,
        node: &NodeId,
        tracker: &ShardTracker,
        term: u64,
        above: i64,
    ) -> Result<(), Pull> {
        let mut cursor = above;
        let index = index_ref_for_placement(
            tracker.key(),
            tracker.name(),
            self.core.state().placement_version,
        )
        .map_err(Pull::Local)?;
        loop {
            let request = OpsRequest {
                index: Some(index.clone()),
                primary_term: term,
                above_seq_no: cursor,
                max_bytes: OPS_PAGE_BYTES,
            };
            let reply = call_ops(
                &self.core.network,
                node,
                &request,
                self.settings.copy_call_timeout,
            )
            .await
            .map_err(|err| {
                if err.is_higher_term() {
                    Pull::Local(superseded(tracker.name()))
                } else {
                    Pull::Copy(copy_error(&err))
                }
            })?;
            let ops = ops_from_wire(reply.ops)
                .map_err(|err| Pull::Copy(QuorixError::IllegalState { reason: err.reason }))?;
            let next = next_page(cursor, &ops, reply.more).map_err(Pull::Copy)?;
            if !ops.is_empty() {
                self.allocation(tracker.key(), term).map_err(Pull::Local)?;
                self.apply_here(tracker.key(), term, ops)
                    .await
                    .map_err(Pull::Local)?;
            }
            match next {
                Some(next) => cursor = next,
                None => return Ok(()),
            }
        }
    }

    /// Applies operations of another copy here. A field that the mapping lacks waits for the
    /// next state, up to the time of a call to a copy.
    async fn apply_here(
        &self,
        key: ShardKey,
        term: u64,
        ops: Vec<ReplicatedOp>,
    ) -> QuorixResult<()> {
        let mut versions = self.core.raft.subscribe();
        let deadline = Instant::now() + self.settings.copy_call_timeout;
        loop {
            let (engine, batch) = (Arc::clone(&self.engine), ops.clone());
            let applied = tokio::task::spawn_blocking(move || {
                engine.shard_apply_replicated_ops(key, term, batch, false, true)
            })
            .await
            .map_err(join_error)?;
            match applied {
                Ok(_) => return Ok(()),
                Err(QuorixError::Replication {
                    fault: ReplicationFault::MappingMissing,
                    ..
                }) if Instant::now() < deadline => {
                    let _ = tokio::time::timeout_at(deadline, versions.changed()).await;
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Sends every copy the operations above its local checkpoint. Returns the copies that
    /// confirmed with their checkpoints, the number of operations sent, and the copies that
    /// failed with the reason.
    async fn resend(
        &self,
        tracker: &ShardTracker,
        copies: &[(NodeId, CheckpointsReply)],
        term: u64,
        version: u64,
        started_from: i64,
    ) -> QuorixResult<(Vec<Survivor>, usize, Vec<(NodeId, QuorixError)>)> {
        let key = tracker.key();
        let mut failed = Vec::new();
        let mut reached = Vec::new();
        let mut set = JoinSet::new();
        let mut resent = 0usize;
        let head = Arc::new(ApplyHead {
            index: index_ref_for_placement(
                key,
                tracker.name(),
                self.core.state().placement_version,
            )?,
            primary_term: term,
            state_version: version,
            global_checkpoint: started_from,
            refresh: false,
            sender: self.core.node_id.to_string(),
            resync: true,
        });
        for (node, reply) in copies {
            let local = reply.local_checkpoint;
            let ops = self
                .with_engine(move |engine| engine.shard_ops_above(key, local))
                .await;
            let ops = match ops {
                Ok(ops) => ops,
                // The copy needs more than is kept: it recovers from files.
                Err(err) => {
                    failed.push((node.clone(), err));
                    continue;
                }
            };
            if ops.is_empty() {
                reached.push(Survivor {
                    node: node.clone(),
                    local,
                });
                continue;
            }
            resent += ops.len();
            let frames = Arc::new(split_frames(&ops, self.settings.max_apply_bytes));
            let network = Arc::clone(&self.core.network);
            let (node, head) = (node.clone(), Arc::clone(&head));
            let timeout = self.settings.copy_call_timeout;
            set.spawn_on(
                async move {
                    let sent = match send_frames(&network, &node, &head, &frames, timeout).await {
                        Ok(reply) if reply.buffered => {
                            Sent::Failed(QuorixError::ServiceUnavailable {
                                reason: "the copy is still being recovered".to_owned(),
                            })
                        }
                        Ok(reply) => Sent::Reached(reply.local_checkpoint),
                        Err(err) if err.is_higher_term() => Sent::HigherTerm,
                        Err(err) => Sent::Failed(copy_error(&err)),
                    };
                    (node, sent)
                },
                &self.runtime,
            );
        }
        while let Some(joined) = set.join_next().await {
            let (node, sent) = joined.map_err(join_error)?;
            match sent {
                Sent::Reached(local) => reached.push(Survivor { node, local }),
                Sent::HigherTerm => return Err(superseded(tracker.name())),
                Sent::Failed(err) => failed.push((node, err)),
            }
        }
        Ok((reached, resent, failed))
    }

    /// Lists the recovering copies of the shard anew and waits until this node sees it.
    async fn renew_recoveries(&self, tracker: &ShardTracker, term: u64) -> QuorixResult<()> {
        let key = tracker.key();
        // Also when this state lists no recovering copy: it may lag behind, and the answer
        // brings it at least up to the change.
        if self.core.state().placement_version == 0 {
            return Ok(());
        }
        let delta = ClusterStateDelta::RenewRecoveries {
            index_uuid: key.uuid,
            shard: key.shard,
            primary_term: term,
        };
        let outcome = self
            .core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, self.settings.write_timeout)
            .await?;
        self.core
            .raft
            .wait_for_state_version(outcome.state_version, self.settings.write_timeout)
            .await?;
        tracker.forget_joining();
        Ok(())
    }

    /// Commits `RaiseHistoryFloor` before pulling, failing, filling gaps, or activating.
    /// Below `LATEST_PLACEMENT_VERSION` (6), refuses to proceed without failing the ahead copy.
    async fn raise_floor(
        &self,
        key: ShardKey,
        index: &str,
        term: u64,
        floor: i64,
        holder: &NodeId,
    ) -> QuorixResult<()> {
        let state = self.core.state();
        if state.placement_version < quorix_common::LATEST_PLACEMENT_VERSION {
            self.core.logger.warn(
                "promotion",
                "history_floor_blocked_by_placement_version",
                &[
                    ("index", index),
                    ("shard", &key.shard.to_string()),
                    ("term", &term.to_string()),
                    ("floor", &floor.to_string()),
                    ("holder", holder.as_str()),
                    ("placement_version", &state.placement_version.to_string()),
                ],
            );
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "cannot record history_floor [{floor}] on [{index}][{}] below placement version [{}]; retrying",
                    key.shard,
                    quorix_common::LATEST_PLACEMENT_VERSION
                ),
            });
        }
        let deadline = Instant::now() + self.settings.write_timeout;
        let version = self
            .replicator
            .commit_history_floor_at(key, term, floor, holder, deadline)
            .await?;
        if version > 0 {
            self.core
                .raft
                .wait_for_state_version(version, self.settings.write_timeout)
                .await?;
        }
        Ok(())
    }

    /// Steps aside in favor of an explicit in-sync `successor` when the cluster runs at least
    /// `STEP_ASIDE_PLACEMENT_VERSION`; below that version, refuses to drop the ahead copy and
    /// retries promotion without a primary.
    async fn step_aside(
        &self,
        key: ShardKey,
        index: &str,
        successor: &NodeId,
        term: u64,
        own: &quorix_http::Checkpoints,
        reply: &CheckpointsReply,
    ) -> QuorixResult<PromotionOutcome> {
        let state = self.core.state();
        let placement_version = state.placement_version;
        if placement_version < quorix_common::STEP_ASIDE_PLACEMENT_VERSION {
            let all_ready = state
                .nodes
                .values()
                .all(|n| n.placement_version >= quorix_common::STEP_ASIDE_PLACEMENT_VERSION);
            if !all_ready {
                self.core.logger.warn(
                    "promotion",
                    "promotion_step_aside_blocked_by_placement_version",
                    &[
                        ("index", index),
                        ("shard", &key.shard.to_string()),
                        ("successor", successor.as_str()),
                        ("term", &term.to_string()),
                        ("placement_version", &placement_version.to_string()),
                        (
                            "required_version",
                            &quorix_common::STEP_ASIDE_PLACEMENT_VERSION.to_string(),
                        ),
                    ],
                );
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "cannot step aside on [{index}][{}] for [{successor}] below placement version [{}]; retrying",
                        key.shard,
                        quorix_common::STEP_ASIDE_PLACEMENT_VERSION
                    ),
                });
            }
            let raise = ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::STEP_ASIDE_PLACEMENT_VERSION,
                nodes: state.nodes.keys().cloned().collect(),
            };
            let outcome = self
                .core
                .raft
                .apply_delta_at_leader(raise, &self.core.forwarder, self.settings.write_timeout)
                .await?;
            self.core
                .raft
                .wait_for_state_version(outcome.state_version, self.settings.write_timeout)
                .await?;
        }
        self.core.logger.warn(
            "promotion",
            "promotion_step_aside",
            &[
                ("index", index),
                ("shard", &key.shard.to_string()),
                ("successor", successor.as_str()),
                ("term", &term.to_string()),
                ("own_local", &own.local.to_string()),
                ("peer_local", &reply.local_checkpoint.to_string()),
                ("peer_global", &reply.global_checkpoint.to_string()),
                ("peer_max", &reply.max_seq_no.to_string()),
            ],
        );
        let deadline = Instant::now() + self.settings.write_timeout;
        let version = self
            .replicator
            .commit_step_aside_at(key, &self.core.node_id, successor, term, deadline)
            .await?;
        if version > 0 {
            self.core
                .raft
                .wait_for_state_version(version, self.settings.write_timeout)
                .await?;
        }
        Err(superseded(index))
    }

    /// Commits `CopyFailed` for every copy of `failed` and waits until this node sees the
    /// result. Returns the nodes.
    async fn commit_failures(
        &self,
        key: ShardKey,
        term: u64,
        failed: &[(NodeId, QuorixError)],
    ) -> QuorixResult<Vec<NodeId>> {
        let deadline = Instant::now() + self.settings.write_timeout;
        let mut nodes = Vec::new();
        let mut newest = 0;
        for (node, error) in failed {
            if self.core.is_shutting_down() {
                return Err(QuorixError::ServiceUnavailable {
                    reason: "this node is shutting down".to_owned(),
                });
            }
            self.core.logger.warn(
                "promotion",
                "copy_failed",
                &[
                    ("index", &key.uuid.to_string()),
                    ("shard", &key.shard.to_string()),
                    ("node", node.as_str()),
                    ("error", &error.to_string()),
                ],
            );
            let version = self
                .replicator
                .commit_copy_failed_at(key, node, term, deadline)
                .await?;
            newest = newest.max(version);
            nodes.push(node.clone());
        }
        if newest > 0 {
            self.core
                .raft
                .wait_for_state_version(newest, self.settings.write_timeout)
                .await?;
        }
        Ok(nodes)
    }

    /// Activates the tracker from a state that is not older than what the tracker has seen.
    async fn activate(
        &self,
        tracker: &ShardTracker,
        term: u64,
        failed: &[NodeId],
        primary_local: i64,
        global: i64,
        reached: &[Survivor],
    ) -> QuorixResult<()> {
        let mut versions = self.core.raft.subscribe();
        for _ in 0..ACTIVATE_TRIES {
            let (mut alloc, version) = self.allocation(tracker.key(), term)?;
            // A failure that the state does not show yet must not bring the copy back.
            alloc.in_sync.retain(|node| !failed.contains(node));
            // A copy that became in sync between step 1 and `renew_recoveries` was never checked
            // or resent missing operations; restart promotion so it is handled.
            if has_unchecked_copy(&alloc, &self.core.node_id, reached, failed) {
                return Err(superseded(tracker.name()));
            }
            match tracker.activate(term, &alloc, version, primary_local, global) {
                Ok(()) => {
                    tracker.record_primary_checkpoint(primary_local);
                    for copy in reached {
                        tracker.record_checkpoint(&copy.node, copy.local);
                    }
                    return Ok(());
                }
                Err(TrackerRefusal::Superseded) if tracker.wanted_term() == term => {
                    // The tracker has a newer state than the one read: read it again.
                    let _ = tokio::time::timeout(STATE_SLICE, versions.changed()).await;
                }
                Err(refusal) => return Err(refusal.into_error(tracker.name())),
            }
        }
        Err(superseded(tracker.name()))
    }
}

fn same_untracked_files(
    own: &quorix_http::Checkpoints,
    own_history: Option<u64>,
    reply: &CheckpointsReply,
) -> bool {
    own.global < 0
        && reply.global_checkpoint < 0
        && own_history.is_some_and(|h| h > 0 && h == reply.history_id)
        && own.max_seq_no >= 0
        && own.local == own.max_seq_no
        && reply.local_checkpoint == reply.max_seq_no
        && own.max_seq_no == reply.max_seq_no
}

fn has_unchecked_copy(
    alloc: &IndexAllocation,
    me: &NodeId,
    reached: &[Survivor],
    failed: &[NodeId],
) -> bool {
    alloc.in_sync.iter().any(|node| {
        node != me
            && !alloc.converting.contains(node)
            && !failed.contains(node)
            && !reached.iter().any(|copy| copy.node == *node)
    })
}

fn join_error(err: JoinError) -> QuorixError {
    QuorixError::Internal {
        reason: format!("a promotion task failed: {err}"),
        caused_by: None,
    }
}

/// The error of a promotion stopped by shutdown.
fn shutting_down(index: &str) -> QuorixError {
    QuorixError::ServiceUnavailable {
        reason: format!("this node is shutting down; stopping promotion of [{index}]"),
    }
}

/// The error of a promotion that the state overtook.
fn superseded(index: &str) -> QuorixError {
    QuorixError::Replication {
        fault: ReplicationFault::NotPrimary,
        reason: format!("the promotion of [{index}] was overtaken by a newer cluster state"),
    }
}

/// The error of a call to a copy, as the reason to fail that copy.
fn copy_error(err: &CopyCallError) -> QuorixError {
    match err {
        CopyCallError::Fault(fault) => fault.clone().into_error(),
        CopyCallError::Transport(call) => super::wire::call_error(call),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    #[test]
    fn a_copy_that_joined_during_promotion_is_not_activated_unchecked() {
        let me = node("a");
        let reached = [Survivor {
            node: node("b"),
            local: 10,
        }];
        let alloc = IndexAllocation {
            primary_term: 2,
            primary: Some(me.clone()),
            in_sync: vec![me.clone(), node("b"), node("c")],
            ..IndexAllocation::default()
        };
        assert!(has_unchecked_copy(&alloc, &me, &reached, &[]));
        assert!(!has_unchecked_copy(&alloc, &me, &reached, &[node("c")]));
        let both = [
            Survivor {
                node: node("b"),
                local: 10,
            },
            Survivor {
                node: node("c"),
                local: 10,
            },
        ];
        assert!(!has_unchecked_copy(&alloc, &me, &both, &[]));

        let converting = IndexAllocation {
            converting: vec![node("c")],
            ..alloc
        };
        assert!(!has_unchecked_copy(&converting, &me, &reached, &[]));
    }

    #[test]
    fn same_untracked_files_requires_equal_history_seq_and_no_holes() {
        let own = quorix_http::Checkpoints {
            local: 5,
            global: -1,
            max_seq_no: 5,
            primary_term: 2,
        };
        let equal = CheckpointsReply {
            local_checkpoint: 5,
            global_checkpoint: -1,
            max_seq_no: 5,
            known_term: 2,
            fault: None,
            history_id: 9,
        };
        assert!(same_untracked_files(&own, Some(9), &equal));
        assert!(!same_untracked_files(&own, Some(0), &equal));
        assert!(!same_untracked_files(&own, Some(8), &equal));
        assert!(!same_untracked_files(&own, None, &equal));

        let with_hole = CheckpointsReply {
            local_checkpoint: 4,
            ..equal.clone()
        };
        assert!(!same_untracked_files(&own, Some(9), &with_hole));

        let behind = CheckpointsReply {
            local_checkpoint: 4,
            max_seq_no: 4,
            ..equal.clone()
        };
        assert!(!same_untracked_files(&own, Some(9), &behind));

        let own_hole = quorix_http::Checkpoints { local: 4, ..own };
        assert!(!same_untracked_files(&own_hole, Some(9), &equal));
    }

    #[tokio::test]
    async fn wait_for_no_writes_blocks_until_in_flight_write_finishes() {
        let tracker = ShardTracker::new(
            quorix_common::IndexUuid::from_bytes([1; 16]),
            "logs",
            node("a"),
        );
        let alloc = IndexAllocation {
            primary_term: 1,
            primary: Some(node("a")),
            in_sync: vec![node("a")],
            ..IndexAllocation::default()
        };
        tracker.apply_state(&alloc, 1);
        tracker.activate(1, &alloc, 1, -1, -1).expect("activate");
        let guard = tracker.begin_write(Duration::ZERO).expect("begin write");

        let waiter_tracker = Arc::clone(&tracker);
        let waiter = tokio::spawn(async move {
            wait_for_no_writes(&waiter_tracker, Instant::now() + Duration::from_secs(5)).await
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished(), "must wait while WriteGuard is held");
        drop(guard);
        assert!(waiter.await.expect("join"));
    }
}
