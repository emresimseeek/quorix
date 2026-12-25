//! What a primary knows about the copies of one index: the term it serves, whether it may write,
//! the copies that are in sync or recovering, the writes in flight and the checkpoints.
//!
//! The tracker only holds this knowledge and the rules that go with it. It does no network call
//! and takes no decision about the cluster: the replicator and the promotion read it and change
//! it, the follower of the cluster state feeds it with [`ShardTracker::apply_state`].
//!
//! Order that recovery relies on (see [`ShardTracker::add_recovering_target`]): a write reads
//! the set of copies AFTER its local write, and the set read stays valid for that write only.
//! When a target is added, the epoch rises. A write that began under an older epoch may have
//! read the set before the target was in it, so its operation may be missing from the target's
//! buffer; once every such write has ended, its operation is in the local commit that the
//! source then opens. A write that began under the new epoch reads the set after the target
//! was added, so the target gets it as a live operation. Either way nothing is missed, and an
//! operation that arrives twice is harmless because applying is idempotent by sequence number.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};

use quorix_common::{
    ClusterState, IndexAllocation, IndexUuid, NodeId, QuorixError, ReplicationFault, ShardKey,
};
use tokio::sync::watch;

/// Checkpoint value of a copy that has not reported one.
pub const NO_CHECKPOINT: i64 = -1;

/// What the primary does with a copy that is being recovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryPhase {
    /// The state lists the copy, but its recovery has not started: it gets no operations.
    Listed,
    /// The primary started to serve the recovery: the copy gets live operations and buffers them.
    Started,
}

/// A copy in recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveringCopy {
    /// How far the recovery is.
    pub phase: RecoveryPhase,
    /// Epoch in which the copy entered the set of copies (see the module text).
    pub since_epoch: u64,
    /// Local checkpoint the copy last reported, [`NO_CHECKPOINT`] for none.
    pub local_checkpoint: i64,
}

/// What the tracker allows this node to do for the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// This node is not the primary of the index in the applied state.
    Idle,
    /// The state names this node primary for `wanted_term`; the promotion has not ended.
    Promoting,
    /// The node writes as primary for the term of the tracker.
    Active,
    /// A commit failed or a higher term was seen: no writes until a newer state is applied.
    Suspended,
}

/// What a new state means for the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateEffect {
    /// The state is not newer than the one the tracker knows, or nothing changed for it.
    Unchanged,
    /// The copies changed; `global_checkpoint` is set when the global checkpoint rose.
    Updated {
        /// The new global checkpoint, if it rose.
        global_checkpoint: Option<i64>,
    },
    /// This node must run the promotion for `term` (also after a restart or a suspension).
    NeedsPromotion {
        /// Term the state names.
        term: u64,
    },
    /// This node is no longer the primary; writes in flight fail.
    Deposed,
}

/// Why a write may not start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrackerRefusal {
    /// This node is not the primary in the applied state: route the request again.
    NotPrimary,
    /// The primary did not become active within the wait.
    NotActive(Phase),
    /// The state changed while the caller prepared its change: start again.
    Superseded,
}

impl TrackerRefusal {
    /// The error for the client or the forwarding layer.
    #[must_use]
    pub fn into_error(self, index: &str) -> QuorixError {
        match self {
            Self::NotPrimary => QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: format!("this node is not the primary of [{index}]"),
            },
            Self::NotActive(phase) => QuorixError::UnavailableShards {
                index: index.to_owned(),
                index_uuid: None,
                shard: None,
                reason: format!(
                    "primary shard is not active (state: {phase:?}); timeout while waiting for it"
                ),
            },
            Self::Superseded => QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: format!("the cluster state of [{index}] changed during the operation"),
            },
        }
    }
}

/// The copies that a write goes to and the values that travel with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Targets {
    /// Term of the primary.
    pub term: u64,
    /// Version of the state the tracker has applied.
    pub state_version: u64,
    /// Global checkpoint, [`NO_CHECKPOINT`] for none.
    pub global_checkpoint: i64,
    /// In-sync copies other than this node.
    pub in_sync: Vec<NodeId>,
    /// Copies whose recovery has started, and the ones in `joining`.
    pub recovering: Vec<NodeId>,
    /// Copies that the cluster state may list in sync at any moment (their `CopyStarted` was
    /// proposed): a write that misses one is not acknowledged before the copy is failed.
    pub joining: Vec<NodeId>,
}

#[derive(Debug)]
struct Inner {
    phase: Phase,
    /// Term of an active (or suspended) primary.
    term: u64,
    /// Term the state asks for while promoting.
    wanted_term: u64,
    state_version: u64,
    /// Version at which the tracker was suspended; a newer state ends the suspension.
    suspended_at: u64,
    in_sync: BTreeMap<NodeId, i64>,
    recovering: BTreeMap<NodeId, RecoveringCopy>,
    /// Copies failed with `CopyFailed`, each with the version of the state that holds the
    /// failure; until the tracker applied that version the state does not show it yet.
    failed: BTreeMap<NodeId, u64>,
    /// Copies whose recovery was cancelled after it had started: they may have missed an
    /// operation that was acknowledged, so the state must not list them in sync.
    lost: BTreeSet<NodeId>,
    /// Copies the state lists in sync although they are in `lost`; `CopyFailed` is still due.
    pending_failures: BTreeSet<NodeId>,
    /// Copies whose `CopyStarted` was proposed, with the term of the proposal. Kept over a
    /// suspension: the proposal can still be committed while the term lasts.
    joining: BTreeMap<NodeId, u64>,
    /// Nodes that have not finished splitting their local shard files after `ConvertLayout`.
    /// While non-empty, writes stay blocked and converting nodes do not count as in sync.
    converting: BTreeSet<NodeId>,
    /// A task is finishing a move of this index.
    finishing_move: bool,
    primary_local: i64,
    global: i64,
    epoch: u64,
    in_flight: BTreeMap<u64, usize>,
    blocked: usize,
    revision: u64,
}

impl Inner {
    fn new() -> Self {
        Self {
            phase: Phase::Idle,
            term: 0,
            wanted_term: 0,
            state_version: 0,
            suspended_at: 0,
            in_sync: BTreeMap::new(),
            recovering: BTreeMap::new(),
            failed: BTreeMap::new(),
            lost: BTreeSet::new(),
            pending_failures: BTreeSet::new(),
            joining: BTreeMap::new(),
            converting: BTreeSet::new(),
            finishing_move: false,
            primary_local: NO_CHECKPOINT,
            global: NO_CHECKPOINT,
            epoch: 0,
            in_flight: BTreeMap::new(),
            blocked: 0,
            revision: 0,
        }
    }

    /// Minimum of the local checkpoints of the primary and of every in-sync copy.
    /// A joining copy counts too: the state may list it in sync at any moment, also when this
    /// node dies before it failed a copy that missed an operation. A promotion only fetches
    /// operations above the global checkpoint, so that must not pass what the copy lacks.
    fn computed_global(&self) -> i64 {
        let joining = self
            .joining
            .keys()
            .filter_map(|node| self.recovering.get(node))
            .map(|copy| copy.local_checkpoint);
        self.in_sync
            .values()
            .copied()
            .chain(joining)
            .fold(self.primary_local, i64::min)
    }

    /// Raises the global checkpoint to the computed one while this node is actively serving as
    /// primary; returns the new value when it rose. Outside `Phase::Active`, `in_sync` is empty
    /// or stale, so computing the minimum would wrongly advance global to `primary_local` and
    /// trim operations still needed by lagging copies.
    fn raise_global(&mut self) -> Option<i64> {
        if self.phase != Phase::Active {
            return None;
        }
        let computed = self.computed_global();
        (computed > self.global).then(|| {
            self.global = computed;
            computed
        })
    }

    fn clear_copies(&mut self) {
        self.in_sync.clear();
        self.recovering.clear();
        self.failed.clear();
        self.lost.clear();
        self.pending_failures.clear();
        self.converting.clear();
    }

    /// Takes the copies of `alloc` over, keeping what is known about the ones that stay.
    fn sync_copies(&mut self, alloc: &IndexAllocation, me: &NodeId) {
        // A failure that the applied state holds is over: a copy it lists in sync again has
        // recovered since, even when this tracker never saw the state in between.
        let applied = self.state_version;
        self.failed
            .retain(|node, until| alloc.in_sync.contains(node) && applied < *until);
        // A copy that lost an operation while its recovery was committed must not count as in
        // sync; it is failed again and recovers from files.
        for node in &alloc.in_sync {
            if self.lost.remove(node) {
                self.failed.insert(node.clone(), u64::MAX);
                self.pending_failures.insert(node.clone());
            }
        }
        self.pending_failures
            .retain(|node| alloc.in_sync.contains(node));
        self.converting = alloc.converting.iter().cloned().collect();
        let mut in_sync = BTreeMap::new();
        for node in &alloc.in_sync {
            if node == me || self.failed.contains_key(node) || self.converting.contains(node) {
                continue;
            }
            let known = self
                .in_sync
                .get(node)
                .copied()
                .or_else(|| self.recovering.get(node).map(|c| c.local_checkpoint))
                .unwrap_or(NO_CHECKPOINT);
            in_sync.insert(node.clone(), known);
        }
        let mut recovering = BTreeMap::new();
        for node in &alloc.recovering {
            if node == me || in_sync.contains_key(node) {
                continue;
            }
            let copy = self
                .recovering
                .get(node)
                .copied()
                .unwrap_or(RecoveringCopy {
                    phase: RecoveryPhase::Listed,
                    since_epoch: self.epoch,
                    local_checkpoint: NO_CHECKPOINT,
                });
            recovering.insert(node.clone(), copy);
        }
        // Once the state lists a copy in sync, or not at all, the proposal is settled.
        let term = self.term;
        self.joining
            .retain(|node, proposed| *proposed == term && alloc.recovering.contains(node));
        self.in_sync = in_sync;
        self.recovering = recovering;
    }
}

/// The tracker of one shard unit on the node that is (or may become) its primary.
#[derive(Debug)]
pub struct ShardTracker {
    key: ShardKey,
    name: String,
    me: NodeId,
    inner: Mutex<Inner>,
    changed: Condvar,
    revision: watch::Sender<u64>,
}

/// Counts a write in flight; the write is over when the guard is dropped.
#[derive(Debug)]
pub struct WriteGuard {
    tracker: Arc<ShardTracker>,
    epoch: u64,
    term: u64,
}

impl WriteGuard {
    /// The term the write runs in.
    #[must_use]
    pub fn term(&self) -> u64 {
        self.term
    }

    /// The epoch under which the write began.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

impl Drop for WriteGuard {
    fn drop(&mut self) {
        let mut inner = self.tracker.lock();
        if let Some(count) = inner.in_flight.get_mut(&self.epoch) {
            *count -= 1;
            if *count == 0 {
                inner.in_flight.remove(&self.epoch);
            }
        }
        self.tracker.touch(&mut inner);
    }
}

/// Keeps new writes out of the index while it exists; dropping it lets them in again.
#[derive(Debug)]
pub struct WriteBlock {
    tracker: Arc<ShardTracker>,
}

impl Drop for WriteBlock {
    fn drop(&mut self) {
        let mut inner = self.tracker.lock();
        inner.blocked -= 1;
        self.tracker.touch(&mut inner);
    }
}

impl ShardTracker {
    /// A tracker for shard unit `key` on the node `me`; the node is not a primary yet.
    #[must_use]
    pub fn for_shard(key: ShardKey, name: &str, me: NodeId) -> Arc<Self> {
        let (revision, _) = watch::channel(0);
        Arc::new(Self {
            key,
            name: name.to_owned(),
            me,
            inner: Mutex::new(Inner::new()),
            changed: Condvar::new(),
            revision,
        })
    }

    /// A tracker for the whole index `uuid` (shard `0`) on the node `me`.
    #[must_use]
    pub fn new(uuid: IndexUuid, name: &str, me: NodeId) -> Arc<Self> {
        Self::for_shard(ShardKey::whole(uuid), name, me)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Wakes the waiters after a change.
    fn touch(&self, inner: &mut Inner) {
        inner.revision += 1;
        self.revision.send_replace(inner.revision);
        self.changed.notify_all();
    }

    /// Shard identity.
    #[must_use]
    pub fn key(&self) -> ShardKey {
        self.key
    }

    /// Index identity.
    #[must_use]
    pub fn uuid(&self) -> IndexUuid {
        self.key.uuid
    }

    /// Shard unit number (`0` for a whole index).
    #[must_use]
    pub fn shard(&self) -> u32 {
        self.key.shard
    }

    /// Index name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// A receiver that sees every change of the tracker; async code waits on it.
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.revision.subscribe()
    }

    /// The phase of the tracker.
    #[must_use]
    pub fn phase(&self) -> Phase {
        self.lock().phase
    }

    /// The term of the tracker while it is active or suspended, else `0`.
    #[must_use]
    pub fn term(&self) -> u64 {
        let inner = self.lock();
        match inner.phase {
            Phase::Active | Phase::Suspended => inner.term,
            Phase::Idle | Phase::Promoting => 0,
        }
    }

    /// The term the state asks this node to serve while it promotes.
    #[must_use]
    pub fn wanted_term(&self) -> u64 {
        self.lock().wanted_term
    }

    /// Version of the state the tracker has applied.
    #[must_use]
    pub fn state_version(&self) -> u64 {
        self.lock().state_version
    }

    /// Feeds the tracker with the allocation of the index in a newly applied state.
    pub fn apply_state(&self, alloc: &IndexAllocation, version: u64) -> StateEffect {
        let mut inner = self.lock();
        if version <= inner.state_version && inner.state_version != 0 {
            return StateEffect::Unchanged;
        }
        inner.state_version = version;
        let primary_here = alloc.primary.as_ref() == Some(&self.me);
        let effect = if !primary_here {
            if inner.phase == Phase::Idle {
                StateEffect::Unchanged
            } else {
                inner.phase = Phase::Idle;
                inner.clear_copies();
                StateEffect::Deposed
            }
        } else {
            match inner.phase {
                Phase::Idle => {
                    inner.phase = Phase::Promoting;
                    inner.wanted_term = alloc.primary_term;
                    inner.clear_copies();
                    StateEffect::NeedsPromotion {
                        term: alloc.primary_term,
                    }
                }
                Phase::Promoting if alloc.primary_term > inner.wanted_term => {
                    inner.wanted_term = alloc.primary_term;
                    StateEffect::NeedsPromotion {
                        term: alloc.primary_term,
                    }
                }
                Phase::Promoting => StateEffect::Unchanged,
                Phase::Active if alloc.primary_term > inner.term => {
                    inner.phase = Phase::Promoting;
                    inner.wanted_term = alloc.primary_term;
                    inner.clear_copies();
                    StateEffect::NeedsPromotion {
                        term: alloc.primary_term,
                    }
                }
                Phase::Active => {
                    inner.sync_copies(alloc, &self.me);
                    StateEffect::Updated {
                        global_checkpoint: inner.raise_global(),
                    }
                }
                Phase::Suspended if version > inner.suspended_at => {
                    inner.phase = Phase::Promoting;
                    inner.wanted_term = alloc.primary_term.max(inner.term);
                    inner.clear_copies();
                    StateEffect::NeedsPromotion {
                        term: inner.wanted_term,
                    }
                }
                Phase::Suspended => StateEffect::Unchanged,
            }
        };
        self.touch(&mut inner);
        effect
    }

    /// Ends a promotion: the node writes as primary for `term` from now on. The copies are those
    /// of `alloc`; `primary_local` and `global` are the checkpoints after the promotion.
    ///
    /// `alloc` must come from the state with version `state_version`. Fails with
    /// [`TrackerRefusal::Superseded`] when the state asked for another term while the promotion
    /// ran, or when the tracker has seen a newer state than `alloc` comes from (a copy list
    /// taken from the older one could miss a change; the caller reads the state again).
    pub fn activate(
        &self,
        term: u64,
        alloc: &IndexAllocation,
        state_version: u64,
        primary_local: i64,
        global: i64,
    ) -> Result<(), TrackerRefusal> {
        let mut inner = self.lock();
        if inner.phase != Phase::Promoting
            || inner.wanted_term != term
            || inner.state_version > state_version
        {
            return Err(TrackerRefusal::Superseded);
        }
        inner.phase = Phase::Active;
        inner.term = term;
        inner.primary_local = primary_local;
        inner.global = inner.global.max(global);
        inner.sync_copies(alloc, &self.me);
        inner.raise_global();
        self.touch(&mut inner);
        Ok(())
    }

    /// The index is gone: the tracker is idle, its copies are forgotten, and writes that wait
    /// for it are refused at once.
    pub fn retire(&self) {
        let mut inner = self.lock();
        if inner.phase != Phase::Idle {
            inner.phase = Phase::Idle;
            inner.clear_copies();
        }
        self.touch(&mut inner);
    }

    /// Stops writes until a newer state is applied: a commit of the cluster state failed, or a
    /// copy answered with a higher term. A promotion that runs is not touched.
    pub fn suspend(&self) {
        let mut inner = self.lock();
        if inner.phase == Phase::Active {
            inner.phase = Phase::Suspended;
            inner.suspended_at = inner.state_version;
            self.touch(&mut inner);
        }
    }

    /// Waits until a write may start, then counts it.
    ///
    /// Not the primary: [`TrackerRefusal::NotPrimary`] at once. A promotion or a block of writes
    /// that does not end within `wait`: [`TrackerRefusal::NotActive`].
    pub fn begin_write(self: &Arc<Self>, wait: Duration) -> Result<WriteGuard, TrackerRefusal> {
        let deadline = Instant::now().checked_add(wait);
        let mut inner = self.lock();
        loop {
            match inner.phase {
                Phase::Idle => return Err(TrackerRefusal::NotPrimary),
                Phase::Active if inner.blocked == 0 && inner.converting.is_empty() => break,
                Phase::Active | Phase::Promoting | Phase::Suspended => {}
            }
            let left = match deadline {
                Some(deadline) => deadline.saturating_duration_since(Instant::now()),
                None => Duration::from_secs(3600),
            };
            if left.is_zero() {
                return Err(TrackerRefusal::NotActive(inner.phase));
            }
            inner = self
                .changed
                .wait_timeout(inner, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        let epoch = inner.epoch;
        *inner.in_flight.entry(epoch).or_insert(0) += 1;
        Ok(WriteGuard {
            tracker: Arc::clone(self),
            epoch,
            term: inner.term,
        })
    }

    /// The copies a write goes to, read now. A write calls this after its local write.
    #[must_use]
    pub fn targets(&self) -> Targets {
        Self::targets_of(&self.lock())
    }

    fn targets_of(inner: &Inner) -> Targets {
        Targets {
            term: inner.term,
            state_version: inner.state_version,
            global_checkpoint: inner.global,
            in_sync: inner.in_sync.keys().cloned().collect(),
            recovering: inner
                .recovering
                .iter()
                .filter(|(node, copy)| {
                    copy.phase == RecoveryPhase::Started || inner.joining.contains_key(node)
                })
                .map(|(node, _)| node.clone())
                .collect(),
            joining: inner
                .recovering
                .keys()
                .filter(|node| inner.joining.contains_key(node))
                .cloned()
                .collect(),
        }
    }

    /// [`Self::targets`] while this node is the active primary, else `None`. Both are read in one
    /// step: a primary that was deposed knows no copies any more, and a write must not take that
    /// for an index without copies.
    #[must_use]
    pub fn active_targets(&self) -> Option<Targets> {
        let inner = self.lock();
        (inner.phase == Phase::Active).then(|| Self::targets_of(&inner))
    }

    /// Adds a copy whose recovery starts to the set that writes go to. Returns the epoch from
    /// which writes see it: wait until [`Self::writes_before_have_ended`] says that every write
    /// of an older epoch is over, and only then open the source of the recovery.
    pub fn add_recovering_target(&self, node: &NodeId) -> Result<u64, TrackerRefusal> {
        let mut inner = self.lock();
        if inner.phase != Phase::Active {
            return Err(TrackerRefusal::NotActive(inner.phase));
        }
        let Some(copy) = inner.recovering.get(node).copied() else {
            return Err(TrackerRefusal::Superseded);
        };
        if copy.phase == RecoveryPhase::Started {
            return Ok(copy.since_epoch);
        }
        // The copy starts from files again, so nothing it missed before matters.
        inner.lost.remove(node);
        inner.epoch += 1;
        let epoch = inner.epoch;
        if let Some(copy) = inner.recovering.get_mut(node) {
            copy.phase = RecoveryPhase::Started;
            copy.since_epoch = epoch;
        }
        self.touch(&mut inner);
        Ok(epoch)
    }

    /// Notes that the `CopyStarted` of `node` is about to be proposed in `term`. From now on
    /// writes need the copy until the state settles the proposal. `false` when this node does
    /// not serve the recovery of the copy any more.
    #[must_use]
    pub fn begin_join(&self, node: &NodeId, term: u64) -> bool {
        let mut inner = self.lock();
        let serves = inner.phase == Phase::Active
            && inner.term == term
            && inner
                .recovering
                .get(node)
                .is_some_and(|copy| copy.phase == RecoveryPhase::Started);
        if serves {
            inner.joining.insert(node.clone(), term);
            self.touch(&mut inner);
        }
        serves
    }

    /// Forgets the `CopyStarted` proposal of `node` in `term` after the leader definitively
    /// refused it with a version conflict (never on an unknown outcome).
    pub fn end_join(&self, node: &NodeId, term: u64) {
        let mut inner = self.lock();
        if inner.joining.get(node).copied() == Some(term) {
            inner.joining.remove(node);
            inner.raise_global();
            self.touch(&mut inner);
        }
    }

    /// Forgets the proposals of `CopyStarted`: the state has listed the recovering copies anew,
    /// so none of them can be committed any more.
    pub fn forget_joining(&self) {
        let mut inner = self.lock();
        if !inner.joining.is_empty() {
            inner.joining.clear();
            self.touch(&mut inner);
        }
    }

    /// Claims the task that finishes moves of the index; `false` while one runs.
    #[must_use]
    pub fn claim_move(&self) -> bool {
        !std::mem::replace(&mut self.lock().finishing_move, true)
    }

    /// Ends the claim of [`Self::claim_move`].
    pub fn release_move(&self) {
        self.lock().finishing_move = false;
    }

    /// `true` while any copy is still converting its local shard files.
    #[must_use]
    pub fn is_converting(&self) -> bool {
        !self.lock().converting.is_empty()
    }

    /// `true` when the shard is active and neither write-blocked nor converting.
    #[must_use]
    pub fn can_begin_write(&self) -> bool {
        let inner = self.lock();
        inner.phase == Phase::Active && inner.blocked == 0 && inner.converting.is_empty()
    }

    /// `true` while this node is the active primary of `term`.
    #[must_use]
    pub fn serves_term(&self, term: u64) -> bool {
        let inner = self.lock();
        inner.phase == Phase::Active && inner.term == term
    }

    /// `true` while this node is the active primary of `term` and the state it applied still
    /// lists `node` as recovering: the set of copies a write reads does not count it yet.
    #[must_use]
    pub fn awaits_join(&self, node: &NodeId, term: u64) -> bool {
        let inner = self.lock();
        inner.phase == Phase::Active && inner.term == term && inner.recovering.contains_key(node)
    }

    /// Takes a copy out of the set that writes go to (its recovery failed or was cancelled).
    /// It stays listed and starts again with [`Self::add_recovering_target`].
    pub fn cancel_recovering_target(&self, node: &NodeId) {
        let mut inner = self.lock();
        let mut was_started = false;
        if let Some(copy) = inner.recovering.get_mut(node) {
            was_started = copy.phase == RecoveryPhase::Started;
            copy.phase = RecoveryPhase::Listed;
            copy.local_checkpoint = NO_CHECKPOINT;
        }
        if was_started {
            inner.lost.insert(node.clone());
        }
        self.touch(&mut inner);
    }

    /// Notes the version of the state that holds the `CopyFailed` of `node`, committed after the
    /// tracker found the copy lost. Returns `false` when the tracker already applied a state at or
    /// past `state_version` while `u64::MAX` still holds the copy out of `in_sync`; the caller
    /// must re-check whether the copy is still listed in sync and commit `CopyFailed` again.
    #[must_use]
    pub fn failure_committed(&self, node: &NodeId, state_version: u64) -> bool {
        let mut inner = self.lock();
        let current_version = inner.state_version;
        let Some(until) = inner.failed.get_mut(node) else {
            return true;
        };
        if *until != u64::MAX {
            return true;
        }
        if current_version != 0 && state_version <= current_version {
            return false;
        }
        *until = state_version;
        true
    }

    /// Copies that the state lists in sync although they missed an operation: the caller commits
    /// `CopyFailed` for each. Every copy is returned once.
    #[must_use]
    pub fn take_pending_failures(&self) -> Vec<NodeId> {
        let mut inner = self.lock();
        let taken = std::mem::take(&mut inner.pending_failures);
        taken.into_iter().collect()
    }

    /// `true` when no write of an epoch below `epoch` is in flight.
    #[must_use]
    pub fn writes_before_have_ended(&self, epoch: u64) -> bool {
        self.lock()
            .in_flight
            .range(..epoch)
            .all(|(_, count)| *count == 0)
    }

    /// Number of writes in flight.
    #[must_use]
    pub fn writes_in_flight(&self) -> usize {
        self.lock().in_flight.values().sum()
    }

    /// Keeps new writes out until the returned value is dropped. Writes in flight go on; wait for
    /// them with [`Self::writes_before_have_ended`] and an epoch above the current one, or with
    /// [`Self::writes_in_flight`].
    #[must_use]
    pub fn block_writes(self: &Arc<Self>) -> WriteBlock {
        let mut inner = self.lock();
        inner.blocked += 1;
        self.touch(&mut inner);
        WriteBlock {
            tracker: Arc::clone(self),
        }
    }

    /// The current epoch; every write that begins from now on has this epoch or a later one.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.lock().epoch
    }

    /// Waits (blocking) until `done` is true for the tracker, at most `limit`. Returns whether
    /// it became true. For callers on blocking threads; async code uses [`Self::subscribe`].
    pub fn wait_until(&self, limit: Duration, done: impl Fn(&Self) -> bool) -> bool {
        let deadline = Instant::now().checked_add(limit);
        loop {
            let seen = self.lock().revision;
            if done(self) {
                return true;
            }
            let inner = self.lock();
            if inner.revision != seen {
                continue;
            }
            let left = match deadline {
                Some(deadline) => deadline.saturating_duration_since(Instant::now()),
                None => Duration::from_secs(3600),
            };
            if left.is_zero() {
                return false;
            }
            let _ = self
                .changed
                .wait_timeout(inner, left)
                .unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Notes the local checkpoint a copy reported. Returns the new global checkpoint when it rose.
    pub fn record_checkpoint(&self, node: &NodeId, local_checkpoint: i64) -> Option<i64> {
        let mut inner = self.lock();
        if let Some(known) = inner.in_sync.get_mut(node) {
            *known = (*known).max(local_checkpoint);
        } else if let Some(copy) = inner.recovering.get_mut(node) {
            copy.local_checkpoint = copy.local_checkpoint.max(local_checkpoint);
        }
        let raised = inner.raise_global();
        self.touch(&mut inner);
        raised
    }

    /// Notes the local checkpoint of this node. Returns the new global checkpoint when it rose.
    pub fn record_primary_checkpoint(&self, local_checkpoint: i64) -> Option<i64> {
        let mut inner = self.lock();
        inner.primary_local = inner.primary_local.max(local_checkpoint);
        let raised = inner.raise_global();
        self.touch(&mut inner);
        raised
    }

    /// The global checkpoint: the lowest local checkpoint of the primary and the in-sync copies.
    #[must_use]
    pub fn global_checkpoint(&self) -> i64 {
        self.lock().global
    }

    /// `true` while the global checkpoint is below what the primary and every in-sync copy have
    /// reached, so a copy has to be told about the higher value.
    #[must_use]
    pub fn has_unsent_checkpoint(&self, sent: i64) -> bool {
        self.lock().global > sent
    }

    /// Counts a copy as failed from now on: it gets no operations and does not hold the global
    /// checkpoint back. The state shows it once `CopyFailed` is committed. Returns the new
    /// global checkpoint when it rose. `state_version` is the version of the state that holds the
    /// `CopyFailed` change. A stale version already applied by the tracker is ignored so it
    /// cannot evict a copy that recovered later or reset a newly started recovery.
    pub fn mark_failed(&self, node: &NodeId, state_version: u64) -> Option<i64> {
        let mut inner = self.lock();
        if inner.state_version != 0 && state_version <= inner.state_version {
            return None;
        }
        inner.in_sync.remove(node);
        inner.failed.insert(node.clone(), state_version);
        inner.joining.remove(node);
        // A joining copy is still listed here; it gets nothing until it starts again.
        if let Some(copy) = inner.recovering.get_mut(node) {
            copy.phase = RecoveryPhase::Listed;
            copy.local_checkpoint = NO_CHECKPOINT;
        }
        let raised = inner.raise_global();
        self.touch(&mut inner);
        raised
    }

    /// Copies that are in sync (other than this node) with the checkpoint each last reported.
    #[must_use]
    pub fn in_sync_copies(&self) -> Vec<(NodeId, i64)> {
        self.lock()
            .in_sync
            .iter()
            .map(|(node, local)| (node.clone(), *local))
            .collect()
    }

    /// Copies in recovery, whatever their phase.
    #[must_use]
    pub fn recovering_copies(&self) -> Vec<(NodeId, RecoveringCopy)> {
        self.lock()
            .recovering
            .iter()
            .map(|(node, copy)| (node.clone(), *copy))
            .collect()
    }
}

/// The trackers of all shard units of this node.
#[derive(Debug)]
pub struct Trackers {
    me: NodeId,
    map: RwLock<HashMap<ShardKey, Arc<ShardTracker>>>,
}

impl Trackers {
    /// An empty set of trackers for the node `me`.
    #[must_use]
    pub fn new(me: NodeId) -> Self {
        Self {
            me,
            map: RwLock::new(HashMap::new()),
        }
    }

    /// The id of this node.
    #[must_use]
    pub fn me(&self) -> &NodeId {
        &self.me
    }

    /// The tracker of a shard unit, if there is one.
    #[must_use]
    pub fn get(&self, key: &ShardKey) -> Option<Arc<ShardTracker>> {
        self.map
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .cloned()
    }

    /// The tracker of a shard unit; made when there is none.
    #[must_use]
    pub fn get_or_create(&self, key: ShardKey, name: &str) -> Arc<ShardTracker> {
        if let Some(found) = self.get(&key) {
            return found;
        }
        let mut map = self.map.write().unwrap_or_else(|p| p.into_inner());
        Arc::clone(
            map.entry(key)
                .or_insert_with(|| ShardTracker::for_shard(key, name, self.me.clone())),
        )
    }

    /// Feeds every tracker with its unit in `state` and drops the trackers of units that are
    /// gone. Returns the effect for every unit tracked on this node.
    pub fn apply_state(&self, state: &ClusterState) -> Vec<(Arc<ShardTracker>, StateEffect)> {
        let mut effects = Vec::new();
        let mut live = HashSet::new();
        for meta in state.indices.values() {
            for (unit, alloc) in meta.unit_allocations() {
                let key = ShardKey::new(meta.uuid, unit);
                live.insert(key);
                let known = self.get(&key);
                // A unit that this node has nothing to do with needs no tracker.
                if known.is_none() && alloc.primary.as_ref() != Some(&self.me) {
                    continue;
                }
                let tracker = known.unwrap_or_else(|| self.get_or_create(key, &meta.name));
                let effect = tracker.apply_state(alloc, state.state_version);
                effects.push((tracker, effect));
            }
        }
        let mut gone = Vec::new();
        self.map
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|key, tracker| {
                let kept = live.contains(key);
                if !kept {
                    gone.push(Arc::clone(tracker));
                }
                kept
            });
        // Whoever still holds a tracker of a deleted unit (a waiting write, a source of a
        // recovery) must see that the node is no primary of it any more.
        for tracker in gone {
            tracker.retire();
        }
        effects
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str) -> NodeId {
        NodeId::new(id).expect("node id")
    }

    fn alloc(term: u64, primary: &str, in_sync: &[&str], recovering: &[&str]) -> IndexAllocation {
        IndexAllocation {
            primary_term: term,
            primary: Some(node(primary)),
            in_sync: in_sync.iter().map(|id| node(id)).collect(),
            recovering: recovering.iter().map(|id| node(id)).collect(),
            ..IndexAllocation::default()
        }
    }

    fn uuid() -> IndexUuid {
        IndexUuid::from_bytes([7; 16])
    }

    /// A tracker of node `a` that finished its promotion for term 2.
    fn active(in_sync: &[&str], recovering: &[&str]) -> Arc<ShardTracker> {
        let tracker = ShardTracker::new(uuid(), "logs", node("a"));
        let alloc = alloc(2, "a", in_sync, recovering);
        assert_eq!(
            tracker.apply_state(&alloc, 5),
            StateEffect::NeedsPromotion { term: 2 }
        );
        tracker.activate(2, &alloc, 5, 10, 10).expect("activate");
        tracker
    }

    #[test]
    fn the_tracker_of_a_deleted_index_goes_idle_for_whoever_still_holds_it() {
        let trackers = Trackers::new(node("a"));
        let key = ShardKey::whole(uuid());
        let held = trackers.get_or_create(key, "logs");
        held.apply_state(&alloc(2, "a", &["a", "b"], &["c"]), 5);
        held.activate(2, &alloc(2, "a", &["a", "b"], &["c"]), 5, 10, 10)
            .expect("activate");
        held.add_recovering_target(&node("c")).expect("target");
        assert_eq!(held.phase(), Phase::Active);
        let state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        assert!(trackers.apply_state(&state).is_empty());
        assert!(trackers.get(&key).is_none());
        assert_eq!(held.phase(), Phase::Idle);
        assert!(held.recovering_copies().is_empty());
        assert_eq!(
            held.begin_write(Duration::from_secs(60)).err(),
            Some(TrackerRefusal::NotPrimary)
        );
    }

    #[test]
    fn a_write_that_can_start_at_once_does_not_wait_and_one_that_cannot_says_so() {
        let tracker = active(&["a", "b"], &[]);
        let guard = tracker
            .begin_write(Duration::ZERO)
            .expect("an active tracker lets a write start at once");
        drop(guard);
        let block = tracker.block_writes();
        assert_eq!(
            tracker.begin_write(Duration::ZERO).err(),
            Some(TrackerRefusal::NotActive(Phase::Active))
        );
        drop(block);
        assert!(tracker.begin_write(Duration::ZERO).is_ok());
        let idle = ShardTracker::new(uuid(), "logs", node("a"));
        assert_eq!(
            idle.begin_write(Duration::ZERO).err(),
            Some(TrackerRefusal::NotPrimary)
        );
    }

    #[test]
    fn a_copy_cancelled_after_its_start_is_failed_when_the_state_lists_it_in_sync() {
        let tracker = active(&["a", "b"], &["c"]);
        tracker.add_recovering_target(&node("c")).expect("target");
        // A write did not reach the copy after finalize had judged it caught up.
        tracker.cancel_recovering_target(&node("c"));
        let listed = alloc(2, "a", &["a", "b", "c"], &[]);
        assert!(matches!(
            tracker.apply_state(&listed, 6),
            StateEffect::Updated { .. }
        ));
        assert_eq!(tracker.take_pending_failures(), vec![node("c")]);
        assert!(tracker.take_pending_failures().is_empty());
        assert!(!tracker.targets().in_sync.contains(&node("c")));
        // The next state still lists it until CopyFailed is applied; it stays out of the set.
        tracker.apply_state(&listed, 7);
        assert!(!tracker.targets().in_sync.contains(&node("c")));
        assert!(tracker.take_pending_failures().is_empty());
        tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 8);
        assert!(tracker.take_pending_failures().is_empty());
    }

    #[test]
    fn a_copy_cancelled_before_its_start_or_started_again_stays_in_sync() {
        let tracker = active(&["a", "b"], &["c"]);
        // Listed only: it never got an operation, so it missed none.
        tracker.cancel_recovering_target(&node("c"));
        tracker.add_recovering_target(&node("c")).expect("target");
        tracker.cancel_recovering_target(&node("c"));
        // A new start recovers from files and clears what the first one lost.
        tracker
            .add_recovering_target(&node("c"))
            .expect("target again");
        tracker.apply_state(&alloc(2, "a", &["a", "b", "c"], &[]), 6);
        assert!(tracker.take_pending_failures().is_empty());
        assert!(tracker.targets().in_sync.contains(&node("c")));
    }

    #[test]
    fn a_node_that_is_not_primary_refuses_writes_at_once() {
        let tracker = ShardTracker::new(uuid(), "logs", node("a"));
        assert_eq!(
            tracker.apply_state(&alloc(1, "b", &["b", "a"], &[]), 3),
            StateEffect::Unchanged
        );
        assert_eq!(
            tracker.begin_write(Duration::ZERO).unwrap_err(),
            TrackerRefusal::NotPrimary
        );
    }

    #[test]
    fn writes_wait_for_the_promotion_and_do_not_pass_before_it_ends() {
        let tracker = ShardTracker::new(uuid(), "logs", node("a"));
        let alloc = alloc(2, "a", &["a", "b"], &[]);
        assert_eq!(
            tracker.apply_state(&alloc, 5),
            StateEffect::NeedsPromotion { term: 2 }
        );
        assert_eq!(
            tracker.begin_write(Duration::ZERO).unwrap_err(),
            TrackerRefusal::NotActive(Phase::Promoting)
        );
        // The same state again does not start another promotion.
        assert_eq!(tracker.apply_state(&alloc, 6), StateEffect::Unchanged);
        tracker.activate(2, &alloc, 6, 4, 4).expect("activate");
        let guard = tracker.begin_write(Duration::ZERO).expect("write");
        assert_eq!(guard.term(), 2);
        assert_eq!(tracker.writes_in_flight(), 1);
        drop(guard);
        assert_eq!(tracker.writes_in_flight(), 0);
    }

    #[test]
    fn a_state_with_a_higher_term_during_the_promotion_asks_for_it_again() {
        let tracker = ShardTracker::new(uuid(), "logs", node("a"));
        tracker.apply_state(&alloc(2, "a", &["a"], &[]), 5);
        assert_eq!(
            tracker.apply_state(&alloc(3, "a", &["a"], &[]), 6),
            StateEffect::NeedsPromotion { term: 3 }
        );
        // The promotion of term 2 is superseded and cannot activate.
        assert_eq!(
            tracker
                .activate(2, &alloc(2, "a", &["a"], &[]), 6, 0, 0)
                .unwrap_err(),
            TrackerRefusal::Superseded
        );
        tracker
            .activate(3, &alloc(3, "a", &["a"], &[]), 6, 0, 0)
            .expect("activate");
    }

    #[test]
    fn a_promotion_that_read_an_older_state_than_the_tracker_has_seen_cannot_activate() {
        let tracker = ShardTracker::new(uuid(), "logs", node("a"));
        let old = alloc(2, "a", &["a", "b"], &[]);
        tracker.apply_state(&old, 5);
        // A state that dropped `b` arrives while the promotion still holds the older list.
        let newer = alloc(2, "a", &["a"], &[]);
        assert_eq!(tracker.apply_state(&newer, 6), StateEffect::Unchanged);
        assert_eq!(
            tracker.activate(2, &old, 5, 0, 0).unwrap_err(),
            TrackerRefusal::Superseded
        );
        tracker.activate(2, &newer, 6, 0, 0).expect("activate");
        assert!(tracker.in_sync_copies().is_empty());
    }

    #[test]
    fn global_checkpoint_is_the_minimum_and_only_rises() {
        let tracker = active(&["a", "b", "c"], &[]);
        // b and c have not reported yet: the minimum is unknown.
        assert_eq!(tracker.global_checkpoint(), 10);
        assert_eq!(tracker.record_checkpoint(&node("b"), 7), None);
        assert_eq!(tracker.global_checkpoint(), 10);
        assert_eq!(tracker.record_primary_checkpoint(12), None);
        assert_eq!(tracker.record_checkpoint(&node("c"), 9), None);
        assert_eq!(tracker.record_checkpoint(&node("b"), 11), None);
        assert_eq!(tracker.global_checkpoint(), 10);
        assert_eq!(tracker.record_checkpoint(&node("c"), 12), Some(11));
        // A lower report never lowers it.
        assert_eq!(tracker.record_checkpoint(&node("b"), 3), None);
        assert_eq!(tracker.global_checkpoint(), 11);
    }

    #[test]
    fn the_global_checkpoint_does_not_pass_what_a_joining_copy_lacks() {
        let tracker = active(&["b"], &["c"]);
        tracker.add_recovering_target(&node("c")).expect("target");
        assert!(tracker.begin_join(&node("c"), 2));
        // `c` misses operation 12; its answer comes before the one of `b`.
        tracker.record_primary_checkpoint(12);
        tracker.record_checkpoint(&node("c"), 11);
        assert_eq!(tracker.record_checkpoint(&node("b"), 12), Some(11));
        // Failing the copy, once committed, lets the checkpoint rise.
        assert_eq!(tracker.mark_failed(&node("c"), 6), Some(12));
    }

    #[test]
    fn a_deposed_primary_names_no_copies_to_write_to() {
        let tracker = active(&["a", "b"], &[]);
        assert_eq!(
            tracker.active_targets().expect("active").in_sync,
            vec![node("b")]
        );
        tracker.apply_state(&alloc(3, "b", &["a", "b"], &[]), 9);
        // An empty set of copies would read as "nothing to wait for".
        assert!(tracker.active_targets().is_none());
    }

    #[test]
    fn a_copy_failed_and_started_again_between_two_states_is_in_sync_again() {
        let tracker = active(&["a", "b"], &[]);
        tracker.mark_failed(&node("b"), 7);
        // The state before the failure still lists b: it gets no operations.
        tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 6);
        assert!(!tracker.targets().in_sync.contains(&node("b")));
        // CopyFailed (7) and the start of the new recovery (8) were both committed before this
        // state came: it holds the failure, and b is in sync again.
        tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 8);
        assert!(tracker.targets().in_sync.contains(&node("b")));
    }

    #[test]
    fn a_failed_copy_no_longer_holds_the_global_checkpoint_back() {
        let tracker = active(&["a", "b"], &[]);
        tracker.record_primary_checkpoint(20);
        assert_eq!(tracker.global_checkpoint(), 10);
        assert_eq!(tracker.mark_failed(&node("b"), 7), Some(20));
        assert!(tracker.targets().in_sync.is_empty());
        // The state that still lists b in sync does not bring it back.
        let alloc = alloc(2, "a", &["a", "b"], &[]);
        assert_eq!(
            tracker.apply_state(&alloc, 6),
            StateEffect::Updated {
                global_checkpoint: None
            }
        );
        assert!(tracker.targets().in_sync.is_empty());
        // The state that shows the failure forgets it.
        tracker.apply_state(&self::alloc(2, "a", &["a"], &["b"]), 7);
        assert!(tracker.targets().in_sync.is_empty());
        assert_eq!(tracker.recovering_copies().len(), 1);
    }

    #[test]
    fn a_recovering_copy_gets_operations_only_after_its_recovery_started() {
        let tracker = active(&["a"], &["b"]);
        assert!(tracker.targets().recovering.is_empty());
        let epoch = tracker.add_recovering_target(&node("b")).expect("add");
        assert_eq!(tracker.targets().recovering, vec![node("b")]);
        assert!(tracker.writes_before_have_ended(epoch));
        // Adding it again keeps the epoch of the first time.
        assert_eq!(
            tracker.add_recovering_target(&node("b")).expect("add"),
            epoch
        );
        tracker.cancel_recovering_target(&node("b"));
        assert!(tracker.targets().recovering.is_empty());
        assert!(tracker.add_recovering_target(&node("c")).is_err());
    }

    /// The order that recovery relies on, played by hand: a write that began before the target
    /// was added holds the source back; a write that began after it sees the target.
    #[test]
    fn recovery_waits_for_the_writes_that_may_have_missed_the_target() {
        let tracker = active(&["a"], &["b"]);
        let early = tracker.begin_write(Duration::ZERO).expect("early write");
        // The early write did its local write and has not read the set of copies yet.
        let epoch = tracker.add_recovering_target(&node("b")).expect("add");
        assert!(
            !tracker.writes_before_have_ended(epoch),
            "the source must not open while the early write runs"
        );
        let late = tracker.begin_write(Duration::ZERO).expect("late write");
        assert!(late.epoch() >= epoch);
        // The late write reads the set after the target was added: it sees it.
        assert_eq!(tracker.targets().recovering, vec![node("b")]);
        // The late write does not hold the source back.
        drop(early);
        assert!(tracker.writes_before_have_ended(epoch));
        drop(late);
    }

    #[test]
    fn blocked_writes_wait_until_the_block_is_dropped() {
        let tracker = active(&["a"], &[]);
        let block = tracker.block_writes();
        assert_eq!(
            tracker.begin_write(Duration::ZERO).unwrap_err(),
            TrackerRefusal::NotActive(Phase::Active)
        );
        drop(block);
        assert!(tracker.begin_write(Duration::ZERO).is_ok());
    }

    #[test]
    fn a_suspended_primary_promotes_again_with_the_next_state() {
        let tracker = active(&["a", "b"], &[]);
        tracker.suspend();
        assert_eq!(tracker.phase(), Phase::Suspended);
        assert_eq!(
            tracker.begin_write(Duration::ZERO).unwrap_err(),
            TrackerRefusal::NotActive(Phase::Suspended)
        );
        // The state it already had does not end the suspension.
        assert_eq!(
            tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 5),
            StateEffect::Unchanged
        );
        assert_eq!(
            tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 6),
            StateEffect::NeedsPromotion { term: 2 }
        );
    }

    #[test]
    fn a_new_primary_elsewhere_deposes_the_node() {
        let tracker = active(&["a", "b"], &[]);
        assert_eq!(
            tracker.apply_state(&alloc(3, "b", &["b"], &["a"]), 6),
            StateEffect::Deposed
        );
        assert_eq!(
            tracker.begin_write(Duration::ZERO).unwrap_err(),
            TrackerRefusal::NotPrimary
        );
        assert!(tracker.targets().in_sync.is_empty());
    }

    #[test]
    fn a_restarted_primary_promotes_again_in_the_term_it_had() {
        // The tracker lives in memory only: after a restart it starts Idle while the state
        // still names the node primary for the same term.
        let tracker = ShardTracker::new(uuid(), "logs", node("a"));
        assert_eq!(
            tracker.apply_state(&alloc(4, "a", &["a", "b"], &[]), 30),
            StateEffect::NeedsPromotion { term: 4 }
        );
        assert_eq!(tracker.phase(), Phase::Promoting);
    }

    #[test]
    fn a_write_in_flight_when_the_node_is_deposed_ends_normally_and_no_new_one_starts() {
        let tracker = active(&["a", "b"], &[]);
        let guard = tracker.begin_write(Duration::ZERO).expect("write");
        assert_eq!(
            tracker.apply_state(&alloc(3, "b", &["b", "a"], &[]), 6),
            StateEffect::Deposed
        );
        assert_eq!(tracker.writes_in_flight(), 1);
        assert_eq!(
            tracker.begin_write(Duration::ZERO).unwrap_err(),
            TrackerRefusal::NotPrimary
        );
        // The write that runs sees that the tracker is not active any more.
        assert_ne!(tracker.phase(), Phase::Active);
        drop(guard);
        assert_eq!(tracker.writes_in_flight(), 0);
    }

    #[test]
    fn a_copy_that_started_moves_from_recovering_to_in_sync_keeping_its_checkpoint() {
        let tracker = active(&["a"], &["b"]);
        tracker.add_recovering_target(&node("b")).expect("add");
        tracker.record_checkpoint(&node("b"), 9);
        tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 6);
        assert_eq!(tracker.in_sync_copies(), vec![(node("b"), 9)]);
        assert!(tracker.recovering_copies().is_empty());
    }

    #[test]
    fn trackers_follow_the_state_and_drop_deleted_indices() {
        let trackers = Trackers::new(node("a"));
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let index = IndexUuid::from_bytes([9; 16]);
        state = state
            .apply_delta_pure(quorix_common::ClusterStateDelta::CreateIndex {
                uuid: index,
                name: "logs".to_owned(),
                settings: quorix_common::IndexSettings::default(),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create")
            .next_state;
        // No node is registered, so nothing is primary here.
        let key = ShardKey::whole(index);
        assert!(trackers.apply_state(&state).is_empty());
        assert!(trackers.get(&key).is_none());
        let tracker = trackers.get_or_create(key, "logs");
        assert_eq!(tracker.name(), "logs");
        assert!(trackers.get(&key).is_some());
        let empty = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        trackers.apply_state(&empty);
        assert!(trackers.get(&key).is_none());
    }

    #[test]
    fn shards_of_one_index_track_primaries_terms_and_checkpoints_independently() {
        let index = uuid();
        let s0 = ShardKey::new(index, 0);
        let s1 = ShardKey::new(index, 1);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let meta = std::sync::Arc::new(quorix_common::IndexMetadata {
            uuid: index,
            name: "split".to_owned(),
            settings: quorix_common::IndexSettings::new(2, 1),
            mapping: Default::default(),
            shards: std::sync::Arc::from([]),
            allocation: alloc(1, "a", &["a", "b"], &[]),
            shard_allocations: vec![alloc(1, "b", &["b", "a"], &[])],
        });
        std::sync::Arc::make_mut(&mut state.indices).insert(index, meta);
        std::sync::Arc::make_mut(&mut state.indices_by_name).insert("split".to_owned(), index);
        state.state_version = 1;

        let trackers_a = Trackers::new(node("a"));
        let trackers_b = Trackers::new(node("b"));
        let eff_a = trackers_a.apply_state(&state);
        let eff_b = trackers_b.apply_state(&state);
        assert_eq!(eff_a.len(), 1);
        assert_eq!(eff_a[0].0.key(), s0);
        assert_eq!(eff_a[0].1, StateEffect::NeedsPromotion { term: 1 });
        assert_eq!(eff_b.len(), 1);
        assert_eq!(eff_b[0].0.key(), s1);
        assert_eq!(eff_b[0].1, StateEffect::NeedsPromotion { term: 1 });

        let t0 = trackers_a.get(&s0).expect("s0");
        t0.activate(1, &alloc(1, "a", &["a", "b"], &[]), 1, 5, 5)
            .expect("activate s0");
        let t1 = trackers_b.get(&s1).expect("s1");
        t1.activate(1, &alloc(1, "b", &["b", "a"], &[]), 1, 20, 20)
            .expect("activate s1");

        // Blocking writes on shard 0 does not block writes on shard 1.
        let block0 = t0.block_writes();
        assert!(t0.begin_write(Duration::ZERO).is_err());
        assert!(t1.begin_write(Duration::ZERO).is_ok());
        drop(block0);

        // Promoting shard 0 on node b raises only shard 0's term; shard 1 stays term 1.
        let mut next = state.clone();
        let meta = std::sync::Arc::make_mut(
            std::sync::Arc::make_mut(&mut next.indices)
                .get_mut(&index)
                .expect("meta"),
        );
        meta.allocation = alloc(2, "b", &["b", "c"], &[]);
        next.state_version = 2;

        let eff_a = trackers_a.apply_state(&next);
        assert_eq!(eff_a[0].0.key(), s0);
        assert_eq!(eff_a[0].1, StateEffect::Deposed);
        let eff_b = trackers_b.apply_state(&next);
        let s0_eff = eff_b.iter().find(|(t, _)| t.key() == s0).expect("s0").1;
        let s1_eff = eff_b.iter().find(|(t, _)| t.key() == s1).expect("s1").1;
        assert_eq!(s0_eff, StateEffect::NeedsPromotion { term: 2 });
        assert_eq!(
            s1_eff,
            StateEffect::Updated {
                global_checkpoint: None
            }
        );
        assert_eq!(t1.term(), 1);
    }

    #[test]
    fn losing_a_node_removes_only_its_copies_per_shard() {
        let index = uuid();
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let node_desc = |name: &str| quorix_common::ClusterNode {
            id: node(name),
            raft_id: quorix_common::ClusterNode::raft_id_for(&node(name)),
            name: name.to_owned(),
            control_addr: format!("{name}:9300"),
            data_addr: format!("{name}:9301"),
            http_addr: format!("{name}:9200"),
            roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
            version: "3.10.1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: quorix_common::SHARD_PLACEMENT_VERSION,
            process_id: format!("{name}-1"),
        };
        for name in ["a", "b", "c"] {
            state = state
                .apply_delta_pure(quorix_common::ClusterStateDelta::NodeJoined {
                    node: node_desc(name),
                })
                .expect("join")
                .next_state;
        }
        state = state
            .apply_delta_pure(quorix_common::ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::PLACEMENT_VERSION,
                nodes: vec![node("a"), node("b"), node("c")],
            })
            .expect("v1")
            .next_state;
        for name in ["a", "b", "c"] {
            state = state
                .apply_delta_pure(quorix_common::ClusterStateDelta::NodeJoined {
                    node: node_desc(name),
                })
                .expect("rejoin")
                .next_state;
        }
        state = state
            .apply_delta_pure(quorix_common::ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::SHARD_PLACEMENT_VERSION,
                nodes: vec![node("a"), node("b"), node("c")],
            })
            .expect("v2")
            .next_state;
        let meta = std::sync::Arc::new(quorix_common::IndexMetadata {
            uuid: index,
            name: "split".to_owned(),
            settings: quorix_common::IndexSettings::new(2, 1),
            mapping: Default::default(),
            shards: std::sync::Arc::from([]),
            allocation: IndexAllocation {
                wanted: vec![node("a"), node("b")],
                ..alloc(1, "a", &["a", "b"], &[])
            },
            shard_allocations: vec![IndexAllocation {
                wanted: vec![node("b"), node("c")],
                ..alloc(1, "c", &["c", "b"], &[])
            }],
        });
        std::sync::Arc::make_mut(&mut state.indices).insert(index, meta);
        state.state_version += 1;

        let after = state
            .apply_delta_pure(quorix_common::ClusterStateDelta::NodeLeft { node_id: node("a") })
            .expect("leave a")
            .next_state;
        let meta = after.index_by_uuid(&index).expect("meta");
        assert_eq!(meta.allocation.primary, Some(node("b")));
        assert_eq!(meta.allocation.primary_term, 2);
        assert_eq!(meta.allocation.in_sync, vec![node("b")]);
        // Shard 1 did not live on node a: untouched.
        assert_eq!(meta.shard_allocations[0].primary, Some(node("c")));
        assert_eq!(meta.shard_allocations[0].primary_term, 1);
        assert_eq!(
            meta.shard_allocations[0].in_sync,
            vec![node("c"), node("b")]
        );
    }

    #[test]
    fn global_checkpoint_does_not_rise_while_not_active() {
        let tracker = ShardTracker::new(IndexUuid::from_bytes([9; 16]), "ta", node("a"));
        let term1 = alloc(1, "a", &["a", "b"], &[]);
        tracker.apply_state(&term1, 1);
        tracker.activate(1, &term1, 1, 10, 10).expect("activate 1");
        tracker.record_checkpoint(&node("b"), 10);
        assert_eq!(tracker.global_checkpoint(), 10);

        // Entering Promoting clears `in_sync`; lingering writes or reports must not advance
        // the global checkpoint past what copy `b` holds.
        let term2 = alloc(2, "a", &["a", "b"], &[]);
        assert_eq!(
            tracker.apply_state(&term2, 2),
            StateEffect::NeedsPromotion { term: 2 }
        );
        assert_eq!(tracker.phase(), Phase::Promoting);
        assert_eq!(tracker.record_primary_checkpoint(15), None);
        assert_eq!(tracker.record_checkpoint(&node("b"), 15), None);
        assert_eq!(tracker.mark_failed(&node("b"), 2), None);
        assert_eq!(tracker.global_checkpoint(), 10);

        // Activating term 2 with `b` still at 10 keeps `b` in sync and global at 10.
        tracker.activate(2, &term2, 2, 15, 10).expect("activate 2");
        assert_eq!(tracker.record_checkpoint(&node("b"), 10), None);
        assert_eq!(tracker.global_checkpoint(), 10);
        assert_eq!(tracker.in_sync_copies(), vec![(node("b"), 10)]);

        // Suspended and Idle must not raise global either.
        tracker.suspend();
        assert_eq!(tracker.phase(), Phase::Suspended);
        assert_eq!(tracker.record_primary_checkpoint(20), None);
        assert_eq!(tracker.record_checkpoint(&node("b"), 20), None);
        assert_eq!(tracker.mark_failed(&node("b"), 3), None);
        assert_eq!(tracker.global_checkpoint(), 10);

        tracker.retire();
        assert_eq!(tracker.phase(), Phase::Idle);
        assert_eq!(tracker.record_primary_checkpoint(25), None);
        assert_eq!(tracker.global_checkpoint(), 10);
    }

    #[test]
    fn stale_mark_failed_does_not_evict_recovered_copy_or_reset_started_recovery() {
        let tracker = active(&["a", "b"], &[]);
        tracker.record_primary_checkpoint(20);
        // CopyStarted already moved `b` back into `in_sync` at state_version 8.
        tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 8);
        assert_eq!(tracker.mark_failed(&node("b"), 7), None);
        assert_eq!(tracker.in_sync_copies(), vec![(node("b"), NO_CHECKPOINT)]);
        assert_eq!(tracker.global_checkpoint(), 10);

        // At equal state_version (7), a stale failure must not reset a Started/joining recovery.
        let rec = active(&["a"], &["b"]);
        rec.apply_state(&alloc(2, "a", &["a"], &["b"]), 7);
        rec.add_recovering_target(&node("b")).expect("start");
        rec.record_checkpoint(&node("b"), 14);
        assert!(rec.begin_join(&node("b"), 2));
        assert_eq!(rec.mark_failed(&node("b"), 7), None);
        let recovering = rec.recovering_copies();
        assert_eq!(recovering.len(), 1);
        assert_eq!(recovering[0].0, node("b"));
        assert_eq!(recovering[0].1.phase, RecoveryPhase::Started);
        assert_eq!(recovering[0].1.local_checkpoint, 14);
        assert_eq!(rec.targets().joining, vec![node("b")]);
    }

    #[test]
    fn stale_failure_committed_preserves_version_and_requests_retry_when_behind() {
        let tracker = active(&["a", "b"], &[]);
        tracker.record_primary_checkpoint(20);
        // Concrete failed version is never overwritten by a later/stale commit report.
        assert_eq!(tracker.mark_failed(&node("b"), 9), Some(20));
        assert!(tracker.failure_committed(&node("b"), 7));
        assert!(!tracker.targets().in_sync.contains(&node("b")));
        // State version 8 is still below the recorded concrete version 9.
        tracker.apply_state(&alloc(2, "a", &["a", "b"], &[]), 8);
        assert!(!tracker.targets().in_sync.contains(&node("b")));

        // With `u64::MAX` held out of `in_sync`, a stale committed version returns false and
        // leaves `u64::MAX` intact so the caller retries while `b` is still listed in sync.
        let retry = active(&["a", "b"], &[]);
        retry.record_primary_checkpoint(20);
        assert_eq!(retry.mark_failed(&node("b"), u64::MAX), Some(20));
        retry.apply_state(&alloc(2, "a", &["a", "b"], &[]), 8);
        assert!(!retry.failure_committed(&node("b"), 7));
        assert!(!retry.failure_committed(&node("b"), 8));
        assert!(!retry.targets().in_sync.contains(&node("b")));
        assert!(retry.failure_committed(&node("b"), 9));
        // Version 9 clears the held failure once applied.
        retry.apply_state(&alloc(2, "a", &["a", "b"], &[]), 9);
        assert!(retry.targets().in_sync.contains(&node("b")));
    }
}
