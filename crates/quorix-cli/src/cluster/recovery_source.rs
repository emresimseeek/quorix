//! The primary's side of a recovery: it serves the files of one pinned commit to a copy that
//! is recovered and decides when that copy is in sync.
//!
//! Order of `recovery.start` (why no operation is missed). A write reads the set of copies it
//! sends to AFTER its local write. The target is added to that set first, which raises the epoch
//! of the tracker; a write that began under an older epoch may have read the set without the
//! target, but it is part of the local commit once every such write has ended, and the commit is
//! opened only then. A write of the new epoch reads the set after the target was added and sends
//! it to the target, which buffers it. The proof is in [`super::tracker`]; the test of the wait
//! is in this file.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant as StdInstant};

use quorix_common::{
    ClusterState, ClusterStateDelta, IndexUuid, NodeId, OsRng, QuorixError, QuorixResult,
    ReplicationFault, ShardKey,
};
use quorix_http::{RecoverySource, SingleNodeEngine};
use tokio::time::{Instant, timeout_at};

use super::core::ClusterCore;
use super::engine_port::ShardEngineOps;
use super::recovery::SOURCE_IDLE_EXPIRY;
use super::repl_calls::{call_apply, call_checkpoints};
use super::repl_wire::{
    ApplyRequest, CheckpointsRequest, FileRef, IndexRef, MAX_READ_BYTES, RecoveryFinalizeReply,
    RecoveryFinalizeRequest, RecoveryReadReply, RecoveryReadRequest, RecoveryReleaseReply,
    RecoveryReleaseRequest, RecoveryStartReply, RecoveryStartRequest, index_ref_for_placement,
    require_shard_for_placement,
};
use super::tracker::{
    NO_CHECKPOINT, Phase, RecoveryPhase, ShardTracker, TrackerRefusal, Trackers, WriteBlock,
};

/// Sources a node serves at the same time, at most.
const MAX_SOURCES: usize = 256;
/// Longest a recovery keeps new writes out while it waits for the writes in flight, and for the
/// checkpoint of the copy.
const WRITE_BLOCK_LIMIT: Duration = Duration::from_secs(10);

/// What a finalize decides from the checkpoints, with writes blocked and none in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CatchUp {
    /// The copy has every operation the primary has.
    Ready,
    /// The copy lacks operations: it has to fetch up to `needed` and ask again.
    Behind {
        /// Checkpoint the copy has to reach.
        needed: i64,
    },
}

/// A copy joins the in-sync set only when its local checkpoint is the local checkpoint of the
/// primary: with no write in flight every acknowledged operation is at or below it, so the copy
/// then holds all of them and no later global checkpoint can stall on a gap that only this copy
/// has.
pub(super) fn judge(copy_local: i64, primary_local: i64) -> CatchUp {
    if copy_local >= primary_local {
        CatchUp::Ready
    } else {
        CatchUp::Behind {
            needed: primary_local,
        }
    }
}

/// Why a handle does not work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Gone {
    /// No source has this handle (released, expired or never made).
    Unknown,
    /// The primary no longer serves this recovery (term, phase or the copy left the state).
    Invalid,
}

struct Entry<T> {
    key: ShardKey,
    term: u64,
    target: NodeId,
    tracker: Arc<ShardTracker>,
    data: T,
    last_used: StdInstant,
}

impl<T> Entry<T> {
    /// The primary of the handle still serves it: same term, writing, and the copy is still
    /// recovering in the `Started` phase (receiving live operations).
    fn serves(&self) -> bool {
        self.tracker.phase() == Phase::Active
            && self.tracker.term() == self.term
            && self
                .tracker
                .recovering_copies()
                .iter()
                .any(|(node, copy)| *node == self.target && copy.phase == RecoveryPhase::Started)
    }
}

/// What a call needs from a live source.
pub(super) struct Live<T> {
    pub data: T,
    pub key: ShardKey,
    pub term: u64,
    pub target: NodeId,
    pub tracker: Arc<ShardTracker>,
}

/// The sources of a node, by handle.
pub(super) struct Sources<T> {
    table: Arc<Mutex<HashMap<[u8; 16], Entry<T>>>>,
}

impl<T> Clone for Sources<T> {
    fn clone(&self) -> Self {
        Self {
            table: Arc::clone(&self.table),
        }
    }
}

impl<T: Clone> Sources<T> {
    pub(super) fn new() -> Self {
        Self {
            table: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<[u8; 16], Entry<T>>> {
        self.table.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Number of sources.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.lock().len()
    }

    /// Keeps `data` under a new handle. A source that the same shard copy had before is released:
    /// the copy starts again.
    pub(super) fn register(
        &self,
        key: ShardKey,
        term: u64,
        target: NodeId,
        tracker: Arc<ShardTracker>,
        data: T,
        now: StdInstant,
    ) -> QuorixResult<[u8; 16]> {
        let mut table = self.lock();
        table.retain(|_, entry| !(entry.key == key && entry.target == target));
        if table.len() >= MAX_SOURCES {
            return Err(QuorixError::RejectedExecution {
                reason: format!("this node serves {MAX_SOURCES} recoveries already"),
            });
        }
        let id = *IndexUuid::generate(&mut OsRng::new()).as_bytes();
        table.insert(
            id,
            Entry {
                key,
                term,
                target,
                tracker,
                data,
                last_used: now,
            },
        );
        Ok(id)
    }

    /// The source of `id`, marked as used. A source that the primary no longer serves is removed
    /// (and its copy leaves the set of copies that writes go to).
    pub(super) fn touch(&self, id: &[u8], now: StdInstant) -> Result<Live<T>, Gone> {
        let Ok(handle) = <[u8; 16]>::try_from(id) else {
            return Err(Gone::Unknown);
        };
        let mut table = self.lock();
        let Some(entry) = table.get_mut(&handle) else {
            return Err(Gone::Unknown);
        };
        if !entry.serves() {
            if let Some(gone) = table.remove(&handle) {
                gone.tracker.cancel_recovering_target(&gone.target);
            }
            return Err(Gone::Invalid);
        }
        entry.last_used = now;
        Ok(Live {
            data: entry.data.clone(),
            key: entry.key,
            term: entry.term,
            target: entry.target.clone(),
            tracker: Arc::clone(&entry.tracker),
        })
    }

    /// Whether the source of `id` serves the copy on `caller`. A node may use only the handle of
    /// its own recovery, so one node cannot read, finish or end the recovery of another.
    pub(super) fn is_for(&self, id: &[u8], caller: &NodeId) -> bool {
        let Ok(key) = <[u8; 16]>::try_from(id) else {
            return false;
        };
        self.lock()
            .get(&key)
            .is_some_and(|entry| entry.target == *caller)
    }

    /// [`Self::touch`] for the node the source serves; any other caller sees no such source.
    pub(super) fn touch_for(
        &self,
        id: &[u8],
        caller: &NodeId,
        now: StdInstant,
    ) -> Result<Live<T>, Gone> {
        if !self.is_for(id, caller) {
            return Err(Gone::Unknown);
        }
        self.touch(id, now)
    }

    /// Releases the source of `id`; `failed` takes its copy out of the set that writes go to.
    pub(super) fn release(&self, id: &[u8], failed: bool) {
        let Ok(key) = <[u8; 16]>::try_from(id) else {
            return;
        };
        let removed = self.lock().remove(&key);
        if let Some(entry) = removed
            && failed
        {
            entry.tracker.cancel_recovering_target(&entry.target);
        }
    }

    /// Removes the sources that were idle for `idle` or that the primary no longer serves.
    /// Returns the next moment a source can expire.
    pub(super) fn sweep(&self, now: StdInstant, idle: Duration) -> Option<StdInstant> {
        let mut dropped = Vec::new();
        let next = {
            let mut table = self.lock();
            table.retain(|_, entry| {
                let alive = now.saturating_duration_since(entry.last_used) < idle && entry.serves();
                if !alive {
                    dropped.push((Arc::clone(&entry.tracker), entry.target.clone()));
                }
                alive
            });
            table.values().map(|entry| entry.last_used + idle).min()
        };
        for (tracker, target) in dropped {
            tracker.cancel_recovering_target(&target);
        }
        next
    }
}

/// `major.minor.patch` of a node version; `None` when it does not start like that.
fn release_of(version: &str) -> Option<[u64; 3]> {
    let core = version.split(['-', '+']).next()?;
    let mut parts = core.split('.').map(|part| part.parse::<u64>().ok());
    Some([parts.next()??, parts.next()??, parts.next()??])
}

/// Whether a node of `reader` can open the files that a node of `writer` made. An older version
/// may not know their format; it would also fail to start with them later.
fn reads_files_of(reader: &str, writer: &str) -> bool {
    match (release_of(reader), release_of(writer)) {
        (Some(reader), Some(writer)) => reader >= writer,
        _ => true,
    }
}

fn timeout_error(what: &str) -> QuorixError {
    QuorixError::Timeout {
        reason: format!("timed out while {what}"),
    }
}

fn shard_of(index: Option<&IndexRef>) -> QuorixResult<(ShardKey, String)> {
    let index = index.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "the message names no index".to_owned(),
    })?;
    let key = index
        .shard_key()
        .map_err(|err| QuorixError::IllegalArgument {
            reason: err.to_string(),
        })?;
    Ok((key, index.name.clone()))
}

fn not_primary(index: &str) -> QuorixError {
    TrackerRefusal::NotPrimary.into_error(index)
}

fn gone_error(gone: Gone, index: &str) -> QuorixError {
    match gone {
        Gone::Unknown => QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            reason: format!("no recovery of [{index}] is served under this handle"),
        },
        Gone::Invalid => QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            reason: format!("this node no longer serves the recovery of [{index}]"),
        },
    }
}

/// Waits until no write of an epoch below `epoch` is in flight.
pub(super) async fn wait_for_writes_before(
    tracker: &ShardTracker,
    epoch: u64,
    deadline: Instant,
) -> QuorixResult<()> {
    let mut changes = tracker.subscribe();
    loop {
        if tracker.writes_before_have_ended(epoch) {
            return Ok(());
        }
        match timeout_at(deadline, changes.changed()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                return Err(QuorixError::ServiceUnavailable {
                    reason: "the tracker of the index is gone".to_owned(),
                });
            }
            Err(_) => return Err(timeout_error("waiting for the writes in flight to end")),
        }
    }
}

/// Waits until no write at all is in flight (new ones are kept out by the caller).
pub(super) async fn wait_for_no_writes(tracker: &ShardTracker, deadline: Instant) -> bool {
    let mut changes = tracker.subscribe();
    loop {
        if tracker.writes_in_flight() == 0 {
            return true;
        }
        match timeout_at(deadline, changes.changed()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => return false,
        }
    }
}

/// The listing of the recovering copy of `target` that a `CopyStarted` reports for.
pub(super) fn recovery_id_of(state: &ClusterState, key: ShardKey, target: &NodeId) -> Option<u64> {
    let meta = state.index_by_uuid(&key.uuid)?;
    meta.unit_allocation(key.shard)?
        .recovery_ids
        .get(target)
        .copied()
}

/// Runs `commit`, the proposal of `CopyStarted` for `target`, while writes are blocked, and
/// keeps them blocked until the tracker counts the copy as in sync: a write before that could
/// miss the copy and still be acknowledged. When `limit` comes first, or the result of the
/// commit is unknown, the block ends and every write needs the copy until the state settles it
/// (see [`ShardTracker::begin_join`]).
async fn commit_join(
    tracker: &ShardTracker,
    target: &NodeId,
    term: u64,
    block: WriteBlock,
    limit: Instant,
    commit: impl Future<Output = QuorixResult<()>>,
) -> QuorixResult<()> {
    if !tracker.begin_join(target, term) {
        return Err(not_primary(tracker.name()));
    }
    if let Err(err) = commit.await {
        // Only a definite refusal guarantees the proposal cannot commit; unknown outcomes keep
        // `target` in `joining` so writes and checkpoints stay guarded.
        if matches!(err, QuorixError::VersionConflict { .. }) {
            tracker.end_join(target, term);
        }
        return Err(err);
    }
    let mut changes = tracker.subscribe();
    while tracker.awaits_join(target, term) {
        if !matches!(timeout_at(limit, changes.changed()).await, Ok(Ok(()))) {
            break;
        }
    }
    drop(block);
    Ok(())
}

/// The sources that this node serves, keyed by recovery handle.
pub struct RecoveryService {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
    sources: Sources<Arc<RecoverySource>>,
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
            sources: Sources::new(),
        })
    }

    /// Releases the sources that are idle for [`SOURCE_IDLE_EXPIRY`] or whose term is over.
    /// Every call of the service does this first; a source also watches its own expiry.
    pub fn expire_sources(&self) {
        self.sources.sweep(StdInstant::now(), SOURCE_IDLE_EXPIRY);
    }

    /// Ends the source of `id` when it idles for too long or the primary stops serving it, with
    /// no timer for sources that do not exist.
    fn watch(&self, id: [u8; 16]) {
        let sources = self.sources.clone();
        let mut versions = self.core.raft.subscribe_state_version();
        tokio::spawn(async move {
            loop {
                let now = StdInstant::now();
                let earliest = sources.sweep(now, SOURCE_IDLE_EXPIRY);
                if sources.lock().get(&id).is_none() {
                    return;
                }
                let wait =
                    earliest.map_or(SOURCE_IDLE_EXPIRY, |at| at.saturating_duration_since(now));
                tokio::select! {
                    () = tokio::time::sleep(wait) => {}
                    changed = versions.changed() => {
                        if changed.is_err() {
                            return;
                        }
                    }
                }
            }
        });
    }

    /// `recovery.start`.
    pub async fn start(
        &self,
        request: RecoveryStartRequest,
        deadline: Instant,
        caller: &NodeId,
    ) -> QuorixResult<RecoveryStartReply> {
        self.expire_sources();
        let (key, name) = shard_of(request.index.as_ref())?;
        require_shard_for_placement(key, &name, self.core.state().placement_version)?;
        let target = NodeId::new(request.target)?;
        if target != *caller {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "node [{caller}] asked for the recovery of a copy on node [{target}]"
                ),
            });
        }
        let tracker = self.trackers.get(&key).ok_or_else(|| not_primary(&name))?;
        if tracker.phase() != Phase::Active {
            return Err(TrackerRefusal::NotActive(tracker.phase()).into_error(&name));
        }
        let term = tracker.term();
        if request.primary_term < term {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::StalePrimaryTerm {
                    known: term,
                    got: request.primary_term,
                },
                reason: format!(
                    "the recovery of [{name}] was asked for primary term [{}], the primary serves [{term}]",
                    request.primary_term
                ),
            });
        }
        if request.primary_term > term {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: format!(
                    "this node serves primary term [{term}] of [{name}], the copy asked for [{}]",
                    request.primary_term
                ),
            });
        }
        // During a rolling upgrade a copy waits until its node is upgraded too.
        let own = env!("CARGO_PKG_VERSION");
        if let Some(node) = self.core.state().node(&target)
            && !reads_files_of(&node.version, own)
        {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "node [{}] runs version [{}] and cannot read the files of [{name}] from version [{own}]; the copy starts when the node is upgraded",
                    node.name, node.version
                ),
            });
        }
        // The target first, then the wait, then the commit: see the module text.
        let epoch = tracker
            .add_recovering_target(&target)
            .map_err(|refusal| refusal.into_error(&name))?;
        let opened = self.open_source(&tracker, key, epoch, deadline).await;
        let source = match opened {
            Ok(source) => source,
            Err(err) => {
                tracker.cancel_recovering_target(&target);
                return Err(err);
            }
        };
        let source = Arc::new(source);
        let reply = RecoveryStartReply {
            recovery_id: Vec::new(),
            commit: source.commit.clone(),
            files: source.files.iter().map(FileRef::from).collect(),
            committed_seq_no: source.committed_seq_no,
            max_seq_no: source.max_seq_no,
            local_checkpoint: source.local_checkpoint,
            primary_term: term,
            fault: None,
        };
        let id = self.sources.register(
            key,
            term,
            target.clone(),
            Arc::clone(&tracker),
            source,
            StdInstant::now(),
        );
        let id = match id {
            Ok(id) => id,
            Err(err) => {
                tracker.cancel_recovering_target(&target);
                return Err(err);
            }
        };
        // The primary may have changed while the commit was made.
        if self.sources.touch(&id, StdInstant::now()).is_err() {
            return Err(not_primary(&name));
        }
        self.watch(id);
        Ok(RecoveryStartReply {
            recovery_id: id.to_vec(),
            ..reply
        })
    }

    async fn open_source(
        &self,
        tracker: &Arc<ShardTracker>,
        key: ShardKey,
        epoch: u64,
        deadline: Instant,
    ) -> QuorixResult<RecoverySource> {
        wait_for_writes_before(tracker, epoch, deadline).await?;
        // Every write that did not see the target is over, so its operation is at or below this.
        let needed = self.engine.shard_checkpoints(key)?.max_seq_no;
        let first = self.commit_and_pin(key).await?;
        if first.committed_seq_no >= needed {
            return Ok(first);
        }
        // Writes that run meanwhile keep the claim of a commit below operations that the target
        // never got (their deletes are held back with newer ones). A second commit without
        // writes covers everything. It is short: the first one wrote the large part, and
        // keeping it pinned keeps the hashes of its files.
        let _block = tracker.block_writes();
        let limit = deadline.min(Instant::now() + WRITE_BLOCK_LIMIT);
        if !wait_for_no_writes(tracker, limit).await {
            return Err(timeout_error("waiting for the writes in flight to end"));
        }
        let needed = self.engine.shard_checkpoints(key)?.max_seq_no;
        let second = self.commit_and_pin(key).await?;
        drop(first);
        if second.committed_seq_no < needed {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "the commit of [{}] covers operations up to [{}], the index has [{needed}]",
                    tracker.name(),
                    second.committed_seq_no
                ),
            });
        }
        Ok(second)
    }

    async fn commit_and_pin(&self, key: ShardKey) -> QuorixResult<RecoverySource> {
        let engine = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || engine.shard_open_recovery_source(key))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("opening the source of a recovery failed: {err}"),
                caused_by: None,
            })?
    }

    /// `recovery.read`.
    pub async fn read(
        &self,
        request: RecoveryReadRequest,
        _deadline: Instant,
        caller: &NodeId,
    ) -> QuorixResult<RecoveryReadReply> {
        let live = self
            .sources
            .touch_for(&request.recovery_id, caller, StdInstant::now())
            .map_err(|gone| gone_error(gone, "the index"))?;
        let len = usize::try_from(request.len.min(MAX_READ_BYTES)).unwrap_or(0);
        let data = live.data;
        let name = request.name;
        let offset = request.offset;
        let bytes = tokio::task::spawn_blocking(move || data.read(&name, offset, len))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("reading a file of a recovery failed: {err}"),
                caused_by: None,
            })??;
        Ok(RecoveryReadReply {
            data: bytes,
            fault: None,
        })
    }

    /// `recovery.finalize`.
    pub async fn finalize(
        &self,
        request: RecoveryFinalizeRequest,
        deadline: Instant,
        caller: &NodeId,
    ) -> QuorixResult<RecoveryFinalizeReply> {
        let live = self
            .sources
            .touch_for(&request.recovery_id, caller, StdInstant::now())
            .map_err(|gone| gone_error(gone, "the index"))?;
        let name = live.tracker.name().to_owned();
        if request.primary_term != live.term {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::StalePrimaryTerm {
                    known: live.term,
                    got: request.primary_term,
                },
                reason: format!("the recovery of [{name}] runs in term [{}]", live.term),
            });
        }
        // New writes wait from the check until the copy is in the state: a write that failed
        // to reach the copy in between would cancel its recovery after the check and the copy
        // would join the set without that operation.
        let block = live.tracker.block_writes();
        let limit = deadline.min(Instant::now() + WRITE_BLOCK_LIMIT);
        let drained = wait_for_no_writes(&live.tracker, limit).await;
        let primary_local = self.engine.shard_checkpoints(live.key)?.local;
        let mut copy_local = request.local_checkpoint;
        if drained && copy_local < primary_local {
            // Writes reached the copy after it had sent its request, so it is asked again now
            // that none is in flight. Else a copy would never catch up with a steady writer.
            copy_local = self
                .ask_checkpoint(&live, limit)
                .await
                .unwrap_or(copy_local);
        }
        live.tracker.record_checkpoint(&live.target, copy_local);
        let verdict = if drained {
            judge(copy_local, primary_local)
        } else {
            CatchUp::Behind {
                needed: primary_local,
            }
        };
        if let CatchUp::Behind { needed } = verdict {
            drop(block);
            return Ok(RecoveryFinalizeReply {
                started: false,
                global_checkpoint: live.tracker.global_checkpoint(),
                needed_checkpoint: needed,
                fault: None,
            });
        }
        // Refresh the copy while writes are blocked and none is in flight so every acknowledged
        // operation is searchable on it before `CopyStarted` makes it visible to searches and
        // concurrent refreshes that skipped it while it was recovering.
        if let Err(err) = self.refresh_copy(&live, limit).await {
            drop(block);
            return Err(err);
        }
        let delta = ClusterStateDelta::CopyStarted {
            index_uuid: live.key.uuid,
            shard: live.key.shard,
            node_id: live.target.clone(),
            primary_term: live.term,
            recovery_id: recovery_id_of(&self.core.state(), live.key, &live.target),
        };
        let timeout = deadline
            .saturating_duration_since(Instant::now())
            .min(self.core.settings.manager_timeout)
            .max(Duration::from_millis(1));
        let commit = async {
            self.core
                .raft
                .apply_delta_at_leader(delta, &self.core.forwarder, timeout)
                .await
                .map(drop)
        };
        commit_join(&live.tracker, &live.target, live.term, block, limit, commit).await?;
        Ok(RecoveryFinalizeReply {
            started: true,
            global_checkpoint: live.tracker.global_checkpoint(),
            needed_checkpoint: NO_CHECKPOINT,
            fault: None,
        })
    }

    /// The local checkpoint of the copy that `live` serves; `None` when it does not answer.
    async fn ask_checkpoint(
        &self,
        live: &Live<Arc<RecoverySource>>,
        deadline: Instant,
    ) -> Option<i64> {
        let index = index_ref_for_placement(
            live.key,
            live.tracker.name(),
            self.core.state().placement_version,
        )
        .ok()?;
        let request = CheckpointsRequest {
            index: Some(index),
            primary_term: live.term,
            state_version: 0,
            sender: self.core.node_id.to_string(),
        };
        let timeout = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_millis(1));
        call_checkpoints(&self.core.network, &live.target, &request, timeout)
            .await
            .ok()
            .map(|reply| reply.local_checkpoint)
    }

    /// Sends an empty `replica.apply` with `refresh = true` to the recovering copy so every
    /// operation already applied there is visible before `CopyStarted` commits.
    async fn refresh_copy(
        &self,
        live: &Live<Arc<RecoverySource>>,
        deadline: Instant,
    ) -> QuorixResult<()> {
        let index = index_ref_for_placement(
            live.key,
            live.tracker.name(),
            self.core.state().placement_version,
        )?;
        let request = ApplyRequest {
            index: Some(index),
            primary_term: live.term,
            state_version: 0,
            global_checkpoint: -1,
            refresh: true,
            ops: Vec::new(),
            sender: self.core.node_id.to_string(),
            resync: false,
        };
        let timeout = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_millis(1));
        let reply = call_apply(&self.core.network, &live.target, &request, timeout)
            .await
            .map_err(super::repl_calls::CopyCallError::into_error)?;
        if reply.buffered {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "the copy of [{}] on [{}] is still buffering recovery operations",
                    live.tracker.name(),
                    live.target
                ),
            });
        }
        Ok(())
    }

    /// `recovery.release`.
    pub async fn release(
        &self,
        request: RecoveryReleaseRequest,
        _deadline: Instant,
        caller: &NodeId,
    ) -> QuorixResult<RecoveryReleaseReply> {
        if self.sources.is_for(&request.recovery_id, caller) {
            self.sources.release(&request.recovery_id, request.failed);
        }
        Ok(RecoveryReleaseReply { fault: None })
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::IndexAllocation;

    use super::*;

    fn node(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    fn uuid() -> IndexUuid {
        IndexUuid::generate(&mut OsRng::new())
    }

    /// A tracker that is the active primary `a` of an index with the copy `b` recovering.
    fn active_tracker(index: IndexUuid) -> Arc<ShardTracker> {
        let tracker = ShardTracker::new(index, "idx", node("a"));
        let allocation = IndexAllocation {
            primary_term: 2,
            primary: Some(node("a")),
            in_sync: vec![node("a")],
            recovering: vec![node("b")],
            ..IndexAllocation::default()
        };
        tracker.apply_state(&allocation, 1);
        tracker
            .activate(2, &allocation, 1, -1, -1)
            .expect("the tracker becomes active");
        tracker
    }

    #[test]
    fn files_go_to_nodes_of_the_same_or_a_newer_version() {
        assert!(reads_files_of("1.0.2", "1.0.2"));
        assert!(reads_files_of("1.0.10", "1.0.9"));
        assert!(!reads_files_of("1.0.1", "1.0.2"));
        assert!(!reads_files_of("1.9.9", "2.0.0-rc.1"));
        assert!(reads_files_of("custom", "1.0.2"));
    }

    #[test]
    fn a_copy_that_has_what_the_primary_has_is_ready() {
        assert_eq!(judge(10, 10), CatchUp::Ready);
        assert_eq!(judge(11, 10), CatchUp::Ready);
        assert_eq!(judge(-1, -1), CatchUp::Ready);
    }

    #[test]
    fn a_copy_behind_the_primary_is_told_where_to_get_to() {
        assert_eq!(judge(7, 10), CatchUp::Behind { needed: 10 });
        assert_eq!(judge(-1, 0), CatchUp::Behind { needed: 0 });
    }

    fn key_of(uuid: IndexUuid) -> ShardKey {
        ShardKey::whole(uuid)
    }

    #[test]
    fn a_handle_serves_while_the_primary_serves_it() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        let id = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 7, now)
            .expect("registered");
        let live = sources.touch(&id, now).expect("serves");
        assert_eq!(live.data, 7);
        assert_eq!(live.term, 2);
        // An unknown handle and a handle of the wrong length are unknown.
        assert_eq!(sources.touch(&[1u8; 16], now).err(), Some(Gone::Unknown));
        assert_eq!(sources.touch(&[1u8; 3], now).err(), Some(Gone::Unknown));
    }

    #[test]
    fn only_the_node_a_source_serves_may_use_its_handle() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        let id = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 7, now)
            .expect("registered");
        assert!(sources.is_for(&id, &node("b")));
        assert!(!sources.is_for(&id, &node("c")));
        assert!(!sources.is_for(&[1u8; 16], &node("b")));
        assert_eq!(
            sources.touch_for(&id, &node("c"), now).err(),
            Some(Gone::Unknown)
        );
        // The refused call neither used nor ended the source.
        assert_eq!(sources.len(), 1);
        assert_eq!(
            sources.touch_for(&id, &node("b"), now).expect("own").data,
            7
        );
    }

    #[test]
    fn a_handle_ends_when_the_copy_left_the_recovering_set() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        let id = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 7, now)
            .expect("registered");
        // The state moves the copy to in sync.
        let synced = IndexAllocation {
            primary_term: 2,
            primary: Some(node("a")),
            in_sync: vec![node("a"), node("b")],
            recovering: Vec::new(),
            ..IndexAllocation::default()
        };
        tracker.apply_state(&synced, 2);
        assert_eq!(sources.touch(&id, now).err(), Some(Gone::Invalid));
        assert_eq!(sources.len(), 0);
    }

    #[test]
    fn a_handle_ends_when_its_target_leaves_started_phase() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        let id = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 7, now)
            .expect("registered");
        assert!(sources.touch(&id, now).is_ok());
        // Cancelling moves the copy from Started back to Listed; the source must stop serving.
        tracker.cancel_recovering_target(&node("b"));
        assert_eq!(sources.touch(&id, now).err(), Some(Gone::Invalid));
        assert_eq!(sources.len(), 0);
    }

    #[test]
    fn a_handle_ends_when_the_term_moves_on() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        // The source was made for term 1 while the tracker serves term 2.
        let id = sources
            .register(key_of(index), 1, node("b"), Arc::clone(&tracker), 7, now)
            .expect("registered");
        assert_eq!(sources.touch(&id, now).err(), Some(Gone::Invalid));
    }

    #[test]
    fn a_source_that_idles_is_swept_and_its_copy_leaves_the_write_set() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let start = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 7, start)
            .expect("registered");
        assert_eq!(tracker.targets().recovering, vec![node("b")]);
        let idle = Duration::from_secs(300);
        // Just before the limit it stays, at the limit it goes.
        let next = sources.sweep(start + idle - Duration::from_secs(1), idle);
        assert_eq!(next, Some(start + idle));
        assert_eq!(sources.len(), 1);
        assert_eq!(sources.sweep(start + idle, idle), None);
        assert_eq!(sources.len(), 0);
        assert!(tracker.targets().recovering.is_empty());
    }

    #[test]
    fn a_new_start_of_the_same_copy_replaces_its_old_source() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        let first = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 1, now)
            .expect("registered");
        let second = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 2, now)
            .expect("registered");
        assert_eq!(sources.len(), 1);
        assert_eq!(sources.touch(&first, now).err(), Some(Gone::Unknown));
        assert_eq!(sources.touch(&second, now).ok().map(|l| l.data), Some(2));
    }

    #[test]
    fn same_target_recovers_two_shards_without_replacing_each_other() {
        let index = uuid();
        let s0 = ShardKey::new(index, 0);
        let s1 = ShardKey::new(index, 1);
        let t0 = ShardTracker::for_shard(s0, "idx", node("a"));
        let t1 = ShardTracker::for_shard(s1, "idx", node("a"));
        let allocation = IndexAllocation {
            primary_term: 2,
            primary: Some(node("a")),
            in_sync: vec![node("a")],
            recovering: vec![node("b")],
            ..IndexAllocation::default()
        };
        for t in [&t0, &t1] {
            t.apply_state(&allocation, 1);
            t.activate(2, &allocation, 1, -1, -1).expect("active");
            t.add_recovering_target(&node("b")).expect("target");
        }
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        let id0 = sources
            .register(s0, 2, node("b"), Arc::clone(&t0), 10, now)
            .expect("s0");
        let id1 = sources
            .register(s1, 2, node("b"), Arc::clone(&t1), 20, now)
            .expect("s1");
        assert_eq!(sources.len(), 2);
        sources.release(&id0, true);
        assert!(t0.targets().recovering.is_empty());
        assert_eq!(t1.targets().recovering, vec![node("b")]);
        assert_eq!(sources.touch(&id1, now).expect("s1 alive").data, 20);
        assert_eq!(sources.touch(&id0, now).err(), Some(Gone::Unknown));
    }

    #[test]
    fn a_failed_release_takes_the_copy_out_of_the_write_set_a_good_one_does_not() {
        let index = uuid();
        let tracker = active_tracker(index);
        let sources: Sources<u32> = Sources::new();
        let now = StdInstant::now();
        tracker.add_recovering_target(&node("b")).expect("added");
        let id = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 7, now)
            .expect("registered");
        sources.release(&id, false);
        assert_eq!(tracker.targets().recovering, vec![node("b")]);
        let id = sources
            .register(key_of(index), 2, node("b"), Arc::clone(&tracker), 7, now)
            .expect("registered");
        sources.release(&id, true);
        assert!(tracker.targets().recovering.is_empty());
    }

    #[tokio::test]
    async fn the_commit_is_opened_only_after_the_writes_that_began_before_the_target_ended() {
        let index = uuid();
        let tracker = active_tracker(index);
        // A write under the old epoch is in flight when the target is added.
        let old_write = tracker
            .begin_write(Duration::from_secs(60))
            .expect("a write begins");
        let epoch = tracker.add_recovering_target(&node("b")).expect("added");
        // A write of the new epoch does not hold the commit back: it reads the set after the
        // target was added, so the target gets it as a live operation.
        let new_write = tracker
            .begin_write(Duration::from_secs(60))
            .expect("a write begins");
        assert!(new_write.epoch() >= epoch);
        let waiting = {
            let tracker = Arc::clone(&tracker);
            tokio::spawn(async move {
                let deadline = Instant::now() + Duration::from_secs(60);
                wait_for_writes_before(&tracker, epoch, deadline).await
            })
        };
        // On the single thread of this test the task ran as far as it could: it is waiting for
        // the old write.
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        drop(old_write);
        waiting.await.expect("task").expect("the writes ended");
        assert!(tracker.writes_before_have_ended(epoch));
        // The write of the new epoch is still running and did not matter.
        assert_eq!(tracker.writes_in_flight(), 1);
        drop(new_write);
    }

    /// The state of [`active_tracker`] after the `CopyStarted` of `b`.
    fn joined_state() -> IndexAllocation {
        IndexAllocation {
            primary_term: 2,
            primary: Some(node("a")),
            in_sync: vec![node("a"), node("b")],
            recovering: Vec::new(),
            ..IndexAllocation::default()
        }
    }

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    #[tokio::test]
    async fn writes_stay_out_until_the_primary_counts_the_new_copy() {
        let tracker = active_tracker(uuid());
        tracker.add_recovering_target(&node("b")).expect("added");
        let block = tracker.block_writes();
        let finalize = {
            let tracker = Arc::clone(&tracker);
            tokio::spawn(async move {
                let committed = async { Ok(()) };
                commit_join(&tracker, &node("b"), 2, block, far(), committed).await
            })
        };
        // The commit is done, the state is not applied: a write now could miss the copy.
        tokio::task::yield_now().await;
        assert!(!finalize.is_finished());
        assert!(tracker.begin_write(Duration::ZERO).is_err());
        tracker.apply_state(&joined_state(), 2);
        finalize.await.expect("task").expect("committed");
        let write = tracker.begin_write(Duration::ZERO).expect("open again");
        assert_eq!(tracker.targets().in_sync, vec![node("b")]);
        assert!(tracker.targets().joining.is_empty());
        drop(write);
    }

    #[tokio::test]
    async fn a_copy_whose_commit_is_unknown_is_needed_by_every_write_until_the_state_says() {
        let tracker = active_tracker(uuid());
        tracker.add_recovering_target(&node("b")).expect("added");
        let block = tracker.block_writes();
        let unknown = async {
            Err(QuorixError::Timeout {
                reason: "unknown".to_owned(),
            })
        };
        let result = commit_join(&tracker, &node("b"), 2, block, far(), unknown).await;
        assert!(result.is_err());
        assert_eq!(tracker.targets().joining, vec![node("b")]);
        // A recovery that is given up does not take the copy out of the writes.
        tracker.cancel_recovering_target(&node("b"));
        assert_eq!(tracker.targets().recovering, vec![node("b")]);
        assert_eq!(tracker.targets().joining, vec![node("b")]);
        // Neither does a suspension: the proposal of this term can still be committed.
        tracker.suspend();
        let recovering = IndexAllocation {
            in_sync: vec![node("a")],
            recovering: vec![node("b")],
            ..joined_state()
        };
        tracker.apply_state(&recovering, 2);
        tracker
            .activate(2, &recovering, 2, -1, -1)
            .expect("active again");
        assert_eq!(tracker.targets().joining, vec![node("b")]);
        // A state without the copy settles it.
        let gone = IndexAllocation {
            recovering: Vec::new(),
            ..recovering
        };
        tracker.apply_state(&gone, 3);
        assert!(tracker.targets().joining.is_empty());
    }

    #[tokio::test]
    async fn a_block_that_runs_out_leaves_the_copy_needed() {
        let tracker = active_tracker(uuid());
        tracker.add_recovering_target(&node("b")).expect("added");
        let block = tracker.block_writes();
        let committed = async { Ok(()) };
        commit_join(&tracker, &node("b"), 2, block, Instant::now(), committed)
            .await
            .expect("committed");
        assert!(tracker.begin_write(Duration::ZERO).is_ok());
        assert_eq!(tracker.targets().joining, vec![node("b")]);
    }

    #[tokio::test]
    async fn a_primary_that_was_deposed_proposes_nothing() {
        let tracker = active_tracker(uuid());
        tracker.add_recovering_target(&node("b")).expect("added");
        let block = tracker.block_writes();
        let never = async { panic!("nothing is proposed") };
        let result = commit_join(&tracker, &node("b"), 1, block, far(), never).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn a_version_conflict_clears_joining_and_lets_the_global_checkpoint_rise() {
        let tracker = active_tracker(uuid());
        tracker.add_recovering_target(&node("b")).expect("added");
        tracker.record_checkpoint(&node("b"), 11);
        let block = tracker.block_writes();
        let refused = async {
            // While the proposal is active, `b` holds the global checkpoint at 11.
            tracker.record_primary_checkpoint(12);
            assert_eq!(tracker.global_checkpoint(), 11);
            Err(QuorixError::VersionConflict {
                index: "idx".to_owned(),
                index_uuid: None,
                shard: None,
                reason: "stale recovery id".to_owned(),
            })
        };
        let result = commit_join(&tracker, &node("b"), 2, block, far(), refused).await;
        assert!(matches!(result, Err(QuorixError::VersionConflict { .. })));
        assert!(tracker.targets().joining.is_empty());
        assert_eq!(tracker.global_checkpoint(), 12);
    }
}
