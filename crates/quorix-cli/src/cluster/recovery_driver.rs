//! The node that holds a copy that is recovered: it asks the primary for the files of a commit,
//! fetches what is missing, applies what happened meanwhile, and lets the primary decide that
//! the copy is in sync.
//!
//! One task per copy owns the whole life of its recovery, including the waits between tries, so
//! an idle node has no timer. A try that fails drops its new directory, tells the primary, and
//! starts again after a backoff as long as the state still wants the copy here.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use quorix_common::{
    ClusterState, IndexMetadata, NodeId, QuorixError, QuorixResult, ReplicationFault, ShardKey,
};
use quorix_http::{RecoveryFile, RecoveryTarget, ReplicatedOp, SingleNodeEngine};
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::{Instant, sleep, sleep_until, timeout};

use super::core::ClusterCore;
use super::engine_port::{EnginePort, ShardEngineOps};
use super::recovery::{
    BACKOFF_MAX, BACKOFF_MIN, RecoveryProgress, RecoverySettings, RecoveryStageKind,
};
use super::recovery_settings::LiveSettings;
use super::repl_calls::{
    CopyCallError, call_checkpoints, call_ops, call_recovery_finalize, call_recovery_read,
    call_recovery_release, call_recovery_start,
};
use super::repl_wire::{
    CheckpointsRequest, FaultKind, MAX_APPLY_BYTES, OpsRequest, RecoveryFinalizeRequest,
    RecoveryReadRequest, RecoveryReleaseRequest, RecoveryStartRequest, index_ref_for_placement,
    ops_from_wire,
};
use super::replica_apply::{ApplyJob, EngineApplier, Work, apply_with_state, blocking_with_state};

/// The primary needs time to commit: a start may take this long.
const START_TIMEOUT: Duration = Duration::from_secs(120);
/// One piece of a file.
const READ_TIMEOUT: Duration = Duration::from_secs(60);
/// A page of operations.
const OPS_TIMEOUT: Duration = Duration::from_secs(60);
/// The primary blocks writes for a moment and commits `CopyStarted` in a finalize.
const FINALIZE_TIMEOUT: Duration = Duration::from_secs(90);
/// Telling the primary that a recovery ended; nothing depends on the answer.
const RELEASE_TIMEOUT: Duration = Duration::from_secs(10);
/// A piece that cannot be read is asked for again this many times before the try fails.
const READ_TRIES: u32 = 3;
/// Rounds of "fetch what the primary has, ask again" before the try fails.
const FINALIZE_ROUNDS: u32 = 32;
/// Longest wait for the state to show a finished copy in sync.
const IN_SYNC_WAIT: Duration = Duration::from_secs(60);
/// Longest wait for a buffered operation whose mapping the node lacks.
const MAPPING_WAIT: Duration = Duration::from_secs(60);

/// The wait after a failure: doubles up to [`BACKOFF_MAX`].
fn next_backoff(current: Duration) -> Duration {
    current.saturating_mul(2).clamp(BACKOFF_MIN, BACKOFF_MAX)
}

/// Spreads bytes over time: every call returns the moment its bytes may go, so that all
/// recoveries of the node together stay at `rate` bytes per second.
struct Throttle {
    next_free: Mutex<Instant>,
}

impl Throttle {
    fn new() -> Self {
        Self {
            next_free: Mutex::new(Instant::now()),
        }
    }

    /// The moment from which `bytes` may be sent, given `now`; books the time they take.
    fn book(next_free: &mut Instant, now: Instant, bytes: u64, rate: u64) -> Instant {
        let start = (*next_free).max(now);
        let nanos = u128::from(bytes).saturating_mul(1_000_000_000) / u128::from(rate.max(1));
        let take = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
        *next_free = start.checked_add(take).unwrap_or(start);
        start
    }

    async fn pass(&self, bytes: u64, rate: Option<u64>) {
        let Some(rate) = rate else {
            return;
        };
        let start = {
            let mut next = self.next_free.lock().unwrap_or_else(|p| p.into_inner());
            Self::book(&mut next, Instant::now(), bytes, rate)
        };
        if start > Instant::now() {
            sleep_until(start).await;
        }
    }
}

/// Progress of one copy, shared with the readers of the progress.
struct Run {
    progress: Mutex<RecoveryProgress>,
}

impl Run {
    fn lock(&self) -> MutexGuard<'_, RecoveryProgress> {
        self.progress.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn stage(&self, stage: RecoveryStageKind) {
        self.lock().stage = stage;
    }

    fn snapshot(&self) -> RecoveryProgress {
        self.lock().clone()
    }
}

/// Counts a recovery against the limit of the node; gives the place back when dropped.
struct Slot {
    driver: Arc<RecoveryDriver>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.driver.active.fetch_sub(1, Ordering::AcqRel);
        self.driver.kicks.send_modify(|count| *count += 1);
    }
}

/// Why a try did not end well.
enum TryEnd {
    /// The state does not want the copy here any more (or the node shuts down).
    Gone,
    /// The try failed.
    Failed(QuorixError),
}

impl From<QuorixError> for TryEnd {
    fn from(err: QuorixError) -> Self {
        Self::Failed(err)
    }
}

impl From<CopyCallError> for TryEnd {
    fn from(err: CopyCallError) -> Self {
        Self::Failed(err.into_error())
    }
}

/// Everything one try knows about its copy.
struct Attempt {
    key: ShardKey,
    name: String,
    meta: Arc<IndexMetadata>,
    primary: NodeId,
    term: u64,
    run: Arc<Run>,
    /// Handle of the source on the primary, once it was given.
    recovery_id: Mutex<Option<Vec<u8>>>,
}

fn blocking_failed(err: &tokio::task::JoinError) -> QuorixError {
    QuorixError::Internal {
        reason: format!("a blocking step of a recovery failed: {err}"),
        caused_by: None,
    }
}

/// Starts and watches the recoveries of the copies this node must obtain.
pub struct RecoveryDriver {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub port: Arc<dyn EnginePort>,
    pub settings: RecoverySettings,
    runs: Mutex<HashMap<ShardKey, Arc<Run>>>,
    throttle: Throttle,
    active: AtomicUsize,
    kicks: watch::Sender<u64>,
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
        let (kicks, _) = watch::channel(0);
        Arc::new(Self {
            core,
            engine,
            port,
            settings,
            runs: Mutex::new(HashMap::new()),
            throttle: Throttle::new(),
            active: AtomicUsize::new(0),
            kicks,
        })
    }

    fn runs(&self) -> MutexGuard<'_, HashMap<ShardKey, Arc<Run>>> {
        self.runs.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The recoveries that run or wait, with their progress, sorted by index name and shard.
    #[must_use]
    pub fn progress(&self) -> Vec<RecoveryProgress> {
        let mut all: Vec<RecoveryProgress> =
            self.runs().values().map(|run| run.snapshot()).collect();
        all.sort_by(|a, b| a.index.cmp(&b.index).then(a.shard.cmp(&b.shard)));
        all
    }

    fn live_settings(&self) -> LiveSettings {
        LiveSettings::of(&self.engine.cluster_settings(), &self.settings)
    }

    /// Runs the driver until `shutdown` turns `true`; it wakes on every change of the cluster
    /// state and when a recovery ends, never on a timer of its own for idle nodes.
    pub fn spawn(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
        tokio::spawn(async move {
            let mut versions = self.core.raft.subscribe_state_version();
            let mut kicks = self.kicks.subscribe();
            let mut tasks: JoinSet<()> = JoinSet::new();
            loop {
                versions.borrow_and_update();
                kicks.borrow_and_update();
                self.reconcile(&mut tasks, &shutdown).await;
                // Finished tasks are collected so the set stays small.
                while tasks.try_join_next().is_some() {}
                tokio::select! {
                    changed = versions.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    }
                    changed = kicks.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    }
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            break;
                        }
                    }
                }
                if is_stopping(&shutdown) {
                    break;
                }
            }
            // A run that is in a transfer ends here; dropping its try removes its new directory.
            tasks.abort_all();
            while tasks.join_next().await.is_some() {}
        })
    }

    /// The copies that this node has to recover: the ones the engine reports as pending and the
    /// ones the state lists as recovering here (a copy that was failed keeps its old files).
    async fn candidates(&self) -> Vec<(ShardKey, String)> {
        let port = Arc::clone(&self.port);
        let pending = tokio::task::spawn_blocking(move || port.pending_recoveries())
            .await
            .unwrap_or_default();
        let state = self.core.state();
        let me = &self.core.node_id;
        let mut all: Vec<(ShardKey, String)> = pending
            .into_iter()
            .map(|(key, name, _term)| (key, name))
            .collect();
        for meta in state.indices.values() {
            for (unit, alloc) in meta.unit_allocations() {
                if alloc.recovering.contains(me) {
                    all.push((ShardKey::new(meta.uuid, unit), meta.name.clone()));
                }
            }
        }
        all.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        all.dedup_by(|a, b| a.0 == b.0);
        all
    }

    async fn reconcile(
        self: &Arc<Self>,
        tasks: &mut JoinSet<()>,
        shutdown: &watch::Receiver<bool>,
    ) {
        if is_stopping(shutdown) {
            return;
        }
        for (key, name) in self.candidates().await {
            let run = {
                let mut runs = self.runs();
                if runs.contains_key(&key) {
                    continue;
                }
                let run = Arc::new(Run {
                    progress: Mutex::new(RecoveryProgress {
                        uuid: key.uuid,
                        shard: key.shard,
                        index: name,
                        stage: RecoveryStageKind::Queued,
                        files_total: 0,
                        files_done: 0,
                        bytes_total: 0,
                        bytes_done: 0,
                        attempt: 0,
                    }),
                });
                runs.insert(key, Arc::clone(&run));
                run
            };
            let driver = Arc::clone(self);
            let shutdown = shutdown.clone();
            tasks.spawn(async move {
                driver.run(key, Arc::clone(&run), shutdown).await;
                driver.runs().remove(&key);
                driver.core.mark_local_open_dirty();
                driver.kicks.send_modify(|count| *count += 1);
            });
        }
    }

    /// The metadata of `key` while the state wants this node to get a copy of it.
    fn wanted(&self, state: &ClusterState, key: ShardKey) -> Option<Arc<IndexMetadata>> {
        let me = &self.core.node_id;
        let meta = state.index_by_uuid(&key.uuid)?;
        let allocation = meta.unit_allocation(key.shard)?;
        let wanted = allocation.recovering.contains(me)
            || (allocation.in_sync.contains(me) && !self.engine.shard_has_local_copy(key));
        wanted.then(|| Arc::clone(meta))
    }

    /// The primary to recover from, if there is one that is not this node.
    fn source_of(&self, state: &ClusterState, meta: &IndexMetadata, shard: u32) -> Option<NodeId> {
        let primary = meta.unit_allocation(shard)?.primary.clone()?;
        if primary == self.core.node_id {
            return None;
        }
        state
            .node(&primary)
            .is_some_and(|node| node.present)
            .then_some(primary)
    }

    fn try_begin(self: &Arc<Self>, limit: usize) -> Option<Slot> {
        let mut seen = self.active.load(Ordering::Acquire);
        loop {
            if seen >= limit {
                return None;
            }
            match self.active.compare_exchange_weak(
                seen,
                seen + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(Slot {
                        driver: Arc::clone(self),
                    });
                }
                Err(now) => seen = now,
            }
        }
    }

    /// Waits for any change that can let a recovery start. `false` when the node shuts down.
    async fn wait_for_change(
        versions: &mut watch::Receiver<u64>,
        kicks: &mut watch::Receiver<u64>,
        shutdown: &mut watch::Receiver<bool>,
    ) -> bool {
        tokio::select! {
            changed = versions.changed() => changed.is_ok() && !is_stopping(shutdown),
            changed = kicks.changed() => changed.is_ok() && !is_stopping(shutdown),
            changed = shutdown.changed() => changed.is_ok() && !*shutdown.borrow(),
        }
    }

    /// Waits for the retry backoff, returning `false` when shutdown was signalled or its sender
    /// dropped (a closed watch channel keeps reporting `changed() == Err` without waiting).
    async fn wait_retry_backoff(backoff: Duration, shutdown: &mut watch::Receiver<bool>) -> bool {
        tokio::select! {
            () = sleep(backoff) => !is_stopping(shutdown),
            changed = shutdown.changed() => changed.is_ok() && !*shutdown.borrow(),
        }
    }

    /// The life of the recovery of one copy.
    async fn run(
        self: &Arc<Self>,
        key: ShardKey,
        run: Arc<Run>,
        mut shutdown: watch::Receiver<bool>,
    ) {
        let mut versions = self.core.raft.subscribe_state_version();
        let mut kicks = self.kicks.subscribe();
        let mut backoff = BACKOFF_MIN;
        loop {
            if is_stopping(&shutdown) {
                return;
            }
            versions.borrow_and_update();
            kicks.borrow_and_update();
            let state = self.core.state();
            let Some(meta) = self.wanted(&state, key) else {
                return;
            };
            let Some(term) = meta.unit_allocation(key.shard).map(|a| a.primary_term) else {
                return;
            };
            let live = self.live_settings();
            let source = self.source_of(&state, &meta, key.shard);
            let begun = match (&source, live.enable.allows_replica_recovery()) {
                (Some(_), true) => self.try_begin(live.concurrent),
                _ => None,
            };
            let (Some(primary), Some(slot)) = (source, begun) else {
                run.stage(RecoveryStageKind::Queued);
                if !Self::wait_for_change(&mut versions, &mut kicks, &mut shutdown).await {
                    return;
                }
                continue;
            };
            let attempt_no = {
                let mut progress = run.lock();
                progress.attempt += 1;
                progress.files_total = 0;
                progress.files_done = 0;
                progress.bytes_total = 0;
                progress.bytes_done = 0;
                progress.attempt
            };
            let attempt = Arc::new(Attempt {
                key,
                name: meta.name.clone(),
                term,
                meta,
                primary,
                run: Arc::clone(&run),
                recovery_id: Mutex::new(None),
            });
            let ended = self.attempt(&attempt, &mut shutdown).await;
            drop(slot);
            match ended {
                Ok(()) => {
                    self.wait_until_in_sync(key, &mut versions, &mut shutdown)
                        .await;
                    run.stage(RecoveryStageKind::Done);
                    return;
                }
                Err(TryEnd::Gone) => return,
                Err(TryEnd::Failed(err)) => {
                    self.core.logger.warn(
                        "recovery",
                        "recovery_failed",
                        &[
                            ("index", &attempt.name),
                            ("shard", &attempt.key.shard.to_string()),
                            ("attempt", &attempt_no.to_string()),
                            ("error", &err.to_string()),
                        ],
                    );
                    run.stage(RecoveryStageKind::Queued);
                    if !Self::wait_retry_backoff(backoff, &mut shutdown).await {
                        return;
                    }
                    backoff = next_backoff(backoff);
                }
            }
        }
    }

    /// After a good finalize the primary committed the change; wait until this node's state
    /// shows it so that the same copy is not started again from a stale view.
    async fn wait_until_in_sync(
        &self,
        key: ShardKey,
        versions: &mut watch::Receiver<u64>,
        shutdown: &mut watch::Receiver<bool>,
    ) {
        let me = self.core.node_id.clone();
        let wait = async {
            loop {
                versions.borrow_and_update();
                let state = self.core.state();
                let done = state
                    .index_by_uuid(&key.uuid)
                    .and_then(|meta| meta.unit_allocation(key.shard))
                    .is_none_or(|alloc| !alloc.recovering.contains(&me));
                if done {
                    return;
                }
                tokio::select! {
                    changed = versions.changed() => {
                        if changed.is_err() {
                            return;
                        }
                    }
                    _ = shutdown.changed() => return,
                }
            }
        };
        let _ = timeout(IN_SYNC_WAIT, wait).await;
    }

    /// One try, from the new directory to the end of the finalize. The new directory is dropped
    /// and the primary told on every way out.
    async fn attempt(
        self: &Arc<Self>,
        attempt: &Arc<Attempt>,
        shutdown: &mut watch::Receiver<bool>,
    ) -> Result<(), TryEnd> {
        // Protect a returning copy from being overwritten by replica recovery while it is the
        // `history_floor_holder` or already holds data at or above the shard's `history_floor`.
        // Recovery may proceed only once the primary proves its own local checkpoint >= `floor`.
        if let Some(alloc) = attempt.meta.unit_allocation(attempt.key.shard)
            && let Some(floor) = alloc.history_floor
        {
            let is_holder = alloc.history_floor_holder.as_ref() == Some(&self.core.node_id);
            let local_ok = self
                .engine
                .shard_checkpoints(attempt.key)
                .is_ok_and(|cp| cp.local >= floor);
            if is_holder || local_ok {
                let state = self.core.state();
                let index =
                    index_ref_for_placement(attempt.key, &attempt.name, state.placement_version)?;
                let req = CheckpointsRequest {
                    index: Some(index),
                    primary_term: attempt.term,
                    state_version: state.state_version,
                    sender: self.core.node_id.to_string(),
                };
                let source_local =
                    call_checkpoints(&self.core.network, &attempt.primary, &req, START_TIMEOUT)
                        .await
                        .map_err(CopyCallError::into_error)?
                        .local_checkpoint;
                if source_local < floor {
                    return Err(TryEnd::Failed(QuorixError::IllegalState {
                        reason: format!(
                            "refusing to overwrite local copy protected by history_floor [{floor}]: primary [{}] local_checkpoint is [{source_local}]",
                            attempt.primary
                        ),
                    }));
                }
            }
        }
        attempt.run.stage(RecoveryStageKind::Init);
        let engine = Arc::clone(&self.engine);
        let meta = Arc::clone(&attempt.meta);
        let shard = attempt.key.shard;
        let target =
            tokio::task::spawn_blocking(move || engine.shard_recovery_target(&meta, shard))
                .await
                .map_err(|err| blocking_failed(&err))??;
        let target = Arc::new(Mutex::new(target));
        let ended = self.transfer(attempt, &target, shutdown).await;
        self.dispose(target).await;
        let id = attempt
            .recovery_id
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(id) = id {
            let request = RecoveryReleaseRequest {
                recovery_id: id,
                failed: ended.is_err(),
            };
            // Nothing depends on the answer: the source expires by itself.
            let _ = call_recovery_release(
                &self.core.network,
                &attempt.primary,
                &request,
                RELEASE_TIMEOUT,
            )
            .await;
        }
        ended
    }

    /// Drops the target on a blocking thread: it removes a directory.
    async fn dispose(&self, target: Arc<Mutex<RecoveryTarget>>) {
        let _ = tokio::task::spawn_blocking(move || drop(target)).await;
    }

    /// Fails the try when the state does not want the copy here any more.
    fn check_wanted(
        &self,
        attempt: &Attempt,
        shutdown: &watch::Receiver<bool>,
    ) -> Result<(), TryEnd> {
        if is_stopping(shutdown) {
            return Err(TryEnd::Gone);
        }
        let state = self.core.state();
        let Some(meta) = self.wanted(&state, attempt.key) else {
            return Err(TryEnd::Gone);
        };
        let Some(alloc) = meta.unit_allocation(attempt.key.shard) else {
            return Err(TryEnd::Gone);
        };
        if alloc.primary.as_ref() != Some(&attempt.primary) || alloc.primary_term != attempt.term {
            return Err(TryEnd::Failed(QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: format!(
                    "the primary of [{}][{}] changed during its recovery",
                    attempt.name, attempt.key.shard
                ),
            }));
        }
        Ok(())
    }

    async fn transfer(
        self: &Arc<Self>,
        attempt: &Arc<Attempt>,
        target: &Arc<Mutex<RecoveryTarget>>,
        shutdown: &mut watch::Receiver<bool>,
    ) -> Result<(), TryEnd> {
        let existing = {
            let target = Arc::clone(target);
            tokio::task::spawn_blocking(move || lock_target(&target).existing_files())
                .await
                .map_err(|err| blocking_failed(&err))??
        };
        let state = self.core.state();
        let index = index_ref_for_placement(attempt.key, &attempt.name, state.placement_version)?;
        let request = RecoveryStartRequest {
            index: Some(index),
            primary_term: attempt.term,
            target: self.core.node_id.as_str().to_owned(),
            existing_files: existing.iter().map(Into::into).collect(),
            state_version: state.state_version,
        };
        let started = call_recovery_start(
            &self.core.network,
            &attempt.primary,
            &request,
            START_TIMEOUT,
        )
        .await?;
        *attempt
            .recovery_id
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(started.recovery_id.clone());
        let files: Vec<RecoveryFile> = started.files.iter().cloned().map(Into::into).collect();
        let missing: Vec<RecoveryFile> = files
            .iter()
            .filter(|file| !existing.contains(file))
            .cloned()
            .collect();
        {
            let mut progress = attempt.run.lock();
            progress.files_total = missing.len() as u64;
            progress.bytes_total = missing.iter().map(|file| file.len).sum();
        }
        self.check_wanted(attempt, shutdown)?;

        // Operations above the commit that the primary still holds: the live ones are buffered
        // already, and this closes a gap between the two if there is one. The check at the end
        // of the recovery is what makes sure nothing is missing, so a primary that dropped
        // them is no reason to start over here.
        self.fetch_ops(attempt, target, started.committed_seq_no, false)
            .await?;

        attempt.run.stage(RecoveryStageKind::Files);
        self.fetch_files(attempt, target, &started.recovery_id, missing, shutdown)
            .await?;

        attempt.run.stage(RecoveryStageKind::Translog);
        self.check_wanted(attempt, shutdown)?;
        self.finish(attempt, target, &started.commit, files).await?;

        attempt.run.stage(RecoveryStageKind::Finalize);
        self.finalize(attempt, &started.recovery_id, shutdown).await
    }

    /// Fetches the operations above `above` from the primary into the buffer of the target.
    /// With `strict` a primary that no longer holds them fails the try.
    async fn fetch_ops(
        &self,
        attempt: &Attempt,
        target: &Arc<Mutex<RecoveryTarget>>,
        above: i64,
        strict: bool,
    ) -> Result<(), TryEnd> {
        let mut above = above;
        let index = index_ref_for_placement(
            attempt.key,
            &attempt.name,
            self.core.state().placement_version,
        )?;
        loop {
            let request = OpsRequest {
                index: Some(index.clone()),
                primary_term: attempt.term,
                above_seq_no: above,
                max_bytes: MAX_APPLY_BYTES as u64,
            };
            let reply =
                match call_ops(&self.core.network, &attempt.primary, &request, OPS_TIMEOUT).await {
                    Ok(reply) => reply,
                    Err(err) if !strict && err.fault_kind() == Some(FaultKind::OpsNotRetained) => {
                        return Ok(());
                    }
                    Err(err) => return Err(err.into()),
                };
            let ops = ops_from_wire(reply.ops).map_err(|err| QuorixError::IllegalState {
                reason: format!("the primary sent operations that cannot be read: {err}"),
            })?;
            let Some(last) = ops.last().map(|op| op.seq_no) else {
                return Ok(());
            };
            above = i64::try_from(last).unwrap_or(i64::MAX);
            let target = Arc::clone(target);
            tokio::task::spawn_blocking(move || lock_target(&target).buffer_ops(ops))
                .await
                .map_err(|err| blocking_failed(&err))??;
            if !reply.more {
                return Ok(());
            }
        }
    }

    async fn fetch_files(
        self: &Arc<Self>,
        attempt: &Arc<Attempt>,
        target: &Arc<Mutex<RecoveryTarget>>,
        recovery_id: &[u8],
        missing: Vec<RecoveryFile>,
        shutdown: &watch::Receiver<bool>,
    ) -> Result<(), TryEnd> {
        let parallel = self.settings.parallel_files.max(1);
        let mut queue = missing.into_iter();
        let mut running: JoinSet<Result<(), QuorixError>> = JoinSet::new();
        let mut first_error: Option<QuorixError> = None;
        loop {
            while first_error.is_none() && running.len() < parallel {
                let Some(file) = queue.next() else {
                    break;
                };
                let driver = Arc::clone(self);
                let attempt = Arc::clone(attempt);
                let target = Arc::clone(target);
                let id = recovery_id.to_vec();
                running.spawn(async move { driver.fetch_file(&attempt, &target, &id, file).await });
            }
            let Some(done) = running.join_next().await else {
                break;
            };
            match done {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    first_error.get_or_insert(err);
                }
                Err(err) => {
                    first_error.get_or_insert(blocking_failed(&err));
                }
            }
            if is_stopping(shutdown) {
                running.abort_all();
                return Err(TryEnd::Gone);
            }
        }
        first_error.map_or(Ok(()), |err| Err(TryEnd::Failed(err)))
    }

    async fn fetch_file(
        &self,
        attempt: &Attempt,
        target: &Arc<Mutex<RecoveryTarget>>,
        recovery_id: &[u8],
        file: RecoveryFile,
    ) -> QuorixResult<()> {
        let mut offset = 0u64;
        if file.len == 0 {
            let target = Arc::clone(target);
            let name = file.name.clone();
            tokio::task::spawn_blocking(move || lock_target(&target).write(&name, 0, &[]))
                .await
                .map_err(|err| blocking_failed(&err))??;
        }
        while offset < file.len {
            let want = (file.len - offset).min(u64::from(self.settings.chunk_bytes));
            let want = u32::try_from(want).unwrap_or(self.settings.chunk_bytes);
            self.throttle
                .pass(u64::from(want), self.live_settings().bytes_per_sec)
                .await;
            let data = self
                .read_piece(attempt, recovery_id, &file.name, offset, want)
                .await?;
            let got = data.len() as u64;
            if got == 0 || got > u64::from(want) {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "the primary answered {got} bytes of [{}] at {offset}, {want} were asked for",
                        file.name
                    ),
                });
            }
            let target = Arc::clone(target);
            let name = file.name.clone();
            let at = offset;
            tokio::task::spawn_blocking(move || lock_target(&target).write(&name, at, &data))
                .await
                .map_err(|err| blocking_failed(&err))??;
            offset += got;
            attempt.run.lock().bytes_done += got;
        }
        attempt.run.lock().files_done += 1;
        Ok(())
    }

    /// Reads a piece, asking again at the same offset when the call fails: the read has no
    /// effect on the primary.
    async fn read_piece(
        &self,
        attempt: &Attempt,
        recovery_id: &[u8],
        name: &str,
        offset: u64,
        len: u32,
    ) -> QuorixResult<quorix_http::Bytes> {
        let request = RecoveryReadRequest {
            recovery_id: recovery_id.to_vec(),
            name: name.to_owned(),
            offset,
            len,
        };
        let mut last = None;
        for _ in 0..READ_TRIES {
            match call_recovery_read(&self.core.network, &attempt.primary, &request, READ_TIMEOUT)
                .await
            {
                Ok(reply) => return Ok(reply.data),
                // The handle is gone or the copy is refused: asking again does not help.
                Err(err @ CopyCallError::Fault(_)) => return Err(err.into_error()),
                Err(err) => last = Some(err),
            }
        }
        Err(last.map_or_else(
            || QuorixError::IllegalState {
                reason: "a piece of a file could not be read".to_owned(),
            },
            CopyCallError::into_error,
        ))
    }

    /// Seals the files, opens the copy and applies the buffered operations. A buffered operation
    /// whose mapping the node lacks waits for the state and goes on.
    async fn finish(
        &self,
        attempt: &Attempt,
        target: &Arc<Mutex<RecoveryTarget>>,
        commit: &[u8],
        files: Vec<RecoveryFile>,
    ) -> Result<(), TryEnd> {
        let mut versions = self.core.raft.subscribe_state_version();
        let commit = Arc::new(commit.to_vec());
        let files = Arc::new(files);
        let target = Arc::clone(target);
        let work: Work<()> = Arc::new(move || lock_target(&target).finish(&commit, &files));
        let engine = Arc::clone(&self.engine);
        let follow: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            let _ = engine.apply_cluster_state();
        });
        let deadline = Instant::now() + MAPPING_WAIT;
        blocking_with_state(&mut versions, None, deadline, work, follow)
            .await
            .map_err(|err| {
                self.core.logger.warn(
                    "recovery",
                    "finish_failed",
                    &[("index", &attempt.name), ("error", &err.to_string())],
                );
                TryEnd::Failed(err)
            })
    }

    /// Asks the primary to put the copy in sync. A primary that finds the copy behind says how
    /// far it has to get; the copy fetches that and asks again.
    async fn finalize(
        &self,
        attempt: &Attempt,
        recovery_id: &[u8],
        shutdown: &watch::Receiver<bool>,
    ) -> Result<(), TryEnd> {
        let applier = Arc::new(EngineApplier {
            engine: Arc::clone(&self.engine),
        });
        let mut versions = self.core.raft.subscribe_state_version();
        for _ in 0..FINALIZE_ROUNDS {
            self.check_wanted(attempt, shutdown)?;
            let local = self.engine.shard_checkpoints(attempt.key)?.local;
            let request = RecoveryFinalizeRequest {
                recovery_id: recovery_id.to_vec(),
                local_checkpoint: local,
                primary_term: attempt.term,
            };
            let reply = call_recovery_finalize(
                &self.core.network,
                &attempt.primary,
                &request,
                FINALIZE_TIMEOUT,
            )
            .await?;
            if reply.started {
                return Ok(());
            }
            let ops = self.pull_ops(attempt, local).await?;
            if ops.is_empty() {
                continue;
            }
            apply_with_state(
                &applier,
                &mut versions,
                None,
                ApplyJob {
                    key: attempt.key,
                    term: attempt.term,
                    ops,
                    // The primary may have shown these operations already, and searches reach
                    // this copy as soon as it is in sync.
                    refresh: true,
                    global_checkpoint: -1,
                    resync: false,
                },
                Instant::now() + MAPPING_WAIT,
            )
            .await?;
        }
        Err(TryEnd::Failed(QuorixError::IllegalState {
            reason: format!(
                "the copy of [{}] did not catch up with the primary in {FINALIZE_ROUNDS} rounds",
                attempt.name
            ),
        }))
    }

    /// All operations above `above` from the primary; fails when it no longer holds them.
    async fn pull_ops(&self, attempt: &Attempt, above: i64) -> Result<Vec<ReplicatedOp>, TryEnd> {
        let mut all = Vec::new();
        let mut above = above;
        let index = index_ref_for_placement(
            attempt.key,
            &attempt.name,
            self.core.state().placement_version,
        )?;
        loop {
            let request = OpsRequest {
                index: Some(index.clone()),
                primary_term: attempt.term,
                above_seq_no: above,
                max_bytes: MAX_APPLY_BYTES as u64,
            };
            let reply =
                call_ops(&self.core.network, &attempt.primary, &request, OPS_TIMEOUT).await?;
            let page = ops_from_wire(reply.ops).map_err(|err| QuorixError::IllegalState {
                reason: format!("the primary sent operations that cannot be read: {err}"),
            })?;
            let Some(last) = page.last().map(|op| op.seq_no) else {
                return Ok(all);
            };
            above = i64::try_from(last).unwrap_or(i64::MAX);
            all.extend(page);
            if !reply.more {
                return Ok(all);
            }
        }
    }
}

fn is_stopping(shutdown: &watch::Receiver<bool>) -> bool {
    *shutdown.borrow() || shutdown.has_changed().is_err()
}

fn lock_target(target: &Mutex<RecoveryTarget>) -> MutexGuard<'_, RecoveryTarget> {
    target.lock().unwrap_or_else(|p| p.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dropped_shutdown_sender_stops_retry_and_wait_immediately() {
        let (tx, mut rx) = watch::channel(false);
        drop(tx);
        assert!(is_stopping(&rx));
        assert!(!RecoveryDriver::wait_retry_backoff(Duration::from_secs(60), &mut rx).await);
        let (_vtx, mut vrx) = watch::channel(0u64);
        let (_ktx, mut krx) = watch::channel(0u64);
        assert!(!RecoveryDriver::wait_for_change(&mut vrx, &mut krx, &mut rx).await);
    }

    #[test]
    fn the_backoff_doubles_from_one_second_up_to_a_minute() {
        let mut wait = BACKOFF_MIN;
        let mut seen = vec![wait];
        for _ in 0..8 {
            wait = next_backoff(wait);
            seen.push(wait);
        }
        let seconds: Vec<u64> = seen.iter().map(Duration::as_secs).collect();
        assert_eq!(seconds, vec![1, 2, 4, 8, 16, 32, 60, 60, 60]);
    }

    #[test]
    fn the_throttle_spreads_chunks_at_the_rate() {
        let rate = 4 * 1024 * 1024;
        let start = Instant::now();
        let mut next = start;
        // The first chunk goes at once, each next one a second later: a chunk of 4 MiB at 4 MiB/s.
        let chunk = 4 * 1024 * 1024;
        assert_eq!(Throttle::book(&mut next, start, chunk, rate), start);
        let second = Throttle::book(&mut next, start, chunk, rate);
        assert_eq!(second, start + Duration::from_secs(1));
        let third = Throttle::book(&mut next, start, chunk, rate);
        assert_eq!(third, start + Duration::from_secs(2));
    }

    #[test]
    fn an_idle_throttle_does_not_save_up_time() {
        let rate = 1024;
        let start = Instant::now();
        let mut next = start;
        Throttle::book(&mut next, start, 1024, rate);
        // Much later the next chunk goes at once, and the one after waits only for it.
        let later = start + Duration::from_secs(3600);
        assert_eq!(Throttle::book(&mut next, later, 512, rate), later);
        assert_eq!(
            Throttle::book(&mut next, later, 512, rate),
            later + Duration::from_millis(500)
        );
    }

    #[test]
    fn a_rate_of_zero_does_not_divide_by_zero() {
        let now = Instant::now();
        let mut next = now;
        assert_eq!(Throttle::book(&mut next, now, 10, 0), now);
    }
}
