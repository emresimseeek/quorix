//! In-place conversion of a whole index into per-shard allocation units across a cluster.
//!
//! # Protocol (driven by unit `0`'s primary, matching `move_finish.rs`)
//!
//! 1. **Validate:** require placement version `2`, an existing open whole index with
//!    `number_of_shards >= 2`, no moving/recovering/converting copies, and this node as primary
//!    of unit `0`.
//! 2. **Block and drain writes:** acquire `tracker.block_writes()` and wait until
//!    `writes_in_flight == 0`.
//! 3. **Flush and verify copies:** flush unit `0` locally and ask every other in-sync copy via
//!    `convert.flush` to check the term, flush unit `0`, and return `(max_seq_no, local_checkpoint)`.
//!    Abort before committing if any copy fails or disagrees (dropping the block keeps the whole
//!    index intact and writable).
//! 4. **Commit `ConvertLayout { index_uuid, primary_term }`:** every unit `0..N` keeps the same
//!    copies, primary, and primary term, with all in-sync nodes listed in `converting` so writes
//!    remain blocked cluster-wide and no copy counts as in sync for a unit until its files are
//!    ready.
//! 5. **Convert local files (on every converting node):** triggered by `StateListener` (and
//!    directly on the primary). Flush unit `0`, detach it from the engine (keeping open PIT and
//!    scroll readers valid over their pinned read-only segment mappings), close its WAL handle
//!    without deleting `<uuid>/0`, run `split_shard_files`, reopen units `0..N`, and commit
//!    `ConversionReady { index_uuid, node_id }`.
//! 6. **Wait and reopen writes:** wait until `converting` is empty on every unit (or fail an
//!    unresponsive non-sole node via `CopyFailed` across all units after `CONVERT_WAIT_LIMIT`),
//!    then drop the write block.
//!
//! # Failure cases
//!
//! - **This node dies before `ConvertLayout` commits:** nothing changed; the new primary serves
//!   the intact whole index.
//! - **This node or the primary dies after `ConvertLayout` commits:** `converting` keeps writes
//!   blocked cluster-wide. Survivors convert their own copies and commit `ConversionReady`. If
//!   the dead node leaves (`NodeLeft`) or is failed (`CopyFailed`) while another copy survives,
//!   writes open on the survivors.
//! - **Leader changes at any point:** all state lives in Raft; retries go to the new leader.
//! - **Node returns later with old `<uuid>/0`:** startup recovery runs `finish_or_undo_split`
//!   first, then `inspect_index_layout` + `reconcile_disk_layout`. If the node is still in
//!   `in_sync` and `converting` on every unit, it converts `<uuid>/0` in place and commits
//!   `ConversionReady`; otherwise it discards `<uuid>/0` and recovers units from the primary
//!   (never opening `<uuid>/0` as unit `0` of the split layout).

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{
    BoxFuture, ClusterState, ClusterStateDelta, IndexMetadata, IndexUuid, MetadataStore, NodeId,
    QuorixError, QuorixResult, ReplicationFault, SHARD_PLACEMENT_VERSION, ShardKey,
};
use quorix_http::SingleNodeEngine;
use quorix_http::cluster_service::ConvertProgress;
use quorix_transport::{CallClass, NodeCallContext, NodeCallError};
use tokio::runtime::Handle;
use tokio::time::Instant;

use super::calls::{CallSpec, call_collect};
use super::core::{ClusterCore, NodeCallHandler};
use super::engine_port::{ShardEngineOps, restore_local_index, without_other_copies};
use super::recovery_source::wait_for_no_writes;
use super::repl_wire::{
    Fault, IndexRef, MAX_SMALL_ANSWER_BYTES, decode_message, encode_message, handler_failure,
    index_ref_for_placement,
};
use super::state_loop::StateListener;
use super::tracker::Trackers;
use super::wire::respond_bytes;
use crate::split_files::{
    LayoutAction, SplitOptions, discard_whole_dir, inspect_index_layout, reconcile_disk_layout,
    split_shard_files,
};
use crate::storage_backend::DiskNodePersistence;

/// Method prefix handled by [`ConversionCoordinator`].
pub const PREFIX_CONVERT: &str = "convert.";
/// Flushes unit `0` on one copy and returns its `(max_seq_no, local_checkpoint)`.
pub const METHOD_CONVERT_FLUSH: &str = "convert.flush";

const HOLD_LIMIT: Duration = Duration::from_secs(10);
const CONVERT_WAIT_LIMIT: Duration = Duration::from_secs(120);
const CALL_TIMEOUT: Duration = Duration::from_secs(10);

/// Request sent to each replica during the flush-and-verify step of conversion.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ConvertFlushRequest {
    /// Target index (`shard == 0`).
    #[prost(message, optional, tag = "1")]
    pub index: Option<IndexRef>,
    /// Primary term of unit `0` driving the conversion.
    #[prost(uint64, tag = "2")]
    pub primary_term: u64,
}

/// Reply returned by a replica after flushing unit `0`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ConvertFlushReply {
    /// Maximum sequence number of the flushed unit-`0` copy.
    #[prost(int64, tag = "1")]
    pub max_seq_no: i64,
    /// Local checkpoint of the flushed unit-`0` copy.
    #[prost(int64, tag = "2")]
    pub local_checkpoint: i64,
    /// Replication fault when the copy refused the call (for example a higher primary term).
    #[prost(message, optional, tag = "3")]
    pub fault: Option<Fault>,
}

/// Discrete phase of the cluster-wide conversion state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertPhase {
    Validate,
    BlockAndDrainWrites,
    FlushAndVerifyCopies,
    CommitConvertLayout,
    ConvertLocalFiles,
    WaitForCopiesReady,
    Done,
    Aborted,
}

/// Outcome of the deterministic controlled-order conversion driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertRunOutcome {
    /// Final phase reached (`Done` or `Aborted`).
    pub phase: ConvertPhase,
    /// `true` when every original copy finished converting; `false` if one was failed out.
    pub shards_acknowledged: bool,
    /// Whether `ConvertLayout` had already committed when the run ended.
    pub layout_committed: bool,
    /// Ordered trace of phases entered.
    pub trace: Vec<ConvertPhase>,
}

/// Abstraction over the side effects of conversion so unit tests can drive every message order
/// and failure point deterministically without sockets or timers.
pub trait ConvertDriver {
    fn validate(&mut self) -> QuorixResult<(u64, Vec<NodeId>)>;
    fn block_and_drain(&mut self) -> QuorixResult<()>;
    fn flush_local(&mut self) -> QuorixResult<(i64, i64)>;
    fn flush_replica(&mut self, node: &NodeId, term: u64) -> QuorixResult<(i64, i64)>;
    fn commit_convert_layout(&mut self, term: u64) -> QuorixResult<bool>;
    fn convert_local_and_report(&mut self) -> QuorixResult<()>;
    fn remaining_converting(&mut self) -> Vec<NodeId>;
    fn can_fail_converting(&mut self, node: &NodeId) -> bool;
    fn fail_converting_node(&mut self, node: &NodeId, term: u64) -> QuorixResult<()>;
    fn release_block(&mut self);
}

/// Executes the controlled conversion state machine over `driver`.
///
/// `max_wait_polls` bounds how many times `remaining_converting` is inspected before failing
/// remaining non-sole copies (`0` skips straight to failure handling when testing timeouts).
pub fn run_convert_sequence(
    driver: &mut impl ConvertDriver,
    max_wait_polls: usize,
) -> QuorixResult<ConvertRunOutcome> {
    let mut trace = vec![ConvertPhase::Validate];
    let (term, in_sync) = match driver.validate() {
        Ok(v) => v,
        Err(err) => {
            trace.push(ConvertPhase::Aborted);
            return Err(err);
        }
    };

    trace.push(ConvertPhase::BlockAndDrainWrites);
    if let Err(err) = driver.block_and_drain() {
        driver.release_block();
        trace.push(ConvertPhase::Aborted);
        return Err(err);
    }

    trace.push(ConvertPhase::FlushAndVerifyCopies);
    let (local_max, local_cp) = match driver.flush_local() {
        Ok(v) => v,
        Err(err) => {
            driver.release_block();
            trace.push(ConvertPhase::Aborted);
            return Err(err);
        }
    };
    if local_cp != local_max {
        driver.release_block();
        trace.push(ConvertPhase::Aborted);
        return Err(QuorixError::IllegalState {
            reason: format!(
                "source copy has sequence gaps (local_checkpoint={local_cp}, max_seq_no={local_max})"
            ),
        });
    }
    for node in &in_sync {
        match driver.flush_replica(node, term) {
            Ok((rep_max, rep_cp)) if rep_max == local_max && rep_cp == local_cp => {}
            Ok((rep_max, rep_cp)) => {
                driver.release_block();
                trace.push(ConvertPhase::Aborted);
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "copy [{node}] checkpoints ({rep_max}, {rep_cp}) do not match primary ({local_max}, {local_cp})"
                    ),
                });
            }
            Err(err) => {
                driver.release_block();
                trace.push(ConvertPhase::Aborted);
                return Err(err);
            }
        }
    }

    trace.push(ConvertPhase::CommitConvertLayout);
    let committed = match driver.commit_convert_layout(term) {
        Ok(true) => true,
        Ok(false) => {
            driver.release_block();
            trace.push(ConvertPhase::Aborted);
            return Ok(ConvertRunOutcome {
                phase: ConvertPhase::Aborted,
                shards_acknowledged: false,
                layout_committed: false,
                trace,
            });
        }
        Err(err) => {
            driver.release_block();
            trace.push(ConvertPhase::Aborted);
            return Err(err);
        }
    };

    trace.push(ConvertPhase::ConvertLocalFiles);
    if let Err(err) = driver.convert_local_and_report() {
        driver.release_block();
        return Err(err);
    }

    trace.push(ConvertPhase::WaitForCopiesReady);
    let mut shards_acknowledged = true;
    for _ in 0..max_wait_polls {
        if driver.remaining_converting().is_empty() {
            driver.release_block();
            trace.push(ConvertPhase::Done);
            return Ok(ConvertRunOutcome {
                phase: ConvertPhase::Done,
                shards_acknowledged,
                layout_committed: committed,
                trace,
            });
        }
    }
    let stuck = driver.remaining_converting();
    if !stuck.is_empty() {
        shards_acknowledged = false;
        for node in stuck {
            if driver.can_fail_converting(&node) {
                driver.fail_converting_node(&node, term)?;
            }
        }
    }
    driver.release_block();
    trace.push(ConvertPhase::Done);
    Ok(ConvertRunOutcome {
        phase: ConvertPhase::Done,
        shards_acknowledged,
        layout_committed: committed,
        trace,
    })
}

/// Coordinates in-place shard conversions on the unit-`0` primary and reacts to committed
/// `ConvertLayout` states on every node.
pub struct ConversionCoordinator {
    core: Arc<ClusterCore>,
    engine: Arc<SingleNodeEngine>,
    persistence: Arc<DiskNodePersistence>,
    trackers: Arc<Trackers>,
    runtime: Handle,
    in_flight: Arc<Mutex<HashSet<IndexUuid>>>,
}

struct InFlightGuard {
    set: Arc<Mutex<HashSet<IndexUuid>>>,
    uuid: IndexUuid,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.set
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&self.uuid);
    }
}

fn try_claim(set: &Arc<Mutex<HashSet<IndexUuid>>>, uuid: IndexUuid) -> Option<InFlightGuard> {
    let mut guard = set.lock().unwrap_or_else(|p| p.into_inner());
    if guard.insert(uuid) {
        Some(InFlightGuard {
            set: Arc::clone(set),
            uuid,
        })
    } else {
        None
    }
}

impl ConversionCoordinator {
    /// Creates a coordinator; call [`Self::register`] and pass it as a [`StateListener`].
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        persistence: Arc<DiskNodePersistence>,
        trackers: Arc<Trackers>,
        runtime: Handle,
    ) -> Arc<Self> {
        Arc::new(Self {
            core,
            engine,
            persistence,
            trackers,
            runtime,
            in_flight: Arc::new(Mutex::new(HashSet::new())),
        })
    }

    /// Registers `convert.flush` and installs the `ClusterCore::convert_hook`.
    pub fn register(self: &Arc<Self>) {
        let handler = Arc::new(ConvertRpcHandler {
            engine: Arc::clone(&self.engine),
        });
        self.core.methods.register(PREFIX_CONVERT, handler);
        let this = Arc::clone(self);
        let _ = self.core.convert_hook.set(Arc::new(move |index, progress| {
            let this = Arc::clone(&this);
            Box::pin(async move { this.convert_index(&index, progress).await })
        }));
    }

    /// Runs the full primary-side conversion protocol for `index`.
    pub async fn convert_index(
        self: &Arc<Self>,
        index: &str,
        progress: ConvertProgress,
    ) -> QuorixResult<bool> {
        let state = self.core.state();
        let meta = validate_for_convert(&state, index, &self.core.node_id)?;
        let uuid = meta.uuid;
        let name = meta.name.clone();
        let term = meta.allocation.primary_term;
        let total_units = meta.settings.number_of_shards;
        if quorix_http::snapshot_backend::has_active_snapshot(uuid) {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "index [{name}] cannot be converted while a snapshot of it is running"
                ),
            });
        }
        let replicas: Vec<NodeId> = meta
            .allocation
            .in_sync
            .iter()
            .filter(|n| **n != self.core.node_id)
            .cloned()
            .collect();
        progress("validating", 0, total_units);

        let tracker =
            self.trackers
                .get(&ShardKey::whole(uuid))
                .ok_or_else(|| QuorixError::Replication {
                    fault: ReplicationFault::NotPrimary,
                    reason: format!("this node has no active primary tracker for [{name}]"),
                })?;
        if !tracker.serves_term(term) {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: format!("this node is not the active primary of [{name}] term [{term}]"),
            });
        }
        if !tracker.claim_move() {
            return Err(QuorixError::IllegalState {
                reason: format!("another move or conversion is already running for [{name}]"),
            });
        }
        struct ClaimGuard(Arc<super::tracker::ShardTracker>);
        impl Drop for ClaimGuard {
            fn drop(&mut self) {
                self.0.release_move();
            }
        }
        let _claim = ClaimGuard(Arc::clone(&tracker));

        // 1. Block new writes and wait for running ones to drain.
        progress("blocking_writes", 0, total_units);
        let block = tracker.block_writes();
        let limit = Instant::now() + HOLD_LIMIT;
        if !wait_for_no_writes(&tracker, limit).await {
            return Err(QuorixError::Timeout {
                reason: format!("writes on [{name}] did not drain in time for conversion"),
            });
        }

        // 2. Flush unit 0 locally and verify every in-sync replica matches `(max_seq_no, local)`.
        progress("flushing_copies", 0, total_units);
        let engine = Arc::clone(&self.engine);
        let flush_name = name.clone();
        let local = tokio::task::spawn_blocking(move || {
            let whole = ShardKey::whole(uuid);
            engine.shard_flush(whole, &flush_name)?;
            engine.shard_checkpoints(whole)
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("local flush before conversion failed: {err}"),
            caused_by: None,
        })??;
        if local.local != local.max_seq_no {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "index [{name}] has sequence gaps (local_checkpoint={}, max_seq_no={})",
                    local.local, local.max_seq_no
                ),
            });
        }
        let index_ref =
            index_ref_for_placement(ShardKey::whole(uuid), &name, state.placement_version)?;
        for peer in &replicas {
            let timeout = limit
                .saturating_duration_since(Instant::now())
                .max(CALL_TIMEOUT);
            let reply = call_convert_flush(
                &self.core,
                peer,
                &ConvertFlushRequest {
                    index: Some(index_ref.clone()),
                    primary_term: term,
                },
                timeout,
            )
            .await?;
            if reply.max_seq_no != local.max_seq_no || reply.local_checkpoint != local.local {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "copy [{peer}] of [{name}] is at ({}, {}), expected ({}, {})",
                        reply.max_seq_no, reply.local_checkpoint, local.max_seq_no, local.local
                    ),
                });
            }
        }

        // Re-check cluster state after draining and flushing so a replica that became in sync
        // after step 0 (or a changed term) never enters `ConvertLayout` unchecked.
        let pre_commit_state = self.core.state();
        let pre_commit_meta = validate_for_convert(&pre_commit_state, &name, &self.core.node_id)?;
        if pre_commit_meta.allocation.primary_term != term {
            return Err(QuorixError::VersionConflict {
                index: name,
                index_uuid: Some(uuid.to_string()),
                shard: Some(quorix_common::ShardId::new(0)),
                reason: format!(
                    "primary term changed from [{term}] to [{}] before ConvertLayout",
                    pre_commit_meta.allocation.primary_term
                ),
            });
        }
        if !replicas_match_flushed(
            &pre_commit_meta.allocation.in_sync,
            &self.core.node_id,
            &replicas,
        ) {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "in-sync copies of [{name}] changed during flush before conversion"
                ),
            });
        }

        // 3. Commit `ConvertLayout` through the leader. On an unclear outcome, check state and
        // suspend the tracker before dropping `block` so no write slips through while the commit
        // may still be in flight or waiting to be applied.
        progress("committing_layout", 0, total_units);
        let delta = ClusterStateDelta::ConvertLayout {
            index_uuid: uuid,
            primary_term: term,
        };
        let timeout = limit
            .saturating_duration_since(Instant::now())
            .max(CALL_TIMEOUT);
        match self
            .core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, timeout)
            .await
        {
            Ok(_) => {}
            Err(err) => {
                let latest = self.core.state();
                if !latest.index_by_uuid(&uuid).is_some_and(|m| m.is_split()) {
                    if !is_definitive_convert_rejection(&err) {
                        tracker.suspend();
                    }
                    return Err(err);
                }
            }
        }

        // Keep `block` held until the local tracker observes the converting state (or conversion
        // has finished / the index was removed) using a fresh timeout instead of the possibly
        // expired drain deadline.
        let apply_deadline = Instant::now() + CALL_TIMEOUT;
        let mut versions = self.core.raft.subscribe();
        let mut tracker_changes = tracker.subscribe();
        let tracker_ready = |core: &ClusterCore, tracker: &super::tracker::ShardTracker| {
            tracker.is_converting()
                || core.state().index_by_uuid(&uuid).is_none_or(|m| {
                    m.is_split() && m.unit_allocations().all(|(_, a)| !a.is_converting())
                })
        };
        while !tracker_ready(&self.core, &tracker) {
            let woke = tokio::time::timeout_at(apply_deadline, async {
                tokio::select! {
                    r = versions.changed() => r.is_ok(),
                    r = tracker_changes.changed() => r.is_ok(),
                }
            })
            .await;
            if !matches!(woke, Ok(true)) {
                break;
            }
        }
        if !tracker_ready(&self.core, &tracker) {
            tracker.suspend();
            return Err(QuorixError::Timeout {
                reason: format!(
                    "timed out waiting for local tracker to apply ConvertLayout for [{name}]"
                ),
            });
        }
        // Wait for our own local conversion (if not already started by StateListener).
        progress("converting_files", 0, total_units);
        self.convert_local_index(uuid).await?;
        drop(block);

        // 4. Wait until every remaining copy finishes converting; fail stuck non-sole nodes.
        let wait_deadline = Instant::now() + CONVERT_WAIT_LIMIT;
        let mut shards_acknowledged = true;
        loop {
            let cur = self.core.state();
            let Some(meta) = cur.index_by_uuid(&uuid) else {
                return Err(QuorixError::IndexNotFound {
                    index: name,
                    index_uuid: Some(uuid.to_string()),
                });
            };
            let mut still_converting = Vec::new();
            for (_, alloc) in meta.unit_allocations() {
                for node in &alloc.converting {
                    if !still_converting.contains(node) {
                        still_converting.push(node.clone());
                    }
                }
            }
            if still_converting.is_empty() {
                break;
            }
            let ready_count = u32::try_from(
                meta.allocation
                    .in_sync
                    .iter()
                    .filter(|n| !still_converting.contains(n))
                    .count(),
            )
            .unwrap_or(u32::MAX);
            progress(
                "waiting_for_copies",
                ready_count.min(total_units),
                total_units,
            );
            if Instant::now() >= wait_deadline {
                let mut fail_targets: Vec<(NodeId, u32, u64)> = Vec::new();
                for stuck in still_converting {
                    if stuck == self.core.node_id {
                        continue;
                    }
                    for (unit, alloc) in meta.unit_allocations() {
                        // Never fail a copy unless at least one other copy is already
                        // in sync and finished converting for this unit.
                        if alloc.in_sync.contains(&stuck)
                            && alloc
                                .in_sync
                                .iter()
                                .any(|n| *n != stuck && !alloc.converting.contains(n))
                        {
                            fail_targets.push((stuck.clone(), unit, alloc.primary_term));
                        }
                    }
                }
                shards_acknowledged = false;
                if fail_targets.is_empty() {
                    return Err(QuorixError::Timeout {
                        reason: format!(
                            "conversion of [{name}] timed out waiting for local copies to become ready"
                        ),
                    });
                }
                for (stuck, unit, primary_term) in fail_targets {
                    let delta = ClusterStateDelta::CopyFailed {
                        index_uuid: uuid,
                        shard: unit,
                        node_id: stuck,
                        primary_term,
                    };
                    let _ = self
                        .core
                        .raft
                        .apply_delta_at_leader(delta, &self.core.forwarder, CALL_TIMEOUT)
                        .await;
                }
                continue;
            }
            let slice = wait_deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_secs(1));
            let _ = tokio::time::timeout(slice, versions.changed()).await;
        }
        progress("done", total_units, total_units);
        Ok(shards_acknowledged)
    }

    /// Converts this node's own copy of `uuid` if the state marks it converting on every unit,
    /// or discards an obsolete whole `<uuid>/0` if the node is no longer converting on all units.
    pub async fn convert_local_index(&self, uuid: IndexUuid) -> QuorixResult<()> {
        let Some(_guard) = try_claim(&self.in_flight, uuid) else {
            return Ok(());
        };
        let state = self.core.state();
        let Some(meta) = state.index_by_uuid(&uuid).cloned() else {
            return Ok(());
        };
        if !meta.is_split() {
            return Ok(());
        }
        let me = self.core.node_id.clone();
        let should_report_ready = {
            let core = Arc::clone(&self.core);
            let engine = Arc::clone(&self.engine);
            let persistence = Arc::clone(&self.persistence);
            let meta = meta.clone();
            let me_clone = me.clone();
            tokio::task::spawn_blocking(move || {
                convert_local_blocking(&core, &engine, &persistence, &meta, &me_clone)
            })
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("local shard conversion failed: {err}"),
                caused_by: None,
            })??
        };
        // Re-check cluster state so a slow copy failed mid-conversion never reports ready.
        let still_member = self.core.state().index_by_uuid(&uuid).is_some_and(|m| {
            m.unit_allocations()
                .all(|(_, alloc)| alloc.in_sync.contains(&me) && alloc.converting.contains(&me))
        });
        if should_report_ready && still_member {
            let delta = ClusterStateDelta::ConversionReady {
                index_uuid: uuid,
                node_id: me,
            };
            self.core
                .raft
                .apply_delta_at_leader(delta, &self.core.forwarder, CALL_TIMEOUT)
                .await?;
        }
        Ok(())
    }
}

fn is_definitive_convert_rejection(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::IllegalArgument { .. }
            | QuorixError::VersionConflict { .. }
            | QuorixError::IndexNotFound { .. }
            | QuorixError::IndexClosed { .. }
    )
}

fn replicas_match_flushed(in_sync: &[NodeId], me: &NodeId, flushed: &[NodeId]) -> bool {
    let mut current: Vec<&NodeId> = in_sync.iter().filter(|n| *n != me).collect();
    let mut expected: Vec<&NodeId> = flushed.iter().collect();
    current.sort();
    expected.sort();
    current == expected
}

fn still_converting_member(core: &ClusterCore, uuid: IndexUuid, me: &NodeId) -> bool {
    core.state().index_by_uuid(&uuid).is_some_and(|meta| {
        meta.is_split()
            && meta
                .unit_allocations()
                .all(|(_, alloc)| alloc.in_sync.contains(me) && alloc.converting.contains(me))
    })
}

fn convert_local_blocking(
    core: &ClusterCore,
    engine: &SingleNodeEngine,
    persistence: &DiskNodePersistence,
    meta: &IndexMetadata,
    me: &NodeId,
) -> QuorixResult<bool> {
    let uuid = meta.uuid;
    let name = &meta.name;
    let index_dir = persistence.index_dir_for(name, uuid);
    let layout = inspect_index_layout(&index_dir)?;
    let action = reconcile_disk_layout(layout, meta, me);
    let whole = ShardKey::whole(uuid);
    match action {
        LayoutAction::ConvertLocal => {
            if engine.shard_has_local_copy(whole) {
                engine.shard_flush(whole, name)?;
            }
            let _ = engine.detach_unit_zero(uuid)?;
            persistence.close_shard_handle(whole)?;
            let opts = SplitOptions {
                number_of_shards: meta.settings.number_of_shards,
                math: meta.shard_math(),
                source_closed: true,
                expected_uuid: Some(uuid),
            };
            let _ = split_shard_files(&index_dir.join("0"), opts)?;
            // If this node was failed out while splitting, do not reopen its copy as in sync.
            if !still_converting_member(core, uuid, me) {
                return Ok(false);
            }
            let latest_state = core.state();
            let latest = latest_state.index_by_uuid(&uuid).map_or(meta, Arc::as_ref);
            open_missing_units(engine, persistence, latest, me)?;
            Ok(true)
        }
        LayoutAction::Open => {
            if !still_converting_member(core, uuid, me) {
                return Ok(false);
            }
            open_missing_units(engine, persistence, meta, me)?;
            Ok(true)
        }
        LayoutAction::DiscardAndRecover => {
            let _ = engine.detach_unit_zero(uuid)?;
            persistence.close_shard_handle(whole)?;
            discard_whole_dir(&index_dir)?;
            Ok(false)
        }
        LayoutAction::Absent => Ok(false),
        LayoutAction::RefuseSplitOnWhole => Err(QuorixError::StorageCorruption {
            reason: format!("index [{name}] has split files on disk while state is whole"),
            caused_by: None,
        }),
        LayoutAction::RefuseMissingSplitMarker => Err(QuorixError::StorageCorruption {
            reason: format!(
                "index [{name}] is split in state but shard 0 on [{me}] has no SPLIT_UNIT marker"
            ),
            caused_by: None,
        }),
        LayoutAction::RefuseCountMismatch {
            disk_shards,
            state_shards,
        } => Err(QuorixError::StorageCorruption {
            reason: format!(
                "index [{name}] has [{disk_shards}] shards on disk but cluster state expects [{state_shards}]"
            ),
            caused_by: None,
        }),
    }
}

fn open_missing_units(
    engine: &SingleNodeEngine,
    persistence: &DiskNodePersistence,
    meta: &IndexMetadata,
    me: &NodeId,
) -> QuorixResult<()> {
    for (unit, alloc) in meta.unit_allocations() {
        let key = ShardKey::new(meta.uuid, unit);
        if engine.is_unit_open(meta.uuid, unit) {
            continue;
        }
        if !alloc.in_sync.contains(me) {
            continue;
        }
        if !persistence.has_local_copy(&meta.name, key)? {
            continue;
        }
        let complete_holes = without_other_copies(alloc, me);
        let _ = restore_local_index(engine, persistence, &meta.name, key, complete_holes)?;
    }
    Ok(())
}

fn validate_for_convert(
    state: &ClusterState,
    index: &str,
    me: &NodeId,
) -> QuorixResult<Arc<IndexMetadata>> {
    if state.placement_version < SHARD_PLACEMENT_VERSION {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "converting an index layout requires placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                state.placement_version
            ),
        });
    }
    let meta = state
        .index_by_name(index)
        .cloned()
        .ok_or_else(|| QuorixError::IndexNotFound {
            index: index.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        })?;
    if meta.is_split() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("index [{}] is already split into shards", meta.name),
        });
    }
    if meta.settings.number_of_shards <= 1 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "index [{}] has only [{}] shard; nothing to convert",
                meta.name, meta.settings.number_of_shards
            ),
        });
    }
    if meta
        .settings
        .extra
        .get("index.state")
        .is_some_and(|v| v == "close")
    {
        return Err(QuorixError::IndexClosed {
            index: meta.name.clone(),
            index_uuid: meta.uuid.to_hyphenated_string(),
        });
    }
    let alloc = &meta.allocation;
    if alloc.is_moving() || !alloc.recovering.is_empty() || alloc.is_converting() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "index [{}] cannot be converted while a copy is moving, recovering, or converting",
                meta.name
            ),
        });
    }
    if alloc.primary.as_ref() != Some(me) {
        return Err(QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            reason: format!("this node is not the primary of [{}]", meta.name),
        });
    }
    Ok(meta)
}

impl StateListener for ConversionCoordinator {
    fn state_applied(&self, state: &Arc<ClusterState>) {
        let me = &self.core.node_id;
        for meta in state.indices.values() {
            if !meta.is_split() {
                continue;
            }
            let needs_local = meta
                .unit_allocations()
                .any(|(_, alloc)| alloc.converting.contains(me));
            if !needs_local {
                continue;
            }
            let uuid = meta.uuid;
            let name = meta.name.clone();
            let Some(guard) = try_claim(&self.in_flight, uuid) else {
                continue;
            };
            let core = Arc::clone(&self.core);
            let engine = Arc::clone(&self.engine);
            let persistence = Arc::clone(&self.persistence);
            self.runtime.spawn(async move {
                let _guard = guard;
                let state = core.state();
                let Some(meta) = state.index_by_uuid(&uuid).cloned() else {
                    return;
                };
                let me = core.node_id.clone();
                let core_check = Arc::clone(&core);
                let ready = tokio::task::spawn_blocking(move || {
                    convert_local_blocking(&core_check, &engine, &persistence, &meta, &me)
                })
                .await;
                match ready {
                    Ok(Ok(true)) if still_converting_member(&core, uuid, &core.node_id) => {
                        let delta = ClusterStateDelta::ConversionReady {
                            index_uuid: uuid,
                            node_id: core.node_id.clone(),
                        };
                        if let Err(err) = core
                            .raft
                            .apply_delta_at_leader(delta, &core.forwarder, CALL_TIMEOUT)
                            .await
                        {
                            core.logger.warn(
                                "conversion",
                                "ready_not_committed",
                                &[("index", &name), ("error", &err.to_string())],
                            );
                        }
                    }
                    // Already removed from converting or no local conversion needed.
                    Ok(Ok(_)) => {}
                    Ok(Err(err)) => core.logger.warn(
                        "conversion",
                        "local_convert_failed",
                        &[("index", &name), ("error", &err.to_string())],
                    ),
                    Err(err) => core.logger.warn(
                        "conversion",
                        "local_convert_panicked",
                        &[("index", &name), ("error", &err.to_string())],
                    ),
                }
            });
        }
    }
}

struct ConvertRpcHandler {
    engine: Arc<SingleNodeEngine>,
}

impl NodeCallHandler for ConvertRpcHandler {
    fn handle(&self, call: NodeCallContext) -> BoxFuture<'_, Result<(), NodeCallError>> {
        Box::pin(async move {
            if call.method != METHOD_CONVERT_FLUSH {
                return Err(NodeCallError::unsupported_method(&call.method));
            }
            let bytes = call.body.collect(MAX_SMALL_ANSWER_BYTES).await?;
            let req: ConvertFlushRequest = decode_message(&bytes)?;
            let Some(index) = req.index.as_ref() else {
                return Err(NodeCallError::new(
                    400,
                    "illegal_argument_exception",
                    "convert.flush names no index",
                    false,
                ));
            };
            let key = index.shard_key()?;
            let name = index.name.clone();
            let req_term = req.primary_term;
            let engine = Arc::clone(&self.engine);
            let res = tokio::task::spawn_blocking(move || -> QuorixResult<ConvertFlushReply> {
                let before = engine.shard_checkpoints(key)?;
                if before.primary_term > req_term {
                    return Err(QuorixError::Replication {
                        fault: ReplicationFault::StalePrimaryTerm {
                            known: before.primary_term,
                            got: req_term,
                        },
                        reason: format!(
                            "convert.flush term [{req_term}] is below copy term [{}]",
                            before.primary_term
                        ),
                    });
                }
                engine.shard_flush(key, &name)?;
                let after = engine.shard_checkpoints(key)?;
                Ok(ConvertFlushReply {
                    max_seq_no: after.max_seq_no,
                    local_checkpoint: after.local,
                    fault: None,
                })
            })
            .await
            .map_err(|err| {
                NodeCallError::new(
                    500,
                    "internal_exception",
                    format!("convert.flush task failed: {err}"),
                    false,
                )
            })?;
            let reply = match res {
                Ok(reply) => reply,
                Err(err) => match Fault::from_error(&err) {
                    Some(fault) => ConvertFlushReply {
                        max_seq_no: -1,
                        local_checkpoint: -1,
                        fault: Some(fault),
                    },
                    None => return Err(handler_failure(&err)),
                },
            };
            respond_bytes(&call.respond, &encode_message(&reply)).await
        })
    }
}

async fn call_convert_flush(
    core: &ClusterCore,
    peer: &NodeId,
    request: &ConvertFlushRequest,
    timeout: Duration,
) -> QuorixResult<ConvertFlushReply> {
    let bytes = call_collect(
        &core.network,
        peer,
        CallSpec {
            class: CallClass::Bulk,
            method: METHOD_CONVERT_FLUSH,
            header: Vec::new(),
            body: encode_message(request),
            timeout,
        },
        MAX_SMALL_ANSWER_BYTES,
    )
    .await
    .map_err(|err| super::wire::call_error(&err))?;
    let reply: ConvertFlushReply =
        decode_message(&bytes).map_err(|err| super::wire::call_error(&err))?;
    if let Some(fault) = reply.fault {
        return Err(fault.into_error());
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::IndexSettings;

    fn nid(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    struct FakeDriver {
        term: u64,
        replicas: Vec<NodeId>,
        validate_err: Option<QuorixError>,
        block_err: Option<QuorixError>,
        local_cp: (i64, i64),
        local_flush_err: Option<QuorixError>,
        replica_cps: Vec<(NodeId, QuorixResult<(i64, i64)>)>,
        commit_result: QuorixResult<bool>,
        convert_err: Option<QuorixError>,
        remaining_polls: Vec<Vec<NodeId>>,
        can_fail: bool,
        failed: Vec<(NodeId, u64)>,
        blocked: bool,
        events: Vec<String>,
    }

    impl FakeDriver {
        fn happy(replicas: Vec<NodeId>) -> Self {
            let replica_cps = replicas.iter().map(|n| (n.clone(), Ok((12, 12)))).collect();
            Self {
                term: 3,
                replicas,
                validate_err: None,
                block_err: None,
                local_cp: (12, 12),
                local_flush_err: None,
                replica_cps,
                commit_result: Ok(true),
                convert_err: None,
                remaining_polls: vec![Vec::new()],
                can_fail: true,
                failed: Vec::new(),
                blocked: false,
                events: Vec::new(),
            }
        }
    }

    impl ConvertDriver for FakeDriver {
        fn validate(&mut self) -> QuorixResult<(u64, Vec<NodeId>)> {
            self.events.push("validate".to_owned());
            if let Some(err) = self.validate_err.take() {
                return Err(err);
            }
            Ok((self.term, self.replicas.clone()))
        }

        fn block_and_drain(&mut self) -> QuorixResult<()> {
            self.events.push("block".to_owned());
            if let Some(err) = self.block_err.take() {
                return Err(err);
            }
            self.blocked = true;
            Ok(())
        }

        fn flush_local(&mut self) -> QuorixResult<(i64, i64)> {
            self.events.push("flush_local".to_owned());
            if let Some(err) = self.local_flush_err.take() {
                return Err(err);
            }
            Ok(self.local_cp)
        }

        fn flush_replica(&mut self, node: &NodeId, term: u64) -> QuorixResult<(i64, i64)> {
            self.events.push(format!("flush_replica:{node}:{term}"));
            let pos = self
                .replica_cps
                .iter()
                .position(|(n, _)| n == node)
                .expect("replica configured");
            self.replica_cps[pos].1.clone()
        }

        fn commit_convert_layout(&mut self, term: u64) -> QuorixResult<bool> {
            self.events.push(format!("commit:{term}"));
            self.commit_result.clone()
        }

        fn convert_local_and_report(&mut self) -> QuorixResult<()> {
            self.events.push("convert_local".to_owned());
            if let Some(err) = self.convert_err.take() {
                return Err(err);
            }
            Ok(())
        }

        fn remaining_converting(&mut self) -> Vec<NodeId> {
            if self.remaining_polls.len() > 1 {
                self.remaining_polls.remove(0)
            } else {
                self.remaining_polls.first().cloned().unwrap_or_default()
            }
        }

        fn can_fail_converting(&mut self, _node: &NodeId) -> bool {
            self.can_fail
        }

        fn fail_converting_node(&mut self, node: &NodeId, term: u64) -> QuorixResult<()> {
            self.events.push(format!("fail:{node}:{term}"));
            self.failed.push((node.clone(), term));
            Ok(())
        }

        fn release_block(&mut self) {
            self.events.push("release".to_owned());
            self.blocked = false;
        }
    }

    #[test]
    fn controlled_sequence_runs_in_strict_order_and_releases_block() {
        let mut driver = FakeDriver::happy(vec![nid("b"), nid("c")]);
        let outcome = run_convert_sequence(&mut driver, 3).expect("happy conversion");
        assert_eq!(outcome.phase, ConvertPhase::Done);
        assert!(outcome.shards_acknowledged);
        assert!(outcome.layout_committed);
        assert!(!driver.blocked);
        assert_eq!(
            driver.events,
            vec![
                "validate",
                "block",
                "flush_local",
                "flush_replica:b:3",
                "flush_replica:c:3",
                "commit:3",
                "convert_local",
                "release",
            ]
        );
    }

    #[test]
    fn controlled_sequence_aborts_before_commit_on_mismatch_or_gap_and_releases_block() {
        let mut mismatch = FakeDriver::happy(vec![nid("b")]);
        mismatch.replica_cps[0].1 = Ok((11, 11));
        assert!(run_convert_sequence(&mut mismatch, 2).is_err());
        assert!(!mismatch.blocked);
        assert!(!mismatch.events.iter().any(|e| e.starts_with("commit:")));

        let mut gapped = FakeDriver::happy(vec![nid("b")]);
        gapped.local_cp = (12, 10);
        assert!(run_convert_sequence(&mut gapped, 2).is_err());
        assert!(!gapped.blocked);
        assert!(
            !gapped
                .events
                .iter()
                .any(|e| e.starts_with("flush_replica:"))
        );

        let mut refused = FakeDriver::happy(vec![nid("b")]);
        refused.commit_result = Ok(false);
        let outcome = run_convert_sequence(&mut refused, 2).expect("aborted outcome");
        assert_eq!(outcome.phase, ConvertPhase::Aborted);
        assert!(!outcome.layout_committed);
        assert!(!refused.blocked);
        assert!(!refused.events.iter().any(|e| e == "convert_local"));
    }

    #[test]
    fn controlled_sequence_fails_stuck_replica_and_reports_unacknowledged() {
        let mut driver = FakeDriver::happy(vec![nid("b"), nid("c")]);
        driver.remaining_polls = vec![vec![nid("c")], vec![nid("c")]];
        let outcome = run_convert_sequence(&mut driver, 2).expect("finishes after failing stuck");
        assert_eq!(outcome.phase, ConvertPhase::Done);
        assert!(!outcome.shards_acknowledged);
        assert!(outcome.layout_committed);
        assert!(!driver.blocked);
        assert_eq!(driver.failed, vec![(nid("c"), 3)]);
    }

    #[test]
    fn disk_layout_reconciliation_never_opens_whole_copy_as_split_unit_zero() {
        use crate::split_files::DiskShardLayout;

        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let make_node = |name: &str| quorix_common::ClusterNode {
            id: nid(name),
            raft_id: quorix_common::ClusterNode::raft_id_for(&nid(name)),
            name: name.to_owned(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["data".to_owned()],
            version: "1.0.0".to_owned(),
            attributes: std::collections::BTreeMap::new(),
            present: true,
            placement_version: SHARD_PLACEMENT_VERSION,
            process_id: format!("{name}-1"),
        };
        for name in ["a", "b"] {
            state = state
                .apply_delta_pure(ClusterStateDelta::NodeJoined {
                    node: make_node(name),
                })
                .expect("join")
                .next_state;
        }
        state = state
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![nid("a"), nid("b")],
            })
            .expect("v1")
            .next_state;
        for name in ["a", "b"] {
            state = state
                .apply_delta_pure(ClusterStateDelta::NodeJoined {
                    node: make_node(name),
                })
                .expect("rejoin")
                .next_state;
        }
        state = state
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: SHARD_PLACEMENT_VERSION,
                nodes: vec![nid("a"), nid("b")],
            })
            .expect("v2")
            .next_state;
        let uuid = IndexUuid::from_bytes([9; 16]);
        state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                uuid,
                name: "logs".to_owned(),
                settings: IndexSettings::new(2, 1),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
            })
            .expect("create")
            .next_state;
        let whole_meta = state.index_by_uuid(&uuid).expect("whole").clone();
        assert_eq!(
            reconcile_disk_layout(DiskShardLayout::Whole, &whole_meta, &nid("a")),
            LayoutAction::Open
        );
        assert_eq!(
            reconcile_disk_layout(
                DiskShardLayout::Split {
                    recorded_shards: Some(2),
                    highest_shard: 1
                },
                &whole_meta,
                &nid("a")
            ),
            LayoutAction::RefuseSplitOnWhole
        );

        let term = whole_meta.allocation.primary_term;
        let rec_id = whole_meta.allocation.recovery_ids.get(&nid("b")).copied();
        state = state
            .apply_delta_pure(ClusterStateDelta::CopyStarted {
                index_uuid: uuid,
                shard: 0,
                node_id: nid("b"),
                primary_term: term,
                recovery_id: rec_id,
            })
            .expect("copy started")
            .next_state;
        state = state
            .apply_delta_pure(ClusterStateDelta::ConvertLayout {
                index_uuid: uuid,
                primary_term: term,
            })
            .expect("convert layout")
            .next_state;
        let converting_meta = state.index_by_uuid(&uuid).expect("converting").clone();
        assert_eq!(
            reconcile_disk_layout(DiskShardLayout::Whole, &converting_meta, &nid("b")),
            LayoutAction::ConvertLocal
        );
        // After other shards move away, unit 0 with SPLIT_UNIT still opens as split.
        assert_eq!(
            reconcile_disk_layout(
                DiskShardLayout::Split {
                    recorded_shards: Some(2),
                    highest_shard: 0
                },
                &converting_meta,
                &nid("a")
            ),
            LayoutAction::Open
        );
        assert_eq!(
            reconcile_disk_layout(
                DiskShardLayout::Split {
                    recorded_shards: Some(3),
                    highest_shard: 0
                },
                &converting_meta,
                &nid("a")
            ),
            LayoutAction::RefuseCountMismatch {
                disk_shards: 3,
                state_shards: 2
            }
        );

        // Once b is no longer converting (failed away), its old whole <uuid>/0 is discarded.
        state = state
            .apply_delta_pure(ClusterStateDelta::CopyFailed {
                index_uuid: uuid,
                shard: 0,
                node_id: nid("b"),
                primary_term: term,
            })
            .expect("fail b on 0")
            .next_state;
        let after_fail = state.index_by_uuid(&uuid).expect("after fail").clone();
        // Wait: b is failed out and removed from in_sync/converting, so old whole <uuid>/0 is discarded.
        assert_eq!(
            reconcile_disk_layout(DiskShardLayout::Whole, &after_fail, &nid("b")),
            LayoutAction::DiscardAndRecover
        );
        // Sole remaining copy with a whole layout keeps its files and fails only that index.
        state = state
            .apply_delta_pure(ClusterStateDelta::ConversionReady {
                index_uuid: uuid,
                node_id: nid("a"),
            })
            .expect("a ready")
            .next_state;
        let ready_meta = state.index_by_uuid(&uuid).expect("ready").clone();
        assert_eq!(
            reconcile_disk_layout(DiskShardLayout::Whole, &ready_meta, &nid("a")),
            LayoutAction::RefuseMissingSplitMarker
        );
    }

    #[test]
    fn controlled_sequence_does_not_fail_last_ready_copy() {
        let mut driver = FakeDriver::happy(vec![nid("b")]);
        driver.remaining_polls = vec![vec![nid("b")]];
        driver.can_fail = false;
        let outcome = run_convert_sequence(&mut driver, 1).expect("finishes without failing");
        assert_eq!(outcome.phase, ConvertPhase::Done);
        assert!(!outcome.shards_acknowledged);
        assert!(driver.failed.is_empty());
        assert!(!driver.blocked);
    }

    #[test]
    fn ambiguous_convert_errors_and_in_sync_drift_are_detected() {
        assert!(is_definitive_convert_rejection(
            &QuorixError::IllegalArgument {
                reason: "already split".to_owned(),
            }
        ));
        assert!(is_definitive_convert_rejection(
            &QuorixError::VersionConflict {
                index: "logs".to_owned(),
                index_uuid: None,
                shard: Some(quorix_common::ShardId::new(0)),
                reason: "stale term".to_owned(),
            }
        ));
        assert!(!is_definitive_convert_rejection(&QuorixError::Timeout {
            reason: "leader reply lost".to_owned(),
        }));
        assert!(!is_definitive_convert_rejection(
            &QuorixError::ServiceUnavailable {
                reason: "unreachable".to_owned(),
            }
        ));

        assert!(replicas_match_flushed(
            &[nid("a"), nid("c"), nid("b")],
            &nid("a"),
            &[nid("b"), nid("c")],
        ));
        assert!(!replicas_match_flushed(
            &[nid("a"), nid("b"), nid("c")],
            &nid("a"),
            &[nid("b")],
        ));
        assert!(!replicas_match_flushed(&[nid("a")], &nid("a"), &[nid("b")],));
    }
}
