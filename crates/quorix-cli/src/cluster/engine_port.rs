//! The calls the cluster runtime makes into the engine, in one place.
//!
//! The engine follows the cluster state through `apply_cluster_state` and reports the copies
//! that still have to be recovered through `pending_recoveries`. A copy that the state calls in
//! sync and whose files are here (a node that left its standalone life, for example) is opened
//! from those files as soon as the state names it, so no second start is needed.

use std::sync::Arc;

use quorix_common::{ClusterState, IndexAllocation, IndexUuid, NodeId, QuorixResult};
use quorix_http::SingleNodeEngine;

use crate::storage_backend::DiskNodePersistence;

/// A copy this node has to obtain: index identity, name and the primary term of the state.
pub type PendingRecovery = (IndexUuid, String, u64);

/// What the cluster runtime needs from the engine.
pub trait EnginePort: Send + Sync + 'static {
    /// Brings the local copies in line with `state`. Called on a blocking thread, with the
    /// latest state after every change, and again after a failure.
    fn apply_cluster_state(&self, state: &Arc<ClusterState>) -> QuorixResult<()>;

    /// Copies the state wants here that the node does not hold yet, sorted by index name.
    fn pending_recoveries(&self) -> Vec<PendingRecovery>;
}

/// `true` when no other node is listed in sync: nothing can be missing here that another copy
/// has, so holes in the log are no-ops.
#[must_use]
pub fn without_other_copies(allocation: &IndexAllocation, me: &NodeId) -> bool {
    allocation.in_sync.iter().all(|node| node == me)
}

/// Opens the index from its files: segments, live documents and the log above the last commit.
/// Returns the number of segments and of replayed log records.
pub fn restore_local_index(
    engine: &SingleNodeEngine,
    persistence: &DiskNodePersistence,
    name: &str,
    uuid: IndexUuid,
    complete_holes: bool,
) -> QuorixResult<(usize, usize)> {
    let rec = persistence.recover_index(name, uuid)?;
    let segments = rec.segment_paths.len();
    let records = rec.wal_records.len();
    engine.restore_index_from_storage(
        &rec.name,
        rec.uuid,
        rec.segment_paths,
        rec.live_docs,
        |path| persistence.open_qseg_mmap(path),
    )?;
    engine.finish_recovery(
        &rec.name,
        rec.committed_max_seq_no,
        rec.primary_term,
        rec.global_checkpoint,
        rec.wal_records,
        complete_holes,
    )?;
    Ok((segments, records))
}

/// The engine of the node.
pub struct RealEngine {
    engine: Arc<SingleNodeEngine>,
    persistence: Arc<DiskNodePersistence>,
}

impl RealEngine {
    /// Wraps the engine and the persistence it keeps its files with.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, persistence: Arc<DiskNodePersistence>) -> Self {
        Self {
            engine,
            persistence,
        }
    }

    /// Whether the state lists this node as in sync for the index and its files are here: the
    /// copy is opened from them, not recovered.
    fn opens_from_files(
        &self,
        state: &ClusterState,
        me: &NodeId,
        uuid: IndexUuid,
        name: &str,
    ) -> bool {
        state
            .index_by_uuid(&uuid)
            .is_some_and(|meta| meta.allocation.in_sync.contains(me))
            && self.persistence.has_local_copy(name, uuid).unwrap_or(false)
    }

    /// Opens the copies that the state lists as in sync here and that have files: the first
    /// error is returned after all were tried.
    fn open_listed_copies(&self, state: &ClusterState) -> QuorixResult<()> {
        let me = self.engine.cluster().local_node_id();
        let mut first_error = None;
        for (uuid, name, _term) in self.engine.pending_recoveries() {
            if !self.opens_from_files(state, &me, uuid, &name) {
                continue;
            }
            let complete_holes = state
                .index_by_uuid(&uuid)
                .is_some_and(|meta| without_other_copies(&meta.allocation, &me));
            if let Err(err) =
                restore_local_index(&self.engine, &self.persistence, &name, uuid, complete_holes)
            {
                first_error.get_or_insert(err);
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

impl EnginePort for RealEngine {
    fn apply_cluster_state(&self, state: &Arc<ClusterState>) -> QuorixResult<()> {
        let applied = self.engine.apply_cluster_state();
        // Opening copies from files goes on even when a part of the state failed to apply.
        let opened = self.open_listed_copies(state);
        applied.and(opened)
    }

    fn pending_recoveries(&self) -> Vec<PendingRecovery> {
        let state = self.engine.metadata_store().current_state();
        let me = self.engine.cluster().local_node_id();
        let mut pending = self.engine.pending_recoveries();
        pending.retain(|(uuid, name, _)| !self.opens_from_files(&state, &me, *uuid, name));
        pending
    }
}
