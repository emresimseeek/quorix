//! The calls the cluster runtime makes into the engine, in one place.
//!
//! The engine follows the cluster state through `apply_cluster_state` and reports the copies
//! that still have to be recovered through `pending_recoveries`. A copy that the state calls in
//! sync and whose files are here (a node that left its standalone life, for example) is opened
//! from those files as soon as the state names it, so no second start is needed.

use std::sync::Arc;

use quorix_common::{
    ClusterState, IndexAllocation, IndexMetadata, IndexUuid, NodeId, QuorixResult, ShardKey,
};
pub use quorix_http::engine::RoutedPipelineOutput;
use quorix_http::{
    Checkpoints, RecoverySource, RecoveryTarget, ReplicaCheckpoints, ReplicatedOp,
    SingleNodeEngine, WriteOptions, WriteOutcome,
};

use crate::storage_backend::DiskNodePersistence;

/// A copy this node has to obtain: shard key, name and the primary term of the state.
pub type PendingRecovery = (ShardKey, String, u64);

/// Per-shard engine operations needed by replication, promotion, recovery, writes, and
/// maintenance.
pub trait ShardEngineOps: Send + Sync + 'static {
    fn shard_has_local_copy(&self, key: ShardKey) -> bool;
    fn shard_checkpoints(&self, key: ShardKey) -> QuorixResult<Checkpoints>;
    fn shard_set_global_checkpoint(&self, key: ShardKey, global: i64) -> QuorixResult<()>;
    fn shard_set_primary_term(&self, key: ShardKey, term: u64) -> QuorixResult<()>;
    fn shard_fill_gaps(&self, key: ShardKey, term: u64) -> QuorixResult<()>;
    fn shard_is_recovering(&self, key: ShardKey) -> bool;
    fn shard_apply_replicated_ops(
        &self,
        key: ShardKey,
        term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
    ) -> QuorixResult<ReplicaCheckpoints>;
    fn shard_ops_above(&self, key: ShardKey, above: i64) -> QuorixResult<Vec<ReplicatedOp>>;
    fn shard_ops_page_above(
        &self,
        key: ShardKey,
        above: i64,
        max_bytes: usize,
    ) -> QuorixResult<(Vec<ReplicatedOp>, bool)>;
    fn shard_open_recovery_source(&self, key: ShardKey) -> QuorixResult<RecoverySource>;
    fn shard_recovery_target(
        self: &Arc<Self>,
        meta: &IndexMetadata,
        shard: u32,
    ) -> QuorixResult<RecoveryTarget>;
    fn shard_index_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome>;
    fn shard_delete_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome>;
    fn shard_refresh(&self, key: ShardKey, name: &str) -> QuorixResult<()>;
    fn shard_flush(&self, key: ShardKey, name: &str) -> QuorixResult<()>;
    fn shard_forcemerge(
        &self,
        key: ShardKey,
        name: &str,
        max_num_segments: Option<u64>,
        only_expunge_deletes: bool,
        flush: bool,
    ) -> QuorixResult<()>;
    fn shard_clear_cache(&self, key: ShardKey, name: &str) -> QuorixResult<u64>;
    fn shard_run_ingest_pipeline(
        &self,
        index: &str,
        id: Option<&str>,
        routing: Option<&str>,
        source: &[u8],
        override_pipeline: Option<&str>,
    ) -> QuorixResult<Option<RoutedPipelineOutput>>;
}

impl ShardEngineOps for SingleNodeEngine {
    fn shard_has_local_copy(&self, key: ShardKey) -> bool {
        self.has_local_shard(key)
    }

    fn shard_checkpoints(&self, key: ShardKey) -> QuorixResult<Checkpoints> {
        self.checkpoints_of(key)
    }

    fn shard_set_global_checkpoint(&self, key: ShardKey, global: i64) -> QuorixResult<()> {
        self.set_global_checkpoint_of(key, global)
    }

    fn shard_set_primary_term(&self, key: ShardKey, term: u64) -> QuorixResult<()> {
        self.set_primary_term_of(key, term).map(|_| ())
    }

    fn shard_fill_gaps(&self, key: ShardKey, term: u64) -> QuorixResult<()> {
        self.fill_gaps_of(key, term).map(|_| ())
    }

    fn shard_is_recovering(&self, key: ShardKey) -> bool {
        self.is_recovering_shard(key)
    }

    fn shard_apply_replicated_ops(
        &self,
        key: ShardKey,
        term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
    ) -> QuorixResult<ReplicaCheckpoints> {
        self.apply_replicated_ops_of(key, term, ops, refresh)
    }

    fn shard_ops_above(&self, key: ShardKey, above: i64) -> QuorixResult<Vec<ReplicatedOp>> {
        self.ops_above_of(key, above)
    }

    fn shard_ops_page_above(
        &self,
        key: ShardKey,
        above: i64,
        max_bytes: usize,
    ) -> QuorixResult<(Vec<ReplicatedOp>, bool)> {
        self.ops_page_above_of(key, above, max_bytes)
    }

    fn shard_open_recovery_source(&self, key: ShardKey) -> QuorixResult<RecoverySource> {
        self.open_recovery_source_of(key)
    }

    fn shard_recovery_target(
        self: &Arc<Self>,
        meta: &IndexMetadata,
        shard: u32,
    ) -> QuorixResult<RecoveryTarget> {
        self.recovery_target_of(meta, shard)
    }

    fn shard_index_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        self.index_unit_doc_here(key, name, id, source, opts)
    }

    fn shard_delete_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        self.delete_unit_doc_here(key, name, id, opts)
    }

    fn shard_refresh(&self, key: ShardKey, name: &str) -> QuorixResult<()> {
        self.refresh_unit(key, name)
    }

    fn shard_flush(&self, key: ShardKey, name: &str) -> QuorixResult<()> {
        self.flush_unit(key, name)
    }

    fn shard_forcemerge(
        &self,
        key: ShardKey,
        name: &str,
        max_num_segments: Option<u64>,
        only_expunge_deletes: bool,
        flush: bool,
    ) -> QuorixResult<()> {
        self.forcemerge_unit(key, name, max_num_segments, only_expunge_deletes, flush)
    }

    fn shard_clear_cache(&self, key: ShardKey, name: &str) -> QuorixResult<u64> {
        self.clear_cache_unit(key, name)
    }

    fn shard_run_ingest_pipeline(
        &self,
        index: &str,
        id: Option<&str>,
        routing: Option<&str>,
        source: &[u8],
        override_pipeline: Option<&str>,
    ) -> QuorixResult<Option<RoutedPipelineOutput>> {
        self.run_ingest_pipeline(index, id, routing, source, override_pipeline)
    }
}

/// Resolves `(initial_pipeline, final_pipeline)` from `state` for `index`.
#[must_use]
pub fn resolve_index_pipelines(
    state: &ClusterState,
    index: &str,
    override_pipeline: Option<&str>,
) -> (Option<String>, Option<String>) {
    let target = state
        .data_stream(index)
        .and_then(|ds| ds.current_write_index())
        .unwrap_or(index);
    let (default_p, final_p) = state
        .index_by_name(target)
        .map(|meta| {
            (
                meta.settings
                    .extra
                    .get("index.default_pipeline")
                    .or_else(|| meta.settings.extra.get("default_pipeline"))
                    .cloned(),
                meta.settings
                    .extra
                    .get("index.final_pipeline")
                    .or_else(|| meta.settings.extra.get("final_pipeline"))
                    .cloned(),
            )
        })
        .unwrap_or_default();
    let initial = match override_pipeline {
        Some("_none") => None,
        Some(p) => Some(p.to_owned()),
        None => default_p.filter(|p| p != "_none"),
    };
    let final_eff = final_p.filter(|p| p != "_none");
    (initial, final_eff)
}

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

/// Opens the shard copy from its files: segments, live documents and the log above the last
/// commit. Returns the number of segments and of replayed log records.
pub fn restore_local_index(
    engine: &SingleNodeEngine,
    persistence: &DiskNodePersistence,
    name: &str,
    key: ShardKey,
    complete_holes: bool,
) -> QuorixResult<(usize, usize)> {
    let rec = persistence.recover_index(name, key)?;
    let segments = rec.segment_paths.len();
    let records = rec.wal_records.len();
    engine.restore_unit_from_storage(&rec.name, key, rec.segment_paths, rec.live_docs, |path| {
        persistence.open_qseg_mmap(path)
    })?;
    engine.finish_unit_recovery(
        &rec.name,
        key.shard,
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
    /// Indices whose on-disk layout failed verification at startup; kept untouched and neither
    /// opened nor overwritten by recovery.
    failed_indices: std::collections::HashSet<IndexUuid>,
}

impl RealEngine {
    /// Wraps the engine and the persistence it keeps its files with.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, persistence: Arc<DiskNodePersistence>) -> Self {
        Self {
            engine,
            persistence,
            failed_indices: std::collections::HashSet::new(),
        }
    }

    /// Wraps the engine with indices whose startup layout check failed and must remain untouched.
    #[must_use]
    pub fn with_failed_indices(
        engine: Arc<SingleNodeEngine>,
        persistence: Arc<DiskNodePersistence>,
        failed_indices: std::collections::HashSet<IndexUuid>,
    ) -> Self {
        Self {
            engine,
            persistence,
            failed_indices,
        }
    }

    /// Whether the state lists this node as in sync for the shard and its files are here: the
    /// copy is opened from them, not recovered.
    fn opens_from_files(
        &self,
        state: &ClusterState,
        me: &NodeId,
        key: ShardKey,
        name: &str,
    ) -> bool {
        if self.failed_indices.contains(&key.uuid) {
            return false;
        }
        let Some(meta) = state.index_by_uuid(&key.uuid) else {
            return false;
        };
        let Some(alloc) = meta.unit_allocation(key.shard) else {
            return false;
        };
        if !alloc.in_sync.contains(me) || alloc.converting.contains(me) {
            return false;
        }
        if !self.persistence.has_local_copy(name, key).unwrap_or(false) {
            return false;
        }
        // Never open an unconverted whole `<uuid>/0` as unit `0` of a split index.
        let index_dir = self.persistence.index_dir_for(name, key.uuid);
        match crate::split_files::inspect_index_layout(&index_dir) {
            Ok(layout) => {
                crate::split_files::reconcile_disk_layout(layout, meta, me)
                    == crate::split_files::LayoutAction::Open
            }
            Err(_) => false,
        }
    }

    /// Opens the copies that the state lists as in sync here and that have files: the first
    /// error is returned after all were tried.
    fn open_listed_copies(&self, state: &ClusterState) -> QuorixResult<()> {
        let me = self.engine.cluster().local_node_id();
        let mut first_error = None;
        for (key, name, _term) in self.engine.pending_shard_recoveries() {
            if !self.opens_from_files(state, &me, key, &name) {
                continue;
            }
            let complete_holes = state
                .index_by_uuid(&key.uuid)
                .and_then(|meta| meta.unit_allocation(key.shard))
                .is_some_and(|alloc| without_other_copies(alloc, &me));
            if let Err(err) =
                restore_local_index(&self.engine, &self.persistence, &name, key, complete_holes)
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
        let mut pending: Vec<PendingRecovery> = self.engine.pending_shard_recoveries();
        pending.retain(|(key, name, _)| {
            !self.failed_indices.contains(&key.uuid)
                && !self.opens_from_files(&state, &me, *key, name)
        });
        pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::ShardMath;

    #[test]
    fn shard_engine_ops_accept_unit_above_zero() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine.enable_multi_shard_for_test("port2");
        engine
            .create_index(
                "port2",
                br#"{"settings":{"number_of_shards":2,"number_of_replicas":0}}"#,
            )
            .expect("create");
        let meta = engine.get_index_metadata("port2").expect("meta");
        let math = ShardMath {
            routing_num_shards: meta.settings.routing_num_shards,
            routing_factor: meta.settings.routing_factor,
            partition_size: 1,
        };
        let id = (0..10_000)
            .map(|i| format!("u1-{i}"))
            .find(|s| math.doc_shard(s, None) == 1)
            .expect("id for unit 1");
        let key = ShardKey::new(meta.uuid, 1);
        assert!(engine.shard_has_local_copy(key));
        let opts = WriteOptions::default();
        engine
            .shard_index_doc_here(key, "port2", Some(&id), br#"{"v":1}"#, &opts)
            .expect("index unit 1");
        engine.shard_refresh(key, "port2").expect("refresh unit 1");
        engine.shard_flush(key, "port2").expect("flush unit 1");
        engine
            .shard_forcemerge(key, "port2", Some(1), false, true)
            .expect("forcemerge unit 1");
        assert_eq!(engine.shard_clear_cache(key, "port2").expect("clear"), 1);
        engine
            .shard_delete_doc_here(key, "port2", &id, &opts)
            .expect("delete unit 1");
    }
}
