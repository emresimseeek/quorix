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
    Checkpoints, NodePersistence, RecoverySource, RecoveryTarget, ReplicaCheckpoints, ReplicatedOp,
    SingleNodeEngine, WriteOptions, WriteOutcome,
};

use crate::storage_backend::DiskNodePersistence;

/// A copy this node has to obtain: shard key, name and the primary term of the state.
pub type PendingRecovery = (ShardKey, String, u64);

/// Per-shard engine operations needed by replication, promotion, recovery, writes, and
/// maintenance.
pub trait ShardEngineOps: Send + Sync + 'static {
    fn shard_has_local_copy(&self, key: ShardKey) -> bool;
    fn shard_history_id(&self, key: ShardKey) -> Option<u64>;
    fn shard_checkpoints(&self, key: ShardKey) -> QuorixResult<Checkpoints>;
    fn shard_set_global_checkpoint(&self, key: ShardKey, global: i64) -> QuorixResult<()>;
    fn shard_set_primary_term(&self, key: ShardKey, term: u64) -> QuorixResult<()>;
    fn shard_fill_gaps(&self, key: ShardKey, term: u64) -> QuorixResult<()>;
    fn shard_fill_gaps_through(
        &self,
        key: ShardKey,
        term: u64,
        target_max: i64,
    ) -> QuorixResult<()>;
    fn shard_is_recovering(&self, key: ShardKey) -> bool;
    fn shard_apply_replicated_ops(
        &self,
        key: ShardKey,
        term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
        resync: bool,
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
        sec: Option<&quorix_common::SecurityContext>,
    ) -> QuorixResult<Option<RoutedPipelineOutput>>;
}

impl ShardEngineOps for SingleNodeEngine {
    fn shard_has_local_copy(&self, key: ShardKey) -> bool {
        self.has_local_shard(key)
    }

    fn shard_history_id(&self, key: ShardKey) -> Option<u64> {
        self.history_id_of(key)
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

    fn shard_fill_gaps_through(
        &self,
        key: ShardKey,
        term: u64,
        target_max: i64,
    ) -> QuorixResult<()> {
        self.fill_gaps_through_of(key, term, target_max).map(|_| ())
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
        resync: bool,
    ) -> QuorixResult<ReplicaCheckpoints> {
        self.apply_replicated_ops_with_mode(key, term, ops, refresh, resync)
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
        sec: Option<&quorix_common::SecurityContext>,
    ) -> QuorixResult<Option<RoutedPipelineOutput>> {
        self.run_ingest_pipeline(index, id, routing, source, override_pipeline, sec)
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

    /// `true` when the last state application deferred history work (empty-primary init or
    /// peer-confirmed stale-copy deletion) that should be retried even without a state change.
    fn has_deferred_history_ops(&self) -> bool {
        false
    }

    /// Scrubs legacy plaintext ML connector credentials under the `ml_state` writer gate.
    fn scrub_legacy_ml_credentials(&self) -> QuorixResult<bool> {
        Ok(false)
    }
}

/// `true` when no other node is listed in sync: nothing can be missing here that another copy
/// has, so holes in the log are no-ops.
#[must_use]
pub fn without_other_copies(allocation: &IndexAllocation, me: &NodeId) -> bool {
    allocation.in_sync.iter().all(|node| node == me)
}

/// Optional test hook: pauses opening an existing shard's files in `open_listed_copies`.
#[doc(hidden)]
#[derive(Clone)]
pub struct ShardOpenHold {
    pub index_uuid: IndexUuid,
    pub entered: tokio::sync::watch::Sender<bool>,
    pub release: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
}

#[doc(hidden)]
pub static SHARD_OPEN_HOLD: std::sync::Mutex<Option<ShardOpenHold>> = std::sync::Mutex::new(None);

fn wait_shard_open_hold(key: ShardKey) {
    let hook = SHARD_OPEN_HOLD
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    if let Some(hook) = hook
        && hook.index_uuid == key.uuid
    {
        let _ = hook.entered.send(true);
        let (lock, cv) = &*hook.release;
        let mut open = lock.lock().unwrap_or_else(|p| p.into_inner());
        while !*open {
            open = cv.wait(open).unwrap_or_else(|p| p.into_inner());
        }
    }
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
    restore_local_index_checked(engine, persistence, name, key, complete_holes, false, false)
}

fn restore_local_index_checked(
    engine: &SingleNodeEngine,
    persistence: &DiskNodePersistence,
    name: &str,
    key: ShardKey,
    complete_holes: bool,
    require_existing: bool,
    accept_data_loss: bool,
) -> QuorixResult<(usize, usize)> {
    let rec = if require_existing {
        persistence.recover_existing_index_with_data_loss(name, key, accept_data_loss)?
    } else {
        persistence.recover_index(name, key)?
    };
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
        let is_floor_holder =
            alloc.history_floor.is_some() && alloc.history_floor_holder.as_ref() == Some(me);
        if (!alloc.in_sync.contains(me) && !is_floor_holder) || alloc.converting.contains(me) {
            return false;
        }
        if state.placement_version >= quorix_common::HISTORY_PLACEMENT_VERSION
            && alloc.history_id > 0
            && alloc.empty_primary
        {
            let local_history = self.persistence.local_history_id(name, key);
            if !matches!(local_history, Ok(Some(h)) if h == alloc.history_id) {
                return false;
            }
        }
        if is_sole_stale_primary(state, alloc, me) {
            if !matches!(self.persistence.probe_local_shard(name, key), Ok((true, _))) {
                return false;
            }
        } else if !self.persistence.has_local_copy(name, key).unwrap_or(false) {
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
            let (complete_holes, require_existing) = state
                .index_by_uuid(&key.uuid)
                .and_then(|meta| meta.unit_allocation(key.shard))
                .map_or((false, false), |alloc| {
                    (
                        without_other_copies(alloc, &me),
                        is_sole_stale_primary(state, alloc, &me),
                    )
                });
            // One-shot permission: `accept_data_loss` is granted only until `stamp_stale_primary_history`
            // durably writes the new `history_id`. Subsequent restarts see the matching stamp and
            // refuse any new WAL damage instead of silently cutting it.
            let accept_data_loss = require_existing
                && state
                    .index_by_uuid(&key.uuid)
                    .and_then(|meta| meta.unit_allocation(key.shard))
                    .is_some_and(
                        |alloc| match self.persistence.local_history_id(&name, key) {
                            Ok(Some(h)) => h != alloc.history_id,
                            Ok(None) => true,
                            Err(_) => false,
                        },
                    );
            wait_shard_open_hold(key);
            if let Err(err) = restore_local_index_checked(
                &self.engine,
                &self.persistence,
                &name,
                key,
                complete_holes,
                require_existing,
                accept_data_loss,
            ) {
                first_error.get_or_insert(err);
                continue;
            }
            if let Err(err) = stamp_stale_primary_history(
                &*self.persistence,
                &self.engine,
                state,
                &me,
                &name,
                key,
            ) {
                first_error.get_or_insert(err);
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

/// `true` when `me` is the sole target of `allocate_stale_primary` (`empty_primary == false`,
/// `history_id > 0`), so opening must fail if its local files vanished or lack openable data.
fn is_sole_stale_primary(state: &ClusterState, alloc: &IndexAllocation, me: &NodeId) -> bool {
    state.placement_version >= quorix_common::HISTORY_PLACEMENT_VERSION
        && alloc.history_id > 0
        && !alloc.empty_primary
        && alloc.primary.as_ref() == Some(me)
        && alloc.in_sync.len() == 1
        && alloc.in_sync.contains(me)
}

/// Stamps the new lineage id onto a sole `allocate_stale_primary` target after opening its local
/// files, failing closed if the existing `HISTORY_ID` marker cannot be read.
fn stamp_stale_primary_history(
    persistence: &dyn NodePersistence,
    engine: &SingleNodeEngine,
    state: &ClusterState,
    me: &NodeId,
    name: &str,
    key: ShardKey,
) -> QuorixResult<()> {
    let Some(alloc) = state
        .index_by_uuid(&key.uuid)
        .and_then(|meta| meta.unit_allocation(key.shard))
    else {
        return Ok(());
    };
    if state.placement_version < quorix_common::HISTORY_PLACEMENT_VERSION
        || alloc.history_id == 0
        || alloc.primary.as_ref() != Some(me)
        || alloc.in_sync.len() != 1
        || !alloc.in_sync.contains(me)
        || alloc.empty_primary
    {
        return Ok(());
    }
    match persistence.local_history_id(name, key)? {
        Some(h) if h == alloc.history_id => Ok(()),
        Some(_) | None => {
            persistence.set_local_history_id(name, key, alloc.history_id)?;
            engine.note_local_history_id(key, alloc.history_id);
            Ok(())
        }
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

    fn has_deferred_history_ops(&self) -> bool {
        self.engine.has_deferred_history_ops()
    }

    fn scrub_legacy_ml_credentials(&self) -> QuorixResult<bool> {
        self.engine.scrub_legacy_ml_credentials()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::ShardMath;

    #[test]
    fn shard_engine_ops_accept_unit_above_zero() {
        let engine = quorix_http::new_engine().expect("engine");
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

    #[test]
    fn stamp_stale_primary_history_fails_closed_on_corrupt_marker() {
        use quorix_common::{
            ClusterNode, ClusterStateDelta, IndexSettings, LocalWalMetadataStore, MetadataStore,
            QuorixError, SegmentUlid,
        };
        use quorix_http::WalOp;
        use std::sync::Mutex;

        struct CorruptHistoryPersistence {
            written: Mutex<Vec<(ShardKey, u64)>>,
        }

        impl NodePersistence for CorruptHistoryPersistence {
            fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
                Ok(())
            }
            fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
                Ok(())
            }
            fn on_wal_record(
                &self,
                _index: &str,
                _key: ShardKey,
                _expected_epoch: u64,
                _op: &WalOp<'_>,
            ) -> QuorixResult<()> {
                Ok(())
            }
            fn on_segment_flushed(
                &self,
                _index: &str,
                _key: ShardKey,
                _expected_epoch: u64,
                _ulid: SegmentUlid,
                _doc_count: u32,
                _qseg_bytes: &[u8],
                _file_xxh3_128: u128,
                _active_segments: &[(SegmentUlid, u32, u64, u128)],
                _max_seq_no: u64,
                _primary_term: u64,
            ) -> QuorixResult<()> {
                Ok(())
            }
            fn local_history_id(&self, _index: &str, _key: ShardKey) -> QuorixResult<Option<u64>> {
                Err(QuorixError::StorageCorruption {
                    reason: "corrupt HISTORY_ID".to_owned(),
                    caused_by: None,
                })
            }
            fn set_local_history_id(
                &self,
                _index: &str,
                key: ShardKey,
                history_id: u64,
            ) -> QuorixResult<()> {
                self.written.lock().unwrap().push((key, history_id));
                Ok(())
            }
        }

        let engine = quorix_http::new_engine().expect("engine");
        let store = LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([0x01; 16]), "c");
        let node_a = NodeId::new("a").expect("node");
        let node_b = NodeId::new("b").expect("node");
        let mk = |id: &NodeId, raft_id: u64| ClusterNode {
            id: id.clone(),
            raft_id,
            name: id.to_string(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
            version: "1.0.7".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
            process_id: String::new(),
        };
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_a, 1),
            })
            .expect("join a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_b, 2),
            })
            .expect("join b");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![node_a.clone(), node_b.clone()],
            })
            .expect("v1");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_a, 1),
            })
            .expect("rejoin a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_b, 2),
            })
            .expect("rejoin b");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::HISTORY_PLACEMENT_VERSION,
                nodes: vec![node_a.clone(), node_b.clone()],
            })
            .expect("v4");
        let uuid = IndexUuid::from_bytes([0x44; 16]);
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid,
                name: "logs".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create");
        let primary = store
            .current_state()
            .index_by_uuid(&uuid)
            .and_then(|m| m.unit_allocation(0))
            .and_then(|a| a.primary.clone())
            .expect("primary");
        let target = if primary == node_a {
            node_b.clone()
        } else {
            node_a.clone()
        };
        store
            .apply_delta_sync(ClusterStateDelta::NodeLeft {
                node_id: primary.clone(),
            })
            .expect("leave");
        store
            .apply_delta_sync(ClusterStateDelta::AllocatePrimary {
                index_uuid: uuid,
                shard: 0,
                node_id: target.clone(),
                empty: false,
                accept_data_loss: true,
                defer_replicas: false,
            })
            .expect("allocate stale primary");
        let state = store.current_state();
        let persistence = CorruptHistoryPersistence {
            written: Mutex::new(Vec::new()),
        };
        let err = stamp_stale_primary_history(
            &persistence,
            &engine,
            &state,
            &target,
            "logs",
            ShardKey::whole(uuid),
        )
        .expect_err("corrupt marker must fail closed");
        assert!(matches!(err, QuorixError::StorageCorruption { .. }));
        assert!(
            persistence.written.lock().unwrap().is_empty(),
            "must not overwrite corrupt HISTORY_ID marker"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stale_primary_files_gone_after_probe_refuses_open_and_never_confirms_history() {
        use quorix_common::{
            ClusterNode, ClusterStateDelta, IndexSettings, LocalWalMetadataStore, MetadataStore,
            QuorixError, ThreadPoolRegistry,
        };
        use quorix_http::SyncMetadataStore;
        use quorix_http::cluster_service::StandaloneCluster;
        use quorix_http::engine::{DEFAULT_INDEXING_BUFFER_BYTES, EngineMetadataStore};
        use quorix_storage::{AlignedBufPool, NativeStorageIo, ReactorConfig};

        let dir = std::env::temp_dir().join(format!(
            "quorix-stale-gone-open-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let io = Arc::new(
            NativeStorageIo::new_with_blocking_workers(ReactorConfig::default(), 2)
                .expect("native io"),
        );
        let persistence = Arc::new(DiskNodePersistence::new(
            io,
            AlignedBufPool::new(),
            tokio::runtime::Handle::current(),
            vec![dir.clone()],
            1024 * 1024,
        ));
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([0x01; 16]),
            "c",
        ));
        let node_a = NodeId::new("a").expect("node");
        let node_b = NodeId::new("b").expect("node");
        let mk = |id: &NodeId, raft_id: u64| ClusterNode {
            id: id.clone(),
            raft_id,
            name: id.to_string(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
            version: "1.0.7".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
            process_id: String::new(),
        };
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_a, 1),
            })
            .expect("join a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_b, 2),
            })
            .expect("join b");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![node_a.clone(), node_b.clone()],
            })
            .expect("v1");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_a, 1),
            })
            .expect("rejoin a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_b, 2),
            })
            .expect("rejoin b");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::HISTORY_PLACEMENT_VERSION,
                nodes: vec![node_a.clone(), node_b.clone()],
            })
            .expect("v4");
        let uuid = IndexUuid::from_bytes([0x99; 16]);
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid,
                name: "logs".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create");
        let primary = store
            .current_state()
            .index_by_uuid(&uuid)
            .and_then(|m| m.unit_allocation(0))
            .and_then(|a| a.primary.clone())
            .expect("primary");
        let target = if primary == node_a {
            node_b.clone()
        } else {
            node_a.clone()
        };
        store
            .apply_delta_sync(ClusterStateDelta::NodeLeft {
                node_id: primary.clone(),
            })
            .expect("leave");
        store
            .apply_delta_sync(ClusterStateDelta::AllocatePrimary {
                index_uuid: uuid,
                shard: 0,
                node_id: target.clone(),
                empty: false,
                accept_data_loss: true,
                defer_replicas: false,
            })
            .expect("allocate stale primary");

        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = quorix_http::engine_with_engine_store_and_persistence(
            EngineMetadataStore::from_sync(Arc::clone(&store) as Arc<dyn SyncMetadataStore>),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine.set_cluster(Arc::new(StandaloneCluster::new(target.clone())));
        let key = ShardKey::whole(uuid);

        // Files exist at probe time, then vanish before opening.
        persistence.on_index_created("logs", key).expect("create");
        assert!(persistence.probe_local_shard("logs", key).unwrap().0);
        persistence
            .discard_stale_disk_copy("logs", key)
            .expect("remove files");
        let live = persistence.shard_dir_for("logs", key);
        assert!(!live.exists());

        let state = store.current_state();
        let err = restore_local_index_checked(&engine, &persistence, "logs", key, true, true, true)
            .expect_err("vanished stale primary must fail opening");
        assert!(matches!(err, QuorixError::StorageCorruption { .. }));
        assert!(!live.exists(), "must not recreate empty shard directory");
        assert!(!engine.has_local_shard(key));
        let info = engine
            .local_shard_history_info(uuid, "logs", 0)
            .expect("probe");
        assert!(!info.has_data);
        assert!(!info.is_open);
        assert_eq!(info.history_id, None);
        let real = RealEngine::new(Arc::clone(&engine), Arc::clone(&persistence));
        real.open_listed_copies(&state).expect("no-op when absent");
        assert!(!engine.has_local_shard(key));
        assert!(!live.exists());

        persistence.shutdown_all_wals().expect("shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stale_primary_accept_data_loss_is_one_shot_across_restarts() {
        use quorix_common::{
            ClusterNode, ClusterStateDelta, IndexSettings, LocalWalMetadataStore, MetadataStore,
            QuorixError, ThreadPoolRegistry,
        };
        use quorix_http::SyncMetadataStore;
        use quorix_http::cluster_service::StandaloneCluster;
        use quorix_http::engine::{DEFAULT_INDEXING_BUFFER_BYTES, EngineMetadataStore};
        use quorix_storage::{AlignedBufPool, NativeStorageIo, ReactorConfig};

        let dir = std::env::temp_dir().join(format!(
            "quorix-stale-one-shot-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let make_persistence = || {
            let io = Arc::new(
                NativeStorageIo::new_with_blocking_workers(ReactorConfig::default(), 2)
                    .expect("native io"),
            );
            Arc::new(DiskNodePersistence::new(
                io,
                AlignedBufPool::new(),
                tokio::runtime::Handle::current(),
                vec![dir.clone()],
                1024 * 1024,
            ))
        };

        let store = Arc::new(LocalWalMetadataStore::in_memory(
            IndexUuid::from_bytes([0x02; 16]),
            "c",
        ));
        let node_a = NodeId::new("a").expect("node");
        let node_b = NodeId::new("b").expect("node");
        let mk = |id: &NodeId, raft_id: u64| ClusterNode {
            id: id.clone(),
            raft_id,
            name: id.to_string(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
            version: "1.2.1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
            process_id: String::new(),
        };
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_a, 1),
            })
            .expect("join a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_b, 2),
            })
            .expect("join b");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![node_a.clone(), node_b.clone()],
            })
            .expect("v1");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_a, 1),
            })
            .expect("rejoin a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&node_b, 2),
            })
            .expect("rejoin b");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::HISTORY_PLACEMENT_VERSION,
                nodes: vec![node_a.clone(), node_b.clone()],
            })
            .expect("vh");
        let uuid = IndexUuid::from_bytes([0xA7; 16]);
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid,
                name: "logs".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create");
        let primary = store
            .current_state()
            .index_by_uuid(&uuid)
            .and_then(|m| m.unit_allocation(0))
            .and_then(|a| a.primary.clone())
            .expect("primary");
        let target = if primary == node_a {
            node_b.clone()
        } else {
            node_a.clone()
        };
        store
            .apply_delta_sync(ClusterStateDelta::NodeLeft {
                node_id: primary.clone(),
            })
            .expect("leave");
        store
            .apply_delta_sync(ClusterStateDelta::AllocatePrimary {
                index_uuid: uuid,
                shard: 0,
                node_id: target.clone(),
                empty: false,
                accept_data_loss: true,
                defer_replicas: false,
            })
            .expect("allocate stale primary");

        let key = ShardKey::whole(uuid);
        let p0 = make_persistence();
        p0.on_index_created("logs", key).expect("create shard");
        let e0 = p0.shard_handle_epoch(key).expect("p0 epoch");
        for seq in 0..3u64 {
            p0.on_wal_records_batch(
                "logs",
                key,
                e0,
                1,
                vec![quorix_http::WalBatchEntry {
                    kind: quorix_http::WalOpKind::Index,
                    seq_no: seq,
                    primary_term: 1,
                    version: 1,
                    doc_id: format!("d{seq}"),
                    routing: None,
                    canonical_source: br#"{"v":1}"#.to_vec().into(),
                }],
            )
            .expect("append");
        }
        let wal_path = p0
            .shard_dir_for("logs", key)
            .join("wal")
            .join(quorix_storage::wal_segment_filename(1));
        p0.shutdown_all_wals().expect("shutdown p0");
        drop(p0);

        // Corrupt confirmed doc d1 (offset 4096) while d2 (offset 8192) remains intact.
        let mut raw = std::fs::read(&wal_path).expect("read wal");
        raw[quorix_storage::WAL_BLOCK_SIZE + 64] ^= 0xFF;
        std::fs::write(&wal_path, &raw).expect("corrupt wal");

        let make_engine = |persistence: &Arc<DiskNodePersistence>| {
            let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
            let engine = quorix_http::engine_with_engine_store_and_persistence(
                EngineMetadataStore::from_sync(Arc::clone(&store) as Arc<dyn SyncMetadataStore>),
                pools,
                DEFAULT_INDEXING_BUFFER_BYTES,
                Some(Arc::clone(persistence) as Arc<dyn NodePersistence>),
            )
            .expect("engine");
            engine.set_cluster(Arc::new(StandaloneCluster::new(target.clone())));
            engine
        };

        // First restart: `accept_data_loss` is granted once, cuts at d1, and stamps `history_id`.
        let state = store.current_state();
        let alloc_history = state
            .index_by_uuid(&uuid)
            .and_then(|m| m.unit_allocation(0))
            .expect("alloc")
            .history_id;
        let p1 = make_persistence();
        let e1 = make_engine(&p1);
        let r1 = RealEngine::new(Arc::clone(&e1), Arc::clone(&p1));
        r1.open_listed_copies(&state)
            .expect("first stale-primary open consumes accept_data_loss");
        assert_eq!(
            p1.local_history_id("logs", key).expect("history"),
            Some(alloc_history),
            "history_id must be stamped durably on first open"
        );
        // Write 3 new records after recovery (d1_new, d2_new, d3_new).
        let e1 = p1.shard_handle_epoch(key).expect("p1 epoch");
        for seq in 1..4u64 {
            p1.on_wal_records_batch(
                "logs",
                key,
                e1,
                1,
                vec![quorix_http::WalBatchEntry {
                    kind: quorix_http::WalOpKind::Index,
                    seq_no: seq,
                    primary_term: 1,
                    version: 2,
                    doc_id: format!("n{seq}"),
                    routing: None,
                    canonical_source: br#"{"v":2}"#.to_vec().into(),
                }],
            )
            .expect("append new");
        }
        p1.shutdown_all_wals().expect("shutdown p1");
        drop((r1, e1, p1));

        // Corrupt the middle new record in the newest WAL segment.
        let wal_dir = make_persistence().shard_dir_for("logs", key).join("wal");
        let newest = std::fs::read_dir(&wal_dir)
            .expect("read wal dir")
            .filter_map(Result::ok)
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                quorix_storage::parse_wal_segment_filename(&name).map(|g| (g, e.path()))
            })
            .max_by_key(|(g, _)| *g)
            .expect("newest wal")
            .1;
        let mut raw2 = std::fs::read(&newest).expect("read newest wal");
        let tail_off = quorix_storage::WAL_BLOCK_SIZE;
        raw2[tail_off + 64] ^= 0xFF;
        std::fs::write(&newest, &raw2).expect("corrupt new wal");
        let expected_after = raw2.clone();

        // Second restart under the SAME `history_id`: permission is already consumed, so open
        // MUST refuse and MUST NOT zero the new confirmed bytes behind the damage.
        let p2 = make_persistence();
        let e2 = make_engine(&p2);
        let r2 = RealEngine::new(Arc::clone(&e2), Arc::clone(&p2));
        let err = r2
            .open_listed_copies(&state)
            .expect_err("second restart must not reuse accept_data_loss");
        assert!(matches!(err, QuorixError::StorageCorruption { .. }));
        assert_eq!(
            std::fs::read(&newest).expect("read untouched wal"),
            expected_after,
            "second restart must not silently zero confirmed writes behind new damage"
        );
        p2.shutdown_all_wals().expect("shutdown p2");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
