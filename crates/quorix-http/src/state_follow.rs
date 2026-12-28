//! The engine follows the replicated cluster state.
//!
//! [`SingleNodeEngine::apply_cluster_state`] is the only place that turns the state into local
//! runtime objects: shards, scripts, pipelines, settings, security, plugin and model state. The
//! node runtime calls it after every change of the state version, and the engine calls it after
//! each metadata change it commits itself, so a request is answered only once its own change is
//! applied on this node.
//!
//! Lock order: the follower holds its own mutex and then takes shard locks, `indices` and the
//! settings locks. Code that holds a shard lock must never call the follower.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use quorix_common::{
    ClusterState, IndexMetadata, IndexUuid, MetadataStore, NodeId, QuorixError, QuorixResult,
    ShardKey,
};
use serde_json::{Value, json};

use crate::durable_state::{
    CLUSTER_SETTINGS_PERSISTENT_ID, CLUSTER_SETTINGS_TRANSIENT_ID, KIND_CLUSTER_SETTINGS,
    KIND_DATASOURCE, KIND_KNN_MODEL, KIND_ML_STATE, KIND_PLUGIN_STATE, KIND_SEARCH_PIPELINE,
    KIND_SECURITY, KIND_SNAPSHOT_REPOSITORY, KIND_SQL_SETTINGS, KIND_STORED_SCRIPT,
    SQL_SETTINGS_ID,
};
use crate::engine::{IndexShard, SingleNodeEngine};
use crate::knn_handler::KnnModelRecord;

/// Id of the epoch-only security document.
const SECURITY_EPOCH_ID: &str = "_epoch";

/// Key of a custom document in the cluster state.
pub(crate) fn custom_key(kind: &str, id: &str) -> String {
    format!("{kind}/{id}")
}

/// Documents that this node wrote itself and already holds in memory.
#[derive(Debug, Default)]
pub(crate) struct OwnWrites(Mutex<BTreeMap<String, Option<String>>>);

impl OwnWrites {
    /// Remembers that the document `key` is about to take the value `value` (`None`: removal).
    pub(crate) fn note(&self, key: &str, value: Option<&str>) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key.to_owned(), value.map(str::to_owned));
    }

    /// Forgets the note of `key`.
    pub(crate) fn forget(&self, key: &str) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).remove(key);
    }

    /// Whether the change of `key` to `value` is one this node wrote; the note is used up.
    fn consume(&self, key: &str, value: Option<&str>) -> bool {
        let mut notes = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if notes
            .get(key)
            .is_some_and(|noted| noted.as_deref() == value)
        {
            notes.remove(key);
            return true;
        }
        false
    }
}

/// What the follower remembers between two calls.
#[derive(Debug, Default)]
pub(crate) struct FollowState {
    /// Documents this node wrote itself.
    pub(crate) own: Arc<OwnWrites>,
    /// Serialises writers of the settings documents; readers and the follower never take it.
    pub(crate) settings_writer: Mutex<()>,
    applied: Mutex<Applied>,
}

#[derive(Debug, Default)]
struct Applied {
    /// State whose indices were last followed.
    indices: Option<Arc<ClusterState>>,
    /// Shards detached from memory while not caught up, waiting for catch-up before deleting.
    deferred_deletes: BTreeMap<ShardKey, String>,
    /// Whether an empty-primary init or stale-disk check was deferred until catch-up.
    deferred_history_ops: bool,
    /// State whose custom documents were last followed.
    custom: Option<Arc<ClusterState>>,
    /// Metadata each local shard unit was last checked against, so an unchanged unit costs no lock.
    synced: HashMap<ShardKey, Arc<IndexMetadata>>,
    /// Last lineage id initialized or stamped locally for each shard unit (used when no
    /// `NodePersistence` tracks it on disk).
    histories: HashMap<ShardKey, u64>,
}

impl FollowState {
    /// Marks `state` as the one whose documents were loaded at start.
    pub(crate) fn seed_custom(&self, state: Arc<ClusterState>) {
        self.applied
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .custom = Some(state);
    }
}

/// What this node does with the copy of an index the state describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopyRole {
    /// The state wants no copy here.
    Absent,
    /// A new, never written index: this node creates an empty copy.
    New,
    /// An existing index: the copy comes from local files or from the primary.
    Recover,
}

/// The persistent and the transient settings documents of `state`.
pub(crate) fn settings_in_state(
    state: &ClusterState,
) -> QuorixResult<(BTreeMap<String, String>, BTreeMap<String, String>)> {
    let parse = |id: &str| -> QuorixResult<BTreeMap<String, String>> {
        match state.custom_value(KIND_CLUSTER_SETTINGS, id) {
            Some(raw) => {
                serde_json::from_str(raw).map_err(|err| corrupt("cluster settings", id, err))
            }
            None => Ok(BTreeMap::new()),
        }
    };
    Ok((
        crate::cluster_settings::archive_unreadable(parse(CLUSTER_SETTINGS_PERSISTENT_ID)?),
        parse(CLUSTER_SETTINGS_TRANSIENT_ID)?,
    ))
}

fn corrupt(what: &str, id: &str, detail: impl std::fmt::Display) -> QuorixError {
    QuorixError::StorageCorruption {
        reason: format!("replicated {what} [{id}] is corrupt: {detail}"),
        caused_by: None,
    }
}

/// Documents of one kind that differ between two states.
#[derive(Debug, Default)]
pub(crate) struct Changes<'a> {
    /// `(id, value)` of documents that are new or changed.
    pub(crate) upserts: Vec<(&'a str, &'a str)>,
    /// Ids of documents that are gone.
    pub(crate) removed: Vec<&'a str>,
}

/// Splits the difference of the custom documents of `new` and `prev` by kind.
fn custom_changes<'a>(
    new: &'a ClusterState,
    prev: Option<&'a ClusterState>,
) -> BTreeMap<&'a str, Changes<'a>> {
    let mut out: BTreeMap<&str, Changes<'_>> = BTreeMap::new();
    for (key, value) in new.custom.iter() {
        let unchanged = prev.is_some_and(|p| p.custom.get(key.as_str()) == Some(value));
        if unchanged {
            continue;
        }
        if let Some((kind, id)) = key.split_once('/') {
            out.entry(kind).or_default().upserts.push((id, value));
        }
    }
    if let Some(prev) = prev {
        for key in prev.custom.keys() {
            if new.custom.contains_key(key.as_str()) {
                continue;
            }
            if let Some((kind, id)) = key.split_once('/') {
                out.entry(kind).or_default().removed.push(id);
            }
        }
    }
    for changes in out.values_mut() {
        changes.upserts.sort_unstable_by_key(|(id, _)| *id);
        changes.removed.sort_unstable();
    }
    out
}

impl SingleNodeEngine {
    /// Brings the engine to the current cluster state: local copies of new indices, removal of
    /// copies that left, metadata of existing copies, and every replicated document.
    ///
    /// Idempotent and cheap when nothing changed. Never call it while holding a shard lock. The
    /// first error is returned after every part was tried; a part that failed is tried again by
    /// the next call.
    pub fn apply_cluster_state(&self) -> QuorixResult<()> {
        let mut applied = self
            .follow
            .applied
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let state = self.store.current_state();
        if let Some(node) = state.node(&self.cluster().local_node_id()) {
            crate::by_query::register_local_node(node);
        }
        let caught_up = self.store.is_caught_up();
        let indices_same = applied
            .indices
            .as_ref()
            .is_some_and(|prev| Arc::ptr_eq(&prev.indices, &state.indices))
            && ((applied.deferred_deletes.is_empty() && !applied.deferred_history_ops)
                || !caught_up);
        let custom_same = applied
            .custom
            .as_ref()
            .is_some_and(|prev| Arc::ptr_eq(&prev.custom, &state.custom));
        if indices_same && custom_same {
            return Ok(());
        }
        let mut first_error = None;
        if !indices_same {
            let me = self.cluster().local_node_id();
            let applied = &mut *applied;
            let mut deferred_history_ops = false;
            match self.follow_indices(
                &state,
                &me,
                caught_up,
                &mut applied.synced,
                &mut applied.histories,
                &mut applied.deferred_deletes,
                &mut deferred_history_ops,
            ) {
                Ok(()) => {
                    applied.indices = Some(Arc::clone(&state));
                    applied.deferred_history_ops = deferred_history_ops;
                }
                Err(err) => first_error = Some(err),
            }
        }
        if !custom_same {
            if let Err(err) = self.follow_custom(&state, applied.custom.as_deref()) {
                first_error.get_or_insert(err);
            }
            applied.custom = Some(state);
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Whether the last state application deferred a stale-copy cleanup or empty-primary init
    /// waiting for catch-up or peer lineage confirmation.
    #[must_use]
    pub fn has_deferred_history_ops(&self) -> bool {
        self.follow
            .applied
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .deferred_history_ops
    }

    /// Reports whether this node holds local data for `shard` of `uuid`, whether it is currently
    /// open in memory, and its local lineage id. Fails closed if the on-disk history marker is
    /// corrupt or unreadable. Do not call while holding `self.follow.applied`.
    pub fn local_shard_history_info(
        &self,
        uuid: IndexUuid,
        name: &str,
        shard: u32,
    ) -> QuorixResult<crate::cluster_service::ShardHistoryInfo> {
        let key = ShardKey::new(uuid, shard);
        let is_open = self.has_local_shard(key);
        if let Some(p) = &self.persistence {
            let (has_disk, disk_history) = p.probe_local_shard(name, key)?;
            return Ok(crate::cluster_service::ShardHistoryInfo {
                has_data: has_disk,
                is_open,
                history_id: disk_history,
            });
        }
        let history_id = self
            .follow
            .applied
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .histories
            .get(&key)
            .copied()
            .or_else(|| is_open.then_some(0));
        Ok(crate::cluster_service::ShardHistoryInfo {
            has_data: is_open,
            is_open,
            history_id,
        })
    }

    /// Whether this node holds a copy of the index `uuid`.
    #[must_use]
    pub fn has_local_copy(&self, uuid: IndexUuid) -> bool {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .any(|shard| shard.uuid == uuid)
    }

    /// Whether this node holds shard unit `key`.
    #[must_use]
    pub fn has_local_shard(&self, key: ShardKey) -> bool {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .any(|shard| shard.key == key)
    }

    /// Indices whose copy this node must obtain by recovery: `(uuid, name, primary term)`.
    #[must_use]
    pub fn pending_recoveries(&self) -> Vec<(IndexUuid, String, u64)> {
        self.pending_shard_recoveries()
            .into_iter()
            .filter(|(key, _, _)| key.shard == 0)
            .map(|(key, name, term)| (key.uuid, name, term))
            .collect()
    }

    /// Shard units whose copy this node must obtain by recovery: `(key, name, primary term)`.
    #[must_use]
    pub fn pending_shard_recoveries(&self) -> Vec<(ShardKey, String, u64)> {
        let state = self.store.current_state();
        let me = self.cluster().local_node_id();
        let local: HashSet<ShardKey> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .map(|shard| shard.key)
            .collect();
        let mut out = Vec::new();
        for meta in state.indices.values() {
            let units = self.unit_count_for(meta);
            for unit in 0..units {
                let key = ShardKey::new(meta.uuid, unit);
                if local.contains(&key) {
                    continue;
                }
                let alloc = meta.unit_allocation(unit).unwrap_or(&meta.allocation);
                if self.copy_role_for_alloc(&state, meta, alloc, key, &me) == CopyRole::Recover {
                    out.push((key, meta.name.clone(), alloc.primary_term));
                }
            }
        }
        out.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.shard.cmp(&b.0.shard)));
        out
    }

    fn has_local_data_for_key(&self, name: &str, key: ShardKey) -> bool {
        self.persistence
            .as_ref()
            .is_some_and(|p| p.has_local_data(name, key))
    }

    /// The rule that separates a new shard unit from one that must be recovered.
    fn copy_role_for_alloc(
        &self,
        state: &ClusterState,
        meta: &IndexMetadata,
        allocation: &quorix_common::IndexAllocation,
        key: ShardKey,
        me: &NodeId,
    ) -> CopyRole {
        // Units of a converting node come from splitting its local unit 0, never as empty new
        // shards or network recoveries.
        if allocation.converting.contains(me) {
            return CopyRole::Absent;
        }
        let unclustered = state.data_order.is_empty()
            && allocation.in_sync.is_empty()
            && allocation.primary.is_none();
        let listed = allocation.in_sync.contains(me) || allocation.recovering.contains(me);
        if !listed && !unclustered {
            return CopyRole::Absent;
        }
        let never_written = unclustered
            || (allocation.primary.as_ref() == Some(me)
                && allocation.in_sync.len() == 1
                && allocation.primary_term <= 1);
        if never_written && !self.has_local_data_for_key(&meta.name, key) {
            CopyRole::New
        } else {
            CopyRole::Recover
        }
    }

    /// Records that the local copy of `key` now belongs to lineage `history_id`.
    pub fn note_local_history_id(&self, key: ShardKey, history_id: u64) {
        self.follow
            .applied
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .histories
            .insert(key, history_id);
    }

    fn local_history_of(
        &self,
        name: &str,
        key: ShardKey,
        loaded: bool,
        histories: &HashMap<ShardKey, u64>,
    ) -> QuorixResult<Option<u64>> {
        if let Some(p) = &self.persistence {
            p.local_history_id(name, key)
        } else if let Some(h) = histories.get(&key) {
            Ok(Some(*h))
        } else if loaded {
            Ok(Some(0))
        } else {
            Ok(None)
        }
    }
    /// Whether `me` is currently marked present in `state`.
    fn node_present(state: &ClusterState, me: &NodeId) -> bool {
        state.node(me).is_some_and(|node| node.present)
    }

    /// Whether another node (not `me`) listed in `in_sync` is currently present in `state`.
    fn other_in_sync_present(
        state: &ClusterState,
        alloc: &quorix_common::IndexAllocation,
        me: &NodeId,
    ) -> bool {
        alloc
            .in_sync
            .iter()
            .any(|node| node != me && state.node(node).is_some_and(|n| n.present))
    }

    /// Returns `true` only after a present `in_sync` peer (not `me`) explicitly confirms that it
    /// has `(meta.uuid, unit)` open under `alloc.history_id`. Any error, timeout, closed copy, or
    /// mismatched history returns `false` so local files are kept and checked again later.
    fn peer_confirms_history(
        &self,
        state: &ClusterState,
        meta: &IndexMetadata,
        unit: u32,
        alloc: &quorix_common::IndexAllocation,
        me: &NodeId,
    ) -> bool {
        const HISTORY_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
        for peer in &alloc.in_sync {
            if peer == me || !state.node(peer).is_some_and(|n| n.present) {
                continue;
            }
            if let Ok(info) = self.cluster().shard_history_blocking(
                peer,
                meta.uuid,
                &meta.name,
                unit,
                HISTORY_PROBE_TIMEOUT,
            ) && info.is_open
                && info.history_id == Some(alloc.history_id)
            {
                return true;
            }
        }
        false
    }

    /// Whether this node is the sole target of `allocate_empty_primary` and must wipe any older
    /// local copy before initializing a fresh empty shard for `alloc.history_id`.
    fn is_empty_primary_target(alloc: &quorix_common::IndexAllocation, me: &NodeId) -> bool {
        alloc.history_id > 0
            && alloc.empty_primary
            && alloc.primary.as_ref() == Some(me)
            && alloc.in_sync.len() == 1
            && alloc.in_sync.contains(me)
    }

    /// Whether this node is the sole target of `allocate_stale_primary`.
    fn is_stale_primary_target(alloc: &quorix_common::IndexAllocation, me: &NodeId) -> bool {
        alloc.history_id > 0
            && !alloc.empty_primary
            && alloc.primary.as_ref() == Some(me)
            && alloc.in_sync.len() == 1
            && alloc.in_sync.contains(me)
    }
    /// Whether the local copy of `unit` in `meta` is no longer wanted: the state lists copies on
    /// other nodes that are in sync and present, and not this node.
    fn copy_moved_away(state: &ClusterState, meta: &IndexMetadata, unit: u32, me: &NodeId) -> bool {
        let Some(allocation) = meta.unit_allocation(unit) else {
            return false;
        };
        let listed = allocation.in_sync.contains(me)
            || allocation.recovering.contains(me)
            || allocation.converting.contains(me)
            || allocation.primary.as_ref() == Some(me);
        !listed
            && Self::node_present(state, me)
            && Self::other_in_sync_present(state, allocation, me)
    }

    #[allow(clippy::too_many_arguments)]
    fn follow_indices(
        &self,
        state: &Arc<ClusterState>,
        me: &NodeId,
        caught_up: bool,
        synced: &mut HashMap<ShardKey, Arc<IndexMetadata>>,
        histories: &mut HashMap<ShardKey, u64>,
        deferred_deletes: &mut BTreeMap<ShardKey, String>,
        deferred_history_ops: &mut bool,
    ) -> QuorixResult<()> {
        let local: Vec<Vec<Arc<IndexShard>>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect();
        let mut present: HashSet<ShardKey> = HashSet::new();
        let mut first_error: Option<QuorixError> = None;
        for units in local {
            let mut dropped_keys = Vec::new();
            let mut index_name = None;
            for shard in &units {
                index_name.get_or_insert_with(|| shard.name.clone());
                let Some(meta) = state.index_by_uuid(&shard.uuid) else {
                    if !caught_up {
                        self.detach_local_unit(shard);
                        histories.remove(&shard.key);
                        synced.remove(&shard.key);
                        deferred_deletes.insert(shard.key, shard.name.clone());
                        dropped_keys.push(shard.key);
                        continue;
                    }
                    self.drop_local_unit(shard)?;
                    histories.remove(&shard.key);
                    deferred_deletes.remove(&shard.key);
                    dropped_keys.push(shard.key);
                    continue;
                };
                let Some(alloc) = meta.unit_allocation(shard.key.shard) else {
                    present.insert(shard.key);
                    continue;
                };
                let history_active = state.placement_version
                    >= quorix_common::HISTORY_PLACEMENT_VERSION
                    && alloc.history_id > 0;
                let history_check = if history_active {
                    Some(self.local_history_of(&meta.name, shard.key, true, histories))
                } else {
                    None
                };
                let history_confirmed_mismatch = matches!(
                    &history_check,
                    Some(Ok(Some(h))) if *h != alloc.history_id
                );
                let history_mismatch = history_confirmed_mismatch
                    || matches!(&history_check, Some(Ok(None)) | Some(Err(_)));

                // `allocate_empty_primary` replaces any existing copy on the target node once the
                // node has caught up to the committed cluster state.
                if Self::is_empty_primary_target(alloc, me) && history_mismatch {
                    if !caught_up {
                        *deferred_history_ops = true;
                    } else {
                        self.abandon_recovery(shard.key, false);
                    }
                    self.detach_local_unit(shard);
                    histories.remove(&shard.key);
                    synced.remove(&shard.key);
                    dropped_keys.push(shard.key);
                    continue;
                }

                // Returning node with a copy from an earlier lineage: drop immediately only when
                // caught up, present, not primary/converting, another in-sync copy is alive, and
                // the local history marker is positively confirmed to mismatch.
                let stale_candidate = history_active
                    && !alloc.in_sync.contains(me)
                    && !alloc.converting.contains(me)
                    && alloc.primary.as_ref() != Some(me)
                    && Self::node_present(state, me)
                    && Self::other_in_sync_present(state, alloc, me)
                    && !self.is_recovering_shard(shard.key);
                if stale_candidate && let Some(Err(err)) = &history_check {
                    // Fail closed on marker read/corruption errors: never wipe disk files.
                    first_error.get_or_insert_with(|| err.clone());
                    self.detach_local_unit(shard);
                    histories.remove(&shard.key);
                    synced.remove(&shard.key);
                    dropped_keys.push(shard.key);
                    continue;
                }
                if stale_candidate && history_confirmed_mismatch {
                    if !caught_up
                        || !self.peer_confirms_history(state, meta, shard.key.shard, alloc, me)
                    {
                        self.detach_local_unit(shard);
                        histories.remove(&shard.key);
                        synced.remove(&shard.key);
                        dropped_keys.push(shard.key);
                        *deferred_history_ops = true;
                        continue;
                    }
                    if let Err(err) = self.drop_stale_local_unit(shard) {
                        first_error.get_or_insert(err);
                        *deferred_history_ops = true;
                    }
                    histories.remove(&shard.key);
                    dropped_keys.push(shard.key);
                    continue;
                }

                if Self::copy_moved_away(state, meta, shard.key.shard, me) {
                    if !caught_up {
                        self.detach_local_unit(shard);
                        histories.remove(&shard.key);
                        synced.remove(&shard.key);
                        deferred_deletes.insert(shard.key, shard.name.clone());
                        dropped_keys.push(shard.key);
                        continue;
                    }
                    self.drop_local_unit(shard)?;
                    histories.remove(&shard.key);
                    deferred_deletes.remove(&shard.key);
                    dropped_keys.push(shard.key);
                    continue;
                }

                // Keep unallocated copies from an older lineage out of memory while leaving disk
                // files untouched when no in-sync node is currently present (so a later
                // `allocate_stale_primary` can still pick them up).
                if history_active
                    && !alloc.in_sync.contains(me)
                    && !alloc.recovering.contains(me)
                    && alloc.primary.as_ref() != Some(me)
                {
                    self.detach_local_unit(shard);
                    histories.remove(&shard.key);
                    synced.remove(&shard.key);
                    dropped_keys.push(shard.key);
                    continue;
                }

                // `allocate_stale_primary` target keeping its local copy: stamp the new lineage
                // and raise the shard term before marking it synced.
                if Self::is_stale_primary_target(alloc, me) && history_mismatch {
                    if let Some(Err(err)) = &history_check {
                        first_error.get_or_insert_with(|| err.clone());
                    } else if let Some(p) = &self.persistence
                        && let Err(err) =
                            p.set_local_history_id(&meta.name, shard.key, alloc.history_id)
                    {
                        first_error.get_or_insert(err);
                    } else {
                        histories.insert(shard.key, alloc.history_id);
                        if shard.repl.raise_term(alloc.primary_term.max(1))
                            && let Some(p) = &self.persistence
                        {
                            let _ = p.on_checkpoints(
                                &shard.name,
                                shard.key,
                                shard.repl.term(),
                                shard.repl.global(),
                            );
                        }
                    }
                }

                present.insert(shard.key);
                if synced
                    .get(&shard.key)
                    .is_some_and(|done| Arc::ptr_eq(done, meta))
                {
                    continue;
                }
                let mut guard = Self::lock(shard);
                if !Arc::ptr_eq(&guard.metadata, meta) {
                    self.sync_metadata(shard, &mut guard)?;
                }
                drop(guard);
                synced.insert(shard.key, Arc::clone(meta));
            }
            if !dropped_keys.is_empty()
                && let Some(name) = index_name
            {
                let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
                let remove_index = if let Some(held) = indices.get_mut(&name) {
                    held.retain(|s| !dropped_keys.contains(&s.key));
                    held.is_empty()
                } else {
                    false
                };
                if remove_index {
                    indices.remove(&name);
                    drop(indices);
                    self.index_analyzers
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(&name);
                    let mut req_cache = self
                        .request_cache
                        .write()
                        .unwrap_or_else(|p| p.into_inner());
                    for key in &dropped_keys {
                        req_cache.evict_index(key.uuid);
                    }
                }
            }
        }
        synced.retain(|key, _| present.contains(key));
        if caught_up && !deferred_deletes.is_empty() {
            let pending = std::mem::take(deferred_deletes);
            for (key, name) in pending {
                if present.contains(&key) {
                    continue;
                }
                let should_delete = match state.index_by_uuid(&key.uuid) {
                    None => true,
                    Some(meta) => Self::copy_moved_away(state, meta, key.shard, me),
                };
                if should_delete
                    && let Some(p) = &self.persistence
                    && let Err(err) = p.on_index_deleted(&name, key)
                {
                    deferred_deletes.insert(key, name);
                    first_error.get_or_insert(err);
                }
            }
        }
        let mut missing: Vec<(&Arc<IndexMetadata>, u32)> = Vec::new();
        let mut empty_inits: Vec<(&Arc<IndexMetadata>, u32, u64, u64)> = Vec::new();
        for meta in state.indices.values() {
            let units = self.unit_count_for(meta);
            for unit in 0..units {
                let key = ShardKey::new(meta.uuid, unit);
                if present.contains(&key) {
                    continue;
                }
                let Some(alloc) = meta.unit_allocation(unit) else {
                    continue;
                };
                if state.placement_version >= quorix_common::HISTORY_PLACEMENT_VERSION
                    && alloc.history_id > 0
                {
                    if Self::is_empty_primary_target(alloc, me) {
                        if !caught_up {
                            *deferred_history_ops = true;
                            continue;
                        }
                        let matches = matches!(
                            self.local_history_of(&meta.name, key, false, histories),
                            Ok(Some(h)) if h == alloc.history_id
                        );
                        if !matches {
                            empty_inits.push((meta, unit, alloc.history_id, alloc.primary_term));
                        }
                        continue;
                    }
                    if !alloc.in_sync.contains(me)
                        && !alloc.converting.contains(me)
                        && alloc.primary.as_ref() != Some(me)
                        && Self::node_present(state, me)
                        && Self::other_in_sync_present(state, alloc, me)
                        && !self.is_recovering_shard(key)
                        && let Some(p) = &self.persistence
                    {
                        if !caught_up {
                            *deferred_history_ops = true;
                            continue;
                        }
                        let stale_on_disk = match p.local_history_id(&meta.name, key) {
                            Ok(Some(h)) => h != alloc.history_id,
                            Ok(None) => false,
                            Err(err) => {
                                // Fail closed on marker read/corruption errors: keep disk files.
                                first_error.get_or_insert(err);
                                false
                            }
                        };
                        if stale_on_disk {
                            if !self.peer_confirms_history(state, meta, unit, alloc, me) {
                                *deferred_history_ops = true;
                                continue;
                            }
                            if let Err(err) = p.discard_stale_disk_copy(&meta.name, key) {
                                first_error.get_or_insert(err);
                                *deferred_history_ops = true;
                            } else {
                                histories.remove(&key);
                            }
                        }
                    }
                }
                if self.copy_role_for_alloc(state, meta, alloc, key, me) == CopyRole::New {
                    missing.push((meta, unit));
                }
            }
        }
        empty_inits.sort_by(|a, b| a.0.name.cmp(&b.0.name).then_with(|| a.1.cmp(&b.1)));
        for (meta, unit, history_id, primary_term) in empty_inits {
            match self.create_empty_primary_unit(meta, unit, history_id, primary_term) {
                Ok(()) => {
                    let key = ShardKey::new(meta.uuid, unit);
                    histories.insert(key, history_id);
                    synced.insert(key, Arc::clone(meta));
                }
                Err(err) => {
                    first_error.get_or_insert(err);
                }
            }
        }
        missing.sort_by(|a, b| a.0.name.cmp(&b.0.name).then_with(|| a.1.cmp(&b.1)));
        for (meta, unit) in missing {
            self.create_local_unit(meta, unit)?;
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Creates one empty local shard unit.
    fn create_local_unit(&self, meta: &Arc<IndexMetadata>, unit: u32) -> QuorixResult<()> {
        let key = ShardKey::new(meta.uuid, unit);
        let shard = Arc::new(self.build_shard_unit(&meta.name, key, Arc::clone(meta), &[])?);
        if let Some(p) = &self.persistence {
            p.on_index_created(&meta.name, key)?;
        }
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        let units = indices.entry(meta.name.clone()).or_default();
        if units.iter().all(|existing| existing.key != key) {
            units.push(shard);
            units.sort_by_key(|s| s.key.shard);
        }
        Ok(())
    }

    /// Replaces any prior local data for `unit` with a brand-new empty primary shard stamped
    /// with `history_id` and `primary_term`.
    fn create_empty_primary_unit(
        &self,
        meta: &Arc<IndexMetadata>,
        unit: u32,
        history_id: u64,
        primary_term: u64,
    ) -> QuorixResult<()> {
        let key = ShardKey::new(meta.uuid, unit);
        self.abandon_recovery(key, false);
        if let Some(p) = &self.persistence {
            p.reset_empty_shard(&meta.name, key, history_id)?;
        }
        let shard = Arc::new(self.build_shard_unit(&meta.name, key, Arc::clone(meta), &[])?);
        shard.repl.raise_term(primary_term.max(1));
        if let Some(p) = &self.persistence {
            let _ = p.on_checkpoints(&meta.name, key, shard.repl.term(), None);
        }
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        let units = indices.entry(meta.name.clone()).or_default();
        units.retain(|existing| existing.key != key);
        units.push(shard);
        units.sort_by_key(|s| s.key.shard);
        Ok(())
    }
    /// Detaches one local shard unit from memory without deleting its files on disk.
    fn detach_local_unit(&self, shard: &Arc<IndexShard>) {
        shard.detach();
        drop(Self::lock(shard));
    }

    /// Closes one local shard unit and deletes its data.
    fn drop_local_unit(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        shard.detach();
        // Wait for any in-flight refresh or merge swap holding the shard lock before deleting
        // its directory.
        drop(Self::lock(shard));
        if let Some(p) = &self.persistence {
            p.on_index_deleted(&shard.name, shard.key)?;
        }
        Ok(())
    }

    /// Closes one stale local shard unit and removes its disk directories (including `.recovering`
    /// and `.replaced`).
    fn drop_stale_local_unit(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        shard.detach();
        drop(Self::lock(shard));
        if let Some(p) = &self.persistence {
            p.discard_stale_disk_copy(&shard.name, shard.key)?;
        }
        Ok(())
    }

    fn follow_custom(
        &self,
        state: &Arc<ClusterState>,
        prev: Option<&ClusterState>,
    ) -> QuorixResult<()> {
        let changes = custom_changes(state, prev);
        let mut first_error: Option<QuorixError> = None;
        let mut keep = |result: QuorixResult<()>| {
            if let Err(err) = result {
                first_error.get_or_insert(err);
            }
        };
        let empty = Changes::default();
        let of = |kind: &str| changes.get(kind).unwrap_or(&empty);
        keep(self.follow_scripts_and_pipelines(of(KIND_STORED_SCRIPT), of(KIND_SEARCH_PIPELINE)));
        if changes.contains_key(KIND_CLUSTER_SETTINGS) {
            keep(settings_in_state(state).map(|(persistent, transient)| {
                self.install_cluster_settings(persistent, transient);
            }));
        }
        keep(self.follow_knn_models(of(KIND_KNN_MODEL)));
        keep(self.follow_ml_state(of(KIND_ML_STATE)));
        keep(self.follow_security(of(KIND_SECURITY), state.security_epoch));
        keep(self.follow_plugins(of(KIND_PLUGIN_STATE), state.state_version));
        keep(self.follow_sql_settings(of(KIND_SQL_SETTINGS)));
        keep(self.follow_datasources(of(KIND_DATASOURCE)));
        keep(self.follow_snapshot_repositories(of(KIND_SNAPSHOT_REPOSITORY)));
        first_error.map_or(Ok(()), Err)
    }

    /// Installs every script and pipeline of `state`, at start.
    pub(crate) fn install_scripts_and_pipelines(
        &self,
        state: &ClusterState,
        prev: Option<&ClusterState>,
    ) -> QuorixResult<()> {
        let changes = custom_changes(state, prev);
        let empty = Changes::default();
        let of = |kind: &str| changes.get(kind).unwrap_or(&empty);
        self.follow_scripts_and_pipelines(of(KIND_STORED_SCRIPT), of(KIND_SEARCH_PIPELINE))
    }

    fn follow_scripts_and_pipelines(
        &self,
        scripts: &Changes<'_>,
        pipelines: &Changes<'_>,
    ) -> QuorixResult<()> {
        if !scripts.upserts.is_empty() || !scripts.removed.is_empty() {
            let mut map = self
                .stored_scripts
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let mut bad = self
                .unreadable_stored_scripts
                .write()
                .unwrap_or_else(|p| p.into_inner());
            for id in &scripts.removed {
                map.remove(*id);
                bad.remove(*id);
            }
            for (id, raw) in &scripts.upserts {
                match crate::durable_state::stored_script_from_json(id, raw) {
                    Ok(record) => {
                        bad.remove(*id);
                        map.insert((*id).to_owned(), record);
                    }
                    Err(err) => {
                        map.remove(*id);
                        let msg = err.to_string();
                        eprintln!(
                            "quorix: warning: stored script [{id}] cannot be read by this version and was kept raw: {msg}"
                        );
                        bad.insert((*id).to_owned(), ((*raw).to_owned(), msg));
                    }
                }
            }
        }
        if !pipelines.upserts.is_empty() || !pipelines.removed.is_empty() {
            let mut map = self
                .search_pipelines
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let mut bad = self
                .unreadable_search_pipelines
                .write()
                .unwrap_or_else(|p| p.into_inner());
            for id in &pipelines.removed {
                map.remove(*id);
                bad.remove(*id);
            }
            for (id, raw) in &pipelines.upserts {
                match quorix_search::SearchPipelineDefinition::parse(*id, raw.as_bytes()) {
                    Ok(def) => {
                        bad.remove(*id);
                        map.insert((*id).to_owned(), Arc::new(def));
                    }
                    Err(err) => {
                        map.remove(*id);
                        let msg = err.to_string();
                        eprintln!(
                            "quorix: warning: search pipeline [{id}] cannot be read by this version and was kept raw: {msg}"
                        );
                        bad.insert((*id).to_owned(), ((*raw).to_owned(), msg));
                    }
                }
            }
        }
        Ok(())
    }

    /// Installs the k-NN models of `state`, at start.
    pub(crate) fn install_knn_models(
        &self,
        state: &ClusterState,
        prev: Option<&ClusterState>,
    ) -> QuorixResult<()> {
        let changes = custom_changes(state, prev);
        let empty = Changes::default();
        self.follow_knn_models(changes.get(KIND_KNN_MODEL).unwrap_or(&empty))
    }

    fn follow_knn_models(&self, models: &Changes<'_>) -> QuorixResult<()> {
        if models.upserts.is_empty() && models.removed.is_empty() {
            return Ok(());
        }
        let mut map = self.knn_models.write().unwrap_or_else(|p| p.into_inner());
        let mut bad = self
            .unreadable_knn_models
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for id in &models.removed {
            map.remove(*id);
            bad.remove(*id);
        }
        for (id, raw) in &models.upserts {
            match knn_model_from_json(id, raw) {
                Ok(model) => {
                    bad.remove(*id);
                    map.insert((*id).to_owned(), model);
                }
                Err(err) => {
                    map.remove(*id);
                    let msg = err.to_string();
                    eprintln!(
                        "quorix: warning: k-NN model [{id}] cannot be read by this version and was kept raw: {msg}"
                    );
                    bad.insert((*id).to_owned(), ((*raw).to_owned(), msg));
                }
            }
        }
        Ok(())
    }

    fn follow_ml_state(&self, ml: &Changes<'_>) -> QuorixResult<()> {
        for (id, raw) in &ml.upserts {
            let own = self
                .follow
                .own
                .consume(&custom_key(KIND_ML_STATE, id), Some(raw));
            if !own && *id == "all" {
                self.ml_state
                    .import_json(raw)
                    .map_err(|err| corrupt("ML state", id, err))?;
            }
        }
        Ok(())
    }

    fn follow_security(&self, security: &Changes<'_>, state_epoch: u64) -> QuorixResult<()> {
        let mut resources = BTreeMap::new();
        let mut epoch = state_epoch;
        for (id, raw) in &security.upserts {
            if self
                .follow
                .own
                .consume(&custom_key(KIND_SECURITY, id), Some(raw))
            {
                continue;
            }
            let envelope: Value =
                serde_json::from_str(raw).map_err(|err| corrupt("security config", id, err))?;
            let doc_epoch = envelope
                .get("epoch")
                .and_then(Value::as_u64)
                .ok_or_else(|| corrupt("security config", id, "missing epoch"))?;
            epoch = epoch.max(doc_epoch);
            if *id == SECURITY_EPOCH_ID {
                continue;
            }
            let value = envelope
                .get("value")
                .cloned()
                .ok_or_else(|| corrupt("security config", id, "missing value"))?;
            resources.insert((*id).to_owned(), value);
        }
        if resources.is_empty() && epoch == 0 {
            return Ok(());
        }
        self.security_config_store
            .restore_state(resources, epoch)
            .map_err(|err| QuorixError::StorageCorruption {
                reason: format!("replicated security config is invalid: {err}"),
                caused_by: None,
            })
    }

    fn follow_sql_settings(&self, settings: &Changes<'_>) -> QuorixResult<()> {
        for (id, raw) in &settings.upserts {
            let own = self
                .follow
                .own
                .consume(&custom_key(KIND_SQL_SETTINGS, id), Some(raw));
            if own || *id != SQL_SETTINGS_ID {
                continue;
            }
            let value: Value =
                serde_json::from_str(raw).map_err(|err| QuorixError::StorageCorruption {
                    reason: format!("replicated sql settings are invalid: {err}"),
                    caused_by: None,
                })?;
            let _ = self.sql_ppl_service.update_settings(&value);
        }
        Ok(())
    }

    /// Installs the query datasources of `state`, at start.
    pub(crate) fn follow_datasources_of(&self, state: &ClusterState) -> QuorixResult<()> {
        let changes = custom_changes(state, None);
        let empty = Changes::default();
        self.follow_datasources(changes.get(KIND_DATASOURCE).unwrap_or(&empty))
    }

    fn follow_datasources(&self, sources: &Changes<'_>) -> QuorixResult<()> {
        let store = &self.sql_ppl_service.datasources;
        for name in &sources.removed {
            if !self
                .follow
                .own
                .consume(&custom_key(KIND_DATASOURCE, name), None)
            {
                store.delete(name);
            }
            self.unreadable_datasources
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .remove(*name);
        }
        for (name, raw) in &sources.upserts {
            let own = self
                .follow
                .own
                .consume(&custom_key(KIND_DATASOURCE, name), Some(raw));
            if own {
                self.unreadable_datasources
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(*name);
                continue;
            }
            let parsed = serde_json::from_str::<Value>(raw)
                .map_err(|err| err.to_string())
                .and_then(|value| {
                    crate::sql_ppl_handler::parse_datasource_record(&value)
                        .map_err(|err| err.to_string())
                });
            match parsed {
                Ok(record) => {
                    self.unreadable_datasources
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(*name);
                    store.upsert(record);
                }
                Err(msg) => {
                    store.delete(name);
                    eprintln!(
                        "quorix: warning: query datasource [{name}] cannot be read by this version and was kept raw: {msg}"
                    );
                    self.unreadable_datasources
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert((*name).to_owned(), ((*raw).to_owned(), msg));
                }
            }
        }
        Ok(())
    }

    fn follow_plugins(&self, plugins: &Changes<'_>, state_version: u64) -> QuorixResult<()> {
        for (name, raw) in &plugins.upserts {
            // Never skip via `OwnWrites`: an earlier commit seen after a newer local write
            // would revert memory and cause the newer entry to be skipped. Version tracking inside
            // `PluginRegistry` ignores stale states without dropping newer updates.
            self.plugin_registry
                .restore_plugin_state_at(name, raw, Some(state_version))?;
        }
        Ok(())
    }

    fn follow_snapshot_repositories(&self, repositories: &Changes<'_>) -> QuorixResult<()> {
        let registry = self.snapshot_engine.repositories();
        for name in &repositories.removed {
            if !self
                .follow
                .own
                .consume(&custom_key(KIND_SNAPSHOT_REPOSITORY, name), None)
            {
                // A repository that is not registered here is already gone.
                let _ = registry.delete(name);
            }
            self.unreadable_snapshot_repos
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .remove(*name);
        }
        for (name, raw) in &repositories.upserts {
            let own = self
                .follow
                .own
                .consume(&custom_key(KIND_SNAPSHOT_REPOSITORY, name), Some(raw));
            if own {
                self.unreadable_snapshot_repos
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(*name);
                continue;
            }
            match registry.create_from_json(name, raw.as_bytes()) {
                Ok(_) => {
                    self.unreadable_snapshot_repos
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(*name);
                }
                Err(err) => {
                    let msg = format!("{err:?}");
                    eprintln!(
                        "quorix: warning: snapshot repository [{name}] cannot be registered by this version and was kept raw: {msg}"
                    );
                    self.unreadable_snapshot_repos
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert((*name).to_owned(), ((*raw).to_owned(), msg));
                }
            }
        }
        Ok(())
    }
}

/// Serialises a k-NN model record for the cluster state.
pub(crate) fn knn_model_to_json(record: &KnnModelRecord) -> String {
    json!({
        "model_id": record.model_id,
        "state": record.state,
        "description": record.description,
        "space_type": record.space_type,
        "dimension": record.dimension,
        "method_name": record.method_name,
        "engine": record.engine,
        "training_index": record.training_index,
        "training_field": record.training_field,
        "timestamp_ms": record.timestamp_ms,
        "model_blob_size_in_bytes": record.model_blob_size_in_bytes,
    })
    .to_string()
}

fn knn_model_from_json(id: &str, raw: &str) -> QuorixResult<KnnModelRecord> {
    let v: Value = serde_json::from_str(raw).map_err(|err| corrupt("k-NN model", id, err))?;
    let text = |name: &str| {
        v.get(name)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| corrupt("k-NN model", id, format!("missing [{name}]")))
    };
    let number = |name: &str| {
        v.get(name)
            .and_then(Value::as_u64)
            .ok_or_else(|| corrupt("k-NN model", id, format!("missing [{name}]")))
    };
    Ok(KnnModelRecord {
        model_id: text("model_id")?,
        state: text("state")?,
        description: text("description")?,
        space_type: text("space_type")?,
        dimension: u32::try_from(number("dimension")?)
            .map_err(|_| corrupt("k-NN model", id, "dimension out of range"))?,
        method_name: text("method_name")?,
        engine: text("engine")?,
        training_index: text("training_index")?,
        training_field: text("training_field")?,
        timestamp_ms: number("timestamp_ms")?,
        model_blob_size_in_bytes: number("model_blob_size_in_bytes")?,
    })
}

#[cfg(test)]
#[path = "state_follow_tests.rs"]
mod tests;
