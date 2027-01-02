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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
use crate::engine_state::KnnModelRecord;

/// Key of a custom document in the cluster state.
pub fn custom_key(kind: &str, id: &str) -> String {
    format!("{kind}/{id}")
}

pub(crate) fn is_unknown_commit_error(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Timeout { .. }
            | QuorixError::ServiceUnavailable { .. }
            | QuorixError::Io { .. }
    )
}

pub(crate) fn normalize_unknown_commit_error(err: QuorixError) -> QuorixError {
    match err {
        QuorixError::Timeout { reason } | QuorixError::Io { reason, .. } => {
            QuorixError::ServiceUnavailable { reason }
        }
        other => other,
    }
}

fn lock_tokio_blocking(lock: &Arc<tokio::sync::Mutex<()>>) -> tokio::sync::OwnedMutexGuard<()> {
    if let Ok(guard) = Arc::clone(lock).try_lock_owned() {
        return guard;
    }
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| Arc::clone(lock).blocking_lock_owned())
        }
        _ => Arc::clone(lock).blocking_lock_owned(),
    }
}

#[derive(Debug)]
struct KeyState {
    lock: Arc<tokio::sync::Mutex<()>>,
    needs_fence: Arc<AtomicBool>,
    version: u64,
    value: Option<String>,
}

/// Per-key writer and follower gates plus last committed `(state_version, value)` tracking.
#[derive(Debug, Default)]
pub struct CustomKeyGates(Mutex<CustomKeyGatesInner>);

#[derive(Debug, Default)]
struct CustomKeyGatesInner {
    safe_follow_version: u64,
    keys: BTreeMap<String, KeyState>,
}

/// Held gate for one custom-state key.
pub struct KeyGateGuard {
    _guard: tokio::sync::OwnedMutexGuard<()>,
    needs_fence: Arc<AtomicBool>,
}

impl KeyGateGuard {
    pub(crate) fn needs_fence(&self) -> bool {
        self.needs_fence.load(Ordering::Acquire)
    }

    pub(crate) fn set_needs_fence(&self, value: bool) {
        self.needs_fence.store(value, Ordering::Release);
    }
}

impl CustomKeyGates {
    fn handles_for(&self, key: &str) -> (Arc<tokio::sync::Mutex<()>>, Arc<AtomicBool>) {
        let mut inner = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let entry = inner
            .keys
            .entry(key.to_owned())
            .or_insert_with(|| KeyState {
                lock: Arc::new(tokio::sync::Mutex::new(())),
                needs_fence: Arc::new(AtomicBool::new(false)),
                version: 0,
                value: None,
            });
        (Arc::clone(&entry.lock), Arc::clone(&entry.needs_fence))
    }

    pub(crate) fn acquire_blocking(&self, key: &str) -> KeyGateGuard {
        let (lock, needs_fence) = self.handles_for(key);
        let guard = lock_tokio_blocking(&lock);
        KeyGateGuard {
            _guard: guard,
            needs_fence,
        }
    }

    pub async fn acquire_async(&self, key: &str) -> KeyGateGuard {
        let (lock, needs_fence) = self.handles_for(key);
        let guard = lock.lock_owned().await;
        KeyGateGuard {
            _guard: guard,
            needs_fence,
        }
    }

    /// Returns `true` when `incoming` at `version` is stale (`version <= recorded`) or matches
    /// the recorded value (advancing the recorded version when `version` is higher so older
    /// snapshots arriving later stay rejected). Must be called while holding the key's gate.
    pub(crate) fn skip_or_advance(&self, key: &str, version: u64, incoming: Option<&str>) -> bool {
        let mut inner = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = inner.keys.get_mut(key) else {
            return false;
        };
        if entry.version == 0 {
            return false;
        }
        if version <= entry.version {
            return true;
        }
        if entry.value.as_deref() == incoming {
            entry.version = version;
            return true;
        }
        false
    }

    /// Records `value` at `version` for `key`, keeping the highest version seen.
    pub(crate) fn record_at(&self, key: &str, version: u64, value: Option<&str>) {
        let mut inner = self.0.lock().unwrap_or_else(|p| p.into_inner());
        match inner.keys.get_mut(key) {
            Some(entry) if version >= entry.version => {
                entry.version = version;
                entry.value = value.map(str::to_owned);
            }
            Some(_) => {}
            None => {
                inner.keys.insert(
                    key.to_owned(),
                    KeyState {
                        lock: Arc::new(tokio::sync::Mutex::new(())),
                        needs_fence: Arc::new(AtomicBool::new(false)),
                        version,
                        value: value.map(str::to_owned),
                    },
                );
            }
        }
    }

    /// Records `value` at `version` unconditionally (used after a fence reload).
    pub(crate) fn force_record_at(&self, key: &str, version: u64, value: Option<&str>) {
        let mut inner = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let entry = inner
            .keys
            .entry(key.to_owned())
            .or_insert_with(|| KeyState {
                lock: Arc::new(tokio::sync::Mutex::new(())),
                needs_fence: Arc::new(AtomicBool::new(false)),
                version,
                value: value.map(str::to_owned),
            });
        entry.version = version;
        entry.value = value.map(str::to_owned);
    }

    /// Removes records for deleted keys once no writer holds or waits on them, no commit fence
    /// is pending, and the ordered follower has advanced past the deletion version.
    pub(crate) fn prune_deleted(&self, safe_version: u64) {
        let mut inner = self.0.lock().unwrap_or_else(|p| p.into_inner());
        inner.safe_follow_version = inner.safe_follow_version.max(safe_version);
        let floor = inner.safe_follow_version;
        inner.keys.retain(|_, entry| {
            let removable = entry.value.is_none()
                && entry.version != 0
                && entry.version <= floor
                && !entry.needs_fence.load(Ordering::Acquire)
                && Arc::strong_count(&entry.lock) == 1
                && Arc::strong_count(&entry.needs_fence) == 1;
            !removable
        });
    }

    /// Returns keys whose recorded version exceeds `min_version`.
    pub(crate) fn keys_recorded_above(&self, min_version: u64) -> Vec<String> {
        let inner = self.0.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .keys
            .iter()
            .filter(|(_, entry)| entry.version > min_version)
            .map(|(k, _)| k.clone())
            .collect()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn tracked_key_count(&self) -> usize {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).keys.len()
    }
}

/// What the follower remembers between two calls.
#[derive(Debug, Default)]
pub struct FollowState {
    /// Per-key writer and follower gates for custom-state entries.
    pub custom_gates: Arc<CustomKeyGates>,
    /// Serializes `follow_custom` executions so two callers never diff against the same older
    /// snapshot and apply out of order.
    custom_follow_lock: Arc<tokio::sync::Mutex<()>>,
    /// Serialises writers of the settings documents; readers and the follower never take it.
    pub(crate) settings_writer: Mutex<()>,
    /// Number of times applying a replicated security document failed.
    security_config_apply_failures: AtomicU64,
    /// Last epoch millisecond when a security config apply failure was logged.
    security_config_apply_last_log_ms: AtomicU64,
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
    /// Whether a plugin state update was deferred due to a re-entrant held gate.
    deferred_custom: bool,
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
    archive: impl FnOnce(BTreeMap<String, String>) -> BTreeMap<String, String>,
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
        archive(parse(CLUSTER_SETTINGS_PERSISTENT_ID)?),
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
///
/// Any key listed in `extra` (keys whose local recorded version exceeds `prev.state_version`) is
/// included even when `new` matches `prev`, so a local write followed by a remote state restoring
/// the previous value is still reconciled.
fn custom_changes<'a>(
    new: &'a ClusterState,
    prev: Option<&'a ClusterState>,
    extra: &'a [String],
) -> BTreeMap<&'a str, Changes<'a>> {
    let mut out: BTreeMap<&str, Changes<'_>> = BTreeMap::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for (key, value) in new.custom.iter() {
        let unchanged = prev.is_some_and(|p| p.custom.get(key.as_str()) == Some(value));
        if unchanged {
            continue;
        }
        if let Some((kind, id)) = key.split_once('/') {
            seen.insert(key.as_str());
            out.entry(kind).or_default().upserts.push((id, value));
        }
    }
    if let Some(prev) = prev {
        for key in prev.custom.keys() {
            if new.custom.contains_key(key.as_str()) {
                continue;
            }
            if let Some((kind, id)) = key.split_once('/') {
                seen.insert(key.as_str());
                out.entry(kind).or_default().removed.push(id);
            }
        }
    }
    for key in extra {
        if !seen.insert(key.as_str()) {
            continue;
        }
        let Some((kind, id)) = key.split_once('/') else {
            continue;
        };
        match new.custom.get(key.as_str()) {
            Some(value) => out.entry(kind).or_default().upserts.push((id, value)),
            None => out.entry(kind).or_default().removed.push(id),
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
        let (custom_same, mut first_error) = {
            let mut applied = self
                .follow
                .applied
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let state = self.store.current_state();
            if let Some(node) = state.node(&self.cluster().local_node_id()) {
                self.hooks.local_node().on_local_node(node);
            }
            let caught_up = self.store.is_caught_up();
            let indices_same = applied
                .indices
                .as_ref()
                .is_some_and(|prev| Arc::ptr_eq(&prev.indices, &state.indices))
                && ((applied.deferred_deletes.is_empty() && !applied.deferred_history_ops)
                    || !caught_up);
            let custom_same = !applied.deferred_custom
                && applied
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
            (custom_same, first_error)
        };
        if !custom_same {
            // Re-entrant calls from a thread already holding a plugin gate defer instead of
            // taking `custom_follow_lock`, preventing deadlock with a follower waiting on that
            // gate.
            if quorix_plugins::current_thread_holds_any_gate() {
                self.follow
                    .applied
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .deferred_custom = true;
                return first_error.map_or(Ok(()), Err);
            }
            // Serialize custom follows and re-read `(state, prev_custom)` inside the lock so two
            // callers never diff against the same older snapshot and apply out of order.
            // `follow.applied` is released before taking any per-key or per-plugin gate.
            let _follow_guard = lock_tokio_blocking(&self.follow.custom_follow_lock);
            let (state, prev_custom, same_now) = {
                let applied = self
                    .follow
                    .applied
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                let state = self.store.current_state();
                let same_now = !applied.deferred_custom
                    && applied
                        .custom
                        .as_ref()
                        .is_some_and(|prev| Arc::ptr_eq(&prev.custom, &state.custom));
                (state, applied.custom.clone(), same_now)
            };
            if !same_now {
                let (custom_res, deferred) = self.follow_custom(&state, prev_custom.as_deref());
                let mut prune_version = None;
                if let Err(err) = custom_res {
                    first_error.get_or_insert(err);
                    let mut applied = self
                        .follow
                        .applied
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    applied.deferred_custom = true;
                } else {
                    let mut applied = self
                        .follow
                        .applied
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    if deferred {
                        applied.deferred_custom = true;
                    } else if applied
                        .custom
                        .as_ref()
                        .is_none_or(|cur| state.state_version >= cur.state_version)
                    {
                        prune_version = Some(state.state_version);
                        applied.custom = Some(state);
                        applied.deferred_custom = false;
                    }
                }
                if let Some(safe_version) = prune_version {
                    self.follow.custom_gates.prune_deleted(safe_version);
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Whether the last state application deferred a stale-copy cleanup, empty-primary init, or
    /// re-entrant custom-state follow waiting to be retried.
    #[must_use]
    pub fn has_deferred_history_ops(&self) -> bool {
        let applied = self
            .follow
            .applied
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        applied.deferred_history_ops || applied.deferred_custom
    }

    /// Returns how many times applying a replicated security document failed on this node.
    #[must_use]
    pub fn security_config_apply_failures(&self) -> u64 {
        self.follow
            .security_config_apply_failures
            .load(Ordering::Relaxed)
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

    /// Rounded-up store size in bytes for every shard unit currently open on this node.
    #[must_use]
    pub fn local_shard_sizes(&self) -> Vec<(IndexUuid, u32, u64)> {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::new();
        for shards in indices.values() {
            for shard in shards {
                let st = Self::lock(shard);
                let bytes = quorix_common::round_shard_size_up(st.store_size_bytes());
                drop(st);
                out.push((shard.key.uuid, shard.key.shard, bytes));
            }
        }
        out
    }

    /// Primary shard units assigned to this node whose existing files on disk are not open yet,
    /// grouped by index uuid with sorted shard numbers. Brand-new `CopyRole::New` indices and
    /// already-open replicas undergoing promotion are excluded.
    #[must_use]
    pub fn unopened_primaries(&self) -> std::collections::BTreeMap<IndexUuid, Vec<u32>> {
        let state = self.store.current_state();
        if state.nodes.is_empty() {
            return std::collections::BTreeMap::new();
        }
        let me = self.cluster().local_node_id();
        // Copy only shard keys under the read lock, then build the lookup set outside it.
        let local_keys: Vec<ShardKey> = {
            let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
            indices.values().flatten().map(|shard| shard.key).collect()
        };
        let local: HashSet<ShardKey> = local_keys.into_iter().collect();
        let mut out = std::collections::BTreeMap::new();
        for meta in state.indices.values() {
            let units = self.unit_count_for(meta);
            let mut missing = Vec::new();
            for unit in 0..units {
                let alloc = meta.unit_allocation(unit).unwrap_or(&meta.allocation);
                if alloc.primary.as_ref() != Some(&me) {
                    continue;
                }
                let key = ShardKey::new(meta.uuid, unit);
                if local.contains(&key) {
                    if let Some(floor) = alloc.history_floor
                        && self.checkpoints_of(key).is_ok_and(|cp| cp.local < floor)
                    {
                        missing.push(unit);
                    }
                    continue;
                }
                if self.copy_role_for_alloc(&state, meta, alloc, key, &me) == CopyRole::Recover {
                    missing.push(unit);
                }
            }
            if !missing.is_empty() {
                out.insert(meta.uuid, missing);
            }
        }
        out
    }

    /// Shard units whose copy this node must obtain by recovery: `(key, name, primary term)`.
    #[must_use]
    pub fn pending_shard_recoveries(&self) -> Vec<(ShardKey, String, u64)> {
        let state = self.store.current_state();
        let me = self.cluster().local_node_id();
        // Copy only shard keys under the read lock, then build the lookup set outside it.
        let local_keys: Vec<ShardKey> = {
            let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
            indices.values().flatten().map(|shard| shard.key).collect()
        };
        let local: HashSet<ShardKey> = local_keys.into_iter().collect();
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
        let floor_holder =
            Self::is_floor_holder(allocation, me) && self.has_local_data_for_key(&meta.name, key);
        let listed =
            allocation.in_sync.contains(me) || allocation.recovering.contains(me) || floor_holder;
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

    /// Returns the lineage `history_id` of the local copy of `key`, when known.
    #[must_use]
    pub fn history_id_of(&self, key: ShardKey) -> Option<u64> {
        let shard = self.shard_by_key(key).ok()?;
        let applied = self
            .follow
            .applied
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        self.local_history_of(&shard.name, key, true, &applied.histories)
            .ok()
            .flatten()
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
    /// Whether this node is the recorded `history_floor_holder` while a `history_floor` is set.
    /// Such a copy must not be detached or deleted on return before promotion can pull from it.
    fn is_floor_holder(alloc: &quorix_common::IndexAllocation, me: &NodeId) -> bool {
        alloc.history_floor.is_some() && alloc.history_floor_holder.as_ref() == Some(me)
    }

    /// Whether the local copy of `unit` in `meta` is no longer wanted: the state lists copies on
    /// other nodes that are in sync and present, and not this node.
    fn copy_moved_away(state: &ClusterState, meta: &IndexMetadata, unit: u32, me: &NodeId) -> bool {
        let Some(allocation) = meta.unit_allocation(unit) else {
            return false;
        };
        if Self::is_floor_holder(allocation, me) {
            return false;
        }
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
        // First, as it waits for a try that may still add a unit of a deleted index.
        let discarded = self.discard_deleted_failed_shards(state);
        let local: Vec<Vec<Arc<IndexShard>>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect();
        let mut present: HashSet<ShardKey> = HashSet::new();
        let mut first_error: Option<QuorixError> = discarded.err();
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
                    && !Self::is_floor_holder(alloc, me)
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
                    && !Self::is_floor_holder(alloc, me)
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
                        let old_term = shard.repl.term();
                        let next_term = alloc.primary_term.max(1);
                        let max_seq = shard.pool.live_version_map().max_seq_no().as_i64();
                        if shard.repl.raise_term_from(old_term, next_term, max_seq)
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
                    Some(meta) => {
                        let protected_holder = meta
                            .unit_allocation(key.shard)
                            .is_some_and(|a| Self::is_floor_holder(a, me));
                        !protected_holder && Self::copy_moved_away(state, meta, key.shard, me)
                    }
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
                // Never a new, empty unit in the place of one that could not be opened.
                if present.contains(&key) || self.is_closed_shard(key) {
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
                        && !Self::is_floor_holder(alloc, me)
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
    pub(crate) fn create_local_unit(
        &self,
        meta: &Arc<IndexMetadata>,
        unit: u32,
    ) -> QuorixResult<()> {
        let key = ShardKey::new(meta.uuid, unit);
        // Open the persistence handle before building the shard so `build_shard_unit` always
        // captures a non-zero handle epoch (matching `create_empty_primary_unit`).
        if let Some(p) = &self.persistence {
            p.on_index_created(&meta.name, key)?;
        }
        let shard = Arc::new(self.build_shard_unit(&meta.name, key, Arc::clone(meta), &[])?);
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
        crate::engine::retire_shard(shard);
    }

    /// Closes one local shard unit and deletes its data.
    fn drop_local_unit(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        // Wait for any in-flight refresh/merge commit, state holder, or WAL append before
        // deleting its directory.
        crate::engine::retire_shard(shard);
        if let Some(p) = &self.persistence {
            p.on_index_deleted(&shard.name, shard.key)?;
        }
        Ok(())
    }

    /// Closes one stale local shard unit and removes its disk directories (including `.recovering`
    /// and `.replaced`).
    fn drop_stale_local_unit(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        crate::engine::retire_shard(shard);
        if let Some(p) = &self.persistence {
            p.discard_stale_disk_copy(&shard.name, shard.key)?;
        }
        Ok(())
    }

    pub fn follow_custom(
        &self,
        state: &Arc<ClusterState>,
        prev: Option<&ClusterState>,
    ) -> (QuorixResult<()>, bool) {
        let mut extra = Vec::new();
        if let Some(prev) = prev {
            let min_ver = prev.state_version;
            extra.extend(self.follow.custom_gates.keys_recorded_above(min_ver));
            for id in self.plugin_registry.plugins_recorded_above(min_ver) {
                extra.push(custom_key(KIND_PLUGIN_STATE, &id));
            }
            for id in self.security_config_store.versioned_keys_above(min_ver) {
                extra.push(custom_key(KIND_SECURITY, &id));
            }
        }
        let changes = custom_changes(state, prev, &extra);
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
            keep(
                settings_in_state(state, |m| self.archive_cluster_settings(m)).map(
                    |(persistent, transient)| {
                        self.install_cluster_settings(persistent, transient);
                    },
                ),
            );
        }
        keep(self.follow_knn_models(of(KIND_KNN_MODEL)));
        keep(self.follow_ml_state(of(KIND_ML_STATE), state.state_version));
        keep(self.follow_security(of(KIND_SECURITY), state.security_epoch, state.state_version));
        let mut deferred = false;
        match self.follow_plugins(of(KIND_PLUGIN_STATE), state.state_version) {
            Ok(d) => deferred = d,
            Err(err) => keep(Err(err)),
        }
        keep(self.follow_sql_settings(of(KIND_SQL_SETTINGS), state.state_version));
        keep(self.follow_datasources(of(KIND_DATASOURCE), state.state_version));
        keep(self.follow_snapshot_repositories(of(KIND_SNAPSHOT_REPOSITORY), state.state_version));
        (first_error.map_or(Ok(()), Err), deferred)
    }

    /// Installs every script and pipeline of `state`, at start.
    pub(crate) fn install_scripts_and_pipelines(
        &self,
        state: &ClusterState,
        prev: Option<&ClusterState>,
    ) -> QuorixResult<()> {
        let changes = custom_changes(state, prev, &[]);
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
        let changes = custom_changes(state, prev, &[]);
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

    fn follow_ml_state(&self, ml: &Changes<'_>, state_version: u64) -> QuorixResult<()> {
        for (id, raw) in &ml.upserts {
            let key = custom_key(KIND_ML_STATE, id);
            let _gate = self.follow.custom_gates.acquire_blocking(&key);
            if self
                .follow
                .custom_gates
                .skip_or_advance(&key, state_version, Some(raw))
            {
                continue;
            }
            if *id == "all" {
                self.ml_state
                    .import_json(raw)
                    .map_err(|err| corrupt("ML state", id, err))?;
            }
            self.follow
                .custom_gates
                .record_at(&key, state_version, Some(raw));
        }
        Ok(())
    }

    fn record_security_apply_failure(&self, err: &QuorixError) {
        const LOG_INTERVAL_MS: u64 = 60_000;
        let count = self
            .follow
            .security_config_apply_failures
            .fetch_add(1, Ordering::Relaxed)
            + 1;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let prev = self
            .follow
            .security_config_apply_last_log_ms
            .load(Ordering::Relaxed);
        if prev == 0 || now_ms.saturating_sub(prev) >= LOG_INTERVAL_MS {
            let _ = self
                .follow
                .security_config_apply_last_log_ms
                .compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed);
            eprintln!(
                "quorix: error: failed to apply replicated security configuration (keeping previous configuration, total failures={count}): {err}"
            );
        }
    }

    fn follow_security(
        &self,
        security: &Changes<'_>,
        state_epoch: u64,
        state_version: u64,
    ) -> QuorixResult<()> {
        if security.upserts.is_empty() && security.removed.is_empty() && state_epoch == 0 {
            return Ok(());
        }
        let mut batch = match crate::durable_state::parse_security_entries(
            security.upserts.iter().copied(),
            state_version,
            state_epoch,
        ) {
            Ok(batch) => batch,
            Err(err) => {
                self.record_security_apply_failure(&err);
                return Err(err);
            }
        };
        batch.removed = security.removed.iter().map(|id| (*id).to_owned()).collect();
        if let Err(err) = self.security_config_store.apply_committed_batch(batch) {
            let wrapped = QuorixError::StorageCorruption {
                reason: format!("replicated security config is invalid: {err}"),
                caused_by: None,
            };
            self.record_security_apply_failure(&wrapped);
            return Err(wrapped);
        }
        Ok(())
    }

    fn follow_sql_settings(&self, settings: &Changes<'_>, state_version: u64) -> QuorixResult<()> {
        for id in &settings.removed {
            let key = custom_key(KIND_SQL_SETTINGS, id);
            let _gate = self.follow.custom_gates.acquire_blocking(&key);
            if self
                .follow
                .custom_gates
                .skip_or_advance(&key, state_version, None)
            {
                continue;
            }
            if *id == SQL_SETTINGS_ID {
                self.apply_sql_settings_raw(None)?;
            }
            self.follow
                .custom_gates
                .record_at(&key, state_version, None);
        }
        for (id, raw) in &settings.upserts {
            let key = custom_key(KIND_SQL_SETTINGS, id);
            let _gate = self.follow.custom_gates.acquire_blocking(&key);
            if self
                .follow
                .custom_gates
                .skip_or_advance(&key, state_version, Some(raw))
            {
                continue;
            }
            if *id == SQL_SETTINGS_ID {
                self.apply_sql_settings_raw(Some(raw))?;
            }
            self.follow
                .custom_gates
                .record_at(&key, state_version, Some(raw));
        }
        Ok(())
    }

    /// Installs the query datasources of `state`, at start.
    pub(crate) fn follow_datasources_of(&self, state: &ClusterState) -> QuorixResult<()> {
        let changes = custom_changes(state, None, &[]);
        let empty = Changes::default();
        self.follow_datasources(
            changes.get(KIND_DATASOURCE).unwrap_or(&empty),
            state.state_version,
        )
    }

    fn follow_datasources(&self, sources: &Changes<'_>, state_version: u64) -> QuorixResult<()> {
        for name in &sources.removed {
            let key = custom_key(KIND_DATASOURCE, name);
            let _gate = self.follow.custom_gates.acquire_blocking(&key);
            if self
                .follow
                .custom_gates
                .skip_or_advance(&key, state_version, None)
            {
                continue;
            }
            self.apply_datasource_raw(name, None);
            self.follow
                .custom_gates
                .record_at(&key, state_version, None);
        }
        for (name, raw) in &sources.upserts {
            let key = custom_key(KIND_DATASOURCE, name);
            let _gate = self.follow.custom_gates.acquire_blocking(&key);
            if self
                .follow
                .custom_gates
                .skip_or_advance(&key, state_version, Some(raw))
            {
                continue;
            }
            self.apply_datasource_raw(name, Some(raw));
            self.follow
                .custom_gates
                .record_at(&key, state_version, Some(raw));
        }
        Ok(())
    }

    fn follow_plugins(&self, plugins: &Changes<'_>, state_version: u64) -> QuorixResult<bool> {
        let mut deferred = false;
        for (name, raw) in &plugins.upserts {
            let applied = self.plugin_registry.restore_plugin_state_at_or_defer(
                name,
                raw,
                Some(state_version),
            )?;
            if !applied {
                deferred = true;
            }
        }
        Ok(deferred)
    }

    fn follow_snapshot_repositories(
        &self,
        repositories: &Changes<'_>,
        state_version: u64,
    ) -> QuorixResult<()> {
        for name in &repositories.removed {
            let key = custom_key(KIND_SNAPSHOT_REPOSITORY, name);
            let _gate = self.follow.custom_gates.acquire_blocking(&key);
            if self
                .follow
                .custom_gates
                .skip_or_advance(&key, state_version, None)
            {
                continue;
            }
            self.apply_snapshot_repo_raw(name, None);
            self.follow
                .custom_gates
                .record_at(&key, state_version, None);
        }
        for (name, raw) in &repositories.upserts {
            let key = custom_key(KIND_SNAPSHOT_REPOSITORY, name);
            let _gate = self.follow.custom_gates.acquire_blocking(&key);
            if self
                .follow
                .custom_gates
                .skip_or_advance(&key, state_version, Some(raw))
            {
                continue;
            }
            self.apply_snapshot_repo_raw(name, Some(raw));
            self.follow
                .custom_gates
                .record_at(&key, state_version, Some(raw));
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
