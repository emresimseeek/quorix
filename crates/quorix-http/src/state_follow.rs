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

use quorix_common::{ClusterState, IndexMetadata, IndexUuid, NodeId, QuorixError, QuorixResult};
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
    /// State whose custom documents were last followed.
    custom: Option<Arc<ClusterState>>,
    /// Metadata each local copy was last checked against, so an unchanged index costs no lock.
    synced: HashMap<IndexUuid, Arc<IndexMetadata>>,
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
        let indices_same = applied
            .indices
            .as_ref()
            .is_some_and(|prev| Arc::ptr_eq(&prev.indices, &state.indices));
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
            match self.follow_indices(&state, &me, &mut applied.synced) {
                Ok(()) => applied.indices = Some(Arc::clone(&state)),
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

    /// Whether this node holds a copy of the index `uuid`.
    #[must_use]
    pub fn has_local_copy(&self, uuid: IndexUuid) -> bool {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .any(|shard| shard.uuid == uuid)
    }

    /// Indices whose copy this node must obtain by recovery: `(uuid, name, primary term)`.
    #[must_use]
    pub fn pending_recoveries(&self) -> Vec<(IndexUuid, String, u64)> {
        let state = self.store.current_state();
        let me = self.cluster().local_node_id();
        let local: HashSet<IndexUuid> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .map(|shard| shard.uuid)
            .collect();
        let mut out: Vec<(IndexUuid, String, u64)> = state
            .indices
            .values()
            .filter(|meta| !local.contains(&meta.uuid))
            .filter(|meta| self.copy_role(&state, meta, &me) == CopyRole::Recover)
            .map(|meta| (meta.uuid, meta.name.clone(), meta.allocation.primary_term))
            .collect();
        out.sort_by(|a, b| a.1.cmp(&b.1));
        out
    }

    fn has_local_data(&self, meta: &IndexMetadata) -> bool {
        self.persistence
            .as_ref()
            .is_some_and(|p| p.has_local_data(&meta.name, meta.uuid))
    }

    /// The rule that separates a new index from one that must be recovered: a new index has one
    /// in-sync copy, this node's, was never written to (its primary term is 1) and has no
    /// directory here. A node without any registered data node (an engine that was never
    /// connected to a cluster) treats every index like that.
    fn copy_role(&self, state: &ClusterState, meta: &IndexMetadata, me: &NodeId) -> CopyRole {
        let allocation = &meta.allocation;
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
        if never_written && !self.has_local_data(meta) {
            CopyRole::New
        } else {
            CopyRole::Recover
        }
    }

    /// Whether the local copy of `meta` is no longer wanted: the state lists copies on other
    /// nodes that are in sync and present, and not this node.
    ///
    /// A node that the state does not show as present keeps its copy: it leaves, or was cut off.
    /// The copy still serves reads, is flushed at shutdown, and its files make the recovery
    /// short when the node comes back.
    fn copy_moved_away(state: &ClusterState, meta: &IndexMetadata, me: &NodeId) -> bool {
        let allocation = &meta.allocation;
        let listed = allocation.in_sync.contains(me)
            || allocation.recovering.contains(me)
            || allocation.primary.as_ref() == Some(me);
        !listed
            && state.node(me).is_some_and(|node| node.present)
            && allocation
                .in_sync
                .iter()
                .any(|node| state.node(node).is_some_and(|n| n.present))
    }

    fn follow_indices(
        &self,
        state: &Arc<ClusterState>,
        me: &NodeId,
        synced: &mut HashMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> QuorixResult<()> {
        let local: Vec<Arc<IndexShard>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect();
        let mut present: HashSet<IndexUuid> = HashSet::with_capacity(local.len());
        for shard in local {
            match state.index_by_uuid(&shard.uuid) {
                Some(meta) if !Self::copy_moved_away(state, meta, me) => {
                    present.insert(shard.uuid);
                    if synced
                        .get(&shard.uuid)
                        .is_some_and(|done| Arc::ptr_eq(done, meta))
                    {
                        continue;
                    }
                    let mut guard = Self::lock(&shard);
                    if !Arc::ptr_eq(&guard.metadata, meta) {
                        self.sync_metadata(&shard, &mut guard)?;
                    }
                    drop(guard);
                    synced.insert(shard.uuid, Arc::clone(meta));
                }
                _ => self.drop_local_copy(&shard)?,
            }
        }
        synced.retain(|uuid, _| present.contains(uuid));
        let mut missing: Vec<&Arc<IndexMetadata>> = state
            .indices
            .values()
            .filter(|meta| !present.contains(&meta.uuid))
            .collect();
        missing.sort_by(|a, b| a.name.cmp(&b.name));
        for meta in missing {
            if self.copy_role(state, meta, me) == CopyRole::New {
                self.create_local_copy(meta)?;
            }
        }
        Ok(())
    }

    /// Creates the empty local copy of a new index.
    fn create_local_copy(&self, meta: &Arc<IndexMetadata>) -> QuorixResult<()> {
        let shard = Arc::new(self.build_shard(&meta.name, meta.uuid, Arc::clone(meta))?);
        if let Some(p) = &self.persistence {
            p.on_index_created(&meta.name, meta.uuid)?;
        }
        self.indices
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .entry(meta.name.clone())
            .or_insert(shard);
        Ok(())
    }

    /// Closes the local copy and deletes its data.
    fn drop_local_copy(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        shard.stop_merges();
        if let Some(p) = &self.persistence {
            p.on_index_deleted(&shard.name, shard.uuid)?;
        }
        {
            let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
            if indices
                .get(&shard.name)
                .is_some_and(|held| held.uuid == shard.uuid)
            {
                indices.remove(&shard.name);
            }
        }
        self.index_analyzers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&shard.name);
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
        keep(self.follow_plugins(of(KIND_PLUGIN_STATE)));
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
            for id in &scripts.removed {
                map.remove(*id);
            }
            for (id, raw) in &scripts.upserts {
                map.insert(
                    (*id).to_owned(),
                    crate::durable_state::stored_script_from_json(id, raw)?,
                );
            }
        }
        if !pipelines.upserts.is_empty() || !pipelines.removed.is_empty() {
            let mut map = self
                .search_pipelines
                .write()
                .unwrap_or_else(|p| p.into_inner());
            for id in &pipelines.removed {
                map.remove(*id);
            }
            for (id, raw) in &pipelines.upserts {
                let def = quorix_search::SearchPipelineDefinition::parse(*id, raw.as_bytes())
                    .map_err(|err| corrupt("search pipeline", id, err))?;
                map.insert((*id).to_owned(), Arc::new(def));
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
        for id in &models.removed {
            map.remove(*id);
        }
        for (id, raw) in &models.upserts {
            map.insert((*id).to_owned(), knn_model_from_json(id, raw)?);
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
        }
        for (name, raw) in &sources.upserts {
            let own = self
                .follow
                .own
                .consume(&custom_key(KIND_DATASOURCE, name), Some(raw));
            if own {
                continue;
            }
            let value: Value =
                serde_json::from_str(raw).map_err(|_| QuorixError::StorageCorruption {
                    reason: format!("the replicated query datasource [{name}] is not valid JSON"),
                    caused_by: None,
                })?;
            let record = crate::sql_ppl_handler::parse_datasource_record(&value)?;
            store.upsert(record);
        }
        Ok(())
    }

    fn follow_plugins(&self, plugins: &Changes<'_>) -> QuorixResult<()> {
        for (name, raw) in &plugins.upserts {
            let own = self
                .follow
                .own
                .consume(&custom_key(KIND_PLUGIN_STATE, name), Some(raw));
            if !own {
                self.plugin_registry.restore_plugin_state(name, raw)?;
            }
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
        }
        for (name, raw) in &repositories.upserts {
            let own = self
                .follow
                .own
                .consume(&custom_key(KIND_SNAPSHOT_REPOSITORY, name), Some(raw));
            if !own {
                registry
                    .create_from_json(name, raw.as_bytes())
                    .map_err(|err| QuorixError::IllegalArgument {
                        reason: format!(
                            "snapshot repository [{name}] cannot be registered: {err:?}"
                        ),
                    })?;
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
