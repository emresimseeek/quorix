//! Durable configuration state shared by REST-managed subsystems.
//!
//! Stored scripts, search pipelines, persistent cluster settings, security configuration and
//! plugin state are written through the same metadata store as templates and ingest pipelines
//! (`ClusterStateDelta::PutCustom` / `DeleteCustom`), so they survive restarts and, with a
//! replicated metadata store, are replicated as well. Writes complete before the REST handler
//! acknowledges; a failed write leaves the in-memory state untouched.

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{ClusterStateDelta, QuorixError, QuorixResult};
use quorix_search::quorix_painless::ScriptContext;
use serde_json::{Map, Value, json};

use crate::engine::{EngineMetadataStore, SingleNodeEngine};
use crate::scripts_handler::StoredScriptRecord;

/// Custom-state kind for stored scripts.
pub(crate) const KIND_STORED_SCRIPT: &str = "stored_script";
/// Custom-state kind for search pipelines (value is the canonical definition JSON).
pub(crate) const KIND_SEARCH_PIPELINE: &str = "search_pipeline";
/// Custom-state kind for persistent cluster settings.
pub const KIND_CLUSTER_SETTINGS: &str = "cluster_settings";
/// Identifier of the persistent settings document within [`KIND_CLUSTER_SETTINGS`].
pub(crate) const CLUSTER_SETTINGS_PERSISTENT_ID: &str = "persistent";
/// Identifier of the transient settings document within [`KIND_CLUSTER_SETTINGS`].
pub const CLUSTER_SETTINGS_TRANSIENT_ID: &str = "transient";
/// Custom-state kind for the settings of SQL and PPL.
pub(crate) const KIND_SQL_SETTINGS: &str = "sql_settings";
/// Identifier of the one settings document within [`KIND_SQL_SETTINGS`].
pub(crate) const SQL_SETTINGS_ID: &str = "settings";
/// Custom-state kind for query datasources (value is the record with its credentials).
pub(crate) const KIND_DATASOURCE: &str = "query_datasource";
/// Custom-state kind for the voting configuration exclusions (one document).
pub(crate) const KIND_VOTING_EXCLUSIONS: &str = "voting_exclusions";
/// Custom-state kind for k-NN model records.
pub(crate) const KIND_KNN_MODEL: &str = "knn_model";
/// Custom-state kind for security configuration (one document per resource kind).
pub(crate) const KIND_SECURITY: &str = "security";
/// Identifier of the epoch-only security document.
const SECURITY_EPOCH_ID: &str = "_epoch";
/// Custom-state kind for snapshot repositories (value is the original registration body).
pub(crate) const KIND_SNAPSHOT_REPOSITORY: &str = "snapshot_repository";
/// Custom-state kind for ML Commons state (single document).
pub(crate) const KIND_ML_STATE: &str = "ml_state";
/// Custom-state kind for plugin state (one document per plugin).
pub(crate) const KIND_PLUGIN_STATE: &str = "plugin_state";

fn corrupt(what: &str, id: &str, detail: impl std::fmt::Display) -> QuorixError {
    QuorixError::StorageCorruption {
        reason: format!("persisted {what} [{id}] in the metadata WAL is corrupt: {detail}"),
        caused_by: None,
    }
}

/// Serializes a stored script for durable storage.
pub(crate) fn stored_script_to_json(record: &StoredScriptRecord) -> String {
    json!({
        "id": record.id,
        "lang": record.lang,
        "source": record.source,
        "context": record.context.map(ScriptContext::as_str),
        "options": record.options,
    })
    .to_string()
}

pub(crate) fn stored_script_from_json(id: &str, raw: &str) -> QuorixResult<StoredScriptRecord> {
    let v: Value = serde_json::from_str(raw).map_err(|e| corrupt("stored script", id, e))?;
    let field = |name: &str| {
        v.get(name)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| corrupt("stored script", id, format!("missing [{name}]")))
    };
    let context = match v.get("context").and_then(Value::as_str) {
        Some(name) => Some(
            ScriptContext::from_name(name)
                .ok_or_else(|| corrupt("stored script", id, format!("unknown context [{name}]")))?,
        ),
        None => None,
    };
    Ok(StoredScriptRecord {
        id: field("id")?,
        lang: field("lang")?,
        source: field("source")?,
        context,
        options: v
            .get("options")
            .and_then(Value::as_object)
            .map(|options| {
                options
                    .iter()
                    .filter_map(|(key, value)| Some((key.clone(), value.as_str()?.to_owned())))
                    .collect()
            })
            .unwrap_or_default(),
    })
}

/// Serializes the persistent cluster settings map.
pub(crate) fn cluster_settings_to_json(settings: &BTreeMap<String, String>) -> String {
    serde_json::to_string(settings).unwrap_or_else(|_| "{}".to_owned())
}

impl SingleNodeEngine {
    /// Commits one opaque configuration document; the state follower then installs it, as it
    /// does for a document that another node wrote.
    pub(crate) fn persist_custom(&self, kind: &str, id: &str, value: String) -> QuorixResult<()> {
        self.store.apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: kind.to_owned(),
            id: id.to_owned(),
            value,
        })?;
        self.apply_cluster_state()
    }

    /// Commits the removal of one opaque configuration document.
    pub(crate) fn remove_custom(&self, kind: &str, id: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteCustom {
                kind: kind.to_owned(),
                id: id.to_owned(),
            })?;
        self.apply_cluster_state()
    }

    /// Like [`Self::persist_custom`] for a document whose content this node already holds in
    /// memory: the follower does not install it a second time.
    pub(crate) fn persist_own_custom(
        &self,
        kind: &str,
        id: &str,
        value: String,
    ) -> QuorixResult<()> {
        let key = crate::state_follow::custom_key(kind, id);
        self.follow.own.note(&key, Some(&value));
        let result = self.store.apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: kind.to_owned(),
            id: id.to_owned(),
            value,
        });
        if let Err(err) = result {
            self.follow.own.forget(&key);
            return Err(err);
        }
        // The writer holds the new content already; a part of the state that cannot be followed
        // now is tried again, and reported, by the next call.
        let _ = self.apply_cluster_state();
        self.follow.own.forget(&key);
        Ok(())
    }

    /// Like [`Self::remove_custom`] for a document that this node already dropped from memory.
    pub(crate) fn remove_own_custom(&self, kind: &str, id: &str) -> QuorixResult<()> {
        let key = crate::state_follow::custom_key(kind, id);
        self.follow.own.note(&key, None);
        let result = self
            .store
            .apply_delta_sync(ClusterStateDelta::DeleteCustom {
                kind: kind.to_owned(),
                id: id.to_owned(),
            });
        if let Err(err) = result {
            self.follow.own.forget(&key);
            return Err(err);
        }
        // The writer holds the new content already; a part of the state that cannot be followed
        // now is tried again, and reported, by the next call.
        let _ = self.apply_cluster_state();
        self.follow.own.forget(&key);
        Ok(())
    }

    /// Loads every durable document into memory and installs the write-through hooks.
    ///
    /// Runs while the engine is constructed, before any listener exists; any malformed document
    /// aborts startup instead of silently starting with empty (and, for security, open) state.
    pub(crate) fn load_durable_state(&self) -> QuorixResult<()> {
        let state = self.store.current_state();
        self.install_scripts_and_pipelines(&state, None)?;
        let (persistent, transient) = crate::state_follow::settings_in_state(&state)?;
        self.install_cluster_settings(persistent, transient);
        self.install_knn_models(&state, None)?;
        if let Some(raw) = state.custom_value(KIND_ML_STATE, "all") {
            self.ml_state
                .import_json(raw)
                .map_err(|e| corrupt("ML state", "all", e))?;
            if self.ml_state.take_legacy_credential_stripped() {
                self.store.scrub_custom_records(
                    KIND_ML_STATE,
                    "all",
                    &mut crate::ml_handler::strip_legacy_ml_credentials_json,
                )?;
            }
        }
        let state = self.store.current_state();
        self.load_security_state(&state)?;
        self.load_plugin_state(&state)?;
        self.follow_datasources_of(&state)?;
        self.follow.seed_custom(state);
        Ok(())
    }

    /// Removes the transient cluster settings from the stored state. A node that runs alone
    /// forgets them when it restarts; a cluster does so when it starts from nothing.
    pub fn discard_transient_cluster_settings(&self) -> QuorixResult<()> {
        self.remove_custom(KIND_CLUSTER_SETTINGS, CLUSTER_SETTINGS_TRANSIENT_ID)
    }

    /// Creates the initial administrator (see
    /// [`quorix_security::SecurityConfigStore::bootstrap_initial_admin`]) unless the durable
    /// metadata already holds an internal user. Returns `true` when a user was created.
    pub fn bootstrap_initial_admin(&self, password: &str) -> QuorixResult<bool> {
        // Consult the replicated state too: another node may already have created users that
        // this node's in-memory copy has not seen yet.
        let state = self.store.current_state();
        if let Some(raw) = state.custom_value(KIND_SECURITY, "internalusers") {
            let envelope: Value = serde_json::from_str(raw)
                .map_err(|e| corrupt("security config", "internalusers", e))?;
            let has_users = envelope
                .get("value")
                .and_then(Value::as_object)
                .is_some_and(|users| !users.is_empty());
            if has_users {
                return Ok(false);
            }
        }
        self.security_config_store
            .bootstrap_initial_admin(password)
            .map_err(|err| err.to_quorix_error())
    }

    /// Returns `true` when no internal user exists yet.
    #[must_use]
    pub fn has_no_internal_users(&self) -> bool {
        self.security_config_store.has_no_internal_users()
    }

    /// Re-registers every durable snapshot repository.
    ///
    /// Call after the allowed `path.repo` locations have been configured, because file-system
    /// repositories are validated against them. A repository that can no longer be registered
    /// is kept raw with a warning and fails only when used.
    pub fn restore_snapshot_repositories(&self) -> QuorixResult<()> {
        let state = self.store.current_state();
        for (name, raw) in state.custom_entries(KIND_SNAPSHOT_REPOSITORY) {
            match self
                .snapshot_engine
                .repositories()
                .create_from_json(name, raw.as_bytes())
            {
                Ok(_) => {
                    self.unreadable_snapshot_repos
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(name);
                }
                Err(e) => {
                    let msg = format!("{e:?}");
                    eprintln!(
                        "quorix: warning: snapshot repository [{name}] cannot be registered by this version and was kept raw: {msg}"
                    );
                    self.unreadable_snapshot_repos
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(name.to_owned(), (raw.to_owned(), msg));
                }
            }
        }
        Ok(())
    }

    /// Durably stores the ML Commons state when it changed since the last write.
    pub(crate) fn persist_ml_state(&self) -> QuorixResult<()> {
        self.ml_state
            .persist_if_changed(|json| self.persist_own_custom(KIND_ML_STATE, "all", json))
    }

    fn load_security_state(&self, state: &quorix_common::ClusterState) -> QuorixResult<()> {
        let mut resources = BTreeMap::new();
        let mut epoch = state.security_epoch;
        for (id, raw) in state.custom_entries(KIND_SECURITY) {
            let envelope: Value =
                serde_json::from_str(raw).map_err(|e| corrupt("security config", id, e))?;
            let doc_epoch = envelope
                .get("epoch")
                .and_then(Value::as_u64)
                .ok_or_else(|| corrupt("security config", id, "missing epoch"))?;
            epoch = epoch.max(doc_epoch);
            if id == SECURITY_EPOCH_ID {
                continue;
            }
            let value = envelope
                .get("value")
                .cloned()
                .ok_or_else(|| corrupt("security config", id, "missing value"))?;
            resources.insert(id.to_owned(), value);
        }
        self.security_config_store
            .restore_state(resources, epoch)
            .map_err(|e| QuorixError::StorageCorruption {
                reason: format!("persisted security config is invalid: {e}"),
                caused_by: None,
            })?;
        let store: Arc<EngineMetadataStore> = Arc::clone(&self.store);
        let own = Arc::clone(&self.follow.own);
        self.security_config_store
            .set_state_persister(Some(Arc::new(move |epoch, change| {
                let (id, value) = match change {
                    Some((kind, value)) => (kind.to_owned(), value.clone()),
                    None => (SECURITY_EPOCH_ID.to_owned(), Value::Null),
                };
                let mut doc = Map::new();
                doc.insert("epoch".to_owned(), Value::from(epoch));
                doc.insert("value".to_owned(), value);
                let value = Value::Object(doc).to_string();
                let key = crate::state_follow::custom_key(KIND_SECURITY, &id);
                own.note(&key, Some(&value));
                store
                    .apply_delta_sync(ClusterStateDelta::PutCustom {
                        kind: KIND_SECURITY.to_owned(),
                        id,
                        value,
                    })
                    .map(|_| ())
                    .inspect_err(|_| own.forget(&key))
            })));
        Ok(())
    }

    fn load_plugin_state(&self, state: &quorix_common::ClusterState) -> QuorixResult<()> {
        for (name, raw) in state.custom_entries(KIND_PLUGIN_STATE) {
            self.plugin_registry.restore_plugin_state(name, raw)?;
        }
        self.plugin_registry
            .set_state_sink(Arc::new(PluginStateWriter {
                store: Arc::clone(&self.store),
                own: Arc::clone(&self.follow.own),
            }));
        Ok(())
    }
}

struct PluginStateWriter {
    store: Arc<EngineMetadataStore>,
    own: Arc<crate::state_follow::OwnWrites>,
}

impl quorix_plugins::PluginStateSink for PluginStateWriter {
    fn persist(&self, plugin: &str, state: &str) -> QuorixResult<()> {
        let key = crate::state_follow::custom_key(KIND_PLUGIN_STATE, plugin);
        self.own.note(&key, Some(state));
        self.store
            .apply_delta_sync(ClusterStateDelta::PutCustom {
                kind: KIND_PLUGIN_STATE.to_owned(),
                id: plugin.to_owned(),
                value: state.to_owned(),
            })
            .map(|_| ())
            .inspect_err(|_| self.own.forget(&key))
    }
}
