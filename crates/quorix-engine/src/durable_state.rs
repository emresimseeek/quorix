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
use serde_json::{Value, json};

use crate::engine::{EngineMetadataStore, SingleNodeEngine};
use crate::engine_state::StoredScriptRecord;

pub fn parse_datasource_record(
    body: &Value,
) -> QuorixResult<quorix_plugins::quorix_sql_ppl::DatasourceRecord> {
    let name = body
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "Missing required datasource field 'name'".to_owned(),
        })?
        .to_owned();
    let connector = body
        .get("connector")
        .and_then(Value::as_str)
        .unwrap_or("OPENSEARCH")
        .to_owned();
    let description = body
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let allowed_roles = body
        .get("allowedRoles")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let properties = body.get("properties").cloned().unwrap_or_else(|| json!({}));
    let status = body
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("ACTIVE")
        .to_owned();
    Ok(quorix_plugins::quorix_sql_ppl::DatasourceRecord {
        name,
        connector,
        description,
        allowed_roles,
        properties,
        status,
    })
}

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
pub const KIND_SQL_SETTINGS: &str = "sql_settings";
/// Identifier of the one settings document within [`KIND_SQL_SETTINGS`].
pub const SQL_SETTINGS_ID: &str = "settings";
/// Custom-state kind for query datasources (value is the record with its credentials).
pub const KIND_DATASOURCE: &str = "query_datasource";
/// Custom-state kind for the voting configuration exclusions (one document).
pub const KIND_VOTING_EXCLUSIONS: &str = "voting_exclusions";
/// Custom-state kind for k-NN model records.
pub(crate) const KIND_KNN_MODEL: &str = "knn_model";
/// Custom-state kind for security configuration (one document per resource kind).
pub const KIND_SECURITY: &str = "security";
/// Identifier of the epoch-only security document.
const SECURITY_EPOCH_ID: &str = "_epoch";
/// Custom-state kind for snapshot repositories (value is the original registration body).
pub const KIND_SNAPSHOT_REPOSITORY: &str = "snapshot_repository";
/// Custom-state kind for ML Commons state (single document).
pub const KIND_ML_STATE: &str = "ml_state";
/// Custom-state kind for plugin state (one document per plugin).
pub const KIND_PLUGIN_STATE: &str = "plugin_state";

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

pub(crate) fn parse_security_entries<'a>(
    entries: impl IntoIterator<Item = (&'a str, &'a str)>,
    state_version: u64,
    state_epoch: u64,
) -> QuorixResult<quorix_security::CommittedSecurityState> {
    let mut parsed = Vec::new();
    for (id, raw) in entries {
        let envelope: Value =
            serde_json::from_str(raw).map_err(|e| corrupt("security config", id, e))?;
        let doc_epoch = envelope
            .get("epoch")
            .and_then(Value::as_u64)
            .ok_or_else(|| corrupt("security config", id, "missing epoch"))?;
        let value = if id == SECURITY_EPOCH_ID {
            None
        } else {
            Some(
                envelope
                    .get("value")
                    .cloned()
                    .ok_or_else(|| corrupt("security config", id, "missing value"))?,
            )
        };
        parsed.push(quorix_security::CommittedSecurityEntry {
            id: id.to_owned(),
            raw: raw.to_owned(),
            doc_epoch,
            value,
        });
    }
    Ok(quorix_security::CommittedSecurityState {
        state_version,
        state_epoch,
        entries: parsed,
        removed: Vec::new(),
    })
}

struct EngineSecuritySink {
    store: Arc<EngineMetadataStore>,
}

impl quorix_security::SecurityStateSink for EngineSecuritySink {
    fn persist_entry(
        &self,
        id: &str,
        raw: &str,
        epoch: u64,
        change: Option<(&str, &Value)>,
    ) -> QuorixResult<Option<u64>> {
        self.persist_entry_with_leader(id, raw, epoch, change, None)
    }

    fn persist_entry_with_leader(
        &self,
        id: &str,
        raw: &str,
        _epoch: u64,
        _change: Option<(&str, &Value)>,
        expected_leader: Option<quorix_common::LeaderStamp>,
    ) -> QuorixResult<Option<u64>> {
        self.store
            .apply_delta_sync_local_leader_with_stamp(
                ClusterStateDelta::PutCustom {
                    kind: KIND_SECURITY.to_owned(),
                    id: id.to_owned(),
                    value: raw.to_owned(),
                },
                expected_leader,
            )
            .map(|outcome| Some(outcome.state_version))
            .map_err(crate::state_follow::normalize_unknown_commit_error)
    }

    fn wait_caught_up(&self) -> QuorixResult<()> {
        self.store.wait_caught_up()
    }

    fn wait_caught_up_stamp(&self) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        self.store
            .wait_caught_up_stamp()
            .map_err(crate::state_follow::normalize_unknown_commit_error)
    }

    fn leader_fence(&self) -> QuorixResult<()> {
        self.store
            .leader_fence()
            .map_err(crate::state_follow::normalize_unknown_commit_error)
    }

    fn committed_batch(&self) -> QuorixResult<Option<quorix_security::CommittedSecurityState>> {
        let state = self.store.current_state();
        let entries = state.custom_entries(KIND_SECURITY);
        if entries.is_empty() && state.security_epoch == 0 && state.state_version == 0 {
            return Ok(None);
        }
        let mut batch = parse_security_entries(entries, state.state_version, state.security_epoch)?;
        let present: std::collections::BTreeSet<&str> = batch
            .entries
            .iter()
            .map(|entry| quorix_security::canonical_resource_kind(&entry.id))
            .collect();
        for &kind in quorix_security::SECURITY_CONFIG_RESOURCE_KINDS
            .iter()
            .chain(std::iter::once(&"tenancy"))
        {
            let canonical = quorix_security::canonical_resource_kind(kind);
            if !present.contains(canonical) && !batch.removed.iter().any(|r| r == canonical) {
                batch.removed.push(canonical.to_owned());
            }
        }
        Ok(Some(batch))
    }
}

impl SingleNodeEngine {
    /// Commits one opaque configuration document; the state follower then installs it, as it
    /// does for a document that another node wrote.
    pub fn persist_custom(&self, kind: &str, id: &str, value: String) -> QuorixResult<()> {
        self.store.apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: kind.to_owned(),
            id: id.to_owned(),
            value,
        })?;
        self.apply_cluster_state()
    }

    /// Commits the removal of one opaque configuration document.
    pub fn remove_custom(&self, kind: &str, id: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteCustom {
                kind: kind.to_owned(),
                id: id.to_owned(),
            })?;
        self.apply_cluster_state()
    }

    /// Ensures this leader is fenced (if a prior commit outcome was unknown), caught up with
    /// prior terms, and that in-memory state matches the committed document for `(kind, id)`.
    /// Returns the committed leader stamp observed when synchronized.
    pub fn prepare_custom_key_and_follow(
        &self,
        gate: &crate::state_follow::KeyGateGuard,
        kind: &str,
        id: &str,
        reload: impl FnOnce(Option<&str>) -> QuorixResult<()>,
    ) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        let mut force_reload = false;
        if gate.needs_fence() {
            self.store
                .leader_fence()
                .map_err(crate::state_follow::normalize_unknown_commit_error)?;
            gate.set_needs_fence(false);
            force_reload = true;
        }
        let stamp = self
            .store
            .wait_caught_up_stamp()
            .map_err(crate::state_follow::normalize_unknown_commit_error)?;
        let state = self.store.current_state();
        let raw = state.custom_value(kind, id);
        let key = crate::state_follow::custom_key(kind, id);
        if force_reload
            || !self
                .follow
                .custom_gates
                .skip_or_advance(&key, state.state_version, raw)
        {
            reload(raw)?;
            if force_reload {
                self.follow
                    .custom_gates
                    .force_record_at(&key, state.state_version, raw);
            } else {
                self.follow
                    .custom_gates
                    .record_at(&key, state.state_version, raw);
            }
        }
        Ok(stamp)
    }

    /// Commits `new_value` (`None` deletes) locally on the leader while holding `gate`. On an
    /// unknown outcome, arms `needs_fence`; on any error, reloads memory from the committed state.
    pub fn commit_custom_under_gate(
        &self,
        gate: &crate::state_follow::KeyGateGuard,
        kind: &str,
        id: &str,
        new_value: Option<String>,
        expected_leader: Option<quorix_common::LeaderStamp>,
        reload: impl FnOnce(Option<&str>) -> QuorixResult<()>,
    ) -> QuorixResult<()> {
        let key = crate::state_follow::custom_key(kind, id);
        let delta = match new_value.clone() {
            Some(value) => ClusterStateDelta::PutCustom {
                kind: kind.to_owned(),
                id: id.to_owned(),
                value,
            },
            None => ClusterStateDelta::DeleteCustom {
                kind: kind.to_owned(),
                id: id.to_owned(),
            },
        };
        match self
            .store
            .apply_delta_sync_local_leader_with_stamp(delta, expected_leader)
        {
            Ok(outcome) => {
                self.follow.custom_gates.record_at(
                    &key,
                    outcome.state_version,
                    new_value.as_deref(),
                );
                Ok(())
            }
            Err(err) => {
                if crate::state_follow::is_unknown_commit_error(&err) {
                    gate.set_needs_fence(true);
                }
                let committed = self.store.current_state();
                let raw = committed.custom_value(kind, id);
                match reload(raw) {
                    Ok(()) => {
                        self.follow
                            .custom_gates
                            .record_at(&key, committed.state_version, raw);
                    }
                    Err(reload_err) => {
                        eprintln!(
                            "quorix: warning: failed to reload [{key}] after commit error (version not advanced): {reload_err}"
                        );
                    }
                }
                Err(crate::state_follow::normalize_unknown_commit_error(err))
            }
        }
    }

    /// Executes a serialized custom-state mutation on the leader under the key's gate.
    pub fn run_custom_write_sync<T>(
        &self,
        kind: &str,
        id: &str,
        apply_mem: impl FnOnce() -> QuorixResult<(T, Option<String>)>,
        reload: impl Fn(Option<&str>) -> QuorixResult<()>,
    ) -> QuorixResult<T> {
        let key = crate::state_follow::custom_key(kind, id);
        let gate = self.follow.custom_gates.acquire_blocking(&key);
        let stamp = self.prepare_custom_key_and_follow(&gate, kind, id, &reload)?;
        let (out, new_value) = apply_mem()?;
        self.commit_custom_under_gate(&gate, kind, id, new_value, stamp, &reload)?;
        Ok(out)
    }

    /// Prepares a new value without mutating live memory, commits it under the key's gate, and
    /// applies the committed value under the same gate only after the commit succeeds.
    pub fn run_custom_write_prepare_sync<T>(
        &self,
        kind: &str,
        id: &str,
        prepare: impl FnOnce() -> QuorixResult<(T, Option<String>)>,
        apply_committed: impl FnOnce(&T),
        reload: impl Fn(Option<&str>) -> QuorixResult<()>,
    ) -> QuorixResult<T> {
        let key = crate::state_follow::custom_key(kind, id);
        let gate = self.follow.custom_gates.acquire_blocking(&key);
        let stamp = self.prepare_custom_key_and_follow(&gate, kind, id, &reload)?;
        let (out, new_value) = prepare()?;
        self.commit_custom_under_gate(&gate, kind, id, new_value, stamp, &reload)?;
        apply_committed(&out);
        Ok(out)
    }

    /// Executes a mutating ML Commons handler under the `ml_state/all` gate, syncing committed
    /// state before running and persisting any change before releasing the gate.
    pub fn run_ml_write<T>(&self, run: impl FnOnce() -> QuorixResult<T>) -> QuorixResult<T> {
        let key = crate::state_follow::custom_key(KIND_ML_STATE, "all");
        let gate = self.follow.custom_gates.acquire_blocking(&key);
        let stamp = self.prepare_custom_key_and_follow(&gate, KIND_ML_STATE, "all", |raw| {
            self.apply_ml_raw(raw);
            Ok(())
        })?;
        let out = run()?;
        self.ml_state.persist_if_changed(
            |json| {
                self.commit_custom_under_gate(
                    &gate,
                    KIND_ML_STATE,
                    "all",
                    Some(json),
                    stamp,
                    |raw| {
                        self.apply_ml_raw(raw);
                        Ok(())
                    },
                )
            },
            || {
                self.store
                    .current_state()
                    .custom_value(KIND_ML_STATE, "all")
                    .map(str::to_owned)
            },
        )?;
        Ok(out)
    }

    /// Strips legacy plaintext ML credentials from committed state under the `ml_state/all` gate.
    pub fn scrub_legacy_ml_credentials(&self) -> QuorixResult<bool> {
        let key = crate::state_follow::custom_key(KIND_ML_STATE, "all");
        let gate = self.follow.custom_gates.acquire_blocking(&key);
        let stamp = self.prepare_custom_key_and_follow(&gate, KIND_ML_STATE, "all", |raw| {
            self.apply_ml_raw(raw);
            Ok(())
        })?;
        let sanitized = self
            .store
            .current_state()
            .custom_value(KIND_ML_STATE, "all")
            .and_then(crate::ml_state::strip_legacy_ml_credentials_json);
        let Some(sanitized) = sanitized else {
            return Ok(false);
        };
        let _ = self.ml_state.import_json(&sanitized);
        self.commit_custom_under_gate(
            &gate,
            KIND_ML_STATE,
            "all",
            Some(sanitized),
            stamp,
            |raw| {
                self.apply_ml_raw(raw);
                Ok(())
            },
        )?;
        Ok(true)
    }

    pub(crate) fn apply_ml_raw(&self, raw: Option<&str>) {
        let target = raw
            .map(str::to_owned)
            .unwrap_or_else(|| crate::ml_state::MlHttpState::new().export_json());
        let _ = self.ml_state.import_json(&target);
    }

    pub fn apply_sql_settings_raw(&self, raw: Option<&str>) -> QuorixResult<()> {
        let mut next = quorix_plugins::quorix_sql_ppl::SqlPplSettings::default();
        if let Some(raw) = raw {
            let val: Value = serde_json::from_str(raw)
                .map_err(|err| corrupt("sql settings", SQL_SETTINGS_ID, err))?;
            next.apply_json(&val);
        }
        self.sql_ppl_service.replace_settings(next);
        Ok(())
    }

    pub fn apply_datasource_raw(&self, name: &str, raw: Option<&str>) {
        let store = &self.sql_ppl_service.datasources;
        let Some(raw) = raw else {
            store.delete(name);
            self.unreadable_datasources
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .remove(name);
            return;
        };
        let parsed = serde_json::from_str::<Value>(raw)
            .map_err(|err| err.to_string())
            .and_then(|value| parse_datasource_record(&value).map_err(|err| err.to_string()));
        match parsed {
            Ok(record) => {
                self.unreadable_datasources
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(name);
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
                    .insert(name.to_owned(), (raw.to_owned(), msg));
            }
        }
    }

    pub fn apply_snapshot_repo_raw(&self, name: &str, raw: Option<&str>) {
        let registry = self.snapshot_engine.repositories();
        let Some(raw) = raw else {
            let _ = registry.delete(name);
            self.unreadable_snapshot_repos
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .remove(name);
            return;
        };
        match registry.create_from_json(name, raw.as_bytes()) {
            Ok(_) => {
                self.unreadable_snapshot_repos
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(name);
            }
            Err(err) => {
                let msg = format!("{err:?}");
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

    /// Like [`Self::persist_custom`] for a document written under the key's gate.
    #[cfg(any(test, feature = "test-support"))]
    pub fn persist_own_custom(&self, kind: &str, id: &str, value: String) -> QuorixResult<()> {
        let key = crate::state_follow::custom_key(kind, id);
        let gate = self.follow.custom_gates.acquire_blocking(&key);
        self.commit_custom_under_gate(&gate, kind, id, Some(value), None, |_| Ok(()))
    }

    /// Like [`Self::remove_custom`] for a document removed under the key's gate.
    #[cfg(any(test, feature = "test-support"))]
    pub fn remove_own_custom(&self, kind: &str, id: &str) -> QuorixResult<()> {
        let key = crate::state_follow::custom_key(kind, id);
        let gate = self.follow.custom_gates.acquire_blocking(&key);
        self.commit_custom_under_gate(&gate, kind, id, None, None, |_| Ok(()))
    }

    /// Loads every durable document into memory and installs the write-through hooks.
    ///
    /// Runs while the engine is constructed, before any listener exists; any malformed document
    /// aborts startup instead of silently starting with empty (and, for security, open) state.
    pub(crate) fn load_durable_state(&self) -> QuorixResult<()> {
        let state = self.store.current_state();
        self.install_scripts_and_pipelines(&state, None)?;
        let (persistent, transient) =
            crate::state_follow::settings_in_state(&state, |m| self.archive_cluster_settings(m))?;
        self.install_cluster_settings(persistent, transient);
        self.install_knn_models(&state, None)?;
        if let Some(raw) = state.custom_value(KIND_ML_STATE, "all") {
            let key = crate::state_follow::custom_key(KIND_ML_STATE, "all");
            self.follow
                .custom_gates
                .record_at(&key, state.state_version, Some(raw));
            self.ml_state
                .import_json(raw)
                .map_err(|e| corrupt("ML state", "all", e))?;
            if self.ml_state.take_legacy_credential_stripped() {
                self.store.scrub_custom_records(
                    KIND_ML_STATE,
                    "all",
                    &mut crate::ml_state::strip_legacy_ml_credentials_json,
                )?;
            }
        }
        let state = self.store.current_state();
        self.load_security_state(&state)?;
        self.load_plugin_state(&state)?;
        if let Some(raw) = state.custom_value(KIND_SQL_SETTINGS, SQL_SETTINGS_ID) {
            let key = crate::state_follow::custom_key(KIND_SQL_SETTINGS, SQL_SETTINGS_ID);
            self.apply_sql_settings_raw(Some(raw))?;
            self.follow
                .custom_gates
                .record_at(&key, state.state_version, Some(raw));
        }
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
            let key = crate::state_follow::custom_key(KIND_SNAPSHOT_REPOSITORY, name);
            self.follow
                .custom_gates
                .record_at(&key, state.state_version, Some(raw));
            self.apply_snapshot_repo_raw(name, Some(raw));
        }
        Ok(())
    }

    fn load_security_state(&self, state: &quorix_common::ClusterState) -> QuorixResult<()> {
        let batch = parse_security_entries(
            state.custom_entries(KIND_SECURITY),
            state.state_version,
            state.security_epoch,
        )?;
        self.security_config_store
            .apply_committed_batch(batch)
            .map_err(|e| QuorixError::StorageCorruption {
                reason: format!("persisted security config is invalid: {e}"),
                caused_by: None,
            })?;
        self.security_config_store
            .set_state_sink(Some(Arc::new(EngineSecuritySink {
                store: Arc::clone(&self.store),
            })));
        Ok(())
    }

    fn load_plugin_state(&self, state: &quorix_common::ClusterState) -> QuorixResult<()> {
        for (name, raw) in state.custom_entries(KIND_PLUGIN_STATE) {
            self.plugin_registry
                .restore_plugin_state_at(name, raw, Some(state.state_version))?;
        }
        self.plugin_registry
            .set_state_sink(Arc::new(PluginStateWriter {
                store: Arc::clone(&self.store),
            }));
        Ok(())
    }
}

struct PluginStateWriter {
    store: Arc<EngineMetadataStore>,
}

impl quorix_plugins::PluginStateSink for PluginStateWriter {
    fn persist(&self, plugin: &str, state: &str) -> QuorixResult<()> {
        self.persist_versioned(plugin, state).map(|_| ())
    }

    fn persist_versioned(&self, plugin: &str, state: &str) -> QuorixResult<Option<u64>> {
        self.persist_versioned_with_leader(plugin, state, None)
    }

    fn persist_versioned_with_leader(
        &self,
        plugin: &str,
        state: &str,
        expected_leader: Option<quorix_common::LeaderStamp>,
    ) -> QuorixResult<Option<u64>> {
        self.persist_versioned_with_leader_until(plugin, state, expected_leader, None)
    }

    fn persist_versioned_with_leader_until(
        &self,
        plugin: &str,
        state: &str,
        expected_leader: Option<quorix_common::LeaderStamp>,
        deadline: Option<std::time::Instant>,
    ) -> QuorixResult<Option<u64>> {
        self.store
            .apply_delta_sync_local_leader_with_stamp_until(
                ClusterStateDelta::PutCustom {
                    kind: KIND_PLUGIN_STATE.to_owned(),
                    id: plugin.to_owned(),
                    value: state.to_owned(),
                },
                expected_leader,
                deadline,
            )
            .map(|outcome| Some(outcome.state_version))
    }

    fn wait_caught_up(&self) -> QuorixResult<()> {
        self.store.wait_caught_up()
    }

    fn wait_caught_up_stamp(&self) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        self.store.wait_caught_up_stamp()
    }

    fn wait_caught_up_stamp_until(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> QuorixResult<Option<quorix_common::LeaderStamp>> {
        self.store.wait_caught_up_stamp_until(deadline)
    }

    fn leader_fence(&self) -> QuorixResult<()> {
        self.store.leader_fence()
    }

    fn leader_fence_until(&self, deadline: Option<std::time::Instant>) -> QuorixResult<()> {
        self.store.leader_fence_until(deadline)
    }

    fn committed_snapshot(&self, plugin: &str) -> Option<(u64, Option<String>)> {
        let cur = self.store.current_state();
        Some((
            cur.state_version,
            cur.custom_value(KIND_PLUGIN_STATE, plugin)
                .map(str::to_owned),
        ))
    }
}
