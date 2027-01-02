//! In-memory ML Commons state held by [`SingleNodeEngine`](crate::engine::SingleNodeEngine)
//! without pulling in the `/_plugins/_ml/*` HTTP handler.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use quorix_common::QuorixResult;
use serde_json::{Value, json};

/// Thread-safe in-memory ML Commons state backing all `/_plugins/_ml/*` HTTP routes.
#[derive(Debug, Default)]
pub struct MlHttpState {
    pub(crate) seq: AtomicU64,
    pub(crate) model_groups: RwLock<BTreeMap<String, Value>>,
    pub(crate) models: RwLock<BTreeMap<String, Value>>,
    pub(crate) chunks: RwLock<BTreeMap<String, BTreeMap<String, usize>>>,
    pub(crate) connectors: RwLock<BTreeMap<String, Value>>,
    pub(crate) controllers: RwLock<BTreeMap<String, Value>>,
    pub(crate) tasks: RwLock<BTreeMap<String, Value>>,
    pub(crate) agents: RwLock<BTreeMap<String, Value>>,
    pub(crate) memories: RwLock<BTreeMap<String, Value>>,
    pub(crate) messages: RwLock<BTreeMap<String, Value>>,
    pub(crate) traces: RwLock<BTreeMap<String, Vec<Value>>>,
    pub(crate) memory_containers: RwLock<BTreeMap<String, Value>>,
    pub(crate) agentic_memories: RwLock<BTreeMap<String, Value>>,
    /// Last serialized state known to be durable (rollback target and change detector).
    durable_last: std::sync::Mutex<Option<String>>,
    /// Set when `import_json` removed at least one legacy plaintext `credential` field.
    legacy_credential_stripped: AtomicBool,
}

macro_rules! ml_maps {
    ($mac:ident) => {
        $mac!(
            model_groups,
            models,
            chunks,
            connectors,
            controllers,
            tasks,
            agents,
            memories,
            messages,
            traces,
            memory_containers,
            agentic_memories
        )
    };
}

impl MlHttpState {
    /// Creates an empty [`MlHttpState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Serializes the complete ML state as JSON text for durable storage.
    pub(crate) fn export_json(&self) -> String {
        let mut root = serde_json::Map::new();
        root.insert("seq".to_owned(), json!(self.seq.load(Ordering::Relaxed)));
        macro_rules! dump {
            ($($field:ident),*) => {$(
                root.insert(
                    stringify!($field).to_owned(),
                    serde_json::to_value(&*self.$field.read().unwrap_or_else(|p| p.into_inner()))
                        .unwrap_or(Value::Null),
                );
            )*};
        }
        ml_maps!(dump);
        Value::Object(root).to_string()
    }

    /// Replaces the complete ML state from text produced by [`Self::export_json`]. Nothing is
    /// changed when the input is invalid.
    pub(crate) fn import_json(&self, raw: &str) -> Result<(), String> {
        let root: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        macro_rules! parse {
            ($($field:ident),*) => {(
                $(
                    serde_json::from_value(
                        root.get(stringify!($field)).cloned().unwrap_or(Value::Null),
                    )
                    .map_err(|e| format!("[{}]: {e}", stringify!($field)))?,
                )*
            )};
        }
        let (
            model_groups,
            models,
            chunks,
            connectors,
            controllers,
            tasks,
            agents,
            memories,
            messages,
            traces,
            memory_containers,
            agentic_memories,
        ) = ml_maps!(parse);
        let mut connectors: BTreeMap<String, Value> = connectors;
        // Strip any legacy plaintext `credential` fields from older data directories so they are
        // never kept in memory, returned over REST, or re-persisted.
        let stripped = strip_legacy_credentials_from_map(&mut connectors);
        if stripped {
            self.legacy_credential_stripped
                .store(true, Ordering::Release);
        }
        macro_rules! store {
            ($($field:ident),*) => {$(
                *self.$field.write().unwrap_or_else(|p| p.into_inner()) = $field;
            )*};
        }
        store!(
            model_groups,
            models,
            chunks,
            connectors,
            controllers,
            tasks,
            agents,
            memories,
            messages,
            traces,
            memory_containers,
            agentic_memories
        );
        self.seq.store(
            root.get("seq").and_then(Value::as_u64).unwrap_or(0),
            Ordering::Relaxed,
        );
        // Never keep raw legacy plaintext inside `durable_last`.
        let baseline = if stripped {
            self.export_json()
        } else {
            raw.to_owned()
        };
        *self.durable_last.lock().unwrap_or_else(|p| p.into_inner()) = Some(baseline);
        Ok(())
    }

    /// Consumes and returns whether the last `import_json` stripped a legacy plaintext credential.
    pub(crate) fn take_legacy_credential_stripped(&self) -> bool {
        self.legacy_credential_stripped
            .swap(false, Ordering::AcqRel)
    }

    /// Returns `true` if any stored connector or inline model connector contains
    /// envelope-encrypted credentials.
    #[must_use]
    pub fn has_encrypted_connectors(&self) -> bool {
        let standalone = self
            .connectors
            .read()
            .ok()
            .is_some_and(|g| g.values().any(|v| v.get("encrypted_credentials").is_some()));
        standalone
            || self.models.read().ok().is_some_and(|g| {
                g.values().any(|m| {
                    m.get("connector")
                        .and_then(|c| c.get("encrypted_credentials"))
                        .is_some()
                })
            })
    }

    /// Writes the state through `persist` when it changed since the last durable write; on
    /// failure reloads from `committed` (or the previous baseline when absent) and returns the
    /// error.
    pub(crate) fn persist_if_changed(
        &self,
        persist: impl FnOnce(String) -> QuorixResult<()>,
        committed: impl FnOnce() -> Option<String>,
    ) -> QuorixResult<()> {
        let current = self.export_json();
        let previous = self
            .durable_last
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let baseline = previous
            .clone()
            .unwrap_or_else(|| Self::new().export_json());
        if baseline == current {
            return Ok(());
        }
        if let Err(err) = persist(current.clone()) {
            let reload = committed().unwrap_or(baseline);
            if self.import_json(&reload).is_ok() {
                *self.durable_last.lock().unwrap_or_else(|p| p.into_inner()) = Some(reload);
            }
            return Err(err);
        }
        *self.durable_last.lock().unwrap_or_else(|p| p.into_inner()) = Some(current);
        Ok(())
    }

    /// Returns a cloned ML model record by `model_id`, if registered.
    #[must_use]
    pub fn get_model(&self, model_id: &str) -> Option<Value> {
        self.models
            .read()
            .ok()
            .and_then(|g| g.get(model_id).cloned())
    }

    /// Returns a cloned connector record (containing ciphertext envelopes only, never plaintext
    /// credentials) by `connector_id`.
    #[must_use]
    pub(crate) fn get_connector_raw(&self, connector_id: &str) -> Option<Value> {
        self.connectors
            .read()
            .ok()
            .and_then(|g| g.get(connector_id).cloned())
    }

    pub(crate) fn next_id(&self, prefix: &str) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{prefix}-{n:06}")
    }
}

fn strip_legacy_credentials_from_map(connectors: &mut BTreeMap<String, Value>) -> bool {
    let mut stripped = false;
    for conn in connectors.values_mut() {
        if let Some(obj) = conn.as_object_mut()
            && obj.remove("credential").is_some()
        {
            stripped = true;
            if !obj.contains_key("encrypted_credentials") {
                obj.insert("legacy_credential_dropped".to_owned(), json!(true));
            }
        }
    }
    stripped
}

/// Strips legacy plaintext `credential` fields from a serialized `ml_state` JSON document.
/// Returns `Some(sanitized)` only when at least one connector contained a `credential` field.
#[must_use]
pub fn strip_legacy_ml_credentials_json(raw: &str) -> Option<String> {
    let mut root: Value = serde_json::from_str(raw).ok()?;
    let conns = root.get_mut("connectors")?.as_object_mut()?;
    let mut stripped = false;
    for conn in conns.values_mut() {
        if let Some(obj) = conn.as_object_mut()
            && obj.remove("credential").is_some()
        {
            stripped = true;
            if !obj.contains_key("encrypted_credentials") {
                obj.insert("legacy_credential_dropped".to_owned(), json!(true));
            }
        }
    }
    stripped.then(|| root.to_string())
}
