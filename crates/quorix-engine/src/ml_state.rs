//! In-memory ML Commons state held by [`SingleNodeEngine`](crate::engine::SingleNodeEngine)
//! without pulling in the `/_plugins/_ml/*` HTTP handler.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use serde_json::{Value, json};

/// Thread-safe in-memory ML Commons state backing all `/_plugins/_ml/*` HTTP routes.
#[derive(Debug, Default)]
pub struct MlHttpState {
    pub(crate) seq: AtomicU64,
    pub model_groups: RwLock<BTreeMap<String, Value>>,
    pub models: RwLock<BTreeMap<String, Value>>,
    pub chunks: RwLock<BTreeMap<String, BTreeMap<String, usize>>>,
    pub connectors: RwLock<BTreeMap<String, Value>>,
    pub controllers: RwLock<BTreeMap<String, Value>>,
    pub tasks: RwLock<BTreeMap<String, Value>>,
    pub agents: RwLock<BTreeMap<String, Value>>,
    pub memories: RwLock<BTreeMap<String, Value>>,
    pub messages: RwLock<BTreeMap<String, Value>>,
    pub traces: RwLock<BTreeMap<String, Vec<Value>>>,
    pub memory_containers: RwLock<BTreeMap<String, Value>>,
    pub agentic_memories: RwLock<BTreeMap<String, Value>>,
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
    pub fn export_json(&self) -> String {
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
    pub fn import_json(&self, raw: &str) -> Result<(), String> {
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
    pub fn get_connector_raw(&self, connector_id: &str) -> Option<Value> {
        self.connectors
            .read()
            .ok()
            .and_then(|g| g.get(connector_id).cloned())
    }

    pub fn next_id(&self, prefix: &str) -> String {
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

pub fn is_ml_admin(sec: &SecurityContext) -> bool {
    let anonymous_unrestricted = sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && crate::field_rules::is_unrestricted(sec);
    anonymous_unrestricted
        || sec
            .principal
            .roles
            .iter()
            .any(|r| r == "all_access" || r == "superadmin" || r == "ml_full_access")
}

pub fn is_group_accessible(group: &Value, sec: &SecurityContext) -> bool {
    if is_ml_admin(sec) {
        return true;
    }
    let access = group
        .get("access")
        .or_else(|| group.get("access_mode"))
        .and_then(Value::as_str)
        .unwrap_or("public")
        .trim()
        .to_ascii_lowercase();
    let owner = group.get("owner").and_then(Value::as_str).unwrap_or("");
    match access.as_str() {
        "public" => true,
        "private" => !sec.principal.username.is_empty() && sec.principal.username == owner,
        "restricted" => {
            if !sec.principal.username.is_empty() && sec.principal.username == owner {
                return true;
            }
            group
                .get("backend_roles")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|br| sec.principal.backend_roles.iter().any(|ubr| ubr == br))
                })
                .unwrap_or(false)
        }
        // Fail closed on unknown access modes.
        _ => !sec.principal.username.is_empty() && sec.principal.username == owner,
    }
}

pub fn is_connector_accessible(conn: &Value, sec: &SecurityContext) -> bool {
    is_group_accessible(conn, sec)
}

pub fn is_model_accessible(state: &MlHttpState, model: &Value, sec: &SecurityContext) -> bool {
    if is_ml_admin(sec) {
        return true;
    }
    if let Some(mg_id) = model
        .get("model_group_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let group_ok = state
            .model_groups
            .read()
            .ok()
            .and_then(|g| g.get(mg_id).cloned())
            .is_some_and(|group| is_group_accessible(&group, sec));
        if !group_ok {
            return false;
        }
    }
    if let Some(cid) = model
        .get("connector_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        && let Some(conn) = state.get_connector_raw(cid)
        && !is_connector_accessible(&conn, sec)
    {
        return false;
    }
    true
}

thread_local! {
    static ML_CALLER_SECURITY: std::cell::RefCell<Option<SecurityContext>> =
        const { std::cell::RefCell::new(None) };
}

struct CallerSecurityGuard(Option<SecurityContext>);

impl Drop for CallerSecurityGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        let _ = ML_CALLER_SECURITY.try_with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Temporarily binds `sec` as the caller identity for synchronous ML inference checks
/// (`neural` queries, `semantic` fields, and ingest/search processors) on the current thread.
pub fn with_ml_caller_security<R>(sec: &SecurityContext, f: impl FnOnce() -> R) -> R {
    let prev = ML_CALLER_SECURITY.with(|cell| cell.borrow_mut().replace(sec.clone()));
    let _guard = CallerSecurityGuard(prev);
    f()
}

/// Variant of [`with_ml_caller_security`] for write paths where `opts.user` is optional.
pub fn with_optional_ml_caller_security<R>(
    sec: Option<&SecurityContext>,
    f: impl FnOnce() -> R,
) -> R {
    match sec {
        Some(sec) => with_ml_caller_security(sec, f),
        None => f(),
    }
}

/// Enforces model group (and connector) access control for synchronous inference paths using the
/// caller bound by [`with_ml_caller_security`], matching OpenSearch `TransportPredictionTaskAction`.
pub(crate) fn check_model_access_for_inference(
    state: &MlHttpState,
    _model_id: &str,
    model: &Value,
) -> QuorixResult<()> {
    let sec = ML_CALLER_SECURITY.with(|cell| cell.borrow().clone());
    let Some(sec) = sec else {
        return Ok(());
    };
    if is_model_accessible(state, model, &sec) {
        Ok(())
    } else {
        Err(QuorixError::Forbidden {
            reason: "User doesn't have privilege to perform this operation on this model"
                .to_owned(),
        })
    }
}
