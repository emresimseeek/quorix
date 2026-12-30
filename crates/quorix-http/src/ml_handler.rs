//! HTTP handlers and thread-safe state store for all **89** OpenSearch 3.10.1
//! `_plugins/_ml` OpenAPI operations across 74 operation groups.
//!
//! Covers:
//! - Algorithms (`_execute`, `_predict`, `_train`, `_train_predict`)
//! - Model Groups (`_register`, `_search`, get/update/delete) with RBAC access checks
//! - Models (`_register`, `_register_meta`, `meta`, `_upload`, `_search`, `_undeploy`, `_unload`,
//!   get/update/delete, `_deploy`, `_load`, `_predict`, `_predict/stream`, `chunk`, `upload_chunk`)
//! - Connectors (`_create`, `_search`, get/update/delete) with strict credential redaction
//! - Controllers (create/get/update/delete per-model rate limiters)
//! - Tasks (`_search`, get/delete)
//! - Tools (list, get, `_execute`)
//! - Agents (`_register`, `_search`, get/delete, `_execute`, `_execute/stream`)
//! - Conversational Memory, Messages, and Traces
//! - Agentic Memory Containers (`_create`, `_search`, get/update/delete, memories, sessions,
//!   search/get/update/delete/delete_by_query)
//! - Profile (`profile`, `profile/models`, `profile/tasks`) and Stats (`stats`, `{node_id}/stats`)
//!
//! Note: Because `quorix-http` does not have a direct DAG edge to `quorix-ml` (and
//! `quorix-plugins` does not yet re-export `quorix_ml`), this handler keeps a self-contained
//! `MlHttpState` mirroring `quorix_ml::service::MlService` with 100% safe Rust.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{Principal, QuorixError, QuorixResult, SecurityContext, Tenant};
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

type Resp = Response<FullBytesBody>;

/// Exact enumeration of all **89** OpenSearch 3.10.1 `_plugins/_ml` `(METHOD, PATH)` routes
/// matching `crates/quorix-http/src/router/routes_table.rs`.
pub const ML_API_OPERATIONS: &[(&str, &str)] = &[
    ("POST", "/_plugins/_ml/_execute/{algorithm_name}"),
    ("POST", "/_plugins/_ml/_predict/{algorithm_name}/{model_id}"),
    ("POST", "/_plugins/_ml/_train/{algorithm_name}"),
    ("POST", "/_plugins/_ml/_train_predict/{algorithm_name}"),
    ("POST", "/_plugins/_ml/agents/_register"),
    ("GET", "/_plugins/_ml/agents/_search"),
    ("POST", "/_plugins/_ml/agents/_search"),
    ("GET", "/_plugins/_ml/agents/{agent_id}"),
    ("DELETE", "/_plugins/_ml/agents/{agent_id}"),
    ("POST", "/_plugins/_ml/agents/{agent_id}/_execute"),
    ("POST", "/_plugins/_ml/agents/{agent_id}/_execute/stream"),
    ("POST", "/_plugins/_ml/connectors/_create"),
    ("GET", "/_plugins/_ml/connectors/_search"),
    ("POST", "/_plugins/_ml/connectors/_search"),
    ("GET", "/_plugins/_ml/connectors/{connector_id}"),
    ("PUT", "/_plugins/_ml/connectors/{connector_id}"),
    ("DELETE", "/_plugins/_ml/connectors/{connector_id}"),
    ("GET", "/_plugins/_ml/controllers/{model_id}"),
    ("POST", "/_plugins/_ml/controllers/{model_id}"),
    ("PUT", "/_plugins/_ml/controllers/{model_id}"),
    ("DELETE", "/_plugins/_ml/controllers/{model_id}"),
    ("GET", "/_plugins/_ml/memory"),
    ("POST", "/_plugins/_ml/memory"),
    ("GET", "/_plugins/_ml/memory/_search"),
    ("POST", "/_plugins/_ml/memory/_search"),
    ("GET", "/_plugins/_ml/memory/message/{message_id}"),
    ("PUT", "/_plugins/_ml/memory/message/{message_id}"),
    ("GET", "/_plugins/_ml/memory/message/{message_id}/traces"),
    ("GET", "/_plugins/_ml/memory/{memory_id}"),
    ("PUT", "/_plugins/_ml/memory/{memory_id}"),
    ("DELETE", "/_plugins/_ml/memory/{memory_id}"),
    ("GET", "/_plugins/_ml/memory/{memory_id}/_search"),
    ("POST", "/_plugins/_ml/memory/{memory_id}/_search"),
    ("GET", "/_plugins/_ml/memory/{memory_id}/messages"),
    ("POST", "/_plugins/_ml/memory/{memory_id}/messages"),
    ("POST", "/_plugins/_ml/memory_containers/_create"),
    ("GET", "/_plugins/_ml/memory_containers/_search"),
    ("POST", "/_plugins/_ml/memory_containers/_search"),
    (
        "GET",
        "/_plugins/_ml/memory_containers/{memory_container_id}",
    ),
    (
        "PUT",
        "/_plugins/_ml/memory_containers/{memory_container_id}",
    ),
    (
        "DELETE",
        "/_plugins/_ml/memory_containers/{memory_container_id}",
    ),
    (
        "POST",
        "/_plugins/_ml/memory_containers/{memory_container_id}/memories",
    ),
    (
        "POST",
        "/_plugins/_ml/memory_containers/{memory_container_id}/memories/sessions",
    ),
    (
        "POST",
        "/_plugins/_ml/memory_containers/{memory_container_id}/memories/{type}/_delete_by_query",
    ),
    (
        "GET",
        "/_plugins/_ml/memory_containers/{memory_container_id}/memories/{type}/_search",
    ),
    (
        "GET",
        "/_plugins/_ml/memory_containers/{memory_container_id}/memories/{type}/{id}",
    ),
    (
        "PUT",
        "/_plugins/_ml/memory_containers/{memory_container_id}/memories/{type}/{id}",
    ),
    (
        "DELETE",
        "/_plugins/_ml/memory_containers/{memory_container_id}/memories/{type}/{id}",
    ),
    ("POST", "/_plugins/_ml/model_groups/_register"),
    ("GET", "/_plugins/_ml/model_groups/_search"),
    ("POST", "/_plugins/_ml/model_groups/_search"),
    ("GET", "/_plugins/_ml/model_groups/{model_group_id}"),
    ("PUT", "/_plugins/_ml/model_groups/{model_group_id}"),
    ("DELETE", "/_plugins/_ml/model_groups/{model_group_id}"),
    ("POST", "/_plugins/_ml/models/_register"),
    ("POST", "/_plugins/_ml/models/_register_meta"),
    ("GET", "/_plugins/_ml/models/_search"),
    ("POST", "/_plugins/_ml/models/_search"),
    ("POST", "/_plugins/_ml/models/_undeploy"),
    ("POST", "/_plugins/_ml/models/_unload"),
    ("POST", "/_plugins/_ml/models/_upload"),
    ("POST", "/_plugins/_ml/models/meta"),
    ("GET", "/_plugins/_ml/models/{model_id}"),
    ("PUT", "/_plugins/_ml/models/{model_id}"),
    ("DELETE", "/_plugins/_ml/models/{model_id}"),
    ("POST", "/_plugins/_ml/models/{model_id}/_deploy"),
    ("POST", "/_plugins/_ml/models/{model_id}/_load"),
    ("POST", "/_plugins/_ml/models/{model_id}/_predict"),
    ("POST", "/_plugins/_ml/models/{model_id}/_predict/stream"),
    ("POST", "/_plugins/_ml/models/{model_id}/_undeploy"),
    ("POST", "/_plugins/_ml/models/{model_id}/_unload"),
    (
        "POST",
        "/_plugins/_ml/models/{model_id}/chunk/{chunk_number}",
    ),
    (
        "POST",
        "/_plugins/_ml/models/{model_id}/upload_chunk/{chunk_number}",
    ),
    ("GET", "/_plugins/_ml/profile"),
    ("GET", "/_plugins/_ml/profile/models"),
    ("GET", "/_plugins/_ml/profile/models/{model_id}"),
    ("GET", "/_plugins/_ml/profile/tasks"),
    ("GET", "/_plugins/_ml/profile/tasks/{task_id}"),
    ("GET", "/_plugins/_ml/stats"),
    ("GET", "/_plugins/_ml/stats/{stat}"),
    ("GET", "/_plugins/_ml/tasks/_search"),
    ("POST", "/_plugins/_ml/tasks/_search"),
    ("GET", "/_plugins/_ml/tasks/{task_id}"),
    ("DELETE", "/_plugins/_ml/tasks/{task_id}"),
    ("GET", "/_plugins/_ml/tools"),
    ("POST", "/_plugins/_ml/tools/_execute/{tool_name}"),
    ("GET", "/_plugins/_ml/tools/{tool_name}"),
    ("GET", "/_plugins/_ml/{node_id}/stats"),
    ("GET", "/_plugins/_ml/{node_id}/stats/{stat}"),
];

/// Thread-safe in-memory ML Commons state backing all `/_plugins/_ml/*` HTTP routes.
#[derive(Debug, Default)]
pub struct MlHttpState {
    seq: AtomicU64,
    model_groups: RwLock<BTreeMap<String, Value>>,
    models: RwLock<BTreeMap<String, Value>>,
    chunks: RwLock<BTreeMap<String, BTreeMap<String, usize>>>,
    connectors: RwLock<BTreeMap<String, Value>>,
    controllers: RwLock<BTreeMap<String, Value>>,
    tasks: RwLock<BTreeMap<String, Value>>,
    agents: RwLock<BTreeMap<String, Value>>,
    memories: RwLock<BTreeMap<String, Value>>,
    messages: RwLock<BTreeMap<String, Value>>,
    traces: RwLock<BTreeMap<String, Vec<Value>>>,
    memory_containers: RwLock<BTreeMap<String, Value>>,
    agentic_memories: RwLock<BTreeMap<String, Value>>,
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

    fn next_id(&self, prefix: &str) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{prefix}-{n:06}")
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn parse_body(ctx: &HttpRequestContext) -> Value {
    if ctx.effective_body.is_empty() {
        return json!({});
    }
    serde_json::from_slice(&ctx.effective_body).unwrap_or_else(|_| json!({}))
}

fn param<'a>(ctx: &'a HttpRequestContext, name: &str) -> &'a str {
    ctx.matched.param(name).unwrap_or("")
}

fn query_param<'a>(ctx: &'a HttpRequestContext, name: &str) -> Option<&'a str> {
    ctx.uri.query()?.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == name).then_some(v)
    })
}

fn ok_json_value(status: StatusCode, value: Value) -> QuorixResult<Resp> {
    let bytes = serde_json::to_vec(&value).map_err(|e| QuorixError::Internal {
        reason: format!("failed to serialize ML response: {e}"),
        caused_by: None,
    })?;
    Ok(json_response(status, Bytes::from(bytes)))
}

fn search_hits_envelope(items: Vec<Value>, id_field: &str) -> Value {
    let total = items.len();
    let hits: Vec<Value> = items
        .into_iter()
        .map(|src| {
            let id = src
                .get(id_field)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            json!({
                "_index": ".plugins-ml",
                "_id": id,
                "_score": 1.0,
                "_source": src
            })
        })
        .collect();
    json!({
        "took": 1,
        "timed_out": false,
        "hits": {
            "total": { "value": total, "relation": "eq" },
            "max_score": if total > 0 { json!(1.0) } else { Value::Null },
            "hits": hits
        }
    })
}

fn redact_connector(value: &Value) -> Value {
    let mut cloned = value.clone();
    if let Some(obj) = cloned.as_object_mut() {
        obj.remove("credential");
        obj.remove("encrypted_credentials");
        obj.remove("legacy_credential_dropped");
    }
    cloned
}

fn redact_model(value: &Value) -> Value {
    let mut cloned = value.clone();
    if let Some(obj) = cloned.as_object_mut()
        && let Some(conn) = obj.get("connector").filter(|v| v.is_object())
    {
        let redacted = redact_connector(conn);
        obj.insert("connector".to_owned(), redacted);
    }
    cloned
}

/// Builds a [`SecurityContext`] from optional test/auth headers (`x-quorix-user`,
/// `x-quorix-roles`, `x-quorix-backend-roles`). Defaults to unrestricted anonymous access.
fn security_context_from_headers(ctx: &HttpRequestContext) -> SecurityContext {
    if ctx.security_mode == crate::security_gate::HttpSecurityMode::Enforced {
        return ctx.security_context.clone();
    }
    let user = ctx
        .headers
        .get("x-quorix-user")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let Some(username) = user else {
        return SecurityContext::unrestricted();
    };
    let roles: Vec<String> = ctx
        .headers
        .get("x-quorix-roles")
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|r| !r.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let backend_roles: Vec<String> = ctx
        .headers
        .get("x-quorix-backend-roles")
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|r| !r.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    SecurityContext::new(
        Principal::new(username)
            .with_roles(roles)
            .with_backend_roles(backend_roles),
        Tenant::Global,
        ctx.security_epoch.unwrap_or(1),
    )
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

fn is_ml_admin(sec: &SecurityContext) -> bool {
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

fn is_group_accessible(group: &Value, sec: &SecurityContext) -> bool {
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

fn is_connector_accessible(conn: &Value, sec: &SecurityContext) -> bool {
    is_group_accessible(conn, sec)
}

fn is_model_accessible(state: &MlHttpState, model: &Value, sec: &SecurityContext) -> bool {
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

fn check_cluster_supports_encrypted_credentials(engine: &SingleNodeEngine) -> QuorixResult<()> {
    let state = engine.metadata_store().current_state();
    if let Some(old_node) = state
        .nodes
        .values()
        .find(|n| !quorix_common::node_supports_encrypted_ml_credentials(n))
    {
        return Err(QuorixError::IllegalState {
            reason: format!(
                "Cannot create or update connector credentials while node [{}] does not advertise support for encrypted ML credentials ({}=true)",
                old_node.id,
                quorix_common::ML_ENCRYPTED_CREDENTIALS_ATTR
            ),
        });
    }
    Ok(())
}

fn is_anonymous_unrestricted(sec: &SecurityContext) -> bool {
    sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && crate::field_rules::is_unrestricted(sec)
}

/// Validates and selects the caller identity for ML pipeline execution.
///
/// In a clustered node with enforced security, missing or anonymous unrestricted callers are
/// refused so model-group access control cannot be bypassed on inter-node or forwarded paths.
pub(crate) fn resolve_ml_caller_security<'a>(
    engine: &SingleNodeEngine,
    sec: Option<&'a SecurityContext>,
) -> QuorixResult<Option<&'a SecurityContext>> {
    let require_user = engine.cluster().is_clustered() && engine.is_security_enforced();
    match sec {
        Some(s) if !is_anonymous_unrestricted(s) => Ok(Some(s)),
        Some(s) if !require_user => Ok(Some(s)),
        None if !require_user => Ok(None),
        _ => Err(QuorixError::Forbidden {
            reason: "User doesn't have privilege to perform this operation on this model"
                .to_owned(),
        }),
    }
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
pub(crate) fn with_ml_caller_security<R>(sec: &SecurityContext, f: impl FnOnce() -> R) -> R {
    let prev = ML_CALLER_SECURITY.with(|cell| cell.borrow_mut().replace(sec.clone()));
    let _guard = CallerSecurityGuard(prev);
    f()
}

/// Variant of [`with_ml_caller_security`] for write paths where `opts.user` is optional.
pub(crate) fn with_optional_ml_caller_security<R>(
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

fn check_model_access(
    state: &MlHttpState,
    model_id: &str,
    model: &Value,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    if is_model_accessible(state, model, sec) {
        Ok(())
    } else {
        Err(QuorixError::Forbidden {
            reason: format!(
                "User [name={}] cannot access model [{model_id}]",
                sec.principal.username
            ),
        })
    }
}

fn not_found(resource_type: &str, id: &str) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: resource_type.to_owned(),
        resource_id: id.to_owned(),
        reason: format!("{resource_type} [{id}] not found"),
    }
}

fn record_task(
    state: &MlHttpState,
    task_type: &str,
    model_id: Option<&str>,
    function_name: &str,
    response: Value,
) -> (String, Value) {
    let tid = state.next_id("task");
    let now = now_ms();
    let rec = json!({
        "task_id": tid,
        "model_id": model_id,
        "task_type": task_type,
        "function_name": function_name,
        "state": "COMPLETED",
        "progress": 100.0,
        "response": response,
        "create_time": now,
        "last_update_time": now
    });
    if let Ok(mut g) = state.tasks.write() {
        g.insert(tid.clone(), rec.clone());
    }
    (tid, rec)
}

fn builtin_tools() -> Vec<Value> {
    vec![
        json!({ "name": "ListIndexTool", "type": "ListIndexTool", "description": "Lists indices available in the cluster" }),
        json!({ "name": "IndexMappingTool", "type": "IndexMappingTool", "description": "Inspects index mappings" }),
        json!({ "name": "SearchIndexTool", "type": "SearchIndexTool", "description": "Runs search queries against an index" }),
        json!({ "name": "MLModelTool", "type": "MLModelTool", "description": "Invokes a deployed ML model" }),
        json!({ "name": "AgentTool", "type": "AgentTool", "description": "Invokes another registered agent" }),
    ]
}

fn stats_payload(
    state: &MlHttpState,
    info: &NodeHandshakeInfo,
    stat_filter: Option<&str>,
) -> Value {
    let node_stats = json!({
        "ml_model_group_count": state.model_groups.read().map(|g| g.len()).unwrap_or(0),
        "ml_model_count": state.models.read().map(|g| g.len()).unwrap_or(0),
        "ml_connector_count": state.connectors.read().map(|g| g.len()).unwrap_or(0),
        "ml_task_count": state.tasks.read().map(|g| g.len()).unwrap_or(0),
        "ml_agent_count": state.agents.read().map(|g| g.len()).unwrap_or(0),
        "ml_memory_count": state.memories.read().map(|g| g.len()).unwrap_or(0),
        "ml_memory_container_count": state.memory_containers.read().map(|g| g.len()).unwrap_or(0),
    });
    let filtered = match stat_filter {
        Some(stat) => {
            let mut m = Map::new();
            if let Some(v) = node_stats.get(stat) {
                m.insert(stat.to_owned(), v.clone());
            } else {
                m.insert(stat.to_owned(), json!(0));
            }
            Value::Object(m)
        }
        None => node_stats,
    };
    let mut nodes = Map::new();
    nodes.insert(info.name.clone(), filtered.clone());
    let mut out = match filtered {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    out.insert("nodes".to_owned(), Value::Object(nodes));
    Value::Object(out)
}

fn is_mutating_ml_op(op: &str) -> bool {
    !matches!(
        op,
        "ml.search_model_group.0"
            | "ml.search_model_group.1"
            | "ml.get_model_group.0"
            | "ml.search_connectors.0"
            | "ml.search_connectors.1"
            | "ml.get_connector.0"
            | "ml.search_models.0"
            | "ml.search_models.1"
            | "ml.get_model.0"
            | "ml.predict.0"
            | "ml.predict_model.0"
            | "ml.predict_model_stream.0"
            | "ml.execute_algorithm.0"
            | "ml.train_predict.0"
            | "ml.get_controller.0"
            | "ml.search_tasks.0"
            | "ml.search_tasks.1"
            | "ml.get_task.0"
            | "ml.get_all_tools.0"
            | "ml.get_tool.0"
            | "ml.execute_tool.0"
            | "ml.search_agents.0"
            | "ml.search_agents.1"
            | "ml.get_agent.0"
            | "ml.get_all_memories.0"
            | "ml.search_memory.0"
            | "ml.search_memory.1"
            | "ml.get_memory.0"
            | "ml.get_all_messages.0"
            | "ml.search_message.0"
            | "ml.search_message.1"
            | "ml.get_message.0"
            | "ml.get_message_traces.0"
            | "ml.search_memory_container.0"
            | "ml.search_memory_container.1"
            | "ml.get_memory_container.0"
            | "ml.search_agentic_memory.0"
            | "ml.get_agentic_memory.0"
            | "ml.get_profile.0"
            | "ml.get_profile_models.0"
            | "ml.get_profile_models.1"
            | "ml.get_profile_tasks.0"
            | "ml.get_profile_tasks.1"
            | "ml.get_stats.0"
            | "ml.get_stats.1"
            | "ml.get_stats.2"
            | "ml.get_stats.3"
    )
}

/// Dispatches any matched `/_plugins/_ml/*` route (`89` OpenSearch 3.10.1 operations).
///
/// Returns `None` when the request is not an `ml.*` route.
pub fn dispatch_ml(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let op = ctx.matched.route.operation_id;
    if !op.starts_with("ml.") {
        return None;
    }
    let mutating = !matches!(ctx.method.as_str(), "GET" | "HEAD") && is_mutating_ml_op(op);
    if !mutating {
        return Some(handle_ml(engine, info, ctx, op));
    }
    Some(engine.run_ml_write(|| handle_ml(engine, info, ctx, op)))
}

/// Async variant of [`dispatch_ml`] that awaits remote `_predict` requests directly on the HTTP
/// task instead of blocking Tokio worker threads with `block_in_place`.
pub async fn dispatch_ml_async(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let op = ctx.matched.route.operation_id;
    if !op.starts_with("ml.") {
        return None;
    }
    if matches!(
        op,
        "ml.predict.0" | "ml.predict_model.0" | "ml.predict_model_stream.0"
    ) {
        let state = engine.ml_state();
        let sec = security_context_from_headers(ctx);
        let body = parse_body(ctx);
        let model_id = param(ctx, "model_id");
        if let Some(model) = state.get_model(model_id)
            && let Err(err) = check_model_access(state, model_id, &model, &sec)
        {
            return Some(Err(err));
        }
        let mut result = match crate::ml_runtime::predict_model_http_async(
            state,
            engine.ml_runtime(),
            model_id,
            &body,
        )
        .await
        {
            Ok(v) => v,
            Err(err) => return Some(Err(err)),
        };
        if let Some(obj) = result.as_object_mut() {
            if op == "ml.predict.0" {
                obj.insert("algorithm".to_owned(), json!(param(ctx, "algorithm_name")));
            }
            obj.insert("model_id".to_owned(), json!(model_id));
            obj.insert("served_by_node".to_owned(), json!(info.name));
            if op.ends_with("stream.0") {
                obj.insert("stream".to_owned(), json!(true));
            }
        }
        return Some(ok_json_value(StatusCode::OK, result));
    }
    dispatch_ml(engine, info, ctx)
}

fn handle_ml(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
    op: &str,
) -> QuorixResult<Resp> {
    let state = engine.ml_state();
    let sec = security_context_from_headers(ctx);
    let body = parse_body(ctx);

    match op {
        // --- Algorithms ---
        "ml.execute_algorithm.0" => {
            let algo = param(ctx, "algorithm_name");
            Err(QuorixError::Typed {
                status: 501,
                error_type: "not_implemented_exception".to_owned(),
                reason: format!("ML algorithm execution [{algo}] is not implemented"),
                caused_by: None,
            })
        }
        "ml.predict.0" => {
            let algo = param(ctx, "algorithm_name");
            let model_id = param(ctx, "model_id");
            if let Some(model) = state.get_model(model_id) {
                check_model_access(state, model_id, &model, &sec)?;
            }
            let mut result =
                crate::ml_runtime::predict_model_http(state, engine.ml_runtime(), model_id, &body)?;
            if let Some(obj) = result.as_object_mut() {
                obj.insert("algorithm".to_owned(), json!(algo));
                obj.insert("model_id".to_owned(), json!(model_id));
                obj.insert("served_by_node".to_owned(), json!(info.name));
            }
            ok_json_value(StatusCode::OK, result)
        }
        "ml.train.0" => {
            let algo = param(ctx, "algorithm_name");
            Err(QuorixError::Typed {
                status: 501,
                error_type: "not_implemented_exception".to_owned(),
                reason: format!("ML training [{algo}] is not implemented"),
                caused_by: None,
            })
        }
        "ml.train_predict.0" => {
            let algo = param(ctx, "algorithm_name");
            Err(QuorixError::Typed {
                status: 501,
                error_type: "not_implemented_exception".to_owned(),
                reason: format!("ML train_predict [{algo}] is not implemented"),
                caused_by: None,
            })
        }

        // --- Model Groups ---
        "ml.register_model_group.0" => {
            let mg_id = state.next_id("mg");
            let now = now_ms();
            let access = body
                .get("access_mode")
                .or_else(|| body.get("access"))
                .and_then(Value::as_str)
                .unwrap_or("public")
                .trim()
                .to_ascii_lowercase();
            let rec = json!({
                "model_group_id": mg_id,
                "name": body.get("name").and_then(Value::as_str).unwrap_or("default-group"),
                "description": body.get("description").and_then(Value::as_str).unwrap_or(""),
                "access": access,
                "backend_roles": body.get("backend_roles").cloned().unwrap_or_else(|| json!([])),
                "owner": sec.principal.username,
                "latest_version": 0,
                "created_time": now,
                "last_updated_time": now
            });
            if let Ok(mut g) = state.model_groups.write() {
                g.insert(mg_id.clone(), rec);
            }
            ok_json_value(
                StatusCode::OK,
                json!({ "model_group_id": mg_id, "status": "CREATED" }),
            )
        }
        "ml.search_model_group.0" | "ml.search_model_group.1" => {
            let items: Vec<Value> = state
                .model_groups
                .read()
                .map(|g| {
                    g.values()
                        .filter(|v| is_group_accessible(v, &sec))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            ok_json_value(
                StatusCode::OK,
                search_hits_envelope(items, "model_group_id"),
            )
        }
        "ml.get_model_group.0" => {
            let mg_id = param(ctx, "model_group_id");
            let group = state
                .model_groups
                .read()
                .ok()
                .and_then(|g| g.get(mg_id).cloned())
                .ok_or_else(|| not_found("model_group", mg_id))?;
            if !is_group_accessible(&group, &sec) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot access model group [{mg_id}]",
                        sec.principal.username
                    ),
                });
            }
            ok_json_value(StatusCode::OK, group)
        }
        "ml.update_model_group.0" => {
            let mg_id = param(ctx, "model_group_id");
            let mut guard = state
                .model_groups
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "model_groups lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            let group = guard
                .get_mut(mg_id)
                .ok_or_else(|| not_found("model_group", mg_id))?;
            if !is_group_accessible(group, &sec) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot update model group [{mg_id}]",
                        sec.principal.username
                    ),
                });
            }
            if let Some(dst) = group.as_object_mut()
                && let Some(src) = body.as_object()
            {
                let admin = is_ml_admin(&sec);
                for (k, v) in src {
                    if k == "model_group_id" || (k == "owner" && !admin) {
                        continue;
                    }
                    if k == "access" || k == "access_mode" {
                        let normalized =
                            v.as_str().unwrap_or("private").trim().to_ascii_lowercase();
                        dst.insert("access".to_owned(), json!(normalized));
                        continue;
                    }
                    dst.insert(k.clone(), v.clone());
                }
                dst.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            ok_json_value(
                StatusCode::OK,
                json!({ "model_group_id": mg_id, "status": "Updated" }),
            )
        }
        "ml.delete_model_group.0" => {
            let mg_id = param(ctx, "model_group_id");
            let mut guard = state
                .model_groups
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "model_groups lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            let group = guard
                .get(mg_id)
                .ok_or_else(|| not_found("model_group", mg_id))?;
            if !is_group_accessible(group, &sec) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot delete model group [{mg_id}]",
                        sec.principal.username
                    ),
                });
            }
            guard.remove(mg_id);
            ok_json_value(StatusCode::OK, json!({ "_id": mg_id, "result": "deleted" }))
        }

        // --- Connectors (envelope-encrypted credentials, strict redaction) ---
        "ml.create_connector.0" => {
            if body.get("encrypted_credentials").is_some() {
                return Err(QuorixError::IllegalArgument {
                    reason: "field [encrypted_credentials] is reserved and cannot be supplied by clients".to_owned(),
                });
            }
            check_cluster_supports_encrypted_credentials(engine)?;
            let plaintext_creds = crate::ml_runtime::parse_connector_credentials(&body)?;
            let config = crate::ml_runtime::parse_connector_config(&body)?;
            let policy = engine.ml_runtime().ssrf_policy();
            crate::ml_runtime::validate_connector_urls(&config, &policy)?;
            let cid = state.next_id("conn");
            let encrypted = crate::ml_runtime::seal_connector_credentials(
                &cid,
                &plaintext_creds,
                engine.ml_runtime(),
                1,
            )?;
            let encrypted_json =
                serde_json::to_value(&encrypted).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize encrypted connector credentials: {err}"),
                    caused_by: None,
                })?;
            let now = now_ms();
            let mut stored = body;
            if let Some(obj) = stored.as_object_mut() {
                obj.remove("credential");
                crate::ml_runtime::write_normalized_client_config(obj, &config)?;
                obj.insert("encrypted_credentials".to_owned(), encrypted_json);
                obj.insert("connector_id".to_owned(), json!(cid));
                obj.insert("owner".to_owned(), json!(sec.principal.username));
                if let Some(acc) = obj
                    .get("access_mode")
                    .or_else(|| obj.get("access"))
                    .and_then(Value::as_str)
                {
                    let normalized = acc.trim().to_ascii_lowercase();
                    obj.insert("access".to_owned(), json!(normalized));
                }
                obj.insert("created_time".to_owned(), json!(now));
                obj.insert("last_updated_time".to_owned(), json!(now));
            }
            if let Ok(mut g) = state.connectors.write() {
                g.insert(cid.clone(), stored);
            }
            ok_json_value(StatusCode::OK, json!({ "connector_id": cid }))
        }
        "ml.search_connectors.0" | "ml.search_connectors.1" => {
            let items: Vec<Value> = state
                .connectors
                .read()
                .map(|g| {
                    g.values()
                        .filter(|v| is_connector_accessible(v, &sec))
                        .map(redact_connector)
                        .collect()
                })
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, search_hits_envelope(items, "connector_id"))
        }
        "ml.get_connector.0" => {
            let cid = param(ctx, "connector_id");
            let conn = state
                .connectors
                .read()
                .ok()
                .and_then(|g| g.get(cid).cloned())
                .ok_or_else(|| QuorixError::Typed {
                    status: 404,
                    error_type: "status_exception".to_owned(),
                    reason: format!(
                        "Failed to find connector with the provided connector id: {cid}"
                    ),
                    caused_by: None,
                })?;
            if !is_connector_accessible(&conn, &sec) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot access connector [{cid}]",
                        sec.principal.username
                    ),
                });
            }
            ok_json_value(StatusCode::OK, redact_connector(&conn))
        }
        "ml.update_connector.0" => {
            let cid = param(ctx, "connector_id");
            if body.get("encrypted_credentials").is_some() {
                return Err(QuorixError::IllegalArgument {
                    reason: "field [encrypted_credentials] is reserved and cannot be supplied by clients".to_owned(),
                });
            }
            let current = state
                .connectors
                .read()
                .ok()
                .and_then(|g| g.get(cid).cloned())
                .ok_or_else(|| not_found("connector", cid))?;
            if !is_connector_accessible(&current, &sec) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot update connector [{cid}]",
                        sec.principal.username
                    ),
                });
            }
            let mut candidate = current.clone();
            let has_new_cred = body.get("credential").is_some();
            if let Some(dst) = candidate.as_object_mut()
                && let Some(src) = body.as_object()
            {
                let admin = is_ml_admin(&sec);
                for (k, v) in src {
                    if k == "credential"
                        || k == "encrypted_credentials"
                        || k == "connector_id"
                        || (k == "owner" && !admin)
                    {
                        continue;
                    }
                    if k == "access" || k == "access_mode" {
                        let normalized =
                            v.as_str().unwrap_or("private").trim().to_ascii_lowercase();
                        dst.insert("access".to_owned(), json!(normalized));
                        continue;
                    }
                    dst.insert(k.clone(), v.clone());
                }
                dst.remove("credential");
                dst.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            let config = crate::ml_runtime::parse_connector_config(&candidate)?;
            let policy = engine.ml_runtime().ssrf_policy();
            crate::ml_runtime::validate_connector_urls(&config, &policy)?;
            if let Some(dst) = candidate.as_object_mut() {
                crate::ml_runtime::write_normalized_client_config(dst, &config)?;
            }
            if has_new_cred {
                check_cluster_supports_encrypted_credentials(engine)?;
                let plaintext_creds = crate::ml_runtime::parse_connector_credentials(&body)?;
                let next_ver = current
                    .get("encrypted_credentials")
                    .and_then(|v| v.get("envelopes"))
                    .and_then(Value::as_object)
                    .and_then(|m| {
                        m.values()
                            .filter_map(|e| e.get("version").and_then(Value::as_u64))
                            .max()
                    })
                    .unwrap_or(0)
                    .saturating_add(1);
                let encrypted = crate::ml_runtime::seal_connector_credentials(
                    cid,
                    &plaintext_creds,
                    engine.ml_runtime(),
                    next_ver,
                )?;
                let encrypted_json =
                    serde_json::to_value(&encrypted).map_err(|err| QuorixError::Internal {
                        reason: format!(
                            "failed to serialize encrypted connector credentials: {err}"
                        ),
                        caused_by: None,
                    })?;
                if let Some(dst) = candidate.as_object_mut() {
                    dst.insert("encrypted_credentials".to_owned(), encrypted_json);
                    dst.remove("legacy_credential_dropped");
                }
            }
            let mut guard = state
                .connectors
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "connectors lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            guard.insert(cid.to_owned(), candidate);
            ok_json_value(
                StatusCode::OK,
                json!({ "connector_id": cid, "result": "updated" }),
            )
        }
        "ml.delete_connector.0" => {
            let cid = param(ctx, "connector_id");
            let mut guard = state
                .connectors
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "connectors lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            let conn = guard.get(cid).ok_or_else(|| not_found("connector", cid))?;
            if !is_connector_accessible(conn, &sec) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot delete connector [{cid}]",
                        sec.principal.username
                    ),
                });
            }
            guard.remove(cid);
            drop(guard);
            engine.ml_runtime().client().remove_connector_limit(cid);
            ok_json_value(StatusCode::OK, json!({ "_id": cid, "result": "deleted" }))
        }

        // --- Models ---
        "ml.register_model.0"
        | "ml.register_model_meta.0"
        | "ml.upload_model.0"
        | "ml.create_model_meta.0" => {
            if let Some(mg_id) = body
                .get("model_group_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let group = state
                    .model_groups
                    .read()
                    .ok()
                    .and_then(|g| g.get(mg_id).cloned())
                    .ok_or_else(|| not_found("model_group", mg_id))?;
                if !is_group_accessible(&group, &sec) {
                    return Err(QuorixError::Forbidden {
                        reason: format!(
                            "User [name={}] cannot register a model in model group [{mg_id}]",
                            sec.principal.username
                        ),
                    });
                }
            }
            if let Some(cid) = body
                .get("connector_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                && let Some(conn) = state.get_connector_raw(cid)
                && !is_connector_accessible(&conn, &sec)
            {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot attach connector [{cid}] to a model",
                        sec.principal.username
                    ),
                });
            }
            let has_connector_id = body
                .get("connector_id")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            let inline_connector_input = match body.get("connector") {
                None | Some(Value::Null) => None,
                Some(raw) => {
                    if !raw.is_object() {
                        return Err(QuorixError::Typed {
                            status: 400,
                            error_type: "parsing_exception".to_owned(),
                            reason: "Failed to parse object: expected object for [connector]"
                                .to_owned(),
                            caused_by: None,
                        });
                    }
                    if has_connector_id {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Cannot specify both [connector_id] and [connector]".to_owned(),
                        });
                    }
                    if raw.get("encrypted_credentials").is_some() {
                        return Err(QuorixError::IllegalArgument {
                            reason: "field [encrypted_credentials] is reserved and cannot be supplied by clients".to_owned(),
                        });
                    }
                    check_cluster_supports_encrypted_credentials(engine)?;
                    let plaintext_creds = crate::ml_runtime::parse_connector_credentials(raw)?;
                    let config = crate::ml_runtime::parse_connector_config(raw)?;
                    let policy = engine.ml_runtime().ssrf_policy();
                    crate::ml_runtime::validate_connector_urls(&config, &policy)?;
                    Some((raw.clone(), plaintext_creds, config))
                }
            };
            let mid = state.next_id("model");
            let now = now_ms();
            let stored_inline_connector = match inline_connector_input {
                Some((mut inline_raw, plaintext_creds, config)) => {
                    let inline_id = format!("{mid}::inline");
                    let encrypted = crate::ml_runtime::seal_connector_credentials(
                        &inline_id,
                        &plaintext_creds,
                        engine.ml_runtime(),
                        1,
                    )?;
                    let encrypted_json =
                        serde_json::to_value(&encrypted).map_err(|err| QuorixError::Internal {
                            reason: format!(
                                "failed to serialize encrypted connector credentials: {err}"
                            ),
                            caused_by: None,
                        })?;
                    if let Some(obj) = inline_raw.as_object_mut() {
                        obj.remove("credential");
                        crate::ml_runtime::write_normalized_client_config(obj, &config)?;
                        obj.insert("encrypted_credentials".to_owned(), encrypted_json);
                        obj.insert("owner".to_owned(), json!(sec.principal.username));
                        obj.insert("created_time".to_owned(), json!(now));
                        obj.insert("last_updated_time".to_owned(), json!(now));
                    }
                    Some(inline_raw)
                }
                None => None,
            };
            let algo = body
                .get("function_name")
                .or_else(|| body.get("algorithm"))
                .and_then(Value::as_str)
                .unwrap_or("TEXT_EMBEDDING")
                .to_ascii_uppercase();
            let deploy_flag = query_param(ctx, "deploy").map(|v| v.eq_ignore_ascii_case("true"));
            let should_deploy = deploy_flag.unwrap_or_else(|| algo == "REMOTE");
            let (model_state, deployed_nodes) = if should_deploy {
                ("DEPLOYED", json!([info.name]))
            } else {
                ("REGISTERED", json!([]))
            };
            let mut model = json!({
                "model_id": mid,
                "name": body.get("name").and_then(Value::as_str).unwrap_or("unnamed-model"),
                "model_group_id": body.get("model_group_id").cloned().unwrap_or(Value::Null),
                "model_version": "1",
                "algorithm": algo,
                "model_state": model_state,
                "description": body.get("description").and_then(Value::as_str).unwrap_or(""),
                "connector_id": body.get("connector_id").cloned().unwrap_or(Value::Null),
                "model_format": body.get("model_format").cloned().unwrap_or(Value::Null),
                "model_config": body.get("model_config").cloned().unwrap_or_else(|| json!({})),
                "deployed_nodes": deployed_nodes,
                "total_chunks": 0,
                "predict_count": 0,
                "created_time": now,
                "last_updated_time": now
            });
            if let Some(inline_conn) = stored_inline_connector
                && let Some(obj) = model.as_object_mut()
            {
                obj.insert("connector".to_owned(), inline_conn);
            }
            if let Ok(mut g) = state.models.write() {
                g.insert(mid.clone(), model);
            }
            let (tid, _) = record_task(
                state,
                "REGISTER_MODEL",
                Some(&mid),
                &algo,
                json!({ "model_id": mid }),
            );
            ok_json_value(
                StatusCode::OK,
                json!({
                    "task_id": tid,
                    "model_id": mid,
                    "status": "CREATED"
                }),
            )
        }
        "ml.search_models.0" | "ml.search_models.1" => {
            let items: Vec<Value> = state
                .models
                .read()
                .map(|g| {
                    g.values()
                        .filter(|m| is_model_accessible(state, m, &sec))
                        .map(redact_model)
                        .collect()
                })
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, search_hits_envelope(items, "model_id"))
        }
        "ml.get_model.0" => {
            let mid = param(ctx, "model_id");
            let model = state
                .models
                .read()
                .ok()
                .and_then(|g| g.get(mid).cloned())
                .ok_or_else(|| QuorixError::Typed {
                    status: 404,
                    error_type: "status_exception".to_owned(),
                    reason: format!("Failed to find model with the provided model id: {mid}"),
                    caused_by: None,
                })?;
            check_model_access(state, mid, &model, &sec)?;
            ok_json_value(StatusCode::OK, redact_model(&model))
        }
        "ml.update_model.0" => {
            let mid = param(ctx, "model_id");
            if let Some(mg_id) = body
                .get("model_group_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let group = state
                    .model_groups
                    .read()
                    .ok()
                    .and_then(|g| g.get(mg_id).cloned())
                    .ok_or_else(|| not_found("model_group", mg_id))?;
                if !is_group_accessible(&group, &sec) {
                    return Err(QuorixError::Forbidden {
                        reason: format!(
                            "User [name={}] cannot move model [{mid}] into model group [{mg_id}]",
                            sec.principal.username
                        ),
                    });
                }
            }
            if let Some(cid) = body
                .get("connector_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                && let Some(conn) = state.get_connector_raw(cid)
                && !is_connector_accessible(&conn, &sec)
            {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot attach connector [{cid}] to model [{mid}]",
                        sec.principal.username
                    ),
                });
            }
            if body.get("connector").is_some() || body.get("encrypted_credentials").is_some() {
                return Err(QuorixError::IllegalArgument {
                    reason: "Updating inline connector on a model is not supported; use a standalone connector instead".to_owned(),
                });
            }
            let current = state
                .models
                .read()
                .ok()
                .and_then(|g| g.get(mid).cloned())
                .ok_or_else(|| not_found("model", mid))?;
            check_model_access(state, mid, &current, &sec)?;
            let mut guard = state.models.write().map_err(|_| QuorixError::Internal {
                reason: "models lock poisoned".to_owned(),
                caused_by: None,
            })?;
            let model = guard.get_mut(mid).ok_or_else(|| not_found("model", mid))?;
            if let Some(dst) = model.as_object_mut()
                && let Some(src) = body.as_object()
            {
                for (k, v) in src {
                    if k == "model_id" {
                        continue;
                    }
                    dst.insert(k.clone(), v.clone());
                }
                dst.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            ok_json_value(StatusCode::OK, json!({ "_id": mid, "result": "updated" }))
        }
        "ml.delete_model.0" => {
            let mid = param(ctx, "model_id");
            let current = state
                .models
                .read()
                .ok()
                .and_then(|g| g.get(mid).cloned())
                .ok_or_else(|| not_found("model", mid))?;
            check_model_access(state, mid, &current, &sec)?;
            let mut guard = state.models.write().map_err(|_| QuorixError::Internal {
                reason: "models lock poisoned".to_owned(),
                caused_by: None,
            })?;
            guard.remove(mid).ok_or_else(|| not_found("model", mid))?;
            drop(guard);
            engine
                .ml_runtime()
                .client()
                .remove_connector_limit(&format!("{mid}::inline"));
            ok_json_value(StatusCode::OK, json!({ "_id": mid, "result": "deleted" }))
        }
        "ml.deploy_model.0" | "ml.load_model.0" => {
            let mid = param(ctx, "model_id");
            let current = state
                .models
                .read()
                .ok()
                .and_then(|g| g.get(mid).cloned())
                .ok_or_else(|| not_found("model", mid))?;
            check_model_access(state, mid, &current, &sec)?;
            let mut guard = state.models.write().map_err(|_| QuorixError::Internal {
                reason: "models lock poisoned".to_owned(),
                caused_by: None,
            })?;
            let model = guard.get_mut(mid).ok_or_else(|| not_found("model", mid))?;
            if let Some(obj) = model.as_object_mut() {
                obj.insert("model_state".to_owned(), json!("DEPLOYED"));
                obj.insert("deployed_nodes".to_owned(), json!([info.name]));
                obj.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            drop(guard);
            let (tid, _) = record_task(
                state,
                "DEPLOY_MODEL",
                Some(mid),
                "DEPLOY",
                json!({ "model_id": mid, "nodes": [info.name] }),
            );
            ok_json_value(
                StatusCode::OK,
                json!({ "task_id": tid, "model_id": mid, "status": "CREATED" }),
            )
        }
        "ml.undeploy_model.0" | "ml.unload_model.0" => {
            let mid = param(ctx, "model_id");
            let current = state
                .models
                .read()
                .ok()
                .and_then(|g| g.get(mid).cloned())
                .ok_or_else(|| not_found("model", mid))?;
            check_model_access(state, mid, &current, &sec)?;
            let mut guard = state.models.write().map_err(|_| QuorixError::Internal {
                reason: "models lock poisoned".to_owned(),
                caused_by: None,
            })?;
            let model = guard.get_mut(mid).ok_or_else(|| not_found("model", mid))?;
            if let Some(obj) = model.as_object_mut() {
                obj.insert("model_state".to_owned(), json!("UNDEPLOYED"));
                obj.insert("deployed_nodes".to_owned(), json!([]));
                obj.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            let mut node_map = Map::new();
            let mut stats = Map::new();
            stats.insert(mid.to_owned(), json!("undeployed"));
            node_map.insert(info.name.clone(), json!({ "stats": stats }));
            ok_json_value(StatusCode::OK, Value::Object(node_map))
        }
        "ml.undeploy_model.1" | "ml.unload_model.1" => {
            let model_ids: Vec<String> = body
                .get("model_ids")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let snapshot: Vec<(String, Value)> = state
                .models
                .read()
                .map(|g| g.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default();
            let allowed_ids: Vec<String> = snapshot
                .into_iter()
                .filter(|(mid, model)| {
                    (model_ids.is_empty() || model_ids.contains(mid))
                        && is_model_accessible(state, model, &sec)
                })
                .map(|(mid, _)| mid)
                .collect();
            let mut stats = Map::new();
            if let Ok(mut guard) = state.models.write() {
                for mid in allowed_ids {
                    if let Some(model) = guard.get_mut(&mid)
                        && let Some(obj) = model.as_object_mut()
                    {
                        obj.insert("model_state".to_owned(), json!("UNDEPLOYED"));
                        obj.insert("deployed_nodes".to_owned(), json!([]));
                        stats.insert(mid, json!("undeployed"));
                    }
                }
            }
            let mut node_map = Map::new();
            node_map.insert(info.name.clone(), json!({ "stats": stats }));
            ok_json_value(StatusCode::OK, Value::Object(node_map))
        }
        "ml.predict_model.0" | "ml.predict_model_stream.0" => {
            let mid = param(ctx, "model_id");
            if let Some(model) = state.get_model(mid) {
                check_model_access(state, mid, &model, &sec)?;
            }
            let mut result =
                crate::ml_runtime::predict_model_http(state, engine.ml_runtime(), mid, &body)?;
            if let Some(obj) = result.as_object_mut() {
                obj.insert("model_id".to_owned(), json!(mid));
                obj.insert("served_by_node".to_owned(), json!(info.name));
                if op.ends_with("stream.0") {
                    obj.insert("stream".to_owned(), json!(true));
                }
            }
            ok_json_value(StatusCode::OK, result)
        }
        "ml.chunk_model.0" | "ml.upload_chunk.0" => {
            let mid = param(ctx, "model_id");
            let chunk_num = param(ctx, "chunk_number");
            let total = {
                let mut chunks = state.chunks.write().map_err(|_| QuorixError::Internal {
                    reason: "chunks lock poisoned".to_owned(),
                    caused_by: None,
                })?;
                let entry = chunks.entry(mid.to_owned()).or_default();
                entry.insert(chunk_num.to_owned(), ctx.effective_body.len());
                entry.len()
            };
            if let Ok(mut guard) = state.models.write()
                && let Some(model) = guard.get_mut(mid)
                && let Some(obj) = model.as_object_mut()
            {
                obj.insert("total_chunks".to_owned(), json!(total));
            }
            ok_json_value(
                StatusCode::OK,
                json!({ "status": "Uploaded", "model_id": mid, "chunk_number": chunk_num }),
            )
        }

        // --- Controllers ---
        "ml.create_controller.0" | "ml.update_controller.0" => {
            let mid = param(ctx, "model_id");
            let mut rec = body;
            if let Some(obj) = rec.as_object_mut() {
                obj.insert("model_id".to_owned(), json!(mid));
                obj.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            if let Ok(mut g) = state.controllers.write() {
                g.insert(mid.to_owned(), rec);
            }
            ok_json_value(
                StatusCode::OK,
                json!({
                    "model_id": mid,
                    "status": if op.starts_with("ml.create") { "Created" } else { "Updated" }
                }),
            )
        }
        "ml.get_controller.0" => {
            let mid = param(ctx, "model_id");
            let ctrl = state
                .controllers
                .read()
                .ok()
                .and_then(|g| g.get(mid).cloned())
                .ok_or_else(|| not_found("controller", mid))?;
            ok_json_value(StatusCode::OK, ctrl)
        }
        "ml.delete_controller.0" => {
            let mid = param(ctx, "model_id");
            let mut guard = state
                .controllers
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "controllers lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            guard
                .remove(mid)
                .ok_or_else(|| not_found("controller", mid))?;
            ok_json_value(StatusCode::OK, json!({ "_id": mid, "result": "deleted" }))
        }

        // --- Tasks ---
        "ml.search_tasks.0" | "ml.search_tasks.1" => {
            let items: Vec<Value> = state
                .tasks
                .read()
                .map(|g| g.values().cloned().collect())
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, search_hits_envelope(items, "task_id"))
        }
        "ml.get_task.0" => {
            let tid = param(ctx, "task_id");
            let task = state
                .tasks
                .read()
                .ok()
                .and_then(|g| g.get(tid).cloned())
                .ok_or_else(|| not_found("task", tid))?;
            ok_json_value(StatusCode::OK, task)
        }
        "ml.delete_task.0" => {
            let tid = param(ctx, "task_id");
            let mut guard = state.tasks.write().map_err(|_| QuorixError::Internal {
                reason: "tasks lock poisoned".to_owned(),
                caused_by: None,
            })?;
            guard.remove(tid).ok_or_else(|| not_found("task", tid))?;
            ok_json_value(StatusCode::OK, json!({ "_id": tid, "result": "deleted" }))
        }

        // --- Tools ---
        "ml.get_all_tools.0" => ok_json_value(StatusCode::OK, Value::Array(builtin_tools())),
        "ml.get_tool.0" => {
            let name = param(ctx, "tool_name");
            let tool = builtin_tools()
                .into_iter()
                .find(|t| t.get("name").and_then(Value::as_str) == Some(name))
                .ok_or_else(|| not_found("tool", name))?;
            ok_json_value(StatusCode::OK, tool)
        }
        "ml.execute_tool.0" => {
            let name = param(ctx, "tool_name");
            Err(QuorixError::Typed {
                status: 501,
                error_type: "not_implemented_exception".to_owned(),
                reason: format!("ML tool execution [{name}] is not implemented"),
                caused_by: None,
            })
        }

        // --- Agents ---
        "ml.register_agents.0" => {
            let aid = state.next_id("agent");
            let now = now_ms();
            let mut rec = body;
            if let Some(obj) = rec.as_object_mut() {
                obj.insert("agent_id".to_owned(), json!(aid));
                obj.insert("created_time".to_owned(), json!(now));
                obj.insert("last_updated_time".to_owned(), json!(now));
            }
            if let Ok(mut g) = state.agents.write() {
                g.insert(aid.clone(), rec);
            }
            ok_json_value(StatusCode::OK, json!({ "agent_id": aid }))
        }
        "ml.search_agents.0" | "ml.search_agents.1" => {
            let items: Vec<Value> = state
                .agents
                .read()
                .map(|g| g.values().cloned().collect())
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, search_hits_envelope(items, "agent_id"))
        }
        "ml.get_agent.0" => {
            let aid = param(ctx, "agent_id");
            let agent = state
                .agents
                .read()
                .ok()
                .and_then(|g| g.get(aid).cloned())
                .ok_or_else(|| not_found("agent", aid))?;
            ok_json_value(StatusCode::OK, agent)
        }
        "ml.delete_agent.0" => {
            let aid = param(ctx, "agent_id");
            let mut guard = state.agents.write().map_err(|_| QuorixError::Internal {
                reason: "agents lock poisoned".to_owned(),
                caused_by: None,
            })?;
            guard.remove(aid).ok_or_else(|| not_found("agent", aid))?;
            ok_json_value(StatusCode::OK, json!({ "_id": aid, "result": "deleted" }))
        }
        "ml.execute_agent.0" | "ml.execute_agent_stream.0" => {
            let aid = param(ctx, "agent_id");
            let exists = state
                .agents
                .read()
                .ok()
                .is_some_and(|g| g.contains_key(aid));
            if !exists {
                return Err(not_found("agent", aid));
            }
            Err(QuorixError::Typed {
                status: 501,
                error_type: "not_implemented_exception".to_owned(),
                reason: format!("ML agent execution [{aid}] is not implemented"),
                caused_by: None,
            })
        }

        // --- Conversational Memory, Messages, Traces ---
        "ml.get_all_memories.0" => {
            let list: Vec<Value> = state
                .memories
                .read()
                .map(|g| g.values().cloned().collect())
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, json!({ "memories": list }))
        }
        "ml.create_memory.0" => {
            let mem_id = state.next_id("mem");
            let now = now_ms();
            let rec = json!({
                "memory_id": mem_id,
                "name": body.get("name").and_then(Value::as_str).unwrap_or("conversation"),
                "user": sec.principal.username,
                "create_time": now,
                "updated_time": now
            });
            if let Ok(mut g) = state.memories.write() {
                g.insert(mem_id.clone(), rec);
            }
            ok_json_value(StatusCode::OK, json!({ "memory_id": mem_id }))
        }
        "ml.search_memory.0" | "ml.search_memory.1" => {
            let items: Vec<Value> = state
                .memories
                .read()
                .map(|g| g.values().cloned().collect())
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, search_hits_envelope(items, "memory_id"))
        }
        "ml.get_memory.0" => {
            let mem_id = param(ctx, "memory_id");
            let mem = state
                .memories
                .read()
                .ok()
                .and_then(|g| g.get(mem_id).cloned())
                .ok_or_else(|| not_found("memory", mem_id))?;
            ok_json_value(StatusCode::OK, mem)
        }
        "ml.update_memory.0" => {
            let mem_id = param(ctx, "memory_id");
            let mut guard = state.memories.write().map_err(|_| QuorixError::Internal {
                reason: "memories lock poisoned".to_owned(),
                caused_by: None,
            })?;
            let mem = guard
                .get_mut(mem_id)
                .ok_or_else(|| not_found("memory", mem_id))?;
            if let Some(dst) = mem.as_object_mut()
                && let Some(src) = body.as_object()
            {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
                dst.insert("updated_time".to_owned(), json!(now_ms()));
            }
            ok_json_value(StatusCode::OK, json!({ "success": true }))
        }
        "ml.delete_memory.0" => {
            let mem_id = param(ctx, "memory_id");
            let mut guard = state.memories.write().map_err(|_| QuorixError::Internal {
                reason: "memories lock poisoned".to_owned(),
                caused_by: None,
            })?;
            guard
                .remove(mem_id)
                .ok_or_else(|| not_found("memory", mem_id))?;
            ok_json_value(StatusCode::OK, json!({ "success": true }))
        }
        "ml.create_message.0" => {
            let mem_id = param(ctx, "memory_id");
            let msg_id = state.next_id("msg");
            let now = now_ms();
            let mut rec = body;
            if let Some(obj) = rec.as_object_mut() {
                obj.insert("message_id".to_owned(), json!(msg_id));
                obj.insert("memory_id".to_owned(), json!(mem_id));
                obj.insert("create_time".to_owned(), json!(now));
                obj.insert("updated_time".to_owned(), json!(now));
            }
            if let Ok(mut g) = state.messages.write() {
                g.insert(msg_id.clone(), rec);
            }
            ok_json_value(StatusCode::OK, json!({ "message_id": msg_id }))
        }
        "ml.get_all_messages.0" => {
            let mem_id = param(ctx, "memory_id");
            let list: Vec<Value> = state
                .messages
                .read()
                .map(|g| {
                    g.values()
                        .filter(|m| m.get("memory_id").and_then(Value::as_str) == Some(mem_id))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, json!({ "messages": list }))
        }
        "ml.search_message.0" | "ml.search_message.1" => {
            let mem_id = param(ctx, "memory_id");
            let items: Vec<Value> = state
                .messages
                .read()
                .map(|g| {
                    g.values()
                        .filter(|m| m.get("memory_id").and_then(Value::as_str) == Some(mem_id))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, search_hits_envelope(items, "message_id"))
        }
        "ml.get_message.0" => {
            let msg_id = param(ctx, "message_id");
            let msg = state
                .messages
                .read()
                .ok()
                .and_then(|g| g.get(msg_id).cloned())
                .ok_or_else(|| not_found("message", msg_id))?;
            ok_json_value(StatusCode::OK, msg)
        }
        "ml.update_message.0" => {
            let msg_id = param(ctx, "message_id");
            let mut guard = state.messages.write().map_err(|_| QuorixError::Internal {
                reason: "messages lock poisoned".to_owned(),
                caused_by: None,
            })?;
            let msg = guard
                .get_mut(msg_id)
                .ok_or_else(|| not_found("message", msg_id))?;
            if let Some(dst) = msg.as_object_mut()
                && let Some(src) = body.as_object()
            {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
                dst.insert("updated_time".to_owned(), json!(now_ms()));
            }
            ok_json_value(StatusCode::OK, json!({ "success": true }))
        }
        "ml.get_message_traces.0" => {
            let msg_id = param(ctx, "message_id");
            let traces = state
                .traces
                .read()
                .map(|g| g.get(msg_id).cloned().unwrap_or_default())
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, json!({ "traces": traces }))
        }

        // --- Agentic Memory Containers ---
        "ml.create_memory_container.0" => {
            let mcid = state.next_id("mc");
            let now = now_ms();
            let mut rec = body;
            if let Some(obj) = rec.as_object_mut() {
                obj.insert("memory_container_id".to_owned(), json!(mcid));
                obj.insert("created_time".to_owned(), json!(now));
                obj.insert("last_updated_time".to_owned(), json!(now));
            }
            if let Ok(mut g) = state.memory_containers.write() {
                g.insert(mcid.clone(), rec);
            }
            ok_json_value(
                StatusCode::OK,
                json!({ "memory_container_id": mcid, "status": "created" }),
            )
        }
        "ml.search_memory_container.0" | "ml.search_memory_container.1" => {
            let items: Vec<Value> = state
                .memory_containers
                .read()
                .map(|g| g.values().cloned().collect())
                .unwrap_or_default();
            ok_json_value(
                StatusCode::OK,
                search_hits_envelope(items, "memory_container_id"),
            )
        }
        "ml.get_memory_container.0" => {
            let mcid = param(ctx, "memory_container_id");
            let mc = state
                .memory_containers
                .read()
                .ok()
                .and_then(|g| g.get(mcid).cloned())
                .ok_or_else(|| not_found("memory_container", mcid))?;
            ok_json_value(StatusCode::OK, mc)
        }
        "ml.update_memory_container.0" => {
            let mcid = param(ctx, "memory_container_id");
            let mut guard = state
                .memory_containers
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "memory_containers lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            let mc = guard
                .get_mut(mcid)
                .ok_or_else(|| not_found("memory_container", mcid))?;
            if let Some(dst) = mc.as_object_mut()
                && let Some(src) = body.as_object()
            {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
                dst.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            ok_json_value(
                StatusCode::OK,
                json!({ "memory_container_id": mcid, "status": "updated" }),
            )
        }
        "ml.delete_memory_container.0" => {
            let mcid = param(ctx, "memory_container_id");
            let mut guard = state
                .memory_containers
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "memory_containers lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            guard
                .remove(mcid)
                .ok_or_else(|| not_found("memory_container", mcid))?;
            ok_json_value(StatusCode::OK, json!({ "_id": mcid, "result": "deleted" }))
        }
        "ml.add_agentic_memory.0" | "ml.create_memory_container_session.0" => {
            let mcid = param(ctx, "memory_container_id");
            let memory_type = if op.ends_with("session.0") {
                "sessions".to_owned()
            } else {
                body.get("memory_type")
                    .and_then(Value::as_str)
                    .unwrap_or("working")
                    .to_owned()
            };
            let id = state.next_id("am");
            let key = format!("{mcid}:{memory_type}:{id}");
            let mut rec = body;
            if let Some(obj) = rec.as_object_mut() {
                obj.insert("id".to_owned(), json!(id));
                obj.insert("memory_container_id".to_owned(), json!(mcid));
                obj.insert("memory_type".to_owned(), json!(memory_type));
                obj.insert("created_time".to_owned(), json!(now_ms()));
            }
            if let Ok(mut g) = state.agentic_memories.write() {
                g.insert(key, rec);
            }
            ok_json_value(
                StatusCode::OK,
                json!({ "id": id, "memory_type": memory_type }),
            )
        }
        "ml.search_agentic_memory.0" => {
            let mcid = param(ctx, "memory_container_id");
            let mtype = param(ctx, "type");
            let prefix = format!("{mcid}:{mtype}:");
            let items: Vec<Value> = state
                .agentic_memories
                .read()
                .map(|g| {
                    g.iter()
                        .filter(|(k, _)| k.starts_with(&prefix))
                        .map(|(_, v)| v.clone())
                        .collect()
                })
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, search_hits_envelope(items, "id"))
        }
        "ml.get_agentic_memory.0" => {
            let key = format!(
                "{}:{}:{}",
                param(ctx, "memory_container_id"),
                param(ctx, "type"),
                param(ctx, "id")
            );
            let entry = state
                .agentic_memories
                .read()
                .ok()
                .and_then(|g| g.get(&key).cloned())
                .ok_or_else(|| not_found("agentic_memory", &key))?;
            ok_json_value(StatusCode::OK, entry)
        }
        "ml.update_agentic_memory.0" => {
            let key = format!(
                "{}:{}:{}",
                param(ctx, "memory_container_id"),
                param(ctx, "type"),
                param(ctx, "id")
            );
            let mut guard = state
                .agentic_memories
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "agentic_memories lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            let entry = guard
                .get_mut(&key)
                .ok_or_else(|| not_found("agentic_memory", &key))?;
            if let Some(dst) = entry.as_object_mut()
                && let Some(src) = body.as_object()
            {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
                dst.insert("last_updated_time".to_owned(), json!(now_ms()));
            }
            ok_json_value(StatusCode::OK, json!({ "result": "updated" }))
        }
        "ml.delete_agentic_memory.0" => {
            let key = format!(
                "{}:{}:{}",
                param(ctx, "memory_container_id"),
                param(ctx, "type"),
                param(ctx, "id")
            );
            let mut guard = state
                .agentic_memories
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "agentic_memories lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            guard
                .remove(&key)
                .ok_or_else(|| not_found("agentic_memory", &key))?;
            ok_json_value(StatusCode::OK, json!({ "result": "deleted" }))
        }
        "ml.delete_agentic_memory_query.0" => {
            let prefix = format!(
                "{}:{}:",
                param(ctx, "memory_container_id"),
                param(ctx, "type")
            );
            let mut deleted = 0usize;
            if let Ok(mut guard) = state.agentic_memories.write() {
                let keys: Vec<String> = guard
                    .keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                deleted = keys.len();
                for k in keys {
                    guard.remove(&k);
                }
            }
            ok_json_value(StatusCode::OK, json!({ "deleted": deleted }))
        }

        // --- Profile ---
        "ml.get_profile.0" => {
            let models: Map<String, Value> = state
                .models
                .read()
                .map(|g| {
                    g.iter()
                        .filter(|(_, m)| is_model_accessible(state, m, &sec))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect()
                })
                .unwrap_or_default();
            let tasks = state.tasks.read().map(|g| g.clone()).unwrap_or_default();
            ok_json_value(StatusCode::OK, json!({ "models": models, "tasks": tasks }))
        }
        "ml.get_profile_models.0" => {
            let models: Map<String, Value> = state
                .models
                .read()
                .map(|g| {
                    g.iter()
                        .filter(|(_, m)| is_model_accessible(state, m, &sec))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect()
                })
                .unwrap_or_default();
            ok_json_value(StatusCode::OK, json!({ "models": models }))
        }
        "ml.get_profile_models.1" => {
            let mid = param(ctx, "model_id");
            let mut map = Map::new();
            if let Some(m) = state.models.read().ok().and_then(|g| g.get(mid).cloned()) {
                check_model_access(state, mid, &m, &sec)?;
                map.insert(mid.to_owned(), m);
            }
            ok_json_value(StatusCode::OK, json!({ "models": map }))
        }
        "ml.get_profile_tasks.0" => ok_json_value(
            StatusCode::OK,
            json!({ "tasks": state.tasks.read().map(|g| g.clone()).unwrap_or_default() }),
        ),
        "ml.get_profile_tasks.1" => {
            let tid = param(ctx, "task_id");
            let mut map = Map::new();
            if let Some(t) = state.tasks.read().ok().and_then(|g| g.get(tid).cloned()) {
                map.insert(tid.to_owned(), t);
            }
            ok_json_value(StatusCode::OK, json!({ "tasks": map }))
        }

        // --- Stats ---
        "ml.get_stats.0" | "ml.get_stats.2" => {
            ok_json_value(StatusCode::OK, stats_payload(state, info, None))
        }
        "ml.get_stats.1" | "ml.get_stats.3" => {
            let stat = param(ctx, "stat");
            ok_json_value(StatusCode::OK, stats_payload(state, info, Some(stat)))
        }

        _ => Err(QuorixError::IllegalArgument {
            reason: format!("Unsupported ML operation [{op}]"),
        }),
    }
}
