//! Thread-safe OpenSearch security configuration store, audit log, RFC 6902 JSON Patch engine,
//! and optional metadata persistence hook.
//!
//! Every mutating operation applies atomically under a write lock, invokes the optional
//! persistence hook, increments `security_epoch`, and synchronously appends a structured
//! [`SecurityAuditEvent`].

use std::collections::BTreeMap;
use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll, Waker};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_common::{
    ClusterStateDelta, LeaderStamp, MetadataStore, QuorixError, QuorixResult, SystemClock,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::audit::{AuditError, AuditLogger};
use crate::auth_cache::{
    AuthCacheStats, DEFAULT_AUTH_CACHE_MAX_ENTRIES, DEFAULT_AUTH_CACHE_TTL_MINUTES, HmacAuthCache,
    HmacAuthCacheConfig,
};
use crate::dls::compute_effective_dls;
use crate::password::{PasswordAlgorithm, hash_password, sha256_digest};
use crate::policy::UserAccess;
use crate::rbac::{
    ActionGroupRegistry, IndexPermission, RbacEvaluator, RoleDefinition, RoleMapping, UserIdentity,
};
use crate::static_config::{
    first_immutable_change, immutable_reason, overlay_static, remove_static,
};

/// Cluster name until the server sets the configured one.
const DEFAULT_CLUSTER_NAME: &str = "opensearch";

/// Name of the administrator created by [`SecurityConfigStore::bootstrap_initial_admin`].
pub const INITIAL_ADMIN_USER: &str = "admin";

/// Principal recorded in audit events for the initial administrator bootstrap.
const BOOTSTRAP_PRINCIPAL: &str = "quorix-bootstrap";

/// Minimum accepted length of the initial administrator password.
pub const MIN_INITIAL_ADMIN_PASSWORD_LEN: usize = 8;

/// Passwords rejected regardless of other rules (compared case-insensitively).
const COMMON_PASSWORDS: &[&str] = &[
    "password",
    "admin",
    "administrator",
    "opensearch",
    "quorix",
    "changeme",
    "12345678",
    "123456789",
    "qwertyui",
    "qwerty123",
    "letmein",
    "welcome1",
];

/// Validates the strength of an initial administrator password.
///
/// Requires at least [`MIN_INITIAL_ADMIN_PASSWORD_LEN`] characters, at least three of the four
/// character classes (lowercase, uppercase, digit, other) and rejects well-known passwords.
pub fn validate_initial_admin_password(password: &str) -> Result<(), SecurityConfigError> {
    let weak = |why: &str| SecurityConfigError::InvalidResource {
        reason: format!("initial admin password is too weak: {why}"),
    };
    if password.chars().count() < MIN_INITIAL_ADMIN_PASSWORD_LEN {
        return Err(weak(&format!(
            "it must have at least {MIN_INITIAL_ADMIN_PASSWORD_LEN} characters"
        )));
    }
    let lowered = password.to_lowercase();
    if COMMON_PASSWORDS.iter().any(|common| lowered == *common) {
        return Err(weak("it is a commonly used password"));
    }
    let classes = [
        password.chars().any(|c| c.is_lowercase()),
        password.chars().any(|c| c.is_uppercase()),
        password.chars().any(|c| c.is_ascii_digit()),
        password.chars().any(|c| !c.is_alphanumeric()),
    ]
    .into_iter()
    .filter(|present| *present)
    .count();
    if classes < 3 {
        return Err(weak(
            "it must mix at least three of: lowercase, uppercase, digits, symbols",
        ));
    }
    Ok(())
}

fn ensure_list_member(doc: &mut Value, field: &str, member: &str) {
    if let Some(map) = doc.as_object_mut() {
        let entry = map
            .entry(field.to_owned())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Some(list) = entry.as_array_mut() {
            if !list.iter().any(|v| v.as_str() == Some(member)) {
                list.push(Value::String(member.to_owned()));
            }
        } else {
            *entry = json!([member]);
        }
    }
}

/// Default principal used when a request carries no explicit security principal.
pub const DEFAULT_PRINCIPAL: &str = "admin";

/// Canonical list of all security configuration resource kinds managed by [`SecurityConfigStore`].
pub const SECURITY_CONFIG_RESOURCE_KINDS: &[&str] = &[
    "internalusers",
    "roles",
    "rolesmapping",
    "actiongroups",
    "tenants",
    "securityconfig",
    "audit",
    "allowlist",
    "nodesdn",
    "distinguishednames",
    "authtoken",
    "account",
    "permissionsinfo",
    "authinfo",
    "cache",
    "certificates",
    "health",
    "migrate",
    "validate",
    "dashboardsinfo",
    "tenantinfo",
    "sslinfo",
    "resource_sharing",
];

/// Named collection resource kinds stored as JSON object maps (`id -> definition`).
pub const SECURITY_CONFIG_COLLECTION_KINDS: &[&str] = &[
    "internalusers",
    "roles",
    "rolesmapping",
    "actiongroups",
    "tenants",
    "nodesdn",
    "distinguishednames",
];

/// Structured audit event appended synchronously on every security configuration mutation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityAuditEvent {
    /// Unix epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Monotonic `security_epoch` committed by the mutation.
    pub security_epoch: u64,
    /// Authenticated principal that issued the mutation.
    pub principal: String,
    /// Mutation action (`PUT`, `PATCH`, `DELETE`, `POST`, ...).
    pub action: String,
    /// Resource kind (e.g. `"internalusers"`, `"roles"`, `"securityconfig"`).
    pub resource_kind: String,
    /// Resource identifier (`"*"` for collection/singleton operations).
    pub resource_id: String,
    /// Outcome status (`"OK"`, `"CREATED"`, ...).
    pub status: String,
}

/// Summary of one committed mutation passed to the optional persistence hook.
#[derive(Clone, PartialEq)]
pub struct SecurityConfigMutation {
    /// Newly committed `security_epoch`.
    pub security_epoch: u64,
    /// Principal that issued the mutation.
    pub principal: String,
    /// Mutation action.
    pub action: String,
    /// Resource kind.
    pub resource_kind: String,
    /// Resource identifier.
    pub resource_id: String,
    /// Mutation status.
    pub status: String,
    /// New resource/configuration value, if any (`None` for deletes/operations).
    pub value: Option<Value>,
}

impl fmt::Debug for SecurityConfigMutation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecurityConfigMutation")
            .field("security_epoch", &self.security_epoch)
            .field("principal", &self.principal)
            .field("action", &self.action)
            .field("resource_kind", &self.resource_kind)
            .field("resource_id", &self.resource_id)
            .field("status", &self.status)
            .field("value_present", &self.value.is_some())
            .finish()
    }
}

/// Callback invoked synchronously after each committed mutation.
pub type SecurityAuditCallback = Arc<dyn Fn(&SecurityAuditEvent) + Send + Sync>;

/// Optional persistence callback invoked atomically before state commit (e.g. Raft delta append).
pub type SecurityConfigPersistenceHook =
    Arc<dyn Fn(&SecurityConfigMutation) -> QuorixResult<()> + Send + Sync>;

/// Durable state sink invoked before a mutation is committed in memory.
///
/// Receives the committed `security_epoch` and, when a resource kind changed, its canonical kind
/// name together with the complete post-mutation value of that kind (`None` for epoch-only
/// operations). A returned error aborts the mutation and leaves the in-memory state untouched.
pub type SecurityStatePersister =
    Arc<dyn Fn(u64, Option<(&str, &Value)>) -> QuorixResult<()> + Send + Sync>;

/// One configuration entry read from the committed metadata store.
#[derive(Clone, PartialEq)]
pub struct CommittedSecurityEntry {
    /// Entry id (`_epoch` or canonical resource kind).
    pub id: String,
    /// Raw JSON envelope stored in the metadata state.
    pub raw: String,
    /// Epoch carried by the envelope.
    pub doc_epoch: u64,
    /// Parsed resource object (`None` for the `_epoch` entry).
    pub value: Option<Value>,
}

impl fmt::Debug for CommittedSecurityEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommittedSecurityEntry")
            .field("id", &self.id)
            .field("doc_epoch", &self.doc_epoch)
            .field("raw_len", &self.raw.len())
            .field("value_present", &self.value.is_some())
            .finish()
    }
}

/// Snapshot of committed security configuration entries at one metadata state version.
#[derive(Debug, Clone, PartialEq)]
pub struct CommittedSecurityState {
    /// Metadata state version carrying this batch.
    pub state_version: u64,
    /// Cluster-level epoch field.
    pub state_epoch: u64,
    /// Changed or loaded entries.
    pub entries: Vec<CommittedSecurityEntry>,
    /// Canonical resource kinds removed from the replicated state (reset to defaults).
    pub removed: Vec<String>,
}

/// Durable sink and leader synchronization hooks for [`SecurityConfigStore`].
pub trait SecurityStateSink: Send + Sync {
    /// Writes the JSON envelope `raw` for `id` (`_epoch` or canonical resource kind) and returns
    /// the committed metadata state version when known.
    fn persist_entry(
        &self,
        id: &str,
        raw: &str,
        epoch: u64,
        change: Option<(&str, &Value)>,
    ) -> QuorixResult<Option<u64>>;

    /// Like [`Self::persist_entry`], refusing before append if the committed leader no longer
    /// matches `expected_leader`.
    fn persist_entry_with_leader(
        &self,
        id: &str,
        raw: &str,
        epoch: u64,
        change: Option<(&str, &Value)>,
        _expected_leader: Option<LeaderStamp>,
    ) -> QuorixResult<Option<u64>> {
        self.persist_entry(id, raw, epoch, change)
    }

    /// Waits until committed state on this leader is applied locally.
    fn wait_caught_up(&self) -> QuorixResult<()> {
        Ok(())
    }

    /// Like [`Self::wait_caught_up`], returning the committed leader stamp when known.
    fn wait_caught_up_stamp(&self) -> QuorixResult<Option<LeaderStamp>> {
        self.wait_caught_up().map(|()| None)
    }

    /// Commits a leader-only barrier entry after an unknown commit outcome.
    fn leader_fence(&self) -> QuorixResult<()> {
        Ok(())
    }

    /// Returns all committed entries currently applied in the metadata store.
    fn committed_batch(&self) -> QuorixResult<Option<CommittedSecurityState>> {
        Ok(None)
    }
}

struct FnStateSink(SecurityStatePersister);

impl SecurityStateSink for FnStateSink {
    fn persist_entry(
        &self,
        _id: &str,
        _raw: &str,
        epoch: u64,
        change: Option<(&str, &Value)>,
    ) -> QuorixResult<Option<u64>> {
        (self.0)(epoch, change).map(|()| None)
    }
}

const EPOCH_ENTRY_ID: &str = "_epoch";

fn user_string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn build_envelope_json(epoch: u64, change: Option<(&str, &Value)>) -> (String, String) {
    let (id, value) = match change {
        Some((kind, value)) => (kind.to_owned(), value.clone()),
        None => (EPOCH_ENTRY_ID.to_owned(), Value::Null),
    };
    let mut doc = Map::new();
    doc.insert("epoch".to_owned(), Value::from(epoch));
    doc.insert("value".to_owned(), value);
    (id, Value::Object(doc).to_string())
}

fn is_unknown_commit_error(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Timeout { .. }
            | QuorixError::ServiceUnavailable { .. }
            | QuorixError::Io { .. }
    )
}

fn map_store_error(err: QuorixError) -> SecurityConfigError {
    match err {
        QuorixError::NotLeader { .. }
        | QuorixError::ClusterManagerNotDiscovered { .. }
        | QuorixError::ServiceUnavailable { .. }
        | QuorixError::Timeout { .. }
        | QuorixError::Io { .. } => SecurityConfigError::Unavailable(err.to_string()),
        other => SecurityConfigError::Persistence(other.to_string()),
    }
}

struct PreparedMutation {
    state_update: Option<(String, Value)>,
    persisted_change: Option<(String, Value)>,
    next_epoch: u64,
    event: SecurityAuditEvent,
    mutation: SecurityConfigMutation,
    outcome: SecurityMutationOutcome,
}

/// Result of one committed security configuration mutation.
#[derive(Debug, Clone, PartialEq)]
pub struct SecurityMutationOutcome {
    /// `true` when a named resource was newly created.
    pub created: bool,
    /// Committed `security_epoch`.
    pub security_epoch: u64,
    /// New resource or configuration value (sanitized), if any.
    pub value: Option<Value>,
    /// Synchronously recorded audit event.
    pub audit_event: SecurityAuditEvent,
}

/// Errors returned by [`SecurityConfigStore`] and the RFC 6902 JSON Patch engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecurityConfigError {
    /// Requested resource does not exist.
    NotFound {
        /// Resource kind.
        resource_kind: String,
        /// Resource identifier.
        resource_id: String,
    },
    /// Resource payload is malformed.
    InvalidResource {
        /// Human-readable reason.
        reason: String,
    },
    /// RFC 6902 patch operation failed; no state was modified.
    InvalidPatch(JsonPatchError),
    /// The resource is static or reserved and cannot be changed or deleted.
    Immutable {
        /// Human-readable reason.
        reason: String,
    },
    /// Password hashing failed.
    PasswordHashing(String),
    /// Persistence hook or metadata store failed.
    Persistence(String),
    /// The metadata store is temporarily unavailable or leadership changed; safe to retry.
    Unavailable(String),
    /// Audit logger rejected or failed to durably persist an audit record (fail-closed).
    Audit(AuditError),
}

impl SecurityConfigError {
    /// Maps this error to the equivalent [`QuorixError`].
    #[must_use]
    pub fn to_quorix_error(&self) -> QuorixError {
        match self {
            Self::NotFound {
                resource_kind,
                resource_id,
            } => QuorixError::ResourceNotFound {
                resource_type: resource_kind.clone(),
                resource_id: resource_id.clone(),
                reason: format!("{resource_kind} [{resource_id}] not found"),
            },
            Self::InvalidResource { reason } => QuorixError::IllegalArgument {
                reason: reason.clone(),
            },
            Self::InvalidPatch(err) => QuorixError::IllegalArgument {
                reason: err.to_string(),
            },
            Self::Immutable { reason } => QuorixError::Forbidden {
                reason: reason.clone(),
            },
            Self::PasswordHashing(reason) => QuorixError::Internal {
                reason: reason.clone(),
                caused_by: None,
            },
            Self::Persistence(reason) => QuorixError::Internal {
                reason: reason.clone(),
                caused_by: None,
            },
            Self::Unavailable(reason) => QuorixError::ServiceUnavailable {
                reason: reason.clone(),
            },
            Self::Audit(err) => err.to_quorix_error(),
        }
    }
}

impl fmt::Display for SecurityConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound {
                resource_kind,
                resource_id,
            } => write!(f, "{resource_kind} [{resource_id}] not found"),
            Self::InvalidResource { reason } | Self::Immutable { reason } => f.write_str(reason),
            Self::InvalidPatch(err) => write!(f, "invalid JSON patch: {err}"),
            Self::PasswordHashing(reason) => write!(f, "password hashing failed: {reason}"),
            Self::Persistence(reason) => write!(f, "security config persistence failed: {reason}"),
            Self::Unavailable(reason) => write!(f, "security config store unavailable: {reason}"),
            Self::Audit(err) => write!(f, "security audit persistence failed: {err}"),
        }
    }
}

impl std::error::Error for SecurityConfigError {}

impl From<SecurityConfigError> for QuorixError {
    fn from(value: SecurityConfigError) -> Self {
        value.to_quorix_error()
    }
}

impl From<JsonPatchError> for SecurityConfigError {
    fn from(value: JsonPatchError) -> Self {
        Self::InvalidPatch(value)
    }
}

/// Error returned by [`apply_json_patch`] when any RFC 6902 operation fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonPatchError {
    /// Zero-based index of the failing operation, if applicable.
    pub op_index: Option<usize>,
    /// Human-readable failure reason.
    pub reason: String,
}

impl JsonPatchError {
    fn new(op_index: usize, reason: impl Into<String>) -> Self {
        Self {
            op_index: Some(op_index),
            reason: reason.into(),
        }
    }

    fn global(reason: impl Into<String>) -> Self {
        Self {
            op_index: None,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for JsonPatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.op_index {
            Some(index) => write!(f, "operation {index}: {}", self.reason),
            None => f.write_str(&self.reason),
        }
    }
}

impl std::error::Error for JsonPatchError {}

fn now_epoch_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Maps an alias resource kind to its canonical storage key.
#[must_use]
pub const fn canonical_resource_kind(kind: &str) -> &str {
    match kind.as_bytes() {
        b"distinguishednames" => "nodesdn",
        _ => kind,
    }
}

/// Returns `true` when `kind` is a named collection resource.
#[must_use]
pub fn is_collection_kind(kind: &str) -> bool {
    SECURITY_CONFIG_COLLECTION_KINDS.contains(&canonical_resource_kind(kind))
}

fn default_security_config() -> Value {
    json!({
        "dynamic": {
            "hosts": { "allow_unsafe_democertificates": false },
            "authc": {},
            "authz": {},
            "http": { "anonymous_auth_enabled": false },
            "kibana": {
                "multitenancy_enabled": true,
                "private_tenant_enabled": true,
                "default_tenant": ""
            },
            "do_not_fail_on_forbidden": false
        }
    })
}

fn default_audit_config() -> Value {
    json!({
        "enabled": false,
        "overflow_policy": "drop_with_metric",
        "audit": {
            "enable_rest": false,
            "disabled_rest_categories": ["AUTHENTICATED", "GRANTED_PRIVILEGES"],
            "enable_transport": false,
            "disabled_transport_categories": ["AUTHENTICATED", "GRANTED_PRIVILEGES"],
            "resolve_indices": true,
            "resolve_backends": true,
            "ignore_users": [],
            "ignore_requests": []
        },
        "compliance": {
            "enabled": false,
            "internal_config": true,
            "external_config": false,
            "read_metadata_only": true,
            "read_watched_fields": {},
            "read_ignore_users": [],
            "write_metadata_only": true,
            "write_log_diffs": false,
            "write_watched_indices": [],
            "write_ignore_users": [],
            "write_ignore_requests": []
        }
    })
}

fn default_allowlist() -> Value {
    json!({
        "enabled": false,
        "requests": {}
    })
}

fn default_tenancy_config() -> Value {
    json!({
        "enabled": true,
        "allow_private_tenants": true,
        "default_tenant": ""
    })
}

fn default_resource_value(kind: &str) -> Value {
    match canonical_resource_kind(kind) {
        "internalusers" | "roles" | "rolesmapping" | "actiongroups" | "tenants" | "nodesdn" => {
            json!({})
        }
        "securityconfig" => default_security_config(),
        "audit" => default_audit_config(),
        "allowlist" => default_allowlist(),
        "tenancy" => default_tenancy_config(),
        "resource_sharing" => json!({"enabled": false}),
        _ => json!({}),
    }
}

#[derive(Debug, Clone)]
struct ConfigState {
    resources: BTreeMap<String, Value>,
    versions: BTreeMap<String, (u64, Option<String>)>,
    cache_gen: u64,
}

impl ConfigState {
    fn new() -> Self {
        let mut resources = BTreeMap::new();
        for kind in SECURITY_CONFIG_RESOURCE_KINDS {
            resources.insert(
                canonical_resource_kind(kind).to_owned(),
                default_resource_value(kind),
            );
        }
        resources.insert("tenancy".to_owned(), default_tenancy_config());
        Self {
            resources,
            versions: BTreeMap::new(),
            cache_gen: 0,
        }
    }

    fn get(&self, kind: &str) -> Value {
        let key = canonical_resource_kind(kind);
        self.resources
            .get(key)
            .cloned()
            .unwrap_or_else(|| default_resource_value(kind))
    }

    fn get_with_static(&self, kind: &str) -> Value {
        let mut value = self.get(kind);
        overlay_static(kind, &mut value);
        value
    }
}

/// Thread-safe atomic OpenSearch security configuration store.
pub struct SecurityConfigStore {
    /// Serializes writers and follower updates without blocking reads during commits.
    writer_lock: Mutex<()>,
    /// Set after an unknown commit outcome; cleared once a leader fence entry is applied.
    needs_fence: AtomicBool,
    state: RwLock<ConfigState>,
    security_epoch: AtomicU64,
    cache_gen: AtomicU64,
    audit_log: Mutex<Vec<SecurityAuditEvent>>,
    audit_callback: RwLock<Option<SecurityAuditCallback>>,
    audit_logger: RwLock<Option<Arc<AuditLogger>>>,
    persistence_hook: RwLock<Option<SecurityConfigPersistenceHook>>,
    state_sink: RwLock<Option<Arc<dyn SecurityStateSink>>>,
    metadata_store: RwLock<Option<Arc<dyn MetadataStore>>>,
    /// Cached entries tagged with `cache_gen`, cleared atomically on every state change.
    access_cache: Mutex<(u64, BTreeMap<String, Arc<UserAccess>>)>,
    /// Positive Basic-auth cache keyed by `(security_epoch, cache_gen)` and HMAC-SHA256.
    auth_cache: Arc<HmacAuthCache>,
    cluster_name: RwLock<String>,
}

impl fmt::Debug for SecurityConfigStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecurityConfigStore")
            .field("security_epoch", &self.current_security_epoch())
            .field("audit_events", &self.audit_events().len())
            .finish_non_exhaustive()
    }
}

impl Default for SecurityConfigStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SecurityConfigStore {
    /// Creates a store seeded with empty defaults for all security resource kinds.
    #[must_use]
    pub fn new() -> Self {
        Self {
            writer_lock: Mutex::new(()),
            needs_fence: AtomicBool::new(false),
            state: RwLock::new(ConfigState::new()),
            security_epoch: AtomicU64::new(0),
            cache_gen: AtomicU64::new(0),
            audit_log: Mutex::new(Vec::new()),
            audit_callback: RwLock::new(None),
            audit_logger: RwLock::new(None),
            persistence_hook: RwLock::new(None),
            state_sink: RwLock::new(None),
            metadata_store: RwLock::new(None),
            access_cache: Mutex::new((0, BTreeMap::new())),
            auth_cache: Arc::new(HmacAuthCache::new(
                Arc::new(SystemClock::new()),
                HmacAuthCacheConfig {
                    ttl_ms: DEFAULT_AUTH_CACHE_TTL_MINUTES.saturating_mul(60_000),
                    max_entries: DEFAULT_AUTH_CACHE_MAX_ENTRIES,
                },
            )),
            cluster_name: RwLock::new(DEFAULT_CLUSTER_NAME.to_owned()),
        }
    }

    /// Name of the cluster; the issuer of on-behalf-of tokens.
    #[must_use]
    pub fn cluster_name(&self) -> String {
        self.cluster_name
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Sets the cluster name.
    pub fn set_cluster_name(&self, name: &str) {
        *self.cluster_name.write().unwrap_or_else(|e| e.into_inner()) = name.to_owned();
    }

    /// The `dynamic.on_behalf_of` section of the security configuration.
    #[must_use]
    pub fn on_behalf_of_section(&self) -> Value {
        self.get_raw("securityconfig")
            .pointer("/dynamic/on_behalf_of")
            .cloned()
            .unwrap_or(Value::Null)
    }

    /// Convenience constructor returning an `Arc`-wrapped store.
    #[must_use]
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Returns the current monotonically increasing `security_epoch`.
    #[must_use]
    pub fn current_security_epoch(&self) -> u64 {
        self.security_epoch.load(Ordering::Acquire)
    }

    /// Atomically increments `security_epoch` and advances the cache generation.
    pub fn bump_security_epoch(&self) -> u64 {
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        let next = self
            .security_epoch
            .load(Ordering::Acquire)
            .saturating_add(1);
        self.bump_cache_gen_with_epoch_locked(&mut state, Some(next));
        next
    }

    /// Returns a snapshot of all recorded audit events.
    #[must_use]
    pub fn audit_events(&self) -> Vec<SecurityAuditEvent> {
        self.audit_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Alias for [`Self::audit_events`].
    #[must_use]
    pub fn audit_log(&self) -> Vec<SecurityAuditEvent> {
        self.audit_events()
    }

    /// Drains all recorded audit events.
    pub fn take_audit_events(&self) -> Vec<SecurityAuditEvent> {
        let mut guard = self.audit_log.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    }

    /// Clears all recorded audit events.
    pub fn clear_audit_log(&self) {
        self.audit_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Installs or clears the synchronous audit callback.
    pub fn set_audit_callback(&self, callback: Option<SecurityAuditCallback>) {
        *self
            .audit_callback
            .write()
            .unwrap_or_else(|e| e.into_inner()) = callback;
    }

    /// Builder variant of [`Self::set_audit_callback`].
    #[must_use]
    pub fn with_audit_callback(self, callback: SecurityAuditCallback) -> Self {
        self.set_audit_callback(Some(callback));
        self
    }

    /// Installs or clears the synchronous/overflow-aware [`AuditLogger`].
    pub fn set_audit_logger(&self, audit_logger: Option<Arc<AuditLogger>>) {
        *self.audit_logger.write().unwrap_or_else(|e| e.into_inner()) = audit_logger;
    }

    /// Builder variant of [`Self::set_audit_logger`].
    ///
    /// Administrative security configuration mutations are persisted synchronously to the audit
    /// logger's primary sink before returning `Ok`, failing closed on sink errors.
    #[must_use]
    pub fn with_audit_logger(self, audit_logger: Arc<AuditLogger>) -> Self {
        self.set_audit_logger(Some(audit_logger));
        self
    }

    /// Returns the attached [`AuditLogger`], if any.
    #[must_use]
    pub fn audit_logger(&self) -> Option<Arc<AuditLogger>> {
        self.audit_logger
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Installs or clears the pre-commit persistence hook.
    pub fn set_persistence_hook(&self, hook: Option<SecurityConfigPersistenceHook>) {
        *self
            .persistence_hook
            .write()
            .unwrap_or_else(|e| e.into_inner()) = hook;
    }

    /// Installs or clears the durable state sink (see [`SecurityStatePersister`]).
    pub fn set_state_persister(&self, persister: Option<SecurityStatePersister>) {
        self.set_state_sink(
            persister.map(|p| Arc::new(FnStateSink(p)) as Arc<dyn SecurityStateSink>),
        );
    }

    /// Installs or clears the durable state sink with fencing and snapshot hooks.
    pub fn set_state_sink(&self, sink: Option<Arc<dyn SecurityStateSink>>) {
        *self.state_sink.write().unwrap_or_else(|e| e.into_inner()) = sink;
    }

    /// Replaces the in-memory configuration with previously persisted state.
    ///
    /// Missing kinds are reset to their defaults and recorded entry versions are cleared.
    /// The epoch never moves backwards.
    pub fn restore_state(
        &self,
        resources: BTreeMap<String, Value>,
        epoch: u64,
    ) -> Result<(), SecurityConfigError> {
        let _writer = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        for (kind, value) in &resources {
            if !value.is_object() {
                return Err(SecurityConfigError::InvalidResource {
                    reason: format!("persisted security resource [{kind}] is not a JSON object"),
                });
            }
        }
        let mut next = ConfigState::new();
        next.cache_gen = state.cache_gen;
        for (kind, value) in resources {
            let key = canonical_resource_kind(&kind).to_owned();
            next.resources.insert(key, value);
        }
        *state = next;
        self.bump_cache_gen_with_epoch_locked(&mut state, Some(epoch));
        Ok(())
    }

    /// Checks entry versions, swaps newer entries into memory, records their versions, and
    /// clears `access_cache` atomically under `writer_lock` and `state.write()`.
    pub fn apply_committed_batch(
        &self,
        batch: CommittedSecurityState,
    ) -> Result<(), SecurityConfigError> {
        let _writer = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.apply_committed_batch_unlocked(batch, false)
    }

    /// Returns canonical resource keys whose recorded version exceeds `min_version`.
    #[must_use]
    pub fn versioned_keys_above(&self, min_version: u64) -> Vec<String> {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        state
            .versions
            .iter()
            .filter(|(_, (ver, _))| *ver > min_version)
            .map(|(k, _)| k.clone())
            .collect()
    }

    fn apply_committed_batch_unlocked(
        &self,
        batch: CommittedSecurityState,
        force_reload: bool,
    ) -> Result<(), SecurityConfigError> {
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        let mut to_apply = Vec::new();
        let mut version_only = Vec::new();
        let mut max_epoch = batch.state_epoch;
        for entry in batch.entries {
            let key = canonical_resource_kind(&entry.id).to_owned();
            if !force_reload && let Some((cur_ver, cur_raw)) = state.versions.get(&key) {
                if batch.state_version <= *cur_ver {
                    continue;
                }
                if cur_raw.as_deref() == Some(entry.raw.as_str()) {
                    version_only.push((key, entry.raw));
                    continue;
                }
            }
            if let Some(ref val) = entry.value
                && !val.is_object()
            {
                return Err(SecurityConfigError::InvalidResource {
                    reason: format!(
                        "persisted security resource [{}] is not a JSON object",
                        entry.id
                    ),
                });
            }
            max_epoch = max_epoch.max(entry.doc_epoch);
            to_apply.push((key, entry.raw, entry.value));
        }
        let mut to_remove = Vec::new();
        let mut remove_version_only = Vec::new();
        for id in batch.removed {
            let key = canonical_resource_kind(&id).to_owned();
            if !force_reload
                && let Some((cur_ver, _)) = state.versions.get(&key)
                && batch.state_version <= *cur_ver
            {
                continue;
            }
            let already_default = key != EPOCH_ENTRY_ID
                && state
                    .versions
                    .get(&key)
                    .is_some_and(|(_, raw)| raw.is_none())
                && state.resources.get(&key) == Some(&default_resource_value(&key));
            if already_default {
                remove_version_only.push(key);
            } else {
                to_remove.push(key);
            }
        }
        let current_epoch = self.security_epoch.load(Ordering::Acquire);
        if to_apply.is_empty()
            && to_remove.is_empty()
            && remove_version_only.is_empty()
            && version_only.is_empty()
            && max_epoch <= current_epoch
        {
            return Ok(());
        }
        for (key, raw) in version_only {
            state.versions.insert(key, (batch.state_version, Some(raw)));
        }
        for key in remove_version_only {
            state.versions.insert(key, (batch.state_version, None));
        }
        if to_apply.is_empty() && to_remove.is_empty() && max_epoch <= current_epoch {
            return Ok(());
        }
        for key in to_remove {
            if key == EPOCH_ENTRY_ID {
                state.versions.remove(&key);
            } else {
                state
                    .resources
                    .insert(key.clone(), default_resource_value(&key));
                state.versions.insert(key, (batch.state_version, None));
            }
        }
        for (key, raw, value) in to_apply {
            if let Some(val) = value {
                state.resources.insert(key.clone(), val);
            }
            state.versions.insert(key, (batch.state_version, Some(raw)));
        }
        self.bump_cache_gen_with_epoch_locked(&mut state, Some(max_epoch));
        Ok(())
    }

    /// Atomically returns `(security_epoch, cache_gen)` under the state read lock.
    #[must_use]
    pub fn current_generation(&self) -> (u64, u64) {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        (self.security_epoch.load(Ordering::Acquire), state.cache_gen)
    }

    /// Atomically snapshots `(security_epoch, cache_gen, internalusers[username])`.
    #[must_use]
    pub fn snapshot_internal_user(&self, username: &str) -> (u64, u64, Option<Value>) {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let epoch = self.security_epoch.load(Ordering::Acquire);
        let cache_gen = state.cache_gen;
        let user = state
            .resources
            .get("internalusers")
            .and_then(|users| users.get(username))
            .filter(|value| value.is_object())
            .cloned();
        (epoch, cache_gen, user)
    }

    /// Configures `plugins.security.cache.ttl_minutes` (`0` disables caching and clears entries).
    pub fn set_auth_cache_ttl_minutes(&self, ttl_minutes: u64) {
        self.auth_cache
            .set_ttl_ms(ttl_minutes.saturating_mul(60_000));
    }

    /// Returns a snapshot of the Basic authentication cache stats.
    #[must_use]
    pub fn auth_cache_stats(&self) -> AuthCacheStats {
        self.auth_cache.cache_stats()
    }

    /// Records one slow-path password verification attempt (including dummy checks).
    pub fn record_auth_verification(&self) {
        self.auth_cache.record_verification();
    }

    /// Derives the ephemeral HMAC-SHA256 cache/coalescing key bound to `(epoch, cache_gen)`.
    #[must_use]
    pub fn derive_basic_auth_key(
        &self,
        epoch: u64,
        cache_gen: u64,
        username: &str,
        password: &str,
        stored_hash: Option<&str>,
    ) -> [u8; 32] {
        let (known, digest) = match stored_hash {
            Some(hash) => (true, sha256_digest(hash.as_bytes())),
            None => (false, [0u8; 32]),
        };
        self.auth_cache
            .derive_key_for_gen(epoch, cache_gen, username, password, known, &digest)
    }

    /// Checks whether `(username, password)` is positively cached for `(epoch, cache_gen)`.
    #[must_use]
    pub fn check_basic_auth_cache(
        &self,
        epoch: u64,
        cache_gen: u64,
        username: &str,
        password: &str,
        stored_hash: &str,
    ) -> bool {
        let digest = sha256_digest(stored_hash.as_bytes());
        self.auth_cache
            .get_for_gen(epoch, cache_gen, username, password, &digest)
            .is_some()
    }

    /// Stores a positive Basic authentication verification for `(epoch, cache_gen)`.
    ///
    /// Roles are never cached; callers resolve roles, attributes, and rights freshly per request.
    pub fn insert_basic_auth_cache(
        &self,
        epoch: u64,
        cache_gen: u64,
        username: &str,
        password: &str,
        stored_hash: &str,
    ) {
        let digest = sha256_digest(stored_hash.as_bytes());
        // Held over the insert, so a change cannot clear the cache in between and find an entry of
        // the generation before it.
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        if self.security_epoch.load(Ordering::Acquire) != epoch || state.cache_gen != cache_gen {
            return;
        }
        self.auth_cache
            .insert_for_gen(epoch, cache_gen, username, password, &digest, Vec::new());
    }

    fn bump_cache_gen_with_epoch_locked(&self, state: &mut ConfigState, next_epoch: Option<u64>) {
        let next_gen = state.cache_gen.wrapping_add(1);
        // Clear both caches before publishing the new generation so readers never observe
        // the new generation alongside entries from the old one.
        let mut cache = self.access_cache.lock().unwrap_or_else(|p| p.into_inner());
        *cache = (next_gen, BTreeMap::new());
        drop(cache);
        self.auth_cache.clear();
        state.cache_gen = next_gen;
        if let Some(epoch) = next_epoch {
            self.security_epoch.fetch_max(epoch, Ordering::AcqRel);
        }
        self.cache_gen.store(next_gen, Ordering::Release);
    }

    /// Builder variant of [`Self::set_persistence_hook`].
    #[must_use]
    pub fn with_persistence_hook(self, hook: SecurityConfigPersistenceHook) -> Self {
        self.set_persistence_hook(Some(hook));
        self
    }

    /// Attaches a [`MetadataStore`] that receives `AdvanceSecurityEpoch` deltas on mutation.
    pub fn set_metadata_store(&self, store: Option<Arc<dyn MetadataStore>>) {
        *self
            .metadata_store
            .write()
            .unwrap_or_else(|e| e.into_inner()) = store;
    }

    /// Builder variant of [`Self::set_metadata_store`].
    #[must_use]
    pub fn with_metadata_store(self, store: Arc<dyn MetadataStore>) -> Self {
        self.set_metadata_store(Some(store));
        self
    }

    /// Returns the raw collection/singleton value without sanitization (internal use).
    #[must_use]
    pub fn get_raw(&self, kind: &str) -> Value {
        let mut value = self
            .state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(kind);
        overlay_static(kind, &mut value);
        value
    }

    /// Returns a sanitized read-only snapshot of a collection/singleton resource.
    #[must_use]
    pub fn get_collection(&self, kind: &str) -> Value {
        sanitize_collection(kind, self.get_raw(kind))
    }

    /// Alias for [`Self::get_collection`] for singleton resources.
    #[must_use]
    pub fn get_singleton(&self, kind: &str) -> Value {
        self.get_collection(kind)
    }

    /// Returns one named resource value, sanitized for read responses.
    #[must_use]
    pub fn get_resource(&self, kind: &str, id: &str) -> Option<Value> {
        let raw = self.get_raw(kind);
        raw.as_object()
            .and_then(|map| map.get(id))
            .cloned()
            .map(|value| sanitize_resource(kind, value))
    }

    /// Returns `true` when `id` exists in collection `kind`.
    #[must_use]
    pub fn contains_resource(&self, kind: &str, id: &str) -> bool {
        self.get_raw(kind)
            .as_object()
            .is_some_and(|map| map.contains_key(id))
    }

    /// Evaluates stored `roles` + `rolesmapping` for `username` on `index`/`action` and returns
    /// the resolved roles plus the effective multi-role DLS OR-union policy.
    ///
    /// Useful for security conformance verification and diagnostics without exposing internal
    /// evaluator types across crate boundaries.
    #[must_use]
    pub fn evaluate_rbac_dls_for_principal(
        &self,
        username: &str,
        backend_roles: &[String],
        index: &str,
        action: &str,
    ) -> Value {
        let evaluator = self.rbac_evaluator();
        let user = UserIdentity::new(username).with_backend_roles(backend_roles.iter().cloned());
        let resolved = evaluator.resolve_roles(&user);
        let role_names: Vec<String> = resolved.iter().map(|role| role.name.clone()).collect();
        let mut matching: Vec<IndexPermission> = Vec::new();
        for role in &resolved {
            for perm in &role.index_permissions {
                if perm.matches_index(index)
                    && evaluator
                        .action_groups()
                        .grants_action(&perm.allowed_actions, action)
                {
                    matching.push(perm.clone());
                }
            }
        }
        let effective = compute_effective_dls(&matching, &user, &role_names);
        json!({
            "roles": role_names,
            "authorized": !matching.is_empty(),
            "bypass_cache": effective.bypass_cache(),
            "effective_dls": effective,
            "dls_filter": effective.to_dls_filter(),
            "raw_union_json": effective.raw_union_json(),
        })
    }

    /// Evaluator over the built-in and stored roles, action groups and role mappings.
    fn rbac_evaluator(&self) -> RbacEvaluator {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        self.rbac_evaluator_from(&state)
    }

    fn rbac_evaluator_from(&self, state: &ConfigState) -> RbacEvaluator {
        let mut action_groups = ActionGroupRegistry::with_builtins();
        if let Some(groups) = state.get_with_static("actiongroups").as_object() {
            for (name, value) in groups {
                let members = value
                    .get("allowed_actions")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|action| action.as_str().map(str::to_owned))
                    .collect();
                action_groups.register(name.clone(), members);
            }
        }
        let mut evaluator = RbacEvaluator::new(action_groups);
        for (name, value) in state
            .get_with_static("roles")
            .as_object()
            .into_iter()
            .flatten()
        {
            if let Some(role) = parse_role_definition(name, value) {
                evaluator.add_role(role);
            }
        }
        if let Some(mappings) = state.get_with_static("rolesmapping").as_object() {
            for (role_name, value) in mappings {
                if let Some(mapping) = parse_role_mapping(role_name, value) {
                    evaluator.add_role_mapping(mapping);
                }
            }
        }
        evaluator
    }

    /// Permissions of `user`: the roles in `assigned` plus those the role mappings give.
    #[must_use]
    pub fn access_for(&self, user: UserIdentity, assigned: &[String]) -> Arc<UserAccess> {
        self.access_and_epoch_for(user, assigned).1
    }

    /// Resolves `(epoch, access)` for `user` under a single consistent generation.
    #[must_use]
    pub fn access_and_epoch_for(
        &self,
        user: UserIdentity,
        assigned: &[String],
    ) -> (u64, Arc<UserAccess>) {
        loop {
            let (epoch, cache_gen) = self.current_generation();
            if let Some(access) = self.access_for_gen(epoch, cache_gen, user.clone(), assigned) {
                return (epoch, access);
            }
        }
    }

    /// Resolves an internal user's assigned and mapped roles under one consistent generation,
    /// returning `None` when the user does not exist.
    #[must_use]
    pub fn internal_user_roles_for(&self, username: &str) -> Option<(u64, Vec<String>)> {
        loop {
            let (epoch, cache_gen, user) = self.snapshot_internal_user(username);
            let user = user?;
            let identity = UserIdentity::new(username.to_owned())
                .with_backend_roles(user_string_list(user.get("backend_roles")));
            let mut assigned = user_string_list(user.get("roles"));
            assigned.extend(user_string_list(user.get("opendistro_security_roles")));
            if let Some(access) = self.access_for_gen(epoch, cache_gen, identity, &assigned) {
                return Some((epoch, access.roles().to_vec()));
            }
        }
    }

    /// Resolves an internal user's full identity, effective roles, and permissions under one
    /// consistent generation, returning `None` when the user does not exist.
    #[must_use]
    pub fn resolve_internal_user_access(
        &self,
        username: &str,
        extra_attributes: Option<&BTreeMap<String, String>>,
    ) -> Option<(u64, UserIdentity, Arc<UserAccess>)> {
        loop {
            let (epoch, cache_gen, user) = self.snapshot_internal_user(username);
            let user = user?;
            let mut identity = UserIdentity::new(username.to_owned())
                .with_backend_roles(user_string_list(user.get("backend_roles")));
            if let Some(attrs) = user.get("attributes").and_then(Value::as_object) {
                for (key, value) in attrs {
                    let rendered = value
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| value.to_string());
                    identity = identity.with_attribute(key.clone(), rendered);
                }
            }
            if let Some(extra) = extra_attributes {
                for (key, value) in extra {
                    identity = identity.with_attribute(key.clone(), value.clone());
                }
            }
            let mut assigned = user_string_list(user.get("roles"));
            assigned.extend(user_string_list(user.get("opendistro_security_roles")));
            if let Some(access) = self.access_for_gen(epoch, cache_gen, identity.clone(), &assigned)
            {
                return Some((epoch, identity, access));
            }
        }
    }

    /// Resolves an internal user's current roles intersected with `token_roles`, and computes
    /// scoped access for only those roles under one consistent generation.
    ///
    /// Returns `None` when the internal user does not exist and `internal_user` is true, or
    /// `Some((epoch, access))` otherwise.
    #[must_use]
    pub fn resolve_token_access_for_user(
        &self,
        username: &str,
        token_roles: &[String],
        identity: UserIdentity,
        internal_user: bool,
    ) -> Option<(u64, Arc<UserAccess>)> {
        loop {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            let epoch = self.security_epoch.load(Ordering::Acquire);
            let cache_gen = state.cache_gen;
            let user = state
                .resources
                .get("internalusers")
                .and_then(|users| users.get(username))
                .filter(|value| value.is_object())
                .cloned();
            let evaluator = self.rbac_evaluator_from(&state);
            drop(state);
            let allowed_roles: Vec<String> = match user {
                Some(user_val) => {
                    let mut user_id = UserIdentity::new(username.to_owned())
                        .with_backend_roles(user_string_list(user_val.get("backend_roles")));
                    if let Some(attrs) = user_val.get("attributes").and_then(Value::as_object) {
                        for (k, v) in attrs {
                            let s = v
                                .as_str()
                                .map(str::to_owned)
                                .unwrap_or_else(|| v.to_string());
                            user_id = user_id.with_attribute(k.clone(), s);
                        }
                    }
                    let mut assigned = user_string_list(user_val.get("roles"));
                    assigned.extend(user_string_list(user_val.get("opendistro_security_roles")));
                    let current: BTreeMap<String, RoleDefinition> = evaluator
                        .resolve_roles(&user_id)
                        .into_iter()
                        .chain(assigned.iter().filter_map(|name| evaluator.role(name)))
                        .map(|role| (role.name.clone(), role.clone()))
                        .collect();
                    token_roles
                        .iter()
                        .filter(|role| current.contains_key(*role))
                        .cloned()
                        .collect()
                }
                None if internal_user => return None,
                None => token_roles.to_vec(),
            };
            let roles: BTreeMap<String, RoleDefinition> = allowed_roles
                .iter()
                .filter_map(|name| evaluator.role(name))
                .map(|role| (role.name.clone(), role.clone()))
                .collect();
            let roles: Vec<RoleDefinition> = roles.into_values().collect();
            let access = Arc::new(UserAccess::new(
                identity.clone(),
                &roles,
                evaluator.action_groups(),
            ));
            if self.current_generation() == (epoch, cache_gen) {
                return Some((epoch, access));
            }
        }
    }

    /// Resolves permissions of `user` only if the store is still at `(expected_epoch, expected_cache_gen)`.
    ///
    /// Returns `None` if the generation changed before or during resolution so callers retry
    /// against the new configuration instead of mixing an old user record with a new epoch.
    #[must_use]
    pub fn access_for_gen(
        &self,
        expected_epoch: u64,
        expected_cache_gen: u64,
        user: UserIdentity,
        assigned: &[String],
    ) -> Option<Arc<UserAccess>> {
        /// Users remembered per version of the configuration.
        const MAX_USERS: usize = 1_000;
        let key = format!("{user:?}{assigned:?}");
        {
            let cache = self.access_cache.lock().unwrap_or_else(|p| p.into_inner());
            if cache.0 == expected_cache_gen
                && self.cache_gen.load(Ordering::Acquire) == expected_cache_gen
                && self.security_epoch.load(Ordering::Acquire) == expected_epoch
                && let Some(access) = cache.1.get(&key)
            {
                return Some(Arc::clone(access));
            }
        }
        let evaluator = {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            if self.security_epoch.load(Ordering::Acquire) != expected_epoch
                || state.cache_gen != expected_cache_gen
            {
                return None;
            }
            self.rbac_evaluator_from(&state)
        };
        let roles: BTreeMap<String, RoleDefinition> = evaluator
            .resolve_roles(&user)
            .into_iter()
            .chain(assigned.iter().filter_map(|name| evaluator.role(name)))
            .map(|role| (role.name.clone(), role.clone()))
            .collect();
        let roles: Vec<RoleDefinition> = roles.into_values().collect();
        let access = Arc::new(UserAccess::new(user, &roles, evaluator.action_groups()));
        // Hold state.read() while checking generation and inserting so a concurrent writer
        // (state.write()) cannot publish a new generation between the check and the insert.
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        if self.security_epoch.load(Ordering::Acquire) != expected_epoch
            || state.cache_gen != expected_cache_gen
        {
            return None;
        }
        let mut cache = self.access_cache.lock().unwrap_or_else(|p| p.into_inner());
        if cache.0 == expected_cache_gen {
            if cache.1.len() >= MAX_USERS {
                cache.1.clear();
            }
            cache.1.insert(key, Arc::clone(&access));
        }
        Some(access)
    }

    /// Permissions of `user` from only the roles in `assigned`, without role-mapping expansion.
    #[must_use]
    pub fn access_for_roles(&self, user: UserIdentity, assigned: &[String]) -> Arc<UserAccess> {
        self.access_and_epoch_for_roles(user, assigned).1
    }

    /// Resolves `(epoch, access)` from only the roles in `assigned` under one state read lock.
    #[must_use]
    pub fn access_and_epoch_for_roles(
        &self,
        user: UserIdentity,
        assigned: &[String],
    ) -> (u64, Arc<UserAccess>) {
        let (epoch, evaluator) = {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            (
                self.security_epoch.load(Ordering::Acquire),
                self.rbac_evaluator_from(&state),
            )
        };
        let roles: BTreeMap<String, RoleDefinition> = assigned
            .iter()
            .filter_map(|name| evaluator.role(name))
            .map(|role| (role.name.clone(), role.clone()))
            .collect();
        let roles: Vec<RoleDefinition> = roles.into_values().collect();
        (
            epoch,
            Arc::new(UserAccess::new(user, &roles, evaluator.action_groups())),
        )
    }

    /// Returns a sanitized snapshot of every managed resource kind.
    #[must_use]
    pub fn snapshot(&self) -> Value {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Map::new();
        for (kind, value) in &state.resources {
            out.insert(kind.clone(), sanitize_collection(kind, value.clone()));
        }
        Value::Object(out)
    }

    /// Creates or replaces one named resource (`PUT /.../{kind}/{id}`).
    pub fn upsert_resource(
        &self,
        kind: &str,
        id: &str,
        value: Value,
        principal: &str,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        if id.is_empty() {
            return Err(SecurityConfigError::InvalidResource {
                reason: format!("[{kind}] resource id must not be empty"),
            });
        }
        let prepared = prepare_resource_value(kind, value)?;
        self.commit_change(|state, current_epoch| {
            let mut collection = state.get(kind);
            ensure_mutable(kind, &collection, id)?;
            let mut prepared = prepared.clone();
            let map =
                collection
                    .as_object_mut()
                    .ok_or_else(|| SecurityConfigError::InvalidResource {
                        reason: format!("resource kind [{kind}] is not a named collection"),
                    })?;
            let created = !map.contains_key(id);
            if let Some(existing) = map.get(id) {
                keep_password_hash(kind, existing, &mut prepared);
            }
            map.insert(id.to_owned(), prepared.clone());
            let next_epoch = current_epoch + 1;
            let status = if created { "CREATED" } else { "OK" };
            let event = SecurityAuditEvent {
                timestamp_ms: now_epoch_millis(),
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PUT".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: id.to_owned(),
                status: status.to_owned(),
            };
            let mutation = SecurityConfigMutation {
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PUT".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: id.to_owned(),
                status: status.to_owned(),
                value: Some(prepared.clone()),
            };
            let key = canonical_resource_kind(kind).to_owned();
            Ok(PreparedMutation {
                state_update: Some((key.clone(), collection.clone())),
                persisted_change: Some((key, collection)),
                next_epoch,
                event: event.clone(),
                mutation,
                outcome: SecurityMutationOutcome {
                    created,
                    security_epoch: next_epoch,
                    value: Some(sanitize_resource(kind, prepared)),
                    audit_event: event,
                },
            })
        })
    }

    /// Deletes one named resource (`DELETE /.../{kind}/{id}`).
    pub fn delete_resource(
        &self,
        kind: &str,
        id: &str,
        principal: &str,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        self.commit_change(|state, current_epoch| {
            let mut collection = state.get(kind);
            ensure_mutable(kind, &collection, id)?;
            let map =
                collection
                    .as_object_mut()
                    .ok_or_else(|| SecurityConfigError::InvalidResource {
                        reason: format!("resource kind [{kind}] is not a named collection"),
                    })?;
            if map.remove(id).is_none() {
                return Err(SecurityConfigError::NotFound {
                    resource_kind: kind.to_owned(),
                    resource_id: id.to_owned(),
                });
            }
            let next_epoch = current_epoch + 1;
            let event = SecurityAuditEvent {
                timestamp_ms: now_epoch_millis(),
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "DELETE".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: id.to_owned(),
                status: "OK".to_owned(),
            };
            let mutation = SecurityConfigMutation {
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "DELETE".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: id.to_owned(),
                status: "OK".to_owned(),
                value: None,
            };
            let key = canonical_resource_kind(kind).to_owned();
            Ok(PreparedMutation {
                state_update: Some((key.clone(), collection.clone())),
                persisted_change: Some((key, collection)),
                next_epoch,
                event: event.clone(),
                mutation,
                outcome: SecurityMutationOutcome {
                    created: false,
                    security_epoch: next_epoch,
                    value: None,
                    audit_event: event,
                },
            })
        })
    }

    /// Replaces a singleton configuration (`PUT /.../{kind}`).
    pub fn replace_singleton(
        &self,
        kind: &str,
        value: Value,
        principal: &str,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        let prepared = prepare_singleton_value(kind, value)?;
        self.commit_change(|_state, current_epoch| {
            let next_epoch = current_epoch + 1;
            let event = SecurityAuditEvent {
                timestamp_ms: now_epoch_millis(),
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PUT".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: "*".to_owned(),
                status: "OK".to_owned(),
            };
            let mutation = SecurityConfigMutation {
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PUT".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: "*".to_owned(),
                status: "OK".to_owned(),
                value: Some(prepared.clone()),
            };
            let key = canonical_resource_kind(kind).to_owned();
            Ok(PreparedMutation {
                state_update: Some((key.clone(), prepared.clone())),
                persisted_change: Some((key, prepared.clone())),
                next_epoch,
                event: event.clone(),
                mutation,
                outcome: SecurityMutationOutcome {
                    created: false,
                    security_epoch: next_epoch,
                    value: Some(sanitize_resource(kind, prepared.clone())),
                    audit_event: event,
                },
            })
        })
    }

    /// Applies an RFC 6902 JSON Patch to a resource collection (`PATCH /.../{kind}`).
    pub fn patch_collection(
        &self,
        kind: &str,
        patch: &Value,
        principal: &str,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        self.commit_change(|state, current_epoch| {
            let stored = state.get(kind);
            // The patch addresses what a read returns, static entries included.
            let mut collection = stored.clone();
            overlay_static(kind, &mut collection);
            let mut working = collection.clone();
            let normalized_patch = normalize_patch_for_kind(kind, patch, &working);
            apply_json_patch(&mut working, &normalized_patch)?;
            working = prepare_collection_post_patch(kind, working)?;
            if let Some(reason) = first_immutable_change(kind, &collection, &working) {
                return Err(SecurityConfigError::Immutable { reason });
            }
            remove_static(kind, &stored, &mut working);
            let next_epoch = current_epoch + 1;
            let event = SecurityAuditEvent {
                timestamp_ms: now_epoch_millis(),
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PATCH".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: "*".to_owned(),
                status: "OK".to_owned(),
            };
            let mutation = SecurityConfigMutation {
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PATCH".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: "*".to_owned(),
                status: "OK".to_owned(),
                value: Some(working.clone()),
            };
            let key = canonical_resource_kind(kind).to_owned();
            Ok(PreparedMutation {
                state_update: Some((key.clone(), working.clone())),
                persisted_change: Some((key, working.clone())),
                next_epoch,
                event: event.clone(),
                mutation,
                outcome: SecurityMutationOutcome {
                    created: false,
                    security_epoch: next_epoch,
                    value: Some(sanitize_collection(kind, working)),
                    audit_event: event,
                },
            })
        })
    }

    /// Applies an RFC 6902 JSON Patch to one named resource (`PATCH /.../{kind}/{id}`).
    pub fn patch_resource(
        &self,
        kind: &str,
        id: &str,
        patch: &Value,
        principal: &str,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        self.commit_change(|state, current_epoch| {
            let mut collection = state.get(kind);
            ensure_mutable(kind, &collection, id)?;
            let map =
                collection
                    .as_object()
                    .ok_or_else(|| SecurityConfigError::InvalidResource {
                        reason: format!("resource kind [{kind}] is not a named collection"),
                    })?;
            let Some(existing) = map.get(id).cloned() else {
                return Err(SecurityConfigError::NotFound {
                    resource_kind: kind.to_owned(),
                    resource_id: id.to_owned(),
                });
            };
            let mut working = existing;
            let normalized_patch = normalize_patch_for_kind(kind, patch, &working);
            apply_json_patch(&mut working, &normalized_patch)?;
            let prepared = prepare_resource_value(kind, working)?;
            let map = collection
                .as_object_mut()
                .expect("collection verified as object above");
            map.insert(id.to_owned(), prepared.clone());
            let next_epoch = current_epoch + 1;
            let event = SecurityAuditEvent {
                timestamp_ms: now_epoch_millis(),
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PATCH".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: id.to_owned(),
                status: "OK".to_owned(),
            };
            let mutation = SecurityConfigMutation {
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PATCH".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: id.to_owned(),
                status: "OK".to_owned(),
                value: Some(prepared.clone()),
            };
            let key = canonical_resource_kind(kind).to_owned();
            Ok(PreparedMutation {
                state_update: Some((key.clone(), collection.clone())),
                persisted_change: Some((key, collection)),
                next_epoch,
                event: event.clone(),
                mutation,
                outcome: SecurityMutationOutcome {
                    created: false,
                    security_epoch: next_epoch,
                    value: Some(sanitize_resource(kind, prepared)),
                    audit_event: event,
                },
            })
        })
    }

    /// Applies an RFC 6902 JSON Patch to a singleton configuration.
    pub fn patch_singleton(
        &self,
        kind: &str,
        patch: &Value,
        principal: &str,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        self.commit_change(|state, current_epoch| {
            let mut working = state.get(kind);
            apply_json_patch(&mut working, patch)?;
            working = prepare_singleton_value(kind, working)?;
            let next_epoch = current_epoch + 1;
            let event = SecurityAuditEvent {
                timestamp_ms: now_epoch_millis(),
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PATCH".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: "*".to_owned(),
                status: "OK".to_owned(),
            };
            let mutation = SecurityConfigMutation {
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: "PATCH".to_owned(),
                resource_kind: kind.to_owned(),
                resource_id: "*".to_owned(),
                status: "OK".to_owned(),
                value: Some(working.clone()),
            };
            let key = canonical_resource_kind(kind).to_owned();
            Ok(PreparedMutation {
                state_update: Some((key.clone(), working.clone())),
                persisted_change: Some((key, working.clone())),
                next_epoch,
                event: event.clone(),
                mutation,
                outcome: SecurityMutationOutcome {
                    created: false,
                    security_epoch: next_epoch,
                    value: Some(sanitize_collection(kind, working)),
                    audit_event: event,
                },
            })
        })
    }

    /// Records a non-config mutation (cache flush, token issue, password change, migration) with
    /// the same epoch bump and synchronous audit event guarantees.
    pub fn record_operation(
        &self,
        principal: &str,
        action: &str,
        resource_kind: &str,
        resource_id: &str,
        status: &str,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        self.commit_change(|_state, current_epoch| {
            let next_epoch = current_epoch + 1;
            let event = SecurityAuditEvent {
                timestamp_ms: now_epoch_millis(),
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: action.to_owned(),
                resource_kind: resource_kind.to_owned(),
                resource_id: resource_id.to_owned(),
                status: status.to_owned(),
            };
            let mutation = SecurityConfigMutation {
                security_epoch: next_epoch,
                principal: principal.to_owned(),
                action: action.to_owned(),
                resource_kind: resource_kind.to_owned(),
                resource_id: resource_id.to_owned(),
                status: status.to_owned(),
                value: None,
            };
            Ok(PreparedMutation {
                state_update: None,
                persisted_change: None,
                next_epoch,
                event: event.clone(),
                mutation,
                outcome: SecurityMutationOutcome {
                    created: false,
                    security_epoch: next_epoch,
                    value: None,
                    audit_event: event,
                },
            })
        })
    }

    /// Serializes writers under `writer_lock`, syncs committed state, prepares under a brief read
    /// lock, persists without holding `state`, and swaps + clears caches under a brief write lock.
    fn commit_change(
        &self,
        prepare: impl FnOnce(&ConfigState, u64) -> Result<PreparedMutation, SecurityConfigError>,
    ) -> Result<SecurityMutationOutcome, SecurityConfigError> {
        let _writer = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let sink = self
            .state_sink
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let leader_stamp = if let Some(ref sink) = sink {
            let mut force_reload = false;
            if self.needs_fence.load(Ordering::Acquire) {
                sink.leader_fence().map_err(map_store_error)?;
                self.needs_fence.store(false, Ordering::Release);
                force_reload = true;
            }
            let stamp = sink.wait_caught_up_stamp().map_err(map_store_error)?;
            if let Some(batch) = sink.committed_batch().map_err(map_store_error)? {
                self.apply_committed_batch_unlocked(batch, force_reload)?;
            }
            stamp
        } else {
            None
        };
        let prepared = {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            let current_epoch = self.security_epoch.load(Ordering::Acquire);
            prepare(&state, current_epoch)?
        };
        self.persist_before_commit(&prepared.mutation)?;
        if sink.is_none() {
            self.persist_audit_before_commit(&prepared.event)?;
        }
        let committed_entry = if let Some(ref sink) = sink {
            let change_ref = prepared
                .persisted_change
                .as_ref()
                .map(|(k, v)| (k.as_str(), v));
            let (entry_id, raw) = build_envelope_json(prepared.next_epoch, change_ref);
            match sink.persist_entry_with_leader(
                &entry_id,
                &raw,
                prepared.next_epoch,
                change_ref,
                leader_stamp,
            ) {
                Ok(version) => version.map(|ver| (entry_id, ver, raw)),
                Err(err) => {
                    let unknown = is_unknown_commit_error(&err);
                    if unknown {
                        self.needs_fence.store(true, Ordering::Release);
                    }
                    let outcome_event = SecurityAuditEvent {
                        security_epoch: self.security_epoch.load(Ordering::Acquire),
                        status: if unknown { "UNKNOWN" } else { "REJECTED" }.to_owned(),
                        ..prepared.event.clone()
                    };
                    if let Err(audit_err) = self.persist_audit_before_commit(&outcome_event) {
                        eprintln!(
                            "quorix: warning: failed to write audit outcome after proposal error: {audit_err}"
                        );
                    }
                    self.record_audit_event(outcome_event);
                    return Err(map_store_error(err));
                }
            }
        } else {
            None
        };
        {
            let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
            if let Some((key, value)) = prepared.state_update {
                state.resources.insert(key, value);
            }
            if let Some((entry_id, ver, raw)) = committed_entry {
                state.versions.insert(entry_id, (ver, Some(raw)));
            }
            self.bump_cache_gen_with_epoch_locked(&mut state, Some(prepared.next_epoch));
        }
        if sink.is_some()
            && let Err(audit_err) = self.persist_audit_before_commit(&prepared.event)
        {
            eprintln!(
                "quorix: warning: failed to write audit outcome after committed proposal: {audit_err}"
            );
        }
        self.record_audit_event(prepared.event);
        Ok(prepared.outcome)
    }

    /// Returns `true` when the `internalusers` collection holds no user.
    #[must_use]
    pub fn has_no_internal_users(&self) -> bool {
        self.get_raw("internalusers")
            .as_object()
            .is_none_or(Map::is_empty)
    }

    /// Creates the initial administrator when no internal user exists.
    ///
    /// Creates internal user [`INITIAL_ADMIN_USER`] with backend role `admin`, the `all_access`
    /// role and a role mapping from that backend role / user to `all_access`. Everything goes
    /// through the regular mutation path (hashing, persistence, audit). Existing users are never
    /// touched: returns `Ok(false)` without changes when any internal user exists.
    pub fn bootstrap_initial_admin(&self, password: &str) -> Result<bool, SecurityConfigError> {
        if !self.has_no_internal_users() {
            return Ok(false);
        }
        validate_initial_admin_password(password)?;
        let principal = BOOTSTRAP_PRINCIPAL;
        if !self.contains_resource("roles", "all_access") {
            self.upsert_resource(
                "roles",
                "all_access",
                json!({
                    "reserved": true,
                    "description": "Allow full access to all indices and all cluster APIs",
                    "cluster_permissions": ["*"],
                    "index_permissions": [{
                        "index_patterns": ["*"],
                        "allowed_actions": ["*"]
                    }],
                    "tenant_permissions": [{
                        "tenant_patterns": ["*"],
                        "allowed_actions": ["kibana_all_write"]
                    }]
                }),
                principal,
            )?;
        }
        let mut mapping = self
            .get_resource("rolesmapping", "all_access")
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        ensure_list_member(&mut mapping, "backend_roles", "admin");
        ensure_list_member(&mut mapping, "users", INITIAL_ADMIN_USER);
        self.upsert_resource("rolesmapping", "all_access", mapping, principal)?;
        self.upsert_resource(
            "internalusers",
            INITIAL_ADMIN_USER,
            json!({
                "password": password,
                "backend_roles": ["admin"],
                "description": "Initial administrator created at first startup",
            }),
            principal,
        )?;
        Ok(true)
    }

    fn persist_before_commit(
        &self,
        mutation: &SecurityConfigMutation,
    ) -> Result<(), SecurityConfigError> {
        let hook = self
            .persistence_hook
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(hook) = hook {
            hook(mutation).map_err(|err| SecurityConfigError::Persistence(err.to_string()))?;
        }
        let metadata = self
            .metadata_store
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(metadata) = metadata {
            let mut future = metadata.apply_delta(ClusterStateDelta::AdvanceSecurityEpoch {
                new_epoch: Some(mutation.security_epoch),
            });
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            match Pin::new(&mut future).poll(&mut cx) {
                Poll::Ready(Ok(_)) => {}
                Poll::Ready(Err(err)) => {
                    return Err(SecurityConfigError::Persistence(err.to_string()));
                }
                Poll::Pending => {
                    return Err(SecurityConfigError::Persistence(
                        "metadata store did not complete security epoch delta synchronously"
                            .to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn record_audit_event(&self, event: SecurityAuditEvent) {
        self.audit_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(event.clone());
        let callback = self
            .audit_callback
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(callback) = callback {
            callback(&event);
        }
    }

    /// Persists an audit event through the attached [`AuditLogger`] before state commit.
    ///
    /// Administrative mutations use the synchronous durability path; non-admin operations use the
    /// bounded queue honoring the configured overflow policy.
    fn persist_audit_before_commit(
        &self,
        event: &SecurityAuditEvent,
    ) -> Result<(), SecurityConfigError> {
        let Some(logger) = self.audit_logger() else {
            return Ok(());
        };
        let record = crate::audit::AuditRecord::from(event);
        if record.is_admin_mutation() {
            logger
                .log_admin_mutation_sync(&record)
                .map_err(SecurityConfigError::Audit)
        } else {
            logger
                .log_event_sync(&record)
                .map(|_| ())
                .map_err(SecurityConfigError::Audit)
        }
    }
}

/// Parses a stored `roles/{name}` JSON object into a [`RoleDefinition`].
fn parse_role_definition(name: &str, value: &Value) -> Option<RoleDefinition> {
    let mut value = value.clone();
    remove_nulls(&mut value);
    let Value::Object(mut obj) = value else {
        return None;
    };
    obj.insert("name".to_owned(), Value::String(name.to_owned()));
    obj.entry("cluster_permissions".to_owned())
        .or_insert_with(|| json!([]));
    obj.entry("tenant_permissions".to_owned())
        .or_insert_with(|| json!([]));
    let perms_entry = obj
        .entry("index_permissions".to_owned())
        .or_insert_with(|| json!([]));
    if let Some(perms) = perms_entry.as_array_mut() {
        for perm in perms {
            if let Some(perm_obj) = perm.as_object_mut() {
                perm_obj
                    .entry("index_patterns".to_owned())
                    .or_insert_with(|| json!([]));
                perm_obj
                    .entry("fls".to_owned())
                    .or_insert_with(|| json!([]));
                perm_obj
                    .entry("masked_fields".to_owned())
                    .or_insert_with(|| json!([]));
                perm_obj
                    .entry("allowed_actions".to_owned())
                    .or_insert_with(|| json!([]));
            }
        }
    }
    if let Some(tenants) = obj
        .get_mut("tenant_permissions")
        .and_then(Value::as_array_mut)
    {
        for tenant in tenants {
            if let Some(t_obj) = tenant.as_object_mut() {
                t_obj
                    .entry("tenant_patterns".to_owned())
                    .or_insert_with(|| json!([]));
                t_obj
                    .entry("allowed_actions".to_owned())
                    .or_insert_with(|| json!([]));
            }
        }
    }
    let definition: RoleDefinition = serde_json::from_value(Value::Object(obj)).ok()?;
    Some(definition)
}

fn ensure_mutable(kind: &str, stored: &Value, id: &str) -> Result<(), SecurityConfigError> {
    match immutable_reason(kind, stored, id) {
        Some(reason) => Err(SecurityConfigError::Immutable { reason }),
        None => Ok(()),
    }
}

/// Drops members that are `null`: they mean the same as missing ones.
fn remove_nulls(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.retain(|_, member| !member.is_null());
            map.values_mut().for_each(remove_nulls);
        }
        Value::Array(items) => items.iter_mut().for_each(remove_nulls),
        _ => {}
    }
}

/// Parses a stored `rolesmapping/{role}` JSON object into a [`RoleMapping`].
fn parse_role_mapping(role_name: &str, value: &Value) -> Option<RoleMapping> {
    let mut obj = value.as_object()?.clone();
    obj.insert("role_name".to_owned(), Value::String(role_name.to_owned()));
    obj.entry("backend_roles".to_owned())
        .or_insert_with(|| json!([]));
    obj.entry("users".to_owned()).or_insert_with(|| json!([]));
    obj.entry("hosts".to_owned()).or_insert_with(|| json!([]));
    serde_json::from_value(Value::Object(obj)).ok()
}

/// Internal-user password hashes are stored under `hash` (never `password`), so OpenSearch-style
/// `replace /password` operations are treated as `add` when the plaintext field is absent.
fn normalize_patch_for_kind(kind: &str, patch: &Value, document: &Value) -> Value {
    if canonical_resource_kind(kind) != "internalusers" {
        return patch.clone();
    }
    let Some(ops) = patch.as_array() else {
        return patch.clone();
    };
    let mut normalized = ops.clone();
    for op in &mut normalized {
        let Some(obj) = op.as_object_mut() else {
            continue;
        };
        let Some(op_name) = obj.get("op").and_then(Value::as_str) else {
            continue;
        };
        if op_name != "replace" {
            continue;
        }
        let Some(path) = obj.get("path").and_then(Value::as_str) else {
            continue;
        };
        let is_password = path == "/password" || path.ends_with("/password");
        if !is_password {
            continue;
        }
        let target_missing = parse_pointer(path)
            .ok()
            .is_some_and(|tokens| get_at(document, &tokens).is_err());
        if target_missing {
            obj.insert("op".to_owned(), Value::String("add".to_owned()));
        }
    }
    Value::Array(normalized)
}

fn prepare_resource_value(kind: &str, value: Value) -> Result<Value, SecurityConfigError> {
    if !value.is_object() {
        return Err(SecurityConfigError::InvalidResource {
            reason: format!("[{kind}] resource must be a JSON object"),
        });
    }
    if canonical_resource_kind(kind) == "internalusers" {
        prepare_internal_user(value)
    } else {
        Ok(value)
    }
}

fn prepare_singleton_value(_kind: &str, value: Value) -> Result<Value, SecurityConfigError> {
    if !value.is_object() {
        return Err(SecurityConfigError::InvalidResource {
            reason: "configuration resource must be a JSON object".to_owned(),
        });
    }
    Ok(value)
}

fn prepare_collection_post_patch(
    kind: &str,
    collection: Value,
) -> Result<Value, SecurityConfigError> {
    if !collection.is_object() {
        return Err(SecurityConfigError::InvalidResource {
            reason: format!("[{kind}] collection must be a JSON object"),
        });
    }
    if canonical_resource_kind(kind) != "internalusers" {
        return Ok(collection);
    }
    let Value::Object(map) = collection else {
        unreachable!("collection verified as object");
    };
    let mut out = Map::with_capacity(map.len());
    for (id, value) in map {
        out.insert(id, prepare_internal_user(value)?);
    }
    Ok(Value::Object(out))
}

fn prepare_internal_user(value: Value) -> Result<Value, SecurityConfigError> {
    let Value::Object(mut map) = value else {
        return Err(SecurityConfigError::InvalidResource {
            reason: "[internalusers] user definition must be a JSON object".to_owned(),
        });
    };
    if let Some(password) = map.remove("password") {
        match password {
            Value::String(plain) => {
                let hash = hash_password(&plain, PasswordAlgorithm::Bcrypt)
                    .map_err(|err| SecurityConfigError::PasswordHashing(err.to_string()))?;
                map.insert("hash".to_owned(), Value::String(hash));
            }
            Value::Null => {}
            _ => {
                return Err(SecurityConfigError::InvalidResource {
                    reason: "[password] must be a string".to_owned(),
                });
            }
        }
    }
    // Never persist or expose plaintext passwords.
    map.remove("password");
    Ok(Value::Object(map))
}

/// An update of an internal user without a password, or with the blank hash of an answer, keeps
/// the password.
fn keep_password_hash(kind: &str, existing: &Value, updated: &mut Value) {
    if canonical_resource_kind(kind) != "internalusers" {
        return;
    }
    let (Some(hash), Some(updated)) = (existing.get("hash"), updated.as_object_mut()) else {
        return;
    };
    let blank = |value: &Value| value.is_null() || value.as_str() == Some("");
    if updated.get("hash").is_none_or(blank) {
        updated.insert("hash".to_owned(), hash.clone());
    }
}

/// One entry as an answer shows it: the password hash of an internal user is blank.
fn sanitize_resource(kind: &str, mut value: Value) -> Value {
    if canonical_resource_kind(kind) == "internalusers"
        && let Value::Object(user) = &mut value
    {
        user.remove("password");
        if let Some(hash) = user.get_mut("hash") {
            *hash = Value::String(String::new());
        }
    }
    value
}

/// All entries of a kind as an answer shows them.
fn sanitize_collection(kind: &str, value: Value) -> Value {
    match value {
        Value::Object(entries) if canonical_resource_kind(kind) == "internalusers" => entries
            .into_iter()
            .map(|(name, entry)| (name, sanitize_resource(kind, entry)))
            .collect::<Map<_, _>>()
            .into(),
        other => other,
    }
}

/// Applies an RFC 6902 JSON Patch atomically to `document`.
///
/// Supported operations: `add`, `remove`, `replace`, `move`, `copy`, and `test` over JSON Pointer
/// paths (`/foo/bar`, `/roles/0`, `/-`, with `~0`/`~1` unescaping). If any operation fails, the
/// original document is left untouched.
pub fn apply_json_patch(document: &mut Value, patch: &Value) -> Result<(), JsonPatchError> {
    let Some(ops) = patch.as_array() else {
        return Err(JsonPatchError::global(
            "JSON patch payload must be an array of operations",
        ));
    };
    let mut working = document.clone();
    for (index, op) in ops.iter().enumerate() {
        apply_patch_op(&mut working, op, index)?;
    }
    *document = working;
    Ok(())
}

fn apply_patch_op(document: &mut Value, op: &Value, index: usize) -> Result<(), JsonPatchError> {
    let Some(obj) = op.as_object() else {
        return Err(JsonPatchError::new(
            index,
            "patch operation must be an object",
        ));
    };
    let op_name = obj
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| JsonPatchError::new(index, "patch operation is missing string [op]"))?;
    let path = obj
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| JsonPatchError::new(index, "patch operation is missing string [path]"))?;
    let tokens = parse_pointer(path).map_err(|reason| JsonPatchError::new(index, reason))?;

    match op_name {
        "add" => {
            let value = obj
                .get("value")
                .cloned()
                .ok_or_else(|| JsonPatchError::new(index, "[add] operation requires [value]"))?;
            add_at(document, &tokens, value)
                .map_err(|reason| JsonPatchError::new(index, reason))?;
        }
        "remove" => {
            remove_at(document, &tokens).map_err(|reason| JsonPatchError::new(index, reason))?;
        }
        "replace" => {
            let value = obj.get("value").cloned().ok_or_else(|| {
                JsonPatchError::new(index, "[replace] operation requires [value]")
            })?;
            replace_at(document, &tokens, value)
                .map_err(|reason| JsonPatchError::new(index, reason))?;
        }
        "move" => {
            let from = obj
                .get("from")
                .and_then(Value::as_str)
                .ok_or_else(|| JsonPatchError::new(index, "[move] operation requires [from]"))?;
            let from_tokens =
                parse_pointer(from).map_err(|reason| JsonPatchError::new(index, reason))?;
            if from_tokens.len() < tokens.len()
                && from_tokens.iter().zip(tokens.iter()).all(|(a, b)| a == b)
            {
                return Err(JsonPatchError::new(
                    index,
                    "[move] cannot place a value inside one of its own children",
                ));
            }
            if from_tokens == tokens {
                return Ok(());
            }
            let removed = remove_at(document, &from_tokens)
                .map_err(|reason| JsonPatchError::new(index, reason))?;
            add_at(document, &tokens, removed)
                .map_err(|reason| JsonPatchError::new(index, reason))?;
        }
        "copy" => {
            let from = obj
                .get("from")
                .and_then(Value::as_str)
                .ok_or_else(|| JsonPatchError::new(index, "[copy] operation requires [from]"))?;
            let from_tokens =
                parse_pointer(from).map_err(|reason| JsonPatchError::new(index, reason))?;
            let copied = get_at(document, &from_tokens)
                .cloned()
                .map_err(|reason| JsonPatchError::new(index, reason))?;
            add_at(document, &tokens, copied)
                .map_err(|reason| JsonPatchError::new(index, reason))?;
        }
        "test" => {
            let expected = obj
                .get("value")
                .cloned()
                .ok_or_else(|| JsonPatchError::new(index, "[test] operation requires [value]"))?;
            let actual =
                get_at(document, &tokens).map_err(|reason| JsonPatchError::new(index, reason))?;
            if !json_equal(actual, &expected) {
                return Err(JsonPatchError::new(
                    index,
                    format!("test operation failed at [{path}]"),
                ));
            }
        }
        other => {
            return Err(JsonPatchError::new(
                index,
                format!("unsupported JSON patch op [{other}]"),
            ));
        }
    }
    Ok(())
}

fn parse_pointer(pointer: &str) -> Result<Vec<String>, String> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    let Some(rest) = pointer.strip_prefix('/') else {
        return Err(format!(
            "JSON pointer [{pointer}] must be empty or start with '/'"
        ));
    };
    rest.split('/')
        .map(|token| {
            let mut out = String::with_capacity(token.len());
            let mut chars = token.chars();
            while let Some(ch) = chars.next() {
                if ch == '~' {
                    match chars.next() {
                        Some('0') => out.push('~'),
                        Some('1') => out.push('/'),
                        _ => {
                            return Err(format!(
                                "invalid escape sequence in JSON pointer token [{token}]"
                            ));
                        }
                    }
                } else {
                    out.push(ch);
                }
            }
            Ok(out)
        })
        .collect()
}

fn parse_array_index(token: &str) -> Result<usize, String> {
    if token.is_empty() || (token.len() > 1 && token.starts_with('0')) {
        return Err(format!("invalid array index [{token}]"));
    }
    if !token.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid array index [{token}]"));
    }
    token
        .parse::<usize>()
        .map_err(|_| format!("array index [{token}] out of range"))
}

fn get_at<'a>(document: &'a Value, tokens: &[String]) -> Result<&'a Value, String> {
    let mut current = document;
    for token in tokens {
        current = match current {
            Value::Object(map) => map
                .get(token)
                .ok_or_else(|| format!("path token [{token}] does not exist"))?,
            Value::Array(items) => {
                let index = parse_array_index(token)?;
                items
                    .get(index)
                    .ok_or_else(|| format!("array index [{index}] does not exist"))?
            }
            _ => {
                return Err(format!("cannot traverse through scalar at token [{token}]"));
            }
        };
    }
    Ok(current)
}

fn add_at(document: &mut Value, tokens: &[String], value: Value) -> Result<(), String> {
    let Some((last, parents)) = tokens.split_last() else {
        *document = value;
        return Ok(());
    };
    let parent = get_at_mut(document, parents)?;
    match parent {
        Value::Object(map) => {
            map.insert(last.clone(), value);
            Ok(())
        }
        Value::Array(items) => {
            if last == "-" {
                items.push(value);
                return Ok(());
            }
            let index = parse_array_index(last)?;
            if index > items.len() {
                return Err(format!(
                    "array index [{index}] is out of bounds for add (len {})",
                    items.len()
                ));
            }
            items.insert(index, value);
            Ok(())
        }
        _ => Err(format!("cannot add at token [{last}] on a scalar parent")),
    }
}

fn get_at_mut<'a>(document: &'a mut Value, tokens: &[String]) -> Result<&'a mut Value, String> {
    let mut current = document;
    for token in tokens {
        current = match current {
            Value::Object(map) => map
                .get_mut(token)
                .ok_or_else(|| format!("path token [{token}] does not exist"))?,
            Value::Array(items) => {
                let index = parse_array_index(token)?;
                items
                    .get_mut(index)
                    .ok_or_else(|| format!("array index [{index}] does not exist"))?
            }
            _ => {
                return Err(format!("cannot traverse through scalar at token [{token}]"));
            }
        };
    }
    Ok(current)
}

fn remove_at(document: &mut Value, tokens: &[String]) -> Result<Value, String> {
    let Some((last, parents)) = tokens.split_last() else {
        return Ok(std::mem::replace(document, Value::Null));
    };
    let parent = get_at_mut(document, parents)?;
    match parent {
        Value::Object(map) => map
            .remove(last)
            .ok_or_else(|| format!("path token [{last}] does not exist")),
        Value::Array(items) => {
            if last == "-" {
                return Err("'-' is not a valid remove target".to_owned());
            }
            let index = parse_array_index(last)?;
            if index >= items.len() {
                return Err(format!(
                    "array index [{index}] is out of bounds for remove (len {})",
                    items.len()
                ));
            }
            Ok(items.remove(index))
        }
        _ => Err(format!("cannot remove token [{last}] from a scalar parent")),
    }
}

fn replace_at(document: &mut Value, tokens: &[String], value: Value) -> Result<(), String> {
    let Some((last, parents)) = tokens.split_last() else {
        *document = value;
        return Ok(());
    };
    let parent = get_at_mut(document, parents)?;
    match parent {
        Value::Object(map) => {
            if !map.contains_key(last) {
                return Err(format!("path token [{last}] does not exist"));
            }
            map.insert(last.clone(), value);
            Ok(())
        }
        Value::Array(items) => {
            let index = parse_array_index(last)?;
            if index >= items.len() {
                return Err(format!(
                    "array index [{index}] is out of bounds for replace (len {})",
                    items.len()
                ));
            }
            items[index] = value;
            Ok(())
        }
        _ => Err(format!("cannot replace token [{last}] on a scalar parent")),
    }
}

fn json_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            if x == y {
                true
            } else {
                match (x.as_f64(), y.as_f64()) {
                    (Some(xf), Some(yf)) => xf == yf,
                    _ => false,
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(left, right)| json_equal(left, right))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(key, left)| y.get(key).is_some_and(|right| json_equal(left, right)))
        }
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_patch_supports_all_operations_and_is_atomic() {
        let mut doc = json!({
            "roles": {"admin": {"cluster_permissions": ["*"], "index_permissions": []}},
            "list": [1, 2]
        });
        let patch = json!([
            {"op": "add", "path": "/roles/viewer", "value": {"cluster_permissions": ["cluster_composite_ops"]}},
            {"op": "replace", "path": "/roles/admin/cluster_permissions", "value": ["cluster_monitor"]},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "copy", "from": "/roles/viewer", "path": "/roles/copied"},
            {"op": "move", "from": "/roles/copied", "path": "/roles/moved"},
            {"op": "test", "path": "/list/0", "value": 1},
            {"op": "remove", "path": "/list/1"}
        ]);
        apply_json_patch(&mut doc, &patch).expect("valid patch");
        assert_eq!(
            doc["roles"]["admin"]["cluster_permissions"],
            json!(["cluster_monitor"])
        );
        assert_eq!(
            doc["roles"]["moved"]["cluster_permissions"],
            json!(["cluster_composite_ops"])
        );
        assert_eq!(doc["list"], json!([1, 3]));

        let before = doc.clone();
        let bad = json!([
            {"op": "replace", "path": "/list/0", "value": 9},
            {"op": "remove", "path": "/missing"}
        ]);
        assert!(apply_json_patch(&mut doc, &bad).is_err());
        assert_eq!(doc, before, "failed patch must roll back atomically");
    }

    #[test]
    fn json_pointer_unescaping() {
        let mut doc = json!({"a/b": {"m~n": 1}});
        apply_json_patch(
            &mut doc,
            &json!([{"op": "replace", "path": "/a~1b/m~0n", "value": 2}]),
        )
        .expect("escaped pointer");
        assert_eq!(doc["a/b"]["m~n"], 2);
    }

    #[test]
    fn an_answer_written_back_keeps_the_password() {
        let store = SecurityConfigStore::new();
        store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({"password": "s3cret"}),
                "admin",
            )
            .expect("create user");
        let hash = store.get_raw("internalusers")["alice"]["hash"].clone();
        let mut shown = store.get_resource("internalusers", "alice").unwrap();
        shown["backend_roles"] = json!(["reader"]);
        store
            .upsert_resource("internalusers", "alice", shown, "admin")
            .expect("update user");
        let kept = store.get_raw("internalusers");
        assert_eq!(kept["alice"]["hash"], hash);
        assert_eq!(kept["alice"]["backend_roles"], json!(["reader"]));
    }

    #[test]
    fn internal_user_passwords_are_hashed_and_never_returned_plaintext() {
        let store = SecurityConfigStore::new();
        let outcome = store
            .upsert_resource(
                "internalusers",
                "alice",
                json!({"password": "s3cret", "roles": ["admin"]}),
                "admin",
            )
            .expect("create user");
        assert!(outcome.created);
        assert_eq!(store.current_security_epoch(), 1);
        let raw = store.get_raw("internalusers");
        assert!(!raw["alice"].to_string().contains("s3cret"));
        let hash = raw["alice"]["hash"].as_str().expect("bcrypt hash");
        assert!(hash.starts_with("$2"));
        assert_eq!(
            store
                .get_resource("internalusers", "alice")
                .unwrap()
                .get("password"),
            None
        );
        assert_eq!(
            store.get_resource("internalusers", "alice").unwrap()["hash"],
            ""
        );
        assert_eq!(store.get_collection("internalusers")["alice"]["hash"], "");

        let patched = store
            .patch_resource(
                "internalusers",
                "alice",
                &json!([{"op": "replace", "path": "/password", "value": "newpass"}]),
                "admin",
            )
            .expect("patch password");
        assert_eq!(patched.security_epoch, 2);
        let raw = store.get_raw("internalusers");
        assert!(!raw.to_string().contains("newpass"));
        assert_eq!(store.audit_events().len(), 2);
        assert_eq!(store.audit_events()[1].resource_id, "alice");
    }

    #[test]
    fn failed_patch_does_not_bump_epoch_or_record_audit() {
        let store = SecurityConfigStore::new();
        store
            .upsert_resource(
                "roles",
                "admin",
                json!({"cluster_permissions": ["*"]}),
                "admin",
            )
            .unwrap();
        let epoch = store.current_security_epoch();
        let events = store.audit_events().len();
        let err = store
            .patch_resource(
                "roles",
                "admin",
                &json!([
                    {"op": "replace", "path": "/cluster_permissions", "value": []},
                    {"op": "remove", "path": "/does_not_exist"}
                ]),
                "admin",
            )
            .expect_err("patch must fail");
        assert!(matches!(err, SecurityConfigError::InvalidPatch(_)));
        assert_eq!(store.current_security_epoch(), epoch);
        assert_eq!(store.audit_events().len(), events);
        assert_eq!(
            store.get_resource("roles", "admin").unwrap()["cluster_permissions"],
            json!(["*"])
        );
    }

    #[test]
    fn audit_callback_and_persistence_hook_fire_synchronously() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_cb = Arc::clone(&seen);
        let persisted = Arc::new(Mutex::new(Vec::new()));
        let persisted_cb = Arc::clone(&persisted);
        let store = SecurityConfigStore::new()
            .with_audit_callback(Arc::new(move |event| {
                seen_cb.lock().unwrap().push(event.clone());
            }))
            .with_persistence_hook(Arc::new(move |mutation| {
                persisted_cb.lock().unwrap().push(mutation.security_epoch);
                Ok(())
            }));
        store
            .replace_singleton("allowlist", json!({"enabled": true}), "admin")
            .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1);
        assert_eq!(persisted.lock().unwrap().as_slice(), &[1]);
        assert_eq!(store.get_collection("allowlist")["enabled"], true);
    }

    #[test]
    fn reads_continue_during_commit_stale_batch_is_ignored_and_timeout_requires_fence() {
        use std::sync::Condvar;
        use std::sync::mpsc;
        use std::time::Duration;

        struct GateSink {
            entered: mpsc::Sender<()>,
            release: (Mutex<bool>, Condvar),
            next_version: Mutex<u64>,
            fail_timeout: Mutex<bool>,
            fences: Mutex<u64>,
            committed: Mutex<Option<CommittedSecurityState>>,
        }

        impl SecurityStateSink for GateSink {
            fn persist_entry(
                &self,
                id: &str,
                raw: &str,
                epoch: u64,
                change: Option<(&str, &Value)>,
            ) -> QuorixResult<Option<u64>> {
                let mut fail = self.fail_timeout.lock().unwrap();
                if *fail {
                    *fail = false;
                    return Err(QuorixError::Timeout {
                        reason: "commit outcome unknown".to_owned(),
                    });
                }
                drop(fail);
                let _ = self.entered.send(());
                let (lock, cv) = &self.release;
                let mut go = lock.lock().unwrap();
                while !*go {
                    go = cv.wait(go).unwrap();
                }
                drop(go);
                let mut ver = self.next_version.lock().unwrap();
                *ver += 1;
                let state_version = *ver;
                *self.committed.lock().unwrap() = Some(CommittedSecurityState {
                    state_version,
                    state_epoch: epoch,
                    entries: vec![CommittedSecurityEntry {
                        id: id.to_owned(),
                        raw: raw.to_owned(),
                        doc_epoch: epoch,
                        value: change.map(|(_, v)| v.clone()),
                    }],
                    removed: Vec::new(),
                });
                Ok(Some(state_version))
            }

            fn leader_fence(&self) -> QuorixResult<()> {
                *self.fences.lock().unwrap() += 1;
                Ok(())
            }

            fn committed_batch(&self) -> QuorixResult<Option<CommittedSecurityState>> {
                Ok(self.committed.lock().unwrap().clone())
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let sink = Arc::new(GateSink {
            entered: entered_tx,
            release: (Mutex::new(false), Condvar::new()),
            next_version: Mutex::new(0),
            fail_timeout: Mutex::new(false),
            fences: Mutex::new(0),
            committed: Mutex::new(None),
        });
        let store = Arc::new(SecurityConfigStore::new());
        store.set_state_sink(Some(Arc::clone(&sink) as Arc<dyn SecurityStateSink>));

        let writer_store = Arc::clone(&store);
        let handle = std::thread::spawn(move || {
            writer_store.upsert_resource("roles", "r1", json!({"description": "v1"}), "admin")
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer entered persist");

        // Reads proceed while the writer is blocked in persist_entry.
        assert!(store.get_raw("roles").get("r1").is_none());
        let _ = store.access_for(UserIdentity::new("alice"), &[]);

        {
            let (lock, cv) = &sink.release;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        handle.join().expect("join writer").expect("commit v1");
        assert_eq!(store.get_raw("roles")["r1"]["description"], "v1");

        // Commit v2 and verify a delayed v1 batch cannot revert it or clear v2 state.
        store
            .upsert_resource("roles", "r1", json!({"description": "v2"}), "admin")
            .expect("commit v2");
        store
            .apply_committed_batch(CommittedSecurityState {
                state_version: 1,
                state_epoch: 1,
                entries: vec![CommittedSecurityEntry {
                    id: "roles".to_owned(),
                    raw: r#"{"epoch":1,"value":{"r1":{"description":"v1"}}}"#.to_owned(),
                    doc_epoch: 1,
                    value: Some(json!({"r1": {"description": "v1"}})),
                }],
                removed: Vec::new(),
            })
            .expect("ignore stale v1");
        assert_eq!(store.get_raw("roles")["r1"]["description"], "v2");

        // Unknown commit outcome returns Unavailable (503) and fences before the next write.
        *sink.fail_timeout.lock().unwrap() = true;
        let err = store
            .upsert_resource("roles", "r1", json!({"description": "v3"}), "admin")
            .expect_err("timeout error");
        assert!(matches!(err, SecurityConfigError::Unavailable(_)));
        assert_eq!(err.to_quorix_error().status_code(), 503);
        assert_eq!(*sink.fences.lock().unwrap(), 0);
        assert_eq!(store.get_raw("roles")["r1"]["description"], "v2");

        store
            .upsert_resource("roles", "r1", json!({"description": "v4"}), "admin")
            .expect("commit after fence");
        assert_eq!(*sink.fences.lock().unwrap(), 1);
        assert_eq!(store.get_raw("roles")["r1"]["description"], "v4");
    }

    #[test]
    fn delayed_lower_version_batch_cannot_revert_equal_value_newer_batch() {
        let store = SecurityConfigStore::new();
        let raw_v1 = r#"{"epoch":1,"value":{"r1":{"description":"v1"}}}"#.to_owned();
        let raw_v2 = r#"{"epoch":1,"value":{"r1":{"description":"v2"}}}"#.to_owned();

        store
            .apply_committed_batch(CommittedSecurityState {
                state_version: 1,
                state_epoch: 1,
                entries: vec![CommittedSecurityEntry {
                    id: "roles".to_owned(),
                    raw: raw_v1.clone(),
                    doc_epoch: 1,
                    value: Some(json!({"r1": {"description": "v1"}})),
                }],
                removed: Vec::new(),
            })
            .expect("apply v1");
        assert_eq!(store.get_raw("roles")["r1"]["description"], "v1");

        // Version 3 carries the same value as version 1 (for example after version 2 changed it
        // and version 3 restored it). Version 2 arriving late must still be rejected.
        store
            .apply_committed_batch(CommittedSecurityState {
                state_version: 3,
                state_epoch: 1,
                entries: vec![CommittedSecurityEntry {
                    id: "roles".to_owned(),
                    raw: raw_v1,
                    doc_epoch: 1,
                    value: Some(json!({"r1": {"description": "v1"}})),
                }],
                removed: Vec::new(),
            })
            .expect("apply v3");

        store
            .apply_committed_batch(CommittedSecurityState {
                state_version: 2,
                state_epoch: 1,
                entries: vec![CommittedSecurityEntry {
                    id: "roles".to_owned(),
                    raw: raw_v2,
                    doc_epoch: 1,
                    value: Some(json!({"r1": {"description": "v2"}})),
                }],
                removed: Vec::new(),
            })
            .expect("ignore stale v2");
        assert_eq!(store.get_raw("roles")["r1"]["description"], "v1");
    }

    #[test]
    fn stale_leader_stamp_refuses_write_without_mutating_state() {
        struct StampedSink {
            stamp: LeaderStamp,
            seen_stamp: Mutex<Option<LeaderStamp>>,
            fences: Mutex<u64>,
            reject: bool,
        }

        impl SecurityStateSink for StampedSink {
            fn persist_entry(
                &self,
                _id: &str,
                _raw: &str,
                _epoch: u64,
                _change: Option<(&str, &Value)>,
            ) -> QuorixResult<Option<u64>> {
                panic!("must call persist_entry_with_leader");
            }

            fn persist_entry_with_leader(
                &self,
                _id: &str,
                _raw: &str,
                _epoch: u64,
                _change: Option<(&str, &Value)>,
                expected_leader: Option<LeaderStamp>,
            ) -> QuorixResult<Option<u64>> {
                *self.seen_stamp.lock().unwrap() = expected_leader;
                if self.reject {
                    return Err(QuorixError::NotLeader {
                        leader_raft_id: Some(self.stamp.node_id),
                        leader_control_addr: None,
                        reason: "term changed".to_owned(),
                    });
                }
                Ok(Some(2))
            }

            fn wait_caught_up_stamp(&self) -> QuorixResult<Option<LeaderStamp>> {
                Ok(Some(self.stamp))
            }

            fn leader_fence(&self) -> QuorixResult<()> {
                *self.fences.lock().unwrap() += 1;
                Ok(())
            }
        }

        let stamp = LeaderStamp {
            term: 3,
            node_id: 1,
        };
        let sink = Arc::new(StampedSink {
            stamp,
            seen_stamp: Mutex::new(None),
            fences: Mutex::new(0),
            reject: true,
        });
        let store = SecurityConfigStore::new();
        store.set_state_sink(Some(Arc::clone(&sink) as Arc<dyn SecurityStateSink>));

        let err = store
            .upsert_resource("roles", "r1", json!({"description": "stale"}), "admin")
            .expect_err("not leader must fail");
        assert!(matches!(err, SecurityConfigError::Unavailable(_)));
        assert_eq!(*sink.seen_stamp.lock().unwrap(), Some(stamp));
        assert!(store.get_raw("roles").get("r1").is_none());
        assert!(!store.needs_fence.load(Ordering::Acquire));
        assert_eq!(*sink.fences.lock().unwrap(), 0);
    }

    #[test]
    fn audit_event_records_outcome_after_state_sink_proposal() {
        use crate::audit::{AuditLogger, AuditLoggerConfig, AuditRecord, AuditSink};

        struct RecordingSink {
            events: Arc<Mutex<Vec<(String, String)>>>,
        }

        impl AuditSink for RecordingSink {
            fn write_event(&self, record: &AuditRecord) -> Result<(), AuditError> {
                self.events
                    .lock()
                    .unwrap()
                    .push(("audit".to_owned(), record.status.clone()));
                Ok(())
            }
        }

        struct OutcomeSink {
            events: Arc<Mutex<Vec<(String, String)>>>,
            outcome: Mutex<Option<QuorixError>>,
        }

        impl SecurityStateSink for OutcomeSink {
            fn persist_entry(
                &self,
                _id: &str,
                _raw: &str,
                _epoch: u64,
                _change: Option<(&str, &Value)>,
            ) -> QuorixResult<Option<u64>> {
                let err = self.outcome.lock().unwrap().take();
                let tag = match &err {
                    None => "commit_ok",
                    Some(QuorixError::NotLeader { .. }) => "commit_rejected",
                    Some(_) => "commit_unknown",
                };
                self.events
                    .lock()
                    .unwrap()
                    .push(("sink".to_owned(), tag.to_owned()));
                match err {
                    None => Ok(Some(1)),
                    Some(e) => Err(e),
                }
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let logger = Arc::new(AuditLogger::with_config(
            Arc::new(RecordingSink {
                events: Arc::clone(&events),
            }),
            AuditLoggerConfig::default(),
        ));
        let sink = Arc::new(OutcomeSink {
            events: Arc::clone(&events),
            outcome: Mutex::new(Some(QuorixError::NotLeader {
                leader_raft_id: Some(2),
                leader_control_addr: None,
                reason: "lost lead".to_owned(),
            })),
        });
        let store = SecurityConfigStore::new().with_audit_logger(logger);
        store.set_state_sink(Some(Arc::clone(&sink) as Arc<dyn SecurityStateSink>));

        // Rejected proposal must be audited AFTER sink returns, with REJECTED status.
        assert!(
            store
                .upsert_resource("roles", "r1", json!({"description": "v1"}), "admin")
                .is_err()
        );
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                ("sink".to_owned(), "commit_rejected".to_owned()),
                ("audit".to_owned(), "REJECTED".to_owned()),
            ]
        );

        // Unknown outcome must be audited AFTER sink returns, with UNKNOWN status.
        events.lock().unwrap().clear();
        *sink.outcome.lock().unwrap() = Some(QuorixError::Timeout {
            reason: "timeout".to_owned(),
        });
        assert!(
            store
                .upsert_resource("roles", "r1", json!({"description": "v2"}), "admin")
                .is_err()
        );
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                ("sink".to_owned(), "commit_unknown".to_owned()),
                ("audit".to_owned(), "UNKNOWN".to_owned()),
            ]
        );

        // Committed proposal must be audited AFTER sink returns, with CREATED status.
        events.lock().unwrap().clear();
        *sink.outcome.lock().unwrap() = None;
        store
            .upsert_resource("roles", "r1", json!({"description": "v3"}), "admin")
            .expect("commit ok");
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                ("sink".to_owned(), "commit_ok".to_owned()),
                ("audit".to_owned(), "CREATED".to_owned()),
            ]
        );
    }

    #[test]
    fn io_commit_error_returns_503_unavailable() {
        struct IoFailSink;

        impl SecurityStateSink for IoFailSink {
            fn persist_entry(
                &self,
                _id: &str,
                _raw: &str,
                _epoch: u64,
                _change: Option<(&str, &Value)>,
            ) -> QuorixResult<Option<u64>> {
                Err(QuorixError::Io {
                    reason: "disk interrupted".to_owned(),
                    caused_by: None,
                })
            }
        }

        let store = SecurityConfigStore::new();
        store.set_state_sink(Some(Arc::new(IoFailSink)));
        let err = store
            .upsert_resource("roles", "r1", json!({"description": "v1"}), "admin")
            .expect_err("io error must fail");
        assert_eq!(
            err.to_quorix_error().status_code(),
            503,
            "unknown Io outcome must return 503, got {err:?}"
        );
    }
}
