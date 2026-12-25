//! Runtime integration between `quorix-http` and `quorix-plugins::quorix_ml`.
//!
//! Keeps [`crate::ml_handler::MlHttpState`] as the single source of truth for REST-managed
//! models, model groups, and connectors (with envelope-encrypted credentials only) while
//! executing outbound remote inference through `quorix_ml::RemoteConnectorClient`.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use quorix_plugins::quorix_ml::{
    ActionType, AeadAlgorithm, Connector, ConnectorAction, ConnectorClientConfig, ConnectorConfig,
    ConnectorCredentials, ConnectorProtocol, EncryptedCredentialStore, HttpMethod,
    KeyEncryptionProvider, ML_CONNECTOR_ALLOWED_ROLES, NodeRoleSet, RemoteClientConfig,
    RemoteConnectorClient, SsrfPolicy, extract_embeddings, extract_similarity_scores,
    extract_sparse_weights_batch,
};
use quorix_search::NeuralInferenceProvider;
use serde_json::{Value, json};

use crate::engine::ClusterSettings;
use crate::ml_handler::MlHttpState;

/// Default maximum outbound response bytes when `plugins.ml_commons.max_json_size` is unset.
pub const DEFAULT_ML_MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Hard ceiling on outbound response bytes configurable via `plugins.ml_commons.max_json_size`.
pub const MAX_ML_RESPONSE_BYTES_LIMIT: usize = 100_000_000;
/// Default outbound connector request timeout (seconds).
pub const DEFAULT_ML_CONNECTOR_TIMEOUT_SECS: u64 = 30;
/// Default maximum concurrent outbound connector HTTP calls per node.
pub const DEFAULT_ML_MAX_CONCURRENCY: usize = 32;
/// Default maximum concurrent synchronous `NeuralInferenceProvider` callers waiting on remote
/// model responses (kept separate from async connector concurrency so slow models cannot exhaust
/// search/write worker threads).
pub const DEFAULT_ML_MAX_SYNC_WAITERS: usize = 16;

/// Node-local ML Commons defaults loaded from `quorix.yml` before cluster settings override them.
#[derive(Debug, Clone, Default)]
pub struct MlNodeDefaults {
    /// `plugins.ml_commons.trusted_connector_endpoints_regex`
    pub trusted_connector_endpoints_regex: Option<Vec<String>>,
    /// `plugins.ml_commons.trusted_connector_private_endpoints_regex`
    pub trusted_connector_private_endpoints_regex: Option<Vec<String>>,
    /// `plugins.ml_commons.connector.private_ip_enabled`
    pub private_ip_enabled: Option<bool>,
    /// `plugins.ml_commons.connector.restricted_ip_patterns`
    pub restricted_ip_patterns: Option<Vec<String>>,
    /// `plugins.ml_commons.max_json_size`
    pub max_json_size: Option<usize>,
}

/// Shared per-engine runtime holding the ML connector HTTP client, SSRF policy, node role flags,
/// and KMS provider. Never holds a duplicate copy of models or connectors.
pub struct MlRuntime {
    kms: RwLock<Option<Arc<dyn KeyEncryptionProvider>>>,
    kms_error: RwLock<Option<String>>,
    node_roles: RwLock<NodeRoleSet>,
    node_defaults: RwLock<MlNodeDefaults>,
    client_config: RwLock<RemoteClientConfig>,
    ssrf_policy: RwLock<SsrfPolicy>,
    client: RwLock<RemoteConnectorClient>,
    runtime_handle: RwLock<Option<tokio::runtime::Handle>>,
    max_sync_waiters: AtomicUsize,
    sync_waiters_in_flight: Arc<AtomicUsize>,
}

struct SyncWaitGuard(Arc<AtomicUsize>);

impl Drop for SyncWaitGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl std::fmt::Debug for MlRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let has_kms = self
            .kms
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();
        let roles = *self
            .node_roles
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let private_ip = self
            .ssrf_policy
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .private_ip_enabled;
        f.debug_struct("MlRuntime")
            .field("has_kms", &has_kms)
            .field("node_roles", &roles)
            .field("private_ip_enabled", &private_ip)
            .finish_non_exhaustive()
    }
}

/// Computes the default maximum synchronous ML waiters for the given thread pools: at most half
/// of the smaller `search` / `write` pool size, and at least `1`.
#[must_use]
pub fn default_sync_waiters_for_pools(pools: &quorix_common::ThreadPoolRegistry) -> usize {
    let smallest = pools
        .pool(quorix_common::PoolKind::Search)
        .config()
        .threads
        .min(pools.pool(quorix_common::PoolKind::Write).config().threads);
    (smallest / 2).max(1)
}

impl Default for MlRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl MlRuntime {
    /// Creates a runtime with fail-closed OpenSearch 3.10.1 defaults (no KMS, private IPs disabled,
    /// default trusted connector endpoint regex allowlist).
    #[must_use]
    pub fn new() -> Self {
        let ssrf_policy = SsrfPolicy::default();
        let client_config = RemoteClientConfig {
            timeout: Duration::from_secs(DEFAULT_ML_CONNECTOR_TIMEOUT_SECS),
            max_retries: 0,
            retry_on_timeout: false,
            max_concurrency: DEFAULT_ML_MAX_CONCURRENCY,
            max_response_bytes: DEFAULT_ML_MAX_RESPONSE_BYTES,
            ssrf_policy: ssrf_policy.clone(),
            ..RemoteClientConfig::default()
        };
        let client = RemoteConnectorClient::new(client_config.clone());
        Self {
            kms: RwLock::new(None),
            kms_error: RwLock::new(None),
            node_roles: RwLock::new(NodeRoleSet {
                is_cluster_manager_voter: true,
                is_data: true,
                is_ingest: true,
                is_ml: true,
            }),
            node_defaults: RwLock::new(MlNodeDefaults::default()),
            client_config: RwLock::new(client_config),
            ssrf_policy: RwLock::new(ssrf_policy),
            client: RwLock::new(client),
            runtime_handle: RwLock::new(None),
            max_sync_waiters: AtomicUsize::new(DEFAULT_ML_MAX_SYNC_WAITERS),
            sync_waiters_in_flight: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Sets the maximum number of synchronous callers allowed to wait on remote ML inference
    /// simultaneously. Additional callers immediately fail with HTTP 429 (`CircuitBreaking`).
    pub fn set_max_sync_waiters(&self, limit: usize) {
        self.max_sync_waiters.store(limit.max(1), Ordering::Release);
    }

    /// Returns the configured maximum synchronous remote ML waiters.
    #[must_use]
    pub fn max_sync_waiters(&self) -> usize {
        self.max_sync_waiters.load(Ordering::Acquire)
    }

    fn acquire_sync_waiter(&self) -> QuorixResult<SyncWaitGuard> {
        let limit = self.max_sync_waiters.load(Ordering::Acquire).max(1);
        loop {
            let current = self.sync_waiters_in_flight.load(Ordering::Acquire);
            if current >= limit {
                return Err(QuorixError::CircuitBreaking {
                    reason: format!(
                        "too many concurrent synchronous ML inference requests waiting for remote models (limit={limit})"
                    ),
                    bytes_wanted: (current.saturating_add(1)) as u64,
                    bytes_limit: limit as u64,
                    durability: Some("TRANSIENT".to_owned()),
                });
            }
            if self
                .sync_waiters_in_flight
                .compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(SyncWaitGuard(Arc::clone(&self.sync_waiters_in_flight)));
            }
        }
    }

    /// Configures the envelope-encryption KMS provider used for connector credentials.
    pub fn set_kms(&self, kms: Arc<dyn KeyEncryptionProvider>) {
        *self.kms_error.write().unwrap_or_else(|p| p.into_inner()) = None;
        *self.kms.write().unwrap_or_else(|p| p.into_inner()) = Some(kms);
    }

    /// Records a KMS initialization failure so non-ML node functionality keeps running while
    /// credential operations return a clear error.
    pub fn set_kms_error(&self, reason: String) {
        *self.kms.write().unwrap_or_else(|p| p.into_inner()) = None;
        *self.kms_error.write().unwrap_or_else(|p| p.into_inner()) = Some(reason);
    }

    /// Clears the KMS provider (refuses storing or decrypting connector credentials).
    pub fn clear_kms(&self) {
        *self.kms.write().unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Returns the recorded KMS initialization failure, if any.
    #[must_use]
    pub fn kms_error(&self) -> Option<String> {
        self.kms_error
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Returns the configured KMS provider, if any.
    #[must_use]
    pub fn kms(&self) -> Option<Arc<dyn KeyEncryptionProvider>> {
        self.kms.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Sets the local node's role flags enforced when decrypting connector credentials.
    pub fn set_node_roles(&self, roles: NodeRoleSet) {
        *self.node_roles.write().unwrap_or_else(|p| p.into_inner()) = roles;
    }

    /// Returns the configured local node role flags.
    #[must_use]
    pub fn node_roles(&self) -> NodeRoleSet {
        *self.node_roles.read().unwrap_or_else(|p| p.into_inner())
    }

    /// Attaches a Tokio runtime handle used when synchronous callers invoke remote models.
    pub fn set_runtime_handle(&self, handle: tokio::runtime::Handle) {
        *self
            .runtime_handle
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Some(handle);
    }

    /// Applies node-level defaults from `quorix.yml` and rebuilds the connector client.
    pub fn apply_node_defaults(
        &self,
        defaults: MlNodeDefaults,
        cluster_settings: &ClusterSettings,
    ) -> QuorixResult<()> {
        let policy = build_ssrf_policy(&defaults, cluster_settings)?;
        let max_bytes = effective_max_response_bytes(&defaults, cluster_settings);
        self.install_policy_and_limits(policy, max_bytes);
        *self
            .node_defaults
            .write()
            .unwrap_or_else(|p| p.into_inner()) = defaults;
        Ok(())
    }

    /// Synchronizes dynamic `plugins.ml_commons.*` cluster settings into the live SSRF policy and
    /// connector client. Invalid values preserve the previous active policy.
    pub fn sync_from_cluster_settings(&self, cluster_settings: &ClusterSettings) {
        let defaults = self
            .node_defaults
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Ok(policy) = build_ssrf_policy(&defaults, cluster_settings) {
            let max_bytes = effective_max_response_bytes(&defaults, cluster_settings);
            self.install_policy_and_limits(policy, max_bytes);
        }
    }

    /// Overrides the connector client config directly (primarily for unit/integration tests).
    pub fn set_client_config(&self, config: RemoteClientConfig) {
        let policy = config.ssrf_policy.clone();
        let client = RemoteConnectorClient::new(config.clone());
        *self.ssrf_policy.write().unwrap_or_else(|p| p.into_inner()) = policy;
        *self
            .client_config
            .write()
            .unwrap_or_else(|p| p.into_inner()) = config;
        *self.client.write().unwrap_or_else(|p| p.into_inner()) = client;
    }

    /// Returns a cloned snapshot of the active [`SsrfPolicy`].
    #[must_use]
    pub fn ssrf_policy(&self) -> SsrfPolicy {
        self.ssrf_policy
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Returns a cloned handle to the active [`RemoteConnectorClient`].
    #[must_use]
    pub fn client(&self) -> RemoteConnectorClient {
        self.client
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn install_policy_and_limits(&self, policy: SsrfPolicy, max_response_bytes: usize) {
        let mut cfg = self
            .client_config
            .write()
            .unwrap_or_else(|p| p.into_inner());
        cfg.ssrf_policy = policy.clone();
        cfg.max_response_bytes = max_response_bytes;
        // Update the existing client in place so its semaphore and circuit breaker stay intact
        // and in-flight retry loops observe the new SSRF policy immediately.
        self.client
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .update_policy_and_limits(policy.clone(), max_response_bytes);
        *self.ssrf_policy.write().unwrap_or_else(|p| p.into_inner()) = policy;
    }

    fn block_on<F, T>(&self, fut: F) -> QuorixResult<T>
    where
        F: Future<Output = QuorixResult<T>> + Send + 'static,
        T: Send + 'static,
    {
        let _wait_guard = self.acquire_sync_waiter()?;
        if let Ok(current) = tokio::runtime::Handle::try_current() {
            match current.runtime_flavor() {
                tokio::runtime::RuntimeFlavor::MultiThread => {
                    return tokio::task::block_in_place(|| current.block_on(fut));
                }
                _ => {
                    let configured_mt = self
                        .runtime_handle
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                        .clone()
                        .filter(|h| {
                            h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
                        });
                    let (tx, rx) = std::sync::mpsc::channel();
                    std::thread::spawn(move || {
                        let res = if let Some(handle) = configured_mt {
                            handle.block_on(fut)
                        } else {
                            match tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build()
                            {
                                Ok(rt) => rt.block_on(fut),
                                Err(err) => Err(QuorixError::Internal {
                                    reason: format!(
                                        "failed to build tokio runtime for ML connector call: {err}"
                                    ),
                                    caused_by: None,
                                }),
                            }
                        };
                        let _ = tx.send(res);
                    });
                    return rx.recv().map_err(|_| QuorixError::Internal {
                        reason: "ML connector helper thread dropped result".to_owned(),
                        caused_by: None,
                    })?;
                }
            }
        }
        if let Some(handle) = self
            .runtime_handle
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
        {
            return handle.block_on(fut);
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| QuorixError::Internal {
                reason: format!("failed to build tokio runtime for ML connector call: {err}"),
                caused_by: None,
            })?;
        rt.block_on(fut)
    }
}

/// Validates a `plugins.ml_commons.*` setting sent via `_cluster/settings`.
pub(crate) fn validate_ml_cluster_setting(key: &str, raw_json: &str) -> QuorixResult<()> {
    match key {
        "plugins.ml_commons.keystore_path" | "plugins.ml_commons.master_key" => {
            Err(QuorixError::IllegalArgument {
                reason: format!(
                    "setting [{key}] is node-local only and cannot be set via cluster settings"
                ),
            })
        }
        "plugins.ml_commons.connector.private_ip_enabled" => {
            let parsed = parse_setting_bool(raw_json);
            if parsed.is_none() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Failed to parse value [{raw_json}] for setting [{key}]"),
                });
            }
            Ok(())
        }
        "plugins.ml_commons.trusted_connector_endpoints_regex" => {
            let patterns = parse_setting_string_list(raw_json)?;
            let _ = SsrfPolicy::from_patterns(patterns)?;
            Ok(())
        }
        "plugins.ml_commons.trusted_connector_private_endpoints_regex" => {
            let patterns = parse_setting_string_list(raw_json)?;
            let _ = SsrfPolicy::default().with_trusted_private_patterns(patterns)?;
            Ok(())
        }
        "plugins.ml_commons.connector.restricted_ip_patterns" => {
            let patterns = parse_setting_string_list(raw_json)?;
            let _ = SsrfPolicy::default().with_restricted_ip_patterns(patterns)?;
            Ok(())
        }
        "plugins.ml_commons.max_json_size" => {
            let parsed =
                parse_setting_usize(raw_json).ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("Failed to parse value [{raw_json}] for setting [{key}]"),
                })?;
            if parsed == 0 || parsed > MAX_ML_RESPONSE_BYTES_LIMIT {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "setting [{key}] must be between 1 and {MAX_ML_RESPONSE_BYTES_LIMIT}"
                    ),
                });
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Returns `true` when `before` and `after` differ on any `plugins.ml_commons.` key.
pub(crate) fn ml_settings_changed(before: &ClusterSettings, after: &ClusterSettings) -> bool {
    let prefix = "plugins.ml_commons.";
    before
        .persistent
        .iter()
        .filter(|(k, _)| k.starts_with(prefix))
        .ne(after
            .persistent
            .iter()
            .filter(|(k, _)| k.starts_with(prefix)))
        || before
            .transient
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .ne(after
                .transient
                .iter()
                .filter(|(k, _)| k.starts_with(prefix)))
}

fn raw_cluster_setting<'a>(settings: &'a ClusterSettings, key: &str) -> Option<&'a str> {
    settings
        .transient
        .get(key)
        .or_else(|| settings.persistent.get(key))
        .map(String::as_str)
}

fn build_ssrf_policy(
    defaults: &MlNodeDefaults,
    settings: &ClusterSettings,
) -> QuorixResult<SsrfPolicy> {
    let trusted_raw = raw_cluster_setting(
        settings,
        "plugins.ml_commons.trusted_connector_endpoints_regex",
    );
    let mut policy = if let Some(raw) = trusted_raw {
        SsrfPolicy::from_patterns(parse_setting_string_list(raw)?)?.with_require_allowlist(true)
    } else if let Some(ref pats) = defaults.trusted_connector_endpoints_regex {
        SsrfPolicy::from_patterns(pats)?.with_require_allowlist(true)
    } else {
        SsrfPolicy::default()
    };

    let private_enabled =
        raw_cluster_setting(settings, "plugins.ml_commons.connector.private_ip_enabled")
            .and_then(parse_setting_bool)
            .or(defaults.private_ip_enabled)
            .unwrap_or(false);
    policy = policy.with_private_ip_enabled(private_enabled);

    if let Some(raw) = raw_cluster_setting(
        settings,
        "plugins.ml_commons.trusted_connector_private_endpoints_regex",
    ) {
        policy = policy.with_trusted_private_patterns(parse_setting_string_list(raw)?)?;
    } else if let Some(ref pats) = defaults.trusted_connector_private_endpoints_regex {
        policy = policy.with_trusted_private_patterns(pats)?;
    }

    if let Some(raw) = raw_cluster_setting(
        settings,
        "plugins.ml_commons.connector.restricted_ip_patterns",
    ) {
        policy = policy.with_restricted_ip_patterns(parse_setting_string_list(raw)?)?;
    } else if let Some(ref pats) = defaults.restricted_ip_patterns {
        policy = policy.with_restricted_ip_patterns(pats)?;
    }

    Ok(policy)
}

fn effective_max_response_bytes(defaults: &MlNodeDefaults, settings: &ClusterSettings) -> usize {
    raw_cluster_setting(settings, "plugins.ml_commons.max_json_size")
        .and_then(parse_setting_usize)
        .or(defaults.max_json_size)
        .map(|n| n.clamp(1, MAX_ML_RESPONSE_BYTES_LIMIT))
        .unwrap_or(DEFAULT_ML_MAX_RESPONSE_BYTES)
}

fn parse_setting_bool(raw: &str) -> Option<bool> {
    let trimmed = raw.trim();
    if let Ok(Value::Bool(b)) = serde_json::from_str::<Value>(trimmed) {
        return Some(b);
    }
    if let Ok(Value::String(s)) = serde_json::from_str::<Value>(trimmed) {
        return s.trim().parse::<bool>().ok();
    }
    trimmed.parse::<bool>().ok()
}

fn parse_setting_usize(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if let Ok(Value::Number(n)) = serde_json::from_str::<Value>(trimmed) {
        return n.as_u64().and_then(|u| usize::try_from(u).ok());
    }
    if let Ok(Value::String(s)) = serde_json::from_str::<Value>(trimmed) {
        return s.trim().parse::<usize>().ok();
    }
    trimmed.parse::<usize>().ok()
}

fn parse_setting_string_list(raw: &str) -> QuorixResult<Vec<String>> {
    let trimmed = raw.trim();
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item.as_str().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("expected string regex element in [{trimmed}]"),
                })?;
                out.push(s.to_owned());
            }
            Ok(out)
        }
        Ok(Value::Null) => Ok(Vec::new()),
        Ok(Value::String(s)) => {
            if s.trim().is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![s])
            }
        }
        _ => {
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_owned()])
            }
        }
    }
}

/// Validates and parses a REST connector blueprint into a [`ConnectorConfig`].
pub(crate) fn parse_connector_config(body: &Value) -> QuorixResult<ConnectorConfig> {
    let name = body
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "connector name must not be empty".to_owned(),
        })?
        .to_owned();

    let description = body
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_owned);

    let version = match body.get("version") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Null) | None => "1".to_owned(),
        Some(other) => other.to_string(),
    };

    let mut parameters = BTreeMap::new();
    if let Some(Value::Object(map)) = body.get("parameters") {
        for (k, v) in map {
            parameters.insert(k.clone(), v.clone());
        }
    }

    let protocol = match body.get("protocol") {
        None | Some(Value::Null) => ConnectorProtocol::Http,
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "http" | "https" => ConnectorProtocol::Http,
            "aws_sigv4" | "aws_sig_v4" => {
                let service = parameters
                    .get("service_name")
                    .or_else(|| parameters.get("service"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let region = parameters
                    .get("region")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                ConnectorProtocol::AwsSigV4 { service, region }
            }
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unsupported connector protocol [{other}]"),
                });
            }
        },
        Some(obj @ Value::Object(_)) => {
            serde_json::from_value(obj.clone()).map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid connector protocol: {err}"),
            })?
        }
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "connector protocol must be a string or object".to_owned(),
            });
        }
    };

    let actions_arr = body
        .get("actions")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("connector [{name}] must define at least one action"),
        })?;

    let mut actions = Vec::with_capacity(actions_arr.len());
    for raw_action in actions_arr {
        let obj = raw_action
            .as_object()
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "connector action must be a JSON object".to_owned(),
            })?;
        let action_type = match obj
            .get("action_type")
            .and_then(Value::as_str)
            .unwrap_or("predict")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "predict" => ActionType::Predict,
            "batch_predict" => ActionType::BatchPredict,
            "execute" => ActionType::Execute,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unsupported connector action_type [{other}]"),
                });
            }
        };
        let method = match obj
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("POST")
            .trim()
            .to_ascii_uppercase()
            .as_str()
        {
            "GET" => HttpMethod::Get,
            "POST" => HttpMethod::Post,
            "PUT" => HttpMethod::Put,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unsupported connector HTTP method [{other}]"),
                });
            }
        };
        let url = obj
            .get("url")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("connector [{name}] action URL must not be empty"),
            })?;
        let mut headers = BTreeMap::new();
        if let Some(Value::Object(hmap)) = obj.get("headers") {
            for (k, v) in hmap {
                let s = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                headers.insert(k.clone(), s);
            }
        }
        let request_body = match obj.get("request_body") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(other) => Some(other.to_string()),
        };
        let pre_process_function = obj
            .get("pre_process_function")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let post_process_function = obj
            .get("post_process_function")
            .and_then(Value::as_str)
            .map(str::to_owned);

        actions.push(ConnectorAction {
            action_type,
            method,
            url,
            headers,
            request_body,
            pre_process_function,
            post_process_function,
        });
    }

    let client_config = match body.get("client_config") {
        None => None,
        Some(raw) => Some(ConnectorClientConfig::parse_value(raw)?),
    };

    let config = ConnectorConfig {
        name,
        description,
        version,
        protocol,
        parameters,
        actions,
        client_config,
    };
    config.validate()?;
    Ok(config)
}

/// Writes normalized `client_config` (all OpenSearch 3.10.1 defaults materialized) into a stored
/// connector JSON object, or removes it when `config.client_config` is `None`.
pub(crate) fn write_normalized_client_config(
    target: &mut serde_json::Map<String, Value>,
    config: &ConnectorConfig,
) -> QuorixResult<()> {
    match &config.client_config {
        Some(cc) => {
            let cc_val = serde_json::to_value(cc).map_err(|err| QuorixError::Internal {
                reason: format!("failed to serialize connector client_config: {err}"),
                caused_by: None,
            })?;
            target.insert("client_config".to_owned(), cc_val);
        }
        None => {
            target.remove("client_config");
        }
    }
    Ok(())
}

/// Validates and extracts plaintext credentials from a connector create/update body.
///
/// Missing, `null`, empty object, empty array, or non-object credentials return OpenSearch
/// 3.10.1's exact HTTP 400 message `"Connector credential is null or empty list"`.
pub(crate) fn parse_connector_credentials(body: &Value) -> QuorixResult<ConnectorCredentials> {
    let raw = body.get("credential").ok_or_else(empty_credential_err)?;
    let obj = raw.as_object().ok_or_else(empty_credential_err)?;
    if obj.is_empty() {
        return Err(empty_credential_err());
    }
    let mut creds = ConnectorCredentials::new();
    for (k, v) in obj {
        if k.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "connector credential key must not be empty".to_owned(),
            });
        }
        let val = v.as_str().ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("connector credential [{k}] must be a string"),
        })?;
        creds.insert(k.clone(), val.to_owned());
    }
    Ok(creds)
}

fn empty_credential_err() -> QuorixError {
    QuorixError::IllegalArgument {
        reason: "Connector credential is null or empty list".to_owned(),
    }
}

/// Validates every action URL in `config` against `policy` (after substituting `config.parameters`).
pub(crate) fn validate_connector_urls(
    config: &ConnectorConfig,
    policy: &SsrfPolicy,
) -> QuorixResult<()> {
    for action in &config.actions {
        let mut rendered = action.url.clone();
        for (k, v) in &config.parameters {
            let placeholder = format!("${{parameters.{k}}}");
            if rendered.contains(&placeholder) {
                let replacement = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                rendered = rendered.replace(&placeholder, &replacement);
            }
        }
        if rendered.contains("${parameters.") || rendered.contains("${credential.") {
            continue;
        }
        if let Err(err) = policy.validate_url(&rendered) {
            let msg = err.formatted_reason();
            if msg.contains("trusted_connector_endpoints_regex") {
                return Err(QuorixError::IllegalArgument {
                    reason: "Connector URL is not matching the trusted connector endpoint regex"
                        .to_owned(),
                });
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Seals connector credentials into an [`EncryptedCredentialStore`], refusing to proceed if no
/// KMS provider is configured.
pub(crate) fn seal_connector_credentials(
    connector_id: &str,
    plaintext: &ConnectorCredentials,
    runtime: &MlRuntime,
    version: u64,
) -> QuorixResult<EncryptedCredentialStore> {
    let kms = runtime.kms().ok_or_else(|| {
        if let Some(detail) = runtime.kms_error() {
            QuorixError::IllegalArgument {
                reason: format!("ML keystore unavailable; cannot store connector credentials: {detail}"),
            }
        } else {
            QuorixError::IllegalArgument {
                reason: "Cannot store connector credentials without a configured ML keystore or master key (set plugins.ml_commons.keystore_path, QUORIX_ML_KEYSTORE_PATH, or QUORIX_ML_MASTER_KEY)".to_owned(),
            }
        }
    })?;
    plaintext.seal(
        connector_id,
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        version,
        kms.as_ref(),
    )
}

/// Reconstructs a [`Connector`] from a stored JSON record in [`MlHttpState`].
pub(crate) fn connector_from_stored(cid: &str, raw: &Value) -> QuorixResult<Connector> {
    if raw
        .get("legacy_credential_dropped")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Connector [{cid}] credential was removed during upgrade because it was stored without encryption; enter the credential again with PUT /_plugins/_ml/connectors/{cid}"
            ),
        });
    }
    let config = parse_connector_config(raw)?;
    let enc_val = raw
        .get("encrypted_credentials")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("Connector [{cid}] has no encrypted credentials"),
        })?;
    let credentials: EncryptedCredentialStore =
        serde_json::from_value(enc_val.clone()).map_err(|err| QuorixError::IllegalArgument {
            reason: format!("Connector [{cid}] encrypted credential store is invalid: {err}"),
        })?;
    if credentials.is_empty() {
        return Err(empty_credential_err());
    }
    credentials.validate()?;
    Ok(Connector {
        id: cid.to_owned(),
        config,
        credentials,
    })
}

fn resolve_connector_from_model(
    state: &MlHttpState,
    model_id: &str,
    model: &Value,
) -> QuorixResult<Connector> {
    if let Some(connector_id) = model
        .get("connector_id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let raw_conn = state
            .get_connector_raw(connector_id)
            .ok_or_else(|| QuorixError::Typed {
                status: 404,
                error_type: "status_exception".to_owned(),
                reason: format!(
                    "Failed to find connector with the provided connector id: {connector_id}"
                ),
                caused_by: None,
            })?;
        return connector_from_stored(connector_id, &raw_conn);
    }
    if let Some(inline_conn) = model.get("connector").filter(|v| v.is_object()) {
        return connector_from_stored(&format!("{model_id}::inline"), inline_conn);
    }
    Err(QuorixError::IllegalArgument {
        reason: format!("Remote model [{model_id}] is missing connector_id"),
    })
}

/// Resolves a model and its encrypted connector from `state` without holding locks across I/O.
fn resolve_remote_connector(
    state: &MlHttpState,
    model_id: &str,
) -> QuorixResult<(Value, Connector)> {
    let model = state
        .get_model(model_id)
        .ok_or_else(|| QuorixError::Typed {
            status: 404,
            error_type: "status_exception".to_owned(),
            reason: format!("Failed to find model with the provided model id: {model_id}"),
            caused_by: None,
        })?;
    crate::ml_handler::check_model_access_for_inference(state, model_id, &model)?;
    let algo = model.get("algorithm").and_then(Value::as_str).unwrap_or("");
    if !algo.eq_ignore_ascii_case("REMOTE") {
        return Err(quorix_search::model_unavailable_error(model_id));
    }
    let connector = resolve_connector_from_model(state, model_id, &model)?;
    Ok((model, connector))
}

fn map_remote_error(err: QuorixError) -> QuorixError {
    match err {
        QuorixError::ServiceUnavailable { reason } => QuorixError::Typed {
            status: 500,
            error_type: "status_exception".to_owned(),
            reason,
            caused_by: None,
        },
        other => other,
    }
}

fn require_kms(runtime: &MlRuntime) -> QuorixResult<Arc<dyn KeyEncryptionProvider>> {
    runtime.kms().ok_or_else(|| {
        if let Some(detail) = runtime.kms_error() {
            QuorixError::IllegalArgument {
                reason: format!("ML keystore unavailable; cannot decrypt connector credentials: {detail}"),
            }
        } else {
            QuorixError::IllegalArgument {
                reason: "Cannot decrypt ML connector credentials without a configured ML keystore or master key (set plugins.ml_commons.keystore_path, QUORIX_ML_KEYSTORE_PATH, or QUORIX_ML_MASTER_KEY)".to_owned(),
            }
        }
    })
}

fn execute_remote_connector(
    runtime: &MlRuntime,
    connector: Connector,
    action: ActionType,
    params: BTreeMap<String, Value>,
) -> QuorixResult<quorix_plugins::quorix_ml::ConnectorResponse> {
    let kms = require_kms(runtime)?;
    let client = runtime.client();
    let roles = runtime.node_roles();
    runtime
        .block_on(async move {
            client
                .execute(&connector, action, &params, roles, kms.as_ref())
                .await
        })
        .map_err(map_remote_error)
}

async fn execute_remote_connector_async(
    runtime: &MlRuntime,
    connector: Connector,
    action: ActionType,
    params: BTreeMap<String, Value>,
) -> QuorixResult<quorix_plugins::quorix_ml::ConnectorResponse> {
    let kms = require_kms(runtime)?;
    let client = runtime.client();
    let roles = runtime.node_roles();
    client
        .execute(&connector, action, &params, roles, kms.as_ref())
        .await
        .map_err(map_remote_error)
}

fn pick_predict_action(connector: &Connector) -> ActionType {
    if connector.config.action(ActionType::BatchPredict).is_some() {
        ActionType::BatchPredict
    } else {
        ActionType::Predict
    }
}

fn empty_tensors_error() -> QuorixError {
    QuorixError::Typed {
        status: 500,
        error_type: "null_pointer_exception".to_owned(),
        reason: "Cannot invoke \"java.util.List.iterator()\" because \"tensorsList\" is null"
            .to_owned(),
        caused_by: None,
    }
}

/// [`NeuralInferenceProvider`] backed directly by [`MlHttpState`] and [`MlRuntime`].
///
/// Never falls back to synthetic/placeholder vectors.
#[derive(Debug, Clone)]
pub struct MlHttpNeuralProvider {
    ml_state: Arc<MlHttpState>,
    ml_runtime: Arc<MlRuntime>,
}

impl MlHttpNeuralProvider {
    /// Creates a provider reading models/connectors from `ml_state` and executing outbound HTTP
    /// calls through `ml_runtime`.
    #[must_use]
    pub const fn new(ml_state: Arc<MlHttpState>, ml_runtime: Arc<MlRuntime>) -> Self {
        Self {
            ml_state,
            ml_runtime,
        }
    }
}

impl NeuralInferenceProvider for MlHttpNeuralProvider {
    fn embed_dense(&self, model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        if model_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "model_id is required for dense embedding inference".to_owned(),
            });
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let (_model, connector) = resolve_remote_connector(&self.ml_state, model_id)?;
        let action = pick_predict_action(&connector);
        let arr = Value::Array(texts.iter().map(|t| Value::String(t.clone())).collect());
        let mut params = BTreeMap::new();
        params.insert("text_docs".to_owned(), arr.clone());
        params.insert("texts".to_owned(), arr.clone());
        params.insert("input".to_owned(), arr);
        if texts.len() == 1 {
            params.insert("text".to_owned(), Value::String(texts[0].clone()));
        }
        let connector_id = connector.id.clone();
        let resp = execute_remote_connector(&self.ml_runtime, connector, action, params)?;
        let extracted = resp
            .output
            .as_ref()
            .and_then(extract_embeddings)
            .ok_or_else(|| QuorixError::Typed {
                status: 500,
                error_type: "m_l_exception".to_owned(),
                reason: format!(
                    "Fail to execute PREDICT in connector [{connector_id}]: response did not contain embeddings"
                ),
                caused_by: None,
            })?;
        if extracted.is_empty() {
            return Err(empty_tensors_error());
        }
        if extracted.len() != texts.len() {
            return Err(QuorixError::Typed {
                status: 500,
                error_type: "m_l_exception".to_owned(),
                reason: format!(
                    "remote connector [{connector_id}] returned {} embeddings for {} inputs",
                    extracted.len(),
                    texts.len()
                ),
                caused_by: None,
            });
        }
        Ok(extracted)
    }

    fn embed_text_image(
        &self,
        model_id: &str,
        text: Option<&str>,
        image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        if model_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "model_id is required for text_image_embedding inference".to_owned(),
            });
        }
        if text.is_none() && image_b64.is_none() {
            return Err(QuorixError::IllegalArgument {
                reason: "text_image_embedding requires at least one of [text] or [image]"
                    .to_owned(),
            });
        }
        let (_model, connector) = resolve_remote_connector(&self.ml_state, model_id)?;
        let mut params = BTreeMap::new();
        if let Some(t) = text {
            params.insert("text".to_owned(), Value::String(t.to_owned()));
            params.insert("text_docs".to_owned(), json!([t]));
        }
        if let Some(img) = image_b64 {
            params.insert("image".to_owned(), Value::String(img.to_owned()));
        }
        let connector_id = connector.id.clone();
        let resp =
            execute_remote_connector(&self.ml_runtime, connector, ActionType::Predict, params)?;
        let mut extracted = resp
            .output
            .as_ref()
            .and_then(extract_embeddings)
            .ok_or_else(|| QuorixError::Typed {
                status: 500,
                error_type: "m_l_exception".to_owned(),
                reason: format!(
                    "Fail to execute PREDICT in connector [{connector_id}]: response did not contain multimodal embedding"
                ),
                caused_by: None,
            })?;
        if extracted.is_empty() {
            return Err(empty_tensors_error());
        }
        Ok(extracted.remove(0))
    }

    fn encode_sparse(
        &self,
        model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        if model_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "model_id is required for sparse encoding inference".to_owned(),
            });
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let (_model, connector) = resolve_remote_connector(&self.ml_state, model_id)?;
        let action = pick_predict_action(&connector);
        let arr = Value::Array(texts.iter().map(|t| Value::String(t.clone())).collect());
        let mut params = BTreeMap::new();
        params.insert("text_docs".to_owned(), arr.clone());
        params.insert("texts".to_owned(), arr);
        if texts.len() == 1 {
            params.insert("text".to_owned(), Value::String(texts[0].clone()));
        }
        let connector_id = connector.id.clone();
        let resp = execute_remote_connector(&self.ml_runtime, connector, action, params)?;
        let maps = resp
            .output
            .as_ref()
            .and_then(extract_sparse_weights_batch)
            .ok_or_else(|| QuorixError::Typed {
                status: 500,
                error_type: "m_l_exception".to_owned(),
                reason: format!(
                    "Fail to execute PREDICT in connector [{connector_id}]: response did not contain sparse weights"
                ),
                caused_by: None,
            })?;
        if maps.is_empty() {
            return Err(empty_tensors_error());
        }
        if maps.len() != texts.len() {
            return Err(QuorixError::Typed {
                status: 500,
                error_type: "m_l_exception".to_owned(),
                reason: format!(
                    "remote connector [{connector_id}] returned {} sparse maps for {} inputs",
                    maps.len(),
                    texts.len()
                ),
                caused_by: None,
            });
        }
        Ok(maps.into_iter().map(|m| m.into_iter().collect()).collect())
    }

    fn rerank(&self, model_id: &str, query: &str, documents: &[String]) -> QuorixResult<Vec<f32>> {
        if model_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "model_id is required for rerank inference".to_owned(),
            });
        }
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let (_model, connector) = resolve_remote_connector(&self.ml_state, model_id)?;
        let connector_id = connector.id.clone();
        let has_post_process = connector
            .config
            .action(ActionType::Predict)
            .and_then(|a| a.post_process_function.as_deref())
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let kms = require_kms(&self.ml_runtime)?;
        let client = self.ml_runtime.client();
        let roles = self.ml_runtime.node_roles();
        let query_owned = query.to_owned();
        let docs_owned = documents.to_vec();
        let resp = self
            .ml_runtime
            .block_on(async move {
                client
                    .execute_text_similarity(
                        &connector,
                        ActionType::Predict,
                        &query_owned,
                        &docs_owned,
                        roles,
                        kms.as_ref(),
                    )
                    .await
            })
            .map_err(map_remote_error)?;
        extract_similarity_scores(
            resp.output.as_ref(),
            has_post_process,
            &connector_id,
            documents.len(),
        )
    }

    fn generate_rag(
        &self,
        model_id: &str,
        prompt: &str,
        context_docs: &[String],
    ) -> QuorixResult<String> {
        let (_model, connector) = resolve_remote_connector(&self.ml_state, model_id)?;
        let mut params = BTreeMap::new();
        params.insert("prompt".to_owned(), Value::String(prompt.to_owned()));
        params.insert(
            "context".to_owned(),
            Value::String(context_docs.join("\n---\n")),
        );
        params.insert(
            "documents".to_owned(),
            Value::Array(
                context_docs
                    .iter()
                    .map(|d| Value::String(d.clone()))
                    .collect(),
            ),
        );
        let resp =
            execute_remote_connector(&self.ml_runtime, connector, ActionType::Predict, params)?;
        if let Some(val) = resp.output.as_ref()
            && let Some(text) = extract_rag_text(val)
        {
            return Ok(text);
        }
        Err(QuorixError::Typed {
            status: 500,
            error_type: "m_l_exception".to_owned(),
            reason: "remote connector response did not contain text output".to_owned(),
            caused_by: None,
        })
    }
}

fn extract_rag_text(val: &Value) -> Option<String> {
    match val {
        Value::String(s) => Some(s.clone()),
        Value::Object(map) => map
            .get("answer")
            .or_else(|| map.get("text"))
            .or_else(|| map.get("output"))
            .or_else(|| map.get("response"))
            .or_else(|| map.get("content"))
            .and_then(extract_rag_text),
        Value::Array(items) => items.first().and_then(extract_rag_text),
        _ => None,
    }
}

/// Executes batched sentence-highlighting inference against a registered remote model.
///
/// Reuses `resolve_remote_connector` (caller model-group RBAC, connector lookup, KMS decryption,
/// SSRF checks, concurrency limits, circuit breaker, timeout, and `max_json_size`).
pub(crate) fn highlight_sentences_remote(
    state: &MlHttpState,
    runtime: &MlRuntime,
    model_id: &str,
    items: &[(String, String)],
) -> QuorixResult<Value> {
    if items.is_empty() {
        return Ok(json!({ "highlights": [] }));
    }
    let model = state
        .get_model(model_id)
        .ok_or_else(|| QuorixError::Typed {
            status: 404,
            error_type: "status_exception".to_owned(),
            reason: format!("Failed to find model with the provided model id: {model_id}"),
            caused_by: None,
        })?;
    crate::ml_handler::check_model_access_for_inference(state, model_id, &model)?;
    let algo = model.get("algorithm").and_then(Value::as_str).unwrap_or("");
    if !algo.eq_ignore_ascii_case("REMOTE") {
        let model_type = if algo.is_empty() { "UNKNOWN" } else { algo };
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Model [{model_id}] with type [{model_type}] does not support batch inference. Batch inference is only supported for REMOTE models. Please set 'batch_inference' to false or use a remote model."
            ),
        });
    }
    let (_, connector) = resolve_remote_connector(state, model_id)?;
    let action = pick_predict_action(&connector);
    let inputs = Value::Array(
        items
            .iter()
            .map(|(q, ctx)| json!({ "question": q, "context": ctx }))
            .collect(),
    );
    let mut params = BTreeMap::new();
    params.insert("inputs".to_owned(), inputs);
    if items.len() == 1 {
        params.insert("question".to_owned(), Value::String(items[0].0.clone()));
        params.insert("context".to_owned(), Value::String(items[0].1.clone()));
    }
    let resp = execute_remote_connector(runtime, connector, action, params)?;
    if let Some(val) = resp.output.or(resp.raw_json) {
        return Ok(val);
    }
    if !resp.raw_body.is_empty() {
        return serde_json::from_slice::<Value>(&resp.raw_body).map_err(|err| {
            QuorixError::IllegalArgument {
                reason: format!("Invalid JSON format: {err}"),
            }
        });
    }
    Err(QuorixError::Typed {
        status: 500,
        error_type: "m_l_exception".to_owned(),
        reason: "remote connector returned an empty response body".to_owned(),
        caused_by: None,
    })
}

/// Executes `POST /_plugins/_ml/models/{model_id}/_predict` against the model's real remote
/// connector and returns an OpenSearch 3.10.1 `inference_results` JSON payload.
pub(crate) fn predict_model_http(
    state: &MlHttpState,
    runtime: &MlRuntime,
    model_id: &str,
    body: &Value,
) -> QuorixResult<Value> {
    let (connector, action, params, model_type) = prepare_predict_http(state, model_id, body)?;
    let resp = execute_remote_connector(runtime, connector, action, params)?;
    format_predict_http_response(resp, &model_type)
}

/// Async variant of [`predict_model_http`] so HTTP handlers await outbound I/O directly without
/// blocking Tokio worker threads with `block_in_place`.
pub(crate) async fn predict_model_http_async(
    state: &MlHttpState,
    runtime: &MlRuntime,
    model_id: &str,
    body: &Value,
) -> QuorixResult<Value> {
    let (connector, action, params, model_type) = prepare_predict_http(state, model_id, body)?;
    let resp = execute_remote_connector_async(runtime, connector, action, params).await?;
    format_predict_http_response(resp, &model_type)
}

fn prepare_predict_http(
    state: &MlHttpState,
    model_id: &str,
    body: &Value,
) -> QuorixResult<(Connector, ActionType, BTreeMap<String, Value>, String)> {
    let model = state
        .get_model(model_id)
        .ok_or_else(|| QuorixError::Typed {
            status: 404,
            error_type: "status_exception".to_owned(),
            reason: "Failed to find model".to_owned(),
            caused_by: None,
        })?;
    let algo = model.get("algorithm").and_then(Value::as_str).unwrap_or("");
    if !algo.eq_ignore_ascii_case("REMOTE") {
        return Err(quorix_search::model_unavailable_error(model_id));
    }
    let connector = resolve_connector_from_model(state, model_id, &model)?;

    let mut params = BTreeMap::new();
    if let Some(obj) = body.as_object() {
        for (k, v) in obj {
            if k == "parameters"
                && let Some(pobj) = v.as_object()
            {
                for (pk, pv) in pobj {
                    params.insert(pk.clone(), pv.clone());
                }
            } else {
                params.insert(k.clone(), v.clone());
            }
        }
    }
    let model_type = model
        .get("model_config")
        .and_then(|c| c.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();

    let action = pick_predict_action(&connector);
    Ok((connector, action, params, model_type))
}

fn format_predict_http_response(
    resp: quorix_plugins::quorix_ml::ConnectorResponse,
    model_type: &str,
) -> QuorixResult<Value> {
    let out_val = resp
        .output
        .or(resp.raw_json)
        .ok_or_else(|| QuorixError::Typed {
            status: 500,
            error_type: "m_l_exception".to_owned(),
            reason: "remote connector returned an empty response body".to_owned(),
            caused_by: None,
        })?;

    if out_val.get("inference_results").is_some() {
        return Ok(out_val);
    }
    if out_val.get("dataAsMap").is_some() {
        return Ok(json!({
            "inference_results": [{
                "output": [out_val],
                "status_code": resp.status,
            }]
        }));
    }
    if model_type.eq_ignore_ascii_case("SPARSE_ENCODING")
        || model_type.eq_ignore_ascii_case("SPARSE_TOKENIZE")
    {
        if let Some(maps) = extract_sparse_weights_batch(&out_val) {
            if maps.is_empty() {
                return Err(empty_tensors_error());
            }
            return Ok(json!({
                "inference_results": [{
                    "output": [{
                        "name": "response",
                        "dataAsMap": { "response": maps }
                    }],
                    "status_code": resp.status,
                }]
            }));
        }
    } else if let Some(vecs) = extract_embeddings(&out_val) {
        if vecs.is_empty() {
            return Err(empty_tensors_error());
        }
        let results: Vec<Value> = vecs
            .into_iter()
            .map(|v| {
                let dim = v.len();
                json!({
                    "output": [{
                        "name": "sentence_embedding",
                        "data_type": "FLOAT32",
                        "shape": [dim],
                        "data": v,
                    }],
                    "status_code": resp.status,
                })
            })
            .collect();
        return Ok(json!({ "inference_results": results }));
    }

    Ok(json!({
        "inference_results": [{
            "output": [{
                "name": "response",
                "dataAsMap": { "response": out_val }
            }],
            "status_code": resp.status,
        }]
    }))
}
