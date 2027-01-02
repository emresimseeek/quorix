//! Per-node runtime configuration and endpoint parsing for cross-cluster HTTP(S) calls.
//!
//! Kept free of HTTP handler dependencies so [`SingleNodeEngine`](crate::engine::SingleNodeEngine)
//! can hold [`RemoteClusterRuntime`] directly below the handler layer.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use quorix_cluster::{RemoteClusterConfig, RemoteClusterRegistry};
use quorix_common::{QuorixError, QuorixResult, wildcard_match};
use tokio::sync::Semaphore;

/// Upper bound on HTTP response bytes accepted from a remote cluster or reindex target (100 MiB).
pub const MAX_RESPONSE_BYTES: usize = 100 * 1024 * 1024;

/// Upper bound on concurrent outbound remote cluster HTTP(S) calls per node.
const MAX_CONCURRENT_REMOTE_CALLS: usize = 64;

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

/// `scheme://host:port/path` as `java.net.URI` reads it: the port is required.
pub fn split_host(host: &str) -> Option<(String, String, u16, String)> {
    if host.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return None;
    }
    let (scheme, rest) = host.split_once("://")?;
    let mut chars = scheme.chars();
    let first = chars.next()?;
    if !first.is_ascii_alphabetic()
        || !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        return None;
    }
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(end);
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    let (name, port) = if authority.starts_with('[') {
        let close = authority.find(']')?;
        (
            &authority[..=close],
            authority[close + 1..].strip_prefix(':')?,
        )
    } else {
        authority.rsplit_once(':')?
    };
    if name.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let path_end = tail.find(['?', '#']).unwrap_or(tail.len());
    Some((
        scheme.to_owned(),
        name.to_owned(),
        port.parse().ok()?,
        tail[..path_end].to_owned(),
    ))
}

/// Basic Auth credentials for one remote cluster, loaded strictly from the node config file or
/// environment (never from cluster settings).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct RemoteClusterCredentials {
    /// Username sent to the remote cluster.
    pub username: Option<String>,
    /// Password sent to the remote cluster.
    pub password: Option<String>,
}

impl RemoteClusterCredentials {
    /// Returns `true` when either a username or a password is configured.
    #[must_use]
    pub const fn has_credentials(&self) -> bool {
        self.username.is_some() || self.password.is_some()
    }
}

impl fmt::Debug for RemoteClusterCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteClusterCredentials")
            .field("username", &self.username.as_deref().map(|_| "<set>"))
            .field("password", &self.password.as_deref().map(|_| "<redacted>"))
            .finish()
    }
}

/// Per-node runtime state for cross-cluster HTTP(S) calls: allowlist, operator-configured static
/// seeds/configs, and credentials that never enter cluster state.
#[derive(Debug)]
pub struct RemoteClusterRuntime {
    allowlist: RwLock<Vec<String>>,
    static_configs: RwLock<BTreeMap<String, RemoteClusterConfig>>,
    static_seeds: RwLock<BTreeMap<String, BTreeSet<String>>>,
    credentials: RwLock<BTreeMap<String, RemoteClusterCredentials>>,
    max_response_bytes: AtomicUsize,
    round_robin: AtomicUsize,
    pub call_permits: Arc<Semaphore>,
}

impl Default for RemoteClusterRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl RemoteClusterRuntime {
    /// Creates an empty runtime with a closed (deny-all) allowlist for runtime-set addresses.
    #[must_use]
    pub fn new() -> Self {
        Self {
            allowlist: RwLock::new(Vec::new()),
            static_configs: RwLock::new(BTreeMap::new()),
            static_seeds: RwLock::new(BTreeMap::new()),
            credentials: RwLock::new(BTreeMap::new()),
            max_response_bytes: AtomicUsize::new(MAX_RESPONSE_BYTES),
            round_robin: AtomicUsize::new(0),
            call_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_REMOTE_CALLS)),
        }
    }

    /// Sets `cluster.remote.allowlist` (`host:port` patterns where `*` matches any run).
    pub fn set_allowlist(&self, patterns: Vec<String>) {
        *self
            .allowlist
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = patterns;
    }

    /// Installs credentials loaded from node config file or environment.
    pub fn set_credentials(&self, creds: BTreeMap<String, RemoteClusterCredentials>) {
        *self
            .credentials
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = creds;
    }

    /// Sets credentials for one remote cluster alias.
    pub fn set_alias_credentials(&self, alias: impl Into<String>, creds: RemoteClusterCredentials) {
        self.credentials
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(alias.into(), creds);
    }

    /// Overrides the maximum response size accepted from a remote cluster (bounded to 100 MiB).
    pub fn set_max_response_bytes(&self, bytes: usize) {
        self.max_response_bytes
            .store(bytes.clamp(1, MAX_RESPONSE_BYTES), Ordering::Relaxed);
    }

    pub fn max_response_bytes(&self) -> usize {
        self.max_response_bytes.load(Ordering::Relaxed)
    }

    /// Registers a static remote cluster config from node startup configuration and records its
    /// exact seed endpoints (scheme, host, port, and path prefix) as operator-trusted for that
    /// alias.
    pub fn register_static(
        &self,
        registry: &RemoteClusterRegistry,
        config: RemoteClusterConfig,
    ) -> QuorixResult<()> {
        let mut trusted = BTreeSet::new();
        for raw in effective_addresses(&config) {
            if let Ok(parsed) = parse_seed_endpoint(raw) {
                trusted.insert(parsed.endpoint_key());
            }
        }
        let alias = config.alias.clone();
        let mut static_configs = self
            .static_configs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut static_seeds = self
            .static_seeds
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        registry.register(config.clone())?;
        static_configs.insert(alias.clone(), config);
        static_seeds.insert(alias, trusted);
        Ok(())
    }

    pub fn credentials_for(&self, alias: &str) -> Option<RemoteClusterCredentials> {
        self.credentials
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(alias)
            .cloned()
    }

    pub fn is_static_endpoint(&self, alias: &str, seed: &ParsedSeed) -> bool {
        let key = seed.endpoint_key();
        self.static_seeds
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(alias)
            .is_some_and(|seeds| seeds.contains(&key))
    }

    pub fn is_allowed(&self, alias: &str, seed: &ParsedSeed) -> bool {
        let authority = seed.authority();
        let in_allowlist = self
            .allowlist
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|pattern| wildcard_match(pattern, &authority));
        if in_allowlist {
            return true;
        }
        self.is_static_endpoint(alias, seed)
    }

    pub(crate) fn static_configs_snapshot(&self) -> BTreeMap<String, RemoteClusterConfig> {
        self.static_configs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn next_seed_offset(&self) -> usize {
        self.round_robin.fetch_add(1, Ordering::Relaxed)
    }
}

/// Parsed HTTP(S) endpoint for a remote cluster seed or proxy address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSeed {
    /// `"http"` or `"https"`.
    pub scheme: String,
    /// Lowercase host (with brackets if IPv6).
    pub host: String,
    /// TCP port (1..=65535).
    pub port: u16,
    /// Optional base path prefix without trailing slash.
    pub path_prefix: String,
}

impl ParsedSeed {
    /// Canonical `host:port` authority string.
    #[must_use]
    pub fn authority(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    /// Canonical `scheme://host:port(/prefix)?` endpoint key used to bind credentials to static
    /// operator-configured targets and prevent TLS downgrade.
    #[must_use]
    pub fn endpoint_key(&self) -> String {
        format!(
            "{}://{}:{}{}",
            self.scheme, self.host, self.port, self.path_prefix
        )
    }
}

/// Parses `http(s)://host:port(/prefix)?` or bare `host:port` (defaulting to `http`).
/// Rejects embedded credentials, wildcards, query strings, fragments, and control characters.
pub fn parse_seed_endpoint(raw: &str) -> QuorixResult<ParsedSeed> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(illegal("remote cluster seed must not be empty"));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(illegal(
            "remote cluster seed must not contain whitespace or control characters",
        ));
    }
    if trimmed.contains('@') {
        return Err(illegal(
            "remote cluster seed must not embed credentials; configure username and password in the node config file or environment",
        ));
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        return Err(illegal(
            "remote cluster seed must not contain query strings or fragments",
        ));
    }
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };
    let (scheme, host, port, path) = split_host(&candidate).ok_or_else(|| {
        illegal(
            "remote cluster seed must be [http(s)://]host:port(/prefix)? but was invalid"
                .to_string(),
        )
    })?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(illegal(format!(
            "unsupported remote cluster scheme [{scheme}]; only [http] and [https] are allowed"
        )));
    }
    if port == 0 {
        return Err(illegal(
            "remote cluster seed port must be between 1 and 65535",
        ));
    }
    let host_lower = host.to_ascii_lowercase();
    if host_lower.contains('*') || path.contains("..") {
        return Err(illegal(
            "remote cluster seed must not contain wildcards or path traversal",
        ));
    }
    Ok(ParsedSeed {
        scheme,
        host: host_lower,
        port,
        path_prefix: path.trim_end_matches('/').to_owned(),
    })
}

pub fn effective_addresses(config: &RemoteClusterConfig) -> Vec<&str> {
    if config.mode.eq_ignore_ascii_case("proxy")
        && let Some(proxy) = config.proxy_address.as_deref()
        && !proxy.trim().is_empty()
    {
        return vec![proxy.trim()];
    }
    config
        .seeds
        .iter()
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .collect()
}

/// Returns `true` when `key` is a remote-cluster setting that must never be stored in or read
/// from dynamic cluster settings (credentials, allowlist, TLS config).
#[must_use]
pub fn is_forbidden_cluster_setting(key: &str) -> bool {
    if key == "cluster.remote.allowlist" || key.starts_with("cluster.remote.ssl.") {
        return true;
    }
    if let Some(rest) = key.strip_prefix("cluster.remote.")
        && let Some((_alias, field)) = rest.split_once('.')
    {
        return matches!(field, "username" | "password" | "api_key" | "headers")
            || field.starts_with("headers.")
            || field.starts_with("ssl.");
    }
    false
}

/// Validates dynamic `cluster.remote.*` setting values accepted via `_cluster/settings`.
pub fn validate_cluster_setting(key: &str, value: &str) -> QuorixResult<()> {
    let Some(rest) = key.strip_prefix("cluster.remote.") else {
        return Ok(());
    };
    let Some((alias, field)) = rest.split_once('.') else {
        return Ok(());
    };
    if alias.trim().is_empty() || alias.contains([':', ',', '*']) {
        return Err(illegal(format!(
            "invalid remote cluster alias [{alias}] in setting [{key}]"
        )));
    }
    match field {
        "skip_unavailable" | "transport.compress" => {
            if value != "true" && value != "false" {
                return Err(illegal(format!(
                    "Failed to parse value [{value}] for setting [{key}] as only [true] or [false] are allowed."
                )));
            }
        }
        "mode" => {
            if !matches!(value, "sniff" | "proxy") {
                return Err(illegal(format!(
                    "invalid value [{value}] for setting [{key}]; expected [sniff] or [proxy]"
                )));
            }
        }
        "node_connections" | "proxy_socket_connections" => {
            let parsed = value.trim().parse::<u32>().map_err(|_| {
                illegal(format!(
                    "Failed to parse value [{value}] for setting [{key}]"
                ))
            })?;
            if parsed == 0 {
                return Err(illegal(format!(
                    "Failed to parse value [{value}] for setting [{key}] must be >= 1"
                )));
            }
        }
        "seeds" | "proxy_address" => {
            for item in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                parse_seed_endpoint(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Rebuilds settings-managed entries of [`RemoteClusterRegistry`] from `settings`, preserving
/// static configs unless overridden and clearing removed aliases.
pub fn sync_from_settings(
    registry: &RemoteClusterRegistry,
    runtime: &RemoteClusterRuntime,
    settings: &crate::engine::ClusterSettings,
) {
    use crate::cluster_settings::stored_text;
    let static_configs = runtime.static_configs_snapshot();
    let global_connect =
        stored_text(settings, "cluster.remote.connect").is_none_or(|v| v != "false");
    let global_max_conns = stored_text(settings, "cluster.remote.connections_per_cluster")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|n| *n > 0);
    let global_timeout = stored_text(settings, "cluster.remote.initial_connect_timeout");

    // Collect all alias keys present in persistent or transient settings (transient wins).
    let mut alias_keys: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for map in [&settings.persistent, &settings.transient] {
        for key in map.keys() {
            let Some(rest) = key.strip_prefix("cluster.remote.") else {
                continue;
            };
            let Some((alias, field)) = rest.split_once('.') else {
                continue;
            };
            if alias.is_empty() || alias == "node" || is_forbidden_cluster_setting(key) {
                continue;
            }
            if let Some(text) = stored_text(settings, key) {
                alias_keys
                    .entry(alias.to_owned())
                    .or_default()
                    .insert(field.to_owned(), text);
            }
        }
    }

    let mut desired: Vec<RemoteClusterConfig> = Vec::new();
    for (alias, fields) in alias_keys {
        let mut cfg = static_configs
            .get(&alias)
            .cloned()
            .unwrap_or_else(|| RemoteClusterConfig::new(&alias, Vec::new()));
        cfg.from_settings = true;
        cfg.connect = global_connect;
        if global_max_conns.is_some() {
            cfg.max_connections_per_cluster = global_max_conns;
        }
        if global_timeout.is_some() {
            cfg.initial_connect_timeout.clone_from(&global_timeout);
        }
        if let Some(seeds) = fields.get("seeds") {
            cfg.seeds = seeds
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
        }
        if let Some(mode) = fields.get("mode") {
            cfg.mode.clone_from(mode);
        }
        if let Some(proxy) = fields.get("proxy_address") {
            cfg.proxy_address = (!proxy.trim().is_empty()).then(|| proxy.trim().to_owned());
        }
        if let Some(skip) = fields.get("skip_unavailable") {
            cfg.skip_unavailable = skip.trim().eq_ignore_ascii_case("true");
        }
        if let Some(name) = fields.get("cluster_name") {
            cfg.cluster_name = (!name.trim().is_empty()).then(|| name.trim().to_owned());
        }
        if let Some(server_name) = fields.get("server_name") {
            cfg.server_name =
                (!server_name.trim().is_empty()).then(|| server_name.trim().to_owned());
        }
        if let Some(conns) = fields.get("node_connections") {
            cfg.node_connections = conns.trim().parse::<u32>().ok().filter(|n| *n > 0);
        }
        let has_endpoint = !cfg.seeds.is_empty()
            || (cfg.mode.eq_ignore_ascii_case("proxy") && cfg.proxy_address.is_some());
        if has_endpoint {
            desired.push(cfg);
        }
    }

    // Re-add static configs that have no dynamic override keys.
    for (alias, cfg) in static_configs {
        if !desired.iter().any(|c| c.alias == alias) {
            desired.push(cfg);
        }
    }

    let _ = registry.replace_settings_entries(desired);
}
