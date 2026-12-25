//! Cross-Cluster Search (CCS) over HTTP(S): runtime settings sync, credentials kept strictly
//! out of cluster settings, target splitting, allowlist enforcement, sanitized remote calls,
//! live `/_remote/info` probes, and response merging for `_search`, `_msearch`, `_count`,
//! `_field_caps`, and `_resolve/index`.

pub mod merge;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hyper::StatusCode;
use quorix_cluster::{RemoteClusterConfig, RemoteClusterRegistry, RemoteClusterStatus};
use quorix_common::{QuorixError, QuorixResult, SecurityContext, wildcard_match};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::Instant;

use self::merge::{
    merge_count, merge_field_caps, merge_resolve_index, merge_search, prefix_field_caps_response,
    prefix_resolve_index_response, prefix_search_response, prepare_aggs_for_merge,
    validate_aggs_mergeable, window_of,
};
use crate::cluster_settings::stored_text;
use crate::engine::{ClusterSettings, SingleNodeEngine};
use crate::json_out::{write_bool, write_json_str, write_key, write_u64};
use crate::reindex_remote::{
    DEFAULT_TIMEOUT, MAX_RESPONSE_BYTES, RawCallError, RemoteSpec, encode_index, split_host,
    time_value,
};
use crate::server::{FullBytesBody, json_response};

/// Upper bound on seeds probed per remote cluster in `/_remote/info`.
const MAX_INFO_SEEDS: usize = 16;

/// Upper bound on connect timeout used when probing `/_remote/info`.
const MAX_INFO_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Upper bound on response bytes read from a remote root probe (`GET /`).
const MAX_INFO_PROBE_BYTES: usize = 1024 * 1024;

/// Upper bound on timeout allowed for one remote cluster call.
const MAX_REMOTE_SEARCH_TIMEOUT: Duration = Duration::from_secs(300);

/// Upper bound on concurrent outbound remote cluster HTTP(S) calls per node.
const MAX_CONCURRENT_REMOTE_CALLS: usize = 64;

/// Query parameters stripped before forwarding to a remote cluster.
const STRIPPED_FORWARD_PARAMS: &[&str] = &[
    "ccs_minimize_roundtrips",
    "phase_took",
    "wlm_group",
    "wlm_cpu",
    "wlm_memory",
    "error_trace",
];

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn typed(status: u16, error_type: &str, reason: impl Into<String>) -> QuorixError {
    QuorixError::Typed {
        status,
        error_type: error_type.to_owned(),
        reason: reason.into(),
        caused_by: None,
    }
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
    call_permits: Arc<Semaphore>,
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

    fn max_response_bytes(&self) -> usize {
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

    fn credentials_for(&self, alias: &str) -> Option<RemoteClusterCredentials> {
        self.credentials
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(alias)
            .cloned()
    }

    fn is_static_endpoint(&self, alias: &str, seed: &ParsedSeed) -> bool {
        let key = seed.endpoint_key();
        self.static_seeds
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(alias)
            .is_some_and(|seeds| seeds.contains(&key))
    }

    fn is_allowed(&self, alias: &str, seed: &ParsedSeed) -> bool {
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

    fn static_configs_snapshot(&self) -> BTreeMap<String, RemoteClusterConfig> {
        self.static_configs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn next_seed_offset(&self) -> usize {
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

/// Strips any embedded `user:pass@` authority portion before rendering a seed in `/_remote/info`.
fn sanitize_seed_display(raw: &str) -> String {
    if let Some((scheme, rest)) = raw.split_once("://") {
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (authority, tail) = rest.split_at(end);
        let clean = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
        format!("{scheme}://{clean}{tail}")
    } else {
        raw.rsplit_once('@').map_or(raw, |(_, a)| a).to_owned()
    }
}

fn effective_addresses(config: &RemoteClusterConfig) -> Vec<&str> {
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
pub(crate) fn sync_from_settings(
    registry: &RemoteClusterRegistry,
    runtime: &RemoteClusterRuntime,
    settings: &ClusterSettings,
) {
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

// ---------------------------------------------------------------------------------------------
// Target expression splitting (`local`, `alias:pattern`, wildcard alias, date math, `-alias:*`)
// ---------------------------------------------------------------------------------------------

/// One remote cluster and the index patterns selected on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTarget {
    /// Registered remote cluster config.
    pub config: RemoteClusterConfig,
    /// Index expressions (including `-pattern` exclusions) forwarded to the remote cluster.
    pub patterns: Vec<String>,
}

/// Result of splitting a comma-separated index expression into local and remote targets.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SplitTargets {
    /// Local index expression to run on this cluster (`None` when only remote targets remain).
    pub local_expr: Option<String>,
    /// `true` when at least one local index target should be searched.
    pub has_local: bool,
    /// Resolved remote targets in deterministic alias order.
    pub remotes: Vec<RemoteTarget>,
}

/// Returns `true` when `expr` contains a remote cluster target (`alias:pattern` or `-alias:*`),
/// ignoring date math expressions (`<...>` and `-<...>`).
#[must_use]
pub fn has_remote_target(expr: Option<&str>) -> bool {
    expr.unwrap_or_default()
        .split(',')
        .map(str::trim)
        .any(|part| {
            let bare = part.strip_prefix('-').unwrap_or(part);
            !bare.starts_with('<') && bare.contains(':')
        })
}

/// Validates that a single remote index pattern cannot inject path separators, queries, or
/// control characters into the remote HTTP request.
fn validate_remote_pattern(pattern: &str) -> QuorixResult<()> {
    let bare = pattern.strip_prefix('-').unwrap_or(pattern);
    if bare.is_empty() {
        return Err(illegal("remote index pattern must not be empty"));
    }
    if bare == "." || bare == ".." {
        return Err(illegal(format!("invalid remote index pattern [{pattern}]")));
    }
    if bare.chars().any(|c| {
        matches!(c, '/' | '\\' | '?' | '#' | ';' | '%') || c.is_control() || c.is_whitespace()
    }) {
        return Err(illegal(format!("invalid remote index pattern [{pattern}]")));
    }
    Ok(())
}

/// Splits `expr` into local terms (date math untouched) and resolved remote clusters.
///
/// Supports:
/// - `alias:pattern`
/// - wildcards in `alias` (e.g. `rem*:logs-*`, `*:logs-*`)
/// - `-alias:*` removing the matched remote cluster entirely
/// - `-alias:pattern` appending an exclusion to an already-selected remote cluster
pub fn split_targets(
    registry: &RemoteClusterRegistry,
    expr: Option<&str>,
    ignore_unavailable: bool,
    allow_no_indices: bool,
) -> QuorixResult<SplitTargets> {
    let Some(raw) = expr.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(SplitTargets {
            local_expr: None,
            has_local: true,
            remotes: Vec::new(),
        });
    };

    let mut local_tokens: Vec<String> = Vec::new();
    let mut local_positive = false;
    let mut remote_map: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        // Date math expressions may contain ':' (e.g. timezone offsets); leave them untouched.
        if token.starts_with('<') || token.starts_with("-<") {
            local_tokens.push(token.to_owned());
            if !token.starts_with('-') {
                local_positive = true;
            }
            continue;
        }
        if let Some(rest) = token.strip_prefix('-') {
            if let Some((alias_pat, idx_pat)) = rest.split_once(':') {
                if alias_pat.is_empty() {
                    return Err(illegal(format!("invalid remote index target [{token}]")));
                }
                let matched = registry.resolve_aliases(alias_pat);
                if matched.is_empty() {
                    if !alias_pat.contains('*') {
                        local_tokens.push(token.to_owned());
                    }
                    continue;
                }
                validate_remote_pattern(idx_pat)?;
                for alias in matched {
                    if idx_pat == "*" {
                        remote_map.remove(&alias);
                    } else if let Some(list) = remote_map.get_mut(&alias) {
                        list.push(format!("-{idx_pat}"));
                    }
                }
            } else {
                local_tokens.push(token.to_owned());
            }
            continue;
        }
        if let Some((alias_pat, idx_pat)) = token.split_once(':') {
            if alias_pat.is_empty() {
                return Err(illegal(format!("invalid remote index target [{token}]")));
            }
            validate_remote_pattern(idx_pat)?;
            let matched = registry.resolve_aliases(alias_pat);
            if matched.is_empty() {
                if alias_pat.contains('*') {
                    if allow_no_indices || ignore_unavailable {
                        continue;
                    }
                    return Err(illegal(format!(
                        "no remote cluster matched pattern [{alias_pat}]"
                    )));
                }
                return Err(illegal(format!(
                    "no remote cluster configured with alias [{alias_pat}]"
                )));
            }
            for alias in matched {
                remote_map
                    .entry(alias)
                    .or_default()
                    .push(idx_pat.to_owned());
            }
            continue;
        }
        local_tokens.push(token.to_owned());
        if token != "_none" {
            local_positive = true;
        }
    }

    let mut remotes = Vec::with_capacity(remote_map.len());
    for (alias, patterns) in remote_map {
        if let Some(config) = registry.get(&alias) {
            remotes.push(RemoteTarget { config, patterns });
        }
    }
    let has_local = local_positive;
    let local_expr = has_local.then(|| local_tokens.join(","));

    Ok(SplitTargets {
        local_expr,
        has_local,
        remotes,
    })
}

/// Refuses write operations targeting a remote cluster index (`alias:index`).
pub fn refuse_remote_write(target: &str) -> QuorixResult<()> {
    if has_remote_target(Some(target)) {
        return Err(illegal(format!(
            "writes to remote cluster index [{target}] are not supported"
        )));
    }
    Ok(())
}

/// Refuses `ccs_minimize_roundtrips=false` when searching remote clusters.
pub fn refuse_minimize_roundtrips_false(params: &BTreeMap<String, String>) -> QuorixResult<()> {
    if let Some(raw) = params.get("ccs_minimize_roundtrips") {
        let lower = raw.trim().to_ascii_lowercase();
        if lower == "false" {
            return Err(illegal(
                "[ccs_minimize_roundtrips=false] is not supported for cross-cluster search; only [true] is supported",
            ));
        }
        if !matches!(lower.as_str(), "" | "true") {
            return Err(illegal(format!(
                "Failed to parse value [{raw}] as only [true] or [false] are allowed for parameter [ccs_minimize_roundtrips]"
            )));
        }
    }
    Ok(())
}

/// Refuses `collapse` when searching more than one cluster, since merging independently
/// collapsed results without cross-cluster deduplication returns duplicate group values.
pub fn refuse_collapse_multi_cluster(body: &Value) -> QuorixResult<()> {
    if body.get("collapse").is_some_and(|v| !v.is_null()) {
        return Err(illegal(
            "[collapse] is not supported across multiple clusters",
        ));
    }
    Ok(())
}

/// Refuses `scroll` and `pit` on requests that touch remote clusters.
pub fn refuse_scroll_or_pit(params: &BTreeMap<String, String>, body: &Value) -> QuorixResult<()> {
    if params.contains_key("scroll") {
        return Err(illegal("[scroll] is not supported over remote clusters"));
    }
    if body.get("pit").is_some_and(|v| !v.is_null()) {
        return Err(illegal("[pit] is not supported over remote clusters"));
    }
    Ok(())
}

/// Authorizes every resolved remote target pattern (`alias:pattern`) against the caller's
/// `SecurityContext`, failing closed when document, field, or masking rules apply or overlap.
pub fn authorize_remote_targets(
    sec: &SecurityContext,
    action: &str,
    remotes: &[RemoteTarget],
) -> QuorixResult<()> {
    authorize_remote_targets_with_rules(sec, action, remotes, true)
}

fn authorize_remote_targets_with_rules(
    sec: &SecurityContext,
    action: &str,
    remotes: &[RemoteTarget],
    reject_rules: bool,
) -> QuorixResult<()> {
    if sec.access.is_none() {
        return Ok(());
    }
    for target in remotes {
        for pattern in &target.patterns {
            if pattern.starts_with('-') {
                continue;
            }
            let full = format!("{}:{}", target.config.alias, pattern);
            sec.check_index(action, &[full.as_str()])?;
            if reject_rules
                && (!sec.for_index(&[full.as_str()]).hides_nothing()
                    || sec.has_rules_overlapping(&full))
            {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "Cross-cluster access to [{full}] is not supported when FLS or DLS or Fieldmasking is activated"
                    ),
                });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Sanitized HTTP(S) client calls over `reindex_remote::RemoteSpec`
// ---------------------------------------------------------------------------------------------

enum RemoteHttpError {
    /// Endpoint is disallowed or malformed; must never be silently skipped.
    Rejected(QuorixError),
    /// Remote could not be reached or timed out; eligible for `skip_unavailable`.
    Unavailable(QuorixError),
    /// Remote answered with a non-2xx status or invalid/oversized payload.
    Failed(QuorixError),
}

impl RemoteHttpError {
    fn into_error(self) -> QuorixError {
        match self {
            Self::Rejected(err) | Self::Unavailable(err) | Self::Failed(err) => err,
        }
    }

    fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable(_))
    }
}

fn consume_response_bytes(budget: &AtomicUsize, len: usize) -> bool {
    budget
        .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
            left.checked_sub(len)
        })
        .is_ok()
}

fn resolve_timeouts(
    engine: &SingleNodeEngine,
    params: &BTreeMap<String, String>,
    body: Option<&Value>,
    cfg: &RemoteClusterConfig,
) -> (Duration, Duration) {
    let connect_timeout = cfg
        .initial_connect_timeout
        .as_deref()
        .and_then(|raw| time_value(raw, "cluster.remote.initial_connect_timeout").ok())
        .unwrap_or(DEFAULT_TIMEOUT)
        .min(MAX_REMOTE_SEARCH_TIMEOUT);
    let req_timeout = params
        .get("timeout")
        .map(String::as_str)
        .or_else(|| body.and_then(|b| b.get("timeout")).and_then(Value::as_str))
        .and_then(|raw| time_value(raw, "timeout").ok())
        .or_else(|| engine.default_search_timeout())
        .unwrap_or(DEFAULT_TIMEOUT)
        .min(MAX_REMOTE_SEARCH_TIMEOUT);
    (connect_timeout, req_timeout)
}

fn validate_and_select_seeds(
    runtime: &RemoteClusterRuntime,
    cfg: &RemoteClusterConfig,
) -> Result<Vec<ParsedSeed>, RemoteHttpError> {
    if !cfg.connect {
        return Err(RemoteHttpError::Unavailable(typed(
            503,
            "remote_cluster_exception",
            format!("remote cluster [{}] is disabled", cfg.alias),
        )));
    }
    let raw_addrs = effective_addresses(cfg);
    if raw_addrs.is_empty() {
        return Err(RemoteHttpError::Unavailable(typed(
            503,
            "remote_cluster_exception",
            format!("remote cluster [{}] has no configured addresses", cfg.alias),
        )));
    }
    let has_creds = runtime
        .credentials_for(&cfg.alias)
        .is_some_and(|c| c.has_credentials());
    let mut parsed = Vec::with_capacity(raw_addrs.len());
    for raw in raw_addrs {
        let seed = parse_seed_endpoint(raw).map_err(|_| {
            RemoteHttpError::Rejected(illegal(format!(
                "remote cluster [{}] has an invalid endpoint configuration",
                cfg.alias
            )))
        })?;
        if !runtime.is_allowed(&cfg.alias, &seed) {
            return Err(RemoteHttpError::Rejected(illegal(format!(
                "remote cluster [{}] address is not allowlisted in cluster.remote.allowlist",
                cfg.alias
            ))));
        }
        // Never send alias credentials to a dynamically changed host, port, scheme, or prefix.
        if has_creds && !runtime.is_static_endpoint(&cfg.alias, &seed) {
            return Err(RemoteHttpError::Rejected(illegal(format!(
                "remote cluster [{}] credentials cannot be sent to a non-static endpoint",
                cfg.alias
            ))));
        }
        parsed.push(seed);
    }
    if parsed.len() > 1 {
        let offset = runtime.next_seed_offset() % parsed.len();
        parsed.rotate_left(offset);
    }
    Ok(parsed)
}

fn map_raw_error(alias: &str, err: RawCallError) -> (RemoteHttpError, &'static str) {
    match err {
        RawCallError::BadScheme(_) | RawCallError::BadHeader => (
            RemoteHttpError::Rejected(illegal(format!(
                "remote cluster [{alias}] request configuration is invalid"
            ))),
            "invalid configuration",
        ),
        RawCallError::TlsConfig(_) => (
            RemoteHttpError::Rejected(illegal(format!(
                "remote cluster [{alias}] TLS configuration is invalid"
            ))),
            "TLS configuration error",
        ),
        RawCallError::ConnectTimeout | RawCallError::TlsHandshakeTimeout => (
            RemoteHttpError::Unavailable(typed(
                504,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] timed out"),
            )),
            "connect timeout",
        ),
        RawCallError::SocketTimeout => (
            RemoteHttpError::Unavailable(typed(
                504,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] timed out"),
            )),
            "request timeout",
        ),
        RawCallError::ConnectRefused | RawCallError::ConnectIo(_) | RawCallError::Io(_) => (
            RemoteHttpError::Unavailable(typed(
                503,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] is unavailable"),
            )),
            "unavailable",
        ),
        RawCallError::TlsHandshake(_) => (
            RemoteHttpError::Unavailable(typed(
                503,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] TLS handshake failed"),
            )),
            "TLS handshake failed",
        ),
        RawCallError::ResponseTooLarge => (
            RemoteHttpError::Failed(typed(
                502,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] response exceeded size limit"),
            )),
            "response too large",
        ),
        RawCallError::InvalidResponse => (
            RemoteHttpError::Failed(typed(
                502,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] returned an invalid response"),
            )),
            "invalid response",
        ),
    }
}

fn map_status_error(alias: &str, status: u16) -> (RemoteHttpError, &'static str) {
    match status {
        300..=399 => (
            RemoteHttpError::Failed(typed(
                502,
                "remote_cluster_exception",
                format!(
                    "remote cluster [{alias}] returned redirect HTTP {status}; redirects are not followed"
                ),
            )),
            "redirect refused",
        ),
        401 | 403 => (
            RemoteHttpError::Failed(typed(
                502,
                "remote_cluster_exception",
                format!(
                    "remote cluster [{alias}] rejected authentication or authorization (HTTP {status})"
                ),
            )),
            "authentication rejected",
        ),
        404 => (
            RemoteHttpError::Failed(typed(
                404,
                "index_not_found_exception",
                format!("remote cluster [{alias}] reported index not found"),
            )),
            "not found",
        ),
        400 => (
            RemoteHttpError::Failed(typed(
                400,
                "illegal_argument_exception",
                format!("remote cluster [{alias}] rejected the request"),
            )),
            "request rejected",
        ),
        502..=504 => (
            RemoteHttpError::Unavailable(typed(
                503,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] is unavailable (HTTP {status})"),
            )),
            "unavailable",
        ),
        _ => (
            RemoteHttpError::Failed(typed(
                502,
                "remote_cluster_exception",
                format!("remote cluster [{alias}] returned HTTP {status}"),
            )),
            "remote error",
        ),
    }
}

#[allow(clippy::too_many_arguments)]
async fn call_remote_json(
    registry: &RemoteClusterRegistry,
    runtime: &RemoteClusterRuntime,
    cfg: &RemoteClusterConfig,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    connect_timeout: Duration,
    socket_timeout: Duration,
    byte_budget: &AtomicUsize,
) -> Result<Value, RemoteHttpError> {
    let seeds = validate_and_select_seeds(runtime, cfg)?;
    let creds = runtime.credentials_for(&cfg.alias);
    let max_per_call = runtime.max_response_bytes();
    let deadline = Instant::now() + socket_timeout;
    let remaining_for_permit = deadline.saturating_duration_since(Instant::now());
    let _permit =
        match tokio::time::timeout(remaining_for_permit, runtime.call_permits.acquire()).await {
            Ok(Ok(permit)) => permit,
            Ok(Err(_)) => {
                return Err(RemoteHttpError::Unavailable(typed(
                    503,
                    "remote_cluster_exception",
                    format!("remote cluster [{}] is unavailable", cfg.alias),
                )));
            }
            Err(_) => {
                return Err(RemoteHttpError::Unavailable(typed(
                    504,
                    "remote_cluster_exception",
                    format!("remote cluster [{}] timed out", cfg.alias),
                )));
            }
        };
    let mut last_err: Option<RemoteHttpError> = None;
    let mut last_status_msg: &'static str = "unavailable";

    for seed in seeds {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            last_err = Some(RemoteHttpError::Unavailable(typed(
                504,
                "remote_cluster_exception",
                format!("remote cluster [{}] timed out", cfg.alias),
            )));
            last_status_msg = "request timeout";
            break;
        }
        let allowed_bytes = byte_budget.load(Ordering::Acquire).min(max_per_call);
        if allowed_bytes == 0 {
            last_err = Some(RemoteHttpError::Failed(typed(
                502,
                "remote_cluster_exception",
                format!(
                    "remote cluster [{}] response exceeded size limit",
                    cfg.alias
                ),
            )));
            last_status_msg = "response too large";
            break;
        }
        let spec = RemoteSpec::for_remote_cluster(
            seed.scheme,
            seed.host,
            seed.port,
            seed.path_prefix,
            creds.as_ref().and_then(|c| c.username.clone()),
            creds.as_ref().and_then(|c| c.password.clone()),
            connect_timeout.min(remaining),
            remaining,
            allowed_bytes,
        );
        match spec.call_raw(method, path, body).await {
            Ok((status, bytes)) if (200..300).contains(&status) => {
                if !consume_response_bytes(byte_budget, bytes.len()) {
                    let prev = registry.status(&cfg.alias);
                    registry.set_status(
                        &cfg.alias,
                        RemoteClusterStatus {
                            connected: false,
                            num_nodes_connected: 0,
                            cluster_name: prev.cluster_name,
                            version: prev.version,
                            last_error: Some("response too large".to_owned()),
                            last_checked_ms: Some(now_unix_ms()),
                        },
                    );
                    return Err(RemoteHttpError::Failed(typed(
                        502,
                        "remote_cluster_exception",
                        format!(
                            "remote cluster [{}] response exceeded size limit",
                            cfg.alias
                        ),
                    )));
                }
                let parsed: Value = serde_json::from_slice(&bytes).map_err(|_| {
                    registry.set_status(
                        &cfg.alias,
                        RemoteClusterStatus {
                            connected: false,
                            num_nodes_connected: 0,
                            cluster_name: registry.status(&cfg.alias).cluster_name,
                            version: registry.status(&cfg.alias).version,
                            last_error: Some("invalid response".to_owned()),
                            last_checked_ms: Some(now_unix_ms()),
                        },
                    );
                    RemoteHttpError::Failed(typed(
                        502,
                        "remote_cluster_exception",
                        format!("remote cluster [{}] returned invalid JSON", cfg.alias),
                    ))
                })?;
                let prev = registry.status(&cfg.alias);
                registry.set_status(
                    &cfg.alias,
                    RemoteClusterStatus {
                        connected: true,
                        num_nodes_connected: prev.num_nodes_connected.max(1),
                        cluster_name: prev.cluster_name,
                        version: prev.version,
                        last_error: None,
                        last_checked_ms: Some(now_unix_ms()),
                    },
                );
                return Ok(parsed);
            }
            Ok((status, _)) => {
                let (err, msg) = map_status_error(&cfg.alias, status);
                let retryable = err.is_unavailable();
                last_status_msg = msg;
                last_err = Some(err);
                if !retryable {
                    break;
                }
            }
            Err(raw) => {
                let (err, msg) = map_raw_error(&cfg.alias, raw);
                let retryable = err.is_unavailable();
                last_status_msg = msg;
                last_err = Some(err);
                if !retryable {
                    break;
                }
            }
        }
    }

    let prev = registry.status(&cfg.alias);
    registry.set_status(
        &cfg.alias,
        RemoteClusterStatus {
            connected: false,
            num_nodes_connected: 0,
            cluster_name: prev.cluster_name,
            version: prev.version,
            last_error: Some(last_status_msg.to_owned()),
            last_checked_ms: Some(now_unix_ms()),
        },
    );
    Err(last_err.unwrap_or_else(|| {
        RemoteHttpError::Unavailable(typed(
            503,
            "remote_cluster_exception",
            format!("remote cluster [{}] is unavailable", cfg.alias),
        ))
    }))
}

fn encode_query_params(params: &BTreeMap<String, String>, drop_keys: &[&str]) -> String {
    params
        .iter()
        .filter(|(k, _)| {
            !STRIPPED_FORWARD_PARAMS.contains(&k.as_str()) && !drop_keys.contains(&k.as_str())
        })
        .map(|(k, v)| format!("{}={}", encode_index(k), encode_index(v)))
        .collect::<Vec<_>>()
        .join("&")
}

fn encode_remote_patterns(patterns: &[String]) -> String {
    patterns
        .iter()
        .map(|p| encode_index(p))
        .collect::<Vec<_>>()
        .join(",")
}

fn clusters_json(total: usize, successful: usize, skipped: usize) -> Value {
    json!({
        "total": total,
        "successful": successful,
        "skipped": skipped,
    })
}

fn empty_search_response(
    total_clusters: usize,
    skipped_clusters: usize,
    status: Option<u16>,
) -> Value {
    let mut out = json!({
        "took": 0,
        "timed_out": false,
        "_shards": {
            "total": 0,
            "successful": 0,
            "skipped": 0,
            "failed": 0
        },
        "_clusters": clusters_json(total_clusters, total_clusters.saturating_sub(skipped_clusters), skipped_clusters),
        "hits": {
            "total": { "value": 0, "relation": "eq" },
            "max_score": null,
            "hits": []
        }
    });
    if let Some(code) = status
        && let Some(obj) = out.as_object_mut()
    {
        obj.insert("status".to_owned(), json!(code));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Public executors (`_search`, `_count`, `_field_caps`, `_resolve/index`, `_remote/info`)
// ---------------------------------------------------------------------------------------------

/// Runs a cross-cluster `_search` side by side with `local_fn`.
///
/// `local_fn` receives `(local_expr, prepared_body_bytes, prepared_params)` and returns the raw
/// local search JSON response.
pub async fn execute_search_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &SplitTargets,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    status: Option<u16>,
    local_fn: F,
) -> QuorixResult<Vec<u8>>
where
    F: FnOnce(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: std::future::Future<Output = QuorixResult<Vec<u8>>>,
{
    authorize_remote_targets(sec, crate::access::SEARCH, &split.remotes)?;
    refuse_minimize_roundtrips_false(params)?;
    let parsed_body: Value = if body.trim_ascii().is_empty() {
        json!({})
    } else {
        serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse search request body: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?
    };
    refuse_scroll_or_pit(params, &parsed_body)?;

    let total_clusters = split.remotes.len() + usize::from(split.has_local);
    if total_clusters == 0 {
        return Ok(serde_json::to_vec(&empty_search_response(0, 0, status)).unwrap_or_default());
    }

    let original_query = encode_query_params(params, &[]);
    let merge_spec = parsed_body.clone();
    let mut forward_body = parsed_body;
    let mut forward_params = params.clone();
    for drop in STRIPPED_FORWARD_PARAMS {
        forward_params.remove(*drop);
    }

    if total_clusters > 1 {
        refuse_collapse_multi_cluster(&merge_spec)?;
        if let Some(spec) = merge_spec
            .get("aggs")
            .or_else(|| merge_spec.get("aggregations"))
        {
            validate_aggs_mergeable(spec, "remote clusters").map_err(illegal)?;
        }
        let window = window_of(&original_query, &merge_spec);
        forward_params.remove("from");
        forward_params.remove("size");
        if let Some(obj) = forward_body.as_object_mut() {
            obj.remove("from");
            obj.insert(
                "size".to_owned(),
                json!(window.from.saturating_add(window.size)),
            );
            for key in ["aggs", "aggregations"] {
                if let Some(spec) = obj.get_mut(key) {
                    prepare_aggs_for_merge(spec);
                }
            }
        }
    }

    let forward_bytes = serde_json::to_vec(&forward_body).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize search request: {err}"),
        caused_by: None,
    })?;
    let forward_query = encode_query_params(&forward_params, &[]);

    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for target in split.remotes.clone() {
        let eng = Arc::clone(engine);
        let req_bytes = forward_bytes.clone();
        let req_query = forward_query.clone();
        let req_params = forward_params.clone();
        let req_body_ref = forward_body.clone();
        let budget = Arc::clone(&byte_budget);
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, Some(&req_body_ref), &target.config);
            let mut path = format!("/{}/_search", encode_remote_patterns(&target.patterns));
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let res = call_remote_json(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                "POST",
                &path,
                Some(&req_bytes),
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            (target.config.alias, target.config.skip_unavailable, res)
        });
    }

    let local_res = if split.has_local {
        Some(local_fn(split.local_expr.clone(), forward_bytes, forward_params).await)
    } else {
        None
    };

    let mut answers: Vec<Value> = Vec::with_capacity(total_clusters);
    let mut skipped_clusters = 0usize;

    if let Some(res) = local_res {
        let bytes = res?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse local search response: {err}"),
            caused_by: None,
        })?;
        answers.push(val);
    }

    while let Some(joined) = remote_set.join_next().await {
        let (alias, skip_unavailable, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote search task failed: {err}"),
            caused_by: None,
        })?;
        match res {
            Ok(mut val) => {
                prefix_search_response(&alias, &mut val);
                answers.push(val);
            }
            Err(err) if skip_unavailable && err.is_unavailable() => {
                skipped_clusters += 1;
            }
            Err(err) => return Err(err.into_error()),
        }
    }

    if answers.is_empty() {
        return Ok(serde_json::to_vec(&empty_search_response(
            total_clusters,
            skipped_clusters,
            status,
        ))
        .unwrap_or_default());
    }

    let clusters = clusters_json(
        total_clusters,
        total_clusters.saturating_sub(skipped_clusters),
        skipped_clusters,
    );

    if total_clusters == 1 {
        let mut single = answers.swap_remove(0);
        if let Some(obj) = single.as_object_mut() {
            obj.insert("_clusters".to_owned(), clusters);
            if let Some(code) = status {
                obj.insert("status".to_owned(), json!(code));
            }
        }
        return serde_json::to_vec(&single).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize remote search response: {err}"),
            caused_by: None,
        });
    }

    let (mut merged, order) =
        merge_search(&answers, &merge_spec, &original_query, &[], 0).map_err(illegal)?;
    if let Some(obj) = merged.as_object_mut() {
        obj.insert("_clusters".to_owned(), clusters);
        if let Some(code) = status {
            obj.insert("status".to_owned(), json!(code));
        }
    }
    Ok(order.to_json_bytes(&merged))
}

/// Runs a cross-cluster `_count` side by side with `local_fn`.
pub async fn execute_count_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &SplitTargets,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    local_fn: F,
) -> QuorixResult<Vec<u8>>
where
    F: FnOnce(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: std::future::Future<Output = QuorixResult<Vec<u8>>>,
{
    authorize_remote_targets(sec, crate::access::SEARCH, &split.remotes)?;
    let total_clusters = split.remotes.len() + usize::from(split.has_local);
    let has_body = !body.trim_ascii().is_empty();
    let parsed_body: Option<Value> = if has_body {
        Some(
            serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
                reason: format!("failed to parse count request body: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?,
        )
    } else {
        None
    };
    let terminate_after = params
        .get("terminate_after")
        .and_then(|v| v.parse::<u64>().ok())
        .or_else(|| {
            parsed_body
                .as_ref()
                .and_then(|b| b.get("terminate_after"))
                .and_then(Value::as_u64)
        });
    let forward_query = encode_query_params(params, &[]);
    let body_bytes = body.to_vec();

    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for target in split.remotes.clone() {
        let eng = Arc::clone(engine);
        let req_bytes = body_bytes.clone();
        let req_query = forward_query.clone();
        let req_params = params.clone();
        let req_body = parsed_body.clone();
        let budget = Arc::clone(&byte_budget);
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, req_body.as_ref(), &target.config);
            let mut path = format!("/{}/_count", encode_remote_patterns(&target.patterns));
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let method = if has_body { "POST" } else { "GET" };
            let res = call_remote_json(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                method,
                &path,
                has_body.then_some(req_bytes.as_slice()),
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            (target.config.skip_unavailable, res)
        });
    }

    let local_res = if split.has_local {
        Some(local_fn(split.local_expr.clone(), body_bytes, params.clone()).await)
    } else {
        None
    };

    let mut answers: Vec<Value> = Vec::with_capacity(total_clusters);
    let mut skipped_clusters = 0usize;
    if let Some(res) = local_res {
        let bytes = res?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse local count response: {err}"),
            caused_by: None,
        })?;
        answers.push(val);
    }
    while let Some(joined) = remote_set.join_next().await {
        let (skip_unavailable, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote count task failed: {err}"),
            caused_by: None,
        })?;
        match res {
            Ok(val) => answers.push(val),
            Err(err) if skip_unavailable && err.is_unavailable() => skipped_clusters += 1,
            Err(err) => return Err(err.into_error()),
        }
    }

    let mut merged = if answers.is_empty() {
        json!({
            "count": 0,
            "_shards": {"total": 0, "successful": 0, "skipped": 0, "failed": 0}
        })
    } else {
        merge_count(&answers, &[], 0)
    };
    if let Some(limit) = terminate_after
        && limit > 0
        && let Some(count) = merged.get("count").and_then(Value::as_u64)
        && count > limit
        && let Some(obj) = merged.as_object_mut()
    {
        obj.insert("count".to_owned(), json!(limit));
        obj.insert("terminated_early".to_owned(), json!(true));
    }
    if let Some(obj) = merged.as_object_mut() {
        obj.insert(
            "_clusters".to_owned(),
            clusters_json(
                total_clusters,
                total_clusters.saturating_sub(skipped_clusters),
                skipped_clusters,
            ),
        );
    }
    serde_json::to_vec(&merged).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize count response: {err}"),
        caused_by: None,
    })
}

/// Runs a cross-cluster `_field_caps` side by side with `local_fn`.
pub async fn execute_field_caps_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &SplitTargets,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    local_fn: F,
) -> QuorixResult<Vec<u8>>
where
    F: FnOnce(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: std::future::Future<Output = QuorixResult<Vec<u8>>>,
{
    authorize_remote_targets(sec, "indices:data/read/field_caps", &split.remotes)?;
    let has_body = !body.trim_ascii().is_empty();
    let forward_query = encode_query_params(params, &[]);
    let body_bytes = body.to_vec();

    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for target in split.remotes.clone() {
        let eng = Arc::clone(engine);
        let req_bytes = body_bytes.clone();
        let req_query = forward_query.clone();
        let req_params = params.clone();
        let budget = Arc::clone(&byte_budget);
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, None, &target.config);
            let mut path = format!("/{}/_field_caps", encode_remote_patterns(&target.patterns));
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let method = if has_body { "POST" } else { "GET" };
            let res = call_remote_json(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                method,
                &path,
                has_body.then_some(req_bytes.as_slice()),
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            (target.config.alias, target.config.skip_unavailable, res)
        });
    }

    let local_res = if split.has_local {
        Some(local_fn(split.local_expr.clone(), body_bytes, params.clone()).await)
    } else {
        None
    };

    let mut answers = Vec::new();
    if let Some(res) = local_res {
        let bytes = res?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse local field_caps response: {err}"),
            caused_by: None,
        })?;
        answers.push(val);
    }
    while let Some(joined) = remote_set.join_next().await {
        let (alias, skip_unavailable, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote field_caps task failed: {err}"),
            caused_by: None,
        })?;
        match res {
            Ok(mut val) => {
                prefix_field_caps_response(&alias, &mut val);
                answers.push(val);
            }
            Err(err) if skip_unavailable && err.is_unavailable() => {}
            Err(err) => return Err(err.into_error()),
        }
    }

    let merged = merge_field_caps(&answers);
    serde_json::to_vec(&merged).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize field_caps response: {err}"),
        caused_by: None,
    })
}

/// Runs a cross-cluster `_resolve/index` side by side with `local_fn`.
pub async fn execute_resolve_index_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &SplitTargets,
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    local_fn: F,
) -> QuorixResult<Vec<u8>>
where
    F: FnOnce(String) -> Fut,
    Fut: std::future::Future<Output = QuorixResult<Vec<u8>>>,
{
    authorize_remote_targets_with_rules(sec, "indices:admin/resolve/index", &split.remotes, false)?;
    let forward_query = encode_query_params(params, &[]);

    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for target in split.remotes.clone() {
        let eng = Arc::clone(engine);
        let req_query = forward_query.clone();
        let req_params = params.clone();
        let budget = Arc::clone(&byte_budget);
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, None, &target.config);
            let mut path = format!(
                "/_resolve/index/{}",
                encode_remote_patterns(&target.patterns)
            );
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let res = call_remote_json(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                "GET",
                &path,
                None,
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            (target.config.alias, target.config.skip_unavailable, res)
        });
    }

    let local_res = if let Some(local_expr) = split.local_expr.clone() {
        Some(local_fn(local_expr).await)
    } else {
        None
    };

    let mut answers = Vec::new();
    if let Some(res) = local_res {
        let bytes = res?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse local resolve_index response: {err}"),
            caused_by: None,
        })?;
        answers.push(val);
    }
    while let Some(joined) = remote_set.join_next().await {
        let (alias, skip_unavailable, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote resolve_index task failed: {err}"),
            caused_by: None,
        })?;
        match res {
            Ok(mut val) => {
                prefix_resolve_index_response(&alias, &mut val);
                answers.push(val);
            }
            Err(err) if skip_unavailable && err.is_unavailable() => {}
            Err(err) => return Err(err.into_error()),
        }
    }

    let merged = merge_resolve_index(&answers);
    serde_json::to_vec(&merged).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize resolve_index response: {err}"),
        caused_by: None,
    })
}

/// Probes every registered remote cluster concurrently and renders `GET /_remote/info` with live
/// connection state (without ever dialing unallowlisted addresses or exposing credentials).
pub(crate) async fn op_remote_info_live(
    engine: &Arc<SingleNodeEngine>,
) -> QuorixResult<hyper::Response<FullBytesBody>> {
    let remotes = engine.remote_clusters().list();
    let mut set = JoinSet::new();
    for remote in remotes.clone() {
        let eng = Arc::clone(engine);
        set.spawn(async move {
            let status = probe_remote(&eng, &remote).await;
            eng.remote_clusters().set_status(&remote.alias, status);
        });
    }
    while set.join_next().await.is_some() {}
    Ok(render_remote_info(engine.remote_clusters(), &remotes))
}

async fn probe_remote(engine: &SingleNodeEngine, cfg: &RemoteClusterConfig) -> RemoteClusterStatus {
    let runtime = engine.remote_cluster_runtime();
    if !cfg.connect {
        return RemoteClusterStatus {
            connected: false,
            num_nodes_connected: 0,
            cluster_name: cfg.cluster_name.clone(),
            version: None,
            last_error: Some("disabled".to_owned()),
            last_checked_ms: Some(now_unix_ms()),
        };
    }
    let addrs = effective_addresses(cfg);
    if addrs.is_empty() {
        return RemoteClusterStatus {
            connected: false,
            num_nodes_connected: 0,
            cluster_name: cfg.cluster_name.clone(),
            version: None,
            last_error: Some("no addresses configured".to_owned()),
            last_checked_ms: Some(now_unix_ms()),
        };
    }
    let creds = runtime.credentials_for(&cfg.alias);
    let max_bytes = runtime.max_response_bytes().min(MAX_INFO_PROBE_BYTES);
    let timeout = cfg
        .initial_connect_timeout
        .as_deref()
        .and_then(|raw| time_value(raw, "cluster.remote.initial_connect_timeout").ok())
        .unwrap_or(MAX_INFO_PROBE_TIMEOUT)
        .min(MAX_INFO_PROBE_TIMEOUT);
    let deadline = Instant::now() + timeout;
    let remaining_for_permit = deadline.saturating_duration_since(Instant::now());
    let Ok(Ok(_permit)) =
        tokio::time::timeout(remaining_for_permit, runtime.call_permits.acquire()).await
    else {
        return RemoteClusterStatus {
            connected: false,
            num_nodes_connected: 0,
            cluster_name: cfg.cluster_name.clone(),
            version: None,
            last_error: Some("connect timeout".to_owned()),
            last_checked_ms: Some(now_unix_ms()),
        };
    };

    let mut connected_count = 0u64;
    let mut cluster_name = cfg.cluster_name.clone();
    let mut version = None;
    let mut last_error: Option<String> = None;

    for raw in addrs.into_iter().take(MAX_INFO_SEEDS) {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            if connected_count == 0 {
                last_error = Some("connect timeout".to_owned());
            }
            break;
        }
        let Ok(seed) = parse_seed_endpoint(raw) else {
            last_error = Some("invalid configuration".to_owned());
            continue;
        };
        if !runtime.is_allowed(&cfg.alias, &seed) {
            last_error = Some("not allowlisted".to_owned());
            continue;
        }
        if creds
            .as_ref()
            .is_some_and(RemoteClusterCredentials::has_credentials)
            && !runtime.is_static_endpoint(&cfg.alias, &seed)
        {
            last_error = Some("credentials require static endpoint".to_owned());
            continue;
        }
        let spec = RemoteSpec::for_remote_cluster(
            seed.scheme,
            seed.host,
            seed.port,
            seed.path_prefix,
            creds.as_ref().and_then(|c| c.username.clone()),
            creds.as_ref().and_then(|c| c.password.clone()),
            remaining,
            remaining,
            max_bytes,
        );
        match spec.call_raw("GET", "/", None).await {
            Ok((200..=299, bytes)) => {
                if let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                    && let Some(ver) = val.pointer("/version/number").and_then(Value::as_str)
                {
                    connected_count += 1;
                    if version.is_none() {
                        version = Some(ver.to_owned());
                    }
                    if let Some(name) = val.get("cluster_name").and_then(Value::as_str) {
                        cluster_name = Some(name.to_owned());
                    }
                } else {
                    last_error = Some("invalid response".to_owned());
                }
            }
            Ok((status, _)) => {
                let (_, msg) = map_status_error(&cfg.alias, status);
                last_error = Some(msg.to_owned());
            }
            Err(raw) => {
                let (_, msg) = map_raw_error(&cfg.alias, raw);
                last_error = Some(msg.to_owned());
            }
        }
    }

    RemoteClusterStatus {
        connected: connected_count > 0,
        num_nodes_connected: connected_count,
        cluster_name,
        version,
        last_error: (connected_count == 0).then_some(last_error).flatten(),
        last_checked_ms: Some(now_unix_ms()),
    }
}

/// Renders `/_remote/info` JSON from the registry's stored statuses (never exposing secrets).
pub(crate) fn render_remote_info(
    registry: &RemoteClusterRegistry,
    remotes: &[RemoteClusterConfig],
) -> hyper::Response<FullBytesBody> {
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    for (i, remote) in remotes.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        let status = registry.status(&remote.alias);
        write_key(&mut out, &remote.alias);
        out.extend_from_slice(b"{\"seeds\":[");
        for (j, seed) in remote.seeds.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_json_str(&mut out, &sanitize_seed_display(seed));
        }
        out.extend_from_slice(b"],\"http_addresses\":[");
        let addrs = effective_addresses(remote);
        for (j, addr) in addrs.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_json_str(&mut out, &sanitize_seed_display(addr));
        }
        out.extend_from_slice(b"],\"connected\":");
        write_bool(&mut out, status.connected);
        out.extend_from_slice(b",\"mode\":");
        write_json_str(&mut out, &remote.mode);
        out.extend_from_slice(b",\"skip_unavailable\":");
        write_bool(&mut out, remote.skip_unavailable);
        out.extend_from_slice(b",\"cluster_name\":");
        let cluster_name = status
            .cluster_name
            .as_deref()
            .or(remote.cluster_name.as_deref())
            .unwrap_or(&remote.alias);
        write_json_str(&mut out, cluster_name);
        out.extend_from_slice(b",\"num_nodes_connected\":");
        write_u64(&mut out, status.num_nodes_connected);
        out.extend_from_slice(b",\"max_connections_per_cluster\":");
        write_u64(
            &mut out,
            u64::from(remote.max_connections_per_cluster.unwrap_or(3)),
        );
        out.extend_from_slice(b",\"initial_connect_timeout\":");
        write_json_str(
            &mut out,
            remote.initial_connect_timeout.as_deref().unwrap_or("30s"),
        );
        out.extend_from_slice(b",\"use_single_seed\":");
        write_bool(&mut out, remote.seeds.len() <= 1);
        if let Some(version) = &status.version {
            out.extend_from_slice(b",\"version\":");
            write_json_str(&mut out, version);
        }
        out.push(b'}');
    }
    out.push(b'}');
    json_response(StatusCode::OK, hyper::body::Bytes::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remote_clusters::merge::{prefix_search_response, validate_aggs_mergeable};

    #[test]
    fn split_targets_handles_date_math_wildcards_and_exclusions() {
        let reg = RemoteClusterRegistry::new();
        reg.register(RemoteClusterConfig::new(
            "rem_a",
            vec!["127.0.0.1:9200".to_owned()],
        ))
        .expect("reg a");
        reg.register(RemoteClusterConfig::new(
            "rem_b",
            vec!["127.0.0.1:9201".to_owned()],
        ))
        .expect("reg b");

        // Date math stays local and untouched.
        assert!(!has_remote_target(Some("<logs-{now/d{yyyy|+01:00}}>")));
        let dated = split_targets(&reg, Some("<logs-{now/d{yyyy|+01:00}}>"), false, true)
            .expect("date math");
        assert!(dated.has_local);
        assert_eq!(
            dated.local_expr.as_deref(),
            Some("<logs-{now/d{yyyy|+01:00}}>")
        );
        assert!(dated.remotes.is_empty());

        // Wildcard alias with -rem_b:* drops rem_b and -rem_a:old-* keeps exclusion.
        let split = split_targets(
            &reg,
            Some("local_1,rem*:logs-*,-rem_b:*,-rem_a:old-*"),
            false,
            true,
        )
        .expect("split");
        assert!(split.has_local);
        assert_eq!(split.local_expr.as_deref(), Some("local_1"));
        assert_eq!(split.remotes.len(), 1);
        assert_eq!(split.remotes[0].config.alias, "rem_a");
        assert_eq!(split.remotes[0].patterns, vec!["logs-*", "-old-*"]);

        // Path traversal / query injection rejected.
        assert!(split_targets(&reg, Some("rem_a:../_security"), false, true).is_err());
        assert!(split_targets(&reg, Some("rem_a:logs?foo=bar"), false, true).is_err());
    }

    #[test]
    fn prefix_search_response_covers_hits_inner_hits_and_keyed_top_hits() {
        let mut val = json!({
            "hits": {
                "hits": [{
                    "_index": "logs-1",
                    "_id": "1",
                    "inner_hits": {
                        "nested": {
                            "hits": {
                                "hits": [{"_index": "logs-1", "_id": "2"}]
                            }
                        }
                    }
                }]
            },
            "aggregations": {
                "by_k": {
                    "buckets": {
                        "a": {
                            "doc_count": 1,
                            "top_hits#best": {
                                "hits": {
                                    "total": {"value": 1, "relation": "eq"},
                                    "hits": [{"_index": "logs-1", "_id": "3"}]
                                }
                            }
                        }
                    }
                }
            }
        });
        prefix_search_response("east", &mut val);
        assert_eq!(val["hits"]["hits"][0]["_index"], "east:logs-1");
        assert_eq!(
            val["hits"]["hits"][0]["inner_hits"]["nested"]["hits"]["hits"][0]["_index"],
            "east:logs-1"
        );
        assert_eq!(
            val["aggregations"]["by_k"]["buckets"]["a"]["top_hits#best"]["hits"]["hits"][0]["_index"],
            "east:logs-1"
        );
    }

    #[test]
    fn validate_aggs_rejects_unmergeable_and_sub_agg_terms_order() {
        assert!(
            validate_aggs_mergeable(&json!({"s": {"sum": {"field": "n"}}}), "remote clusters")
                .is_ok()
        );
        assert!(
            validate_aggs_mergeable(&json!({"t": {"top_hits": {"size": 2}}}), "remote clusters")
                .is_ok()
        );
        assert!(
            validate_aggs_mergeable(
                &json!({"c": {"cardinality": {"field": "u"}}}),
                "remote clusters"
            )
            .is_err()
        );
        assert!(
            validate_aggs_mergeable(
                &json!({"t": {"terms": {"field": "k", "order": {"s": "desc"}}, "aggs": {"s": {"sum": {"field": "n"}}}}}),
                "remote clusters",
            )
            .is_err()
        );
    }

    #[derive(Debug)]
    struct StubRulePolicy {
        overlapping: bool,
    }

    impl quorix_common::AccessPolicy for StubRulePolicy {
        fn allows_cluster(&self, _action: &str) -> bool {
            true
        }

        fn allows_index(&self, _action: &str, _names: &[&str]) -> bool {
            true
        }

        fn index_rules(&self, _names: &[&str]) -> quorix_common::IndexRules {
            quorix_common::IndexRules::default()
        }

        fn has_rules(&self) -> bool {
            self.overlapping
        }

        fn has_rules_overlapping(&self, _pattern: &str) -> bool {
            self.overlapping
        }
    }

    #[test]
    fn authorize_remote_targets_rejects_overlapping_dls_fls_masking_rules() {
        let remotes = vec![RemoteTarget {
            config: RemoteClusterConfig::new("east", vec!["127.0.0.1:9200".to_owned()]),
            patterns: vec!["*".to_owned(), "-ignored-*".to_owned()],
        }];
        let restricted = SecurityContext::new(
            quorix_common::Principal::new("alice"),
            quorix_common::Tenant::Global,
            1,
        )
        .with_access(Arc::new(StubRulePolicy { overlapping: true }));
        let denied = authorize_remote_targets(&restricted, crate::access::SEARCH, &remotes);
        assert!(matches!(denied, Err(QuorixError::Forbidden { .. })));

        // Metadata resolve_index does not return document or field contents.
        assert!(
            authorize_remote_targets_with_rules(
                &restricted,
                "indices:admin/resolve/index",
                &remotes,
                false,
            )
            .is_ok()
        );

        let unrestricted = SecurityContext::new(
            quorix_common::Principal::new("alice"),
            quorix_common::Tenant::Global,
            1,
        )
        .with_access(Arc::new(StubRulePolicy { overlapping: false }));
        assert!(authorize_remote_targets(&unrestricted, crate::access::SEARCH, &remotes).is_ok());
    }

    #[test]
    fn static_credentials_reject_repointed_and_downgraded_endpoints() {
        let reg = RemoteClusterRegistry::new();
        let runtime = RemoteClusterRuntime::new();
        runtime.set_allowlist(vec!["127.0.0.1:*".to_owned()]);
        runtime.set_alias_credentials(
            "east",
            RemoteClusterCredentials {
                username: Some("reader".to_owned()),
                password: Some("secret".to_owned()),
            },
        );
        runtime
            .register_static(
                &reg,
                RemoteClusterConfig::new("east", vec!["https://127.0.0.1:9200".to_owned()]),
            )
            .expect("register static");

        // Exact static endpoint passes.
        let exact = RemoteClusterConfig::new("east", vec!["https://127.0.0.1:9200".to_owned()]);
        assert!(validate_and_select_seeds(&runtime, &exact).is_ok());

        // Scheme downgrade to http:// is rejected even on the same host:port.
        let downgraded = RemoteClusterConfig::new("east", vec!["http://127.0.0.1:9200".to_owned()]);
        assert!(matches!(
            validate_and_select_seeds(&runtime, &downgraded),
            Err(RemoteHttpError::Rejected(_))
        ));

        // Repointing to another allowlisted port or path prefix is rejected.
        let repointed = RemoteClusterConfig::new("east", vec!["https://127.0.0.1:9999".to_owned()]);
        assert!(matches!(
            validate_and_select_seeds(&runtime, &repointed),
            Err(RemoteHttpError::Rejected(_))
        ));
        let prefixed =
            RemoteClusterConfig::new("east", vec!["https://127.0.0.1:9200/other".to_owned()]);
        assert!(matches!(
            validate_and_select_seeds(&runtime, &prefixed),
            Err(RemoteHttpError::Rejected(_))
        ));

        // Proxy mode pointing elsewhere is also rejected.
        let mut proxied = exact;
        proxied.mode = "proxy".to_owned();
        proxied.proxy_address = Some("https://127.0.0.1:9999".to_owned());
        assert!(matches!(
            validate_and_select_seeds(&runtime, &proxied),
            Err(RemoteHttpError::Rejected(_))
        ));

        // Nested headers/ssl keys are forbidden in dynamic cluster settings.
        assert!(is_forbidden_cluster_setting(
            "cluster.remote.east.headers.Authorization"
        ));
        assert!(is_forbidden_cluster_setting(
            "cluster.remote.east.ssl.verification_mode"
        ));
    }

    #[test]
    fn shared_byte_budget_and_strict_pattern_validation() {
        let budget = AtomicUsize::new(100);
        assert!(consume_response_bytes(&budget, 60));
        assert_eq!(budget.load(Ordering::Acquire), 40);
        assert!(!consume_response_bytes(&budget, 41));
        assert_eq!(budget.load(Ordering::Acquire), 40);
        assert!(consume_response_bytes(&budget, 40));
        assert_eq!(budget.load(Ordering::Acquire), 0);

        assert!(validate_remote_pattern("logs;param=1").is_err());
        assert!(validate_remote_pattern("logs%2f..").is_err());
        assert!(validate_remote_pattern("logs\x1b").is_err());
        assert!(validate_remote_pattern("logs-*").is_ok());

        let eng = SingleNodeEngine::new().expect("engine");
        let mut params = BTreeMap::new();
        params.insert("timeout".to_owned(), "1h".to_owned());
        let cfg = RemoteClusterConfig::new("east", vec!["127.0.0.1:9200".to_owned()]);
        let (_, req_timeout) = resolve_timeouts(&eng, &params, None, &cfg);
        assert_eq!(req_timeout, MAX_REMOTE_SEARCH_TIMEOUT);
    }

    #[test]
    fn refuse_collapse_multi_cluster_rejects_non_null_collapse() {
        assert!(refuse_collapse_multi_cluster(&json!({})).is_ok());
        assert!(refuse_collapse_multi_cluster(&json!({"collapse": null})).is_ok());
        assert!(refuse_collapse_multi_cluster(&json!({"collapse": {"field": "user"}})).is_err());
    }
}
