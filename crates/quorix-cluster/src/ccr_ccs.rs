//! Cross-Cluster Search (CCS) remote cluster registry/target parsing and the
//! Cross-Cluster Replication (CCR) manager covering all 11 OpenSearch `replication` operations.
//!
//! Strictly 100% safe Rust.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_common::{QuorixError, QuorixResult, wildcard_match};
use serde::{Deserialize, Serialize};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

// ---------------------------------------------------------------------------------------------
// CCS: Remote cluster registry + target parsing
// ---------------------------------------------------------------------------------------------

/// Live connection state of a configured remote cluster (`GET /_remote/info`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteClusterStatus {
    /// Whether at least one seed/proxy endpoint responded as an OpenSearch/Quorix node.
    pub connected: bool,
    /// Number of seed/proxy endpoints currently reachable.
    pub num_nodes_connected: u64,
    /// Cluster name reported by the remote node, if discovered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_name: Option<String>,
    /// Version reported by the remote node, if discovered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Sanitized failure summary from the latest probe/request (never secrets or raw bodies).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    /// Timestamp of the latest probe or request in Unix epoch milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_checked_ms: Option<u64>,
}

/// Configuration for one remote cluster reachable through Cross-Cluster Search.
///
/// Credentials are intentionally excluded from this struct so they can never be stored in cluster
/// settings or exposed through `/_remote/info`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteClusterConfig {
    /// Remote cluster alias used as the `alias:index` prefix in search targets.
    pub alias: String,
    /// Seed HTTP(S) or `host:port` addresses used to reach remote nodes.
    pub seeds: Vec<String>,
    /// Connection mode (`"sniff"` or `"proxy"`).
    pub mode: String,
    /// When `true`, failures on this remote cluster are skipped instead of failing the search.
    pub skip_unavailable: bool,
    /// Optional expected cluster name (`cluster.remote.<alias>.cluster_name`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_name: Option<String>,
    /// Proxy endpoint (`cluster.remote.<alias>.proxy_address`) when `mode == "proxy"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy_address: Option<String>,
    /// Optional SNI server name (`cluster.remote.<alias>.server_name`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_name: Option<String>,
    /// Optional connection count per node (`cluster.remote.<alias>.node_connections`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_connections: Option<u32>,
    /// Optional max connections per cluster (`cluster.remote.connections_per_cluster`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_connections_per_cluster: Option<u32>,
    /// Optional initial connect timeout string (`cluster.remote.initial_connect_timeout`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_connect_timeout: Option<String>,
    /// Whether connecting to this remote is enabled (`cluster.remote.connect`).
    #[serde(default = "default_true")]
    pub connect: bool,
    /// Whether this entry came from dynamic cluster settings rather than static startup config.
    #[serde(default)]
    pub from_settings: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for RemoteClusterConfig {
    fn default() -> Self {
        Self {
            alias: String::new(),
            seeds: Vec::new(),
            mode: "sniff".to_owned(),
            skip_unavailable: false,
            cluster_name: None,
            proxy_address: None,
            server_name: None,
            node_connections: None,
            max_connections_per_cluster: None,
            initial_connect_timeout: None,
            connect: true,
            from_settings: false,
        }
    }
}

impl RemoteClusterConfig {
    /// Creates a remote cluster configuration with default `sniff` mode and
    /// `skip_unavailable = false`.
    #[must_use]
    pub fn new(alias: impl Into<String>, seeds: Vec<String>) -> Self {
        Self {
            alias: alias.into(),
            seeds,
            ..Self::default()
        }
    }

    /// Overrides the connection mode.
    #[must_use]
    pub fn with_mode(mut self, mode: impl Into<String>) -> Self {
        self.mode = mode.into();
        self
    }

    /// Overrides `skip_unavailable`.
    #[must_use]
    pub const fn with_skip_unavailable(mut self, skip_unavailable: bool) -> Self {
        self.skip_unavailable = skip_unavailable;
        self
    }

    fn validate(&self) -> QuorixResult<()> {
        if self.alias.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[alias] must not be empty".to_owned(),
            });
        }
        if self.alias.contains(':') || self.alias.contains(',') {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "remote cluster alias [{}] must not contain ':' or ','",
                    self.alias
                ),
            });
        }
        if self.mode.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[mode] must not be empty".to_owned(),
            });
        }
        Ok(())
    }
}

/// Thread-safe registry of configured remote clusters (`GET /_remote/info`).
#[derive(Debug, Default)]
pub struct RemoteClusterRegistry {
    entries: Mutex<BTreeMap<String, RemoteClusterConfig>>,
    settings_aliases: Mutex<BTreeSet<String>>,
    statuses: Mutex<BTreeMap<String, RemoteClusterStatus>>,
}

impl RemoteClusterRegistry {
    /// Creates an empty remote cluster registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a remote cluster configuration.
    pub fn register(&self, config: RemoteClusterConfig) -> QuorixResult<()> {
        let _ = self.upsert(config)?;
        Ok(())
    }

    /// Registers or replaces a remote cluster configuration, returning the previous value.
    pub fn upsert(&self, config: RemoteClusterConfig) -> QuorixResult<Option<RemoteClusterConfig>> {
        config.validate()?;
        let alias = config.alias.clone();
        let from_settings = config.from_settings;
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut managed = self
            .settings_aliases
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut statuses = self.statuses.lock().unwrap_or_else(|e| e.into_inner());
        let prev = guard.insert(alias.clone(), config.clone());
        if from_settings {
            managed.insert(alias.clone());
        } else {
            managed.remove(&alias);
        }
        if prev
            .as_ref()
            .is_some_and(|old| !same_endpoint(old, &config))
        {
            statuses.remove(&alias);
        }
        Ok(prev)
    }

    /// Replaces the entries previously installed from dynamic cluster settings.
    ///
    /// Programmatic or static entries not tracked as settings-managed are preserved unless
    /// overwritten by an entry in `configs`.
    pub fn replace_settings_entries(&self, configs: Vec<RemoteClusterConfig>) -> QuorixResult<()> {
        for cfg in &configs {
            cfg.validate()?;
        }
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut managed = self
            .settings_aliases
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut statuses = self.statuses.lock().unwrap_or_else(|e| e.into_inner());
        let incoming: BTreeSet<String> = configs.iter().map(|c| c.alias.clone()).collect();
        for old_alias in managed.iter() {
            if !incoming.contains(old_alias) {
                entries.remove(old_alias);
                statuses.remove(old_alias);
            }
        }
        let mut next_managed = BTreeSet::new();
        for cfg in configs {
            let alias = cfg.alias.clone();
            if cfg.from_settings {
                next_managed.insert(alias.clone());
            }
            if entries
                .get(&alias)
                .is_some_and(|old| !same_endpoint(old, &cfg))
            {
                statuses.remove(&alias);
            }
            entries.insert(alias, cfg);
        }
        *managed = next_managed;
        Ok(())
    }

    /// Removes a remote cluster configuration by alias.
    pub fn remove(&self, alias: &str) -> Option<RemoteClusterConfig> {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut managed = self
            .settings_aliases
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut statuses = self.statuses.lock().unwrap_or_else(|e| e.into_inner());
        managed.remove(alias);
        statuses.remove(alias);
        guard.remove(alias)
    }

    /// Records the latest observed connection status for `alias` if it is still registered.
    pub fn set_status(&self, alias: &str, status: RemoteClusterStatus) {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if !entries.contains_key(alias) {
            return;
        }
        let mut statuses = self.statuses.lock().unwrap_or_else(|e| e.into_inner());
        statuses.insert(alias.to_owned(), status);
    }

    /// Returns the last observed connection status for `alias` (disconnected by default).
    #[must_use]
    pub fn status(&self, alias: &str) -> RemoteClusterStatus {
        let guard = self.statuses.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(alias).cloned().unwrap_or_default()
    }

    /// Returns the configuration for `alias`, if registered.
    #[must_use]
    pub fn get(&self, alias: &str) -> Option<RemoteClusterConfig> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(alias).cloned()
    }

    /// Returns `true` when `alias` is registered.
    #[must_use]
    pub fn contains(&self, alias: &str) -> bool {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.contains_key(alias)
    }

    /// Lists all registered remote clusters sorted by alias.
    #[must_use]
    pub fn list(&self) -> Vec<RemoteClusterConfig> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.values().cloned().collect()
    }

    /// Returns all registered cluster aliases sorted ascending.
    #[must_use]
    pub fn all_aliases(&self) -> BTreeSet<String> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.keys().cloned().collect()
    }

    /// Resolves a cluster alias expression (exact name or `*` wildcard pattern) against registered
    /// remote clusters, sorted ascending.
    #[must_use]
    pub fn resolve_aliases(&self, pattern: &str) -> Vec<String> {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(pattern) {
            return vec![pattern.to_owned()];
        }
        if pattern.contains('*') {
            return guard
                .keys()
                .filter(|alias| wildcard_match(pattern, alias))
                .cloned()
                .collect();
        }
        Vec::new()
    }

    /// Returns the registered alias count.
    #[must_use]
    pub fn len(&self) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.len()
    }

    /// Returns `true` when no remote clusters are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn same_endpoint(a: &RemoteClusterConfig, b: &RemoteClusterConfig) -> bool {
    a.seeds == b.seeds
        && a.mode == b.mode
        && a.proxy_address == b.proxy_address
        && a.server_name == b.server_name
        && a.connect == b.connect
}

/// Parses a Cross-Cluster Search target of the form `remote_alias:index_pattern`.
///
/// Returns `(Some(alias), index_pattern)` when a non-empty remote alias prefix is present,
/// or `(None, target)` for local targets. Only the first `:` separates the alias so index
/// patterns containing colons remain intact:
///
/// ```
/// # use quorix_cluster::parse_ccs_target;
/// assert_eq!(parse_ccs_target("remote_cluster:logs-*"), (Some("remote_cluster"), "logs-*"));
/// assert_eq!(parse_ccs_target("logs-*"), (None, "logs-*"));
/// ```
#[must_use]
pub fn parse_ccs_target(target: &str) -> (Option<&str>, &str) {
    match target.split_once(':') {
        Some((alias, rest)) if !alias.is_empty() => (Some(alias), rest),
        _ => (None, target),
    }
}

/// Resolves a CCS target against the registry, returning the local index expression plus the
/// optional `(remote_cluster_config, remote_index_pattern)` pair.
pub fn resolve_ccs_target<'a>(
    registry: &RemoteClusterRegistry,
    target: &'a str,
) -> QuorixResult<(&'a str, Option<RemoteClusterConfig>)> {
    let (alias, index_pattern) = parse_ccs_target(target);
    let Some(alias) = alias else {
        return Ok((index_pattern, None));
    };
    let config = registry
        .get(alias)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("no remote cluster configured with alias [{alias}]"),
        })?;
    Ok((index_pattern, Some(config)))
}

// ---------------------------------------------------------------------------------------------
// CCR: Cross-Cluster Replication manager (11 operations)
// ---------------------------------------------------------------------------------------------

/// An autofollow replication rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutofollowRule {
    /// Optional rule name; defaults to `<leader_alias>:<pattern>` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Alias of the leader (source) cluster.
    pub leader_alias: String,
    /// Index pattern on the leader cluster automatically followed.
    pub pattern: String,
}

impl AutofollowRule {
    /// Creates an autofollow rule without an explicit name.
    #[must_use]
    pub fn new(leader_alias: impl Into<String>, pattern: impl Into<String>) -> Self {
        Self {
            name: None,
            leader_alias: leader_alias.into(),
            pattern: pattern.into(),
        }
    }

    /// Creates an autofollow rule with an explicit name.
    #[must_use]
    pub fn named(
        name: impl Into<String>,
        leader_alias: impl Into<String>,
        pattern: impl Into<String>,
    ) -> Self {
        Self {
            name: Some(name.into()),
            leader_alias: leader_alias.into(),
            pattern: pattern.into(),
        }
    }

    /// Canonical map key for this rule.
    #[must_use]
    pub fn key(&self) -> String {
        self.name
            .clone()
            .unwrap_or_else(|| format!("{}:{}", self.leader_alias, self.pattern))
    }

    fn validate(&self) -> QuorixResult<()> {
        if self.leader_alias.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[leader_alias] must not be empty".to_owned(),
            });
        }
        if self.pattern.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[pattern] must not be empty".to_owned(),
            });
        }
        Ok(())
    }
}

/// Statistics for one autofollow rule (`GET /_plugins/_replication/autofollow_stats`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutofollowStats {
    /// Rule name (or `<leader_alias>:<pattern>` when unnamed).
    pub autofollow_name: String,
    /// Leader cluster alias.
    pub leader_alias: String,
    /// Followed leader index pattern.
    pub pattern: String,
    /// Number of follower indices successfully started for this rule.
    pub num_success_start_replication: u64,
    /// Number of follower indices that failed to start.
    pub num_failed_start_replication: u64,
    /// Number of failed leader calls.
    pub num_failed_leader_calls: u64,
    /// Indices that failed to start replication.
    pub failed_indices: Vec<String>,
}

/// Lifecycle state of a follower index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FollowerState {
    /// Replication is actively syncing.
    Syncing,
    /// Replication is paused.
    Paused,
    /// Replication has been stopped (follower index is no longer read-only).
    Stopped,
}

impl FollowerState {
    /// Returns the OpenSearch uppercase status label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Syncing => "SYNCING",
            Self::Paused => "PAUSED",
            Self::Stopped => "STOPPED",
        }
    }
}

/// State for a single follower index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FollowerReplication {
    /// Follower index name.
    pub index: String,
    /// Leader cluster alias.
    pub leader_alias: String,
    /// Leader index name.
    pub leader_index: String,
    /// Current lifecycle state.
    pub state: FollowerState,
    /// Replication settings (e.g. `max_read_batch_size`, `sync_interval`).
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
    /// Last update timestamp in Unix epoch milliseconds.
    pub updated_at_ms: u64,
    /// Last known synced global checkpoint.
    pub last_synced_global_checkpoint: u64,
    /// Number of operations read from the leader.
    pub operations_read: u64,
    /// Number of operations written on the follower.
    pub operations_written: u64,
    /// Number of times replication has been paused.
    pub num_paused_times: u64,
}

/// Per-follower statistics returned by `GET /_plugins/_replication/follower_stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FollowerStats {
    /// Follower index name.
    pub follower_index: String,
    /// Stable UUID assigned to the follower index.
    pub follower_index_uuid: String,
    /// Leader cluster alias.
    pub leader_alias: String,
    /// Leader index name.
    pub leader_index: String,
    /// Current lifecycle status label.
    pub status: String,
    /// Total time paused in milliseconds.
    pub total_paused_time_in_millis: u64,
    /// Total time spent reading from the leader in milliseconds.
    pub total_read_time_in_millis: u64,
    /// Total time spent writing to the follower in milliseconds.
    pub total_write_time_in_millis: u64,
    /// Number of times replication has been paused.
    pub num_paused_times: u64,
    /// Number of operations read from the leader.
    pub operations_read: u64,
    /// Number of operations written on the follower.
    pub operations_written: u64,
}

/// Per-leader-index statistics returned by `GET /_plugins/_replication/leader_stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaderStats {
    /// Leader index name.
    pub leader_index: String,
    /// Number of follower indices replicating from this leader index.
    pub num_replicated_indices: u64,
    /// Number of operations read from this leader index.
    pub operations_read: u64,
    /// Number of operations acknowledged by followers.
    pub operations_written: u64,
}

#[derive(Debug, Default)]
struct CcrState {
    autofollow: BTreeMap<String, AutofollowRule>,
    followers: BTreeMap<String, FollowerReplication>,
}

/// Thread-safe Cross-Cluster Replication manager implementing all 11 OpenSearch
/// `_plugins/_replication` operations.
#[derive(Debug, Default)]
pub struct CcrReplicationManager {
    state: Mutex<CcrState>,
}

impl CcrReplicationManager {
    /// Creates an empty CCR manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // ----- Autofollow rules (3 ops: create/update, delete, stats) ----------------------------

    /// Creates or updates an autofollow rule (`POST /_plugins/_replication/_autofollow`).
    pub fn create_autofollow(&self, rule: AutofollowRule) -> QuorixResult<AutofollowRule> {
        rule.validate()?;
        let key = rule.key();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.autofollow.insert(key, rule.clone());
        Ok(rule)
    }

    /// Convenience wrapper creating/updating an autofollow rule from raw fields.
    pub fn create_autofollow_pattern(
        &self,
        leader_alias: &str,
        pattern: &str,
        name: Option<&str>,
    ) -> QuorixResult<AutofollowRule> {
        let rule = AutofollowRule {
            name: name.map(str::to_owned),
            leader_alias: leader_alias.to_owned(),
            pattern: pattern.to_owned(),
        };
        self.create_autofollow(rule)
    }

    /// Deletes an autofollow rule by rule name/key
    /// (`DELETE /_plugins/_replication/_autofollow`).
    pub fn delete_autofollow(&self, name: &str) -> QuorixResult<AutofollowRule> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rule) = guard.autofollow.remove(name) {
            return Ok(rule);
        }
        // Fall back to matching an unnamed rule's canonical `<alias>:<pattern>` key.
        Err(QuorixError::ResourceNotFound {
            resource_type: "autofollow_rule".to_owned(),
            resource_id: name.to_owned(),
            reason: format!("autofollow rule [{name}] not found"),
        })
    }

    /// Deletes an autofollow rule matching `(leader_alias, pattern)`.
    pub fn delete_autofollow_pattern(
        &self,
        leader_alias: &str,
        pattern: &str,
    ) -> QuorixResult<AutofollowRule> {
        let canonical = format!("{leader_alias}:{pattern}");
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rule) = guard.autofollow.remove(&canonical) {
            return Ok(rule);
        }
        let found_key = guard
            .autofollow
            .iter()
            .find(|(_, rule)| rule.leader_alias == leader_alias && rule.pattern == pattern)
            .map(|(key, _)| key.clone());
        match found_key.and_then(|key| guard.autofollow.remove(&key)) {
            Some(rule) => Ok(rule),
            None => Err(QuorixError::ResourceNotFound {
                resource_type: "autofollow_rule".to_owned(),
                resource_id: canonical,
                reason: format!(
                    "autofollow rule for leader_alias [{leader_alias}] and pattern [{pattern}] not found"
                ),
            }),
        }
    }

    /// Lists all autofollow rules.
    #[must_use]
    pub fn autofollow_rules(&self) -> Vec<AutofollowRule> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.autofollow.values().cloned().collect()
    }

    /// Returns autofollow statistics (`GET /_plugins/_replication/autofollow_stats`).
    #[must_use]
    pub fn autofollow_stats(&self) -> Vec<AutofollowStats> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .autofollow
            .values()
            .map(|rule| {
                let started = guard
                    .followers
                    .values()
                    .filter(|f| {
                        f.leader_alias == rule.leader_alias
                            && wildcard_match(&rule.pattern, &f.leader_index)
                    })
                    .count();
                AutofollowStats {
                    autofollow_name: rule.key(),
                    leader_alias: rule.leader_alias.clone(),
                    pattern: rule.pattern.clone(),
                    num_success_start_replication: u64::try_from(started).unwrap_or(u64::MAX),
                    num_failed_start_replication: 0,
                    num_failed_leader_calls: 0,
                    failed_indices: Vec::new(),
                }
            })
            .collect()
    }

    // ----- Follower lifecycle (8 ops: start, pause, resume, stop, update, status, stats x2) ---

    /// Starts following a leader index (`PUT /_plugins/_replication/{index}/_start`).
    pub fn start_follower(
        &self,
        index: &str,
        leader_alias: &str,
        leader_index: &str,
    ) -> QuorixResult<FollowerReplication> {
        if index.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[index] must not be empty".to_owned(),
            });
        }
        if leader_alias.trim().is_empty() || leader_index.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[leader_alias] and [leader_index] must not be empty".to_owned(),
            });
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.followers.contains_key(index) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "follower_index".to_owned(),
                resource_id: index.to_owned(),
                index_uuid: None,
                reason: format!("follower index [{index}] already exists"),
            });
        }
        let follower = FollowerReplication {
            index: index.to_owned(),
            leader_alias: leader_alias.to_owned(),
            leader_index: leader_index.to_owned(),
            state: FollowerState::Syncing,
            settings: BTreeMap::new(),
            updated_at_ms: now_unix_ms(),
            last_synced_global_checkpoint: 0,
            operations_read: 0,
            operations_written: 0,
            num_paused_times: 0,
        };
        guard.followers.insert(index.to_owned(), follower.clone());
        Ok(follower)
    }

    /// Pauses replication for a follower index (`POST /_plugins/_replication/{index}/_pause`).
    pub fn pause_follower(&self, index: &str) -> QuorixResult<FollowerReplication> {
        self.transition_follower(index, |follower| {
            if follower.state != FollowerState::Paused {
                follower.state = FollowerState::Paused;
                follower.num_paused_times += 1;
            }
            Ok(())
        })
    }

    /// Resumes replication for a paused follower index (`POST /_plugins/_replication/{index}/_resume`).
    pub fn resume_follower(&self, index: &str) -> QuorixResult<FollowerReplication> {
        self.transition_follower(index, |follower| {
            if follower.state == FollowerState::Stopped {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "cannot resume stopped follower index [{index}]; start replication again"
                    ),
                });
            }
            follower.state = FollowerState::Syncing;
            Ok(())
        })
    }

    /// Stops replication for a follower index (`POST /_plugins/_replication/{index}/_stop`).
    pub fn stop_follower(&self, index: &str) -> QuorixResult<FollowerReplication> {
        self.transition_follower(index, |follower| {
            follower.state = FollowerState::Stopped;
            Ok(())
        })
    }

    fn transition_follower<F>(&self, index: &str, mutate: F) -> QuorixResult<FollowerReplication>
    where
        F: FnOnce(&mut FollowerReplication) -> QuorixResult<()>,
    {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let follower =
            guard
                .followers
                .get_mut(index)
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "follower_index".to_owned(),
                    resource_id: index.to_owned(),
                    reason: format!("follower index [{index}] not found"),
                })?;
        mutate(follower)?;
        follower.updated_at_ms = now_unix_ms();
        Ok(follower.clone())
    }

    /// Updates replication settings for a follower index
    /// (`PUT /_plugins/_replication/{index}/_update`).
    pub fn update_follower(
        &self,
        index: &str,
        settings: BTreeMap<String, String>,
    ) -> QuorixResult<FollowerReplication> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let follower =
            guard
                .followers
                .get_mut(index)
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "follower_index".to_owned(),
                    resource_id: index.to_owned(),
                    reason: format!("follower index [{index}] not found"),
                })?;
        for (key, value) in settings {
            follower.settings.insert(key, value);
        }
        follower.updated_at_ms = now_unix_ms();
        Ok(follower.clone())
    }

    /// Returns the follower replication record for `index`
    /// (`GET /_plugins/_replication/{index}/_status`).
    pub fn status(&self, index: &str) -> QuorixResult<FollowerReplication> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .followers
            .get(index)
            .cloned()
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "follower_index".to_owned(),
                resource_id: index.to_owned(),
                reason: format!("follower index [{index}] not found"),
            })
    }

    /// Returns all follower replication records.
    #[must_use]
    pub fn followers(&self) -> Vec<FollowerReplication> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.followers.values().cloned().collect()
    }

    /// Returns follower statistics (`GET /_plugins/_replication/follower_stats`).
    #[must_use]
    pub fn follower_stats(&self) -> Vec<FollowerStats> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .followers
            .values()
            .map(|f| FollowerStats {
                follower_index: f.index.clone(),
                follower_index_uuid: stable_uuid(&f.index),
                leader_alias: f.leader_alias.clone(),
                leader_index: f.leader_index.clone(),
                status: f.state.as_str().to_owned(),
                total_paused_time_in_millis: 0,
                total_read_time_in_millis: 0,
                total_write_time_in_millis: 0,
                num_paused_times: f.num_paused_times,
                operations_read: f.operations_read,
                operations_written: f.operations_written,
            })
            .collect()
    }

    /// Returns leader statistics (`GET /_plugins/_replication/leader_stats`).
    #[must_use]
    pub fn leader_stats(&self) -> Vec<LeaderStats> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut by_leader: BTreeMap<String, LeaderStats> = BTreeMap::new();
        for follower in guard.followers.values() {
            let entry = by_leader
                .entry(follower.leader_index.clone())
                .or_insert_with(|| LeaderStats {
                    leader_index: follower.leader_index.clone(),
                    num_replicated_indices: 0,
                    operations_read: 0,
                    operations_written: 0,
                });
            entry.num_replicated_indices += 1;
            entry.operations_read += follower.operations_read;
            entry.operations_written += follower.operations_written;
        }
        by_leader.into_values().collect()
    }

    /// Returns the distinct follower index names currently tracked.
    #[must_use]
    pub fn follower_indices(&self) -> BTreeSet<String> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.followers.keys().cloned().collect()
    }

    // ----- OpenAPI operation-name aliases ----------------------------------------------------

    /// Alias for [`Self::create_autofollow`] (`replication.create_replication_rule`).
    pub fn create_replication_rule(&self, rule: AutofollowRule) -> QuorixResult<AutofollowRule> {
        self.create_autofollow(rule)
    }

    /// Alias for [`Self::delete_autofollow`] (`replication.delete_replication_rule`).
    pub fn delete_replication_rule(&self, name: &str) -> QuorixResult<AutofollowRule> {
        self.delete_autofollow(name)
    }

    /// Alias for [`Self::autofollow_stats`] (`replication.autofollow_stats`).
    #[must_use]
    pub fn get_autofollow_stats(&self) -> Vec<AutofollowStats> {
        self.autofollow_stats()
    }

    /// Alias for [`Self::start_follower`] (`replication.start`).
    pub fn start_replication(
        &self,
        index: &str,
        leader_alias: &str,
        leader_index: &str,
    ) -> QuorixResult<FollowerReplication> {
        self.start_follower(index, leader_alias, leader_index)
    }

    /// Alias for [`Self::pause_follower`] (`replication.pause`).
    pub fn pause_replication(&self, index: &str) -> QuorixResult<FollowerReplication> {
        self.pause_follower(index)
    }

    /// Alias for [`Self::resume_follower`] (`replication.resume`).
    pub fn resume_replication(&self, index: &str) -> QuorixResult<FollowerReplication> {
        self.resume_follower(index)
    }

    /// Alias for [`Self::stop_follower`] (`replication.stop`).
    pub fn stop_replication(&self, index: &str) -> QuorixResult<FollowerReplication> {
        self.stop_follower(index)
    }

    /// Alias for [`Self::update_follower`] (`replication.update_settings`).
    pub fn update_replication(
        &self,
        index: &str,
        settings: BTreeMap<String, String>,
    ) -> QuorixResult<FollowerReplication> {
        self.update_follower(index, settings)
    }

    /// Alias for [`Self::status`] (`replication.status`).
    pub fn replication_status(&self, index: &str) -> QuorixResult<FollowerReplication> {
        self.status(index)
    }

    /// Alias for [`Self::leader_stats`] (`replication.leader_stats`).
    #[must_use]
    pub fn get_leader_stats(&self) -> Vec<LeaderStats> {
        self.leader_stats()
    }

    /// Alias for [`Self::follower_stats`] (`replication.follower_stats`).
    #[must_use]
    pub fn get_follower_stats(&self) -> Vec<FollowerStats> {
        self.follower_stats()
    }
}

fn stable_uuid(seed: &str) -> String {
    // Deterministic, dependency-free 128-bit FNV-1a derived UUID string for stats/diagnostics.
    let mut hi: u64 = 0xcbf2_9ce4_8422_2325;
    let mut lo: u64 = 0x8422_2325_cbf2_9ce4;
    for &byte in seed.as_bytes() {
        hi ^= u64::from(byte);
        hi = hi.wrapping_mul(0x0000_0100_0000_01b3);
        lo ^= hi.rotate_left(7);
        lo = lo.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!(
        "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
        (hi >> 32) as u32,
        (hi >> 16) as u16,
        (hi & 0x0fff) as u16,
        (lo >> 52) & 0x0fff,
        lo & 0x0000_ffff_ffff_ffff
    )
}
