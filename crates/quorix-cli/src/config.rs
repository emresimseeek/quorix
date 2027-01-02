//! Zero-dependency CLI argument parser and OpenSearch/Quorix YAML configuration loader.
//!
//! Supports `--config <path>` / `-c <path>`, repeatable `-E key=value` overrides, `--version` /
//! `-V`, and `--help` / `-h`. Parses flat dotted keys, nested indented mappings, block lists,
//! inline flow lists, comments, quoted strings, booleans, integers, and floats.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use quorix_common::outbound_tls::{OutboundSettings, OutboundTls};
use quorix_common::{
    IndexBufferSetting, MemoryProfile, PoolConfig, QuorixError, QuorixResult, ShardKey,
    ThreadPoolRegistryConfig, parse_memory_limit_override,
};
use quorix_security::{HotReloadCertResolver, HttpTlsConfig, ReloadCertsReport};
use quorix_transport::{QuicTlsConfig, TransportCertReport, TransportDnAllowlist};

/// Default HTTP bind host (`network.host`): loopback, like OpenSearch when nothing is
/// configured. Security is off by default, so the node must not be reachable from the network
/// unless the operator asks for it.
pub const DEFAULT_NETWORK_HOST: &str = "127.0.0.1";
/// Default HTTP port (`http.port`).
pub const DEFAULT_HTTP_PORT: u16 = 9200;
/// Default transport data/bulk port (`transport.port`).
pub const DEFAULT_TRANSPORT_PORT: u16 = 9300;
/// Default isolated Raft/control port (`transport.control_port`).
pub const DEFAULT_TRANSPORT_CONTROL_PORT: u16 = 9301;
/// Default HTTP max content length (`100 MiB`).
pub const DEFAULT_MAX_CONTENT_LENGTH: u64 = 100 * 1024 * 1024;
/// Default graceful shutdown drain timeout (`30s`).
pub const DEFAULT_SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);
/// Default wait after marking the node unready and before closing the HTTP listener (`0s`).
pub const DEFAULT_SHUTDOWN_PRE_DRAIN_WAIT: Duration = Duration::ZERO;
/// Default time a clustered node waits for its initial shard copies to catch up before
/// reporting ready anyway (`quorix.readiness.catch_up_timeout`).
pub const DEFAULT_READINESS_CATCH_UP_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// Default WAL segment size (`16 MiB` default for CLI balanced footprint; configurable).
pub const DEFAULT_CLI_WAL_SEGMENT_SIZE: u64 = 64 * 1024 * 1024;

use crate::keystore::{KeystoreCommand, parse_keystore_args};
use crate::migrate::{MigrateCommand, parse_migrate_args};

/// Parsed CLI action.
#[derive(Debug, Clone, PartialEq)]
pub enum CliAction {
    /// Start the Quorix node with the given config path and `-E key=value` overrides.
    Run(CliArgs),
    /// Execute a `quorix keystore` management subcommand.
    Keystore(KeystoreCommand),
    /// Execute a `quorix migrate` subcommand (`preflight`, `clone-meta`, `reindex`, `snapshot-import`, `shadow-diff`, `verify`).
    Migrate(MigrateCommand),
    /// Probe a running node for container health checks (`quorix health`).
    Health(HealthArgs),
    /// Diagnose an `opensearch.yml` / `quorix.yml` file and print migration diagnostics.
    CheckConfig(CheckConfigArgs),
    /// Print version banner and exit `0`.
    Version,
    /// Print usage help and exit `0`.
    Help,
}

/// Parsed arguments for `quorix --config <path> --check-config`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CheckConfigArgs {
    /// Optional config file path (`--config` / `-c`).
    pub config_path: Option<PathBuf>,
    /// Repeatable `-E key=value` overrides.
    pub overrides: Vec<(String, String)>,
    /// Emit structured JSON output (`--json`).
    pub json: bool,
}

/// Arguments of `quorix health`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthArgs {
    /// Base URL of the node to probe.
    pub url: String,
    /// Skip TLS certificate verification (self-signed node certificates).
    pub insecure: bool,
    /// Also require that the node has found its cluster manager (`--joined`).
    pub joined: bool,
    /// User name for the request (`--user`); the password is read from `password_env`.
    pub user: Option<String>,
    /// Name of the environment variable that holds the password (`--password-env`).
    pub password_env: Option<String>,
}

/// Parses the arguments after `quorix health`.
fn parse_health_args<I>(mut iter: I) -> QuorixResult<HealthArgs>
where
    I: Iterator<Item = String>,
{
    let mut args = HealthArgs {
        url: "http://127.0.0.1:9200".to_owned(),
        insecure: false,
        joined: false,
        user: None,
        password_env: None,
    };
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--url" => {
                args.url = iter.next().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "flag [--url] requires a URL".to_owned(),
                })?;
            }
            "--insecure" => args.insecure = true,
            "--joined" => args.joined = true,
            flag @ ("--user" | "--password-env") => {
                let value = iter.next().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("flag [{flag}] requires a value"),
                })?;
                if flag == "--user" {
                    args.user = Some(value);
                } else {
                    args.password_env = Some(value);
                }
            }
            other if other.starts_with("--url=") => {
                args.url = other.trim_start_matches("--url=").to_owned();
            }
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "unknown health argument [{other}]; use [--url URL] [--insecure] [--joined] [--user NAME --password-env VAR]"
                    ),
                });
            }
        }
    }
    Ok(args)
}

/// Parsed command-line arguments for `CliAction::Run`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliArgs {
    /// Optional path to `quorix.yml` or `opensearch.yml`.
    pub config_path: Option<PathBuf>,
    /// Repeatable `-E key=value` setting overrides taking precedence over YAML.
    pub overrides: Vec<(String, String)>,
}

/// Disk allocation watermark percentages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskWatermarks {
    /// Low watermark (default `"85%"`).
    pub low: String,
    /// High watermark (default `"90%"`).
    pub high: String,
    /// Flood stage watermark (default `"95%"`).
    pub flood_stage: String,
}

impl Default for DiskWatermarks {
    fn default() -> Self {
        Self {
            low: "85%".to_owned(),
            high: "90%".to_owned(),
            flood_stage: "95%".to_owned(),
        }
    }
}

/// Absolute byte threshold for test nodes so host disk pressure never blocks index creation.
pub const TEST_DISK_WATERMARK_BYTES: &str = "1b";

/// YAML snippet setting all three disk watermarks to [`TEST_DISK_WATERMARK_BYTES`] for test nodes.
pub const TEST_DISK_WATERMARKS_YML: &str = "cluster.routing.allocation.disk.watermark.low: 1b\n\
cluster.routing.allocation.disk.watermark.high: 1b\n\
cluster.routing.allocation.disk.watermark.flood_stage: 1b\n";

impl DiskWatermarks {
    /// Byte-sized watermarks that never trigger on a usable host disk, for test nodes only.
    #[must_use]
    pub fn disabled_for_tests() -> Self {
        Self {
            low: TEST_DISK_WATERMARK_BYTES.to_owned(),
            high: TEST_DISK_WATERMARK_BYTES.to_owned(),
            flood_stage: TEST_DISK_WATERMARK_BYTES.to_owned(),
        }
    }
}

/// Optional per-pool overrides from `thread_pool.<name>.{size,queue_size}`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThreadPoolOverrides {
    /// Optional worker thread count (`size`).
    pub size: Option<usize>,
    /// Optional bounded queue capacity (`queue_size`).
    pub queue_size: Option<usize>,
}

impl ThreadPoolOverrides {
    /// Applies overrides onto a base [`PoolConfig`].
    #[must_use]
    pub fn apply_to(&self, mut base: PoolConfig) -> PoolConfig {
        if let Some(size) = self.size
            && size > 0
        {
            base.threads = size;
        }
        if let Some(q) = self.queue_size
            && q > 0
        {
            base.queue_capacity = q;
        }
        base
    }
}

/// Structured warning emitted for ignored JVM-only or legacy OpenSearch settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigWarning {
    /// Ignored setting key.
    pub key: String,
    /// Human-readable reason.
    pub reason: String,
}

/// Classification for a parsed OpenSearch/Quorix configuration key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigDiagnosticKind {
    /// Directly supported by Quorix with the same semantics.
    Supported,
    /// Supported via a Quorix equivalent setting or runtime mechanism.
    Mapped,
    /// JVM-only or deprecated OpenSearch/Lucene setting safely ignored by Quorix.
    IgnoredJvmOnly,
    /// Unrecognized setting not supported by Quorix.
    Unsupported,
}

/// One structured configuration diagnostic entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigDiagnostic {
    /// Setting key from the YAML file.
    pub key: String,
    /// Rendered scalar/list value.
    pub value: String,
    /// Diagnostic classification.
    pub kind: ConfigDiagnosticKind,
    /// Optional Quorix target setting or mechanism.
    pub target: Option<String>,
    /// Human-readable explanation.
    pub detail: String,
}

/// Aggregate configuration diagnostics report produced by [`diagnose_opensearch_config`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigDiagnosticsReport {
    pub entries: Vec<ConfigDiagnostic>,
    pub supported: usize,
    pub mapped: usize,
    pub ignored_jvm_only: usize,
    pub unsupported: usize,
}

impl ConfigDiagnosticsReport {
    /// Returns exit code `0` for a diagnostic report (always informational).
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        0
    }
}

/// Transport mTLS certificate configuration (`transport.tls.*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportTlsConfig {
    /// PEM certificate chain file (`transport.tls.cert` / `tls.crt` Secret key).
    pub cert_file: PathBuf,
    /// PEM private key file (`transport.tls.key` / `tls.key` Secret key).
    pub key_file: PathBuf,
    /// Optional PEM trusted CA bundle (`transport.tls.ca` / `ca.crt`).
    pub ca_file: Option<PathBuf>,
    /// TLS server name used for SNI / hostname verification.
    pub server_name: String,
    /// Node certificate DN/SAN allowlist patterns (`plugins.security.nodes_dn` style).
    pub nodes_dn: Vec<String>,
    /// Whether node-to-node mTLS client authentication is enforced (default `true`).
    pub client_auth: bool,
}

impl TransportTlsConfig {
    /// Reads the configured PEM files (bounded to 4 MiB each).
    pub fn read_pem_files(&self) -> QuorixResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let cert =
            crate::tls_watch::read_pem_bounded(&self.cert_file).map_err(|err| QuorixError::Io {
                reason: format!(
                    "failed to read transport TLS cert {}: {err}",
                    self.cert_file.display()
                ),
                caused_by: None,
            })?;
        let key =
            crate::tls_watch::read_pem_bounded(&self.key_file).map_err(|err| QuorixError::Io {
                reason: format!(
                    "failed to read transport TLS key {}: {err}",
                    self.key_file.display()
                ),
                caused_by: None,
            })?;
        let ca_path = self
            .ca_file
            .as_ref()
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "transport.tls.ca (CA bundle PEM) is required for mTLS transport"
                    .to_owned(),
            })?;
        let ca = crate::tls_watch::read_pem_bounded(ca_path).map_err(|err| QuorixError::Io {
            reason: format!(
                "failed to read transport TLS CA {}: {err}",
                ca_path.display()
            ),
            caused_by: None,
        })?;
        Ok((cert, key, ca))
    }

    /// Builds the transport [`QuicTlsConfig`] from already-read PEM bytes.
    pub fn quic_tls_config_from_pem(
        &self,
        cert: &[u8],
        key: &[u8],
        ca: &[u8],
    ) -> QuorixResult<QuicTlsConfig> {
        if self.client_auth || !self.nodes_dn.is_empty() {
            let patterns = if self.nodes_dn.is_empty() {
                vec!["*".to_owned()]
            } else {
                self.nodes_dn.clone()
            };
            let allowlist = TransportDnAllowlist::from_patterns(patterns)?;
            QuicTlsConfig::from_pem_mtls(cert, key, ca, self.server_name.as_str(), allowlist)
        } else {
            QuicTlsConfig::from_pem(cert, key, ca, self.server_name.as_str())
        }
    }

    /// Builds the transport [`QuicTlsConfig`] from the configured PEM files.
    pub fn quic_tls_config(&self) -> QuorixResult<QuicTlsConfig> {
        let (cert, key, ca) = self.read_pem_files()?;
        self.quic_tls_config_from_pem(&cert, &key, &ca)
    }
}

/// HTTP listener TLS certificate configuration (`http.tls.*` / `plugins.security.ssl.http.*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeHttpTlsConfig {
    /// PEM certificate chain file.
    pub cert_file: PathBuf,
    /// PEM private key file.
    pub key_file: PathBuf,
    /// Optional PEM trusted CA bundle used for client certificate verification.
    pub ca_file: Option<PathBuf>,
    /// Whether client certificates are requested/validated.
    pub client_auth: bool,
}

/// Hot-reloadable PEM TLS configuration for node transport and HTTP listeners.
///
/// Wraps [`quorix_security::HotReloadCertResolver`] for HTTP TLS and delegates transport reloads
/// to [`quorix_transport::QuicTransport::reload_transport_certs_files`] so cert-manager Secret
/// rotations are picked up by new handshakes without restarting the process.
#[derive(Clone)]
pub struct HotReloadableTlsConfig {
    /// Underlying transport mTLS configuration (file paths + allowlist).
    pub transport: TransportTlsConfig,
    /// Hot-reloadable HTTP certificate resolver from `quorix-security`.
    pub http_resolver: Arc<HotReloadCertResolver>,
}

impl fmt::Debug for HotReloadableTlsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HotReloadableTlsConfig")
            .field("cert_file", &self.transport.cert_file)
            .field("key_file", &self.transport.key_file)
            .field("ca_file", &self.transport.ca_file)
            .field("server_name", &self.transport.server_name)
            .field("client_auth", &self.transport.client_auth)
            .finish()
    }
}

impl HotReloadableTlsConfig {
    /// Loads PEM cert/key files into a hot-reloadable configuration.
    pub fn from_transport_config(transport: TransportTlsConfig) -> QuorixResult<Self> {
        let http_resolver = Arc::new(HotReloadCertResolver::from_files(
            &transport.cert_file,
            &transport.key_file,
        )?);
        Ok(Self {
            transport,
            http_resolver,
        })
    }

    /// Extracts a hot-reloadable TLS configuration from a [`NodeConfig`], if TLS is configured.
    pub fn from_node_config(config: &NodeConfig) -> QuorixResult<Option<Self>> {
        config
            .transport_tls
            .clone()
            .map(Self::from_transport_config)
            .transpose()
    }

    /// Builds a transport [`QuicTlsConfig`] from the configured PEM files.
    pub fn quic_tls_config(&self) -> QuorixResult<QuicTlsConfig> {
        self.transport.quic_tls_config()
    }

    /// Builds an [`HttpTlsConfig`] pointing at the configured PEM files and CA bundle.
    #[must_use]
    pub fn http_tls_config(&self) -> HttpTlsConfig {
        HttpTlsConfig {
            enabled: true,
            pemcert_filepath: Some(self.transport.cert_file.clone()),
            pemkey_filepath: Some(self.transport.key_file.clone()),
            pemtrustedcas_filepath: self.transport.ca_file.clone(),
            clientauth_mode: if self.transport.client_auth {
                quorix_security::ClientAuthMode::Optional
            } else {
                quorix_security::ClientAuthMode::None
            },
            admin_dn: Vec::new(),
        }
    }

    /// Reloads the HTTP certificate resolver from the configured PEM files.
    pub fn reload_http(&self) -> QuorixResult<ReloadCertsReport> {
        self.http_resolver.reload_from_configured_files()
    }

    /// Reloads the QUIC transport certificates from the configured PEM files.
    pub fn reload_transport(
        &self,
        transport: &quorix_transport::QuicTransport,
    ) -> QuorixResult<TransportCertReport> {
        transport.reload_transport_certs_files(&self.transport.cert_file, &self.transport.key_file)
    }
}

/// Default of `index.unassigned.node_left.delayed_timeout`.
pub const DEFAULT_NODE_LEFT_DELAY: Duration = Duration::from_secs(60);

/// Failure detection of the cluster manager: how it pings the other nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FollowerCheckConfig {
    /// Time between two pings of a node (`cluster.fault_detection.follower_check.interval`).
    pub interval: Duration,
    /// Time one ping may take (`cluster.fault_detection.follower_check.timeout`).
    pub timeout: Duration,
    /// Failed pings in a row after which a node is dropped
    /// (`cluster.fault_detection.follower_check.retry_count`).
    pub retry_count: u32,
}

impl Default for FollowerCheckConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(1),
            timeout: Duration::from_secs(10),
            retry_count: 3,
        }
    }
}

/// Fully resolved Quorix node configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeConfig {
    /// Logical cluster name (`cluster.name`).
    pub cluster_name: String,
    /// Human-readable node name (`node.name`).
    pub node_name: String,
    /// Node roles (`node.roles`).
    pub node_roles: Vec<String>,
    /// Node attributes (`node.attr.<name>`).
    pub node_attributes: BTreeMap<String, String>,
    /// Effective HTTP bind host. Resolved from `http.host`, `http.bind_host`,
    /// `network.bind_host` and `network.host` (highest precedence first), whatever their order
    /// in the configuration file.
    pub network_host: String,
    /// HTTP listener port (`http.port`).
    pub http_port: u16,
    /// Maximum HTTP request body size (`http.max_content_length`).
    pub http_max_content_length: u64,
    /// Transport port (`transport.port`).
    pub transport_port: u16,
    /// Isolated control/Raft port (`transport.control_port`).
    pub transport_control_port: u16,
    /// One or more data directories for shard-level multi-disk striping (`path.data`).
    pub path_data: Vec<PathBuf>,
    /// Optional logs directory (`path.logs`).
    pub path_logs: Option<PathBuf>,
    /// Directories below which snapshot repositories of type `fs` may lie (`path.repo`).
    pub path_repo: Vec<PathBuf>,
    /// Patterns of `repositories.url.allowed_urls`.
    pub repo_allowed_urls: Vec<String>,
    /// Patterns of `reindex.remote.allowlist` (`host:port`, `*` matches any run of characters).
    pub reindex_remote_allowlist: Vec<String>,
    /// Patterns of `cluster.remote.allowlist` (`host:port`, `*` matches any run of characters).
    /// Closed (empty) by default for addresses configured dynamically through cluster settings.
    pub remote_cluster_allowlist: Vec<String>,
    /// Static remote clusters configured in the node configuration file or environment.
    pub remote_clusters: BTreeMap<String, quorix_cluster::RemoteClusterConfig>,
    /// Remote cluster credentials loaded solely from the node configuration file or environment.
    pub remote_cluster_credentials: BTreeMap<String, quorix_http::RemoteClusterCredentials>,
    /// Global `cluster.remote.connect` flag (default `true`).
    pub remote_cluster_connect: bool,
    /// Global `cluster.remote.connections_per_cluster`.
    pub remote_cluster_connections_per_cluster: Option<u32>,
    /// Global `cluster.remote.initial_connect_timeout`.
    pub remote_cluster_initial_connect_timeout: Option<String>,
    /// Settings of the outgoing clients: `quorix.outbound.ssl.certificate_authorities`,
    /// `reindex.ssl.*`, `cluster.remote.ssl.*`, `quorix.notifications.allowed_private_hosts` and
    /// `opensearch.notifications.core.http.host_deny_list`.
    pub outbound: OutboundSettings,
    /// Workload memory budget profile (`node.memory.profile`).
    pub memory_profile: MemoryProfile,
    /// Optional explicit memory ceiling override (`quorix.memory.limit`).
    pub memory_limit_bytes: Option<u64>,
    /// Explicit total size of all write buffers (`indices.memory.index_buffer_size`); `None`
    /// derives it from the memory ceiling.
    pub index_buffer_size: Option<IndexBufferSetting>,
    /// Optional thread pool overrides keyed by pool name (`search`, `write`, etc.).
    pub thread_pools: BTreeMap<String, ThreadPoolOverrides>,
    /// Graceful shutdown drain timeout (`shutdown.drain_timeout`).
    pub shutdown_drain_timeout: Duration,
    /// Wait after marking `/_quorix/ready` unready and before closing the HTTP listener
    /// (`shutdown.pre_drain_wait`).
    pub shutdown_pre_drain_wait: Duration,
    /// Maximum wait after join for initial shard copies to catch up before reporting ready
    /// (`quorix.readiness.catch_up_timeout`).
    pub readiness_catch_up_timeout: Duration,
    /// Optional OTLP/HTTP JSON trace collector endpoint (`observability.otlp_endpoint` or
    /// `--otlp-endpoint` / `QUORIX_OTLP_ENDPOINT`).
    pub otlp_endpoint: Option<String>,
    /// Initial Cluster Manager node names (`cluster.initial_cluster_manager_nodes`).
    pub initial_cluster_manager_nodes: Vec<String>,
    /// Seed host addresses (`discovery.seed_hosts`).
    pub discovery_seed_hosts: Vec<String>,
    /// `discovery.type` (`single-node` keeps the node alone even when seed hosts are set).
    pub discovery_type: Option<String>,
    /// Transport bind host (`transport.host`, `transport.bind_host`).
    pub transport_host: Option<String>,
    /// `network.host` / `network.bind_host` as written, the fallback of the transport bind host.
    pub network_bind_host: Option<String>,
    /// Address other nodes use to reach this node (`transport.publish_host`,
    /// `network.publish_host`).
    pub publish_host: Option<String>,
    /// Failure detection of the cluster manager (`cluster.fault_detection.follower_check.*`).
    pub follower_check: FollowerCheckConfig,
    /// Time an absent node keeps its copies before they are placed elsewhere
    /// (`index.unassigned.node_left.delayed_timeout`).
    pub node_left_delay: Duration,
    /// Optional transport mTLS PEM configuration (`transport.tls.*`).
    pub transport_tls: Option<TransportTlsConfig>,
    /// Optional HTTP listener TLS PEM configuration (`plugins.security.ssl.http.*` / `http.tls.*`).
    pub http_tls: Option<NodeHttpTlsConfig>,
    /// Whether the security plugin is enabled (`plugins.security.disabled: false`) and HTTP
    /// authentication/RBAC must be enforced. Defaults to `false` (disabled) for dev/tests.
    pub security_enabled: bool,
    /// `plugins.security.cache.ttl_minutes`: Basic authentication cache TTL in minutes (`0`
    /// disables caching). Defaults to `60`, matching OpenSearch Security 3.10.1.
    pub security_cache_ttl_minutes: u64,
    /// `plugins.security.compliance.salt`: salt of the hashes that replace masked values.
    pub masking_salt: Option<String>,
    /// `quorix.insecure.allow_remote`: explicit opt-in to listen on a non-loopback address while
    /// security is disabled.
    pub allow_insecure_remote: bool,
    /// Optional path to a shared node keystore file (`plugins.ml_commons.keystore_path`).
    pub ml_keystore_path: Option<PathBuf>,
    /// Node-local default for `plugins.ml_commons.trusted_connector_endpoints_regex`.
    pub ml_trusted_connector_endpoints_regex: Option<Vec<String>>,
    /// Node-local default for `plugins.ml_commons.trusted_connector_private_endpoints_regex`.
    pub ml_trusted_connector_private_endpoints_regex: Option<Vec<String>>,
    /// Node-local default for `plugins.ml_commons.connector.private_ip_enabled`.
    pub ml_connector_private_ip_enabled: Option<bool>,
    /// Node-local default for `plugins.ml_commons.connector.restricted_ip_patterns`.
    pub ml_connector_restricted_ip_patterns: Option<Vec<String>>,
    /// Node-local default for `plugins.ml_commons.max_json_size`.
    pub ml_max_json_size: Option<usize>,
    /// `plugins.security.ssl.http.enabled=false` / `http.tls.enabled=false` was set explicitly,
    /// which allows enforced security over plaintext HTTP.
    pub http_tls_opt_out: bool,
    /// Node-level default for `action.auto_create_index`.
    pub auto_create_index: Option<String>,
    /// Disk allocation watermarks.
    pub disk_watermarks: DiskWatermarks,
    /// Structured warnings for ignored JVM/legacy OpenSearch flags.
    pub warnings: Vec<ConfigWarning>,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            cluster_name: "quorix-cluster".to_owned(),
            node_name: "quorix-node-1".to_owned(),
            node_attributes: BTreeMap::new(),
            node_roles: vec![
                "cluster_manager".to_owned(),
                "data".to_owned(),
                "ingest".to_owned(),
                "remote_cluster_client".to_owned(),
            ],
            network_host: DEFAULT_NETWORK_HOST.to_owned(),
            http_port: DEFAULT_HTTP_PORT,
            http_max_content_length: DEFAULT_MAX_CONTENT_LENGTH,
            transport_port: DEFAULT_TRANSPORT_PORT,
            transport_control_port: DEFAULT_TRANSPORT_CONTROL_PORT,
            path_data: vec![PathBuf::from("./data")],
            path_logs: None,
            path_repo: Vec::new(),
            repo_allowed_urls: Vec::new(),
            reindex_remote_allowlist: Vec::new(),
            remote_cluster_allowlist: Vec::new(),
            remote_clusters: BTreeMap::new(),
            remote_cluster_credentials: BTreeMap::new(),
            remote_cluster_connect: true,
            remote_cluster_connections_per_cluster: None,
            remote_cluster_initial_connect_timeout: None,
            outbound: OutboundSettings::default(),
            memory_profile: MemoryProfile::Balanced,
            memory_limit_bytes: None,
            index_buffer_size: None,
            thread_pools: BTreeMap::new(),
            shutdown_drain_timeout: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT,
            shutdown_pre_drain_wait: DEFAULT_SHUTDOWN_PRE_DRAIN_WAIT,
            readiness_catch_up_timeout: DEFAULT_READINESS_CATCH_UP_TIMEOUT,
            otlp_endpoint: None,
            initial_cluster_manager_nodes: Vec::new(),
            discovery_seed_hosts: Vec::new(),
            discovery_type: None,
            transport_host: None,
            network_bind_host: None,
            publish_host: None,
            follower_check: FollowerCheckConfig::default(),
            node_left_delay: DEFAULT_NODE_LEFT_DELAY,
            transport_tls: None,
            http_tls: None,
            security_enabled: false,
            security_cache_ttl_minutes: 60,
            masking_salt: None,
            allow_insecure_remote: false,
            ml_keystore_path: None,
            ml_trusted_connector_endpoints_regex: None,
            ml_trusted_connector_private_endpoints_regex: None,
            ml_connector_private_ip_enabled: None,
            ml_connector_restricted_ip_patterns: None,
            ml_max_json_size: None,
            http_tls_opt_out: false,
            auto_create_index: None,
            disk_watermarks: DiskWatermarks::default(),
            warnings: Vec::new(),
        }
    }
}

impl NodeConfig {
    /// Returns `true` when `role` is present in `node.roles`.
    #[must_use]
    pub fn has_role(&self, role: &str) -> bool {
        self.node_roles.iter().any(|r| r == role)
    }

    /// Returns `true` for Cluster Manager (OpenRaft voter) nodes.
    #[must_use]
    pub fn is_cluster_manager(&self) -> bool {
        self.has_role("cluster_manager") || self.has_role("master")
    }

    /// Returns `true` for data nodes that hold shards and execute indexing/search.
    #[must_use]
    pub fn is_data(&self) -> bool {
        self.has_role("data")
    }

    /// Returns `true` for a lightweight `cluster_manager`-only tiebreaker node (0 data shards).
    #[must_use]
    pub fn is_tiebreaker(&self) -> bool {
        self.is_cluster_manager() && !self.is_data()
    }

    /// Returns `true` when the node joins or founds a cluster: seed hosts or initial cluster
    /// manager nodes are set and `discovery.type` is not `single-node`.
    #[must_use]
    pub fn is_clustered(&self) -> bool {
        self.discovery_type.as_deref() != Some("single-node")
            && (!self.discovery_seed_hosts.is_empty()
                || !self.initial_cluster_manager_nodes.is_empty())
    }

    /// Returns `true` when mTLS transport PEM files are configured.
    #[must_use]
    pub fn transport_tls_configured(&self) -> bool {
        self.transport_tls.is_some()
    }

    /// Builds a [`ThreadPoolRegistryConfig`] starting from CPU-core defaults and applying
    /// any configured `thread_pool.<name>.{size,queue_size}` overrides.
    #[must_use]
    pub fn build_thread_pool_config(&self, cores: usize) -> ThreadPoolRegistryConfig {
        let mut cfg = ThreadPoolRegistryConfig::default_for_cores(cores);
        if let Some(ov) = self.thread_pools.get("search") {
            cfg.search = ov.apply_to(cfg.search);
        }
        if let Some(ov) = self.thread_pools.get("write") {
            cfg.write = ov.apply_to(cfg.write);
        }
        if let Some(ov) = self.thread_pools.get("merge") {
            cfg.merge = ov.apply_to(cfg.merge);
        }
        if let Some(ov) = self.thread_pools.get("get") {
            cfg.get = ov.apply_to(cfg.get);
        }
        if let Some(ov) = self.thread_pools.get("auth") {
            cfg.auth = ov.apply_to(cfg.auth);
        }
        if let Some(ov) = self.thread_pools.get("wasm") {
            cfg.wasm = ov.apply_to(cfg.wasm);
        }
        cfg
    }

    /// Loads configuration from optional YAML file and `-E key=value` overrides.
    pub fn load(args: &CliArgs) -> QuorixResult<Self> {
        let mut map: BTreeMap<String, YamlValue> = BTreeMap::new();
        if let Some(path) = &args.config_path {
            let content = std::fs::read_to_string(path).map_err(|err| QuorixError::Io {
                reason: format!("failed to read config file '{}': {err}", path.display()),
                caused_by: None,
            })?;
            map = parse_yaml_flat(&content).map_err(|err| QuorixError::IllegalArgument {
                reason: format!("failed to parse config file '{}': {err}", path.display()),
            })?;
        }
        let mut env_map: BTreeMap<String, YamlValue> = BTreeMap::new();
        for (key, value) in env_settings(std::env::vars()) {
            let parsed = parse_scalar_or_flow(&value);
            // An unrelated environment variable must not abort start-up: skip values that do
            // not parse as the setting they happen to be named after. File and `-E` stay strict.
            let mut probe = Self::default();
            if let Err(err) = apply_setting(&mut probe, &key, parsed.clone()) {
                eprintln!("ignoring environment setting [{key}]: {err}");
                continue;
            }
            env_map.insert(key, parsed);
        }
        Self::from_layers(map, env_map, &args.overrides)
    }

    /// Parses configuration directly from a YAML string plus `-E key=value` overrides.
    pub fn from_yaml_str(yaml: &str, overrides: &[(String, String)]) -> QuorixResult<Self> {
        let map = parse_yaml_flat(yaml).map_err(|err| QuorixError::IllegalArgument {
            reason: format!("failed to parse YAML config: {err}"),
        })?;
        Self::from_flat_map_and_overrides(map, overrides)
    }

    /// Resolves a [`NodeConfig`] from a flattened dotted-key map and CLI overrides.
    fn from_flat_map_and_overrides(
        map: BTreeMap<String, YamlValue>,
        overrides: &[(String, String)],
    ) -> QuorixResult<Self> {
        Self::from_layers(map, BTreeMap::new(), overrides)
    }

    /// Resolves a [`NodeConfig`] from the file, environment and `-E` layers (lowest first).
    /// The HTTP bind host is resolved per layer: the highest layer that sets any host alias
    /// wins, whatever alias it used.
    fn from_layers(
        file: BTreeMap<String, YamlValue>,
        env: BTreeMap<String, YamlValue>,
        overrides: &[(String, String)],
    ) -> QuorixResult<Self> {
        let mut cli: BTreeMap<String, YamlValue> = BTreeMap::new();
        for (k, v) in overrides {
            cli.insert(k.trim().to_owned(), parse_scalar_or_flow(v));
        }
        let host = [&cli, &env, &file].into_iter().find_map(resolve_http_host);
        let mut map = file;
        map.extend(env);
        map.extend(cli);
        let mut cfg = Self::default();
        for (key, value) in map {
            apply_setting(&mut cfg, &key, value)?;
        }
        if let Some(host) = host {
            cfg.network_host = host;
        }
        if cfg.path_data.is_empty() {
            cfg.path_data.push(PathBuf::from("./data"));
        }
        // A missing or broken authority file stops the start, not the first delivery.
        for tls in [
            &cfg.outbound.tls,
            &cfg.outbound.reindex_tls,
            &cfg.outbound.remote_cluster_tls,
        ] {
            if !tls.certificate_authorities.is_empty() {
                OutboundTls::new(tls)?;
            }
        }
        // Apply global remote cluster settings and drop aliases without an endpoint.
        let global_connect = cfg.remote_cluster_connect;
        let global_max_conns = cfg.remote_cluster_connections_per_cluster;
        let global_timeout = cfg.remote_cluster_initial_connect_timeout.clone();
        cfg.remote_clusters.retain(|_, remote| {
            remote.connect = global_connect;
            if global_max_conns.is_some() {
                remote.max_connections_per_cluster = global_max_conns;
            }
            if global_timeout.is_some() {
                remote.initial_connect_timeout.clone_from(&global_timeout);
            }
            !remote.seeds.is_empty()
                || (remote.mode.eq_ignore_ascii_case("proxy") && remote.proxy_address.is_some())
        });
        if cfg.otlp_endpoint.is_none()
            && let Ok(env_url) = std::env::var("QUORIX_OTLP_ENDPOINT")
        {
            let trimmed = env_url.trim();
            if !trimmed.is_empty() {
                cfg.otlp_endpoint = Some(trimmed.to_owned());
            }
        }
        Ok(cfg)
    }
}

/// Parses CLI arguments from an iterator (typically `std::env::args().skip(1)`).
pub fn parse_cli_args<I, S>(args: I) -> QuorixResult<CliAction>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut parsed = CliArgs::default();
    let mut iter = args.into_iter().map(|s| s.as_ref().to_owned());
    let mut first = true;
    let mut check_config = false;
    let mut json_output = false;
    while let Some(arg) = iter.next() {
        if first && arg == "keystore" {
            return parse_keystore_args(iter).map(CliAction::Keystore);
        }
        if first && arg == "health" {
            return parse_health_args(iter).map(CliAction::Health);
        }
        if first && arg == "migrate" {
            return parse_migrate_args(iter).map(CliAction::Migrate);
        }
        first = false;
        match arg.as_str() {
            "-h" | "--help" => return Ok(CliAction::Help),
            "-V" | "--version" => return Ok(CliAction::Version),
            "--check-config" => check_config = true,
            "--json" => json_output = true,
            "-c" | "--config" => {
                let path = iter.next().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("flag [{arg}] requires a config file path"),
                })?;
                parsed.config_path = Some(PathBuf::from(path));
            }
            "-E" => {
                let kv = iter.next().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "flag [-E] requires a key=value argument".to_owned(),
                })?;
                parsed.overrides.push(split_kv(&kv)?);
            }
            "--otlp-endpoint" => {
                let url = iter.next().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "flag [--otlp-endpoint] requires a collector URL".to_owned(),
                })?;
                if url.trim().is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "flag [--otlp-endpoint] requires a non-empty URL".to_owned(),
                    });
                }
                parsed
                    .overrides
                    .push(("observability.otlp_endpoint".to_owned(), url));
            }
            other if other.starts_with("--otlp-endpoint=") => {
                let url = other.trim_start_matches("--otlp-endpoint=");
                if url.trim().is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "flag [--otlp-endpoint=] requires a non-empty URL".to_owned(),
                    });
                }
                parsed
                    .overrides
                    .push(("observability.otlp_endpoint".to_owned(), url.to_owned()));
            }
            other if other.starts_with("--config=") => {
                let path = other.trim_start_matches("--config=");
                if path.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "flag [--config=] requires a non-empty path".to_owned(),
                    });
                }
                parsed.config_path = Some(PathBuf::from(path));
            }
            other if other.starts_with("-E") && other.len() > 2 => {
                parsed.overrides.push(split_kv(&other[2..])?);
            }
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown CLI argument [{other}]; run with --help for usage"),
                });
            }
        }
    }
    if check_config {
        return Ok(CliAction::CheckConfig(CheckConfigArgs {
            config_path: parsed.config_path,
            overrides: parsed.overrides,
            json: json_output,
        }));
    }
    if json_output {
        return Err(QuorixError::IllegalArgument {
            reason: "flag [--json] is only valid with --check-config".to_owned(),
        });
    }
    Ok(CliAction::Run(parsed))
}

/// Settings whose bind host applies to the HTTP listener, highest precedence first.
const HTTP_HOST_KEYS: [&str; 4] = [
    "http.host",
    "http.bind_host",
    "network.bind_host",
    "network.host",
];

/// Picks the effective HTTP bind host from the flattened settings map.
fn resolve_http_host(map: &BTreeMap<String, YamlValue>) -> Option<String> {
    HTTP_HOST_KEYS
        .iter()
        .find_map(|key| map.get(*key).and_then(YamlValue::as_str))
        .map(|s| s.trim().to_owned())
}

/// Returns `true` for environment variable names that are dotted lower-case settings
/// (`^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$`), the convention of the official OpenSearch image.
fn is_env_setting_name(name: &str) -> bool {
    let mut parts = name.split('.');
    let Some(first) = parts.next() else {
        return false;
    };
    let word = |p: &str| {
        !p.is_empty()
            && p.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    };
    let first_ok = first.as_bytes().first().is_some_and(u8::is_ascii_lowercase) && word(first);
    let mut rest = 0usize;
    for part in parts {
        if !word(part) {
            return false;
        }
        rest += 1;
    }
    first_ok && rest > 0
}

/// Selects the settings carried by environment variables, sorted by name. Variables that do not
/// look like a dotted lower-case setting name are ignored.
fn env_settings<I>(vars: I) -> Vec<(String, String)>
where
    I: IntoIterator<Item = (String, String)>,
{
    let mut out: Vec<(String, String)> = vars
        .into_iter()
        .filter(|(name, _)| is_env_setting_name(name))
        .collect();
    out.sort();
    out
}

fn split_kv(raw: &str) -> QuorixResult<(String, String)> {
    let Some((k, v)) = raw.split_once('=') else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("override [{raw}] must have the form key=value"),
        });
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("override [{raw}] has an empty key"),
        });
    }
    Ok((key.to_owned(), v.trim().to_owned()))
}

/// Returns the formatted CLI help text.
#[must_use]
pub fn help_text() -> &'static str {
    "Quorix — Zero-JVM Rust search engine (OpenSearch 3.10.1 / Lucene 10.6.0 compatible)\n\
     \n\
     USAGE:\n\
       quorix [OPTIONS]\n\
       quorix keystore <SUBCOMMAND> [OPTIONS]\n\
       quorix migrate <preflight|clone-meta|reindex|snapshot-import|shadow-diff|verify> [OPTIONS]\n\
       quorix health [--url <URL>] [--insecure]\n\
     \n\
     OPTIONS:\n\
       -c, --config <PATH>        Path to quorix.yml or opensearch.yml\n\
       -E <key=value>             Override a configuration setting (repeatable)\n\
       --check-config             Print OpenSearch config migration diagnostics and exit\n\
       --json                     Emit structured JSON (with --check-config)\n\
       --otlp-endpoint <URL>      OTLP/HTTP trace exporter URL (env: QUORIX_OTLP_ENDPOINT)\n\
       -V, --version              Print version information and exit\n\
       -h, --help                 Print this help message and exit\n\
     \n\
     HEALTH CHECK:\n\
       quorix health              Exit 0 when the node at --url (default http://127.0.0.1:9200)\n\
                                  answers 200 or 401, exit 1 otherwise; --insecure skips TLS verification\n\
     \n\
     NETWORK SETTINGS:\n\
       network.host               HTTP bind address, default 127.0.0.1 (loopback)\n\
       http.host, http.bind_host, network.bind_host\n\
                                  override network.host for the HTTP listener (in that order)\n\
       Accepted values: an IP address, _local_ (loopback), 0 or 0.0.0.0 (all IPv4 interfaces),\n\
       :: (all interfaces), or a host name. _site_, _global_ and _[interface]_ are not supported.\n\
     \n\
     ENVIRONMENT:\n\
       Variables named like a dotted lower-case setting (node.name, discovery.seed_hosts,\n\
       path.data, ...) are read as settings. Precedence: config file < environment < -E.\n"
}

// ---------------------------------------------------------------------------------------------
// Zero-dependency YAML subset parser
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum YamlValue {
    Str(String),
    List(Vec<String>),
}

impl YamlValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::List(items) => items.first().map(String::as_str),
        }
    }

    fn into_list(self) -> Vec<String> {
        match self {
            Self::List(items) => items,
            Self::Str(s) => s
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(str::to_owned)
                .collect(),
        }
    }
}

/// Parses a YAML subset into a flattened dotted-key map.
///
/// Supports:
/// - comments (`# ...`) outside quotes
/// - blank lines
/// - flat dotted keys (`cluster.name: my-cluster`)
/// - nested indented mappings (`cluster:\n  name: my-cluster`)
/// - block lists (`path.data:\n  - /disk0\n  - /disk1`)
/// - inline flow lists (`node.roles: [cluster_manager, data, ingest]`)
/// - single- and double-quoted strings, booleans, integers, and floats
fn parse_yaml_flat(input: &str) -> Result<BTreeMap<String, YamlValue>, String> {
    let mut out: BTreeMap<String, YamlValue> = BTreeMap::new();
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut active_list_key: Option<(usize, String)> = None;

    for (line_idx, raw_line) in input.lines().enumerate() {
        let line_no = line_idx + 1;
        let stripped = strip_yaml_comment(raw_line);
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = stripped.bytes().take_while(|b| *b == b' ').count();

        // Block list item (`- value`).
        if let Some(rest) = trimmed.strip_prefix('-')
            && (rest.is_empty() || rest.starts_with(' '))
        {
            let Some((list_indent, ref list_key)) = active_list_key else {
                return Err(format!(
                    "line {line_no}: unexpected list item without parent key"
                ));
            };
            if indent < list_indent {
                return Err(format!("line {line_no}: invalid list item indentation"));
            }
            let item = unquote_scalar(rest.trim());
            match out.get_mut(list_key) {
                Some(YamlValue::List(items)) => items.push(item),
                _ => {
                    out.insert(list_key.clone(), YamlValue::List(vec![item]));
                }
            }
            continue;
        }

        active_list_key = None;

        // Pop nested mapping frames deeper or equal to the current indent.
        while let Some((frame_indent, _)) = stack.last() {
            if *frame_indent >= indent {
                stack.pop();
            } else {
                break;
            }
        }

        let Some((raw_key, raw_val)) = split_yaml_kv(trimmed) else {
            return Err(format!(
                "line {line_no}: expected 'key: value' mapping entry"
            ));
        };
        let key_part = unquote_scalar(raw_key.trim());
        if key_part.is_empty() {
            return Err(format!("line {line_no}: empty mapping key"));
        }

        let full_key = if stack.is_empty() {
            key_part.clone()
        } else {
            let mut joined = String::new();
            for (_, seg) in &stack {
                joined.push_str(seg);
                joined.push('.');
            }
            joined.push_str(&key_part);
            joined
        };

        let val_trimmed = raw_val.trim();
        if val_trimmed.is_empty() {
            // Could be followed by a nested mapping or a block list.
            stack.push((indent, key_part));
            active_list_key = Some((indent, full_key));
        } else {
            out.insert(full_key, parse_scalar_or_flow(val_trimmed));
        }
    }

    Ok(out)
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_backslash = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single && !prev_backslash => in_double = !in_double,
            '#' if !in_single && !in_double => {
                return &line[..idx];
            }
            _ => {}
        }
        prev_backslash = in_double && ch == '\\' && !prev_backslash;
    }
    line
}

fn split_yaml_kv(line: &str) -> Option<(&str, &str)> {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            ':' if !in_single && !in_double => {
                let rest = &line[idx + 1..];
                if rest.is_empty() || rest.starts_with(' ') || rest.starts_with('\t') {
                    return Some((&line[..idx], rest));
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_scalar_or_flow(raw: &str) -> YamlValue {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let mut items = Vec::new();
        let mut cur = String::new();
        let mut in_single = false;
        let mut in_double = false;
        for ch in inner.chars() {
            match ch {
                '\'' if !in_double => {
                    in_single = !in_single;
                    cur.push(ch);
                }
                '"' if !in_single => {
                    in_double = !in_double;
                    cur.push(ch);
                }
                ',' if !in_single && !in_double => {
                    let s = unquote_scalar(cur.trim());
                    if !s.is_empty() {
                        items.push(s);
                    }
                    cur.clear();
                }
                _ => cur.push(ch),
            }
        }
        let s = unquote_scalar(cur.trim());
        if !s.is_empty() {
            items.push(s);
        }
        return YamlValue::List(items);
    }
    YamlValue::Str(unquote_scalar(trimmed))
}

fn unquote_scalar(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        return trimmed[1..trimmed.len() - 1].to_owned();
    }
    trimmed.to_owned()
}

// ---------------------------------------------------------------------------------------------
// OpenSearch <-> Quorix setting mapping & JVM-only flag warnings
// ---------------------------------------------------------------------------------------------

fn apply_setting(cfg: &mut NodeConfig, key: &str, value: YamlValue) -> QuorixResult<()> {
    // Handle thread_pool.<pool>.{size,queue_size}
    if let Some(rest) = key.strip_prefix("thread_pool.") {
        let mut parts = rest.splitn(2, '.');
        if let (Some(pool), Some(field)) = (parts.next(), parts.next()) {
            let val_str = value.as_str().unwrap_or_default();
            let entry = cfg.thread_pools.entry(pool.to_owned()).or_default();
            match field {
                "size" => {
                    entry.size = Some(parse_usize(key, val_str)?);
                }
                "queue_size" => {
                    entry.queue_size = Some(parse_usize(key, val_str)?);
                }
                _ => {}
            }
            return Ok(());
        }
    }

    if key == "quorix.insecure.allow_remote" {
        let raw = value.as_str().unwrap_or_default().trim();
        cfg.allow_insecure_remote = match raw {
            "true" | "TRUE" | "1" => true,
            "false" | "FALSE" | "0" | "" => false,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("invalid boolean [{other}] for setting [{key}]"),
                });
            }
        };
        return Ok(());
    }

    if key == "plugins.security.compliance.salt" {
        cfg.masking_salt = value
            .as_str()
            .filter(|salt| !salt.is_empty())
            .map(str::to_owned);
        return Ok(());
    }

    if key == "plugins.security.cache.ttl_minutes" {
        let raw = value.as_str().unwrap_or_default().trim();
        let minutes = raw
            .parse::<u64>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("invalid integer [{raw}] for setting [{key}]"),
            })?;
        cfg.security_cache_ttl_minutes = minutes;
        return Ok(());
    }

    // Parse `plugins.security.disabled` into the effective security enforcement mode.
    if key == "plugins.security.disabled" {
        let raw = value.as_str().unwrap_or_default().trim();
        let disabled = match raw {
            "" | "true" | "TRUE" | "1" => true,
            "false" | "FALSE" | "0" => false,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("invalid boolean [{other}] for setting [{key}]"),
                });
            }
        };
        cfg.security_enabled = !disabled;
        return Ok(());
    }

    // HTTP listener TLS certificate configuration (`http.tls.*`).
    if let Some(rest) = key.strip_prefix("http.tls.") {
        let val = value.as_str().unwrap_or_default().trim().to_owned();
        let tls = cfg.http_tls.get_or_insert_with(|| NodeHttpTlsConfig {
            cert_file: PathBuf::from("/etc/quorix/tls/tls.crt"),
            key_file: PathBuf::from("/etc/quorix/tls/tls.key"),
            ca_file: None,
            client_auth: false,
        });
        match rest {
            "cert" | "certificate" | "cert_file" => tls.cert_file = PathBuf::from(val),
            "key" | "key_file" => tls.key_file = PathBuf::from(val),
            "ca" | "ca_file" | "trusted_ca" => {
                tls.ca_file = if val.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(val))
                };
            }
            "client_auth" => {
                tls.client_auth =
                    val.parse::<bool>()
                        .map_err(|_| QuorixError::IllegalArgument {
                            reason: format!("invalid boolean [{val}] for setting [{key}]"),
                        })?;
            }
            "enabled" => {
                let enabled = val
                    .parse::<bool>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid boolean [{val}] for setting [{key}]"),
                    })?;
                if !enabled {
                    cfg.http_tls = None;
                    cfg.http_tls_opt_out = true;
                }
            }
            _ => {}
        }
        return Ok(());
    }

    // OpenSearch-style HTTP TLS settings (`plugins.security.ssl.http.*`).
    if let Some(rest) = key.strip_prefix("plugins.security.ssl.http.") {
        let val = value.as_str().unwrap_or_default().trim().to_owned();
        match rest {
            "enabled" => {
                let enabled = val
                    .parse::<bool>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid boolean [{val}] for setting [{key}]"),
                    })?;
                if enabled {
                    cfg.http_tls.get_or_insert_with(|| NodeHttpTlsConfig {
                        cert_file: PathBuf::from("/etc/quorix/tls/tls.crt"),
                        key_file: PathBuf::from("/etc/quorix/tls/tls.key"),
                        ca_file: None,
                        client_auth: false,
                    });
                } else {
                    cfg.http_tls = None;
                    cfg.http_tls_opt_out = true;
                }
            }
            "pemcert_filepath" | "cert" | "certificate" | "cert_file" => {
                let tls = cfg.http_tls.get_or_insert_with(|| NodeHttpTlsConfig {
                    cert_file: PathBuf::from("/etc/quorix/tls/tls.crt"),
                    key_file: PathBuf::from("/etc/quorix/tls/tls.key"),
                    ca_file: None,
                    client_auth: false,
                });
                if !val.is_empty() {
                    tls.cert_file = PathBuf::from(val);
                }
            }
            "pemkey_filepath" | "key" | "key_file" => {
                let tls = cfg.http_tls.get_or_insert_with(|| NodeHttpTlsConfig {
                    cert_file: PathBuf::from("/etc/quorix/tls/tls.crt"),
                    key_file: PathBuf::from("/etc/quorix/tls/tls.key"),
                    ca_file: None,
                    client_auth: false,
                });
                if !val.is_empty() {
                    tls.key_file = PathBuf::from(val);
                }
            }
            "pemtrustedcas_filepath" | "trustedcas_filepath" | "ca" | "ca_file" => {
                let tls = cfg.http_tls.get_or_insert_with(|| NodeHttpTlsConfig {
                    cert_file: PathBuf::from("/etc/quorix/tls/tls.crt"),
                    key_file: PathBuf::from("/etc/quorix/tls/tls.key"),
                    ca_file: None,
                    client_auth: false,
                });
                tls.ca_file = if val.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(val))
                };
            }
            "clientauth_mode" => {
                let tls = cfg.http_tls.get_or_insert_with(|| NodeHttpTlsConfig {
                    cert_file: PathBuf::from("/etc/quorix/tls/tls.crt"),
                    key_file: PathBuf::from("/etc/quorix/tls/tls.key"),
                    ca_file: None,
                    client_auth: false,
                });
                tls.client_auth = match val.to_ascii_lowercase().as_str() {
                    "none" | "optional" => val.eq_ignore_ascii_case("optional"),
                    "require" | "required" => true,
                    _ => false,
                };
            }
            _ => {}
        }
        return Ok(());
    }

    // Safely ignore JVM-only / legacy OpenSearch settings with structured warnings.
    if key == "bootstrap.memory_lock"
        || key == "bootstrap.system_call_filter"
        || key.starts_with("jvm.")
        || (key.starts_with("indices.memory.") && key != "indices.memory.index_buffer_size")
        || key.starts_with("indices.breaker.")
        || key.starts_with("logger.")
    {
        cfg.warnings.push(ConfigWarning {
            key: key.to_owned(),
            reason: "ignored JVM-only or legacy OpenSearch setting (Quorix is zero-JVM)".to_owned(),
        });
        return Ok(());
    }

    if let Some(rest) = key.strip_prefix("transport.tls.") {
        let val = value.as_str().unwrap_or_default().trim().to_owned();
        let tls = cfg.transport_tls.get_or_insert_with(|| TransportTlsConfig {
            cert_file: PathBuf::from("/etc/quorix/tls/tls.crt"),
            key_file: PathBuf::from("/etc/quorix/tls/tls.key"),
            ca_file: Some(PathBuf::from("/etc/quorix/tls/ca.crt")),
            server_name: "localhost".to_owned(),
            nodes_dn: Vec::new(),
            client_auth: true,
        });
        match rest {
            "cert" | "certificate" | "cert_file" => tls.cert_file = PathBuf::from(val),
            "key" | "key_file" => tls.key_file = PathBuf::from(val),
            "ca" | "ca_file" | "truststore" => {
                tls.ca_file = if val.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(val))
                };
            }
            "server_name" => tls.server_name = val,
            "nodes_dn" => {
                tls.nodes_dn = value
                    .into_list()
                    .into_iter()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "client_auth" => {
                tls.client_auth =
                    val.parse::<bool>()
                        .map_err(|_| QuorixError::IllegalArgument {
                            reason: format!("invalid boolean [{val}] for setting [{key}]"),
                        })?;
            }
            "enabled" => {
                let enabled = val
                    .parse::<bool>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid boolean [{val}] for setting [{key}]"),
                    })?;
                if !enabled {
                    cfg.transport_tls = None;
                }
            }
            _ => {}
        }
        return Ok(());
    }

    match key {
        "cluster.name" => {
            if let Some(s) = value.as_str() {
                cfg.cluster_name = s.to_owned();
            }
        }
        "node.name" => {
            if let Some(s) = value.as_str() {
                cfg.node_name = s.to_owned();
            }
        }
        "node.roles" => {
            cfg.node_roles = value.into_list();
        }
        // Resolved by `resolve_http_host` once the whole map is known, so the result does not
        // depend on the order of the keys.
        "network.host" | "network.bind_host" | "http.host" | "http.bind_host" => {
            if matches!(key, "network.host" | "network.bind_host") {
                cfg.network_bind_host = value
                    .as_str()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty());
            }
        }
        "http.port" => {
            let s = value.as_str().unwrap_or_default();
            cfg.http_port = parse_u16(key, s)?;
        }
        "http.max_content_length" => {
            let s = value.as_str().unwrap_or_default();
            cfg.http_max_content_length = parse_byte_size(key, s)?;
        }
        "transport.port" | "network.transport_port" => {
            let s = value.as_str().unwrap_or_default();
            cfg.transport_port = parse_u16(key, s)?;
        }
        "transport.control_port" | "network.control_port" => {
            let s = value.as_str().unwrap_or_default();
            cfg.transport_control_port = parse_u16(key, s)?;
        }
        "action.auto_create_index" => {
            let s = value.as_str().unwrap_or_default().trim();
            quorix_http::cluster_settings::parse_auto_create_value(s)?;
            cfg.auto_create_index = Some(s.to_owned());
        }
        "discovery.type" => {
            cfg.discovery_type = value
                .as_str()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty());
        }
        "transport.host" | "transport.bind_host" => {
            cfg.transport_host = value
                .as_str()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
        }
        "network.publish_host" | "transport.publish_host" => {
            let host = value
                .as_str()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
            // The transport key wins over the network key, whatever their order.
            if key == "transport.publish_host" || cfg.publish_host.is_none() {
                cfg.publish_host = host;
            }
        }
        "cluster.fault_detection.follower_check.interval" => {
            let s = value.as_str().unwrap_or_default();
            cfg.follower_check.interval = parse_duration(key, s)?;
        }
        "cluster.fault_detection.follower_check.timeout" => {
            let s = value.as_str().unwrap_or_default();
            cfg.follower_check.timeout = parse_duration(key, s)?;
        }
        "cluster.fault_detection.follower_check.retry_count" => {
            let s = value.as_str().unwrap_or_default();
            cfg.follower_check.retry_count =
                u32::try_from(parse_usize(key, s)?).map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("invalid retry count [{s}] for setting [{key}]"),
                })?;
        }
        "index.unassigned.node_left.delayed_timeout" => {
            let s = value.as_str().unwrap_or_default();
            cfg.node_left_delay = parse_duration(key, s)?;
        }
        "cluster.initial_cluster_manager_nodes" => {
            cfg.initial_cluster_manager_nodes = value
                .into_list()
                .into_iter()
                .filter(|s| !s.trim().is_empty())
                .collect();
        }
        "discovery.seed_hosts" | "cluster.seed_hosts" => {
            cfg.discovery_seed_hosts = value
                .into_list()
                .into_iter()
                .filter(|s| !s.trim().is_empty())
                .collect();
        }
        "path.data" => {
            let paths: Vec<PathBuf> = value
                .into_list()
                .into_iter()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect();
            if !paths.is_empty() {
                cfg.path_data = paths;
            }
        }
        "path.logs" => {
            cfg.path_logs = value.as_str().filter(|s| !s.is_empty()).map(PathBuf::from);
        }
        "path.repo" => {
            cfg.path_repo = value
                .into_list()
                .into_iter()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect();
        }
        "quorix.outbound.ssl.certificate_authorities" => {
            cfg.outbound.tls.certificate_authorities =
                value.into_list().into_iter().map(PathBuf::from).collect();
        }
        "reindex.ssl.certificate_authorities" => {
            cfg.outbound.reindex_tls.certificate_authorities =
                value.into_list().into_iter().map(PathBuf::from).collect();
            // Like OpenSearch: listed authorities replace the default trust.
            cfg.outbound.reindex_tls.replace_system_roots = true;
        }
        "reindex.ssl.verification_mode" => {
            cfg.outbound.reindex_tls.verification_mode =
                value.as_str().unwrap_or_default().parse()?;
        }
        "quorix.notifications.allowed_private_hosts" => {
            cfg.outbound.notifications_allowed_private_hosts = value.into_list();
        }
        "opensearch.notifications.core.http.host_deny_list" => {
            cfg.outbound.notifications_host_deny_list = value.into_list();
        }
        "repositories.url.allowed_urls" => {
            cfg.repo_allowed_urls = value
                .into_list()
                .into_iter()
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
        }
        "reindex.remote.allowlist" => {
            let patterns: Vec<String> = value
                .into_list()
                .into_iter()
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
            if patterns.iter().any(|p| p.chars().all(|c| c == '*')) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Refusing to start because allowlist [{}] accepts all addresses. This would allow users to reindex-from-remote any URL they like effectively having OpenSearch make HTTP GETs for them.",
                        patterns.join(", ")
                    ),
                });
            }
            cfg.reindex_remote_allowlist = patterns;
        }
        "cluster.remote.allowlist" => {
            let patterns: Vec<String> = value
                .into_list()
                .into_iter()
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
            if patterns.iter().any(|p| p.chars().all(|c| c == '*')) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Refusing to start because cluster.remote.allowlist [{}] accepts all addresses.",
                        patterns.join(", ")
                    ),
                });
            }
            cfg.remote_cluster_allowlist = patterns;
        }
        "cluster.remote.ssl.certificate_authorities" => {
            cfg.outbound.remote_cluster_tls.certificate_authorities =
                value.into_list().into_iter().map(PathBuf::from).collect();
            cfg.outbound.remote_cluster_tls.replace_system_roots = true;
        }
        "cluster.remote.ssl.verification_mode" => {
            cfg.outbound.remote_cluster_tls.verification_mode =
                value.as_str().unwrap_or_default().parse()?;
        }
        "cluster.remote.connect" => {
            let s = value.as_str().unwrap_or_default();
            cfg.remote_cluster_connect = parse_bool(key, s)?;
        }
        "cluster.remote.connections_per_cluster" => {
            let s = value.as_str().unwrap_or_default();
            let n =
                u32::try_from(parse_usize(key, s)?).map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("invalid connection count [{s}] for setting [{key}]"),
                })?;
            if n == 0 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("[{key}] must be >= 1"),
                });
            }
            cfg.remote_cluster_connections_per_cluster = Some(n);
        }
        "cluster.remote.initial_connect_timeout" => {
            let s = value.as_str().unwrap_or_default();
            let _ = parse_duration(key, s)?;
            cfg.remote_cluster_initial_connect_timeout = Some(s.trim().to_owned());
        }
        "plugins.ml_commons.keystore_path" => {
            cfg.ml_keystore_path = value
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
        }
        "plugins.ml_commons.trusted_connector_endpoints_regex" => {
            let pats: Vec<String> = value
                .into_list()
                .into_iter()
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
            cfg.ml_trusted_connector_endpoints_regex = Some(pats);
        }
        "plugins.ml_commons.trusted_connector_private_endpoints_regex" => {
            let pats: Vec<String> = value
                .into_list()
                .into_iter()
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
            cfg.ml_trusted_connector_private_endpoints_regex = Some(pats);
        }
        "plugins.ml_commons.connector.private_ip_enabled" => {
            let s = value.as_str().unwrap_or_default();
            cfg.ml_connector_private_ip_enabled = Some(parse_bool(key, s)?);
        }
        "plugins.ml_commons.connector.restricted_ip_patterns" => {
            let pats: Vec<String> = value
                .into_list()
                .into_iter()
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
            cfg.ml_connector_restricted_ip_patterns = Some(pats);
        }
        "plugins.ml_commons.max_json_size" => {
            let s = value.as_str().unwrap_or_default();
            let n = parse_usize(key, s)?;
            if n == 0 || n > quorix_http::ml_runtime::MAX_ML_RESPONSE_BYTES_LIMIT {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "setting [{key}] must be between 1 and {}",
                        quorix_http::ml_runtime::MAX_ML_RESPONSE_BYTES_LIMIT
                    ),
                });
            }
            cfg.ml_max_json_size = Some(n);
        }
        other if other.starts_with("cluster.remote.") => {
            let rest = &other["cluster.remote.".len()..];
            if let Some((alias, field)) = rest.split_once('.')
                && alias != "node"
                && alias != "ssl"
            {
                if alias.trim().is_empty() || alias.contains([':', ',', '*']) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "invalid remote cluster alias [{alias}] in setting [{key}]"
                        ),
                    });
                }
                match field {
                    "username" => {
                        let creds = cfg
                            .remote_cluster_credentials
                            .entry(alias.to_owned())
                            .or_default();
                        creds.username =
                            value.as_str().map(str::to_owned).filter(|s| !s.is_empty());
                    }
                    "password" => {
                        let creds = cfg
                            .remote_cluster_credentials
                            .entry(alias.to_owned())
                            .or_default();
                        creds.password = value.as_str().map(str::to_owned);
                    }
                    "seeds" => {
                        let seeds: Vec<String> = value
                            .into_list()
                            .into_iter()
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                            .collect();
                        for seed in &seeds {
                            quorix_http::remote_clusters::parse_seed_endpoint(seed)?;
                        }
                        let entry =
                            cfg.remote_clusters
                                .entry(alias.to_owned())
                                .or_insert_with(|| {
                                    quorix_cluster::RemoteClusterConfig::new(alias, Vec::new())
                                });
                        entry.seeds = seeds;
                    }
                    "mode" => {
                        let s = value.as_str().unwrap_or_default();
                        quorix_http::remote_clusters::validate_cluster_setting(key, s)?;
                        let entry =
                            cfg.remote_clusters
                                .entry(alias.to_owned())
                                .or_insert_with(|| {
                                    quorix_cluster::RemoteClusterConfig::new(alias, Vec::new())
                                });
                        entry.mode = s.to_owned();
                    }
                    "proxy_address" => {
                        let s = value.as_str().unwrap_or_default().trim();
                        if !s.is_empty() {
                            quorix_http::remote_clusters::parse_seed_endpoint(s)?;
                        }
                        let entry =
                            cfg.remote_clusters
                                .entry(alias.to_owned())
                                .or_insert_with(|| {
                                    quorix_cluster::RemoteClusterConfig::new(alias, Vec::new())
                                });
                        entry.proxy_address = (!s.is_empty()).then(|| s.to_owned());
                    }
                    "skip_unavailable" => {
                        let s = value.as_str().unwrap_or_default();
                        let skip = parse_bool(key, s)?;
                        let entry =
                            cfg.remote_clusters
                                .entry(alias.to_owned())
                                .or_insert_with(|| {
                                    quorix_cluster::RemoteClusterConfig::new(alias, Vec::new())
                                });
                        entry.skip_unavailable = skip;
                    }
                    "cluster_name" => {
                        let s = value.as_str().unwrap_or_default().trim();
                        let entry =
                            cfg.remote_clusters
                                .entry(alias.to_owned())
                                .or_insert_with(|| {
                                    quorix_cluster::RemoteClusterConfig::new(alias, Vec::new())
                                });
                        entry.cluster_name = (!s.is_empty()).then(|| s.to_owned());
                    }
                    "server_name" => {
                        let s = value.as_str().unwrap_or_default().trim();
                        let entry =
                            cfg.remote_clusters
                                .entry(alias.to_owned())
                                .or_insert_with(|| {
                                    quorix_cluster::RemoteClusterConfig::new(alias, Vec::new())
                                });
                        entry.server_name = (!s.is_empty()).then(|| s.to_owned());
                    }
                    "node_connections" => {
                        let s = value.as_str().unwrap_or_default();
                        quorix_http::remote_clusters::validate_cluster_setting(key, s)?;
                        let n = u32::try_from(parse_usize(key, s)?).map_err(|_| {
                            QuorixError::IllegalArgument {
                                reason: format!(
                                    "invalid node_connections [{s}] for setting [{key}]"
                                ),
                            }
                        })?;
                        let entry =
                            cfg.remote_clusters
                                .entry(alias.to_owned())
                                .or_insert_with(|| {
                                    quorix_cluster::RemoteClusterConfig::new(alias, Vec::new())
                                });
                        entry.node_connections = Some(n);
                    }
                    _ => {}
                }
            }
        }
        "node.memory.profile" => {
            let s = value.as_str().unwrap_or_default();
            cfg.memory_profile = MemoryProfile::from_str(s)?;
        }
        "quorix.memory.limit" => {
            let s = value.as_str().unwrap_or_default();
            cfg.memory_limit_bytes = Some(parse_byte_size(key, s)?);
        }
        "indices.memory.index_buffer_size" => {
            let s = value.as_str().unwrap_or_default();
            cfg.index_buffer_size =
                Some(
                    IndexBufferSetting::parse(s).ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("invalid buffer size [{s}] for setting [{key}]"),
                    })?,
                );
        }
        "observability.otlp_endpoint" => {
            cfg.otlp_endpoint = value
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
        }
        "shutdown.drain_timeout" => {
            let s = value.as_str().unwrap_or_default();
            cfg.shutdown_drain_timeout = parse_duration(key, s)?;
        }
        "shutdown.pre_drain_wait" => {
            let s = value.as_str().unwrap_or_default();
            cfg.shutdown_pre_drain_wait = parse_duration(key, s)?;
        }
        "quorix.readiness.catch_up_timeout" => {
            let s = value.as_str().unwrap_or_default();
            cfg.readiness_catch_up_timeout = parse_duration(key, s)?;
        }
        "cluster.routing.allocation.disk.watermark.low" => {
            value
                .as_str()
                .unwrap_or_default()
                .clone_into(&mut cfg.disk_watermarks.low);
        }
        "cluster.routing.allocation.disk.watermark.high" => {
            value
                .as_str()
                .unwrap_or_default()
                .clone_into(&mut cfg.disk_watermarks.high);
        }
        "cluster.routing.allocation.disk.watermark.flood_stage" => {
            value
                .as_str()
                .unwrap_or_default()
                .clone_into(&mut cfg.disk_watermarks.flood_stage);
        }
        other if other.starts_with("node.attr.") && other.len() > "node.attr.".len() => {
            if let Some(v) = value.as_str() {
                cfg.node_attributes
                    .insert(other["node.attr.".len()..].to_owned(), v.to_owned());
            }
        }
        _ => {
            // Unrecognized keys are accepted silently for forward compatibility with plugins.
        }
    }

    Ok(())
}

/// Parses an `opensearch.yml` / `quorix.yml` string and classifies every setting for
/// migration diagnostics without crashing on unsupported or JVM-only keys.
pub fn diagnose_opensearch_config(yaml: &str) -> QuorixResult<ConfigDiagnosticsReport> {
    let map = parse_yaml_flat(yaml).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("failed to parse config YAML: {err}"),
    })?;
    let mut report = ConfigDiagnosticsReport::default();
    for (key, value) in map {
        let rendered = render_yaml_value(&value);
        let diagnostic = classify_config_setting(&key, rendered);
        match diagnostic.kind {
            ConfigDiagnosticKind::Supported => report.supported += 1,
            ConfigDiagnosticKind::Mapped => report.mapped += 1,
            ConfigDiagnosticKind::IgnoredJvmOnly => report.ignored_jvm_only += 1,
            ConfigDiagnosticKind::Unsupported => report.unsupported += 1,
        }
        report.entries.push(diagnostic);
    }
    Ok(report)
}

/// Reads and diagnoses an `opensearch.yml` / `quorix.yml` file from disk.
pub fn diagnose_config_file(path: &Path) -> QuorixResult<ConfigDiagnosticsReport> {
    let content = std::fs::read_to_string(path).map_err(|err| QuorixError::Io {
        reason: format!("failed to read config file '{}': {err}", path.display()),
        caused_by: None,
    })?;
    diagnose_opensearch_config(&content)
}

fn render_yaml_value(value: &YamlValue) -> String {
    match value {
        YamlValue::Str(s) => s.clone(),
        YamlValue::List(items) => items.join(","),
    }
}

fn classify_config_setting(key: &str, value: String) -> ConfigDiagnostic {
    let supported_exact: &[&str] = &[
        "cluster.name",
        "node.name",
        "node.roles",
        "network.host",
        "network.bind_host",
        "http.host",
        "http.bind_host",
        "http.port",
        "http.max_content_length",
        "transport.port",
        "transport.control_port",
        "transport.host",
        "transport.bind_host",
        "transport.publish_host",
        "network.publish_host",
        "cluster.initial_cluster_manager_nodes",
        "discovery.seed_hosts",
        "cluster.seed_hosts",
        "discovery.type",
        "cluster.fault_detection.follower_check.interval",
        "cluster.fault_detection.follower_check.timeout",
        "cluster.fault_detection.follower_check.retry_count",
        "index.unassigned.node_left.delayed_timeout",
        "path.data",
        "path.logs",
        "path.repo",
        "repositories.url.allowed_urls",
        "reindex.remote.allowlist",
        "node.memory.profile",
        "quorix.memory.limit",
        "indices.memory.index_buffer_size",
        "observability.otlp_endpoint",
        "shutdown.drain_timeout",
        "shutdown.pre_drain_wait",
        "quorix.readiness.catch_up_timeout",
        "cluster.routing.allocation.disk.watermark.low",
        "cluster.routing.allocation.disk.watermark.high",
        "cluster.routing.allocation.disk.watermark.flood_stage",
    ];
    if supported_exact.contains(&key)
        || key.starts_with("thread_pool.")
        || key.starts_with("transport.tls.")
        || key.starts_with("http.tls.")
        || key.starts_with("cluster.remote.")
        || matches!(
            key,
            "plugins.ml_commons.keystore_path"
                | "plugins.ml_commons.trusted_connector_endpoints_regex"
                | "plugins.ml_commons.trusted_connector_private_endpoints_regex"
                | "plugins.ml_commons.connector.private_ip_enabled"
                | "plugins.ml_commons.connector.restricted_ip_patterns"
                | "plugins.ml_commons.max_json_size"
        )
    {
        let display_value = if is_remote_secret_key(key) {
            "<redacted>".to_owned()
        } else {
            value
        };
        return ConfigDiagnostic {
            key: key.to_owned(),
            value: display_value,
            kind: ConfigDiagnosticKind::Supported,
            target: Some(key.to_owned()),
            detail: "Directly supported by Quorix configuration.".to_owned(),
        };
    }
    if key.starts_with("plugins.security.") {
        return ConfigDiagnostic {
            key: key.to_owned(),
            value,
            kind: ConfigDiagnosticKind::Mapped,
            target: Some("quorix.security / transport.tls".to_owned()),
            detail:
                "Mapped to Quorix security/TLS configuration; review certificate and RBAC paths."
                    .to_owned(),
        };
    }
    if key == "indices.query.bool.max_clause_count" {
        return ConfigDiagnostic {
            key: key.to_owned(),
            value,
            kind: ConfigDiagnosticKind::Mapped,
            target: Some("cluster setting indices.query.bool.max_clause_count".to_owned()),
            detail: "Applied as a dynamic Quorix cluster setting.".to_owned(),
        };
    }
    let mapped = match key {
        "node.master" | "node.data" | "node.ingest" => {
            Some(("node.roles", "Legacy node role flag mapped to node.roles."))
        }
        "network.transport_port" => Some(("transport.port", "Mapped to Quorix transport.port.")),
        "network.control_port" => Some((
            "transport.control_port",
            "Mapped to Quorix transport.control_port.",
        )),
        _ => None,
    };
    if let Some((target, detail)) = mapped {
        return ConfigDiagnostic {
            key: key.to_owned(),
            value,
            kind: ConfigDiagnosticKind::Mapped,
            target: Some(target.to_owned()),
            detail: detail.to_owned(),
        };
    }
    if key == "bootstrap.memory_lock"
        || key == "bootstrap.system_call_filter"
        || key.starts_with("jvm.")
        || key.starts_with("indices.memory.")
        || key.starts_with("indices.breaker.")
        || key.starts_with("logger.")
        || key == "node.store.allow_mmap"
    {
        return ConfigDiagnostic {
            key: key.to_owned(),
            value,
            kind: ConfigDiagnosticKind::IgnoredJvmOnly,
            target: None,
            detail: "Ignored JVM-only or legacy OpenSearch setting (Quorix is zero-JVM)."
                .to_owned(),
        };
    }
    ConfigDiagnostic {
        key: key.to_owned(),
        value,
        kind: ConfigDiagnosticKind::Unsupported,
        target: None,
        detail: "Unsupported OpenSearch setting; Quorix will ignore or reject it; review before cutover."
            .to_owned(),
    }
}

/// Renders a concise human-readable configuration diagnostics report.
#[must_use]
pub fn format_config_diagnostics(report: &ConfigDiagnosticsReport) -> String {
    let mut out = format!(
        "Quorix Config Diagnostics\n\
         Supported: {} | Mapped: {} | IgnoredJvmOnly: {} | Unsupported: {}\n\n",
        report.supported, report.mapped, report.ignored_jvm_only, report.unsupported
    );
    for entry in &report.entries {
        let kind = match entry.kind {
            ConfigDiagnosticKind::Supported => "Supported",
            ConfigDiagnosticKind::Mapped => "Mapped",
            ConfigDiagnosticKind::IgnoredJvmOnly => "IgnoredJvmOnly",
            ConfigDiagnosticKind::Unsupported => "Unsupported",
        };
        out.push_str(&format!(
            "  [{kind}] {} = {}{}\n         {}\n",
            entry.key,
            entry.value,
            entry
                .target
                .as_deref()
                .map(|t| format!(" -> {t}"))
                .unwrap_or_default(),
            entry.detail
        ));
    }
    out
}

fn is_remote_secret_key(key: &str) -> bool {
    if key == "plugins.ml_commons.master_key" {
        return true;
    }
    key.strip_prefix("cluster.remote.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(_, field)| {
            matches!(field, "username" | "password" | "api_key" | "headers")
                || field.starts_with("headers.")
        })
}

fn parse_u16(key: &str, raw: &str) -> QuorixResult<u16> {
    raw.trim()
        .parse::<u16>()
        .map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid u16 value [{raw}] for setting [{key}]"),
        })
}

fn parse_bool(key: &str, raw: &str) -> QuorixResult<bool> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(QuorixError::IllegalArgument {
            reason: format!("invalid boolean value [{other}] for setting [{key}]"),
        }),
    }
}

fn parse_usize(key: &str, raw: &str) -> QuorixResult<usize> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid positive integer [{raw}] for setting [{key}]"),
        })
}

fn parse_byte_size(key: &str, raw: &str) -> QuorixResult<u64> {
    parse_memory_limit_override(raw).ok_or_else(|| QuorixError::IllegalArgument {
        reason: format!("invalid byte size [{raw}] for setting [{key}]"),
    })
}

fn parse_duration(key: &str, raw: &str) -> QuorixResult<Duration> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let digit_end = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid duration [{raw}] for setting [{key}]"),
        });
    }
    let val = trimmed[..digit_end]
        .parse::<u64>()
        .map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid duration number [{raw}] for setting [{key}]"),
        })?;
    let unit = trimmed[digit_end..].trim();
    match unit {
        "ms" => Ok(Duration::from_millis(val)),
        "" | "s" => Ok(Duration::from_secs(val)),
        "m" => Ok(Duration::from_secs(val.saturating_mul(60))),
        "h" => Ok(Duration::from_secs(val.saturating_mul(3600))),
        _ => Err(QuorixError::IllegalArgument {
            reason: format!("unknown duration unit [{unit}] for setting [{key}]"),
        }),
    }
}

/// Formats a byte count into a concise human-readable string for logs.
#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    if bytes >= GIB {
        format!("{:.2}GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1}MiB", bytes as f64 / MIB as f64)
    } else {
        format!("{bytes}B")
    }
}

/// Computes a deterministic shard data directory across `path.data` disks for `index_name`.
/// All shards of an index stay on the same disk so hard-link conversion never crosses filesystems.
#[must_use]
pub fn stripe_shard_dir(path_data: &[PathBuf], index_name: &str, key: ShardKey) -> PathBuf {
    let disk_idx = if path_data.len() <= 1 {
        0
    } else {
        let hash = fnv1a_64(index_name.as_bytes());
        (hash as usize) % path_data.len()
    };
    path_data[disk_idx]
        .join("nodes")
        .join("0")
        .join("indices")
        .join(key.uuid.to_hyphenated_string())
        .join(key.shard.to_string())
}

/// Returns the cluster metadata directory path (`path.data[0]/nodes/0/_state`).
#[must_use]
pub fn metadata_state_dir(path_data: &[PathBuf]) -> PathBuf {
    let base = path_data
        .first()
        .map_or_else(|| Path::new("./data"), PathBuf::as_path);
    base.join("nodes").join("0").join("_state")
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3u64);
    }
    hash
}

impl fmt::Display for DiskWatermarks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "low={} high={} flood_stage={}",
            self.low, self.high, self.flood_stage
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quorix_yml_example() {
        let yaml = include_str!("../../../config/quorix.yml.example");
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse quorix.yml.example");
        assert_eq!(cfg.cluster_name, "quorix-cluster");
        assert_eq!(cfg.node_name, "quorix-node-1");
        assert_eq!(cfg.node_roles, vec!["cluster_manager", "data", "ingest"]);
        assert_eq!(cfg.memory_profile, MemoryProfile::Balanced);
        assert_eq!(cfg.http_port, 9200);
        assert_eq!(cfg.transport_port, 9300);
        assert_eq!(cfg.transport_control_port, 9301);
        assert_eq!(cfg.path_data, vec![PathBuf::from("/var/lib/quorix/data")]);
        assert_eq!(cfg.disk_watermarks.low, "85%");
        assert_eq!(cfg.disk_watermarks.high, "90%");
        assert_eq!(cfg.disk_watermarks.flood_stage, "95%");
    }

    #[test]
    fn parses_nested_yaml_lists_jvm_warnings_and_cli_overrides() {
        let yaml = r#"
# OpenSearch-style config
cluster:
  name: "my-prod-cluster"
node:
  name: 'node-alpha'
  roles: [cluster_manager, data]
  memory:
    profile: logs_ingest
network:
  host: 127.0.0.1
http:
  port: 9205
  max_content_length: "64mb"
path.data:
  - /nvme0/quorix
  - /nvme1/quorix
thread_pool.search.size: 12
thread_pool.search.queue_size: 2048
shutdown.drain_timeout: 15s
bootstrap.memory_lock: true
discovery.type: single-node
indices.memory.index_buffer_size: 10%
jvm.options: "-Xms4g"
plugins.security.disabled: true
logger.level: INFO
"#;
        let overrides = vec![("http.port".to_owned(), "9299".to_owned())];
        let cfg = NodeConfig::from_yaml_str(yaml, &overrides).expect("parse nested yaml");
        assert_eq!(cfg.cluster_name, "my-prod-cluster");
        assert_eq!(cfg.node_name, "node-alpha");
        assert_eq!(cfg.node_roles, vec!["cluster_manager", "data"]);
        assert_eq!(cfg.memory_profile, MemoryProfile::LogsIngest);
        assert_eq!(cfg.http_port, 9299);
        assert_eq!(cfg.http_max_content_length, 64 * 1024 * 1024);
        assert_eq!(
            cfg.path_data,
            vec![
                PathBuf::from("/nvme0/quorix"),
                PathBuf::from("/nvme1/quorix"),
            ]
        );
        let pools = cfg.build_thread_pool_config(4);
        assert_eq!(pools.search.threads, 12);
        assert_eq!(pools.search.queue_capacity, 2048);
        assert_eq!(cfg.shutdown_drain_timeout, Duration::from_secs(15));
        assert_eq!(
            cfg.index_buffer_size,
            Some(IndexBufferSetting::Percent { basis_points: 1000 })
        );
        assert_eq!(cfg.warnings.len(), 3);
        assert_eq!(cfg.discovery_type.as_deref(), Some("single-node"));
        assert!(!cfg.is_clustered());
    }

    #[test]
    fn path_repo_takes_every_directory_of_a_list() {
        let both = [PathBuf::from("/mnt/a"), PathBuf::from("/mnt/b")];
        for yaml in [
            "path.repo: [\"/mnt/a\", \"/mnt/b\"]",
            "path.repo:\n  - /mnt/a\n  - /mnt/b",
            "path.repo: /mnt/a, /mnt/b",
        ] {
            let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse");
            assert_eq!(cfg.path_repo, both, "{yaml}");
        }
        let cfg = NodeConfig::from_yaml_str("path.repo: \"\"", &[]).expect("parse");
        assert!(cfg.path_repo.is_empty());
    }

    #[test]
    fn parses_outgoing_client_settings_and_refuses_bad_ones() {
        let yaml = "reindex.ssl.verification_mode: certificate\n\
                    quorix.notifications.allowed_private_hosts: [hooks.corp.internal, 10.1.2.3]\n\
                    opensearch.notifications.core.http.host_deny_list: [10.9.0.0/16]";
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse");
        assert_eq!(
            cfg.outbound.reindex_tls.verification_mode,
            quorix_common::outbound_tls::VerificationMode::Certificate
        );
        assert_eq!(cfg.outbound.notifications_allowed_private_hosts.len(), 2);
        assert_eq!(cfg.outbound.notifications_host_deny_list, ["10.9.0.0/16"]);

        let err = NodeConfig::from_yaml_str("reindex.ssl.verification_mode: strict", &[])
            .expect_err("unknown mode");
        assert!(
            err.to_string()
                .contains("recognised values are [none,certificate,full]")
        );
        let err = NodeConfig::from_yaml_str(
            "quorix.outbound.ssl.certificate_authorities: /nonexistent/ca.pem",
            &[],
        )
        .expect_err("missing authority file");
        assert!(
            err.to_string()
                .contains("cannot read certificate authority file")
        );
    }

    #[test]
    fn clustered_needs_discovery_settings_and_no_single_node_type() {
        let cfg = NodeConfig::from_yaml_str("discovery.seed_hosts: [a, b]", &[]).expect("parse");
        assert!(cfg.is_clustered());
        let cfg = NodeConfig::from_yaml_str(
            "cluster.initial_cluster_manager_nodes: [a]\ndiscovery.type: single-node",
            &[],
        )
        .expect("parse");
        assert!(!cfg.is_clustered());
        assert!(!NodeConfig::default().is_clustered());
    }

    #[test]
    fn parses_transport_hosts_and_failure_detection() {
        let yaml = "network.publish_host: 10.0.0.1\ntransport.publish_host: 10.0.0.2\n\
                    transport.host: 0.0.0.0\n\
                    cluster.fault_detection.follower_check.interval: 500ms\n\
                    cluster.fault_detection.follower_check.timeout: 4s\n\
                    cluster.fault_detection.follower_check.retry_count: 5\n\
                    index.unassigned.node_left.delayed_timeout: 2m";
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse");
        assert_eq!(cfg.publish_host.as_deref(), Some("10.0.0.2"));
        assert_eq!(cfg.transport_host.as_deref(), Some("0.0.0.0"));
        assert_eq!(cfg.follower_check.interval, Duration::from_millis(500));
        assert_eq!(cfg.follower_check.timeout, Duration::from_secs(4));
        assert_eq!(cfg.follower_check.retry_count, 5);
        assert_eq!(cfg.node_left_delay, Duration::from_secs(120));
    }

    #[test]
    fn parses_cli_flags() {
        let action = parse_cli_args([
            "--config",
            "opensearch.yml",
            "-E",
            "http.port=9201",
            "-Ecluster.name=override",
        ])
        .expect("parse cli args");
        match action {
            CliAction::Run(args) => {
                assert_eq!(args.config_path, Some(PathBuf::from("opensearch.yml")));
                assert_eq!(
                    args.overrides,
                    vec![
                        ("http.port".to_owned(), "9201".to_owned()),
                        ("cluster.name".to_owned(), "override".to_owned()),
                    ]
                );
            }
            other => panic!("expected Run, got {other:?}"),
        }
        assert_eq!(parse_cli_args(["--version"]).unwrap(), CliAction::Version);
        assert_eq!(parse_cli_args(["-h"]).unwrap(), CliAction::Help);
    }

    #[test]
    fn parses_role_aware_cluster_and_transport_tls_settings() {
        let yaml = r#"
cluster:
  name: ha-prod
  initial_cluster_manager_nodes: [node-1, node-2, node-3]
node:
  name: node-3
  roles: [cluster_manager]
network:
  host: 127.0.0.1
  transport_port: 9300
  control_port: 9301
transport:
  tls:
    cert: /etc/quorix/tls/tls.crt
    key: /etc/quorix/tls/tls.key
    ca: /etc/quorix/tls/ca.crt
    server_name: localhost
    nodes_dn: ["CN=quorix-node.quorix.local", "*"]
    client_auth: true
discovery.seed_hosts:
  - node-1
  - node-2
  - node-3
"#;
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse role-aware config");
        assert_eq!(cfg.cluster_name, "ha-prod");
        assert_eq!(
            cfg.initial_cluster_manager_nodes,
            vec!["node-1", "node-2", "node-3"]
        );
        assert_eq!(cfg.discovery_seed_hosts, vec!["node-1", "node-2", "node-3"]);
        assert_eq!(cfg.transport_port, 9300);
        assert_eq!(cfg.transport_control_port, 9301);
        assert!(cfg.is_cluster_manager());
        assert!(!cfg.is_data());
        assert!(cfg.is_tiebreaker());
        assert!(!cfg.has_role("ingest"));
        let tls = cfg.transport_tls.as_ref().expect("transport.tls parsed");
        assert_eq!(tls.cert_file, PathBuf::from("/etc/quorix/tls/tls.crt"));
        assert_eq!(tls.key_file, PathBuf::from("/etc/quorix/tls/tls.key"));
        assert_eq!(
            tls.ca_file.as_deref(),
            Some(Path::new("/etc/quorix/tls/ca.crt"))
        );
        assert_eq!(tls.server_name, "localhost");
        assert_eq!(tls.nodes_dn, vec!["CN=quorix-node.quorix.local", "*"]);
        assert!(tls.client_auth);
    }

    #[test]
    fn hot_reloadable_tls_config_loads_pem_and_reloads() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tls");
        let tls = TransportTlsConfig {
            cert_file: dir.join("tls.crt"),
            key_file: dir.join("tls.key"),
            ca_file: Some(dir.join("ca.crt")),
            server_name: "localhost".to_owned(),
            nodes_dn: vec!["*".to_owned()],
            client_auth: true,
        };
        let hot = HotReloadableTlsConfig::from_transport_config(tls).expect("load PEM files");
        assert_eq!(hot.http_resolver.generation(), 1);
        let reload = hot.reload_http().expect("reload HTTP resolver");
        assert_eq!(reload.generation, 2);
        assert!(
            hot.quic_tls_config().is_ok(),
            "transport mTLS config must build from loaded PEM files"
        );
    }

    #[test]
    fn multi_disk_striping_distributes_indices() {
        let disks = vec![PathBuf::from("/d0"), PathBuf::from("/d1")];
        let mut hit_d0 = false;
        let mut hit_d1 = false;
        let uuid = quorix_common::IndexUuid::from_bytes([1u8; 16]);
        for i in 0..32 {
            let key = ShardKey::new(uuid, i);
            let dir = stripe_shard_dir(&disks, &format!("idx-{i}"), key);
            assert!(dir.ends_with(format!("{}/{i}", uuid.to_hyphenated_string())));
            if dir.starts_with("/d0") {
                hit_d0 = true;
            }
            if dir.starts_with("/d1") {
                hit_d1 = true;
            }
        }
        assert!(hit_d0 && hit_d1, "expected striping across both disks");
    }
    #[test]
    fn parses_security_mode_and_http_tls_settings() {
        let yaml = r#"
cluster.name: secure-cluster
node.name: secure-node
path.data: /var/lib/quorix/data
plugins.security.disabled: false
plugins.security.ssl.http.enabled: true
plugins.security.ssl.http.pemcert_filepath: /etc/quorix/http.crt
plugins.security.ssl.http.pemkey_filepath: /etc/quorix/http.key
plugins.security.ssl.http.pemtrustedcas_filepath: /etc/quorix/ca.crt
plugins.security.ssl.http.clientauth_mode: require
"#;
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse secure config");
        assert!(
            cfg.security_enabled,
            "plugins.security.disabled: false enables security"
        );
        let http_tls = cfg.http_tls.as_ref().expect("HTTP TLS configured");
        assert_eq!(http_tls.cert_file, PathBuf::from("/etc/quorix/http.crt"));
        assert_eq!(http_tls.key_file, PathBuf::from("/etc/quorix/http.key"));
        assert_eq!(
            http_tls.ca_file.as_deref(),
            Some(Path::new("/etc/quorix/ca.crt"))
        );
        assert_eq!(cfg.security_cache_ttl_minutes, 60);
        assert!(http_tls.client_auth);

        let ttl_off = NodeConfig::from_yaml_str("plugins.security.cache.ttl_minutes: 0", &[])
            .expect("parse zero ttl");
        assert_eq!(ttl_off.security_cache_ttl_minutes, 0);
        let ttl_custom = NodeConfig::from_yaml_str("plugins.security.cache.ttl_minutes: 15", &[])
            .expect("parse custom ttl");
        assert_eq!(ttl_custom.security_cache_ttl_minutes, 15);
        assert!(NodeConfig::from_yaml_str("plugins.security.cache.ttl_minutes: -1", &[]).is_err());

        let disabled = NodeConfig::from_yaml_str("plugins.security.disabled: true", &[])
            .expect("parse disabled config");
        assert!(!disabled.security_enabled);
        assert!(disabled.http_tls.is_none());

        let http_tls_yaml = r#"
http.tls.cert: /etc/quorix/tls.crt
http.tls.key: /etc/quorix/tls.key
http.tls.ca: /etc/quorix/ca.crt
http.tls.client_auth: true
"#;
        let parsed_tls = NodeConfig::from_yaml_str(http_tls_yaml, &[]).expect("parse http.tls.*");
        let tls = parsed_tls.http_tls.as_ref().expect("http.tls parsed");
        assert_eq!(tls.cert_file, PathBuf::from("/etc/quorix/tls.crt"));
        assert_eq!(tls.key_file, PathBuf::from("/etc/quorix/tls.key"));
        assert_eq!(
            tls.ca_file.as_deref(),
            Some(Path::new("/etc/quorix/ca.crt"))
        );
        assert!(tls.client_auth);
    }

    #[test]
    fn default_host_is_loopback() {
        let cfg = NodeConfig::from_yaml_str("", &[]).expect("empty config");
        assert_eq!(cfg.network_host, "127.0.0.1");
    }

    #[test]
    fn higher_layer_host_alias_replaces_lower_layer_host() {
        let file = parse_yaml_flat("http.host: 0.0.0.0\n").unwrap();
        let cfg = NodeConfig::from_flat_map_and_overrides(
            file,
            &[("network.host".to_owned(), "127.0.0.1".to_owned())],
        )
        .expect("resolve");
        assert_eq!(cfg.network_host, "127.0.0.1");
    }

    #[test]
    fn http_host_overrides_network_host_in_any_order() {
        let yaml = "http.host: 10.0.0.5\nnetwork.host: 192.168.1.1\nhttp.bind_host: 10.9.9.9\n";
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse");
        assert_eq!(cfg.network_host, "10.0.0.5");
        let yaml = "network.host: 192.168.1.1\nhttp.bind_host: 10.9.9.9\n";
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse");
        assert_eq!(cfg.network_host, "10.9.9.9");
        let yaml = "network.host: 192.168.1.1\nnetwork.bind_host: 0.0.0.0\n";
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse");
        assert_eq!(cfg.network_host, "0.0.0.0");
        let cfg = NodeConfig::from_yaml_str(
            "network.host: 1.1.1.1",
            &[("http.host".into(), "2.2.2.2".into())],
        )
        .expect("parse");
        assert_eq!(cfg.network_host, "2.2.2.2");
    }

    #[test]
    fn env_setting_names_follow_dotted_lowercase_rule() {
        for ok in [
            "node.name",
            "discovery.seed_hosts",
            "path.data",
            "a.b",
            "a1_b.c_2.d",
        ] {
            assert!(is_env_setting_name(ok), "{ok}");
        }
        for bad in [
            "PATH",
            "HOME",
            "QUORIX_X",
            "node",
            "node.",
            ".node",
            "Node.name",
            "node.Name",
            "1node.name",
            "_a.b",
            "node..name",
            "node.na-me",
            "",
        ] {
            assert!(!is_env_setting_name(bad), "{bad}");
        }
    }

    #[test]
    fn environment_sits_between_file_and_command_line() {
        let env = env_settings([
            ("node.name".to_owned(), "from-env".to_owned()),
            ("cluster.name".to_owned(), "env-cluster".to_owned()),
            (
                "discovery.seed_hosts".to_owned(),
                "a:9301,b:9301".to_owned(),
            ),
            ("HOME".to_owned(), "/root".to_owned()),
        ]);
        assert_eq!(env.len(), 3);
        let mut map =
            parse_yaml_flat("node.name: from-file\ncluster.name: file-cluster\n").unwrap();
        for (k, v) in env {
            map.insert(k, parse_scalar_or_flow(&v));
        }
        let cfg = NodeConfig::from_flat_map_and_overrides(
            map,
            &[("cluster.name".to_owned(), "from-cli".to_owned())],
        )
        .expect("resolve");
        assert_eq!(cfg.node_name, "from-env");
        assert_eq!(cfg.cluster_name, "from-cli");
        assert_eq!(cfg.discovery_seed_hosts, vec!["a:9301", "b:9301"]);
    }

    #[test]
    fn parses_health_subcommand() {
        let action = parse_cli_args(["health"]).expect("parse");
        assert!(
            matches!(&action, CliAction::Health(a) if a.url == "http://127.0.0.1:9200" && !a.insecure)
        );
        let action =
            parse_cli_args(["health", "--url", "https://h:9200", "--insecure"]).expect("parse");
        assert!(matches!(&action, CliAction::Health(a) if a.url == "https://h:9200" && a.insecure));
        assert!(parse_cli_args(["health", "--bogus"]).is_err());
        let action = parse_cli_args([
            "health",
            "--joined",
            "--user",
            "admin",
            "--password-env",
            "PW",
        ])
        .expect("parse");
        assert!(matches!(
            &action,
            CliAction::Health(a) if a.joined
                && a.user.as_deref() == Some("admin")
                && a.password_env.as_deref() == Some("PW")
        ));
        assert!(parse_cli_args(["health", "--user"]).is_err());
    }

    #[test]
    fn parses_remote_cluster_config_allowlist_and_redacts_credentials() {
        let yaml = r#"
cluster.remote.allowlist:
  - "127.0.0.1:*"
cluster.remote.connect: true
cluster.remote.connections_per_cluster: 4
cluster.remote.initial_connect_timeout: 5s
cluster.remote.east.seeds:
  - "https://east.example:9200"
cluster.remote.east.skip_unavailable: true
cluster.remote.east.username: reader
cluster.remote.east.password: s3cr3t
"#;
        let cfg = NodeConfig::from_yaml_str(yaml, &[]).expect("parse remote config");
        assert_eq!(cfg.remote_cluster_allowlist, vec!["127.0.0.1:*".to_owned()]);
        let east = cfg.remote_clusters.get("east").expect("east remote");
        assert_eq!(east.seeds, vec!["https://east.example:9200".to_owned()]);
        assert!(east.skip_unavailable);
        assert_eq!(east.max_connections_per_cluster, Some(4));
        assert_eq!(east.initial_connect_timeout.as_deref(), Some("5s"));
        let creds = cfg
            .remote_cluster_credentials
            .get("east")
            .expect("east creds");
        assert_eq!(creds.username.as_deref(), Some("reader"));
        assert_eq!(creds.password.as_deref(), Some("s3cr3t"));
        assert!(!format!("{creds:?}").contains("s3cr3t"));
        assert!(NodeConfig::from_yaml_str("cluster.remote.allowlist: [\"*\"]", &[]).is_err());

        let report = diagnose_opensearch_config(yaml).expect("diagnose config");
        let rendered = format_config_diagnostics(&report);
        assert!(!rendered.contains("s3cr3t"), "{rendered}");
        assert!(!rendered.contains("reader"), "{rendered}");
        assert!(rendered.contains("cluster.remote.east.password"));
        assert!(rendered.contains("<redacted>"));
    }

    #[test]
    fn auto_create_index_node_setting_is_validated() {
        let cfg = NodeConfig::from_yaml_str("action.auto_create_index: false", &[])
            .expect("parse boolean");
        assert_eq!(cfg.auto_create_index.as_deref(), Some("false"));
        let cfg = NodeConfig::from_yaml_str("action.auto_create_index: \"+logs-*,-*\"", &[])
            .expect("parse pattern list");
        assert_eq!(cfg.auto_create_index.as_deref(), Some("+logs-*,-*"));
        assert!(NodeConfig::from_yaml_str("action.auto_create_index: \"logs-*,-\"", &[]).is_err());
    }
}
