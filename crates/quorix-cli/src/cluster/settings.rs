//! Cluster settings of a node, derived from its configuration.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;

use quorix_common::{QuorixError, QuorixResult};
use quorix_raft::RaftTimingConfig;

use crate::config::{FollowerCheckConfig, NodeConfig};

/// Longest wait of a metadata change or a forwarded request without own deadline.
pub const CLUSTER_MANAGER_TIMEOUT: Duration = Duration::from_secs(30);
/// Default time a write waits for a new cluster state when its target is gone.
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// One entry of `discovery.seed_hosts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedHost {
    /// Host name or IP address.
    pub host: String,
    /// Port of the control plane of the seed.
    pub port: u16,
}

impl SeedHost {
    /// Parses `host`, `host:port`, `[v6]` or `[v6]:port`.
    pub fn parse(text: &str, default_port: u16) -> QuorixResult<Self> {
        let bad = |why: &str| QuorixError::IllegalArgument {
            reason: format!("invalid discovery.seed_hosts entry [{text}]: {why}"),
        };
        let text = text.trim();
        if text.is_empty() {
            return Err(bad("empty"));
        }
        if let Some(rest) = text.strip_prefix('[') {
            let (host, tail) = rest.split_once(']').ok_or_else(|| bad("missing ]"))?;
            let port = match tail.strip_prefix(':') {
                Some(port) => port.parse::<u16>().map_err(|_| bad("invalid port"))?,
                None if tail.is_empty() => default_port,
                None => return Err(bad("text after ]")),
            };
            return Ok(Self {
                host: host.to_owned(),
                port,
            });
        }
        // More than one colon without brackets is a bare IPv6 address.
        if text.matches(':').count() > 1 {
            return Ok(Self {
                host: text.to_owned(),
                port: default_port,
            });
        }
        match text.split_once(':') {
            Some((host, port)) if !host.is_empty() => Ok(Self {
                host: host.to_owned(),
                port: port.parse::<u16>().map_err(|_| bad("invalid port"))?,
            }),
            Some(_) => Err(bad("empty host")),
            None => Ok(Self {
                host: text.to_owned(),
                port: default_port,
            }),
        }
    }

    /// Resolves the host name again; called at every try so DNS changes are followed.
    pub async fn resolve(&self) -> Vec<SocketAddr> {
        resolve_host(&self.host, self.port).await
    }
}

/// Resolves `host:port` with a deadline; an IP address needs no lookup.
pub async fn resolve_host(host: &str, port: u16) -> Vec<SocketAddr> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return vec![SocketAddr::new(ip, port)];
    }
    match tokio::time::timeout(
        Duration::from_secs(3),
        tokio::net::lookup_host((host, port)),
    )
    .await
    {
        Ok(Ok(addrs)) => {
            let mut addrs: Vec<SocketAddr> = addrs.collect();
            // Peers are reached on one family; prefer IPv4 like the HTTP bind does.
            addrs.sort_by_key(|addr| !addr.is_ipv4());
            addrs
        }
        _ => Vec::new(),
    }
}

/// Formats `host:port`, putting IPv6 literals into brackets.
#[must_use]
pub fn format_addr(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Default interval between disk watermark monitor checks (`cluster.info.update.interval`).
pub const DEFAULT_DISK_CHECK_INTERVAL: Duration = Duration::from_secs(30);

/// Everything the cluster runtime needs from the configuration.
#[derive(Debug, Clone)]
pub struct ClusterSettings {
    /// `cluster.name`.
    pub cluster_name: String,
    /// `node.name`.
    pub node_name: String,
    /// `node.roles`.
    pub roles: Vec<String>,
    /// Seed hosts; the port is the control port.
    pub seed_hosts: Vec<SeedHost>,
    /// `cluster.initial_cluster_manager_nodes`.
    pub initial_cluster_manager_nodes: Vec<String>,
    /// Address the transport binds to.
    pub bind_ip: IpAddr,
    /// `transport.control_port` (0 picks a free port).
    pub control_port: u16,
    /// `transport.port` (0 picks a free port).
    pub data_port: u16,
    /// Host other nodes use to reach this node, when it is set.
    pub publish_host: Option<String>,
    /// Failure detection of the cluster manager.
    pub follower_check: FollowerCheckConfig,
    /// Time an absent node keeps its copies.
    pub node_left_delay: Duration,
    /// Election and heartbeat timing of Raft.
    pub raft_timing: RaftTimingConfig,
    /// Whether the node talks to peers with mutual TLS (`transport.tls` is set).
    pub mutual_tls: bool,
    /// Longest wait of a metadata change.
    pub manager_timeout: Duration,
    /// Largest request body a node accepts from another node (`http.max_content_length`).
    pub max_request_body: u64,
    /// Interval between leader disk watermark checks (defaults to 30 s).
    pub disk_check_interval: Duration,
    /// The disk watermarks of the configuration, in force where no cluster setting is set.
    pub disk_watermarks: crate::config::DiskWatermarks,
}

impl ClusterSettings {
    /// Builds the settings of a clustered node.
    pub fn from_config(config: &NodeConfig) -> QuorixResult<Self> {
        let seed_hosts = config
            .discovery_seed_hosts
            .iter()
            .map(|entry| SeedHost::parse(entry, config.transport_control_port))
            .collect::<QuorixResult<Vec<_>>>()?;
        let bind_host = config
            .transport_host
            .as_deref()
            .or(config.network_bind_host.as_deref())
            .unwrap_or(crate::config::DEFAULT_NETWORK_HOST);
        let timing = RaftTimingConfig::default();
        timing.validate()?;
        if config.follower_check.retry_count == 0 || config.follower_check.interval.is_zero() {
            return Err(QuorixError::IllegalArgument {
                reason: "cluster.fault_detection.follower_check needs an interval above zero and \
                         a retry_count of at least 1"
                    .to_owned(),
            });
        }
        Ok(Self {
            cluster_name: config.cluster_name.clone(),
            node_name: config.node_name.clone(),
            roles: config.node_roles.clone(),
            seed_hosts,
            initial_cluster_manager_nodes: config.initial_cluster_manager_nodes.clone(),
            bind_ip: parse_bind_ip(bind_host)?,
            control_port: config.transport_control_port,
            data_port: config.transport_port,
            publish_host: config.publish_host.clone(),
            follower_check: config.follower_check,
            node_left_delay: config.node_left_delay,
            raft_timing: timing,
            mutual_tls: config.transport_tls.is_some(),
            manager_timeout: CLUSTER_MANAGER_TIMEOUT,
            max_request_body: config.http_max_content_length,
            disk_check_interval: DEFAULT_DISK_CHECK_INTERVAL,
            disk_watermarks: config.disk_watermarks.clone(),
        })
    }

    /// `true` when this node votes (`cluster_manager` role).
    #[must_use]
    pub fn is_voter(&self) -> bool {
        self.roles
            .iter()
            .any(|r| r == "cluster_manager" || r == "master")
    }
}

/// Parses a bind host of the transport: `_local_`, `0`, an IP address or a host name.
fn parse_bind_ip(host: &str) -> QuorixResult<IpAddr> {
    let host = host.trim();
    match host {
        "" | "_local_" => return Ok(IpAddr::V4(Ipv4Addr::LOCALHOST)),
        "0" => return Ok(IpAddr::V4(Ipv4Addr::UNSPECIFIED)),
        _ => {}
    }
    if host.starts_with('_') && host.ends_with('_') {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "invalid transport host [{host}]: _[interface]_ values are not supported; use an \
                 IP address, 0.0.0.0 or a host name"
            ),
        });
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(ip);
    }
    let resolved = std::net::ToSocketAddrs::to_socket_addrs(&(host, 0)).map_err(|err| {
        QuorixError::IllegalArgument {
            reason: format!("invalid transport host [{host}]: cannot resolve ({err})"),
        }
    })?;
    let mut addrs: Vec<SocketAddr> = resolved.collect();
    addrs.sort_by_key(|addr| !addr.is_ipv4());
    addrs
        .first()
        .map(SocketAddr::ip)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("invalid transport host [{host}]: resolved to no address"),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_hosts_have_optional_ports() {
        let seed = |text: &str| SeedHost::parse(text, 9301).expect("parse");
        assert_eq!(seed("node-1").port, 9301);
        assert_eq!(seed("node-1:9400").port, 9400);
        assert_eq!(seed("10.0.0.4").host, "10.0.0.4");
        assert_eq!(seed("[::1]:9302").host, "::1");
        assert_eq!(seed("[::1]:9302").port, 9302);
        assert_eq!(seed("::1").host, "::1");
        assert!(SeedHost::parse("node-1:x", 9301).is_err());
        assert!(SeedHost::parse(":9300", 9301).is_err());
        assert!(SeedHost::parse("  ", 9301).is_err());
    }

    #[test]
    fn addresses_are_formatted_for_both_families() {
        assert_eq!(format_addr("a.example", 9301), "a.example:9301");
        assert_eq!(format_addr("::1", 9301), "[::1]:9301");
    }

    #[test]
    fn settings_follow_the_configuration() {
        let config = NodeConfig {
            discovery_seed_hosts: vec!["a".to_owned(), "b:9500".to_owned()],
            transport_host: Some("0.0.0.0".to_owned()),
            ..NodeConfig::default()
        };
        let settings = ClusterSettings::from_config(&config).expect("settings");
        assert_eq!(settings.seed_hosts[0].port, config.transport_control_port);
        assert_eq!(settings.seed_hosts[1].port, 9500);
        assert!(settings.bind_ip.is_unspecified());
        assert!(settings.is_voter());
    }
}
