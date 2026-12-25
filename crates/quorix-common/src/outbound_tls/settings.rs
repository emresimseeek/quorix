//! Node settings of the outgoing clients, installed once at start.

use std::sync::OnceLock;

use super::OutboundTlsConfig;

/// Settings every outgoing client reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutboundSettings {
    /// `quorix.outbound.ssl.certificate_authorities`: added to the system roots of notification
    /// channels, remote model connectors and the other clients.
    pub tls: OutboundTlsConfig,
    /// `reindex.ssl.*`.
    pub reindex_tls: OutboundTlsConfig,
    /// `cluster.remote.ssl.*`.
    pub remote_cluster_tls: OutboundTlsConfig,
    /// `quorix.notifications.allowed_private_hosts`: named hosts that may resolve to private or
    /// loopback addresses.
    pub notifications_allowed_private_hosts: Vec<String>,
    /// `opensearch.notifications.core.http.host_deny_list`: host names, addresses or CIDR blocks.
    pub notifications_host_deny_list: Vec<String>,
}

static SETTINGS: OnceLock<OutboundSettings> = OnceLock::new();

/// Installs the settings; the first call wins.
pub fn install_settings(settings: OutboundSettings) {
    let _ = SETTINGS.set(settings);
}

/// The installed settings, or the defaults when none were installed.
#[must_use]
pub fn installed_settings() -> OutboundSettings {
    SETTINGS.get().cloned().unwrap_or_default()
}
