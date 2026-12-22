//! Configuration types for the 3-plane QUIC transport.
//!
//! Plane 0 (control / OpenRaft) binds a dedicated UDP socket on `control_port`
//! (default `9301`). Plane 1 (search scatter-gather) and Plane 2 (bulk WAL &
//! segment replication) share a second, independent UDP socket on `data_port`
//! (default `9300`) but always use separate QUIC connections distinguished by
//! ALPN.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{NodeId, QuorixError, QuorixResult};
use rustls::RootCertStore;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};

use crate::mtls::{
    AllowlistClientCertVerifier, AllowlistServerCertVerifier, HotReloadTransportCerts,
    TransportDnAllowlist,
};
use crate::negotiation::ClusterUuidCell;

/// Default UDP port for Plane 0 (control / OpenRaft) connections.
pub const DEFAULT_CONTROL_PORT: u16 = 9301;

/// Default UDP port for Plane 1 (search) and Plane 2 (bulk / segment) connections.
pub const DEFAULT_DATA_PORT: u16 = 9300;

/// Default requested UDP socket buffer size (8 MiB, inside the 4–16 MiB tuning range).
pub const DEFAULT_SOCKET_BUFFER_BYTES: usize = 8 * 1024 * 1024;

/// Minimum requested UDP socket buffer size (4 MiB).
pub const MIN_SOCKET_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Maximum requested UDP socket buffer size (16 MiB).
pub const MAX_SOCKET_BUFFER_BYTES: usize = 16 * 1024 * 1024;

/// Default DSCP / IPv4 TOS byte for CS6 network control traffic (`0xC0`).
pub const DEFAULT_DSCP_CS6: u8 = 0xC0;

/// Default idle timeout for Plane 0 control connections (kept alive persistently).
pub const DEFAULT_CONTROL_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Default idle timeout for Plane 1 search connections and Plane 2 bulk connections.
pub const DEFAULT_PLANE_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Default maximum number of concurrent bidirectional streams per QUIC connection.
pub const DEFAULT_MAX_BIDI_STREAMS: u32 = 1024;

/// Default per-stream QUIC receive window (2 MiB).
pub const DEFAULT_STREAM_RECEIVE_WINDOW_BYTES: u32 = 2 * 1024 * 1024;

/// Default per-connection QUIC receive window (16 MiB).
pub const DEFAULT_CONNECTION_RECEIVE_WINDOW_BYTES: u32 = 16 * 1024 * 1024;

/// Default per-connection QUIC send window (16 MiB).
pub const DEFAULT_SEND_WINDOW_BYTES: u64 = 16 * 1024 * 1024;

/// Default time allowed to open a connection (TCP connect plus TLS, or QUIC handshake).
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// Default number of concurrent control calls per peer.
pub const DEFAULT_MAX_CONTROL_CALLS_PER_PEER: usize = 256;

/// Default number of concurrent bulk calls per peer.
pub const DEFAULT_MAX_BULK_CALLS_PER_PEER: usize = 32;

/// Default QUIC keep-alive interval for Plane 0 control connections.
pub const DEFAULT_CONTROL_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(10);

/// Transport plane identifier.
///
/// * [`Plane::Control`] = Plane 0 (control / OpenRaft), dedicated UDP socket.
/// * [`Plane::Search`] = Plane 1 (search scatter-gather), data UDP socket.
/// * [`Plane::Bulk`] = Plane 2 (bulk WAL & segment replication), data UDP socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Plane {
    /// Plane 0 — control / OpenRaft RPCs on a dedicated UDP socket and QUIC endpoint.
    Control = 0,
    /// Plane 1 — distributed search scatter-gather on lazy, idle-reaped connections.
    Search = 1,
    /// Plane 2 — bulk WAL replication and 64 KiB segment chunk streaming.
    Bulk = 2,
}

impl Plane {
    /// All transport planes in numeric order.
    pub const ALL: [Self; 3] = [Self::Control, Self::Search, Self::Bulk];

    /// Returns the ALPN identifier for this plane.
    #[must_use]
    pub const fn alpn(self) -> &'static [u8] {
        match self {
            Self::Control => CONTROL_ALPN,
            Self::Search => SEARCH_ALPN,
            Self::Bulk => BULK_ALPN,
        }
    }

    /// Returns a human-readable plane label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Control => "plane0-control",
            Self::Search => "plane1-search",
            Self::Bulk => "plane2-bulk",
        }
    }

    /// Returns true when this plane uses the shared data UDP endpoint (Planes 1 and 2).
    #[must_use]
    pub const fn uses_data_endpoint(self) -> bool {
        matches!(self, Self::Search | Self::Bulk)
    }
}

/// ALPN identifier for Plane 0 (control / OpenRaft).
pub const CONTROL_ALPN: &[u8] = b"quorix-p0/1";

/// ALPN identifier for Plane 1 (search scatter-gather).
pub const SEARCH_ALPN: &[u8] = b"quorix-p1/1";

/// ALPN identifier for Plane 2 (bulk WAL & segment replication).
pub const BULK_ALPN: &[u8] = b"quorix-p2/1";

/// Size of each flow-controlled segment chunk on Plane 2 (64 KiB).
pub const SEGMENT_CHUNK_BYTES: usize = 64 * 1024;

/// Configuration for a [`crate::quic::QuicTransport`] node.
#[derive(Debug, Clone)]
pub struct QuicConfig {
    /// Local node identifier advertised in handshakes.
    pub node_id: NodeId,
    /// Cluster name advertised in handshakes.
    pub cluster_name: String,
    /// Node name advertised in handshakes.
    pub node_name: String,
    /// Cluster uuid of this node, empty until it is known; may be updated while running.
    pub cluster_uuid: ClusterUuidCell,
    /// Quorix build/version string advertised in handshakes.
    pub version: String,
    /// Advertised feature capability names.
    pub capabilities: Vec<String>,
    /// Local IP address both UDP sockets bind to.
    pub bind_ip: IpAddr,
    /// Plane 0 UDP port (`0` selects an ephemeral port; default `9301`).
    pub control_port: u16,
    /// Plane 1 & 2 UDP port (`0` selects an ephemeral port; default `9300`).
    pub data_port: u16,
    /// Address other nodes should use to reach this node; defaults to the bound address.
    pub advertise_ip: Option<IpAddr>,
    /// Advertised control port when it differs from the bound one (port mapping).
    pub advertise_control_port: Option<u16>,
    /// Advertised data port when it differs from the bound one (port mapping).
    pub advertise_data_port: Option<u16>,
    /// Time allowed to open one connection to a peer.
    pub connect_timeout: Duration,
    /// Concurrent control calls allowed per peer (client side; the server allows twice as many).
    pub max_control_calls_per_peer: usize,
    /// Concurrent bulk calls allowed per peer (client side; the server allows twice as many).
    pub max_bulk_calls_per_peer: usize,
    /// Requested `SO_RCVBUF` / `SO_SNDBUF` size per UDP socket, clamped to 4–16 MiB.
    pub socket_buffer_bytes: usize,
    /// DSCP / TOS byte applied best-effort to each UDP socket (default `0xC0` CS6).
    pub dscp: u8,
    /// Idle timeout for persistent Plane 0 control connections.
    pub control_idle_timeout: Duration,
    /// Keep-alive interval for persistent Plane 0 control connections.
    pub control_keep_alive_interval: Option<Duration>,
    /// Idle timeout after which lazily created Plane 1 search connections are reaped.
    pub search_idle_timeout: Duration,
    /// Idle timeout after which lazily created Plane 2 bulk connections are reaped.
    pub bulk_idle_timeout: Duration,
    /// Maximum concurrent bidirectional streams accepted on each QUIC connection.
    pub max_concurrent_bidi_streams: u32,
    /// Per-stream QUIC receive window in bytes.
    pub stream_receive_window_bytes: u32,
    /// Per-connection QUIC receive window in bytes.
    pub connection_receive_window_bytes: u32,
    /// Per-connection QUIC send window in bytes.
    pub send_window_bytes: u64,
    /// Mapping version metadata carried on Plane 2 frames.
    pub mapping_version: u64,
    /// Server name used for TLS SNI and certificate verification.
    pub server_name: String,
    /// Minimum supported wire protocol version advertised in `Hello` handshakes.
    pub min_wire_version: u16,
    /// Maximum supported wire protocol version advertised in `Hello` handshakes.
    pub max_wire_version: u16,
    /// Feature capability bitmask advertised in `Hello` handshakes.
    pub feature_bits: u64,
    /// Binary cluster version advertised in `Hello` handshakes.
    pub node_version: u32,
    /// Minimum cluster version this node can participate in.
    pub min_cluster_version: u32,
    /// Maximum cluster version this node can participate in.
    pub max_cluster_version: u32,
    /// Node roles advertised in `Hello` handshakes.
    pub node_roles: Vec<String>,
    /// Active cluster version used for stale-join rejection when no upgrade barrier is attached.
    pub active_cluster_version: u32,
    /// Optional live cluster-wide upgrade barrier consulted during `Hello` negotiation.
    pub upgrade_barrier: Option<Arc<crate::upgrade_barrier::ClusterUpgradeBarrier>>,
}

impl QuicConfig {
    /// Creates a configuration with production defaults for `node_id`.
    ///
    /// Plane 0 binds `control_port` (`9301`) and Planes 1/2 bind `data_port`
    /// (`9300`) on `0.0.0.0`, with 8 MiB socket buffers and DSCP CS6.
    #[must_use]
    pub fn new(node_id: NodeId) -> Self {
        Self {
            node_name: node_id.as_str().to_owned(),
            node_id,
            cluster_name: "quorix".to_owned(),
            cluster_uuid: ClusterUuidCell::default(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            capabilities: vec![
                "quic-v1".to_owned(),
                "wire-v1".to_owned(),
                "rkyv-v1".to_owned(),
                "3plane".to_owned(),
            ],
            bind_ip: IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED),
            control_port: DEFAULT_CONTROL_PORT,
            data_port: DEFAULT_DATA_PORT,
            advertise_ip: None,
            advertise_control_port: None,
            advertise_data_port: None,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            max_control_calls_per_peer: DEFAULT_MAX_CONTROL_CALLS_PER_PEER,
            max_bulk_calls_per_peer: DEFAULT_MAX_BULK_CALLS_PER_PEER,
            socket_buffer_bytes: DEFAULT_SOCKET_BUFFER_BYTES,
            dscp: DEFAULT_DSCP_CS6,
            control_idle_timeout: DEFAULT_CONTROL_IDLE_TIMEOUT,
            control_keep_alive_interval: Some(DEFAULT_CONTROL_KEEP_ALIVE_INTERVAL),
            search_idle_timeout: DEFAULT_PLANE_IDLE_TIMEOUT,
            bulk_idle_timeout: DEFAULT_PLANE_IDLE_TIMEOUT,
            max_concurrent_bidi_streams: DEFAULT_MAX_BIDI_STREAMS,
            stream_receive_window_bytes: DEFAULT_STREAM_RECEIVE_WINDOW_BYTES,
            connection_receive_window_bytes: DEFAULT_CONNECTION_RECEIVE_WINDOW_BYTES,
            send_window_bytes: DEFAULT_SEND_WINDOW_BYTES,
            mapping_version: 0,
            server_name: "localhost".to_owned(),
            min_wire_version: crate::negotiation::MIN_WIRE_VERSION,
            max_wire_version: crate::negotiation::MIN_WIRE_VERSION,
            feature_bits: crate::negotiation::DEFAULT_FEATURE_BITS,
            node_version: crate::negotiation::DEFAULT_NODE_VERSION,
            min_cluster_version: crate::negotiation::DEFAULT_NODE_VERSION,
            max_cluster_version: crate::negotiation::DEFAULT_NODE_VERSION,
            node_roles: vec!["voter".to_owned(), "data".to_owned()],
            active_cluster_version: crate::negotiation::DEFAULT_ACTIVE_CLUSTER_VERSION,
            upgrade_barrier: None,
        }
    }

    /// Sets the bind IP address.
    #[must_use]
    pub fn with_bind_ip(mut self, bind_ip: IpAddr) -> Self {
        self.bind_ip = bind_ip;
        self
    }

    /// Sets the Plane 0 control UDP port.
    #[must_use]
    pub fn with_control_port(mut self, port: u16) -> Self {
        self.control_port = port;
        self
    }

    /// Sets the Plane 1 & 2 data UDP port.
    #[must_use]
    pub fn with_data_port(mut self, port: u16) -> Self {
        self.data_port = port;
        self
    }

    /// Sets the requested socket buffer size (clamped to 4–16 MiB at bind time).
    #[must_use]
    pub fn with_socket_buffer_bytes(mut self, bytes: usize) -> Self {
        self.socket_buffer_bytes = bytes;
        self
    }

    /// Sets the DSCP / TOS byte applied best-effort to socket traffic.
    #[must_use]
    pub fn with_dscp(mut self, dscp: u8) -> Self {
        self.dscp = dscp;
        self
    }

    /// Sets both Plane 1 and Plane 2 idle timeouts.
    #[must_use]
    pub fn with_plane_idle_timeout(mut self, timeout: Duration) -> Self {
        self.search_idle_timeout = timeout;
        self.bulk_idle_timeout = timeout;
        self
    }

    /// Sets the Plane 1 search idle timeout.
    #[must_use]
    pub fn with_search_idle_timeout(mut self, timeout: Duration) -> Self {
        self.search_idle_timeout = timeout;
        self
    }

    /// Sets the Plane 2 bulk idle timeout.
    #[must_use]
    pub fn with_bulk_idle_timeout(mut self, timeout: Duration) -> Self {
        self.bulk_idle_timeout = timeout;
        self
    }

    /// Sets the Plane 0 control idle timeout.
    #[must_use]
    pub fn with_control_idle_timeout(mut self, timeout: Duration) -> Self {
        self.control_idle_timeout = timeout;
        self
    }

    /// Sets the cluster name advertised in handshakes.
    #[must_use]
    pub fn with_cluster_name(mut self, cluster_name: impl Into<String>) -> Self {
        self.cluster_name = cluster_name.into();
        self
    }

    /// Sets the node name advertised in handshakes.
    #[must_use]
    pub fn with_node_name(mut self, node_name: impl Into<String>) -> Self {
        self.node_name = node_name.into();
        self
    }

    /// Sets the cluster uuid known at start (empty when the node has none yet).
    #[must_use]
    pub fn with_cluster_uuid(self, cluster_uuid: impl Into<String>) -> Self {
        self.cluster_uuid.set(cluster_uuid);
        self
    }

    /// Sets the address and ports other nodes use to reach this node. `None` ports keep the
    /// bound ports.
    #[must_use]
    pub fn with_advertised(
        mut self,
        ip: IpAddr,
        control_port: Option<u16>,
        data_port: Option<u16>,
    ) -> Self {
        self.advertise_ip = Some(ip);
        self.advertise_control_port = control_port;
        self.advertise_data_port = data_port;
        self
    }

    /// Sets the time allowed to open one connection to a peer.
    #[must_use]
    pub const fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Sets the per-peer limits of concurrent control and bulk calls.
    #[must_use]
    pub const fn with_call_limits(mut self, control: usize, bulk: usize) -> Self {
        self.max_control_calls_per_peer = control;
        self.max_bulk_calls_per_peer = bulk;
        self
    }

    /// Returns the control address other nodes should use, given the bound address.
    #[must_use]
    pub fn advertised_control_addr(&self, bound: SocketAddr) -> SocketAddr {
        SocketAddr::new(
            self.advertise_ip.unwrap_or_else(|| bound.ip()),
            self.advertise_control_port.unwrap_or_else(|| bound.port()),
        )
    }

    /// Returns the data address other nodes should use, given the bound address.
    #[must_use]
    pub fn advertised_data_addr(&self, bound: SocketAddr) -> SocketAddr {
        SocketAddr::new(
            self.advertise_ip.unwrap_or_else(|| bound.ip()),
            self.advertise_data_port.unwrap_or_else(|| bound.port()),
        )
    }

    /// Sets the advertised feature capabilities.
    #[must_use]
    pub fn with_capabilities(mut self, capabilities: Vec<String>) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Sets the Plane 2 mapping version metadata.
    #[must_use]
    pub fn with_mapping_version(mut self, mapping_version: u64) -> Self {
        self.mapping_version = mapping_version;
        self
    }

    /// Sets the TLS server name used for SNI and certificate verification.
    #[must_use]
    pub fn with_server_name(mut self, server_name: impl Into<String>) -> Self {
        self.server_name = server_name.into();
        self
    }

    /// Sets the advertised wire protocol version range.
    #[must_use]
    pub const fn with_wire_version_range(mut self, min: u16, max: u16) -> Self {
        self.min_wire_version = min;
        self.max_wire_version = max;
        self
    }

    /// Sets the minimum supported wire protocol version.
    #[must_use]
    pub const fn with_min_wire_version(mut self, min: u16) -> Self {
        self.min_wire_version = min;
        self
    }

    /// Sets the maximum supported wire protocol version.
    #[must_use]
    pub const fn with_max_wire_version(mut self, max: u16) -> Self {
        self.max_wire_version = max;
        self
    }

    /// Sets the advertised feature capability bitmask.
    #[must_use]
    pub const fn with_feature_bits(mut self, feature_bits: u64) -> Self {
        self.feature_bits = feature_bits;
        self
    }

    /// Sets the binary cluster version advertised in handshakes.
    #[must_use]
    pub const fn with_node_version(mut self, node_version: u32) -> Self {
        self.node_version = node_version;
        self
    }

    /// Sets the supported cluster version range.
    #[must_use]
    pub const fn with_cluster_version_range(mut self, min: u32, max: u32) -> Self {
        self.min_cluster_version = min;
        self.max_cluster_version = max;
        self
    }

    /// Sets the minimum supported cluster version.
    #[must_use]
    pub const fn with_min_cluster_version(mut self, min: u32) -> Self {
        self.min_cluster_version = min;
        self
    }

    /// Sets the maximum supported cluster version.
    #[must_use]
    pub const fn with_max_cluster_version(mut self, max: u32) -> Self {
        self.max_cluster_version = max;
        self
    }

    /// Sets the node roles advertised in handshakes.
    #[must_use]
    pub fn with_node_roles(mut self, node_roles: Vec<String>) -> Self {
        self.node_roles = node_roles;
        self
    }

    /// Sets the active cluster version used for stale-join rejection.
    #[must_use]
    pub const fn with_active_cluster_version(mut self, active_cluster_version: u32) -> Self {
        self.active_cluster_version = active_cluster_version;
        self
    }

    /// Attaches a live cluster-wide upgrade barrier consulted during handshakes.
    #[must_use]
    pub fn with_upgrade_barrier(
        mut self,
        upgrade_barrier: Arc<crate::upgrade_barrier::ClusterUpgradeBarrier>,
    ) -> Self {
        self.upgrade_barrier = Some(upgrade_barrier);
        self
    }

    /// Returns the effective socket buffer size clamped to the 4–16 MiB range.
    #[must_use]
    pub fn effective_socket_buffer_bytes(&self) -> usize {
        self.socket_buffer_bytes
            .clamp(MIN_SOCKET_BUFFER_BYTES, MAX_SOCKET_BUFFER_BYTES)
    }
}

/// Snapshot of per-plane transport telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneStats {
    /// Live pooled QUIC connections for this plane on the local node.
    pub active_connections: u64,
    /// Application-layer frame bytes sent (including 4-byte stream length prefix).
    pub bytes_sent: u64,
    /// Application-layer frame bytes received (including 4-byte stream length prefix).
    pub bytes_recv: u64,
    /// Outbound RPCs completed on this plane.
    pub rpcs_completed: u64,
    /// Idle Plane 1 / Plane 2 connections reaped by the local pool.
    pub idle_reaps: u64,
    /// Outgoing connections that rejected a 0-RTT attempt locally.
    pub zero_rtt_rejected: u64,
    /// Plane 1 search streams cancelled via `RESET_STREAM` / `STOP_SENDING` or peer stop.
    pub streams_cancelled: u64,
    /// Plane 1 search streams aborted because their monotonic timeout budget expired.
    pub streams_timed_out: u64,
}

/// Snapshot of transport telemetry across all three planes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransportStats {
    /// Plane 0 (control / OpenRaft) statistics.
    pub control: PlaneStats,
    /// Plane 1 (search scatter-gather) statistics.
    pub search: PlaneStats,
    /// Plane 2 (bulk WAL & segment replication) statistics.
    pub bulk: PlaneStats,
}

impl TransportStats {
    /// Returns the snapshot for `plane`.
    #[must_use]
    pub const fn plane(&self, plane: Plane) -> PlaneStats {
        match plane {
            Plane::Control => self.control,
            Plane::Search => self.search,
            Plane::Bulk => self.bulk,
        }
    }
}

/// TLS policy summary asserted by tests and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsPolicy {
    /// Whether only TLS 1.3 is enabled (always `true`).
    pub tls13_only: bool,
    /// Server `max_early_data_size` (always `0`, disabling QUIC 0-RTT).
    pub server_max_early_data_size: u32,
    /// Client `enable_early_data` (always `false`, disabling 0-RTT).
    pub client_enable_early_data: bool,
}

impl TlsPolicy {
    /// Strict TLS 1.3-only, 0-RTT disabled policy applied to every plane.
    pub const STRICT_TLS13_NO_0RTT: Self = Self {
        tls13_only: true,
        server_max_early_data_size: 0,
        client_enable_early_data: false,
    };
}

/// TLS 1.3 certificate configuration for QUIC endpoints and clients.
///
/// Every derived rustls configuration hard-codes TLS 1.3 only and explicitly
/// disables QUIC 0-RTT (`max_early_data_size = 0`, `enable_early_data = false`).
pub struct QuicTlsConfig {
    cert_chain: Vec<CertificateDer<'static>>,
    private_key: PrivateKeyDer<'static>,
    roots: RootCertStore,
    server_name: String,
    hot_certs: Arc<HotReloadTransportCerts>,
    mtls_allowlist: Option<TransportDnAllowlist>,
    accept_any_peer: bool,
}

impl Clone for QuicTlsConfig {
    fn clone(&self) -> Self {
        Self {
            cert_chain: self.cert_chain.clone(),
            private_key: self.private_key.clone_key(),
            roots: self.roots.clone(),
            server_name: self.server_name.clone(),
            hot_certs: Arc::clone(&self.hot_certs),
            mtls_allowlist: self.mtls_allowlist.clone(),
            accept_any_peer: self.accept_any_peer,
        }
    }
}

impl std::fmt::Debug for QuicTlsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuicTlsConfig")
            .field("cert_chain_len", &self.cert_chain.len())
            .field("roots_len", &self.roots.roots.len())
            .field("server_name", &self.server_name)
            .field("mtls_enabled", &self.mtls_allowlist.is_some())
            .field("accept_any_peer", &self.accept_any_peer)
            .field("cert_generation", &self.hot_certs.generation())
            .finish_non_exhaustive()
    }
}

fn tls_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Internal {
        reason: reason.into(),
        caused_by: None,
    }
}

#[allow(deprecated)] // Workspace QUIC stack uses the *ring* provider (no aws-lc-rs dependency).
fn ring_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

impl QuicTlsConfig {
    /// Builds TLS configuration from PEM-encoded server certificate chain,
    /// PKCS#8/PKCS#1/SEC1 private key, and trusted root CA certificate(s).
    pub fn from_pem(
        cert_chain_pem: &[u8],
        private_key_pem: &[u8],
        root_ca_pem: &[u8],
        server_name: impl Into<String>,
    ) -> QuorixResult<Self> {
        let cert_chain = CertificateDer::pem_slice_iter(cert_chain_pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| tls_error(format!("invalid certificate PEM: {err}")))?;
        if cert_chain.is_empty() {
            return Err(tls_error(
                "certificate PEM contained no CERTIFICATE sections",
            ));
        }
        let private_key = PrivateKeyDer::from_pem_slice(private_key_pem)
            .map_err(|err| tls_error(format!("invalid private key PEM: {err}")))?;
        let ca_certs = CertificateDer::pem_slice_iter(root_ca_pem)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| tls_error(format!("invalid root CA PEM: {err}")))?;
        let mut roots = RootCertStore::empty();
        let (valid, invalid) = roots.add_parsable_certificates(ca_certs);
        if valid == 0 {
            return Err(tls_error(format!(
                "root CA PEM contained no usable certificates ({invalid} invalid)"
            )));
        }
        let server_name = server_name.into();
        if server_name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "TLS server_name cannot be empty".to_owned(),
            });
        }
        let hot_certs = Arc::new(HotReloadTransportCerts::from_der(
            cert_chain.clone(),
            private_key.clone_key(),
        )?);
        Ok(Self {
            cert_chain,
            private_key,
            roots,
            server_name,
            hot_certs,
            mtls_allowlist: None,
            accept_any_peer: false,
        })
    }

    /// Builds the explicit "no TLS files configured" mode: this node makes its own self-signed
    /// certificate and accepts the certificate of any peer. Traffic is encrypted but peers are
    /// not authenticated. The caller must choose this mode deliberately; it is never a fallback.
    pub fn self_signed_accept_any_peer(server_name: impl Into<String>) -> QuorixResult<Self> {
        use rcgen::{CertificateParams, DistinguishedName, DnType, KeyPair};

        let server_name = server_name.into();
        if server_name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "TLS server_name cannot be empty".to_owned(),
            });
        }
        let certgen =
            |err: rcgen::Error| tls_error(format!("self-signed certificate failed: {err}"));
        let key = KeyPair::generate().map_err(certgen)?;
        let mut names = vec![server_name.clone()];
        if server_name != "localhost" {
            names.push("localhost".to_owned());
        }
        let mut params = CertificateParams::new(names).map_err(certgen)?;
        let mut dn = DistinguishedName::new();
        dn.push(DnType::CommonName, "quorix node");
        params.distinguished_name = dn;
        let cert = params.self_signed(&key).map_err(certgen)?;
        let cert_chain = vec![cert.der().clone()];
        let private_key = PrivateKeyDer::Pkcs8(key.serialize_der().into());
        let hot_certs = Arc::new(HotReloadTransportCerts::from_der(
            cert_chain.clone(),
            private_key.clone_key(),
        )?);
        Ok(Self {
            cert_chain,
            private_key,
            roots: RootCertStore::empty(),
            server_name,
            hot_certs,
            mtls_allowlist: None,
            accept_any_peer: true,
        })
    }

    /// Returns `true` when this node accepts the certificate of any peer.
    #[must_use]
    pub const fn accepts_any_peer(&self) -> bool {
        self.accept_any_peer
    }

    /// Builds a mandatory mTLS configuration enforcing CA chain + `allowlist` DN/SAN matching
    /// on both server and client handshakes across all 3 planes.
    pub fn from_pem_mtls(
        cert_chain_pem: &[u8],
        private_key_pem: &[u8],
        root_ca_pem: &[u8],
        server_name: impl Into<String>,
        allowlist: TransportDnAllowlist,
    ) -> QuorixResult<Self> {
        let cfg = Self::from_pem(cert_chain_pem, private_key_pem, root_ca_pem, server_name)?;
        Ok(cfg.with_mtls_allowlist(allowlist))
    }

    /// Enables mandatory mTLS with the given `nodes_dn` allowlist.
    #[must_use]
    pub fn with_mtls_allowlist(mut self, allowlist: TransportDnAllowlist) -> Self {
        self.mtls_allowlist = Some(allowlist);
        self
    }

    /// Returns the shared [`HotReloadTransportCerts`] resolver.
    #[must_use]
    pub const fn hot_certs(&self) -> &Arc<HotReloadTransportCerts> {
        &self.hot_certs
    }

    /// Returns `true` when mandatory mTLS with DN/SAN allowlist verification is enabled.
    #[must_use]
    pub const fn mtls_enabled(&self) -> bool {
        self.mtls_allowlist.is_some()
    }

    /// Returns the configured TLS server name used for SNI and verification.
    #[must_use]
    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Returns the enforced TLS policy (TLS 1.3 only, 0-RTT disabled).
    #[must_use]
    pub const fn policy(&self) -> TlsPolicy {
        TlsPolicy::STRICT_TLS13_NO_0RTT
    }

    /// Builds a rustls server configuration restricted to TLS 1.3 with 0-RTT
    /// explicitly disabled (`max_early_data_size = 0`).
    pub fn build_server_config(
        &self,
        alpn_protocols: &[&[u8]],
    ) -> QuorixResult<rustls::ServerConfig> {
        let provider = ring_crypto_provider();
        let builder = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|err| tls_error(format!("failed to enable TLS 1.3 only: {err}")))?;
        let mut config = if let Some(allowlist) = &self.mtls_allowlist {
            let verifier = Arc::new(AllowlistClientCertVerifier::build(
                Arc::new(self.roots.clone()),
                provider,
                allowlist.clone(),
            )?);
            builder
                .with_client_cert_verifier(verifier)
                .with_cert_resolver(
                    Arc::clone(&self.hot_certs) as Arc<dyn rustls::server::ResolvesServerCert>
                )
        } else {
            builder.with_no_client_auth().with_cert_resolver(
                Arc::clone(&self.hot_certs) as Arc<dyn rustls::server::ResolvesServerCert>
            )
        };
        config.alpn_protocols = alpn_protocols.iter().map(|p| (*p).to_vec()).collect();
        config.max_early_data_size = 0;
        Ok(config)
    }

    /// Builds a rustls client configuration restricted to TLS 1.3 with 0-RTT
    /// explicitly disabled (`enable_early_data = false`).
    pub fn build_client_config(
        &self,
        alpn_protocols: &[&[u8]],
    ) -> QuorixResult<rustls::ClientConfig> {
        let provider = ring_crypto_provider();
        let builder = rustls::ClientConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|err| tls_error(format!("failed to enable TLS 1.3 only: {err}")))?;
        let mut config = if let Some(allowlist) = &self.mtls_allowlist {
            let verifier = Arc::new(AllowlistServerCertVerifier::build(
                Arc::new(self.roots.clone()),
                provider,
                allowlist.clone(),
            )?);
            builder
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_client_cert_resolver(
                    Arc::clone(&self.hot_certs) as Arc<dyn rustls::client::ResolvesClientCert>
                )
        } else if self.accept_any_peer {
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(
                    crate::mtls::AcceptAnyServerCertVerifier::new(provider),
                ))
                .with_no_client_auth()
        } else {
            builder
                .with_root_certificates(self.roots.clone())
                .with_no_client_auth()
        };
        config.alpn_protocols = alpn_protocols.iter().map(|p| (*p).to_vec()).collect();
        config.enable_early_data = false;
        Ok(config)
    }
}

/// Ephemeral self-signed certificate helpers for loopback cluster tests.
pub mod test_support {
    use quorix_common::{QuorixError, QuorixResult};
    use rcgen::{
        BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose,
        IsCa, Issuer, KeyPair, KeyUsagePurpose,
    };

    use super::QuicTlsConfig;

    /// PEM-encoded ephemeral CA and leaf certificate material.
    #[derive(Debug, Clone)]
    pub struct LoopbackCertificates {
        /// PEM-encoded self-signed CA certificate.
        pub ca_pem: String,
        /// PEM-encoded leaf server certificate (SANs: `localhost`, `127.0.0.1`, `quorix`).
        pub server_cert_pem: String,
        /// PEM-encoded leaf server private key.
        pub server_key_pem: String,
    }

    fn certgen_error(err: impl std::fmt::Display) -> QuorixError {
        QuorixError::Internal {
            reason: format!("ephemeral certificate generation failed: {err}"),
            caused_by: None,
        }
    }

    /// Generates a fresh ephemeral CA and leaf certificate for loopback tests.
    pub fn generate_loopback_certificates() -> QuorixResult<LoopbackCertificates> {
        let ca_key = KeyPair::generate().map_err(certgen_error)?;
        let mut ca_params = CertificateParams::new(Vec::new()).map_err(certgen_error)?;
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let mut ca_dn = DistinguishedName::new();
        ca_dn.push(DnType::CommonName, "quorix loopback test CA");
        ca_params.distinguished_name = ca_dn;
        let ca_cert = ca_params.self_signed(&ca_key).map_err(certgen_error)?;

        let leaf_key = KeyPair::generate().map_err(certgen_error)?;
        let mut leaf_params = CertificateParams::new(vec![
            "localhost".to_owned(),
            "127.0.0.1".to_owned(),
            "quorix".to_owned(),
        ])
        .map_err(certgen_error)?;
        leaf_params.is_ca = IsCa::NoCa;
        leaf_params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let mut leaf_dn = DistinguishedName::new();
        leaf_dn.push(DnType::CommonName, "quorix loopback test node");
        leaf_params.distinguished_name = leaf_dn;
        let issuer = Issuer::new(ca_params, &ca_key);
        let leaf_cert = leaf_params
            .signed_by(&leaf_key, &issuer)
            .map_err(certgen_error)?;

        Ok(LoopbackCertificates {
            ca_pem: ca_cert.pem(),
            server_cert_pem: leaf_cert.pem(),
            server_key_pem: leaf_key.serialize_pem(),
        })
    }

    /// Builds a [`QuicTlsConfig`] from fresh ephemeral loopback certificates
    /// valid for `localhost`, `127.0.0.1`, and `quorix`.
    pub fn loopback_tls_config() -> QuorixResult<QuicTlsConfig> {
        let certs = generate_loopback_certificates()?;
        QuicTlsConfig::from_pem(
            certs.server_cert_pem.as_bytes(),
            certs.server_key_pem.as_bytes(),
            certs.ca_pem.as_bytes(),
            "localhost",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_match_quic_plane_contract() {
        let node = NodeId::new("node-a").expect("node id");
        let config = QuicConfig::new(node);
        assert_eq!(config.control_port, 9301);
        assert_eq!(config.data_port, 9300);
        assert_eq!(config.socket_buffer_bytes, 8 * 1024 * 1024);
        assert_eq!(config.dscp, 0xC0);
        assert_eq!(config.effective_socket_buffer_bytes(), 8 * 1024 * 1024);
        assert_eq!(
            QuicConfig::new(NodeId::new("n").expect("id"))
                .with_socket_buffer_bytes(1024)
                .effective_socket_buffer_bytes(),
            MIN_SOCKET_BUFFER_BYTES
        );
        assert_eq!(
            QuicConfig::new(NodeId::new("n").expect("id"))
                .with_socket_buffer_bytes(usize::MAX)
                .effective_socket_buffer_bytes(),
            MAX_SOCKET_BUFFER_BYTES
        );
        assert_eq!(CONTROL_ALPN, b"quorix-p0/1");
        assert_eq!(SEARCH_ALPN, b"quorix-p1/1");
        assert_eq!(BULK_ALPN, b"quorix-p2/1");
        assert_eq!(SEGMENT_CHUNK_BYTES, 64 * 1024);
    }
}
