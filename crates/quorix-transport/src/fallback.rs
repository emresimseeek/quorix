//! Transport mode selection and automatic UDP/QUIC -> TCP+TLS 1.3 fallback.
//!
//! [`AdaptiveTransport`] implements [`QuorixNetwork`] and dispatches per peer:
//! in [`TransportMode::AutoFallback`] it probes QUIC reachability on Plane 0 with
//! a short configurable timeout, selects QUIC when reachable, and otherwise falls
//! back cleanly to the 3-plane [`TcpTransport`].

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{BoxFuture, NodeId, QuorixError, QuorixResult};

use crate::config::{CONTROL_ALPN, Plane, QuicConfig, QuicTlsConfig};
use crate::network::{PeerCapabilities, QuorixNetwork, SearchStreamReceiver, SegmentChunkStream};
use crate::node_call::{CallAttemptError, NodeCallError, NodeCallRequest, NodeCallResponse};
use crate::proto_codec::{SegmentFetchRequest, TransportSearchRequest};
use crate::quic::{QuicServerHandler, QuicTransport};
use crate::rkyv_codec::BulkWalBatch;
use crate::tcp::TcpTransport;
use crate::wire::TransportFrame;

/// Transport selection mode for [`AdaptiveTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransportMode {
    /// Always use the 3-plane QUIC transport.
    QuicOnly,
    /// Always use the 3-plane TCP+TLS 1.3 multiplexed transport.
    TcpOnly,
    /// Probe QUIC reachability and fall back to TCP+TLS 1.3 when unavailable.
    AutoFallback,
}

impl TransportMode {
    /// Returns `true` when this mode binds/uses the QUIC transport.
    #[must_use]
    pub const fn uses_quic(self) -> bool {
        matches!(self, Self::QuicOnly | Self::AutoFallback)
    }

    /// Returns `true` when this mode binds/uses the TCP+TLS transport.
    #[must_use]
    pub const fn uses_tcp(self) -> bool {
        matches!(self, Self::TcpOnly | Self::AutoFallback)
    }
}

/// The transport selected for a peer by [`AdaptiveTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SelectedTransport {
    /// QUIC over UDP.
    Quic,
    /// Stream-multiplexed TCP+TLS 1.3.
    Tcp,
}

/// Default QUIC reachability probe timeout used by [`TransportMode::AutoFallback`].
pub const DEFAULT_FALLBACK_PROBE_TIMEOUT: Duration = Duration::from_millis(250);

/// Adaptive 3-plane transport selector with UDP/QUIC -> TCP+TLS 1.3 fallback.
pub struct AdaptiveTransport {
    mode: TransportMode,
    quic: Option<Arc<QuicTransport>>,
    tcp: Option<Arc<TcpTransport>>,
    probe_timeout: Duration,
    selected: Mutex<HashMap<NodeId, SelectedTransport>>,
    stopped: AtomicBool,
}

impl std::fmt::Debug for AdaptiveTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdaptiveTransport")
            .field("mode", &self.mode)
            .field("probe_timeout", &self.probe_timeout)
            .field("has_quic", &self.quic.is_some())
            .field("has_tcp", &self.tcp.is_some())
            .finish_non_exhaustive()
    }
}

impl AdaptiveTransport {
    /// Binds the transport(s) required by `mode` and returns the adaptive selector.
    ///
    /// In [`TransportMode::AutoFallback`] both QUIC and TCP+TLS listeners are bound
    /// on the same numeric control/data ports (UDP and TCP are independent stacks);
    /// when `control_port`/`data_port` are `0`, the TCP listeners reuse the
    /// ephemeral ports assigned to the QUIC endpoints.
    pub async fn bind(
        config: QuicConfig,
        tls: QuicTlsConfig,
        handler: Arc<dyn QuicServerHandler>,
        mode: TransportMode,
    ) -> QuorixResult<Arc<Self>> {
        Self::bind_with_probe_timeout(config, tls, handler, mode, DEFAULT_FALLBACK_PROBE_TIMEOUT)
            .await
    }

    /// Like [`Self::bind`] with an explicit QUIC reachability probe timeout.
    pub async fn bind_with_probe_timeout(
        config: QuicConfig,
        tls: QuicTlsConfig,
        handler: Arc<dyn QuicServerHandler>,
        mode: TransportMode,
        probe_timeout: Duration,
    ) -> QuorixResult<Arc<Self>> {
        match mode {
            TransportMode::QuicOnly => {
                let quic = QuicTransport::bind(config, tls, handler).await?;
                Ok(Arc::new(Self {
                    mode,
                    quic: Some(quic),
                    tcp: None,
                    probe_timeout,
                    selected: Mutex::new(HashMap::new()),
                    stopped: AtomicBool::new(false),
                }))
            }
            TransportMode::TcpOnly => {
                let tcp = TcpTransport::bind(config, tls, handler).await?;
                Ok(Arc::new(Self {
                    mode,
                    quic: None,
                    tcp: Some(tcp),
                    probe_timeout,
                    selected: Mutex::new(HashMap::new()),
                    stopped: AtomicBool::new(false),
                }))
            }
            TransportMode::AutoFallback => {
                let (quic, tcp) = bind_shared_ports(config, tls, handler).await?;
                Ok(Arc::new(Self {
                    mode,
                    quic: Some(quic),
                    tcp: Some(tcp),
                    probe_timeout,
                    selected: Mutex::new(HashMap::new()),
                    stopped: AtomicBool::new(false),
                }))
            }
        }
    }

    /// Builds an adaptive selector from already-bound transports.
    ///
    /// `QuicOnly` requires `quic`; `TcpOnly` requires `tcp`; `AutoFallback`
    /// requires both.
    pub fn from_transports(
        mode: TransportMode,
        quic: Option<Arc<QuicTransport>>,
        tcp: Option<Arc<TcpTransport>>,
        probe_timeout: Duration,
    ) -> QuorixResult<Arc<Self>> {
        match mode {
            TransportMode::QuicOnly if quic.is_none() => Err(QuorixError::IllegalArgument {
                reason: "QuicOnly requires a QUIC transport".to_owned(),
            }),
            TransportMode::TcpOnly if tcp.is_none() => Err(QuorixError::IllegalArgument {
                reason: "TcpOnly requires a TCP+TLS transport".to_owned(),
            }),
            TransportMode::AutoFallback if quic.is_none() || tcp.is_none() => {
                Err(QuorixError::IllegalArgument {
                    reason: "AutoFallback requires both QUIC and TCP+TLS transports".to_owned(),
                })
            }
            _ => Ok(Arc::new(Self {
                mode,
                quic,
                tcp,
                probe_timeout,
                selected: Mutex::new(HashMap::new()),
                stopped: AtomicBool::new(false),
            })),
        }
    }

    /// Returns the configured transport mode.
    #[must_use]
    pub const fn mode(&self) -> TransportMode {
        self.mode
    }

    /// Alias for [`Self::mode`].
    #[must_use]
    pub const fn kind(&self) -> TransportMode {
        self.mode
    }

    /// Returns the QUIC reachability probe timeout.
    #[must_use]
    pub const fn probe_timeout(&self) -> Duration {
        self.probe_timeout
    }

    /// Returns the underlying QUIC transport, if bound.
    #[must_use]
    pub fn quic(&self) -> Option<&Arc<QuicTransport>> {
        self.quic.as_ref()
    }

    /// Returns the underlying TCP+TLS transport, if bound.
    #[must_use]
    pub fn tcp(&self) -> Option<&Arc<TcpTransport>> {
        self.tcp.as_ref()
    }

    /// Returns the shared hot-reloadable transport certificate resolver (identical on QUIC and TCP).
    #[must_use]
    pub fn hot_certs(&self) -> Option<&Arc<crate::mtls::HotReloadTransportCerts>> {
        self.quic
            .as_ref()
            .map(|q| q.hot_certs())
            .or_else(|| self.tcp.as_ref().map(|t| t.hot_certs()))
    }

    /// Returns the bound control address shared by the active transport(s).
    ///
    /// In `AutoFallback` mode the TCP and QUIC control listeners share the same
    /// numeric port, so this address is valid for both.
    #[must_use]
    pub fn control_addr(&self) -> SocketAddr {
        if let Some(quic) = &self.quic {
            quic.control_addr()
        } else if let Some(tcp) = &self.tcp {
            tcp.control_addr()
        } else {
            unreachable!("adaptive transport always has at least one transport")
        }
    }

    /// Returns the bound data address shared by the active transport(s).
    #[must_use]
    pub fn data_addr(&self) -> SocketAddr {
        if let Some(quic) = &self.quic {
            quic.data_addr()
        } else if let Some(tcp) = &self.tcp {
            tcp.data_addr()
        } else {
            unreachable!("adaptive transport always has at least one transport")
        }
    }

    /// Registers the same control/data addresses on both bound transports.
    pub fn register_peer(&self, peer: NodeId, control_addr: SocketAddr, data_addr: SocketAddr) {
        if let Some(quic) = &self.quic {
            quic.register_peer(peer.clone(), control_addr, data_addr);
        }
        if let Some(tcp) = &self.tcp {
            tcp.register_peer(peer.clone(), control_addr, data_addr);
        }
        self.clear_selection(&peer);
    }

    /// Registers distinct QUIC UDP and TCP+TLS control/data addresses for a peer.
    pub fn register_peer_endpoints(
        &self,
        peer: NodeId,
        quic_control: SocketAddr,
        quic_data: SocketAddr,
        tcp_control: SocketAddr,
        tcp_data: SocketAddr,
    ) {
        if let Some(quic) = &self.quic {
            quic.register_peer(peer.clone(), quic_control, quic_data);
        }
        if let Some(tcp) = &self.tcp {
            tcp.register_peer(peer.clone(), tcp_control, tcp_data);
        }
        self.clear_selection(&peer);
    }

    /// Closes the data connections to a peer that restarted on both QUIC and TCP.
    pub async fn drop_data_connections(&self, peer: &NodeId) {
        if let Some(quic) = &self.quic {
            quic.drop_data_connections(peer).await;
        }
        if let Some(tcp) = &self.tcp {
            tcp.drop_data_connections(peer).await;
        }
    }

    /// Closes data connections to `peer` on both QUIC and TCP unless a probe on the existing
    /// bulk connection confirms it already speaks to the expected process.
    pub async fn drop_data_connections_unless(
        &self,
        peer: &NodeId,
        method: &str,
        timeout: Duration,
        keep: impl Fn(&[u8]) -> bool + Send + Sync,
    ) {
        if let Some(quic) = &self.quic {
            quic.drop_data_connections_unless(peer, method, timeout, &keep)
                .await;
        }
        if let Some(tcp) = &self.tcp {
            tcp.drop_data_connections_unless(peer, method, timeout, &keep)
                .await;
        }
    }

    /// Closes search connections and probes both control and bulk connections to `peer` on both
    /// QUIC and TCP, closing any that are dead or do not match the expected process.
    pub async fn drop_connections_unless(
        &self,
        peer: &NodeId,
        method: &str,
        timeout: Duration,
        keep: impl Fn(&[u8]) -> bool + Send + Sync,
    ) {
        if let Some(quic) = &self.quic {
            quic.drop_connections_unless(peer, method, timeout, &keep)
                .await;
        }
        if let Some(tcp) = &self.tcp {
            tcp.drop_connections_unless(peer, method, timeout, &keep)
                .await;
        }
    }

    /// Forgets a peer on both transports.
    pub fn remove_peer(&self, peer: &NodeId) {
        if let Some(quic) = &self.quic {
            quic.remove_peer(peer);
        }
        if let Some(tcp) = &self.tcp {
            tcp.remove_peer(peer);
        }
        self.clear_selection(peer);
    }

    /// Returns the control address other nodes should use to reach this node.
    #[must_use]
    pub fn advertised_control_addr(&self) -> SocketAddr {
        if let Some(quic) = &self.quic {
            quic.advertised_control_addr()
        } else if let Some(tcp) = &self.tcp {
            tcp.advertised_control_addr()
        } else {
            unreachable!("adaptive transport always has at least one transport")
        }
    }

    /// Returns the data address other nodes should use to reach this node.
    #[must_use]
    pub fn advertised_data_addr(&self) -> SocketAddr {
        if let Some(quic) = &self.quic {
            quic.advertised_data_addr()
        } else if let Some(tcp) = &self.tcp {
            tcp.advertised_data_addr()
        } else {
            unreachable!("adaptive transport always has at least one transport")
        }
    }

    /// Sets the cluster uuid this node sends in handshakes and calls.
    pub fn set_cluster_uuid(&self, cluster_uuid: &str) {
        if let Some(quic) = &self.quic {
            quic.set_cluster_uuid(cluster_uuid);
        }
        if let Some(tcp) = &self.tcp {
            tcp.set_cluster_uuid(cluster_uuid);
        }
    }

    fn clear_selection(&self, peer: &NodeId) {
        self.selected
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(peer);
    }

    fn set_selected(&self, peer: &NodeId, transport: SelectedTransport) {
        self.selected
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(peer.clone(), transport);
    }

    /// Returns aggregate telemetry from the active transport.
    ///
    /// In `AutoFallback` mode this returns the QUIC transport snapshot; use
    /// [`Self::quic`] / [`Self::tcp`] to inspect each transport independently.
    #[must_use]
    pub fn stats(&self) -> crate::config::TransportStats {
        if let Some(quic) = &self.quic {
            quic.stats()
        } else if let Some(tcp) = &self.tcp {
            tcp.stats()
        } else {
            unreachable!("adaptive transport always has at least one transport")
        }
    }

    /// Alias for [`Self::selected_transport`].
    #[must_use]
    pub fn selected(&self, peer: &NodeId) -> Option<SelectedTransport> {
        self.selected_transport(peer)
    }

    /// Returns the cached transport selection for `peer`, if already probed.
    #[must_use]
    pub fn selected_transport(&self, peer: &NodeId) -> Option<SelectedTransport> {
        match self.mode {
            TransportMode::QuicOnly => Some(SelectedTransport::Quic),
            TransportMode::TcpOnly => Some(SelectedTransport::Tcp),
            TransportMode::AutoFallback => self
                .selected
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(peer)
                .copied(),
        }
    }

    /// Probes QUIC reachability (in `AutoFallback`) and returns the selected transport.
    pub async fn probe_and_select(&self, peer: &NodeId) -> QuorixResult<SelectedTransport> {
        self.selected_for(peer).await
    }

    async fn selected_for(&self, peer: &NodeId) -> QuorixResult<SelectedTransport> {
        match self.mode {
            TransportMode::QuicOnly => Ok(SelectedTransport::Quic),
            TransportMode::TcpOnly => Ok(SelectedTransport::Tcp),
            TransportMode::AutoFallback => {
                if let Some(selected) = self
                    .selected
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(peer)
                    .copied()
                {
                    return Ok(selected);
                }
                let quic = self.quic.as_ref().ok_or_else(|| QuorixError::Internal {
                    reason: "AutoFallback transport is missing its QUIC transport".to_owned(),
                    caused_by: None,
                })?;
                let probe = tokio::time::timeout(
                    self.probe_timeout,
                    quic.probe_alpn(peer.clone(), Plane::Control),
                )
                .await;
                let selected = match probe {
                    Ok(Ok(alpn)) if alpn == CONTROL_ALPN => SelectedTransport::Quic,
                    _ => SelectedTransport::Tcp,
                };
                self.set_selected(peer, selected);
                Ok(selected)
            }
        }
    }

    fn should_fallback(&self, selected: SelectedTransport, err: &QuorixError) -> bool {
        self.mode == TransportMode::AutoFallback
            && selected == SelectedTransport::Quic
            && self.tcp.is_some()
            && matches!(
                err,
                QuorixError::Io { .. }
                    | QuorixError::Timeout { .. }
                    | QuorixError::ServiceUnavailable { .. }
            )
    }

    fn missing_transport_error(&self, transport: SelectedTransport) -> QuorixError {
        QuorixError::Internal {
            reason: format!(
                "{transport:?} transport is not bound for mode {:?}",
                self.mode
            ),
            caused_by: None,
        }
    }

    /// Returns `true` once [`Self::shutdown`] has started.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Closes underlying transports and accept loops concurrently so TCP+TLS does not keep
    /// accepting fallback connections while QUIC waits in its close timeout.
    pub async fn shutdown(&self) {
        self.stopped.store(true, Ordering::Release);
        match (&self.quic, &self.tcp) {
            (Some(quic), Some(tcp)) => {
                tokio::join!(tcp.shutdown(), quic.shutdown());
            }
            (Some(quic), None) => quic.shutdown().await,
            (None, Some(tcp)) => tcp.shutdown().await,
            (None, None) => {}
        }
    }
}

impl QuorixNetwork for AdaptiveTransport {
    fn node_call(
        &self,
        peer: NodeId,
        request: NodeCallRequest,
    ) -> BoxFuture<'_, Result<NodeCallResponse, NodeCallError>> {
        Box::pin(async move {
            if self.stopped.load(Ordering::Acquire) {
                return Err(NodeCallError::unreachable("transport is shutting down"));
            }
            let selected = self
                .selected_for(&peer)
                .await
                .map_err(|err| NodeCallError::from_quorix(&err, false))?;
            let first = match selected {
                SelectedTransport::Quic => match &self.quic {
                    Some(quic) => quic.node_call_attempt(peer.clone(), request).await,
                    None => {
                        return Err(NodeCallError::from_quorix(
                            &self.missing_transport_error(selected),
                            false,
                        ));
                    }
                },
                SelectedTransport::Tcp => match &self.tcp {
                    Some(tcp) => tcp.node_call_attempt(peer.clone(), request).await,
                    None => {
                        return Err(NodeCallError::from_quorix(
                            &self.missing_transport_error(selected),
                            false,
                        ));
                    }
                },
            };
            let CallAttemptError { error, request } = match first {
                Ok(response) => return Ok(response),
                Err(attempt) => attempt,
            };
            // The call is repeated only when the request never left this node and the transport
            // is not shutting down. A request that may have been executed is never sent a second
            // time.
            if let Some(request) = request
                && !self.stopped.load(Ordering::Acquire)
                && !error.may_have_executed
                && error.is_unreachable()
                && self.mode == TransportMode::AutoFallback
                && selected == SelectedTransport::Quic
                && let Some(tcp) = &self.tcp
            {
                self.set_selected(&peer, SelectedTransport::Tcp);
                return tcp
                    .node_call_attempt(peer, *request)
                    .await
                    .map_err(|attempt| attempt.error);
            }
            Err(error)
        })
    }

    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>> {
        Box::pin(async move {
            let selected = self.selected_for(&peer).await?;
            let result = match selected {
                SelectedTransport::Quic => match &self.quic {
                    Some(quic) => quic.peer_capabilities(peer.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
                SelectedTransport::Tcp => match &self.tcp {
                    Some(tcp) => tcp.peer_capabilities(peer.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
            };
            if let Err(err) = &result
                && self.should_fallback(selected, err)
                && let Some(tcp) = &self.tcp
            {
                self.set_selected(&peer, SelectedTransport::Tcp);
                return tcp.peer_capabilities(peer).await;
            }
            result
        })
    }

    fn send_control(
        &self,
        peer: NodeId,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let selected = self.selected_for(&peer).await?;
            let result = match selected {
                SelectedTransport::Quic => match &self.quic {
                    Some(quic) => quic.send_control(peer.clone(), frame.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
                SelectedTransport::Tcp => match &self.tcp {
                    Some(tcp) => tcp.send_control(peer.clone(), frame.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
            };
            if let Err(err) = &result
                && self.should_fallback(selected, err)
                && let Some(tcp) = &self.tcp
            {
                self.set_selected(&peer, SelectedTransport::Tcp);
                return tcp.send_control(peer, frame).await;
            }
            result
        })
    }

    fn send_bulk_wal(
        &self,
        peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let selected = self.selected_for(&peer).await?;
            let result = match selected {
                SelectedTransport::Quic => match &self.quic {
                    Some(quic) => quic.send_bulk_wal(peer.clone(), batch.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
                SelectedTransport::Tcp => match &self.tcp {
                    Some(tcp) => tcp.send_bulk_wal(peer.clone(), batch.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
            };
            if let Err(err) = &result
                && self.should_fallback(selected, err)
                && let Some(tcp) = &self.tcp
            {
                self.set_selected(&peer, SelectedTransport::Tcp);
                return tcp.send_bulk_wal(peer, batch).await;
            }
            result
        })
    }

    fn open_search_stream(
        &self,
        peer: NodeId,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            let selected = self.selected_for(&peer).await?;
            let result = match selected {
                SelectedTransport::Quic => match &self.quic {
                    Some(quic) => quic.open_search_stream(peer.clone(), req.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
                SelectedTransport::Tcp => match &self.tcp {
                    Some(tcp) => tcp.open_search_stream(peer.clone(), req.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
            };
            if let Err(err) = &result
                && self.should_fallback(selected, err)
                && let Some(tcp) = &self.tcp
            {
                self.set_selected(&peer, SelectedTransport::Tcp);
                return tcp.open_search_stream(peer, req).await;
            }
            result
        })
    }

    fn fetch_segment_chunks(
        &self,
        peer: NodeId,
        req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        Box::pin(async move {
            let selected = self.selected_for(&peer).await?;
            let result = match selected {
                SelectedTransport::Quic => match &self.quic {
                    Some(quic) => quic.fetch_segment_chunks(peer.clone(), req.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
                SelectedTransport::Tcp => match &self.tcp {
                    Some(tcp) => tcp.fetch_segment_chunks(peer.clone(), req.clone()).await,
                    None => Err(self.missing_transport_error(selected)),
                },
            };
            if let Err(err) = &result
                && self.should_fallback(selected, err)
                && let Some(tcp) = &self.tcp
            {
                self.set_selected(&peer, SelectedTransport::Tcp);
                return tcp.fetch_segment_chunks(peer, req).await;
            }
            result
        })
    }
}

/// Compile-time assertion that [`AdaptiveTransport`] satisfies the `dyn` boundary.
const _: fn(Arc<dyn QuorixNetwork>) = |_| {};

/// Binds QUIC and TCP to the same port numbers. A port number that the system picks for UDP can
/// be in use for TCP, so with system-chosen ports other numbers are tried.
async fn bind_shared_ports(
    config: QuicConfig,
    tls: QuicTlsConfig,
    handler: Arc<dyn QuicServerHandler>,
) -> QuorixResult<(Arc<QuicTransport>, Arc<TcpTransport>)> {
    const ATTEMPTS: usize = 16;
    let system_chosen = config.control_port == 0 || config.data_port == 0;
    let mut attempt = 1;
    loop {
        let quic = QuicTransport::bind(config.clone(), tls.clone(), Arc::clone(&handler)).await?;
        let tcp_config = config
            .clone()
            .with_control_port(quic.control_addr().port())
            .with_data_port(quic.data_addr().port());
        match TcpTransport::bind(tcp_config, tls.clone(), Arc::clone(&handler)).await {
            Ok(tcp) => return Ok((quic, tcp)),
            Err(err) => {
                quic.shutdown().await;
                if !system_chosen || attempt == ATTEMPTS {
                    return Err(err);
                }
                attempt += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_mode_capabilities() {
        assert!(TransportMode::QuicOnly.uses_quic());
        assert!(!TransportMode::QuicOnly.uses_tcp());
        assert!(!TransportMode::TcpOnly.uses_quic());
        assert!(TransportMode::TcpOnly.uses_tcp());
        assert!(TransportMode::AutoFallback.uses_quic());
        assert!(TransportMode::AutoFallback.uses_tcp());
        assert_eq!(DEFAULT_FALLBACK_PROBE_TIMEOUT, Duration::from_millis(250));
    }

    #[test]
    fn from_transports_validates_required_transports() {
        assert!(
            AdaptiveTransport::from_transports(
                TransportMode::QuicOnly,
                None,
                None,
                Duration::from_millis(10)
            )
            .is_err()
        );
        assert!(
            AdaptiveTransport::from_transports(
                TransportMode::TcpOnly,
                None,
                None,
                Duration::from_millis(10)
            )
            .is_err()
        );
        assert!(
            AdaptiveTransport::from_transports(
                TransportMode::AutoFallback,
                None,
                None,
                Duration::from_millis(10)
            )
            .is_err()
        );
    }
}
