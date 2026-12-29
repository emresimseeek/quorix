//! 3-plane QUIC transport over Quinn + Rustls TLS 1.3 with 0-RTT disabled.
//!
//! * **Plane 0 (control / OpenRaft)** binds its own UDP socket and dedicated
//!   [`quinn::Endpoint`] on `control_port`, requests 8 MiB socket buffers with
//!   best-effort clamping and DSCP CS6 (`0xC0`), and keeps eager persistent
//!   per-peer QUIC connections that are never idle-reaped.
//! * **Plane 1 (search)** and **Plane 2 (bulk WAL / segment replication)** bind
//!   a second independent UDP socket and [`quinn::Endpoint`] on `data_port`.
//!   They maintain separate lazy per-peer QUIC connections distinguished by
//!   ALPN (`quorix-p1/1`, `quorix-p2/1`) and reaped when idle.
//!
//! Every frame on the wire uses the 24-byte header + optional W3C Trace TLV
//! from [`crate::wire`], with Protobuf control/search metadata and version-pinned
//! `rkyv` data-plane blocks. TLS 1.3 is mandatory and 0-RTT is explicitly
//! disabled on both server and client configurations for all three planes.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use quinn::{Connection, Endpoint, RecvStream, SendStream, VarInt};
use quorix_common::{BoxFuture, CancellationToken, NodeId, QuorixError, QuorixResult};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::mpsc;

use crate::config::{
    BULK_ALPN, CONTROL_ALPN, Plane, PlaneStats, QuicConfig, QuicTlsConfig, SEARCH_ALPN,
    SEGMENT_CHUNK_BYTES, TlsPolicy, TransportStats,
};
use crate::negotiation::{
    HelloCapabilities, HelloIdentity, negotiate_link, validate_cluster_version,
};
use crate::network::{PeerCapabilities, QuorixNetwork, SearchStreamReceiver, SegmentChunkStream};
use crate::node_call::{
    CallAttemptError, CallClass, CallRead, CallWrite, ConnectBackoff, NodeCallContext,
    NodeCallError, NodeCallRequest, NodeCallResponse, NodeCallServer, PeerCallLimits,
    run_client_call, serve_node_call_as,
};
use crate::port_socket::PortSocket;
use crate::proto_codec::{
    HelloRequest, HelloResponse, SegmentFetchRequest, TransportSearchRequest, decode_message,
    encode_message,
};
use crate::rkyv_codec::{
    BulkWalBatch, SearchHitBlock, SegmentChunkBlock, decode_rkyv_block, encode_rkyv_block,
};
use crate::timeout::RequestDeadline;
use crate::wire::{
    FLAG_CODEC_RKYV, FLAG_IS_ERROR, FLAG_IS_RESPONSE, MAX_FRAME_PAYLOAD_LEN, RpcOpcode,
    TransportFrame, W3C_TRACE_TLV_LEN, WIRE_HEADER_LEN, decode_frame, encode_frame,
};

/// Fixed Plane 2 metadata header length carrying `mapping_version: u64`.
pub const PLANE2_METADATA_HEADER_LEN: usize = 8;

/// QUIC application stream error code for a cancelled Plane 1 search stream.
pub const QUIC_ERR_CANCELLED: VarInt = VarInt::from_u32(0x0051_0001);

/// QUIC application stream error code for an expired Plane 1 search timeout budget.
pub const QUIC_ERR_TIMEOUT: VarInt = VarInt::from_u32(0x0051_0002);

/// Poll interval used to observe atomic [`CancellationToken`] cancellation without a waker.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_micros(100);

/// Length-prefix size on QUIC streams (`u32` little-endian frame length).
const STREAM_LENGTH_PREFIX_LEN: usize = 4;

/// Maximum valid length-prefixed frame size on the wire.
const MAX_STREAM_FRAME_LEN: usize = MAX_FRAME_PAYLOAD_LEN + WIRE_HEADER_LEN + W3C_TRACE_TLV_LEN;

/// Server-side handler for frames received over QUIC planes.
///
/// The transport itself answers `Hello` handshakes and enforces plane/opcode
/// separation; application RPCs are delegated here.
pub trait QuicServerHandler: Send + Sync {
    /// Handles a Plane 0 control frame and returns its response frame.
    fn handle_control(
        &self,
        peer: SocketAddr,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>>;

    /// Handles a Plane 2 replicated bulk WAL batch carrying `mapping_version`.
    fn handle_bulk_wal(
        &self,
        peer: SocketAddr,
        mapping_version: u64,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>>;

    /// Handles a Plane 1 distributed search request and returns hit blocks to stream.
    fn handle_search_stream(
        &self,
        peer: SocketAddr,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>>;

    /// Cancellable variant of [`Self::handle_search_stream`] receiving the per-stream
    /// [`CancellationToken`] and the received relative `remaining_timeout_ms`.
    ///
    /// The transport triggers `cancel` immediately on coordinator `RESET_STREAM` /
    /// `STOP_SENDING` or when the locally-anchored monotonic timeout budget expires. The default
    /// implementation delegates to [`Self::handle_search_stream`].
    fn handle_search_stream_cancellable(
        &self,
        peer: SocketAddr,
        req: TransportSearchRequest,
        cancel: CancellationToken,
        remaining_timeout_ms: u32,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        let _ = (cancel, remaining_timeout_ms);
        self.handle_search_stream(peer, req)
    }

    /// Handles a Plane 2 segment fetch request and returns 64 KiB-bounded chunks to stream.
    fn handle_segment_fetch(
        &self,
        peer: SocketAddr,
        req: SegmentFetchRequest,
        mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>>;

    /// Handles a streamed node call. The call carries the method, header, request body stream,
    /// deadline, the calling node and a sender for the answer. Returning `Ok(())` ends the
    /// answer; an error is sent to the caller as a typed error. The default refuses the call.
    fn handle_node_call(&self, call: NodeCallContext) -> BoxFuture<'_, Result<(), NodeCallError>> {
        let method = call.method;
        Box::pin(async move { Err(NodeCallError::unsupported_method(&method)) })
    }
}

/// Minimal echo handler useful for smoke tests and default bindings.
#[derive(Debug, Default, Clone, Copy)]
pub struct EchoServerHandler;

impl QuicServerHandler for EchoServerHandler {
    fn handle_control(
        &self,
        _peer: SocketAddr,
        mut frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            frame.header.set_flag(FLAG_IS_RESPONSE);
            if frame.header.opcode == RpcOpcode::Ping {
                frame.header.opcode = RpcOpcode::Pong;
            }
            Ok(frame)
        })
    }

    fn handle_bulk_wal(
        &self,
        _peer: SocketAddr,
        _mapping_version: u64,
        _batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            Ok(TransportFrame::new(RpcOpcode::BulkWal, Vec::new()).with_flags(FLAG_IS_RESPONSE))
        })
    }

    fn handle_search_stream(
        &self,
        _peer: SocketAddr,
        _req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    fn handle_segment_fetch(
        &self,
        _peer: SocketAddr,
        _req: SegmentFetchRequest,
        _mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>> {
        Box::pin(async move { Ok(Vec::new()) })
    }
}

#[derive(Default)]
struct PlaneMetrics {
    active_connections: AtomicU64,
    bytes_sent: AtomicU64,
    bytes_recv: AtomicU64,
    rpcs_completed: AtomicU64,
    idle_reaps: AtomicU64,
    zero_rtt_rejected: AtomicU64,
    streams_cancelled: AtomicU64,
    streams_timed_out: AtomicU64,
}

impl PlaneMetrics {
    fn snapshot(&self) -> PlaneStats {
        PlaneStats {
            active_connections: self.active_connections.load(Ordering::Acquire),
            bytes_sent: self.bytes_sent.load(Ordering::Relaxed),
            bytes_recv: self.bytes_recv.load(Ordering::Relaxed),
            rpcs_completed: self.rpcs_completed.load(Ordering::Relaxed),
            idle_reaps: self.idle_reaps.load(Ordering::Relaxed),
            zero_rtt_rejected: self.zero_rtt_rejected.load(Ordering::Relaxed),
            streams_cancelled: self.streams_cancelled.load(Ordering::Relaxed),
            streams_timed_out: self.streams_timed_out.load(Ordering::Relaxed),
        }
    }
}

fn decrement_active(counter: &AtomicU64) {
    let _ = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
        Some(value.saturating_sub(1))
    });
}

#[derive(Debug, Clone, Copy)]
struct PeerAddresses {
    control: SocketAddr,
    data: SocketAddr,
    /// Changes whenever the peer is registered again; background tasks of an older
    /// registration stop.
    generation: u64,
}

impl PeerAddresses {
    const fn addr_for(self, plane: Plane) -> SocketAddr {
        match plane {
            Plane::Control => self.control,
            Plane::Search | Plane::Bulk => self.data,
        }
    }
}

struct PooledConnection {
    slot: tokio::sync::Mutex<Option<Connection>>,
    /// Address the connection in `slot` was opened to.
    connected_to: Mutex<Option<SocketAddr>>,
    backoff: ConnectBackoff,
    last_used: Mutex<Instant>,
    in_flight: AtomicU64,
}

impl PooledConnection {
    fn new() -> Self {
        Self {
            slot: tokio::sync::Mutex::new(None),
            connected_to: Mutex::new(None),
            backoff: ConnectBackoff::default(),
            last_used: Mutex::new(Instant::now()),
            in_flight: AtomicU64::new(0),
        }
    }

    fn touch(&self) {
        *self
            .last_used
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Instant::now();
    }

    fn idle_elapsed(&self) -> Duration {
        self.last_used
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .elapsed()
    }
}

/// Keeps a pooled connection alive while an RPC or stream is in flight.
struct ConnectionLease {
    entry: Arc<PooledConnection>,
    connection: Connection,
}

impl ConnectionLease {
    fn connection(&self) -> &Connection {
        &self.connection
    }
}

impl Drop for ConnectionLease {
    fn drop(&mut self) {
        self.entry.touch();
        self.entry.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

struct ConnectionPool {
    plane: Plane,
    endpoint: Endpoint,
    client_config: quinn::ClientConfig,
    server_name: String,
    peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>>,
    entries: tokio::sync::Mutex<HashMap<NodeId, Arc<PooledConnection>>>,
    metrics: Arc<PlaneMetrics>,
    connect_timeout: Duration,
    stopped: AtomicBool,
}

impl ConnectionPool {
    fn new(
        plane: Plane,
        endpoint: Endpoint,
        client_config: quinn::ClientConfig,
        server_name: String,
        peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>>,
        metrics: Arc<PlaneMetrics>,
        connect_timeout: Duration,
    ) -> Self {
        Self {
            plane,
            endpoint,
            client_config,
            server_name,
            peers,
            entries: tokio::sync::Mutex::new(HashMap::new()),
            metrics,
            connect_timeout,
            stopped: AtomicBool::new(false),
        }
    }

    fn peer_addr(&self, peer: &NodeId) -> QuorixResult<SocketAddr> {
        let addresses = self
            .peers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(peer)
            .copied()
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("no transport address registered for peer {peer}"),
            })?;
        Ok(addresses.addr_for(self.plane))
    }

    async fn entry(&self, peer: &NodeId) -> Arc<PooledConnection> {
        let mut entries = self.entries.lock().await;
        Arc::clone(
            entries
                .entry(peer.clone())
                .or_insert_with(|| Arc::new(PooledConnection::new())),
        )
    }

    async fn acquire(&self, peer: &NodeId) -> QuorixResult<ConnectionLease> {
        self.acquire_with(peer, false).await
    }

    /// Like [`Self::acquire`], but fails at once while the peer is in reconnect backoff.
    async fn acquire_gated(&self, peer: &NodeId) -> QuorixResult<ConnectionLease> {
        self.acquire_with(peer, true).await
    }

    async fn acquire_with(&self, peer: &NodeId, gated: bool) -> QuorixResult<ConnectionLease> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(QuorixError::ServiceUnavailable {
                reason: "transport is shutting down".to_owned(),
            });
        }
        let addr = self.peer_addr(peer)?;
        let entry = self.entry(peer).await;

        // Mark in-flight before opening/reusing a connection so the idle reaper
        // cannot close it underneath an in-progress acquire.
        entry.in_flight.fetch_add(1, Ordering::AcqRel);
        entry.touch();

        let result = self.ensure_live_connection(&entry, addr, gated).await;
        match result {
            Ok(connection) => Ok(ConnectionLease { entry, connection }),
            Err(err) => {
                entry.touch();
                entry.in_flight.fetch_sub(1, Ordering::AcqRel);
                Err(err)
            }
        }
    }

    async fn ensure_live_connection(
        &self,
        entry: &PooledConnection,
        addr: SocketAddr,
        gated: bool,
    ) -> QuorixResult<Connection> {
        let mut slot = entry.slot.lock().await;
        if self.stopped.load(Ordering::Acquire) {
            return Err(QuorixError::ServiceUnavailable {
                reason: "transport is shutting down".to_owned(),
            });
        }
        let connected_to = *entry
            .connected_to
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = slot.as_ref()
            && existing.close_reason().is_none()
            && connected_to == Some(addr)
        {
            return Ok(existing.clone());
        }
        if let Some(old) = slot.take() {
            // Closed, or opened to an address the peer no longer has.
            if old.close_reason().is_none() {
                old.close(VarInt::from_u32(0), b"peer-address-changed");
            }
            decrement_active(&self.metrics.active_connections);
        }
        if gated && let Some(left) = entry.backoff.remaining() {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!("peer {addr} is unreachable, next connect attempt in {left:?}"),
            });
        }

        let connection = match self.connect(addr).await {
            Ok(connection) => {
                if self.stopped.load(Ordering::Acquire) {
                    connection.close(VarInt::from_u32(0), b"shutdown");
                    return Err(QuorixError::ServiceUnavailable {
                        reason: "transport is shutting down".to_owned(),
                    });
                }
                entry.backoff.record_success();
                connection
            }
            Err(err) => {
                entry.backoff.record_failure();
                return Err(err);
            }
        };
        *entry
            .connected_to
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(addr);
        *slot = Some(connection.clone());
        self.metrics
            .active_connections
            .fetch_add(1, Ordering::Release);
        Ok(connection)
    }

    async fn connect(&self, addr: SocketAddr) -> QuorixResult<Connection> {
        let connecting = self
            .endpoint
            .connect_with(self.client_config.clone(), addr, &self.server_name)
            .map_err(connect_error)?;
        match tokio::time::timeout(self.connect_timeout, connecting).await {
            Ok(connection) => connection.map_err(connect_error),
            Err(_) => Err(QuorixError::Timeout {
                reason: format!(
                    "QUIC connect to {addr} timed out after {:?}",
                    self.connect_timeout
                ),
            }),
        }
    }

    /// Closes and forgets the connection to `peer`.
    async fn drop_peer(&self, peer: &NodeId) {
        let entry = self.entries.lock().await.remove(peer);
        if let Some(entry) = entry {
            let mut slot = entry.slot.lock().await;
            if let Some(connection) = slot.take() {
                connection.close(VarInt::from_u32(0), b"peer-removed");
                decrement_active(&self.metrics.active_connections);
            }
        }
    }

    /// Closes the pooled connection to `peer` unless a probe call sent over that exact
    /// connection answers within `timeout` and satisfies `keep`.
    async fn drop_peer_unless(
        &self,
        peer: &NodeId,
        identity: &HelloIdentity,
        class: CallClass,
        method: &str,
        timeout: Duration,
        keep: &(dyn Fn(&[u8]) -> bool + Send + Sync),
    ) {
        let Some(entry) = self.entries.lock().await.get(peer).cloned() else {
            return;
        };
        entry.in_flight.fetch_add(1, Ordering::AcqRel);
        entry.touch();
        let existing = entry.slot.lock().await.clone();
        let Some(connection) = existing else {
            entry.touch();
            entry.in_flight.fetch_sub(1, Ordering::AcqRel);
            return;
        };
        let lease = ConnectionLease {
            entry: Arc::clone(&entry),
            connection: connection.clone(),
        };
        let keep_open = if connection.close_reason().is_none() {
            let deadline = tokio::time::Instant::now() + timeout;
            match tokio::time::timeout_at(deadline, connection.open_bi()).await {
                Ok(Ok((send, recv))) => {
                    let request = NodeCallRequest::new(class, method, Vec::new(), timeout);
                    match run_client_call(
                        CallRead::Quic(recv),
                        CallWrite::Quic(send),
                        identity,
                        peer,
                        request,
                        deadline,
                        Box::new(lease),
                    )
                    .await
                    {
                        Ok(response) => match response.collect(64 * 1024).await {
                            Ok(bytes) => keep(&bytes),
                            Err(_) => false,
                        },
                        Err(_) => false,
                    }
                }
                _ => {
                    drop(lease);
                    false
                }
            }
        } else {
            drop(lease);
            false
        };
        if keep_open {
            return;
        }
        let mut slot = entry.slot.lock().await;
        if slot
            .as_ref()
            .is_some_and(|current| current.stable_id() == connection.stable_id())
        {
            slot.take();
            connection.close(VarInt::from_u32(0), b"peer-removed");
            decrement_active(&self.metrics.active_connections);
        }
    }

    /// Time until the next connect attempt to `peer` is allowed.
    async fn retry_in(&self, peer: &NodeId) -> Duration {
        let entry = self.entries.lock().await.get(peer).cloned();
        entry
            .and_then(|entry| entry.backoff.remaining())
            .unwrap_or(Duration::ZERO)
    }

    async fn reap_idle(&self, idle_timeout: Duration) {
        let entries: Vec<Arc<PooledConnection>> = {
            let map = self.entries.lock().await;
            map.values().cloned().collect()
        };
        for entry in entries {
            if entry.in_flight.load(Ordering::Acquire) != 0 {
                continue;
            }
            if entry.idle_elapsed() < idle_timeout {
                continue;
            }
            let mut slot = entry.slot.lock().await;
            if entry.in_flight.load(Ordering::Acquire) != 0 || entry.idle_elapsed() < idle_timeout {
                continue;
            }
            if let Some(connection) = slot.take() {
                if connection.close_reason().is_none() {
                    connection.close(VarInt::from_u32(0), b"idle-reap");
                }
                decrement_active(&self.metrics.active_connections);
                self.metrics.idle_reaps.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    async fn stop_all(&self) {
        self.stopped.store(true, Ordering::Release);
        let entries: Vec<Arc<PooledConnection>> = {
            let map = self.entries.lock().await;
            map.values().cloned().collect()
        };
        for entry in entries {
            let mut slot = entry.slot.lock().await;
            if let Some(connection) = slot.take() {
                connection.close(VarInt::from_u32(0), b"shutdown");
                decrement_active(&self.metrics.active_connections);
            }
        }
    }
}

struct ServerContext {
    handler: Arc<dyn QuicServerHandler>,
    calls: Arc<NodeCallServer>,
    identity: HelloIdentity,
    metrics: [Arc<PlaneMetrics>; 3],
    mapping_version: Arc<AtomicU64>,
}

/// Handle to a cancellable Plane 1 streamed search response.
///
/// Dropping this handle (or dropping the extracted receiver) transmits `RESET_STREAM` and
/// `STOP_SENDING` on the underlying QUIC stream and cancels the remote shard search without
/// affecting sibling streams sharing the same Plane 1 connection.
pub struct CancellableSearchStream {
    receiver: Option<SearchStreamReceiver>,
    cancel: CancellationToken,
}

impl CancellableSearchStream {
    pub(crate) fn from_parts(receiver: SearchStreamReceiver, cancel: CancellationToken) -> Self {
        Self {
            receiver: Some(receiver),
            cancel,
        }
    }

    /// Receives the next streamed search hit block, or `None` on clean end of stream.
    pub async fn recv(&mut self) -> Option<QuorixResult<SearchHitBlock>> {
        match self.receiver.as_mut() {
            Some(receiver) => receiver.recv().await,
            None => None,
        }
    }

    /// Consumes the handle and returns the raw [`SearchStreamReceiver`].
    ///
    /// Dropping the returned receiver still triggers `RESET_STREAM` / `STOP_SENDING` while the
    /// remote stream is active.
    #[must_use]
    pub fn into_receiver(mut self) -> SearchStreamReceiver {
        self.receiver
            .take()
            .expect("CancellableSearchStream receiver already taken")
    }

    /// Explicitly cancels the stream, transmitting `RESET_STREAM` and `STOP_SENDING`.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }
}

impl Drop for CancellableSearchStream {
    fn drop(&mut self) {
        if self.receiver.is_some() {
            self.cancel.cancel();
        }
    }
}

async fn wait_for_cancel(cancel: &CancellationToken, drop_cancel: &CancellationToken) {
    loop {
        if cancel.is_cancelled() || drop_cancel.is_cancelled() {
            return;
        }
        tokio::time::sleep(CANCEL_POLL_INTERVAL).await;
    }
}

/// Simultaneously aborts a QUIC bidirectional stream with both `RESET_STREAM` and
/// `STOP_SENDING` application error codes.
fn abort_quic_stream(send: &mut SendStream, recv: &mut RecvStream, error_code: VarInt) {
    let _ = send.reset(error_code);
    let _ = recv.stop(error_code);
}

/// 3-plane QUIC transport implementing [`QuorixNetwork`].
pub struct QuicTransport {
    config: QuicConfig,
    server_name: String,
    tls_policy: TlsPolicy,
    hot_certs: Arc<crate::mtls::HotReloadTransportCerts>,
    peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>>,
    metrics: [Arc<PlaneMetrics>; 3],
    control_pool: Arc<ConnectionPool>,
    search_pool: Arc<ConnectionPool>,
    bulk_pool: Arc<ConnectionPool>,
    control_endpoint: Endpoint,
    data_endpoint: Endpoint,
    control_socket: Arc<PortSocket>,
    data_socket: Arc<PortSocket>,
    control_addr: SocketAddr,
    data_addr: SocketAddr,
    client_configs: [quinn::ClientConfig; 3],
    mapping_version: Arc<AtomicU64>,
    capabilities_cache: Mutex<HashMap<NodeId, PeerCapabilities>>,
    identity: HelloIdentity,
    call_limits: Mutex<HashMap<NodeId, Arc<PeerCallLimits>>>,
    next_generation: AtomicU64,
}

impl std::fmt::Debug for QuicTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuicTransport")
            .field("node_id", &self.config.node_id)
            .field("control_addr", &self.control_addr)
            .field("data_addr", &self.data_addr)
            .field("tls_policy", &self.tls_policy)
            .finish_non_exhaustive()
    }
}

fn io_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Io {
        reason: reason.into(),
        caused_by: None,
    }
}

fn tls_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Internal {
        reason: reason.into(),
        caused_by: None,
    }
}

fn protocol_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn connect_error(err: impl std::fmt::Display) -> QuorixError {
    io_error(format!("QUIC connection error: {err}"))
}

fn build_transport_config(
    config: &QuicConfig,
    idle_timeout: Option<Duration>,
    keep_alive_interval: Option<Duration>,
) -> QuorixResult<quinn::TransportConfig> {
    let mut transport = quinn::TransportConfig::default();
    if let Some(timeout) = idle_timeout {
        let idle =
            quinn::IdleTimeout::try_from(timeout).map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid QUIC idle timeout {timeout:?}: {err}"),
            })?;
        transport.max_idle_timeout(Some(idle));
    }
    if let Some(interval) = keep_alive_interval {
        transport.keep_alive_interval(Some(interval));
    }
    transport
        .max_concurrent_bidi_streams(VarInt::from_u32(config.max_concurrent_bidi_streams.max(1)));
    transport.max_concurrent_uni_streams(VarInt::from_u32(0));
    transport.stream_receive_window(VarInt::from_u32(config.stream_receive_window_bytes.max(1)));
    transport.receive_window(VarInt::from_u32(
        config.connection_receive_window_bytes.max(1),
    ));
    transport.send_window(config.send_window_bytes.max(1));
    // Quinn uses UDP GSO/GRO via quinn-udp whenever the OS supports it; keep
    // segmentation offload explicitly enabled.
    transport.enable_segmentation_offload(true);
    Ok(transport)
}

fn quinn_server_config(rustls_config: rustls::ServerConfig) -> QuorixResult<quinn::ServerConfig> {
    let crypto = quinn::crypto::rustls::QuicServerConfig::try_from(rustls_config)
        .map_err(|err| tls_error(format!("failed to build QUIC server TLS config: {err}")))?;
    Ok(quinn::ServerConfig::with_crypto(Arc::new(crypto)))
}

fn quinn_client_config(
    rustls_config: rustls::ClientConfig,
    transport: Arc<quinn::TransportConfig>,
) -> QuorixResult<quinn::ClientConfig> {
    let crypto = quinn::crypto::rustls::QuicClientConfig::try_from(rustls_config)
        .map_err(|err| tls_error(format!("failed to build QUIC client TLS config: {err}")))?;
    let mut config = quinn::ClientConfig::new(Arc::new(crypto));
    config.transport_config(transport);
    Ok(config)
}

/// Longest wait for the peers to confirm that the connections are closed.
const CLOSE_WAIT: Duration = Duration::from_millis(500);

fn bind_udp_socket(
    ip: IpAddr,
    port: u16,
    config: &QuicConfig,
) -> QuorixResult<std::net::UdpSocket> {
    use socket2::{Domain, Protocol, Socket, Type};

    let domain = match ip {
        IpAddr::V4(_) => Domain::IPV4,
        IpAddr::V6(_) => Domain::IPV6,
    };
    let socket = Socket::new(domain, Type::DGRAM, Some(Protocol::UDP))
        .map_err(|err| io_error(format!("failed to create UDP socket: {err}")))?;

    // Best-effort socket buffer tuning: request the clamped 4–16 MiB target
    // and ignore OS limits rather than failing startup.
    let buffer_bytes = config.effective_socket_buffer_bytes();
    let _ = socket.set_recv_buffer_size(buffer_bytes);
    let _ = socket.set_send_buffer_size(buffer_bytes);

    // Best-effort DSCP CS6 (0xC0) marking on IPv4 TOS / IPv6 traffic class.
    match ip {
        IpAddr::V4(_) => {
            let _ = socket.set_tos_v4(u32::from(config.dscp));
        }
        IpAddr::V6(_) => {
            let _ = socket.set_only_v6(true);
            let _ = socket.set_tclass_v6(u32::from(config.dscp));
        }
    }

    let addr = SocketAddr::new(ip, port);
    socket
        .bind(&addr.into())
        .map_err(|err| io_error(format!("failed to bind UDP socket on {addr}: {err}")))?;
    socket
        .set_nonblocking(true)
        .map_err(|err| io_error(format!("failed to set UDP socket nonblocking: {err}")))?;
    Ok(socket.into())
}

fn negotiated_alpn(connection: &Connection) -> Option<Vec<u8>> {
    let data = connection.handshake_data()?;
    let handshake = data
        .downcast::<quinn::crypto::rustls::HandshakeData>()
        .ok()?;
    handshake.protocol
}

pub(crate) fn error_frame(err: &QuorixError) -> TransportFrame {
    let mut frame = TransportFrame::new(RpcOpcode::Error, err.to_string().into_bytes());
    frame.header.set_flag(FLAG_IS_ERROR | FLAG_IS_RESPONSE);
    frame
}

pub(crate) fn remote_error(frame: &TransportFrame) -> QuorixError {
    let reason = String::from_utf8_lossy(&frame.payload).into_owned();
    if reason.contains("version mismatch") {
        return QuorixError::IllegalArgument { reason };
    }
    QuorixError::Internal {
        reason: format!("remote transport error: {reason}"),
        caused_by: None,
    }
}

async fn write_frame<W>(
    writer: &mut W,
    metrics: &PlaneMetrics,
    frame: &TransportFrame,
) -> QuorixResult<()>
where
    W: AsyncWrite + Unpin,
{
    let encoded = encode_frame(frame)?;
    let len = u32::try_from(encoded.len()).map_err(|_| QuorixError::IllegalArgument {
        reason: format!(
            "transport frame ({} bytes) exceeds u32 length prefix",
            encoded.len()
        ),
    })?;
    writer
        .write_all(&len.to_le_bytes())
        .await
        .map_err(|err| io_error(format!("failed to write QUIC stream length prefix: {err}")))?;
    writer
        .write_all(&encoded)
        .await
        .map_err(|err| io_error(format!("failed to write QUIC stream frame: {err}")))?;
    metrics.bytes_sent.fetch_add(
        (STREAM_LENGTH_PREFIX_LEN + encoded.len()) as u64,
        Ordering::Relaxed,
    );
    Ok(())
}

async fn read_frame<R>(
    reader: &mut R,
    metrics: &PlaneMetrics,
) -> QuorixResult<Option<TransportFrame>>
where
    R: AsyncRead + Unpin,
{
    let mut len_buf = [0u8; STREAM_LENGTH_PREFIX_LEN];
    let first = reader
        .read(&mut len_buf[..1])
        .await
        .map_err(|err| io_error(format!("failed to read QUIC stream frame prefix: {err}")))?;
    if first == 0 {
        return Ok(None);
    }
    reader
        .read_exact(&mut len_buf[1..])
        .await
        .map_err(|err| io_error(format!("truncated QUIC stream length prefix: {err}")))?;
    let frame_len = u32::from_le_bytes(len_buf) as usize;
    if frame_len > MAX_STREAM_FRAME_LEN {
        return Err(protocol_error(format!(
            "QUIC stream frame length {frame_len} exceeds maximum {MAX_STREAM_FRAME_LEN}"
        )));
    }
    // Grow with the bytes that arrive instead of trusting the length field.
    let mut frame_buf = Vec::with_capacity(frame_len.min(64 * 1024));
    (&mut *reader)
        .take(frame_len as u64)
        .read_to_end(&mut frame_buf)
        .await
        .map_err(|err| io_error(format!("truncated QUIC stream frame payload: {err}")))?;
    if frame_buf.len() != frame_len {
        return Err(io_error("truncated QUIC stream frame payload"));
    }
    metrics.bytes_recv.fetch_add(
        (STREAM_LENGTH_PREFIX_LEN + frame_len) as u64,
        Ordering::Relaxed,
    );
    let frame = decode_frame(&frame_buf)?;
    Ok(Some(frame))
}

pub(crate) fn encode_plane2_payload(mapping_version: u64, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(PLANE2_METADATA_HEADER_LEN + body.len());
    payload.extend_from_slice(&mapping_version.to_le_bytes());
    payload.extend_from_slice(body);
    payload
}

pub(crate) fn parse_plane2_payload(payload: &[u8]) -> QuorixResult<(u64, &[u8])> {
    if payload.len() < PLANE2_METADATA_HEADER_LEN {
        return Err(protocol_error(
            "truncated Plane 2 mapping_version metadata header",
        ));
    }
    let mut raw = [0u8; PLANE2_METADATA_HEADER_LEN];
    raw.copy_from_slice(&payload[..PLANE2_METADATA_HEADER_LEN]);
    Ok((
        u64::from_le_bytes(raw),
        &payload[PLANE2_METADATA_HEADER_LEN..],
    ))
}

fn finish_stream(send: &mut SendStream) -> QuorixResult<()> {
    send.finish()
        .map_err(|err| io_error(format!("failed to finish QUIC send stream: {err}")))
}

fn hello_response_frame(
    request: &TransportFrame,
    identity: &HelloIdentity,
) -> QuorixResult<TransportFrame> {
    let hello: HelloRequest = decode_message(&request.payload)?;
    let remote = HelloCapabilities::from_request(&hello)?;
    let local = identity.to_capabilities();
    let active_cluster_version = identity.active_cluster_version();
    let _negotiated = negotiate_link(&local, &remote, active_cluster_version)?;
    let response = local.to_response()?;
    let payload = encode_message(&response)?;
    let mut frame = TransportFrame::new(RpcOpcode::Hello, payload);
    frame.header.set_flag(FLAG_IS_RESPONSE);
    Ok(frame)
}

impl QuicTransport {
    /// Binds the dedicated Plane 0 UDP endpoint and the Plane 1/2 data endpoint,
    /// starts accept loops and lazy-connection reapers, and returns the transport.
    pub async fn bind(
        config: QuicConfig,
        tls: QuicTlsConfig,
        handler: Arc<dyn QuicServerHandler>,
    ) -> QuorixResult<Arc<Self>> {
        let server_name = tls.server_name().to_owned();
        let tls_policy = tls.policy();
        let mtls_enabled = tls.mtls_enabled();
        let identity = HelloIdentity::from_config(&config);

        let control_server_rustls = tls.build_server_config(&[CONTROL_ALPN])?;
        let data_server_rustls = tls.build_server_config(&[SEARCH_ALPN, BULK_ALPN])?;
        let control_client_rustls = tls.build_client_config(&[CONTROL_ALPN])?;
        let search_client_rustls = tls.build_client_config(&[SEARCH_ALPN])?;
        let bulk_client_rustls = tls.build_client_config(&[BULK_ALPN])?;

        let control_transport = Arc::new(build_transport_config(
            &config,
            Some(config.control_idle_timeout),
            config.control_keep_alive_interval,
        )?);
        let search_transport = Arc::new(build_transport_config(
            &config,
            Some(config.search_idle_timeout),
            None,
        )?);
        let bulk_transport = Arc::new(build_transport_config(
            &config,
            Some(config.bulk_idle_timeout),
            None,
        )?);
        let data_server_idle = config.search_idle_timeout.max(config.bulk_idle_timeout);
        let data_server_transport = Arc::new(build_transport_config(
            &config,
            Some(data_server_idle),
            None,
        )?);

        let mut control_server = quinn_server_config(control_server_rustls)?;
        control_server.transport_config(Arc::clone(&control_transport));
        let mut data_server = quinn_server_config(data_server_rustls)?;
        data_server.transport_config(Arc::clone(&data_server_transport));

        let control_client = quinn_client_config(control_client_rustls, control_transport)?;
        let search_client = quinn_client_config(search_client_rustls, search_transport)?;
        let bulk_client = quinn_client_config(bulk_client_rustls, bulk_transport)?;

        let control_socket = bind_udp_socket(config.bind_ip, config.control_port, &config)?;
        let data_socket = bind_udp_socket(config.bind_ip, config.data_port, &config)?;

        let runtime: Arc<dyn quinn::Runtime> = Arc::new(quinn::TokioRuntime);
        let port_socket = |socket| {
            runtime
                .wrap_udp_socket(socket)
                .and_then(PortSocket::new)
                .map_err(|err| io_error(format!("failed to register a UDP socket: {err}")))
        };
        let control_socket = port_socket(control_socket)?;
        let data_socket = port_socket(data_socket)?;
        let control_endpoint = Endpoint::new_with_abstract_socket(
            quinn::EndpointConfig::default(),
            Some(control_server),
            Arc::clone(&control_socket) as _,
            Arc::clone(&runtime),
        )
        .map_err(|err| io_error(format!("failed to create Plane 0 QUIC endpoint: {err}")))?;
        let data_endpoint = Endpoint::new_with_abstract_socket(
            quinn::EndpointConfig::default(),
            Some(data_server),
            Arc::clone(&data_socket) as _,
            runtime,
        )
        .map_err(|err| io_error(format!("failed to create Plane 1/2 QUIC endpoint: {err}")))?;
        let control_addr = control_endpoint
            .local_addr()
            .map_err(|err| io_error(format!("failed to read Plane 0 local addr: {err}")))?;
        let data_addr = data_endpoint
            .local_addr()
            .map_err(|err| io_error(format!("failed to read Plane 1/2 local addr: {err}")))?;

        let metrics = [
            Arc::new(PlaneMetrics::default()),
            Arc::new(PlaneMetrics::default()),
            Arc::new(PlaneMetrics::default()),
        ];
        let peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>> =
            Arc::new(RwLock::new(HashMap::new()));

        let control_pool = Arc::new(ConnectionPool::new(
            Plane::Control,
            control_endpoint.clone(),
            control_client.clone(),
            server_name.clone(),
            Arc::clone(&peers),
            Arc::clone(&metrics[Plane::Control as usize]),
            config.connect_timeout,
        ));
        let search_pool = Arc::new(ConnectionPool::new(
            Plane::Search,
            data_endpoint.clone(),
            search_client.clone(),
            server_name.clone(),
            Arc::clone(&peers),
            Arc::clone(&metrics[Plane::Search as usize]),
            config.connect_timeout,
        ));
        let bulk_pool = Arc::new(ConnectionPool::new(
            Plane::Bulk,
            data_endpoint.clone(),
            bulk_client.clone(),
            server_name.clone(),
            Arc::clone(&peers),
            Arc::clone(&metrics[Plane::Bulk as usize]),
            config.connect_timeout,
        ));

        let mapping_version = Arc::new(AtomicU64::new(config.mapping_version));

        let transport = Arc::new(Self {
            config: config.clone(),
            server_name: server_name.clone(),
            tls_policy,
            hot_certs: Arc::clone(tls.hot_certs()),
            peers,
            metrics: [
                Arc::clone(&metrics[0]),
                Arc::clone(&metrics[1]),
                Arc::clone(&metrics[2]),
            ],
            control_pool: Arc::clone(&control_pool),
            search_pool: Arc::clone(&search_pool),
            bulk_pool: Arc::clone(&bulk_pool),
            control_endpoint: control_endpoint.clone(),
            data_endpoint: data_endpoint.clone(),
            control_socket,
            data_socket,
            control_addr,
            data_addr,
            client_configs: [control_client, search_client, bulk_client],
            mapping_version: Arc::clone(&mapping_version),
            capabilities_cache: Mutex::new(HashMap::new()),
            identity: identity.clone(),
            call_limits: Mutex::new(HashMap::new()),
            next_generation: AtomicU64::new(0),
        });

        let calls = NodeCallServer::new(
            Arc::clone(&handler),
            identity.clone(),
            mtls_enabled,
            config.max_control_calls_per_peer,
            config.max_bulk_calls_per_peer,
        );
        let context = Arc::new(ServerContext {
            handler,
            calls,
            identity,
            metrics: [
                Arc::clone(&metrics[0]),
                Arc::clone(&metrics[1]),
                Arc::clone(&metrics[2]),
            ],
            mapping_version: Arc::clone(&mapping_version),
        });

        // Plane 0 accept loop: dedicated endpoint, Plane 0 ALPN only.
        let accept_control = control_endpoint.clone();
        let ctx_control = Arc::clone(&context);
        tokio::spawn(async move {
            while let Some(incoming) = accept_control.accept().await {
                let ctx = Arc::clone(&ctx_control);
                tokio::spawn(async move {
                    let Ok(connecting) = incoming.accept() else {
                        return;
                    };
                    let Ok(connection) = connecting.await else {
                        return;
                    };
                    if negotiated_alpn(&connection).as_deref() != Some(CONTROL_ALPN) {
                        connection.close(VarInt::from_u32(0x100), b"plane0-alpn-mismatch");
                        return;
                    }
                    serve_control_connection(connection, ctx).await;
                });
            }
        });

        // Plane 1/2 accept loop: separate data endpoint; each connection is
        // routed by its negotiated ALPN to Search or Bulk.
        let accept_data = data_endpoint.clone();
        let ctx_data = Arc::clone(&context);
        tokio::spawn(async move {
            while let Some(incoming) = accept_data.accept().await {
                let ctx = Arc::clone(&ctx_data);
                tokio::spawn(async move {
                    let Ok(connecting) = incoming.accept() else {
                        return;
                    };
                    let Ok(connection) = connecting.await else {
                        return;
                    };
                    let plane = match negotiated_alpn(&connection).as_deref() {
                        Some(alpn) if alpn == SEARCH_ALPN => Plane::Search,
                        Some(alpn) if alpn == BULK_ALPN => Plane::Bulk,
                        _ => {
                            connection.close(VarInt::from_u32(0x100), b"data-alpn-mismatch");
                            return;
                        }
                    };
                    serve_data_connection(connection, plane, ctx).await;
                });
            }
        });

        // Idle reapers for lazy Plane 1 / Plane 2 pools. Plane 0 stays persistent.
        spawn_idle_reaper(Arc::clone(&search_pool), config.search_idle_timeout);
        spawn_idle_reaper(Arc::clone(&bulk_pool), config.bulk_idle_timeout);

        Ok(transport)
    }

    /// Registers a peer's Plane 0 control address and Plane 1/2 data address, or replaces the
    /// addresses of a known peer. Connections to an old address are closed on their next use.
    ///
    /// Starts a background task that keeps the Plane 0 connection open and reconnects with
    /// backoff and jitter after a failure.
    pub fn register_peer(&self, peer: NodeId, control_addr: SocketAddr, data_addr: SocketAddr) {
        let generation = self.next_generation.fetch_add(1, Ordering::AcqRel) + 1;
        self.peers
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                peer.clone(),
                PeerAddresses {
                    control: control_addr,
                    data: data_addr,
                    generation,
                },
            );
        self.capabilities_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&peer);
        self.call_limits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(peer.clone())
            .or_insert_with(|| {
                PeerCallLimits::new(
                    self.config.max_control_calls_per_peer,
                    self.config.max_bulk_calls_per_peer,
                )
            });

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let pool = Arc::clone(&self.control_pool);
            let peers = Arc::clone(&self.peers);
            handle.spawn(keep_control_connected(pool, peers, peer, generation));
        }
    }

    /// Closes the search and bulk connections to `peer`, which its process ended without
    /// closing: nothing tells so over QUIC before the idle timeout. The next call connects anew.
    pub async fn drop_data_connections(&self, peer: &NodeId) {
        self.search_pool.drop_peer(peer).await;
        self.bulk_pool.drop_peer(peer).await;
    }

    /// Closes the search connection to `peer` and probes its existing bulk connection with
    /// `method` before closing it. A live bulk connection that answers and satisfies `keep`
    /// stays open, avoiding cutting in-flight calls to a peer's new process when its
    /// `NodeJoined` commits after a restart.
    pub async fn drop_data_connections_unless(
        &self,
        peer: &NodeId,
        method: &str,
        timeout: Duration,
        keep: impl Fn(&[u8]) -> bool + Send + Sync,
    ) {
        self.search_pool.drop_peer(peer).await;
        self.bulk_pool
            .drop_peer_unless(
                peer,
                &self.identity,
                CallClass::Bulk,
                method,
                timeout,
                &keep,
            )
            .await;
    }

    /// Closes the search connection to `peer` and probes its existing control and bulk
    /// connections with `method` (control first, so a bulk drop cannot send `CopyFailed` over a
    /// doomed control connection). Any pooled connection that is dead or does not satisfy `keep`
    /// is closed immediately so state changes (such as `CopyFailed`) and replication calls do not
    /// wait for the control idle timeout after a peer restart.
    pub async fn drop_connections_unless(
        &self,
        peer: &NodeId,
        method: &str,
        timeout: Duration,
        keep: impl Fn(&[u8]) -> bool + Send + Sync,
    ) {
        self.search_pool.drop_peer(peer).await;
        self.control_pool
            .drop_peer_unless(
                peer,
                &self.identity,
                CallClass::Control,
                method,
                timeout,
                &keep,
            )
            .await;
        self.bulk_pool
            .drop_peer_unless(
                peer,
                &self.identity,
                CallClass::Bulk,
                method,
                timeout,
                &keep,
            )
            .await;
    }

    /// Forgets a peer: closes its connections and fails calls that wait for it.
    pub fn remove_peer(&self, peer: &NodeId) {
        self.peers
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(peer);
        self.capabilities_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(peer);
        if let Some(limits) = self
            .call_limits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(peer)
        {
            limits.close();
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let pools = [
                Arc::clone(&self.control_pool),
                Arc::clone(&self.search_pool),
                Arc::clone(&self.bulk_pool),
            ];
            let peer = peer.clone();
            handle.spawn(async move {
                for pool in pools {
                    pool.drop_peer(&peer).await;
                }
            });
        }
    }

    /// Returns the registered control and data addresses of `peer`.
    #[must_use]
    pub fn peer_addresses(&self, peer: &NodeId) -> Option<(SocketAddr, SocketAddr)> {
        self.peers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(peer)
            .map(|addresses| (addresses.control, addresses.data))
    }

    /// Returns the control address other nodes should use to reach this node.
    #[must_use]
    pub fn advertised_control_addr(&self) -> SocketAddr {
        self.config.advertised_control_addr(self.control_addr)
    }

    /// Returns the data address other nodes should use to reach this node.
    #[must_use]
    pub fn advertised_data_addr(&self) -> SocketAddr {
        self.config.advertised_data_addr(self.data_addr)
    }

    /// Sets the cluster uuid this node sends in handshakes and calls.
    pub fn set_cluster_uuid(&self, cluster_uuid: &str) {
        self.config.cluster_uuid.set(cluster_uuid);
    }

    /// Starts a node call. While nothing has been sent, the request is returned in the error so
    /// that the caller may try another route.
    pub async fn node_call_attempt(
        &self,
        peer: NodeId,
        request: NodeCallRequest,
    ) -> Result<NodeCallResponse, CallAttemptError> {
        let unsent = |error: NodeCallError, request: NodeCallRequest| CallAttemptError {
            error,
            request: Some(Box::new(request)),
        };
        let deadline = match request.validate() {
            Ok(deadline) => deadline,
            Err(error) => {
                return Err(CallAttemptError {
                    error,
                    request: None,
                });
            }
        };
        let class = request.class;
        let limits = self
            .call_limits
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&peer)
            .cloned();
        let Some(limits) = limits else {
            return Err(unsent(
                NodeCallError::unreachable(format!(
                    "no transport address registered for peer {peer}"
                )),
                request,
            ));
        };
        let permit = match limits.acquire(class, deadline).await {
            Ok(permit) => permit,
            Err(error) => return Err(unsent(error, request)),
        };
        let pool = match class {
            CallClass::Control => &self.control_pool,
            CallClass::Bulk => &self.bulk_pool,
        };
        let lease = match tokio::time::timeout_at(deadline, pool.acquire_gated(&peer)).await {
            Ok(Ok(lease)) => lease,
            Ok(Err(err)) => {
                let reason = NodeCallError::from_quorix(&err, false).reason;
                return Err(unsent(NodeCallError::unreachable(reason), request));
            }
            Err(_) => return Err(unsent(NodeCallError::timed_out(false), request)),
        };
        let (send, recv) = match tokio::time::timeout_at(deadline, lease.connection().open_bi())
            .await
        {
            Ok(Ok(streams)) => streams,
            Ok(Err(err)) => {
                return Err(unsent(
                    NodeCallError::unreachable(format!("QUIC stream could not be opened: {err}")),
                    request,
                ));
            }
            Err(_) => return Err(unsent(NodeCallError::timed_out(false), request)),
        };
        let connection = lease.connection().clone();
        let received = connection.stats().udp_rx.datagrams;
        let result = run_client_call(
            CallRead::Quic(recv),
            CallWrite::Quic(send),
            &self.identity,
            &peer,
            request,
            deadline,
            Box::new((permit, lease)),
        )
        .await;
        if let Err(error) = &result
            && error.status == 408
            && connection.stats().udp_rx.datagrams == received
        {
            // Not one packet came back during the whole call: the peer may have restarted and
            // no longer knows this connection, which would otherwise live until its idle
            // timeout. The next call connects anew.
            connection.close(VarInt::from_u32(0), b"no-answer");
        }
        result.map_err(|error| CallAttemptError {
            error,
            request: None,
        })
    }

    /// Returns the bound Plane 0 control UDP address.
    #[must_use]
    pub fn control_addr(&self) -> SocketAddr {
        self.control_addr
    }

    /// Returns the bound Plane 1/2 data UDP address.
    #[must_use]
    pub fn data_addr(&self) -> SocketAddr {
        self.data_addr
    }

    /// Returns the transport configuration.
    #[must_use]
    pub fn config(&self) -> &QuicConfig {
        &self.config
    }

    /// Returns the enforced TLS policy (TLS 1.3 only, 0-RTT disabled).
    #[must_use]
    pub const fn tls_policy(&self) -> TlsPolicy {
        self.tls_policy
    }

    /// Returns the shared hot-reload certificate resolver used across all 3 planes.
    #[must_use]
    pub const fn hot_certs(&self) -> &Arc<crate::mtls::HotReloadTransportCerts> {
        &self.hot_certs
    }

    /// Atomically reloads transport TLS certificates from PEM bytes for new handshakes.
    /// Existing Plane 0 / Raft connections stay alive without dropping.
    pub fn reload_transport_certs_pem(
        &self,
        cert_pem: &[u8],
        key_pem: &[u8],
    ) -> QuorixResult<crate::mtls::TransportCertReport> {
        self.hot_certs.reload_from_pem(cert_pem, key_pem)
    }

    /// Atomically reloads transport TLS certificates from PEM files on disk for new handshakes.
    pub fn reload_transport_certs_files(
        &self,
        cert_path: impl AsRef<std::path::Path>,
        key_path: impl AsRef<std::path::Path>,
    ) -> QuorixResult<crate::mtls::TransportCertReport> {
        self.hot_certs.reload_from_files(cert_path, key_path)
    }

    /// Returns metadata describing the currently active transport certificate.
    #[must_use]
    pub fn transport_cert_report(&self) -> crate::mtls::TransportCertReport {
        self.hot_certs.current_report()
    }

    /// Returns per-plane statistics snapshots.
    #[must_use]
    pub fn stats(&self) -> TransportStats {
        TransportStats {
            control: self.metrics[Plane::Control as usize].snapshot(),
            search: self.metrics[Plane::Search as usize].snapshot(),
            bulk: self.metrics[Plane::Bulk as usize].snapshot(),
        }
    }

    /// Returns the telemetry snapshot for one plane.
    #[must_use]
    pub fn plane_stats(&self, plane: Plane) -> PlaneStats {
        self.metrics[plane as usize].snapshot()
    }

    /// Opens a cancellable streamed shard-search response from `peer` on Plane 1.
    ///
    /// The `remaining_timeout_ms` budget is propagated in both the 24-byte wire header and
    /// [`TransportSearchRequest::remaining_timeout_ms`]. When `cancel` fires, the returned handle
    /// is dropped, or the monotonic budget expires, both `RESET_STREAM` and `STOP_SENDING` are
    /// transmitted for this stream only.
    pub async fn open_search_stream_with_cancel(
        &self,
        peer: NodeId,
        req: TransportSearchRequest,
        cancel: CancellationToken,
        remaining_timeout_ms: u32,
    ) -> QuorixResult<CancellableSearchStream> {
        self.open_search_stream_inner(peer, req, cancel, remaining_timeout_ms)
            .await
    }

    async fn open_search_stream_inner(
        &self,
        peer: NodeId,
        mut req: TransportSearchRequest,
        cancel: CancellationToken,
        remaining_timeout_ms: u32,
    ) -> QuorixResult<CancellableSearchStream> {
        if cancel.is_cancelled() {
            return Err(QuorixError::TaskCancelled {
                reason: "search stream cancelled before request dispatch".to_owned(),
            });
        }
        let deadline = RequestDeadline::from_remaining_ms(remaining_timeout_ms);
        let hop_remaining = deadline.for_next_hop(0)?;
        req.remaining_timeout_ms = hop_remaining;

        let lease = self.search_pool.acquire(&peer).await?;
        let metrics = Arc::clone(&self.metrics[Plane::Search as usize]);
        let (mut send, mut recv) = lease.connection().open_bi().await.map_err(connect_error)?;
        let payload = encode_message(&req)?;
        let request_frame =
            TransportFrame::new(RpcOpcode::SearchStream, payload).with_timeout_ms(hop_remaining);
        write_frame(&mut send, &metrics, &request_frame).await?;
        // Keep the request send half open (do not `finish`) so cancellation can emit
        // RESET_STREAM for this stream even after the request frame was written.

        let drop_cancel = CancellationToken::new();
        let reader_drop_cancel = drop_cancel.clone();
        let reader_cancel = cancel;
        let (tx, rx) = mpsc::channel::<QuorixResult<SearchHitBlock>>(16);

        tokio::spawn(async move {
            enum Event {
                Frame(QuorixResult<Option<TransportFrame>>),
                Cancelled,
                TimedOut,
                ReceiverDropped,
            }

            let _lease = lease;
            let tx = tx;
            loop {
                let event = tokio::select! {
                    biased;
                    () = wait_for_cancel(&reader_cancel, &reader_drop_cancel) => Event::Cancelled,
                    () = tokio::time::sleep_until(deadline.deadline()) => Event::TimedOut,
                    () = tx.closed() => Event::ReceiverDropped,
                    frame = read_frame(&mut recv, &metrics) => Event::Frame(frame),
                };
                match event {
                    Event::Cancelled | Event::ReceiverDropped => {
                        abort_quic_stream(&mut send, &mut recv, QUIC_ERR_CANCELLED);
                        metrics.streams_cancelled.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    Event::TimedOut => {
                        abort_quic_stream(&mut send, &mut recv, QUIC_ERR_TIMEOUT);
                        metrics.streams_timed_out.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    Event::Frame(Ok(Some(frame))) => {
                        if frame.header.has_flag(FLAG_IS_ERROR) {
                            let _ = tx.send(Err(remote_error(&frame))).await;
                            let _ = send.finish();
                            break;
                        }
                        if !frame.header.has_flag(FLAG_CODEC_RKYV) {
                            let _ = tx
                                .send(Err(protocol_error(
                                    "search response frame missing FLAG_CODEC_RKYV",
                                )))
                                .await;
                            let _ = send.finish();
                            break;
                        }
                        match decode_rkyv_block::<SearchHitBlock>(&frame.payload) {
                            Ok(block) => {
                                if tx.send(Ok(block)).await.is_err() {
                                    abort_quic_stream(&mut send, &mut recv, QUIC_ERR_CANCELLED);
                                    metrics.streams_cancelled.fetch_add(1, Ordering::Relaxed);
                                    break;
                                }
                            }
                            Err(err) => {
                                let _ = tx.send(Err(err)).await;
                                let _ = send.finish();
                                break;
                            }
                        }
                    }
                    Event::Frame(Ok(None)) => {
                        let _ = send.finish();
                        break;
                    }
                    Event::Frame(Err(err)) => {
                        let _ = tx.send(Err(err)).await;
                        let _ = send.finish();
                        break;
                    }
                }
            }
            metrics.rpcs_completed.fetch_add(1, Ordering::Relaxed);
        });

        Ok(CancellableSearchStream {
            receiver: Some(rx),
            cancel: drop_cancel,
        })
    }

    /// Returns the current Plane 2 mapping version metadata value.
    #[must_use]
    pub fn mapping_version(&self) -> u64 {
        self.mapping_version.load(Ordering::Acquire)
    }

    /// Updates the Plane 2 mapping version metadata value.
    pub fn set_mapping_version(&self, mapping_version: u64) {
        self.mapping_version
            .store(mapping_version, Ordering::Release);
    }

    /// Closes all pooled connections and both endpoints.
    pub async fn shutdown(&self) {
        // Mark every pool stopped before closing any connection so a closing bulk stream cannot
        // trigger a new outbound control dial (for example, failing healthy replicas).
        self.control_pool.stopped.store(true, Ordering::Release);
        self.search_pool.stopped.store(true, Ordering::Release);
        self.bulk_pool.stopped.store(true, Ordering::Release);
        self.control_pool.stop_all().await;
        self.search_pool.stop_all().await;
        self.bulk_pool.stop_all().await;
        self.control_endpoint
            .close(VarInt::from_u32(0), b"shutdown");
        self.data_endpoint.close(VarInt::from_u32(0), b"shutdown");
        // Lets the peers see the close; bounded, because a peer may be gone.
        let _ = tokio::time::timeout(CLOSE_WAIT, async {
            tokio::join!(
                self.control_endpoint.wait_idle(),
                self.data_endpoint.wait_idle()
            )
        })
        .await;
        self.control_socket.release();
        self.data_socket.release();
    }

    fn peer_address(&self, peer: &NodeId, plane: Plane) -> QuorixResult<SocketAddr> {
        let addresses = self
            .peers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(peer)
            .copied()
            .ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("no transport address registered for peer {peer}"),
            })?;
        Ok(addresses.addr_for(plane))
    }

    fn endpoint_for(&self, plane: Plane) -> &Endpoint {
        if plane.uses_data_endpoint() {
            &self.data_endpoint
        } else {
            &self.control_endpoint
        }
    }

    async fn rpc_frame(
        &self,
        plane: Plane,
        lease: &ConnectionLease,
        frame: &TransportFrame,
    ) -> QuorixResult<TransportFrame> {
        let metrics = &self.metrics[plane as usize];
        let (mut send, mut recv) = lease.connection().open_bi().await.map_err(connect_error)?;
        write_frame(&mut send, metrics, frame).await?;
        finish_stream(&mut send)?;
        let response =
            read_frame(&mut recv, metrics)
                .await?
                .ok_or_else(|| QuorixError::Internal {
                    reason: format!(
                        "remote peer closed {} stream without a response",
                        plane.as_str()
                    ),
                    caused_by: None,
                })?;
        metrics.rpcs_completed.fetch_add(1, Ordering::Relaxed);
        if response.header.has_flag(FLAG_IS_ERROR) {
            return Err(remote_error(&response));
        }
        Ok(response)
    }

    /// Probes the negotiated ALPN of a fresh connection to `peer` on `plane`.
    pub async fn probe_alpn(&self, peer: NodeId, plane: Plane) -> QuorixResult<Vec<u8>> {
        let addr = self.peer_address(&peer, plane)?;
        let endpoint = self.endpoint_for(plane);
        let connecting = endpoint
            .connect_with(
                self.client_configs[plane as usize].clone(),
                addr,
                &self.server_name,
            )
            .map_err(connect_error)?;
        let connection = tokio::time::timeout(self.config.connect_timeout, connecting)
            .await
            .map_err(|_| QuorixError::Timeout {
                reason: format!("QUIC connect to {addr} timed out"),
            })?
            .map_err(connect_error)?;
        let alpn = negotiated_alpn(&connection)
            .ok_or_else(|| protocol_error("peer did not negotiate an ALPN protocol"))?;
        connection.close(VarInt::from_u32(0), b"alpn-probe");
        Ok(alpn)
    }

    /// Attempts QUIC 0-RTT on a fresh outgoing connection to `peer` on `plane`.
    ///
    /// Returns `Ok(false)` when 0-RTT is locally rejected (the expected outcome
    /// with `enable_early_data = false`), incrementing `zero_rtt_rejected`.
    /// Returns `Ok(true)` only if an early-data connection could be created.
    pub async fn probe_zero_rtt(&self, peer: NodeId, plane: Plane) -> QuorixResult<bool> {
        let addr = self.peer_address(&peer, plane)?;
        let endpoint = self.endpoint_for(plane);
        let connecting = endpoint
            .connect_with(
                self.client_configs[plane as usize].clone(),
                addr,
                &self.server_name,
            )
            .map_err(connect_error)?;
        match connecting.into_0rtt() {
            Ok((connection, _accepted)) => {
                connection.close(VarInt::from_u32(0), b"unexpected-0rtt");
                Ok(true)
            }
            Err(connecting) => {
                self.metrics[plane as usize]
                    .zero_rtt_rejected
                    .fetch_add(1, Ordering::Relaxed);
                let connection = connecting.await.map_err(connect_error)?;
                connection.close(VarInt::from_u32(0), b"zero-rtt-probe");
                Ok(false)
            }
        }
    }
}

/// Keeps the Plane 0 connection to a peer open. Stops when the peer is removed, registered
/// again or the transport is shut down.
async fn keep_control_connected(
    pool: Arc<ConnectionPool>,
    peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>>,
    peer: NodeId,
    generation: u64,
) {
    const MIN_PAUSE: Duration = Duration::from_millis(100);
    loop {
        let current = peers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&peer)
            .is_some_and(|addresses| addresses.generation == generation);
        if !current || pool.stopped.load(Ordering::Acquire) {
            return;
        }
        match pool.acquire_gated(&peer).await {
            Ok(lease) => {
                let connection = lease.connection().clone();
                drop(lease);
                connection.closed().await;
                tokio::time::sleep(MIN_PAUSE).await;
            }
            Err(_) => {
                tokio::time::sleep(pool.retry_in(&peer).await.max(MIN_PAUSE)).await;
            }
        }
    }
}

fn spawn_idle_reaper(pool: Arc<ConnectionPool>, idle_timeout: Duration) {
    let interval = (idle_timeout / 4).clamp(Duration::from_millis(10), Duration::from_secs(1));
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            ticker.tick().await;
            pool.reap_idle(idle_timeout).await;
        }
    });
}

/// Subject of the client certificate that the peer proved on `connection`.
fn quic_peer_subject(connection: &Connection) -> Option<String> {
    let identity = connection.peer_identity()?;
    let certs = identity
        .downcast::<Vec<rustls::pki_types::CertificateDer<'static>>>()
        .ok()?;
    crate::mtls::certificate_subject(certs.first()?.as_ref())
}

async fn serve_control_connection(connection: Connection, ctx: Arc<ServerContext>) {
    while let Ok((send, recv)) = connection.accept_bi().await {
        let ctx = Arc::clone(&ctx);
        let connection = connection.clone();
        tokio::spawn(async move {
            let _ = handle_control_stream(connection, send, recv, ctx).await;
        });
    }
}

async fn handle_control_stream(
    connection: Connection,
    mut send: SendStream,
    mut recv: RecvStream,
    ctx: Arc<ServerContext>,
) -> QuorixResult<()> {
    let metrics = &ctx.metrics[Plane::Control as usize];
    let request = match read_frame(&mut recv, metrics).await {
        Ok(Some(frame)) => frame,
        Ok(None) => return Ok(()),
        Err(err) => {
            let frame = error_frame(&err);
            let _ = write_frame(&mut send, metrics, &frame).await;
            let _ = finish_stream(&mut send);
            return Err(err);
        }
    };

    if request.header.opcode == RpcOpcode::NodeCall {
        serve_node_call_as(
            Arc::clone(&ctx.calls),
            Plane::Control,
            request,
            CallRead::Quic(recv),
            CallWrite::Quic(send),
            connection.remote_address(),
            quic_peer_subject(&connection),
        )
        .await;
        return Ok(());
    }

    let response = if request.header.opcode == RpcOpcode::Hello {
        hello_response_frame(&request, &ctx.identity)
    } else if matches!(
        request.header.opcode,
        RpcOpcode::Ping
            | RpcOpcode::Pong
            | RpcOpcode::Upgrade
            | RpcOpcode::Control
            | RpcOpcode::Raft
            | RpcOpcode::Cancel
    ) {
        ctx.handler
            .handle_control(connection.remote_address(), request)
            .await
    } else {
        Err(QuorixError::IllegalArgument {
            reason: format!(
                "opcode {:?} is not permitted on Plane 0 control connections",
                request.header.opcode
            ),
        })
    };

    let frame = match response {
        Ok(frame) => frame,
        Err(err) => error_frame(&err),
    };
    write_frame(&mut send, metrics, &frame).await?;
    finish_stream(&mut send)?;
    Ok(())
}

async fn serve_data_connection(connection: Connection, plane: Plane, ctx: Arc<ServerContext>) {
    while let Ok((send, recv)) = connection.accept_bi().await {
        let ctx = Arc::clone(&ctx);
        let connection = connection.clone();
        tokio::spawn(async move {
            let _ = handle_data_stream(connection, plane, send, recv, ctx).await;
        });
    }
}

async fn handle_data_stream(
    connection: Connection,
    plane: Plane,
    mut send: SendStream,
    mut recv: RecvStream,
    ctx: Arc<ServerContext>,
) -> QuorixResult<()> {
    let metrics = &ctx.metrics[plane as usize];
    let request = match read_frame(&mut recv, metrics).await {
        Ok(Some(frame)) => frame,
        Ok(None) => return Ok(()),
        Err(err) => {
            let frame = error_frame(&err);
            let _ = write_frame(&mut send, metrics, &frame).await;
            let _ = finish_stream(&mut send);
            return Err(err);
        }
    };

    if plane == Plane::Bulk && request.header.opcode == RpcOpcode::NodeCall {
        serve_node_call_as(
            Arc::clone(&ctx.calls),
            Plane::Bulk,
            request,
            CallRead::Quic(recv),
            CallWrite::Quic(send),
            connection.remote_address(),
            quic_peer_subject(&connection),
        )
        .await;
        return Ok(());
    }

    let outcome: QuorixResult<()> = match plane {
        Plane::Search => {
            handle_search_request(
                connection.remote_address(),
                &mut send,
                recv,
                metrics,
                request,
                &ctx,
            )
            .await
        }
        Plane::Bulk => {
            handle_bulk_request(
                connection.remote_address(),
                &mut send,
                metrics,
                request,
                &ctx,
            )
            .await
        }
        Plane::Control => unreachable!("control plane never routed to data handler"),
    };

    match outcome {
        Ok(()) => finish_stream(&mut send),
        Err(err) => {
            let frame = error_frame(&err);
            let _ = write_frame(&mut send, metrics, &frame).await;
            let _ = finish_stream(&mut send);
            Err(err)
        }
    }
}

async fn handle_search_request(
    peer: SocketAddr,
    send: &mut SendStream,
    recv: RecvStream,
    metrics: &Arc<PlaneMetrics>,
    request: TransportFrame,
    ctx: &ServerContext,
) -> QuorixResult<()> {
    if request.header.opcode != RpcOpcode::SearchStream {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "opcode {:?} is not permitted on Plane 1 search connections",
                request.header.opcode
            ),
        });
    }
    let search_req: TransportSearchRequest = decode_message(&request.payload)?;
    let remaining_timeout_ms = if search_req.remaining_timeout_ms != 0 {
        search_req.remaining_timeout_ms
    } else {
        request.header.remaining_timeout_ms
    };

    // Anchor the relative wire budget to this node's local monotonic clock. Even a 10-minute
    // NTP wall-clock skew with the coordinator cannot expire this deadline early.
    let deadline = RequestDeadline::from_remaining_ms(remaining_timeout_ms);
    let cancel =
        CancellationToken::with_timeout(Duration::from_millis(u64::from(remaining_timeout_ms)));
    let monitor_cancel = cancel.clone();
    let monitor_metrics = Arc::clone(metrics);
    let stopped = send.stopped();
    let mut recv_watch = recv;
    let monitor = tokio::spawn(async move {
        let timed_out = tokio::select! {
            stopped_code = stopped => {
                matches!(stopped_code, Ok(Some(code)) if code == QUIC_ERR_TIMEOUT)
            }
            reset_code = recv_watch.received_reset() => {
                matches!(reset_code, Ok(Some(code)) if code == QUIC_ERR_TIMEOUT)
            }
            () = tokio::time::sleep_until(deadline.deadline()) => true,
        };
        monitor_cancel.cancel();
        if timed_out {
            monitor_metrics
                .streams_timed_out
                .fetch_add(1, Ordering::Relaxed);
        } else {
            monitor_metrics
                .streams_cancelled
                .fetch_add(1, Ordering::Relaxed);
        }
    });

    let blocks = match ctx
        .handler
        .handle_search_stream_cancellable(peer, search_req, cancel.clone(), remaining_timeout_ms)
        .await
    {
        Ok(blocks) => {
            monitor.abort();
            blocks
        }
        Err(err) => {
            monitor.abort();
            return Err(err);
        }
    };

    for block in blocks {
        let payload = encode_rkyv_block(&block)?;
        let mut frame = TransportFrame::new(RpcOpcode::SearchStream, payload)
            .with_timeout_ms(remaining_timeout_ms);
        frame.header.set_flag(FLAG_CODEC_RKYV);
        write_frame(send, metrics, &frame).await?;
    }
    Ok(())
}

async fn handle_bulk_request(
    peer: SocketAddr,
    send: &mut SendStream,
    metrics: &PlaneMetrics,
    request: TransportFrame,
    ctx: &ServerContext,
) -> QuorixResult<()> {
    match request.header.opcode {
        RpcOpcode::BulkWal => {
            let (mapping_version, body) = parse_plane2_payload(&request.payload)?;
            let batch: BulkWalBatch = decode_rkyv_block(body)?;
            let response = ctx
                .handler
                .handle_bulk_wal(peer, mapping_version, batch)
                .await?;
            write_frame(send, metrics, &response).await?;
            Ok(())
        }
        RpcOpcode::SegmentChunk => {
            let (mapping_version, body) = parse_plane2_payload(&request.payload)?;
            let fetch_req: SegmentFetchRequest = decode_message(body)?;
            let blocks = ctx
                .handler
                .handle_segment_fetch(peer, fetch_req, mapping_version)
                .await?;
            for block in &blocks {
                if block.payload.len() > SEGMENT_CHUNK_BYTES {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "segment chunk payload ({} bytes) exceeds SEGMENT_CHUNK_BYTES ({SEGMENT_CHUNK_BYTES})",
                            block.payload.len()
                        ),
                    });
                }
            }
            let response_mapping_version = ctx.mapping_version.load(Ordering::Acquire);
            for block in blocks {
                let encoded = encode_rkyv_block(&block)?;
                let payload = encode_plane2_payload(response_mapping_version, &encoded);
                let mut frame = TransportFrame::new(RpcOpcode::SegmentChunk, payload);
                frame.header.set_flag(FLAG_CODEC_RKYV);
                write_frame(send, metrics, &frame).await?;
            }
            Ok(())
        }
        other => Err(QuorixError::IllegalArgument {
            reason: format!("opcode {other:?} is not permitted on Plane 2 bulk connections"),
        }),
    }
}

impl QuorixNetwork for QuicTransport {
    fn node_call(
        &self,
        peer: NodeId,
        request: NodeCallRequest,
    ) -> BoxFuture<'_, Result<NodeCallResponse, NodeCallError>> {
        Box::pin(async move {
            self.node_call_attempt(peer, request)
                .await
                .map_err(|attempt| attempt.error)
        })
    }

    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>> {
        Box::pin(async move {
            let cached = self
                .capabilities_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&peer)
                .cloned();
            if let Some(capabilities) = cached {
                let active_cluster_version =
                    HelloIdentity::from_config(&self.config).active_cluster_version();
                if let Err(err) = validate_cluster_version(
                    Some(&capabilities.node_id),
                    self.config.node_version,
                    capabilities.node_version,
                    active_cluster_version,
                ) {
                    self.capabilities_cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .remove(&peer);
                    return Err(err);
                }
                return Ok(capabilities);
            }

            let local_identity = HelloIdentity::from_config(&self.config);
            let local = local_identity.to_capabilities();
            let hello = local.to_request()?;
            let frame = TransportFrame::new(RpcOpcode::Hello, encode_message(&hello)?);
            let lease = self.control_pool.acquire(&peer).await?;
            let response = self.rpc_frame(Plane::Control, &lease, &frame).await?;
            if response.header.opcode != RpcOpcode::Hello {
                return Err(protocol_error(format!(
                    "unexpected handshake response opcode {:?}",
                    response.header.opcode
                )));
            }
            let hello_resp: HelloResponse = decode_message(&response.payload)?;
            let remote = HelloCapabilities::from_response(&hello_resp)?;
            let active_cluster_version = local_identity.active_cluster_version();
            let negotiated = negotiate_link(&local, &remote, active_cluster_version)?;
            let capabilities = PeerCapabilities {
                node_id: remote.node_id,
                cluster_name: remote.cluster_name,
                version: remote.version,
                capabilities: remote.capabilities,
                min_wire_version: remote.min_wire_ver,
                max_wire_version: remote.max_wire_ver,
                min_schema_version: remote.min_schema_version,
                max_schema_version: remote.max_schema_version,
                negotiated_wire_version: negotiated.wire_version,
                feature_bits: remote.feature_bits,
                negotiated_features: negotiated.feature_bits,
                node_version: remote.node_version,
                min_cluster_version: remote.min_cluster_version,
                max_cluster_version: remote.max_cluster_version,
                node_roles: remote.node_roles,
            };
            self.capabilities_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(peer, capabilities.clone());
            Ok(capabilities)
        })
    }

    fn send_control(
        &self,
        peer: NodeId,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let lease = self.control_pool.acquire(&peer).await?;
            self.rpc_frame(Plane::Control, &lease, &frame).await
        })
    }

    fn send_bulk_wal(
        &self,
        peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let mapping_version = self.mapping_version.load(Ordering::Acquire);
            let encoded = encode_rkyv_block(&batch)?;
            let payload = encode_plane2_payload(mapping_version, &encoded);
            let mut frame = TransportFrame::new(RpcOpcode::BulkWal, payload);
            frame.header.set_flag(FLAG_CODEC_RKYV);
            let lease = self.bulk_pool.acquire(&peer).await?;
            self.rpc_frame(Plane::Bulk, &lease, &frame).await
        })
    }

    fn open_search_stream(
        &self,
        peer: NodeId,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            let remaining_timeout_ms = req.remaining_timeout_ms;
            let stream = self
                .open_search_stream_inner(peer, req, CancellationToken::new(), remaining_timeout_ms)
                .await?;
            Ok(stream.into_receiver())
        })
    }

    fn fetch_segment_chunks(
        &self,
        peer: NodeId,
        req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        Box::pin(async move {
            let mapping_version = self.mapping_version.load(Ordering::Acquire);
            let lease = self.bulk_pool.acquire(&peer).await?;
            let metrics = Arc::clone(&self.metrics[Plane::Bulk as usize]);
            let (mut send, mut recv) = lease.connection().open_bi().await.map_err(connect_error)?;
            let encoded = encode_message(&req)?;
            let payload = encode_plane2_payload(mapping_version, &encoded);
            let request_frame = TransportFrame::new(RpcOpcode::SegmentChunk, payload);
            write_frame(&mut send, &metrics, &request_frame).await?;
            finish_stream(&mut send)?;

            let (tx, rx) = mpsc::channel::<QuorixResult<SegmentChunkBlock>>(16);
            tokio::spawn(async move {
                let _lease = lease;
                loop {
                    match read_frame(&mut recv, &metrics).await {
                        Ok(Some(frame)) => {
                            if frame.header.has_flag(FLAG_IS_ERROR) {
                                let _ = tx.send(Err(remote_error(&frame))).await;
                                break;
                            }
                            if !frame.header.has_flag(FLAG_CODEC_RKYV) {
                                let _ = tx
                                    .send(Err(protocol_error(
                                        "segment chunk frame missing FLAG_CODEC_RKYV",
                                    )))
                                    .await;
                                break;
                            }
                            let decoded = parse_plane2_payload(&frame.payload).and_then(
                                |(response_mapping_version, body)| {
                                    if response_mapping_version < mapping_version {
                                        return Err(protocol_error(format!(
                                            "stale Plane 2 response mapping_version {response_mapping_version} < {mapping_version}"
                                        )));
                                    }
                                    decode_rkyv_block::<SegmentChunkBlock>(body)
                                },
                            );
                            match decoded {
                                Ok(block) => {
                                    if block.payload.len() > SEGMENT_CHUNK_BYTES {
                                        let err = QuorixError::IllegalArgument {
                                            reason: format!(
                                                "segment chunk payload ({} bytes) exceeds SEGMENT_CHUNK_BYTES ({SEGMENT_CHUNK_BYTES})",
                                                block.payload.len()
                                            ),
                                        };
                                        let _ = tx.send(Err(err)).await;
                                        break;
                                    }
                                    if tx.send(Ok(block)).await.is_err() {
                                        break;
                                    }
                                }
                                Err(err) => {
                                    let _ = tx.send(Err(err)).await;
                                    break;
                                }
                            }
                        }
                        Ok(None) => break,
                        Err(err) => {
                            let _ = tx.send(Err(err)).await;
                            break;
                        }
                    }
                }
                metrics.rpcs_completed.fetch_add(1, Ordering::Relaxed);
                drop(tx);
            });
            Ok(rx)
        })
    }
}

/// Compile-time assertion that [`QuicTransport`] satisfies the `dyn` boundary.
const _: fn(Arc<dyn QuorixNetwork>) = |_| {};
