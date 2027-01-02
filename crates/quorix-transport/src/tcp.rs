//! 3-plane TCP+TLS 1.3 fallback transport with per-stream flow control and
//! stream-scoped cancellation.
//!
//! * **Plane 0 (control / OpenRaft)** listens on `control_port` (default `9301`)
//!   over TCP+TLS 1.3 with an eager persistent per-peer connection.
//! * **Plane 1 (search scatter-gather)** and **Plane 2 (bulk WAL / segment
//!   replication)** listen on `data_port` (default `9300`) and distinguish
//!   connections by negotiated ALPN (`quorix-p1/1`, `quorix-p2/1`). Both are
//!   lazy and idle-reaped.
//!
//! Every TCP+TLS connection carries many multiplexed logical streams (see
//! [`crate::tcp_mux`]). Per-stream 256 KiB credit windows isolate slow consumers,
//! and `CANCEL_STREAM` cancels exactly one search stream without tearing down the
//! underlying TLS connection.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use quorix_common::{BoxFuture, CancellationToken, NodeId, QuorixError, QuorixResult};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};

use crate::config::{
    BULK_ALPN, CONTROL_ALPN, Plane, PlaneStats, QuicConfig, QuicTlsConfig, SEARCH_ALPN,
    SEGMENT_CHUNK_BYTES, TlsPolicy, TransportStats,
};
use crate::negotiation::{
    HelloCapabilities, HelloIdentity, negotiate_link, validate_cluster_version,
};
use crate::network::{PeerCapabilities, QuorixNetwork, SearchStreamReceiver, SegmentChunkStream};
use crate::node_call::{
    CallAttemptError, CallClass, CallRead, CallWrite, ConnectBackoff, NodeCallError,
    NodeCallRequest, NodeCallResponse, NodeCallServer, PeerCallLimits, run_client_call,
    serve_node_call_as,
};
use crate::proto_codec::{
    HelloRequest, HelloResponse, SegmentFetchRequest, TransportSearchRequest, decode_message,
    encode_message,
};
use crate::quic::{CancellableSearchStream, PLANE2_METADATA_HEADER_LEN, QuicServerHandler};
use crate::rkyv_codec::{
    BulkWalBatch, SearchHitBlock, SegmentChunkBlock, decode_rkyv_block, encode_rkyv_block,
};
use crate::tcp_mux::{
    MUX_ERR_CANCELLED, MUX_ERR_TIMEOUT, MuxConfig, MuxConnection, MuxStream, accept_tls_server,
    connect_tls_client, default_mux_config,
};
use crate::timeout::RequestDeadline;
use crate::wire::{
    FLAG_CODEC_RKYV, FLAG_IS_ERROR, FLAG_IS_RESPONSE, MAX_FRAME_PAYLOAD_LEN, RpcOpcode,
    TransportFrame, W3C_TRACE_TLV_LEN, WIRE_HEADER_LEN, decode_frame, encode_frame,
};

/// Poll interval used to observe atomic [`CancellationToken`] cancellation without a waker.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_micros(100);

/// Length-prefix size for frames carried inside a mux stream (`u32` little-endian).
const STREAM_LENGTH_PREFIX_LEN: usize = 4;

/// Maximum valid length-prefixed frame size on the wire.
const MAX_STREAM_FRAME_LEN: usize = MAX_FRAME_PAYLOAD_LEN + WIRE_HEADER_LEN + W3C_TRACE_TLV_LEN;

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
    slot: tokio::sync::Mutex<Option<Arc<MuxConnection>>>,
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

struct ConnectionLease {
    entry: Arc<PooledConnection>,
    connection: Arc<MuxConnection>,
}

impl ConnectionLease {
    fn connection(&self) -> &Arc<MuxConnection> {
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
    client_config: Arc<rustls::ClientConfig>,
    server_name: String,
    peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>>,
    entries: tokio::sync::Mutex<HashMap<NodeId, Arc<PooledConnection>>>,
    metrics: Arc<PlaneMetrics>,
    mux_config: MuxConfig,
    connect_timeout: Duration,
    stopped: AtomicBool,
}

impl ConnectionPool {
    fn new(
        client_config: Arc<rustls::ClientConfig>,
        server_name: String,
        peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>>,
        metrics: Arc<PlaneMetrics>,
        mux_config: MuxConfig,
        connect_timeout: Duration,
    ) -> Self {
        Self {
            client_config,
            server_name,
            peers,
            entries: tokio::sync::Mutex::new(HashMap::new()),
            metrics,
            mux_config,
            connect_timeout,
            stopped: AtomicBool::new(false),
        }
    }

    fn peer_addr(&self, peer: &NodeId, plane: Plane) -> QuorixResult<SocketAddr> {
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

    async fn entry(&self, peer: &NodeId) -> Arc<PooledConnection> {
        let mut entries = self.entries.lock().await;
        Arc::clone(
            entries
                .entry(peer.clone())
                .or_insert_with(|| Arc::new(PooledConnection::new())),
        )
    }

    async fn acquire(&self, peer: &NodeId, plane: Plane) -> QuorixResult<ConnectionLease> {
        self.acquire_with(peer, plane, false).await
    }

    /// Like [`Self::acquire`], but fails at once while the peer is in reconnect backoff.
    async fn acquire_gated(&self, peer: &NodeId, plane: Plane) -> QuorixResult<ConnectionLease> {
        self.acquire_with(peer, plane, true).await
    }

    async fn acquire_with(
        &self,
        peer: &NodeId,
        plane: Plane,
        gated: bool,
    ) -> QuorixResult<ConnectionLease> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(QuorixError::ServiceUnavailable {
                reason: "transport is shutting down".to_owned(),
            });
        }
        let addr = self.peer_addr(peer, plane)?;
        let entry = self.entry(peer).await;
        entry.in_flight.fetch_add(1, Ordering::AcqRel);
        entry.touch();
        match self.ensure_live_connection(&entry, addr, gated).await {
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
    ) -> QuorixResult<Arc<MuxConnection>> {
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
            && !existing.is_closed()
            && connected_to == Some(addr)
        {
            return Ok(Arc::clone(existing));
        }
        if let Some(old) = slot.take() {
            // Closed, or opened to an address the peer no longer has.
            old.close();
            decrement_active(&self.metrics.active_connections);
        }
        if gated && let Some(left) = entry.backoff.remaining() {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!("peer {addr} is unreachable, next connect attempt in {left:?}"),
            });
        }

        let connection = match connect_tls_client(
            addr,
            Arc::clone(&self.client_config),
            &self.server_name,
            self.mux_config,
            self.connect_timeout,
        )
        .await
        {
            Ok(connection) => {
                if self.stopped.load(Ordering::Acquire) {
                    connection.close();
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
        *slot = Some(Arc::clone(&connection));
        self.metrics
            .active_connections
            .fetch_add(1, Ordering::Release);
        Ok(connection)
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
                if !connection.is_closed() {
                    connection.close();
                }
                decrement_active(&self.metrics.active_connections);
                self.metrics.idle_reaps.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Closes and forgets the connection to `peer`.
    async fn drop_peer(&self, peer: &NodeId) {
        let entry = self.entries.lock().await.remove(peer);
        if let Some(entry) = entry {
            let mut slot = entry.slot.lock().await;
            if let Some(connection) = slot.take() {
                connection.close();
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
            connection: Arc::clone(&connection),
        };
        let keep_open = if !connection.is_closed() {
            let deadline = tokio::time::Instant::now() + timeout;
            match connection.open_stream() {
                Ok(stream) => {
                    let stream = Arc::new(stream);
                    let request = NodeCallRequest::new(class, method, Vec::new(), timeout);
                    match run_client_call(
                        CallRead::Mux(Arc::clone(&stream)),
                        CallWrite::Mux(stream),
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
                Err(_) => {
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
            .is_some_and(|current| Arc::ptr_eq(current, &connection))
        {
            slot.take();
            connection.close();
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

    async fn stop_all(&self) {
        self.stopped.store(true, Ordering::Release);
        let entries: Vec<Arc<PooledConnection>> = {
            let map = self.entries.lock().await;
            map.values().cloned().collect()
        };
        for entry in entries {
            let mut slot = entry.slot.lock().await;
            if let Some(connection) = slot.take() {
                connection.close();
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

/// 3-plane TCP+TLS 1.3 fallback transport implementing [`QuorixNetwork`].
pub struct TcpTransport {
    config: QuicConfig,
    server_name: String,
    tls_policy: TlsPolicy,
    hot_certs: Arc<crate::mtls::HotReloadTransportCerts>,
    peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>>,
    metrics: [Arc<PlaneMetrics>; 3],
    control_pool: Arc<ConnectionPool>,
    search_pool: Arc<ConnectionPool>,
    bulk_pool: Arc<ConnectionPool>,
    control_addr: SocketAddr,
    data_addr: SocketAddr,
    client_configs: [Arc<rustls::ClientConfig>; 3],
    mapping_version: Arc<AtomicU64>,
    capabilities_cache: Mutex<HashMap<NodeId, PeerCapabilities>>,
    mux_config: MuxConfig,
    shutdown_tx: watch::Sender<bool>,
    /// The accept loops; each owns its listener.
    accept_tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    identity: HelloIdentity,
    call_limits: Mutex<HashMap<NodeId, Arc<PeerCallLimits>>>,
    next_generation: AtomicU64,
}

impl std::fmt::Debug for TcpTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TcpTransport")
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

fn protocol_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn error_frame(err: &QuorixError) -> TransportFrame {
    let mut frame = TransportFrame::new(RpcOpcode::Error, err.to_string().into_bytes());
    frame.header.set_flag(FLAG_IS_ERROR | FLAG_IS_RESPONSE);
    frame
}

fn remote_error(frame: &TransportFrame) -> QuorixError {
    let reason = String::from_utf8_lossy(&frame.payload).into_owned();
    if reason.contains("version mismatch") {
        return QuorixError::IllegalArgument { reason };
    }
    QuorixError::Internal {
        reason: format!("remote transport error: {reason}"),
        caused_by: None,
    }
}

fn encode_plane2_payload(mapping_version: u64, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(PLANE2_METADATA_HEADER_LEN + body.len());
    payload.extend_from_slice(&mapping_version.to_le_bytes());
    payload.extend_from_slice(body);
    payload
}

fn parse_plane2_payload(payload: &[u8]) -> QuorixResult<(u64, &[u8])> {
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

async fn wait_for_cancel(cancel: &CancellationToken, drop_cancel: &CancellationToken) {
    loop {
        if cancel.is_cancelled() || drop_cancel.is_cancelled() {
            return;
        }
        tokio::time::sleep(CANCEL_POLL_INTERVAL).await;
    }
}

async fn write_mux_frame(
    stream: &MuxStream,
    metrics: &PlaneMetrics,
    frame: &TransportFrame,
) -> QuorixResult<()> {
    let encoded = encode_frame(frame)?;
    let prefix_len = u32::try_from(encoded.len()).map_err(|_| QuorixError::IllegalArgument {
        reason: format!(
            "transport frame ({} bytes) exceeds u32 length prefix",
            encoded.len()
        ),
    })?;
    stream.write_all(&prefix_len.to_le_bytes()).await?;
    stream.write_all(&encoded).await?;
    metrics.bytes_sent.fetch_add(
        (STREAM_LENGTH_PREFIX_LEN + encoded.len()) as u64,
        Ordering::Relaxed,
    );
    Ok(())
}

async fn read_mux_frame(
    stream: &MuxStream,
    metrics: &PlaneMetrics,
) -> QuorixResult<Option<TransportFrame>> {
    let mut len_buf = [0u8; STREAM_LENGTH_PREFIX_LEN];
    let mut first = [0u8; 1];
    let n = stream.read(&mut first).await?;
    if n == 0 {
        return Ok(None);
    }
    len_buf[0] = first[0];
    stream.read_exact(&mut len_buf[1..]).await?;
    let frame_len = u32::from_le_bytes(len_buf) as usize;
    if frame_len > MAX_STREAM_FRAME_LEN {
        return Err(protocol_error(format!(
            "TCP+TLS mux stream frame length {frame_len} exceeds maximum {MAX_STREAM_FRAME_LEN}"
        )));
    }
    // Grow with the bytes that arrive instead of trusting the length field.
    let mut frame_buf = Vec::with_capacity(frame_len.min(64 * 1024));
    while frame_buf.len() < frame_len {
        let start = frame_buf.len();
        let step = (frame_len - start).min(64 * 1024);
        frame_buf.resize(start + step, 0);
        let n = stream.read(&mut frame_buf[start..]).await?;
        if n == 0 {
            return Err(io_error("TCP+TLS mux stream reached FIN inside a frame"));
        }
        frame_buf.truncate(start + n);
    }
    metrics.bytes_recv.fetch_add(
        (STREAM_LENGTH_PREFIX_LEN + frame_len) as u64,
        Ordering::Relaxed,
    );
    let frame = decode_frame(&frame_buf)?;
    Ok(Some(frame))
}

impl TcpTransport {
    /// Binds the Plane 0 control TCP listener and the Plane 1/2 data TCP listener,
    /// starts accept loops and lazy-connection reapers, and returns the transport.
    pub async fn bind(
        config: QuicConfig,
        tls: QuicTlsConfig,
        handler: Arc<dyn QuicServerHandler>,
    ) -> QuorixResult<Arc<Self>> {
        let server_name = tls.server_name().to_owned();
        let tls_policy = tls.policy();
        let mux_config = default_mux_config();

        let control_server_tls = Arc::new(tls.build_server_config(&[CONTROL_ALPN])?);
        let data_server_tls = Arc::new(tls.build_server_config(&[SEARCH_ALPN, BULK_ALPN])?);
        let control_client_tls = Arc::new(tls.build_client_config(&[CONTROL_ALPN])?);
        let search_client_tls = Arc::new(tls.build_client_config(&[SEARCH_ALPN])?);
        let bulk_client_tls = Arc::new(tls.build_client_config(&[BULK_ALPN])?);

        let control_listener =
            TcpListener::bind(SocketAddr::new(config.bind_ip, config.control_port))
                .await
                .map_err(|err| {
                    io_error(format!(
                        "failed to bind Plane 0 TCP listener on {}:{}: {err}",
                        config.bind_ip, config.control_port
                    ))
                })?;
        let data_listener = TcpListener::bind(SocketAddr::new(config.bind_ip, config.data_port))
            .await
            .map_err(|err| {
                io_error(format!(
                    "failed to bind Plane 1/2 TCP listener on {}:{}: {err}",
                    config.bind_ip, config.data_port
                ))
            })?;
        let control_addr = control_listener
            .local_addr()
            .map_err(|err| io_error(format!("failed to read Plane 0 local addr: {err}")))?;
        let data_addr = data_listener
            .local_addr()
            .map_err(|err| io_error(format!("failed to read Plane 1/2 local addr: {err}")))?;

        let metrics = [
            Arc::new(PlaneMetrics::default()),
            Arc::new(PlaneMetrics::default()),
            Arc::new(PlaneMetrics::default()),
        ];
        let peers: Arc<RwLock<HashMap<NodeId, PeerAddresses>>> =
            Arc::new(RwLock::new(HashMap::new()));
        let mapping_version = Arc::new(AtomicU64::new(config.mapping_version));

        let control_pool = Arc::new(ConnectionPool::new(
            Arc::clone(&control_client_tls),
            server_name.clone(),
            Arc::clone(&peers),
            Arc::clone(&metrics[Plane::Control as usize]),
            mux_config,
            config.connect_timeout,
        ));
        let search_pool = Arc::new(ConnectionPool::new(
            Arc::clone(&search_client_tls),
            server_name.clone(),
            Arc::clone(&peers),
            Arc::clone(&metrics[Plane::Search as usize]),
            mux_config,
            config.connect_timeout,
        ));
        let bulk_pool = Arc::new(ConnectionPool::new(
            Arc::clone(&bulk_client_tls),
            server_name.clone(),
            Arc::clone(&peers),
            Arc::clone(&metrics[Plane::Bulk as usize]),
            mux_config,
            config.connect_timeout,
        ));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let identity = HelloIdentity::from_config(&config);
        let calls = NodeCallServer::new(
            Arc::clone(&handler),
            identity.clone(),
            tls.mtls_enabled(),
            config.max_control_calls_per_peer,
            config.max_bulk_calls_per_peer,
        );
        let context = Arc::new(ServerContext {
            handler,
            calls,
            identity: identity.clone(),
            metrics: [
                Arc::clone(&metrics[0]),
                Arc::clone(&metrics[1]),
                Arc::clone(&metrics[2]),
            ],
            mapping_version: Arc::clone(&mapping_version),
        });

        // Plane 0 control accept loop.
        let control_ctx = Arc::clone(&context);
        let control_server = Arc::clone(&control_server_tls);
        let mut control_shutdown = shutdown_rx.clone();
        let accept_control = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    changed = control_shutdown.changed() => {
                        if changed.is_err() || *control_shutdown.borrow() {
                            break;
                        }
                    }
                    accepted = control_listener.accept() => {
                        let Ok((sock, peer)) = accepted else {
                            continue;
                        };
                        let ctx = Arc::clone(&control_ctx);
                        let conn_shutdown = control_shutdown.clone();
                        let server_tls = Arc::clone(&control_server);
                        tokio::spawn(async move {
                            let Ok(connection) = accept_tls_server(
                                sock,
                                server_tls,
                                Some(CONTROL_ALPN),
                                mux_config,
                            ).await else {
                                return;
                            };
                            serve_control_connection(connection, peer, ctx, conn_shutdown).await;
                        });
                    }
                }
            }
        });

        // Plane 1/2 data accept loop, routed by negotiated ALPN.
        let data_ctx = Arc::clone(&context);
        let data_server = Arc::clone(&data_server_tls);
        let mut data_shutdown = shutdown_rx;
        let accept_data = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    changed = data_shutdown.changed() => {
                        if changed.is_err() || *data_shutdown.borrow() {
                            break;
                        }
                    }
                    accepted = data_listener.accept() => {
                        let Ok((sock, peer)) = accepted else {
                            continue;
                        };
                        let ctx = Arc::clone(&data_ctx);
                        let conn_shutdown = data_shutdown.clone();
                        let server_tls = Arc::clone(&data_server);
                        tokio::spawn(async move {
                            let Ok(connection) = accept_tls_server(
                                sock,
                                server_tls,
                                None,
                                mux_config,
                            ).await else {
                                return;
                            };
                            let plane = match connection.alpn_protocol().as_deref() {
                                Some(alpn) if alpn == SEARCH_ALPN => Plane::Search,
                                Some(alpn) if alpn == BULK_ALPN => Plane::Bulk,
                                _ => {
                                    connection.close();
                                    return;
                                }
                            };
                            serve_data_connection(connection, plane, peer, ctx, conn_shutdown).await;
                        });
                    }
                }
            }
        });

        spawn_idle_reaper(Arc::clone(&search_pool), config.search_idle_timeout);
        spawn_idle_reaper(Arc::clone(&bulk_pool), config.bulk_idle_timeout);

        Ok(Arc::new(Self {
            config,
            server_name,
            tls_policy,
            hot_certs: Arc::clone(tls.hot_certs()),
            peers,
            metrics: [
                Arc::clone(&metrics[0]),
                Arc::clone(&metrics[1]),
                Arc::clone(&metrics[2]),
            ],
            control_pool,
            search_pool,
            bulk_pool,
            control_addr,
            data_addr,
            client_configs: [control_client_tls, search_client_tls, bulk_client_tls],
            mapping_version,
            capabilities_cache: Mutex::new(HashMap::new()),
            mux_config,
            shutdown_tx,
            accept_tasks: Mutex::new(vec![accept_control, accept_data]),
            identity,
            call_limits: Mutex::new(HashMap::new()),
            next_generation: AtomicU64::new(0),
        }))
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

    /// Closes the search and bulk connections to `peer`.
    pub async fn drop_data_connections(&self, peer: &NodeId) {
        self.search_pool.drop_peer(peer).await;
        self.bulk_pool.drop_peer(peer).await;
    }

    /// Closes the search connection to `peer` and probes its existing bulk connection with
    /// `method`, closing it unless it answers and satisfies `keep`.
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
    /// connections with `method` (control first), closing any that are dead or do not satisfy
    /// `keep`.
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

    /// Returns the bound Plane 0 control TCP address.
    #[must_use]
    pub fn control_addr(&self) -> SocketAddr {
        self.control_addr
    }

    /// Returns the bound Plane 1/2 data TCP address.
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

    /// Returns the mux configuration used by new connections.
    #[must_use]
    pub const fn mux_config(&self) -> MuxConfig {
        self.mux_config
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

    /// Opens a cancellable streamed shard-search response from `peer` on Plane 1.
    ///
    /// The `remaining_timeout_ms` budget is propagated in both the 24-byte wire header
    /// and [`TransportSearchRequest::remaining_timeout_ms`]. When `cancel` fires, the
    /// returned handle is dropped, or the monotonic budget expires, `CANCEL_STREAM` is
    /// transmitted for this logical stream only; the TCP+TLS connection stays open.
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

        let lease = self.search_pool.acquire(&peer, Plane::Search).await?;
        let metrics = Arc::clone(&self.metrics[Plane::Search as usize]);
        let stream = lease.connection().open_stream()?;
        let payload = encode_message(&req)?;
        let request_frame =
            TransportFrame::new(RpcOpcode::SearchStream, payload).with_timeout_ms(hop_remaining);
        write_mux_frame(&stream, &metrics, &request_frame).await?;
        stream.finish()?;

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
                    frame = read_mux_frame(&stream, &metrics) => Event::Frame(frame),
                };
                match event {
                    Event::Cancelled | Event::ReceiverDropped => {
                        stream.cancel(MUX_ERR_CANCELLED);
                        metrics.streams_cancelled.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    Event::TimedOut => {
                        stream.cancel(MUX_ERR_TIMEOUT);
                        metrics.streams_timed_out.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    Event::Frame(Ok(Some(frame))) => {
                        if frame.header.has_flag(FLAG_IS_ERROR) {
                            let _ = tx.send(Err(remote_error(&frame))).await;
                            break;
                        }
                        if !frame.header.has_flag(FLAG_CODEC_RKYV) {
                            let _ = tx
                                .send(Err(protocol_error(
                                    "search response frame missing FLAG_CODEC_RKYV",
                                )))
                                .await;
                            break;
                        }
                        match decode_rkyv_block::<SearchHitBlock>(&frame.payload) {
                            Ok(block) => {
                                if tx.send(Ok(block)).await.is_err() {
                                    stream.cancel(MUX_ERR_CANCELLED);
                                    metrics.streams_cancelled.fetch_add(1, Ordering::Relaxed);
                                    break;
                                }
                            }
                            Err(err) => {
                                let _ = tx.send(Err(err)).await;
                                break;
                            }
                        }
                    }
                    Event::Frame(Ok(None)) => break,
                    Event::Frame(Err(err)) => {
                        let _ = tx.send(Err(err)).await;
                        break;
                    }
                }
            }
            metrics.rpcs_completed.fetch_add(1, Ordering::Relaxed);
        });

        Ok(CancellableSearchStream::from_parts(rx, drop_cancel))
    }

    /// Closes all pooled connections and stops the TCP accept loops.
    pub async fn shutdown(&self) {
        // Stop outbound dials and accept loops before closing active pools so a closing bulk
        // stream cannot open a new control connection or accept a fallback peer.
        self.control_pool.stopped.store(true, Ordering::Release);
        self.search_pool.stopped.store(true, Ordering::Release);
        self.bulk_pool.stopped.store(true, Ordering::Release);
        let _ = self.shutdown_tx.send(true);
        self.control_pool.stop_all().await;
        self.search_pool.stop_all().await;
        self.bulk_pool.stop_all().await;
        // The ports are free once the accept loops have dropped their listeners.
        let tasks = std::mem::take(
            &mut *self
                .accept_tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        for task in tasks {
            let _ = task.await;
        }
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

    async fn rpc_frame(
        &self,
        plane: Plane,
        lease: &ConnectionLease,
        frame: &TransportFrame,
    ) -> QuorixResult<TransportFrame> {
        let metrics = &self.metrics[plane as usize];
        let stream = lease.connection().open_stream()?;
        write_mux_frame(&stream, metrics, frame).await?;
        stream.finish()?;
        let response =
            read_mux_frame(&stream, metrics)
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
        let plane = class.plane();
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
        let lease = match tokio::time::timeout_at(deadline, pool.acquire_gated(&peer, plane)).await
        {
            Ok(Ok(lease)) => lease,
            Ok(Err(err)) => {
                let reason = NodeCallError::from_quorix(&err, false).reason;
                return Err(unsent(NodeCallError::unreachable(reason), request));
            }
            Err(_) => return Err(unsent(NodeCallError::timed_out(false), request)),
        };
        let stream = match lease.connection().open_stream() {
            Ok(stream) => Arc::new(stream),
            Err(err) => {
                let reason = NodeCallError::from_quorix(&err, false).reason;
                return Err(unsent(NodeCallError::unreachable(reason), request));
            }
        };
        let connection = Arc::clone(lease.connection());
        let received = connection.bytes_received();
        let result = run_client_call(
            CallRead::Mux(Arc::clone(&stream)),
            CallWrite::Mux(stream),
            &self.identity,
            &peer,
            request,
            deadline,
            Box::new((permit, lease)),
        )
        .await;
        if let Err(error) = &result
            && error.status == 408
            && connection.bytes_received() == received
        {
            // No plaintext bytes arrived during the entire call: the peer may have vanished or
            // restarted without sending RST, leaving a half-open socket. Closing here forces the
            // next call to reconnect instead of waiting for OS TCP timeouts.
            connection.close();
        }
        result.map_err(|error| CallAttemptError {
            error,
            request: None,
        })
    }

    /// Probes the negotiated ALPN of a fresh TCP+TLS connection to `peer` on `plane`.
    pub async fn probe_alpn(&self, peer: NodeId, plane: Plane) -> QuorixResult<Vec<u8>> {
        let addr = self.peer_address(&peer, plane)?;
        let connection = connect_tls_client(
            addr,
            Arc::clone(&self.client_configs[plane as usize]),
            &self.server_name,
            self.mux_config,
            self.config.connect_timeout,
        )
        .await?;
        let alpn = connection
            .alpn_protocol()
            .ok_or_else(|| protocol_error("peer did not negotiate an ALPN protocol"))?;
        connection.close();
        Ok(alpn)
    }

    /// Confirms that TLS 1.3 over TCP never negotiates 0-RTT with the strict policy.
    ///
    /// Always returns `Ok(false)` and increments `zero_rtt_rejected`, matching the
    /// QUIC transport contract.
    pub async fn probe_zero_rtt(&self, peer: NodeId, plane: Plane) -> QuorixResult<bool> {
        let _ = self.probe_alpn(peer, plane).await?;
        self.metrics[plane as usize]
            .zero_rtt_rejected
            .fetch_add(1, Ordering::Relaxed);
        Ok(false)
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
        match pool.acquire_gated(&peer, Plane::Control).await {
            Ok(lease) => {
                let connection = Arc::clone(lease.connection());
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

/// Waits for the next stream; closes the connection when the transport shuts down.
async fn accept_or_shutdown(
    connection: &Arc<MuxConnection>,
    shutdown: &mut watch::Receiver<bool>,
) -> Option<MuxStream> {
    loop {
        tokio::select! {
            biased;
            changed = shutdown.changed() => {
                if changed.is_err() || *shutdown.borrow() {
                    connection.close();
                    return None;
                }
            }
            stream = connection.accept() => return stream,
        }
    }
}

async fn serve_control_connection(
    connection: Arc<MuxConnection>,
    peer: SocketAddr,
    ctx: Arc<ServerContext>,
    mut shutdown: watch::Receiver<bool>,
) {
    let subject = connection.peer_subject();
    while let Some(stream) = accept_or_shutdown(&connection, &mut shutdown).await {
        let ctx = Arc::clone(&ctx);
        let stream = Arc::new(stream);
        let subject = subject.clone();
        tokio::spawn(async move {
            let _ = handle_control_stream(peer, subject, &stream, ctx).await;
        });
    }
}

async fn handle_control_stream(
    peer: SocketAddr,
    subject: Option<String>,
    stream: &Arc<MuxStream>,
    ctx: Arc<ServerContext>,
) -> QuorixResult<()> {
    let metrics = &ctx.metrics[Plane::Control as usize];
    let request = match read_mux_frame(stream, metrics).await {
        Ok(Some(frame)) => frame,
        Ok(None) => return Ok(()),
        Err(err) => {
            let frame = error_frame(&err);
            let _ = write_mux_frame(stream, metrics, &frame).await;
            let _ = stream.finish();
            return Err(err);
        }
    };

    if request.header.opcode == RpcOpcode::NodeCall {
        serve_node_call_as(
            Arc::clone(&ctx.calls),
            Plane::Control,
            request,
            CallRead::Mux(Arc::clone(stream)),
            CallWrite::Mux(Arc::clone(stream)),
            peer,
            subject,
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
        ctx.handler.handle_control(peer, request).await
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
    write_mux_frame(stream, metrics, &frame).await?;
    stream.finish()?;
    Ok(())
}

async fn serve_data_connection(
    connection: Arc<MuxConnection>,
    plane: Plane,
    peer: SocketAddr,
    ctx: Arc<ServerContext>,
    mut shutdown: watch::Receiver<bool>,
) {
    let subject = connection.peer_subject();
    while let Some(stream) = accept_or_shutdown(&connection, &mut shutdown).await {
        let ctx = Arc::clone(&ctx);
        let stream = Arc::new(stream);
        let subject = subject.clone();
        tokio::spawn(async move {
            let _ = handle_data_stream(plane, peer, subject, &stream, ctx).await;
        });
    }
}

async fn handle_data_stream(
    plane: Plane,
    peer: SocketAddr,
    subject: Option<String>,
    stream: &Arc<MuxStream>,
    ctx: Arc<ServerContext>,
) -> QuorixResult<()> {
    let metrics = &ctx.metrics[plane as usize];
    let request = match read_mux_frame(stream, metrics).await {
        Ok(Some(frame)) => frame,
        Ok(None) => return Ok(()),
        Err(err) => {
            let frame = error_frame(&err);
            let _ = write_mux_frame(stream, metrics, &frame).await;
            let _ = stream.finish();
            return Err(err);
        }
    };

    if plane == Plane::Bulk && request.header.opcode == RpcOpcode::NodeCall {
        serve_node_call_as(
            Arc::clone(&ctx.calls),
            Plane::Bulk,
            request,
            CallRead::Mux(Arc::clone(stream)),
            CallWrite::Mux(Arc::clone(stream)),
            peer,
            subject,
        )
        .await;
        return Ok(());
    }

    let outcome: QuorixResult<()> = match plane {
        Plane::Search => handle_search_request(peer, stream, metrics, request, &ctx).await,
        Plane::Bulk => handle_bulk_request(peer, stream, metrics, request, &ctx).await,
        Plane::Control => unreachable!("control plane never routed to data handler"),
    };

    match outcome {
        Ok(()) => stream.finish(),
        Err(err) => {
            let frame = error_frame(&err);
            let _ = write_mux_frame(stream, metrics, &frame).await;
            let _ = stream.finish();
            Err(err)
        }
    }
}

async fn handle_search_request(
    peer: SocketAddr,
    stream: &MuxStream,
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

    let deadline = RequestDeadline::from_remaining_ms(remaining_timeout_ms);
    let control = stream.control();
    let cancel = CancellationToken::new();
    let monitor_cancel = cancel.clone();
    let monitor_metrics = Arc::clone(metrics);
    let monitor = tokio::spawn(async move {
        let timed_out = tokio::select! {
            code = control.wait_remote_cancel() => code == MUX_ERR_TIMEOUT,
            () = tokio::time::sleep_until(deadline.deadline()) => true,
        };
        if timed_out {
            monitor_metrics
                .streams_timed_out
                .fetch_add(1, Ordering::Relaxed);
        } else {
            monitor_metrics
                .streams_cancelled
                .fetch_add(1, Ordering::Relaxed);
        }
        monitor_cancel.cancel();
    });

    let blocks = match ctx
        .handler
        .handle_search_stream_cancellable(peer, search_req, cancel, remaining_timeout_ms)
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
        write_mux_frame(stream, metrics, &frame).await?;
    }
    Ok(())
}

async fn handle_bulk_request(
    peer: SocketAddr,
    stream: &MuxStream,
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
            write_mux_frame(stream, metrics, &response).await?;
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
                write_mux_frame(stream, metrics, &frame).await?;
            }
            Ok(())
        }
        other => Err(QuorixError::IllegalArgument {
            reason: format!("opcode {other:?} is not permitted on Plane 2 bulk connections"),
        }),
    }
}

impl QuorixNetwork for TcpTransport {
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
            let lease = self.control_pool.acquire(&peer, Plane::Control).await?;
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
            let lease = self.control_pool.acquire(&peer, Plane::Control).await?;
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
            let lease = self.bulk_pool.acquire(&peer, Plane::Bulk).await?;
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
            let lease = self.bulk_pool.acquire(&peer, Plane::Bulk).await?;
            let metrics = Arc::clone(&self.metrics[Plane::Bulk as usize]);
            let stream = lease.connection().open_stream()?;
            let encoded = encode_message(&req)?;
            let payload = encode_plane2_payload(mapping_version, &encoded);
            let request_frame = TransportFrame::new(RpcOpcode::SegmentChunk, payload);
            write_mux_frame(&stream, &metrics, &request_frame).await?;
            stream.finish()?;

            let (tx, rx) = mpsc::channel::<QuorixResult<SegmentChunkBlock>>(16);
            tokio::spawn(async move {
                let _lease = lease;
                loop {
                    match read_mux_frame(&stream, &metrics).await {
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
                                        stream.cancel(MUX_ERR_CANCELLED);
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

/// Compile-time assertion that [`TcpTransport`] satisfies the `dyn` boundary.
const _: fn(Arc<dyn QuorixNetwork>) = |_| {};
