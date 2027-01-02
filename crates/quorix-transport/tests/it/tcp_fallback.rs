//! QUIC vs TCP+TLS 1.3 parity, 32-stream cancellation isolation, per-stream
//! window credit backpressure, and automatic UDP -> TCP fallback tests.

use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use quorix_common::{BoxFuture, CancellationToken, NodeId, QuorixError, QuorixResult};
use quorix_transport::config::test_support::{
    LoopbackCertificates, generate_loopback_certificates,
};
use quorix_transport::{
    AdaptiveTransport, BULK_ALPN, BulkWalBatch, BulkWalOp, BulkWalOpKind, CONTROL_ALPN,
    DEFAULT_MAX_DATA_FRAME_BYTES, DEFAULT_STREAM_WINDOW_BYTES, FLAG_IS_RESPONSE, Plane, QuicConfig,
    QuicServerHandler, QuicTlsConfig, QuicTransport, QuorixNetwork, RpcOpcode, SEARCH_ALPN,
    SEGMENT_CHUNK_BYTES, SearchHitBlock, SegmentChunkBlock, SegmentFetchRequest, SelectedTransport,
    TcpTransport, TlsPolicy, TransportFrame, TransportHit, TransportMode, TransportSearchRequest,
    W3cTraceContext,
};

const NORMAL_BLOCK_PAYLOAD_BYTES: usize = 32 * 1024;

struct TestHandler {
    segment: Vec<u8>,
    control_calls: AtomicU64,
    bulk_batches: Mutex<Vec<(u64, BulkWalBatch)>>,
    segment_mapping_versions: Mutex<Vec<u64>>,
    search_requests: Mutex<Vec<(String, u32)>>,
    slow_started: AtomicBool,
    slow_cancelled: AtomicBool,
    slow_cancel_token: Mutex<Option<CancellationToken>>,
    fast_started: AtomicUsize,
    release_fast: AtomicBool,
}

impl TestHandler {
    fn new(segment: Vec<u8>) -> Self {
        Self {
            segment,
            control_calls: AtomicU64::new(0),
            bulk_batches: Mutex::new(Vec::new()),
            segment_mapping_versions: Mutex::new(Vec::new()),
            search_requests: Mutex::new(Vec::new()),
            slow_started: AtomicBool::new(false),
            slow_cancelled: AtomicBool::new(false),
            slow_cancel_token: Mutex::new(None),
            fast_started: AtomicUsize::new(0),
            release_fast: AtomicBool::new(false),
        }
    }

    fn remote_cancel_token(&self) -> CancellationToken {
        self.slow_cancel_token
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("slow handler did not receive a cancellation token")
    }

    fn normal_blocks(req: &TransportSearchRequest) -> Vec<SearchHitBlock> {
        let block_one = SearchHitBlock {
            shard_id: req.shard_id,
            total_hits: 3,
            max_score: 9.5,
            hits: vec![
                TransportHit {
                    index: req.index.clone(),
                    doc_id: format!("{}-doc-1", req.index),
                    score: 9.5,
                    source: req.query_bytes.clone(),
                },
                TransportHit {
                    index: req.index.clone(),
                    doc_id: format!("{}-doc-2", req.index),
                    score: 4.0,
                    source: b"{\"two\":2}".to_vec(),
                },
            ],
        };
        let block_two = SearchHitBlock {
            shard_id: req.shard_id,
            total_hits: 3,
            max_score: 9.5,
            hits: vec![TransportHit {
                index: req.index.clone(),
                doc_id: format!("{}-doc-3", req.index),
                score: 1.5,
                source: b"{\"three\":3}".to_vec(),
            }],
        };
        vec![block_one, block_two]
    }

    fn big_blocks(req: &TransportSearchRequest, count: usize) -> Vec<SearchHitBlock> {
        let payload = vec![0x5Au8; NORMAL_BLOCK_PAYLOAD_BYTES];
        (0..count)
            .map(|i| SearchHitBlock {
                shard_id: req.shard_id,
                total_hits: count as u64,
                max_score: 1.0,
                hits: vec![TransportHit {
                    index: req.index.clone(),
                    doc_id: format!("{}-big-{i}", req.index),
                    score: 1.0,
                    source: payload.clone(),
                }],
            })
            .collect()
    }
}

fn chunk_checksum(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|index| {
            let x = (index as u32).wrapping_mul(0x9E37_79B1);
            seed ^ (x >> 24) as u8 ^ (index % 251) as u8
        })
        .collect()
}

impl QuicServerHandler for TestHandler {
    fn handle_control(
        &self,
        _peer: std::net::SocketAddr,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            self.control_calls.fetch_add(1, Ordering::Relaxed);
            let opcode = if frame.header.opcode == RpcOpcode::Ping {
                RpcOpcode::Pong
            } else {
                frame.header.opcode
            };
            let mut response = TransportFrame::new(opcode, frame.payload.clone())
                .with_flags(FLAG_IS_RESPONSE)
                .with_timeout_ms(frame.header.remaining_timeout_ms)
                .with_security_epoch(frame.header.security_epoch);
            if let Some(trace) = frame.trace {
                response = response.with_trace(trace);
            }
            Ok(response)
        })
    }

    fn handle_bulk_wal(
        &self,
        _peer: std::net::SocketAddr,
        mapping_version: u64,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            self.bulk_batches
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((mapping_version, batch));
            Ok(TransportFrame::new(RpcOpcode::BulkWal, Vec::new()).with_flags(FLAG_IS_RESPONSE))
        })
    }

    fn handle_search_stream(
        &self,
        _peer: std::net::SocketAddr,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move {
            self.search_requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((req.index.clone(), req.shard_id));
            Ok(Self::normal_blocks(&req))
        })
    }

    fn handle_search_stream_cancellable(
        &self,
        _peer: std::net::SocketAddr,
        req: TransportSearchRequest,
        cancel: CancellationToken,
        _remaining_timeout_ms: u32,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move {
            if req.index == "cancel-me" {
                *self
                    .slow_cancel_token
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(cancel.clone());
                self.slow_started.store(true, Ordering::Release);
                loop {
                    if cancel.is_cancelled() {
                        self.slow_cancelled.store(true, Ordering::Release);
                        return Err(QuorixError::TaskCancelled {
                            reason: "remote shard cancelled via CANCEL_STREAM".to_owned(),
                        });
                    }
                    tokio::time::sleep(Duration::from_micros(50)).await;
                }
            }
            if req.index.starts_with("gate-") {
                self.fast_started.fetch_add(1, Ordering::AcqRel);
                let started = Instant::now();
                while !self.release_fast.load(Ordering::Acquire) {
                    if started.elapsed() > Duration::from_secs(30) {
                        return Err(QuorixError::Timeout {
                            reason: "gate release timed out".to_owned(),
                        });
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                return Ok(Self::normal_blocks(&req));
            }
            if let Some(rest) = req.index.strip_prefix("big-")
                && let Ok(count) = rest.parse::<usize>()
            {
                return Ok(Self::big_blocks(&req, count));
            }
            self.search_requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((req.index.clone(), req.shard_id));
            Ok(Self::normal_blocks(&req))
        })
    }

    fn handle_segment_fetch(
        &self,
        _peer: std::net::SocketAddr,
        req: SegmentFetchRequest,
        mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>> {
        Box::pin(async move {
            self.segment_mapping_versions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(mapping_version);
            let start = usize::try_from(req.offset).unwrap_or(usize::MAX);
            let requested_len = usize::try_from(req.length).unwrap_or(0);
            let start = start.min(self.segment.len());
            let end = start.saturating_add(requested_len).min(self.segment.len());
            let data = &self.segment[start..end];
            let blocks = data
                .chunks(SEGMENT_CHUNK_BYTES)
                .enumerate()
                .map(|(chunk_index, chunk)| SegmentChunkBlock {
                    segment_id: req.segment_id.clone(),
                    chunk_index: u32::try_from(chunk_index).unwrap_or(u32::MAX),
                    offset: req.offset + (chunk_index * SEGMENT_CHUNK_BYTES) as u64,
                    checksum_xxh3: chunk_checksum(chunk),
                    payload: chunk.to_vec(),
                })
                .collect();
            Ok(blocks)
        })
    }
}

struct TcpNode {
    node_id: NodeId,
    transport: Arc<TcpTransport>,
    handler: Arc<TestHandler>,
}

struct QuicNode {
    node_id: NodeId,
    transport: Arc<QuicTransport>,
    handler: Arc<TestHandler>,
}

fn node_tls(certs: &LoopbackCertificates) -> QuicTlsConfig {
    QuicTlsConfig::from_pem(
        certs.server_cert_pem.as_bytes(),
        certs.server_key_pem.as_bytes(),
        certs.ca_pem.as_bytes(),
        "localhost",
    )
    .expect("build TLS config")
}

fn node_config(name: &str, idle_timeout: Duration, mapping_version: u64) -> (NodeId, QuicConfig) {
    let node_id = NodeId::new(name).expect("node id");
    let config = QuicConfig::new(node_id.clone())
        .with_bind_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
        .with_control_port(0)
        .with_data_port(0)
        .with_plane_idle_timeout(idle_timeout)
        .with_mapping_version(mapping_version);
    (node_id, config)
}

async fn bind_tcp_node(
    name: &str,
    certs: &LoopbackCertificates,
    segment: Vec<u8>,
    idle_timeout: Duration,
    mapping_version: u64,
) -> TcpNode {
    let (node_id, config) = node_config(name, idle_timeout, mapping_version);
    let handler = Arc::new(TestHandler::new(segment));
    let transport = TcpTransport::bind(config, node_tls(certs), handler.clone())
        .await
        .expect("bind TCP+TLS transport");
    TcpNode {
        node_id,
        transport,
        handler,
    }
}

async fn bind_quic_node(
    name: &str,
    certs: &LoopbackCertificates,
    segment: Vec<u8>,
    idle_timeout: Duration,
    mapping_version: u64,
) -> QuicNode {
    let (node_id, config) = node_config(name, idle_timeout, mapping_version);
    let handler = Arc::new(TestHandler::new(segment));
    let transport = QuicTransport::bind(config, node_tls(certs), handler.clone())
        .await
        .expect("bind QUIC transport");
    QuicNode {
        node_id,
        transport,
        handler,
    }
}

async fn wait_until(timeout: Duration, mut predicate: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if predicate() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

fn search_request(index: &str, shard_id: u32, remaining_timeout_ms: u32) -> TransportSearchRequest {
    TransportSearchRequest {
        index: index.to_owned(),
        shard_id,
        query_bytes: b"{\"query\":{\"match_all\":{}}}".to_vec(),
        from: 0,
        size: 10,
        security_epoch: 77,
        remaining_timeout_ms,
        trace: None,
    }
}

async fn collect_segment(
    net: &Arc<dyn QuorixNetwork>,
    peer: &NodeId,
    req: SegmentFetchRequest,
) -> Vec<SegmentChunkBlock> {
    let mut stream = tokio::time::timeout(
        Duration::from_secs(30),
        net.fetch_segment_chunks(peer.clone(), req),
    )
    .await
    .expect("fetch_segment_chunks timed out")
    .expect("fetch_segment_chunks");
    let mut blocks = Vec::new();
    while let Some(block) = tokio::time::timeout(Duration::from_secs(30), stream.recv())
        .await
        .expect("segment chunk recv timed out")
    {
        blocks.push(block.expect("segment chunk"));
    }
    blocks
}

fn reassemble(blocks: &[SegmentChunkBlock]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in blocks {
        assert!(block.payload.len() <= SEGMENT_CHUNK_BYTES);
        assert_eq!(block.checksum_xxh3, chunk_checksum(&block.payload));
        out.extend_from_slice(&block.payload);
    }
    out
}

/// Runs the exact same [`QuorixNetwork`] round-trip checks against any transport.
async fn run_parity_suite(
    net_a: Arc<dyn QuorixNetwork>,
    peer_b: NodeId,
    peer_b_name: &str,
    handler_b: Arc<TestHandler>,
    segment_b: &[u8],
    expected_mapping_version: u64,
) {
    // Plane 0 handshake / capabilities.
    let caps = tokio::time::timeout(
        Duration::from_secs(30),
        net_a.peer_capabilities(peer_b.clone()),
    )
    .await
    .expect("peer_capabilities timed out")
    .expect("peer_capabilities");
    assert_eq!(caps.node_id.as_str(), peer_b_name);
    assert_eq!(caps.cluster_name, "quorix");
    assert!(caps.supports("3plane"));
    assert_eq!((caps.min_wire_version, caps.max_wire_version), (1, 1));
    assert_eq!((caps.min_schema_version, caps.max_schema_version), (1, 1));
    let caps_again = net_a
        .peer_capabilities(peer_b.clone())
        .await
        .expect("cached capabilities");
    assert_eq!(caps, caps_again);

    // Plane 0 control RPC with W3C trace TLV, timeout, and security epoch.
    let trace = W3cTraceContext::new([0xAB; 16], [0xCD; 8], 0x01);
    let ping = TransportFrame::new(RpcOpcode::Ping, b"heartbeat-1".to_vec())
        .with_timeout_ms(500)
        .with_security_epoch(77)
        .with_trace(trace);
    let pong = tokio::time::timeout(
        Duration::from_secs(30),
        net_a.send_control(peer_b.clone(), ping.clone()),
    )
    .await
    .expect("send_control timed out")
    .expect("send_control");
    assert_eq!(pong.header.opcode, RpcOpcode::Pong);
    assert!(pong.header.has_flag(FLAG_IS_RESPONSE));
    assert_eq!(pong.payload, b"heartbeat-1");
    assert_eq!(pong.trace, Some(trace));
    assert_eq!(pong.header.remaining_timeout_ms, 500);
    assert_eq!(pong.header.security_epoch, 77);
    assert!(handler_b.control_calls.load(Ordering::Relaxed) >= 1);

    // Plane 1 streamed search round-trip.
    let req = search_request("logs-2026", 7, 3_600_000);
    let mut stream = tokio::time::timeout(
        Duration::from_secs(30),
        net_a.open_search_stream(peer_b.clone(), req.clone()),
    )
    .await
    .expect("open_search_stream timed out")
    .expect("open_search_stream");
    let mut blocks = Vec::new();
    while let Some(block) = tokio::time::timeout(Duration::from_secs(30), stream.recv())
        .await
        .expect("search stream recv timed out")
    {
        blocks.push(block.expect("search block"));
    }
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].shard_id, 7);
    assert_eq!(blocks[0].total_hits, 3);
    assert_eq!(blocks[0].hits.len(), 2);
    assert_eq!(blocks[0].hits[0].source, req.query_bytes);
    assert_eq!(blocks[1].hits.len(), 1);
    assert_eq!(blocks[1].hits[0].doc_id, "logs-2026-doc-3");
    {
        let requests = handler_b
            .search_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(
            requests
                .iter()
                .any(|(index, shard)| index == "logs-2026" && *shard == 7),
            "remote handler did not record search request: {requests:?}"
        );
    }

    // Plane 2 bulk WAL round-trip carrying mapping_version metadata.
    let batch = BulkWalBatch {
        index: "logs-2026".to_owned(),
        shard_id: 7,
        primary_term: 3,
        seq_no_start: 100,
        operations: vec![
            BulkWalOp {
                kind: BulkWalOpKind::Index,
                doc_id: "doc-1".to_owned(),
                routing: None,
                source: br#"{"message":"one"}"#.to_vec(),
                seq_no: 100,
                primary_term: 3,
            },
            BulkWalOp {
                kind: BulkWalOpKind::Delete,
                doc_id: "doc-2".to_owned(),
                routing: None,
                source: Vec::new(),
                seq_no: 101,
                primary_term: 3,
            },
        ],
    };
    let bulk_ack = tokio::time::timeout(
        Duration::from_secs(30),
        net_a.send_bulk_wal(peer_b.clone(), batch.clone()),
    )
    .await
    .expect("send_bulk_wal timed out")
    .expect("send_bulk_wal");
    assert_eq!(bulk_ack.header.opcode, RpcOpcode::BulkWal);
    assert!(bulk_ack.header.has_flag(FLAG_IS_RESPONSE));
    {
        let recorded = handler_b
            .bulk_batches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let found = recorded.iter().any(|(version, recorded_batch)| {
            *version == expected_mapping_version && recorded_batch == &batch
        });
        assert!(
            found,
            "remote handler did not record bulk batch with mapping_version {expected_mapping_version}"
        );
    }

    // Plane 2 64 KiB segment chunk streaming.
    let fetch = SegmentFetchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 7,
        segment_id: "seg-0001".to_owned(),
        file_name: ".qseg".to_owned(),
        offset: 0,
        length: segment_b.len() as u32,
    };
    let chunks = collect_segment(&net_a, &peer_b, fetch).await;
    assert_eq!(chunks.len(), segment_b.len().div_ceil(SEGMENT_CHUNK_BYTES));
    assert!(
        chunks
            .iter()
            .any(|chunk| chunk.payload.len() == SEGMENT_CHUNK_BYTES)
    );
    assert!(chunks.last().expect("last chunk").payload.len() < SEGMENT_CHUNK_BYTES);
    assert_eq!(reassemble(&chunks), segment_b);
    {
        let versions = handler_b
            .segment_mapping_versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(
            versions.contains(&expected_mapping_version),
            "remote segment fetch did not carry mapping_version {expected_mapping_version}: {versions:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn quic_and_tcp_tls13_parity_roundtrips() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let segment_b = pattern_bytes(256 * 1024 + 123, 0x5A);

    // --- QUIC baseline ---
    let quic_a = bind_quic_node(
        "parity-quic-a",
        &certs,
        pattern_bytes(1024, 0x11),
        Duration::from_secs(3600),
        42,
    )
    .await;
    let quic_b = bind_quic_node(
        "parity-quic-b",
        &certs,
        segment_b.clone(),
        Duration::from_secs(3600),
        42,
    )
    .await;
    quic_a.transport.register_peer(
        quic_b.node_id.clone(),
        quic_b.transport.control_addr(),
        quic_b.transport.data_addr(),
    );
    let quic_net: Arc<dyn QuorixNetwork> = quic_a.transport.clone();
    run_parity_suite(
        quic_net,
        quic_b.node_id.clone(),
        "parity-quic-b",
        Arc::clone(&quic_b.handler),
        &segment_b,
        42,
    )
    .await;

    // --- TCP+TLS 1.3 parity ---
    let tcp_a = bind_tcp_node(
        "parity-tcp-a",
        &certs,
        pattern_bytes(1024, 0x11),
        Duration::from_secs(3600),
        42,
    )
    .await;
    let tcp_b = bind_tcp_node(
        "parity-tcp-b",
        &certs,
        segment_b.clone(),
        Duration::from_secs(3600),
        42,
    )
    .await;

    assert_eq!(
        tcp_a.transport.tls_policy(),
        TlsPolicy::STRICT_TLS13_NO_0RTT
    );
    assert_eq!(
        tcp_b.transport.tls_policy(),
        TlsPolicy::STRICT_TLS13_NO_0RTT
    );
    assert_ne!(
        tcp_a.transport.control_addr().port(),
        tcp_a.transport.data_addr().port(),
        "Plane 0 and data TCP listeners must bind distinct ports"
    );

    tcp_a.transport.register_peer(
        tcp_b.node_id.clone(),
        tcp_b.transport.control_addr(),
        tcp_b.transport.data_addr(),
    );
    let tcp_net: Arc<dyn QuorixNetwork> = tcp_a.transport.clone();
    run_parity_suite(
        tcp_net,
        tcp_b.node_id.clone(),
        "parity-tcp-b",
        Arc::clone(&tcp_b.handler),
        &segment_b,
        42,
    )
    .await;

    // ALPN separation and strict TLS 1.3 policy per plane over TCP.
    for plane in Plane::ALL {
        let alpn = tcp_a
            .transport
            .probe_alpn(tcp_b.node_id.clone(), plane)
            .await
            .expect("probe_alpn over TCP");
        assert_eq!(alpn.as_slice(), plane.alpn());
        assert!(
            !tcp_a
                .transport
                .probe_zero_rtt(tcp_b.node_id.clone(), plane)
                .await
                .expect("probe_zero_rtt over TCP")
        );
        assert_eq!(tcp_a.transport.plane_stats(plane).zero_rtt_rejected, 1);
    }
    assert_eq!(CONTROL_ALPN, b"quorix-p0/1");
    assert_eq!(SEARCH_ALPN, b"quorix-p1/1");
    assert_eq!(BULK_ALPN, b"quorix-p2/1");

    // Telemetry sanity across all three planes over TCP+TLS.
    let stats = tcp_a.transport.stats();
    assert!(stats.control.rpcs_completed >= 2);
    assert!(stats.search.rpcs_completed >= 1);
    assert!(stats.bulk.rpcs_completed >= 2);
    assert!(stats.control.bytes_sent > 0 && stats.control.bytes_recv > 0);
    assert!(stats.search.bytes_sent > 0 && stats.search.bytes_recv > 0);
    assert!(stats.bulk.bytes_sent > 0 && stats.bulk.bytes_recv > 0);
    assert_eq!(stats.control.active_connections, 1);
    assert_eq!(stats.search.active_connections, 1);
    assert_eq!(stats.bulk.active_connections, 1);
    assert_eq!(stats.control.idle_reaps, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn tcp_32_concurrent_searches_cancel_isolated_on_one_connection() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let coordinator = bind_tcp_node(
        "cancel-32-a",
        &certs,
        pattern_bytes(1024, 0x21),
        Duration::from_secs(3600),
        0,
    )
    .await;
    let data_node = bind_tcp_node(
        "cancel-32-b",
        &certs,
        pattern_bytes(2048, 0x22),
        Duration::from_secs(3600),
        0,
    )
    .await;
    coordinator.transport.register_peer(
        data_node.node_id.clone(),
        data_node.transport.control_addr(),
        data_node.transport.data_addr(),
    );
    let peer = data_node.node_id.clone();

    assert_eq!(
        coordinator
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        0,
        "Plane 1 TCP connection starts lazy"
    );

    // Open the cancellable stream first; its remote handler blocks until cancelled.
    let slow_cancel = CancellationToken::new();
    let mut slow_stream = coordinator
        .transport
        .open_search_stream_with_cancel(
            peer.clone(),
            search_request("cancel-me", 99, 3_600_000),
            slow_cancel.clone(),
            3_600_000,
        )
        .await
        .expect("open slow search stream");
    assert!(
        wait_until(Duration::from_secs(30), || {
            data_node.handler.slow_started.load(Ordering::Acquire)
        })
        .await,
        "remote slow stream never started"
    );
    let remote_cancel = data_node.handler.remote_cancel_token();

    // Launch 31 concurrent streaming searches on the same Plane 1 connection.
    let mut handles = Vec::with_capacity(31);
    for i in 0..31u32 {
        let net: Arc<dyn QuorixNetwork> = coordinator.transport.clone();
        let peer = peer.clone();
        handles.push(tokio::spawn(async move {
            let req = search_request(&format!("gate-{i}"), i + 1, 3_600_000);
            let mut stream = net
                .open_search_stream(peer, req)
                .await
                .expect("open gate stream");
            let mut blocks = Vec::new();
            while let Some(block) = tokio::time::timeout(Duration::from_secs(30), stream.recv())
                .await
                .expect("gate stream recv timed out")
            {
                blocks.push(block.expect("gate stream block"));
            }
            blocks
        }));
    }

    assert!(
        wait_until(Duration::from_secs(30), || {
            data_node.handler.fast_started.load(Ordering::Acquire) == 31
        })
        .await,
        "not all 31 sibling searches reached the remote handler concurrently"
    );
    assert_eq!(
        coordinator
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        1,
        "all 32 concurrent searches must share one Plane 1 TCP+TLS connection"
    );

    // Cancel only the single slow stream.
    slow_cancel.cancel();
    assert!(
        wait_until(Duration::from_secs(30), || {
            data_node.handler.slow_cancelled.load(Ordering::Acquire)
        })
        .await,
        "remote CancellationToken did not fire after CANCEL_STREAM"
    );
    assert!(remote_cancel.is_cancelled());
    let slow_tail = tokio::time::timeout(Duration::from_secs(30), slow_stream.recv())
        .await
        .expect("cancelled stream did not terminate");
    assert!(
        slow_tail.is_none() || slow_tail.as_ref().is_some_and(|result| result.is_err()),
        "cancelled stream yielded unexpected data: {slow_tail:?}"
    );

    // All 31 sibling streams must complete uninterrupted on the same connection.
    data_node
        .handler
        .release_fast
        .store(true, Ordering::Release);
    for (index, handle) in handles.into_iter().enumerate() {
        let blocks = tokio::time::timeout(Duration::from_secs(30), handle)
            .await
            .expect("sibling task timed out")
            .expect("sibling task panicked");
        assert_eq!(
            blocks.len(),
            2,
            "sibling {index} did not receive all blocks"
        );
        assert_eq!(
            blocks.iter().map(|block| block.hits.len()).sum::<usize>(),
            3,
            "sibling {index} received incomplete stream"
        );
    }

    assert_eq!(
        coordinator
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        1,
        "cancelling one stream must not tear down the Plane 1 TCP+TLS connection"
    );
    assert_eq!(
        coordinator.transport.plane_stats(Plane::Search).idle_reaps,
        0
    );

    // The same connection immediately serves another streaming search.
    let mut follow_up = coordinator
        .transport
        .open_search_stream(peer, search_request("follow-up", 500, 3_600_000))
        .await
        .expect("follow-up search open");
    let mut follow_up_blocks = 0usize;
    while let Some(block) = tokio::time::timeout(Duration::from_secs(30), follow_up.recv())
        .await
        .expect("follow-up recv timed out")
    {
        block.expect("follow-up block");
        follow_up_blocks += 1;
    }
    assert_eq!(follow_up_blocks, 2);
    assert_eq!(
        coordinator
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        1,
        "follow-up search reused the intact Plane 1 connection"
    );
    assert!(
        wait_until(Duration::from_secs(30), || {
            coordinator
                .transport
                .plane_stats(Plane::Search)
                .streams_cancelled
                >= 1
                && data_node
                    .transport
                    .plane_stats(Plane::Search)
                    .streams_cancelled
                    >= 1
        })
        .await,
        "cancellation counters were not updated on both TCP peers"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn per_stream_window_credit_backpressure_isolates_slow_consumer() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let coordinator = bind_tcp_node(
        "window-a",
        &certs,
        pattern_bytes(1024, 0x31),
        Duration::from_secs(3600),
        0,
    )
    .await;
    let data_node = bind_tcp_node(
        "window-b",
        &certs,
        pattern_bytes(2048, 0x32),
        Duration::from_secs(3600),
        0,
    )
    .await;
    coordinator.transport.register_peer(
        data_node.node_id.clone(),
        data_node.transport.control_addr(),
        data_node.transport.data_addr(),
    );
    let peer = data_node.node_id.clone();

    assert_eq!(
        coordinator.transport.mux_config().stream_window_bytes,
        DEFAULT_STREAM_WINDOW_BYTES
    );
    assert_eq!(
        coordinator.transport.mux_config().max_data_frame_bytes,
        DEFAULT_MAX_DATA_FRAME_BYTES
    );
    assert_eq!(DEFAULT_STREAM_WINDOW_BYTES, 256 * 1024);

    let block_count_a = 64usize;
    let block_count_b = 48usize;
    let mut stream_a = coordinator
        .transport
        .open_search_stream(peer.clone(), search_request("big-64", 1, 3_600_000))
        .await
        .expect("open slow stream A");
    let mut stream_b = coordinator
        .transport
        .open_search_stream(peer.clone(), search_request("big-48", 2, 3_600_000))
        .await
        .expect("open fast stream B");
    assert_eq!(
        coordinator
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        1
    );

    // Stream A is intentionally left unconsumed so its per-stream credit window
    // drains and backpressures only stream A.
    let bytes_b = tokio::time::timeout(Duration::from_secs(30), async {
        let mut blocks = 0usize;
        let mut bytes = 0usize;
        while let Some(block) = stream_b.recv().await {
            let block = block.expect("stream B block");
            assert_eq!(block.hits.len(), 1);
            assert_eq!(block.hits[0].source.len(), NORMAL_BLOCK_PAYLOAD_BYTES);
            bytes += block.hits[0].source.len();
            blocks += 1;
        }
        assert_eq!(blocks, block_count_b);
        bytes
    })
    .await
    .expect("stream B stalled behind stream A's exhausted credit window");
    assert_eq!(bytes_b, block_count_b * NORMAL_BLOCK_PAYLOAD_BYTES);
    assert!(
        bytes_b > DEFAULT_STREAM_WINDOW_BYTES as usize,
        "stream B must have crossed the per-stream credit window"
    );

    // Now drain the slow stream; its queued data and fresh credit resume cleanly.
    let bytes_a = tokio::time::timeout(Duration::from_secs(30), async {
        let mut blocks = 0usize;
        let mut bytes = 0usize;
        while let Some(block) = stream_a.recv().await {
            let block = block.expect("stream A block");
            assert_eq!(block.hits.len(), 1);
            assert_eq!(block.hits[0].source.len(), NORMAL_BLOCK_PAYLOAD_BYTES);
            bytes += block.hits[0].source.len();
            blocks += 1;
        }
        assert_eq!(blocks, block_count_a);
        bytes
    })
    .await
    .expect("stream A did not resume after consumer resumed");
    assert_eq!(bytes_a, block_count_a * NORMAL_BLOCK_PAYLOAD_BYTES);
    assert_eq!(
        coordinator
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        1,
        "per-stream backpressure must not tear down the shared TCP+TLS connection"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auto_fallback_selects_tcp_when_udp_unavailable() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let segment_b = pattern_bytes(192 * 1024 + 77, 0x66);

    // Peer B listens only on TCP+TLS 1.3; its ports have no UDP/QUIC listeners.
    let tcp_b = bind_tcp_node(
        "fallback-tcp-b",
        &certs,
        segment_b.clone(),
        Duration::from_secs(3600),
        55,
    )
    .await;
    let b_control = tcp_b.transport.control_addr();
    let b_data = tcp_b.transport.data_addr();
    let b_id = tcp_b.node_id.clone();

    // Node A binds both QUIC and TCP+TLS via AutoFallback.
    let (_a_id, a_config) = node_config("fallback-a", Duration::from_secs(3600), 55);
    let handler_a = Arc::new(TestHandler::new(pattern_bytes(1024, 0x11)));
    let adaptive = AdaptiveTransport::bind_with_probe_timeout(
        a_config,
        node_tls(&certs),
        handler_a,
        TransportMode::AutoFallback,
        Duration::from_millis(120),
    )
    .await
    .expect("bind AutoFallback transport");
    assert!(adaptive.quic().is_some());
    assert!(adaptive.tcp().is_some());

    // Register B's TCP addresses for both transports; UDP probe to those ports gets
    // no QUIC response and falls back to TCP+TLS.
    adaptive.register_peer(b_id.clone(), b_control, b_data);

    let net: Arc<dyn QuorixNetwork> = adaptive.clone();
    run_parity_suite(
        Arc::clone(&net),
        b_id.clone(),
        "fallback-tcp-b",
        Arc::clone(&tcp_b.handler),
        &segment_b,
        55,
    )
    .await;
    assert_eq!(
        adaptive.selected_transport(&b_id),
        Some(SelectedTransport::Tcp),
        "AutoFallback must select TCP+TLS when UDP/QUIC is unavailable"
    );
    assert_eq!(
        adaptive
            .probe_and_select(&b_id)
            .await
            .expect("cached probe"),
        SelectedTransport::Tcp
    );
    // Verify the TCP transport actually served the fallback traffic.
    let tcp_stats = adaptive.tcp().expect("tcp").stats();
    assert!(tcp_stats.control.rpcs_completed >= 2);
    assert!(tcp_stats.search.rpcs_completed >= 1);
    assert!(tcp_stats.bulk.rpcs_completed >= 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auto_fallback_selects_quic_when_udp_reachable() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");

    let mut nodes = Vec::new();
    for name in ["fb-quic-a", "fb-quic-b"] {
        let (node_id, config) = node_config(name, Duration::from_secs(3600), 0);
        let handler = Arc::new(TestHandler::new(pattern_bytes(1024, 0x44)));
        let transport = AdaptiveTransport::bind_with_probe_timeout(
            config,
            node_tls(&certs),
            handler,
            TransportMode::AutoFallback,
            Duration::from_secs(60),
        )
        .await
        .expect("bind adaptive");
        nodes.push((node_id, transport));
    }
    let (id_a, adaptive_a) = &nodes[0];
    let (id_b, adaptive_b) = &nodes[1];
    // AutoFallback shares numeric control/data ports across UDP and TCP.
    assert_eq!(
        adaptive_a.quic().expect("quic").control_addr(),
        adaptive_a.tcp().expect("tcp").control_addr()
    );
    assert_eq!(
        adaptive_a.quic().expect("quic").data_addr(),
        adaptive_a.tcp().expect("tcp").data_addr()
    );
    adaptive_a.register_peer(
        id_b.clone(),
        adaptive_b.control_addr(),
        adaptive_b.data_addr(),
    );
    adaptive_b.register_peer(
        id_a.clone(),
        adaptive_a.control_addr(),
        adaptive_a.data_addr(),
    );

    let net: Arc<dyn QuorixNetwork> = adaptive_a.clone();
    let caps = tokio::time::timeout(Duration::from_secs(30), net.peer_capabilities(id_b.clone()))
        .await
        .expect("capabilities timeout")
        .expect("capabilities");
    assert_eq!(caps.node_id, *id_b);
    assert_eq!(
        adaptive_a.selected_transport(id_b),
        Some(SelectedTransport::Quic),
        "AutoFallback must select QUIC when the UDP probe succeeds"
    );
    let pong = net
        .send_control(
            id_b.clone(),
            quorix_transport::TransportFrame::new(RpcOpcode::Ping, b"p".to_vec()),
        )
        .await
        .expect("send_control over selected QUIC");
    assert_eq!(pong.header.opcode, RpcOpcode::Pong);
    assert_eq!(
        adaptive_a
            .tcp()
            .expect("tcp")
            .stats()
            .control
            .rpcs_completed,
        0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_tcp_only_mode_runs_over_tcp() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let (node_a, config_a) = node_config("mode-tcp-a", Duration::from_secs(3600), 0);
    let (node_b, config_b) = node_config("mode-tcp-b", Duration::from_secs(3600), 0);
    let handler_a = Arc::new(TestHandler::new(pattern_bytes(512, 0x51)));
    let handler_b = Arc::new(TestHandler::new(pattern_bytes(512, 0x52)));
    let a = AdaptiveTransport::bind(
        config_a,
        node_tls(&certs),
        handler_a,
        TransportMode::TcpOnly,
    )
    .await
    .expect("bind TcpOnly A");
    let b = AdaptiveTransport::bind(
        config_b,
        node_tls(&certs),
        handler_b,
        TransportMode::TcpOnly,
    )
    .await
    .expect("bind TcpOnly B");
    assert!(a.quic().is_none());
    assert!(a.tcp().is_some());
    assert_eq!(a.selected_transport(&node_b), Some(SelectedTransport::Tcp));
    a.register_peer(node_b.clone(), b.control_addr(), b.data_addr());
    let net: Arc<dyn QuorixNetwork> = a.clone();
    let caps = net
        .peer_capabilities(node_b)
        .await
        .expect("capabilities over TcpOnly");
    assert_eq!(caps.node_id.as_str(), "mode-tcp-b");
    assert_eq!(node_a.as_str(), "mode-tcp-a");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_stops_tcp_accept_alongside_quic() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let (id_a, config_a) = node_config("shut-a", Duration::from_secs(3600), 0);
    let (id_b, config_b) = node_config("shut-b", Duration::from_secs(3600), 0);
    let a = AdaptiveTransport::bind(
        config_a,
        node_tls(&certs),
        Arc::new(TestHandler::new(pattern_bytes(64, 0x31))),
        TransportMode::AutoFallback,
    )
    .await
    .expect("bind AutoFallback A");
    let b = AdaptiveTransport::bind(
        config_b,
        node_tls(&certs),
        Arc::new(TestHandler::new(pattern_bytes(64, 0x32))),
        TransportMode::AutoFallback,
    )
    .await
    .expect("bind AutoFallback B");
    let tcp_probe = TcpTransport::bind(
        node_config("shut-probe", Duration::from_secs(3600), 0).1,
        node_tls(&certs),
        Arc::new(TestHandler::new(Vec::new())),
    )
    .await
    .expect("bind TCP probe");
    let tcp_addr_a = a.control_addr();
    let data_addr_a = a.data_addr();
    a.register_peer(id_b.clone(), b.control_addr(), b.data_addr());
    b.register_peer(id_a.clone(), tcp_addr_a, data_addr_a);
    tcp_probe.register_peer(id_a.clone(), tcp_addr_a, data_addr_a);

    // Establish an active QUIC connection from B to A so shutdown enters QUIC close.
    let net_b: Arc<dyn QuorixNetwork> = b.clone();
    let caps = net_b
        .peer_capabilities(id_a.clone())
        .await
        .expect("initial QUIC caps");
    assert_eq!(caps.node_id, id_a);
    assert_eq!(b.selected_transport(&id_a), Some(SelectedTransport::Quic));

    // Start shutting down A. Wait until B's QUIC path sees A gone, then immediately try TCP+TLS.
    let a_shut = Arc::clone(&a);
    let shut_task = tokio::spawn(async move {
        a_shut.shutdown().await;
    });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        if b.quic()
            .expect("quic")
            .send_control(
                id_a.clone(),
                quorix_transport::TransportFrame::new(RpcOpcode::Ping, b"p".to_vec()),
            )
            .await
            .is_err()
        {
            break;
        }
        tokio::task::yield_now().await;
    }
    let tcp_res = tcp_probe.peer_capabilities(id_a).await;
    assert!(
        tcp_res.is_err(),
        "TCP+TLS must not accept new calls after QUIC shutdown started: {tcp_res:?}"
    );
    shut_task.await.expect("shutdown join");
}

#[tokio::test]
async fn adaptive_shutdown_refuses_outbound_node_calls_without_tcp_fallback() {
    use quorix_transport::{CallClass, NodeCallRequest};

    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let (id_a, config_a) = node_config("out-shut-a", Duration::from_secs(3600), 0);
    let (id_b, config_b) = node_config("out-shut-b", Duration::from_secs(3600), 0);
    let a = AdaptiveTransport::bind(
        config_a,
        node_tls(&certs),
        Arc::new(TestHandler::new(Vec::new())),
        TransportMode::AutoFallback,
    )
    .await
    .expect("bind AutoFallback A");
    let b = AdaptiveTransport::bind(
        config_b,
        node_tls(&certs),
        Arc::new(TestHandler::new(Vec::new())),
        TransportMode::AutoFallback,
    )
    .await
    .expect("bind AutoFallback B");
    a.register_peer(id_b.clone(), b.control_addr(), b.data_addr());
    b.register_peer(id_a, a.control_addr(), a.data_addr());

    let net_a: Arc<dyn QuorixNetwork> = a.clone();
    assert!(net_a.peer_capabilities(id_b.clone()).await.is_ok());

    a.shutdown().await;

    let req = NodeCallRequest::new(
        CallClass::Control,
        "test.ping",
        Vec::new(),
        Duration::from_secs(2),
    );
    let err = net_a
        .node_call(id_b.clone(), req)
        .await
        .expect_err("adaptive node_call must fail after shutdown");
    assert!(
        err.is_unreachable(),
        "expected unreachable error, got {err:?}"
    );

    let req_quic = NodeCallRequest::new(
        CallClass::Control,
        "test.ping",
        Vec::new(),
        Duration::from_secs(2),
    );
    let err_quic = a
        .quic()
        .expect("quic")
        .node_call_attempt(id_b.clone(), req_quic)
        .await
        .expect_err("quic node_call must fail after shutdown");
    assert!(
        err_quic.error.is_unreachable(),
        "expected quic unreachable error, got {:?}",
        err_quic.error
    );

    let req_tcp = NodeCallRequest::new(
        CallClass::Control,
        "test.ping",
        Vec::new(),
        Duration::from_secs(2),
    );
    let err_tcp = a
        .tcp()
        .expect("tcp")
        .node_call_attempt(id_b, req_tcp)
        .await
        .expect_err("tcp node_call must fail after shutdown");
    assert!(
        err_tcp.error.is_unreachable(),
        "expected tcp unreachable error, got {:?}",
        err_tcp.error
    );

    b.shutdown().await;
}

/// Spawns a raw TLS 1.3 TCP server accepting `alpn` that completes the handshake, drains client
/// bytes, and never sends a single byte back. Returns `(addr, accepted_count, eof_rx)`.
fn spawn_silent_tls_peer(
    certs: &LoopbackCertificates,
    alpn: &[u8],
) -> (
    std::net::SocketAddr,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    std::sync::mpsc::Receiver<()>,
) {
    use rustls::pki_types::pem::PemObject;
    use rustls::pki_types::{CertificateDer, PrivateKeyDer};
    use std::io::Read;

    let cert_chain: Vec<CertificateDer<'static>> =
        CertificateDer::pem_slice_iter(certs.server_cert_pem.as_bytes())
            .collect::<Result<_, _>>()
            .expect("parse cert");
    let key = PrivateKeyDer::from_pem_slice(certs.server_key_pem.as_bytes()).expect("parse key");
    #[allow(deprecated)]
    let mut cfg = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .expect("tls13")
    .with_no_client_auth()
    .with_single_cert(cert_chain, key)
    .expect("server config");
    cfg.alpn_protocols = vec![alpn.to_vec()];
    let cfg = Arc::new(cfg);

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind silent tcp peer");
    let addr = listener.local_addr().expect("local addr");
    let accepted = Arc::new(AtomicUsize::new(0));
    let closed = Arc::new(AtomicUsize::new(0));
    let (eof_tx, eof_rx) = std::sync::mpsc::channel();
    let accepted_bg = Arc::clone(&accepted);
    let closed_bg = Arc::clone(&closed);

    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { break };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            accepted_bg.fetch_add(1, Ordering::AcqRel);
            let cfg = Arc::clone(&cfg);
            let closed_conn = Arc::clone(&closed_bg);
            let eof_tx = eof_tx.clone();
            std::thread::spawn(move || {
                let Ok(conn) = rustls::ServerConnection::new(cfg) else {
                    return;
                };
                let mut tls = rustls::StreamOwned::new(conn, stream);
                let mut buf = [0u8; 4096];
                loop {
                    match tls.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                }
                closed_conn.fetch_add(1, Ordering::AcqRel);
                let _ = eof_tx.send(());
            });
        }
    });

    (addr, accepted, closed, eof_rx)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_408_without_rx_closes_control_and_bulk_connections() {
    use quorix_transport::{CallClass, NodeCallRequest};
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let (_id_client, cfg_client) = node_config("silent-client", Duration::from_secs(3600), 0);
    let client = TcpTransport::bind(
        cfg_client,
        node_tls(&certs),
        Arc::new(TestHandler::new(Vec::new())),
    )
    .await
    .expect("bind tcp client");

    let (ctrl_addr, ctrl_accepted, _ctrl_closed, ctrl_eof) =
        spawn_silent_tls_peer(&certs, CONTROL_ALPN);
    let (bulk_addr, bulk_accepted, _bulk_closed, bulk_eof) =
        spawn_silent_tls_peer(&certs, BULK_ALPN);
    let peer = NodeId::new("silent-peer").expect("peer id");
    client.register_peer(peer.clone(), ctrl_addr, bulk_addr);

    for (class, accepted, eof_rx, label) in [
        (CallClass::Control, &ctrl_accepted, &ctrl_eof, "control"),
        (CallClass::Bulk, &bulk_accepted, &bulk_eof, "bulk"),
    ] {
        let req1 = NodeCallRequest::new(class, "test.hang", Vec::new(), Duration::from_millis(250));
        let err1 = client
            .node_call_attempt(peer.clone(), req1)
            .await
            .expect_err("first call must time out");
        assert_eq!(
            err1.error.status, 408,
            "{label}: expected 408, got {:?}",
            err1.error
        );
        assert_eq!(accepted.load(Ordering::Acquire), 1, "{label}: first conn");
        eof_rx
            .recv_timeout(Duration::from_secs(3))
            .unwrap_or_else(|_| panic!("{label}: silent connection was not closed after 408"));

        let req2 = NodeCallRequest::new(class, "test.hang", Vec::new(), Duration::from_millis(250));
        let err2 = client
            .node_call_attempt(peer.clone(), req2)
            .await
            .expect_err("second call must also time out on silent peer");
        assert_eq!(err2.error.status, 408, "{label}: expected 408 on retry");
        assert_eq!(
            accepted.load(Ordering::Acquire),
            2,
            "{label}: next call must open a new TCP connection after 408 close"
        );
    }

    client.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_tcp_only_drop_connections_unless_drops_control_and_bulk() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let (id_a, config_a) = node_config("drop-tcp-a", Duration::from_secs(3600), 0);
    let (id_b, config_b) = node_config("drop-tcp-b", Duration::from_secs(3600), 0);
    let a = AdaptiveTransport::bind(
        config_a,
        node_tls(&certs),
        Arc::new(TestHandler::new(Vec::new())),
        TransportMode::TcpOnly,
    )
    .await
    .expect("bind A");
    let b = AdaptiveTransport::bind(
        config_b,
        node_tls(&certs),
        Arc::new(TestHandler::new(Vec::new())),
        TransportMode::TcpOnly,
    )
    .await
    .expect("bind B");
    a.register_peer(id_b.clone(), b.control_addr(), b.data_addr());
    b.register_peer(id_a.clone(), a.control_addr(), a.data_addr());

    let tcp_a = a.tcp().expect("tcp");
    let _ = tcp_a
        .send_control(
            id_b.clone(),
            TransportFrame::new(RpcOpcode::Ping, b"p".to_vec()),
        )
        .await
        .expect("control ping");
    let _ = tcp_a
        .send_bulk_wal(
            id_b.clone(),
            BulkWalBatch {
                index: "logs".to_owned(),
                shard_id: 0,
                primary_term: 1,
                seq_no_start: 0,
                operations: vec![BulkWalOp {
                    seq_no: 0,
                    primary_term: 1,
                    kind: BulkWalOpKind::Index,
                    doc_id: "1".to_owned(),
                    routing: None,
                    source: b"{}".to_vec(),
                }],
            },
        )
        .await;
    assert!(tcp_a.stats().control.active_connections >= 1);
    assert!(tcp_a.stats().bulk.active_connections >= 1);

    // Rejecting the probe closes both control and bulk TCP connections immediately.
    a.drop_connections_unless(&id_b, "probe", Duration::from_millis(250), |_| false)
        .await;
    assert_eq!(tcp_a.stats().control.active_connections, 0);
    assert_eq!(tcp_a.stats().bulk.active_connections, 0);

    a.shutdown().await;
    b.shutdown().await;
}
