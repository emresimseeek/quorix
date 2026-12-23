use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use quorix_common::{BoxFuture, NodeId, QuorixResult};
use quorix_transport::config::test_support::LoopbackCertificates;
use quorix_transport::config::test_support::generate_loopback_certificates;
use quorix_transport::{
    BULK_ALPN, BulkWalBatch, BulkWalOp, BulkWalOpKind, CONTROL_ALPN, FLAG_IS_RESPONSE, Plane,
    QuicConfig, QuicServerHandler, QuicTlsConfig, QuicTransport, QuorixNetwork, RpcOpcode,
    SEARCH_ALPN, SEGMENT_CHUNK_BYTES, SearchHitBlock, SegmentChunkBlock, SegmentFetchRequest,
    TlsPolicy, TransportFrame, TransportHit, TransportSearchRequest, W3cTraceContext,
};

struct TestHandler {
    segment: Vec<u8>,
    control_calls: AtomicU64,
    bulk_batches: Mutex<Vec<(u64, BulkWalBatch)>>,
    segment_mapping_versions: Mutex<Vec<u64>>,
    search_requests: Mutex<Vec<(String, u32)>>,
}

impl TestHandler {
    fn new(segment: Vec<u8>) -> Self {
        Self {
            segment,
            control_calls: AtomicU64::new(0),
            bulk_batches: Mutex::new(Vec::new()),
            segment_mapping_versions: Mutex::new(Vec::new()),
            search_requests: Mutex::new(Vec::new()),
        }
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
            Ok(vec![block_one, block_two])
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

struct Node {
    node_id: NodeId,
    transport: Arc<QuicTransport>,
    handler: Arc<TestHandler>,
}

impl Node {
    fn network(&self) -> Arc<dyn QuorixNetwork> {
        Arc::clone(&self.transport) as Arc<dyn QuorixNetwork>
    }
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

async fn bind_node(
    name: &str,
    certs: &LoopbackCertificates,
    segment: Vec<u8>,
    idle_timeout: Duration,
    mapping_version: u64,
) -> Node {
    let node_id = NodeId::new(name).expect("node id");
    let config = QuicConfig::new(node_id.clone())
        .with_bind_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
        .with_control_port(0)
        .with_data_port(0)
        .with_plane_idle_timeout(idle_timeout)
        .with_mapping_version(mapping_version);
    let handler = Arc::new(TestHandler::new(segment));
    let transport = QuicTransport::bind(config, node_tls(certs), handler.clone())
        .await
        .expect("bind QUIC transport");
    Node {
        node_id,
        transport,
        handler,
    }
}

fn register_full_mesh(nodes: &[Node]) {
    for (i, node) in nodes.iter().enumerate() {
        for (j, peer) in nodes.iter().enumerate() {
            if i != j {
                node.transport.register_peer(
                    peer.node_id.clone(),
                    peer.transport.control_addr(),
                    peer.transport.data_addr(),
                );
            }
        }
    }
}

fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|index| {
            let x = (index as u32).wrapping_mul(0x9E37_79B1);
            seed ^ (x >> 24) as u8 ^ (index % 251) as u8
        })
        .collect()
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_plane_roundtrips_over_three_node_loopback_cluster() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let segment_b = pattern_bytes(256 * 1024 + 123, 0x5A);
    let nodes = [
        bind_node(
            "node-a",
            &certs,
            pattern_bytes(1024, 0x11),
            Duration::from_secs(3600),
            42,
        )
        .await,
        bind_node(
            "node-b",
            &certs,
            segment_b.clone(),
            Duration::from_secs(3600),
            42,
        )
        .await,
        bind_node(
            "node-c",
            &certs,
            pattern_bytes(2048, 0x33),
            Duration::from_secs(3600),
            42,
        )
        .await,
    ];

    for node in &nodes {
        assert_ne!(
            node.transport.control_addr().port(),
            node.transport.data_addr().port(),
            "Plane 0 and data endpoints must bind distinct UDP sockets/ports"
        );
        assert_eq!(node.transport.tls_policy(), TlsPolicy::STRICT_TLS13_NO_0RTT);
    }
    register_full_mesh(&nodes);

    let net_a: Arc<dyn QuorixNetwork> = nodes[0].network();
    let net_b: Arc<dyn QuorixNetwork> = nodes[1].network();

    // Handsake/capabilities over Plane 0.
    let caps = tokio::time::timeout(
        Duration::from_secs(30),
        net_a.peer_capabilities(nodes[1].node_id.clone()),
    )
    .await
    .expect("peer_capabilities timed out")
    .expect("peer_capabilities");
    assert_eq!(caps.node_id, nodes[1].node_id);
    assert_eq!(caps.cluster_name, "quorix");
    assert!(caps.supports("quic-v1"));
    assert_eq!((caps.min_wire_version, caps.max_wire_version), (1, 1));
    assert_eq!((caps.min_schema_version, caps.max_schema_version), (1, 1));
    // Cached second call still succeeds.
    let caps_again = net_a
        .peer_capabilities(nodes[1].node_id.clone())
        .await
        .expect("cached capabilities");
    assert_eq!(caps, caps_again);

    // Plane 0 control RPC round-trip with trace TLV + timeout/security epoch.
    let trace = W3cTraceContext::new([0xAB; 16], [0xCD; 8], 0x01);
    let ping = TransportFrame::new(RpcOpcode::Ping, b"heartbeat-1".to_vec())
        .with_timeout_ms(500)
        .with_security_epoch(77)
        .with_trace(trace);
    let pong = tokio::time::timeout(
        Duration::from_secs(30),
        net_a.send_control(nodes[1].node_id.clone(), ping.clone()),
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

    // Third node is reachable over Plane 0 as well.
    let ping_c = TransportFrame::new(RpcOpcode::Control, b"to-c".to_vec());
    let pong_c = net_a
        .send_control(nodes[2].node_id.clone(), ping_c)
        .await
        .expect("send_control to node-c");
    assert_eq!(pong_c.header.opcode, RpcOpcode::Control);
    assert_eq!(pong_c.payload, b"to-c");

    // Plane 1 streamed search round-trip.
    let search_req = TransportSearchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 7,
        query_bytes: b"{\"query\":{\"match_all\":{}}}".to_vec(),
        from: 0,
        size: 10,
        security_epoch: 77,
        remaining_timeout_ms: 3_600_000,
        trace: None,
    };
    let mut search_stream = tokio::time::timeout(
        Duration::from_secs(30),
        net_a.open_search_stream(nodes[1].node_id.clone(), search_req.clone()),
    )
    .await
    .expect("open_search_stream timed out")
    .expect("open_search_stream");
    let mut blocks = Vec::new();
    while let Some(block) = tokio::time::timeout(Duration::from_secs(30), search_stream.recv())
        .await
        .expect("search stream recv timed out")
    {
        blocks.push(block.expect("search block"));
    }
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].shard_id, 7);
    assert_eq!(blocks[0].total_hits, 3);
    assert_eq!(blocks[0].max_score, 9.5);
    assert_eq!(blocks[0].hits.len(), 2);
    assert_eq!(blocks[0].hits[0].doc_id, "logs-2026-doc-1");
    assert_eq!(blocks[0].hits[0].source, search_req.query_bytes);
    assert_eq!(blocks[1].hits.len(), 1);
    assert_eq!(blocks[1].hits[0].doc_id, "logs-2026-doc-3");
    {
        let requests = nodes[1]
            .handler
            .search_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(requests.as_slice(), &[("logs-2026".to_owned(), 7)]);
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
        net_a.send_bulk_wal(nodes[1].node_id.clone(), batch.clone()),
    )
    .await
    .expect("send_bulk_wal timed out")
    .expect("send_bulk_wal");
    assert_eq!(bulk_ack.header.opcode, RpcOpcode::BulkWal);
    assert!(bulk_ack.header.has_flag(FLAG_IS_RESPONSE));
    {
        let recorded = nodes[1]
            .handler
            .bulk_batches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0, 42);
        assert_eq!(recorded[0].1, batch);
    }

    // Plane 2 64 KiB segment chunk streaming.
    let req = SegmentFetchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 7,
        segment_id: "seg-0001".to_owned(),
        file_name: ".qseg".to_owned(),
        offset: 0,
        length: segment_b.len() as u32,
    };
    let chunks = collect_segment(&net_a, &nodes[1].node_id, req.clone()).await;
    let expected_chunks = segment_b.len().div_ceil(SEGMENT_CHUNK_BYTES);
    assert_eq!(chunks.len(), expected_chunks);
    assert!(
        chunks
            .iter()
            .any(|c| c.payload.len() == SEGMENT_CHUNK_BYTES)
    );
    assert!(chunks.last().expect("last chunk").payload.len() < SEGMENT_CHUNK_BYTES);
    for (idx, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.segment_id, "seg-0001");
        assert_eq!(chunk.chunk_index as usize, idx);
        assert_eq!(chunk.offset as usize, idx * SEGMENT_CHUNK_BYTES);
    }
    assert_eq!(reassemble(&chunks), segment_b);
    {
        let versions = nodes[1]
            .handler
            .segment_mapping_versions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(versions.as_slice(), &[42]);
    }

    // Sanity: node B can also stream to node C.
    let req_c = SegmentFetchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 1,
        segment_id: "seg-c".to_owned(),
        file_name: ".qseg".to_owned(),
        offset: 0,
        length: 2048,
    };
    let chunks_c = collect_segment(&net_b, &nodes[2].node_id, req_c).await;
    assert_eq!(reassemble(&chunks_c), pattern_bytes(2048, 0x33));

    // Telemetry sanity across all planes.
    let stats = nodes[0].transport.stats();
    assert!(stats.control.rpcs_completed >= 3);
    assert!(stats.search.rpcs_completed >= 1);
    assert!(stats.bulk.rpcs_completed >= 2);
    assert!(stats.control.bytes_sent > 0 && stats.control.bytes_recv > 0);
    assert!(stats.search.bytes_sent > 0 && stats.search.bytes_recv > 0);
    assert!(stats.bulk.bytes_sent > 0 && stats.bulk.bytes_recv > 0);
    assert_eq!(stats.control.idle_reaps, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plane2_saturation_does_not_starve_plane0_heartbeats() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let segment_b = pattern_bytes(2 * 1024 * 1024, 0xA5);
    let nodes = [
        bind_node(
            "sat-a",
            &certs,
            pattern_bytes(1024, 0x01),
            Duration::from_secs(30),
            7,
        )
        .await,
        bind_node(
            "sat-b",
            &certs,
            segment_b.clone(),
            Duration::from_secs(30),
            7,
        )
        .await,
        bind_node(
            "sat-c",
            &certs,
            pattern_bytes(1024, 0x02),
            Duration::from_secs(30),
            7,
        )
        .await,
    ];
    register_full_mesh(&nodes);

    let net_a: Arc<dyn QuorixNetwork> = nodes[0].network();
    let node_b = nodes[1].node_id.clone();

    let stop = Arc::new(AtomicBool::new(false));
    let transfers_completed = Arc::new(AtomicU64::new(0));
    let bytes_transferred = Arc::new(AtomicU64::new(0));
    let mut saturator_tasks = Vec::new();
    for worker in 0..4u32 {
        let net = Arc::clone(&net_a);
        let peer = node_b.clone();
        let stop = Arc::clone(&stop);
        let transfers_completed = Arc::clone(&transfers_completed);
        let bytes_transferred = Arc::clone(&bytes_transferred);
        let expected = segment_b.clone();
        saturator_tasks.push(tokio::spawn(async move {
            let req = SegmentFetchRequest {
                index: "logs-2026".to_owned(),
                shard_id: worker,
                segment_id: format!("seg-sat-{worker}"),
                file_name: ".qseg".to_owned(),
                offset: 0,
                length: expected.len() as u32,
            };
            while !stop.load(Ordering::Relaxed) {
                let chunks = collect_segment(&net, &peer, req.clone()).await;
                let assembled = reassemble(&chunks);
                assert_eq!(assembled.len(), expected.len());
                assert_eq!(assembled, expected);
                bytes_transferred.fetch_add(assembled.len() as u64, Ordering::Relaxed);
                transfers_completed.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    // Let the Plane 2 saturators get into full flow before measuring heartbeats.
    let wait_start = Instant::now();
    while bytes_transferred.load(Ordering::Relaxed) == 0
        && wait_start.elapsed() < Duration::from_secs(30)
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        bytes_transferred.load(Ordering::Relaxed) > 0,
        "Plane 2 saturators failed to make progress"
    );

    let heartbeat_count = 48u32;
    let mut heartbeat_tasks = Vec::new();
    for index in 0..heartbeat_count {
        let net = Arc::clone(&net_a);
        let peer = node_b.clone();
        heartbeat_tasks.push(tokio::spawn(async move {
            let payload = format!("heartbeat-{index}").into_bytes();
            let frame = TransportFrame::new(RpcOpcode::Ping, payload.clone());
            let response =
                tokio::time::timeout(Duration::from_secs(30), net.send_control(peer, frame))
                    .await
                    .map_err(|_| "heartbeat timed out")?
                    .map_err(|err| {
                        Box::leak(format!("heartbeat failed: {err}").into_boxed_str()) as &str
                    })?;
            if response.header.opcode != RpcOpcode::Pong {
                return Err("heartbeat response opcode was not Pong");
            }
            if !response.header.has_flag(FLAG_IS_RESPONSE) {
                return Err("heartbeat response missing FLAG_IS_RESPONSE");
            }
            if response.payload != payload {
                return Err("heartbeat response payload mismatch");
            }
            Ok(())
        }));
    }

    for task in heartbeat_tasks {
        task.await
            .expect("heartbeat task panicked")
            .expect("heartbeat missed");
    }

    stop.store(true, Ordering::Relaxed);
    for task in saturator_tasks {
        task.await.expect("Plane 2 saturator panicked");
    }

    let completed = transfers_completed.load(Ordering::Relaxed);
    let transferred = bytes_transferred.load(Ordering::Relaxed);
    assert!(
        completed >= 2,
        "expected multiple saturated Plane 2 transfers"
    );
    assert!(
        transferred >= 4 * 1024 * 1024,
        "expected multi-MB Plane 2 traffic"
    );

    let stats = nodes[0].transport.stats();
    assert!(stats.control.rpcs_completed >= u64::from(heartbeat_count));
    assert!(stats.bulk.rpcs_completed >= completed);
    assert!(stats.bulk.bytes_recv > transferred);
    assert_eq!(stats.control.idle_reaps, 0);
    assert_eq!(stats.bulk.zero_rtt_rejected, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tls13_only_and_zero_rtt_disabled_on_all_three_planes() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let inspect_tls = node_tls(&certs);
    assert_eq!(inspect_tls.policy(), TlsPolicy::STRICT_TLS13_NO_0RTT);

    for alpn in [CONTROL_ALPN, SEARCH_ALPN, BULK_ALPN] {
        let server_config = inspect_tls
            .build_server_config(&[alpn])
            .expect("server rustls config");
        assert_eq!(server_config.max_early_data_size, 0);
        assert_eq!(server_config.alpn_protocols, vec![alpn.to_vec()]);

        let client_config = inspect_tls
            .build_client_config(&[alpn])
            .expect("client rustls config");
        assert!(!client_config.enable_early_data);
        assert_eq!(client_config.alpn_protocols, vec![alpn.to_vec()]);
    }

    let nodes = [
        bind_node(
            "rtt-a",
            &certs,
            pattern_bytes(512, 0x10),
            Duration::from_secs(3600),
            0,
        )
        .await,
        bind_node(
            "rtt-b",
            &certs,
            pattern_bytes(512, 0x20),
            Duration::from_secs(3600),
            0,
        )
        .await,
    ];
    register_full_mesh(&nodes);
    let net_a: Arc<dyn QuorixNetwork> = nodes[0].network();
    let node_b = nodes[1].node_id.clone();

    // Confirm each plane negotiates its dedicated ALPN.
    for plane in Plane::ALL {
        let alpn = nodes[0]
            .transport
            .probe_alpn(node_b.clone(), plane)
            .await
            .expect("probe_alpn");
        assert_eq!(alpn.as_slice(), plane.alpn());
    }
    assert_ne!(CONTROL_ALPN, SEARCH_ALPN);
    assert_ne!(SEARCH_ALPN, BULK_ALPN);

    // Confirm outbound 0-RTT is rejected locally on every plane, even on retries.
    for plane in Plane::ALL {
        assert!(
            !nodes[0]
                .transport
                .probe_zero_rtt(node_b.clone(), plane)
                .await
                .expect("probe_zero_rtt"),
            "0-RTT must be rejected on {}",
            plane.as_str()
        );
        assert_eq!(nodes[0].transport.plane_stats(plane).zero_rtt_rejected, 1);

        assert!(
            !nodes[0]
                .transport
                .probe_zero_rtt(node_b.clone(), plane)
                .await
                .expect("probe_zero_rtt retry"),
            "0-RTT must remain rejected on {} after a prior handshake",
            plane.as_str()
        );
        assert_eq!(nodes[0].transport.plane_stats(plane).zero_rtt_rejected, 2);
    }

    // Normal traffic still works on all three planes with 0-RTT disabled.
    let mut stream = net_a
        .open_search_stream(
            node_b.clone(),
            TransportSearchRequest {
                index: "idx".to_owned(),
                shard_id: 0,
                query_bytes: Vec::new(),
                from: 0,
                size: 1,
                security_epoch: 1,
                remaining_timeout_ms: 3_600_000,
                trace: None,
            },
        )
        .await
        .expect("search after 0-RTT probes");
    assert!(stream.recv().await.expect("block").is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plane1_and_plane2_connections_are_lazy_and_reused() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    // Long enough that the reaper cannot fire while the test runs.
    let idle = Duration::from_secs(3600);
    let segment_b = pattern_bytes(128 * 1024 + 17, 0x77);
    let nodes = [
        bind_node("idle-a", &certs, pattern_bytes(128, 0x41), idle, 9).await,
        bind_node("idle-b", &certs, segment_b.clone(), idle, 9).await,
    ];
    register_full_mesh(&nodes);
    let net_a: Arc<dyn QuorixNetwork> = nodes[0].network();
    let node_b = nodes[1].node_id.clone();

    // Plane 1 and Plane 2 start lazy (no connections before first RPC).
    assert_eq!(
        nodes[0]
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        0
    );
    assert_eq!(
        nodes[0]
            .transport
            .plane_stats(Plane::Bulk)
            .active_connections,
        0
    );

    // Plane 0 eagerly establishes its persistent connection.
    let eager_wait = Instant::now();
    while nodes[0]
        .transport
        .plane_stats(Plane::Control)
        .active_connections
        == 0
        && eager_wait.elapsed() < Duration::from_secs(60)
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        nodes[0]
            .transport
            .plane_stats(Plane::Control)
            .active_connections,
        1,
        "Plane 0 should eagerly establish a persistent connection"
    );

    let search_req = TransportSearchRequest {
        index: "lazy-test".to_owned(),
        shard_id: 2,
        query_bytes: b"q".to_vec(),
        from: 0,
        size: 5,
        security_epoch: 1,
        remaining_timeout_ms: 3_600_000,
        trace: None,
    };
    for _ in 0..2 {
        let mut stream = net_a
            .open_search_stream(node_b.clone(), search_req.clone())
            .await
            .expect("search stream");
        while let Some(block) = stream.recv().await {
            block.expect("search block");
        }
        assert_eq!(
            nodes[0]
                .transport
                .plane_stats(Plane::Search)
                .active_connections,
            1,
            "consecutive Plane 1 RPCs must reuse one lazy connection"
        );
        assert_eq!(
            nodes[0]
                .transport
                .plane_stats(Plane::Bulk)
                .active_connections,
            0,
            "Plane 1 traffic must not create a Plane 2 connection"
        );
    }

    let seg_req = SegmentFetchRequest {
        index: "lazy-test".to_owned(),
        shard_id: 2,
        segment_id: "seg-lazy".to_owned(),
        file_name: ".qseg".to_owned(),
        offset: 0,
        length: segment_b.len() as u32,
    };
    for _ in 0..2 {
        let blocks = collect_segment(&net_a, &node_b, seg_req.clone()).await;
        assert_eq!(reassemble(&blocks), segment_b);
        assert_eq!(
            nodes[0]
                .transport
                .plane_stats(Plane::Bulk)
                .active_connections,
            1,
            "consecutive Plane 2 RPCs must reuse one lazy connection"
        );
    }
    // Plane 1 and Plane 2 hold distinct QUIC connections on the shared data endpoint.
    assert_eq!(
        nodes[0]
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        1
    );
    assert_eq!(
        nodes[0]
            .transport
            .plane_stats(Plane::Bulk)
            .active_connections,
        1
    );
    let ping = TransportFrame::new(RpcOpcode::Ping, b"alive".to_vec());
    let pong = net_a
        .send_control(node_b.clone(), ping.clone())
        .await
        .expect("control alive");
    assert_eq!(pong.header.opcode, RpcOpcode::Pong);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn idle_plane1_and_plane2_connections_are_reaped_and_plane0_is_kept() {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let idle = Duration::from_millis(200);
    let segment_b = pattern_bytes(128 * 1024 + 17, 0x77);
    let nodes = [
        bind_node("reap-a", &certs, pattern_bytes(128, 0x41), idle, 9).await,
        bind_node("reap-b", &certs, segment_b.clone(), idle, 9).await,
    ];
    register_full_mesh(&nodes);
    let net_a: Arc<dyn QuorixNetwork> = nodes[0].network();
    let node_b = nodes[1].node_id.clone();

    let search_req = TransportSearchRequest {
        index: "lazy-test".to_owned(),
        shard_id: 2,
        query_bytes: b"q".to_vec(),
        from: 0,
        size: 5,
        security_epoch: 1,
        remaining_timeout_ms: 3_600_000,
        trace: None,
    };
    let mut stream = net_a
        .open_search_stream(node_b.clone(), search_req.clone())
        .await
        .expect("search stream");
    while let Some(block) = stream.recv().await {
        block.expect("search block");
    }
    let seg_req = SegmentFetchRequest {
        index: "lazy-test".to_owned(),
        shard_id: 2,
        segment_id: "seg-lazy".to_owned(),
        file_name: ".qseg".to_owned(),
        offset: 0,
        length: segment_b.len() as u32,
    };
    let blocks = collect_segment(&net_a, &node_b, seg_req).await;
    assert_eq!(reassemble(&blocks), segment_b);

    // Plane 0 connects eagerly; wait until it is up.
    let control_wait = Instant::now();
    while nodes[0]
        .transport
        .plane_stats(Plane::Control)
        .active_connections
        == 0
        && control_wait.elapsed() < Duration::from_secs(60)
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // Wait for the reaper; a longer wait only makes the reap more certain.
    let reap_wait = Instant::now();
    while (nodes[0]
        .transport
        .plane_stats(Plane::Search)
        .active_connections
        != 0
        || nodes[0]
            .transport
            .plane_stats(Plane::Bulk)
            .active_connections
            != 0)
        && reap_wait.elapsed() < Duration::from_secs(60)
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let search_stats = nodes[0].transport.plane_stats(Plane::Search);
    let bulk_stats = nodes[0].transport.plane_stats(Plane::Bulk);
    let control_stats = nodes[0].transport.plane_stats(Plane::Control);
    assert_eq!(
        search_stats.active_connections, 0,
        "idle Plane 1 connection should be reaped"
    );
    assert!(search_stats.idle_reaps >= 1);
    assert_eq!(
        bulk_stats.active_connections, 0,
        "idle Plane 2 connection should be reaped"
    );
    assert!(bulk_stats.idle_reaps >= 1);
    assert_eq!(
        control_stats.active_connections, 1,
        "persistent Plane 0 connection must not be reaped"
    );
    assert_eq!(control_stats.idle_reaps, 0);

    // A new RPC after the reap reconnects lazily.
    let mut stream = net_a
        .open_search_stream(node_b.clone(), search_req)
        .await
        .expect("search stream after idle reap");
    while let Some(block) = stream.recv().await {
        block.expect("search block after reap");
    }
}
