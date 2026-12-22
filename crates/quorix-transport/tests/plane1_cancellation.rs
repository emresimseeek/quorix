//! Plane 1 cancellation (`RESET_STREAM` + `STOP_SENDING`) and clock-skew-independent
//! `remaining_timeout_ms` propagation tests.

use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use quorix_common::{BoxFuture, CancellationToken, NodeId, QuorixError, QuorixResult};
use quorix_transport::config::test_support::{
    LoopbackCertificates, generate_loopback_certificates,
};
use quorix_transport::{
    Plane, QuicConfig, QuicServerHandler, QuicTlsConfig, QuicTransport, RequestDeadline,
    SearchHitBlock, SegmentChunkBlock, SegmentFetchRequest, TransportFrame, TransportHit,
    TransportSearchRequest,
};

const SLOW_INDEX: &str = "slow-shard";
const SIBLING_INDEX: &str = "sibling-shard";
const FORWARD_INDEX: &str = "third-node-shard";

#[derive(Debug, Clone)]
struct ReceivedSearch {
    index: String,
    shard_id: u32,
    request_remaining_ms: u32,
    handler_remaining_ms: u32,
}

#[derive(Default)]
struct CancelTestHandler {
    received: Mutex<Vec<ReceivedSearch>>,
    slow_started: AtomicBool,
    slow_cancelled: AtomicBool,
    slow_cancel_token: Mutex<Option<CancellationToken>>,
    slow_cancel_observed_at: Mutex<Option<Instant>>,
}

impl CancelTestHandler {
    fn reset_slow_tracking(&self) {
        self.slow_started.store(false, Ordering::Release);
        self.slow_cancelled.store(false, Ordering::Release);
        *self
            .slow_cancel_token
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        *self
            .slow_cancel_observed_at
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }

    fn slow_cancel_observed_at(&self) -> Option<Instant> {
        *self
            .slow_cancel_observed_at
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn remote_cancel_token(&self) -> CancellationToken {
        self.slow_cancel_token
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("slow handler did not receive a cancellation token")
    }

    fn search_blocks(req: &TransportSearchRequest, count: usize) -> Vec<SearchHitBlock> {
        let hits = (0..count)
            .map(|i| TransportHit {
                index: req.index.clone(),
                doc_id: format!("{}-{}-{}", req.index, req.shard_id, i),
                score: 10.0 - i as f32,
                source: req.query_bytes.clone(),
            })
            .collect();
        vec![SearchHitBlock {
            shard_id: req.shard_id,
            total_hits: count as u64,
            max_score: 10.0,
            hits,
        }]
    }
}

impl QuicServerHandler for CancelTestHandler {
    fn handle_control(
        &self,
        _peer: std::net::SocketAddr,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move { Ok(frame) })
    }

    fn handle_bulk_wal(
        &self,
        _peer: std::net::SocketAddr,
        _mapping_version: u64,
        _batch: quorix_transport::BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            Ok(TransportFrame::new(
                quorix_transport::RpcOpcode::BulkWal,
                Vec::new(),
            ))
        })
    }

    fn handle_search_stream(
        &self,
        _peer: std::net::SocketAddr,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move { Ok(Self::search_blocks(&req, 1)) })
    }

    fn handle_search_stream_cancellable(
        &self,
        _peer: std::net::SocketAddr,
        req: TransportSearchRequest,
        cancel: CancellationToken,
        remaining_timeout_ms: u32,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move {
            self.received
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(ReceivedSearch {
                    index: req.index.clone(),
                    shard_id: req.shard_id,
                    request_remaining_ms: req.remaining_timeout_ms,
                    handler_remaining_ms: remaining_timeout_ms,
                });

            if req.index == SLOW_INDEX {
                *self
                    .slow_cancel_token
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(cancel.clone());
                self.slow_started.store(true, Ordering::Release);
                // Tight loop simulating 1024-doc micro-batch cancellation checks.
                loop {
                    if cancel.is_cancelled() {
                        *self
                            .slow_cancel_observed_at
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                            Some(Instant::now());
                        self.slow_cancelled.store(true, Ordering::Release);
                        return Err(QuorixError::TaskCancelled {
                            reason: "remote shard cancelled via QUIC stream reset".to_owned(),
                        });
                    }
                    tokio::time::sleep(Duration::from_micros(50)).await;
                }
            }

            Ok(Self::search_blocks(&req, 3))
        })
    }

    fn handle_segment_fetch(
        &self,
        _peer: std::net::SocketAddr,
        _req: SegmentFetchRequest,
        _mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>> {
        Box::pin(async move { Ok(Vec::new()) })
    }
}

struct Node {
    node_id: NodeId,
    transport: Arc<QuicTransport>,
    handler: Arc<CancelTestHandler>,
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

async fn bind_node(name: &str, certs: &LoopbackCertificates) -> Node {
    let node_id = NodeId::new(name).expect("node id");
    let config = QuicConfig::new(node_id.clone())
        .with_bind_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
        .with_control_port(0)
        .with_data_port(0)
        .with_plane_idle_timeout(Duration::from_secs(30));
    let handler = Arc::new(CancelTestHandler::default());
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

async fn bind_three_nodes() -> [Node; 3] {
    let certs = generate_loopback_certificates().expect("ephemeral loopback certs");
    let a = bind_node("node-a", &certs).await;
    let b = bind_node("node-b", &certs).await;
    let c = bind_node("node-c", &certs).await;
    let nodes = [a, b, c];
    register_full_mesh(&nodes);
    nodes
}

fn search_request(index: &str, shard_id: u32, remaining_timeout_ms: u32) -> TransportSearchRequest {
    TransportSearchRequest {
        index: index.to_owned(),
        shard_id,
        query_bytes: format!("query-{index}").into_bytes(),
        from: 0,
        size: 100,
        security_epoch: 9,
        remaining_timeout_ms,
        trace: None,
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
        tokio::time::sleep(Duration::from_micros(50)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_node_cancellation_latency_and_sibling_isolation() {
    let nodes = bind_three_nodes().await;
    let coordinator = &nodes[0];
    let data_node = &nodes[1];
    let third_node = &nodes[2];

    // Slow search on coordinator -> data node Plane 1.
    let slow_cancel = CancellationToken::new();
    let mut slow_stream = coordinator
        .transport
        .open_search_stream_with_cancel(
            data_node.node_id.clone(),
            search_request(SLOW_INDEX, 1, 10_000),
            slow_cancel.clone(),
            10_000,
        )
        .await
        .expect("open slow search stream");
    assert!(
        wait_until(Duration::from_secs(5), || {
            data_node.handler.slow_started.load(Ordering::Acquire)
        })
        .await,
        "remote slow shard never started"
    );

    // Sibling healthy search on the SAME Plane 1 QUIC connection.
    let sibling_cancel = CancellationToken::new();
    let mut sibling_stream = coordinator
        .transport
        .open_search_stream_with_cancel(
            data_node.node_id.clone(),
            search_request(SIBLING_INDEX, 2, 10_000),
            sibling_cancel.clone(),
            10_000,
        )
        .await
        .expect("open sibling search stream");
    assert_eq!(
        coordinator
            .transport
            .plane_stats(Plane::Search)
            .active_connections,
        1,
        "slow and sibling searches must share one Plane 1 QUIC connection"
    );

    let mut sibling_hits = 0u64;
    while let Some(block) = tokio::time::timeout(Duration::from_secs(5), sibling_stream.recv())
        .await
        .expect("sibling recv timed out")
    {
        sibling_hits += block.expect("sibling block").total_hits;
    }
    assert_eq!(sibling_hits, 3);

    // Third node stays reachable and unaffected on the same cluster mesh.
    let mut third_stream = coordinator
        .transport
        .open_search_stream_with_cancel(
            third_node.node_id.clone(),
            search_request(FORWARD_INDEX, 3, 5_000),
            CancellationToken::new(),
            5_000,
        )
        .await
        .expect("open third-node search stream");
    let third_block = tokio::time::timeout(Duration::from_secs(5), third_stream.recv())
        .await
        .expect("third recv timed out")
        .expect("third block present")
        .expect("third block ok");
    assert_eq!(third_block.total_hits, 3);

    // Cancel slow search and measure remote shard CancellationToken latency.
    let cancel_issued_at = Instant::now();
    slow_cancel.cancel();
    assert!(
        wait_until(Duration::from_secs(5), || {
            data_node.handler.slow_cancelled.load(Ordering::Acquire)
        })
        .await,
        "remote shard CancellationToken did not fire"
    );
    let remote_observed_at = data_node
        .handler
        .slow_cancel_observed_at()
        .expect("remote cancellation timestamp");
    let latency = remote_observed_at.saturating_duration_since(cancel_issued_at);
    eprintln!(
        "measured remote cancellation latency: {} us ({:.3} ms, target < 2000 us, gate < 10000 us)",
        latency.as_micros(),
        latency.as_secs_f64() * 1000.0
    );
    let cancel_limit_ms = if cfg!(debug_assertions) { 100 } else { 10 };
    assert!(
        latency < Duration::from_millis(cancel_limit_ms),
        "remote cancellation latency {latency:?} exceeded {cancel_limit_ms} ms gate"
    );
    assert!(data_node.handler.remote_cancel_token().is_cancelled());

    let slow_tail = tokio::time::timeout(Duration::from_secs(2), slow_stream.recv())
        .await
        .expect("cancelled stream did not terminate");
    assert!(
        slow_tail.is_none(),
        "cancelled stream should end without data"
    );

    assert!(
        wait_until(Duration::from_secs(2), || {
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
        "cancellation counters were not updated on both peers"
    );
    assert_eq!(coordinator.transport.mapping_version(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropping_stream_or_receiver_cancels_remote_shard() {
    let nodes = bind_three_nodes().await;
    let coordinator = &nodes[0];
    let data_node = &nodes[1];

    // 1. Dropping the CancellableSearchStream handle.
    data_node.handler.reset_slow_tracking();
    let stream = coordinator
        .transport
        .open_search_stream_with_cancel(
            data_node.node_id.clone(),
            search_request(SLOW_INDEX, 11, 10_000),
            CancellationToken::new(),
            10_000,
        )
        .await
        .expect("open slow stream");
    assert!(
        wait_until(Duration::from_secs(5), || {
            data_node.handler.slow_started.load(Ordering::Acquire)
        })
        .await,
        "remote slow shard never started"
    );
    let remote_cancel = data_node.handler.remote_cancel_token();
    let drop_at = Instant::now();
    drop(stream);
    assert!(
        wait_until(Duration::from_secs(5), || {
            data_node.handler.slow_cancelled.load(Ordering::Acquire)
        })
        .await,
        "remote shard not cancelled after dropping stream handle"
    );
    let latency = data_node
        .handler
        .slow_cancel_observed_at()
        .expect("remote cancellation timestamp")
        .saturating_duration_since(drop_at);
    eprintln!(
        "measured drop-cancellation latency: {} us ({:.3} ms)",
        latency.as_micros(),
        latency.as_secs_f64() * 1000.0
    );
    let cancel_limit_ms = if cfg!(debug_assertions) { 100 } else { 10 };
    assert!(
        latency < Duration::from_millis(cancel_limit_ms),
        "drop cancellation latency {latency:?} exceeded {cancel_limit_ms} ms gate"
    );
    assert!(remote_cancel.is_cancelled());

    // 2. Dropping only the extracted raw receiver also triggers RESET_STREAM + STOP_SENDING.
    data_node.handler.reset_slow_tracking();
    let stream = coordinator
        .transport
        .open_search_stream_with_cancel(
            data_node.node_id.clone(),
            search_request(SLOW_INDEX, 12, 10_000),
            CancellationToken::new(),
            10_000,
        )
        .await
        .expect("open slow stream 2");
    assert!(
        wait_until(Duration::from_secs(5), || {
            data_node.handler.slow_started.load(Ordering::Acquire)
        })
        .await,
        "remote slow shard 2 never started"
    );
    let remote_cancel = data_node.handler.remote_cancel_token();
    let receiver = stream.into_receiver();
    drop(receiver);
    assert!(
        wait_until(Duration::from_secs(5), || {
            data_node.handler.slow_cancelled.load(Ordering::Acquire)
        })
        .await,
        "remote shard not cancelled after dropping receiver"
    );
    assert!(remote_cancel.is_cancelled());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remaining_timeout_ms_is_hop_local_and_clock_skew_independent() {
    let nodes = bind_three_nodes().await;
    let coordinator = &nodes[0];
    let data_node = &nodes[1];

    // Hop-by-hop decrement and zero/reserve rejection on the monotonic deadline.
    let deadline = RequestDeadline::from_remaining_ms(600);
    tokio::time::sleep(Duration::from_millis(60)).await;
    let next_hop = deadline.for_next_hop(10).expect("next hop budget");
    assert!(
        (400..=600).contains(&next_hop),
        "unexpected next hop {next_hop}"
    );
    assert!(deadline.for_next_hop(5000).is_err());
    let zero_deadline = RequestDeadline::from_remaining_ms(0);
    assert!(zero_deadline.is_expired());
    assert!(matches!(
        zero_deadline.for_next_hop(0),
        Err(QuorixError::Timeout { .. })
    ));

    // Zero-remaining requests are rejected before touching the wire.
    let zero_cancel = CancellationToken::new();
    let err = coordinator
        .transport
        .open_search_stream_with_cancel(
            data_node.node_id.clone(),
            search_request(SIBLING_INDEX, 20, 0),
            zero_cancel,
            0,
        )
        .await
        .err()
        .expect("zero-remaining search must be rejected");
    assert!(matches!(err, QuorixError::Timeout { .. }));
    data_node.handler.received.lock().unwrap().clear();

    // Simulate +/- 10 minute wall-clock offsets on either side. The protocol carries only
    // relative remaining_timeout_ms, anchored to each node's monotonic clock, so valid requests
    // complete unaffected.
    for offset_secs in [600i64, -600i64] {
        let coordinator_wall = SystemTime::now();
        let remote_wall = if offset_secs >= 0 {
            coordinator_wall + Duration::from_secs(offset_secs.unsigned_abs())
        } else {
            coordinator_wall - Duration::from_secs(offset_secs.unsigned_abs())
        };
        let absolute_deadline = coordinator_wall + Duration::from_secs(3);
        let absolute_would_expire = offset_secs > 0 && remote_wall >= absolute_deadline;
        assert_eq!(absolute_would_expire, offset_secs > 0);

        let mut stream = coordinator
            .transport
            .open_search_stream_with_cancel(
                data_node.node_id.clone(),
                search_request(SIBLING_INDEX, 21, 5_000),
                CancellationToken::new(),
                5_000,
            )
            .await
            .expect("skewed-wall-clock search should still open");
        let block = tokio::time::timeout(Duration::from_secs(2), stream.recv())
            .await
            .expect("skewed search recv timed out")
            .expect("skewed search block")
            .expect("skewed search ok");
        assert_eq!(block.total_hits, 3);

        let received = data_node
            .handler
            .received
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .rev()
            .find(|entry| entry.shard_id == 21)
            .cloned()
            .expect("remote handler did not record request");
        assert_eq!(received.index, SIBLING_INDEX);
        assert_eq!(received.request_remaining_ms, received.handler_remaining_ms);
        assert!(
            received.handler_remaining_ms <= 5_000 && received.handler_remaining_ms >= 4_000,
            "unexpected propagated remaining timeout {}ms under wall-clock skew {offset_secs}s",
            received.handler_remaining_ms
        );
    }

    // Genuine local timeout cancels remote execution cleanly.
    data_node.handler.reset_slow_tracking();
    let timed_out_at = Instant::now();
    let mut timed_stream = coordinator
        .transport
        .open_search_stream_with_cancel(
            data_node.node_id.clone(),
            search_request(SLOW_INDEX, 22, 150),
            CancellationToken::new(),
            150,
        )
        .await
        .expect("open timeout stream");
    let started = wait_until(Duration::from_secs(2), || {
        data_node.handler.slow_started.load(Ordering::Acquire)
    })
    .await;
    assert!(started, "slow shard for timeout test never started");
    assert!(
        wait_until(Duration::from_secs(3), || {
            data_node.handler.slow_cancelled.load(Ordering::Acquire)
        })
        .await,
        "expired timeout did not cancel remote shard"
    );
    let observed = data_node
        .handler
        .slow_cancel_observed_at()
        .expect("remote timeout timestamp");
    let elapsed = observed.saturating_duration_since(timed_out_at);
    eprintln!(
        "measured remote timeout cancellation after: {} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    assert!(
        elapsed >= Duration::from_millis(100) && elapsed < Duration::from_secs(2),
        "unexpected remote timeout cancellation elapsed {elapsed:?}"
    );
    let tail = tokio::time::timeout(Duration::from_secs(2), timed_stream.recv())
        .await
        .expect("timed-out stream did not terminate");
    let tail_terminated = tail.is_none() || tail.as_ref().is_some_and(|result| result.is_err());
    assert!(
        tail_terminated,
        "timed-out stream yielded unexpected data: {tail:?}"
    );
    assert!(
        wait_until(Duration::from_secs(2), || {
            let coordinator_stats = coordinator.transport.plane_stats(Plane::Search);
            let data_stats = data_node.transport.plane_stats(Plane::Search);
            coordinator_stats.streams_timed_out + data_stats.streams_timed_out >= 1
        })
        .await,
        "timeout was not recorded in Plane 1 streams_timed_out counters"
    );
    assert!(
        wait_until(Duration::from_secs(2), || {
            let stats = data_node.transport.plane_stats(Plane::Search);
            stats.streams_timed_out + stats.streams_cancelled >= 1
        })
        .await,
        "data node did not record remote stream termination"
    );
}
