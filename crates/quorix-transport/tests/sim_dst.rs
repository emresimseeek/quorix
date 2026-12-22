//! Tier-1 deterministic simulation tests for [`SimQuorixNetwork`] and the `turmoil` adapter.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use quorix_common::{BoxFuture, CancellationToken, NodeId, QuorixError, QuorixResult};
use quorix_transport::{
    BulkWalBatch, BulkWalOp, BulkWalOpKind, FLAG_IS_RESPONSE, Plane, PlaneFaultProfile, QuicConfig,
    QuicServerHandler, QuorixNetwork, RpcOpcode, SearchHitBlock, SegmentChunkBlock,
    SegmentFetchRequest, SimEventKind, SimEventTrace, SimNetworkHub, TURMOIL_MAX_UDP_FRAME_BYTES,
    TransportFrame, TransportHit, TransportSearchRequest, decode_frame, encode_frame,
    run_turmoil_frame_exchange, run_turmoil_frame_responder,
};

const SLOW_INDEX: &str = "slow";

#[derive(Default)]
struct SimTestHandler {
    slow_started: AtomicUsize,
    slow_cancelled: AtomicUsize,
    search_requests: Mutex<Vec<(String, u32, u32)>>,
    bulk_batches: Mutex<Vec<BulkWalBatch>>,
    segment_fetches: Mutex<Vec<SegmentFetchRequest>>,
}

impl SimTestHandler {
    fn search_blocks(req: &TransportSearchRequest) -> Vec<SearchHitBlock> {
        if req.index == "empty" {
            return Vec::new();
        }
        vec![
            SearchHitBlock {
                shard_id: req.shard_id,
                total_hits: 2,
                max_score: 3.5,
                hits: vec![TransportHit {
                    index: req.index.clone(),
                    doc_id: format!("{}-{}-0", req.index, req.shard_id),
                    score: 3.5,
                    source: req.query_bytes.clone(),
                }],
            },
            SearchHitBlock {
                shard_id: req.shard_id,
                total_hits: 2,
                max_score: 3.5,
                hits: vec![TransportHit {
                    index: req.index.clone(),
                    doc_id: format!("{}-{}-1", req.index, req.shard_id),
                    score: 2.5,
                    source: req.query_bytes.clone(),
                }],
            },
        ]
    }

    fn segment_blocks(req: &SegmentFetchRequest) -> Vec<SegmentChunkBlock> {
        vec![
            SegmentChunkBlock {
                segment_id: req.segment_id.clone(),
                chunk_index: 0,
                offset: req.offset,
                checksum_xxh3: 0,
                payload: vec![0xAB; 16],
            },
            SegmentChunkBlock {
                segment_id: req.segment_id.clone(),
                chunk_index: 1,
                offset: req.offset + 16,
                checksum_xxh3: 0,
                payload: vec![0xCD; 16],
            },
        ]
    }
}

impl QuicServerHandler for SimTestHandler {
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
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            self.bulk_batches
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(batch);
            let mut frame = TransportFrame::new(RpcOpcode::BulkWal, Vec::new());
            frame.header.set_flag(FLAG_IS_RESPONSE);
            Ok(frame)
        })
    }

    fn handle_search_stream(
        &self,
        _peer: SocketAddr,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move { Ok(Self::search_blocks(&req)) })
    }

    fn handle_search_stream_cancellable(
        &self,
        _peer: SocketAddr,
        req: TransportSearchRequest,
        cancel: CancellationToken,
        remaining_timeout_ms: u32,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move {
            self.search_requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((req.index.clone(), req.shard_id, remaining_timeout_ms));
            if req.index == SLOW_INDEX {
                self.slow_started.fetch_add(1, Ordering::AcqRel);
                loop {
                    if cancel.is_cancelled() {
                        self.slow_cancelled.fetch_add(1, Ordering::AcqRel);
                        return Err(QuorixError::TaskCancelled {
                            reason: "remote shard cancelled".to_owned(),
                        });
                    }
                    tokio::task::yield_now().await;
                }
            }
            Ok(Self::search_blocks(&req))
        })
    }

    fn handle_segment_fetch(
        &self,
        _peer: SocketAddr,
        req: SegmentFetchRequest,
        _mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>> {
        Box::pin(async move {
            self.segment_fetches
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(req.clone());
            Ok(Self::segment_blocks(&req))
        })
    }
}

fn node_id(node: &str) -> NodeId {
    NodeId::new(node).expect("valid node id")
}

fn ping_frame() -> TransportFrame {
    TransportFrame::new(RpcOpcode::Ping, b"ping".to_vec()).with_timeout_ms(5_000)
}

fn search_req(index: &str, shard_id: u32, remaining_timeout_ms: u32) -> TransportSearchRequest {
    TransportSearchRequest {
        index: index.to_owned(),
        shard_id,
        query_bytes: format!("query-{index}").into_bytes(),
        from: 0,
        size: 10,
        security_epoch: 7,
        remaining_timeout_ms,
        trace: None,
    }
}

fn bulk_batch(shard_id: u32) -> BulkWalBatch {
    BulkWalBatch {
        index: "sim-index".to_owned(),
        shard_id,
        primary_term: 3,
        seq_no_start: 11,
        operations: vec![BulkWalOp {
            kind: BulkWalOpKind::Index,
            doc_id: format!("doc-{shard_id}"),
            source: b"{\"field\":1}".to_vec(),
            seq_no: 11,
            primary_term: 3,
        }],
    }
}

fn segment_request() -> SegmentFetchRequest {
    SegmentFetchRequest {
        index: "sim-index".to_owned(),
        shard_id: 0,
        segment_id: "seg-0001".to_owned(),
        file_name: ".qseg".to_owned(),
        offset: 0,
        length: 32,
    }
}

async fn yield_until(mut predicate: impl FnMut() -> bool, max_iters: usize) -> bool {
    for _ in 0..max_iters {
        if predicate() {
            return true;
        }
        tokio::task::yield_now().await;
    }
    predicate()
}

async fn flush_tasks() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

async fn drain_search_stream(
    mut stream: quorix_transport::CancellableSearchStream,
) -> (usize, u64) {
    let mut blocks = 0usize;
    let mut total_hits = 0u64;
    while let Some(block) = stream.recv().await {
        let block = block.expect("search block");
        blocks += 1;
        total_hits += block.total_hits;
    }
    (blocks, total_hits)
}

async fn deterministic_scenario(seed: u64) -> (SimEventTrace, u64) {
    let hub = SimNetworkHub::new(seed);
    let handlers: Vec<Arc<SimTestHandler>> = (0..5)
        .map(|_| Arc::new(SimTestHandler::default()))
        .collect();
    let mut nodes = Vec::new();
    for (i, handler) in handlers.iter().enumerate() {
        let config = QuicConfig::new(node_id(&format!("node-{i}")))
            .with_cluster_name("sim-cluster")
            .with_capabilities(vec!["quic-v1".to_owned(), "sim-v1".to_owned()]);
        let handler: Arc<dyn QuicServerHandler> = Arc::clone(handler) as Arc<dyn QuicServerHandler>;
        nodes.push(hub.register_node_with_config(config, handler));
    }
    let ids: Vec<NodeId> = nodes.iter().map(|n| n.node_id().clone()).collect();

    // Capability negotiation across the mesh reuses Hello + negotiate_link.
    for (i, node) in nodes.iter().enumerate() {
        for (j, target) in ids.iter().enumerate() {
            if i == j {
                continue;
            }
            let caps = node
                .peer_capabilities(target.clone())
                .await
                .expect("peer capabilities");
            assert_eq!(&caps.node_id, target);
            assert_eq!(caps.cluster_name, "sim-cluster");
            assert!(caps.negotiated_wire_version >= 1);
        }
    }

    // Normal control heartbeat, bulk WAL, segment chunks, and streamed search.
    let pong = nodes[0]
        .send_control(ids[1].clone(), ping_frame())
        .await
        .expect("control ping");
    assert_eq!(pong.header.opcode, RpcOpcode::Pong);
    assert!(pong.header.has_flag(FLAG_IS_RESPONSE));

    nodes[0]
        .send_bulk_wal(ids[1].clone(), bulk_batch(0))
        .await
        .expect("bulk wal");
    nodes[0].set_mapping_version(4);
    nodes[1].set_mapping_version(4);
    nodes[2].set_mapping_version(4);
    let mut segment_stream = nodes[0]
        .fetch_segment_chunks(ids[2].clone(), segment_request())
        .await
        .expect("segment fetch");
    let mut chunks = 0usize;
    while let Some(chunk) = segment_stream.recv().await {
        let chunk = chunk.expect("segment chunk");
        assert_eq!(chunk.chunk_index as usize, chunks);
        chunks += 1;
    }
    assert_eq!(chunks, 2);

    let search = nodes[0]
        .open_search_stream_with_cancel(
            ids[3].clone(),
            search_req("normal", 2, 5_000),
            CancellationToken::new(),
            5_000,
        )
        .await
        .expect("normal search");
    assert_eq!(drain_search_stream(search).await, (2, 4));

    // Explicit cancellation of a slow remote handler.
    let cancel = CancellationToken::new();
    let slow = nodes[0]
        .open_search_stream_with_cancel(
            ids[2].clone(),
            search_req(SLOW_INDEX, 3, 5_000),
            cancel.clone(),
            5_000,
        )
        .await
        .expect("slow search");
    assert!(
        yield_until(
            || handlers[2].slow_started.load(Ordering::Acquire) >= 1,
            20_000
        )
        .await
    );
    cancel.cancel();
    assert!(
        yield_until(
            || handlers[2].slow_cancelled.load(Ordering::Acquire) >= 1,
            20_000
        )
        .await
    );
    drop(slow);

    // Asymmetric partition.
    hub.partition(&ids[0], &ids[1]);
    assert!(matches!(
        nodes[0].send_control(ids[1].clone(), ping_frame()).await,
        Err(QuorixError::ServiceUnavailable { .. })
    ));
    assert!(
        nodes[1]
            .send_control(ids[0].clone(), ping_frame())
            .await
            .is_ok()
    );
    hub.heal(&ids[0], &ids[1]);
    assert!(
        nodes[0]
            .send_control(ids[1].clone(), ping_frame())
            .await
            .is_ok()
    );

    // Plane 2 stall while Plane 0 stays fast.
    hub.set_plane_fault(Plane::Bulk, PlaneFaultProfile::new().stalled());
    assert!(matches!(
        nodes[0].send_bulk_wal(ids[1].clone(), bulk_batch(1)).await,
        Err(QuorixError::Timeout { .. })
    ));
    assert!(
        nodes[0]
            .send_control(ids[1].clone(), ping_frame())
            .await
            .is_ok()
    );
    hub.set_plane_fault(Plane::Bulk, PlaneFaultProfile::new());

    // Seeded drop / reorder / duplicate with latency jitter.
    let faulted_profile = PlaneFaultProfile::new()
        .with_latency(1, 4)
        .with_drop_prob(0.25)
        .with_reorder_prob(0.30)
        .with_duplicate_prob(0.30);
    hub.set_link_fault(&ids[0], &ids[2], Plane::Search, faulted_profile);
    for i in 0..8u32 {
        if let Ok(stream) = nodes[0]
            .open_search_stream_with_cancel(
                ids[2].clone(),
                search_req("faulted", 10 + i, 500),
                CancellationToken::new(),
                500,
            )
            .await
        {
            let mut stream = stream;
            while let Some(block) = stream.recv().await {
                if block.is_ok() {
                    // Ignore injected response loss; the trace records every decision.
                }
            }
        }
    }
    hub.set_link_fault(
        &ids[0],
        &ids[2],
        Plane::Bulk,
        faulted_profile.with_stall(false),
    );
    for i in 0..4u32 {
        let _ = nodes[0]
            .send_bulk_wal(ids[2].clone(), bulk_batch(20 + i))
            .await;
    }
    hub.clear_link_fault(&ids[0], &ids[2], Plane::Search);
    hub.clear_link_fault(&ids[0], &ids[2], Plane::Bulk);

    // Abrupt crash with an active remote stream, then clean restart.
    let slow_handle = nodes[0]
        .open_search_stream_with_cancel(
            ids[4].clone(),
            search_req(SLOW_INDEX, 99, 5_000),
            CancellationToken::new(),
            5_000,
        )
        .await
        .expect("slow search before crash");
    assert!(
        yield_until(
            || handlers[4].slow_started.load(Ordering::Acquire) >= 1,
            20_000
        )
        .await
    );
    hub.crash_node(&ids[4]);
    assert!(
        yield_until(
            || handlers[4].slow_cancelled.load(Ordering::Acquire) >= 1,
            20_000
        )
        .await
    );
    assert!(matches!(
        nodes[0].send_control(ids[4].clone(), ping_frame()).await,
        Err(QuorixError::ServiceUnavailable { .. })
    ));
    assert!(matches!(
        nodes[4].send_control(ids[0].clone(), ping_frame()).await,
        Err(QuorixError::ServiceUnavailable { .. })
    ));
    drop(slow_handle);
    let restarted_handler: Arc<dyn QuicServerHandler> =
        Arc::clone(&handlers[4]) as Arc<dyn QuicServerHandler>;
    hub.restart_node(&ids[4], restarted_handler)
        .expect("restart node");
    assert!(
        nodes[0]
            .send_control(ids[4].clone(), ping_frame())
            .await
            .is_ok()
    );
    assert!(
        nodes[4]
            .send_control(ids[0].clone(), ping_frame())
            .await
            .is_ok()
    );

    // heal_all clears directed partitions.
    hub.partition(&ids[1], &ids[2]);
    assert!(matches!(
        nodes[1].send_control(ids[2].clone(), ping_frame()).await,
        Err(QuorixError::ServiceUnavailable { .. })
    ));
    hub.heal_all();
    assert!(
        nodes[1]
            .send_control(ids[2].clone(), ping_frame())
            .await
            .is_ok()
    );

    assert!(
        yield_until(|| hub.active_stream_count() == 0, 20_000).await,
        "simulated streams did not quiesce"
    );
    flush_tasks().await;
    let trace = hub.trace();
    let digest = hub.digest();
    assert_eq!(trace.digest(), digest);
    (trace, digest)
}

#[tokio::test(flavor = "current_thread")]
async fn five_node_deterministic_replay_is_bit_identical() {
    let started = Instant::now();
    let (trace_a, digest_a) = deterministic_scenario(0xA11C_E5EED).await;
    let (trace_b, digest_b) = deterministic_scenario(0xA11C_E5EED).await;
    assert_eq!(
        trace_a, trace_b,
        "identical seeds must replay bit-identically"
    );
    assert_eq!(
        digest_a, digest_b,
        "identical seeds must produce identical digests"
    );
    let (trace_c, digest_c) = deterministic_scenario(0xBEEF_CAFE).await;
    assert_ne!(digest_a, digest_c, "different seeds must diverge");
    assert_ne!(trace_a, trace_c);

    assert!(!trace_a.is_empty());
    for kind in [
        SimEventKind::Send,
        SimEventKind::Deliver,
        SimEventKind::PartitionBlock,
        SimEventKind::Stall,
        SimEventKind::Drop,
        SimEventKind::Reorder,
        SimEventKind::Duplicate,
        SimEventKind::StreamOpen,
        SimEventKind::StreamCancel,
        SimEventKind::Crash,
        SimEventKind::Restart,
    ] {
        assert!(
            trace_a.events().iter().any(|event| event.kind == kind),
            "trace missing expected event kind {kind:?}"
        );
    }
    assert!(started.elapsed() < Duration::from_millis(2_000));
}

#[tokio::test(flavor = "current_thread")]
async fn asymmetric_partition_and_plane_isolation() {
    let started = Instant::now();
    let hub = SimNetworkHub::new(17);
    let handler_a = Arc::new(SimTestHandler::default());
    let handler_b = Arc::new(SimTestHandler::default());
    let a = hub.register_node(node_id("A"), handler_a);
    let b = hub.register_node(node_id("B"), handler_b);

    hub.partition(a.node_id(), b.node_id());
    assert!(matches!(
        a.send_control(b.node_id().clone(), ping_frame()).await,
        Err(QuorixError::ServiceUnavailable { .. })
    ));
    assert!(
        b.send_control(a.node_id().clone(), ping_frame())
            .await
            .is_ok()
    );
    hub.heal(a.node_id(), b.node_id());
    assert!(
        a.send_control(b.node_id().clone(), ping_frame())
            .await
            .is_ok()
    );

    // Per-link latency override: request + response on a 3ms link advances 6ms.
    let latency_profile = PlaneFaultProfile::new().with_latency(3, 3);
    hub.set_link_fault(a.node_id(), b.node_id(), Plane::Control, latency_profile);
    hub.set_link_fault(b.node_id(), a.node_id(), Plane::Control, latency_profile);
    let before = hub.sim_time_ms();
    assert!(
        a.send_control(b.node_id().clone(), ping_frame())
            .await
            .is_ok()
    );
    assert_eq!(hub.sim_time_ms(), before + 6);
    hub.clear_link_fault(a.node_id(), b.node_id(), Plane::Control);
    hub.clear_link_fault(b.node_id(), a.node_id(), Plane::Control);

    // Plane 2 stalls while Plane 0 remains healthy and fast.
    hub.set_plane_fault(Plane::Bulk, PlaneFaultProfile::new().stalled());
    let before_bulk = hub.sim_time_ms();
    assert!(matches!(
        a.send_bulk_wal(b.node_id().clone(), bulk_batch(0)).await,
        Err(QuorixError::Timeout { .. })
    ));
    let after_bulk = hub.sim_time_ms();
    assert_eq!(after_bulk, before_bulk);
    assert!(
        a.send_control(b.node_id().clone(), ping_frame())
            .await
            .is_ok()
    );
    assert_eq!(hub.sim_time_ms(), after_bulk);
    hub.set_plane_fault(Plane::Bulk, PlaneFaultProfile::new());
    assert!(
        a.send_bulk_wal(b.node_id().clone(), bulk_batch(1))
            .await
            .is_ok()
    );

    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(200),
        "simulation test took {elapsed:?}, expected < 200ms"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn reset_stream_cancellation_isolates_siblings() {
    let started = Instant::now();
    let hub = SimNetworkHub::new(23);
    let coordinator_handler = Arc::new(SimTestHandler::default());
    let data_handler = Arc::new(SimTestHandler::default());
    let coordinator = hub.register_node(node_id("coordinator"), coordinator_handler);
    let data = hub.register_node(node_id("data"), data_handler.clone());

    // 1. Explicit CancellationToken cancellation.
    let cancel = CancellationToken::new();
    let mut slow = coordinator
        .open_search_stream_with_cancel(
            data.node_id().clone(),
            search_req(SLOW_INDEX, 1, 5_000),
            cancel.clone(),
            5_000,
        )
        .await
        .expect("open slow stream");
    assert!(
        yield_until(
            || data_handler.slow_started.load(Ordering::Acquire) >= 1,
            20_000
        )
        .await
    );

    let sibling = coordinator
        .open_search_stream_with_cancel(
            data.node_id().clone(),
            search_req("sibling", 2, 5_000),
            CancellationToken::new(),
            5_000,
        )
        .await
        .expect("open sibling stream");
    assert_eq!(drain_search_stream(sibling).await, (2, 4));

    cancel.cancel();
    assert!(
        yield_until(
            || data_handler.slow_cancelled.load(Ordering::Acquire) >= 1,
            20_000
        )
        .await,
        "remote handler did not observe token cancellation"
    );
    assert!(
        slow.recv().await.is_none(),
        "cancelled stream must end cleanly"
    );

    // 2. Dropping the CancellableSearchStream handle triggers cancellation.
    let handle = coordinator
        .open_search_stream_with_cancel(
            data.node_id().clone(),
            search_req(SLOW_INDEX, 3, 5_000),
            CancellationToken::new(),
            5_000,
        )
        .await
        .expect("open slow stream for drop");
    assert!(
        yield_until(
            || data_handler.slow_started.load(Ordering::Acquire) >= 2,
            20_000
        )
        .await
    );
    drop(handle);
    assert!(
        yield_until(
            || data_handler.slow_cancelled.load(Ordering::Acquire) >= 2,
            20_000
        )
        .await,
        "remote handler did not observe handle-drop cancellation"
    );

    // 3. Dropping the raw receiver after `into_receiver` also cancels.
    let raw_handle = coordinator
        .open_search_stream_with_cancel(
            data.node_id().clone(),
            search_req(SLOW_INDEX, 4, 5_000),
            CancellationToken::new(),
            5_000,
        )
        .await
        .expect("open slow stream for raw receiver drop");
    assert!(
        yield_until(
            || data_handler.slow_started.load(Ordering::Acquire) >= 3,
            20_000
        )
        .await
    );
    let receiver = raw_handle.into_receiver();
    drop(receiver);
    assert!(
        yield_until(
            || data_handler.slow_cancelled.load(Ordering::Acquire) >= 3,
            20_000
        )
        .await,
        "remote handler did not observe raw receiver drop cancellation"
    );

    // 4. Deterministic SimClock timeout emits QUIC_ERR_TIMEOUT.
    let mut timed = coordinator
        .open_search_stream_with_cancel(
            data.node_id().clone(),
            search_req(SLOW_INDEX, 5, 50),
            CancellationToken::new(),
            50,
        )
        .await
        .expect("open timed stream");
    assert!(
        yield_until(
            || data_handler.slow_started.load(Ordering::Acquire) >= 4,
            20_000
        )
        .await
    );
    hub.advance_time_ms(60);
    assert!(
        yield_until(
            || data_handler.slow_cancelled.load(Ordering::Acquire) >= 4,
            20_000
        )
        .await,
        "remote handler did not observe SimClock timeout cancellation"
    );
    assert!(timed.recv().await.is_none());

    // Another sibling after all cancellations still completes normally.
    let final_sibling = coordinator
        .open_search_stream_with_cancel(
            data.node_id().clone(),
            search_req("final-sibling", 6, 5_000),
            CancellationToken::new(),
            5_000,
        )
        .await
        .expect("open final sibling");
    assert_eq!(drain_search_stream(final_sibling).await, (2, 4));

    let trace = hub.trace();
    assert!(trace.events().iter().any(|event| {
        event.kind == SimEventKind::StreamCancel
            && event.detail_code == quorix_transport::SIM_QUIC_ERR_CANCELLED_CODE
    }));
    assert!(trace.events().iter().any(|event| {
        event.kind == SimEventKind::StreamTimeout
            && event.detail_code == quorix_transport::SIM_QUIC_ERR_TIMEOUT_CODE
    }));

    assert!(yield_until(|| hub.active_stream_count() == 0, 20_000).await);
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(200),
        "cancellation test took {elapsed:?}, expected < 200ms"
    );
}

fn stable_string_digest(lines: &[String]) -> u64 {
    let mut hasher = 0xcbf2_9ce4_8422_2325u64;
    for line in lines {
        for byte in line.as_bytes() {
            hasher ^= u64::from(*byte);
            hasher = hasher.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hasher ^= 0xFF;
        hasher = hasher.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hasher
}

fn run_turmoil_five_node(seed: u64) -> u64 {
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut builder = turmoil::Builder::new();
    builder
        .rng_seed(seed)
        .simulation_duration(Duration::from_millis(200))
        .tick_duration(Duration::from_millis(1))
        .min_message_latency(Duration::from_millis(1))
        .max_message_latency(Duration::from_millis(4))
        .fail_rate(0.05);
    let mut sim = builder.build();

    for node_index in 1..=5usize {
        let log = Arc::clone(&log);
        sim.host(format!("node-{node_index}"), move || {
            let log = Arc::clone(&log);
            async move {
                let heartbeat_socket =
                    turmoil::net::UdpSocket::bind(("0.0.0.0", 9100u16)).await?;
                let rpc_bind: SocketAddr = "0.0.0.0:9200".parse().expect("valid rpc bind");
                let responder_log = Arc::clone(&log);
                tokio::task::spawn_local(async move {
                    let result = run_turmoil_frame_responder(rpc_bind, move |frame, _from| {
                        let mut response = TransportFrame::new(
                            RpcOpcode::Pong,
                            frame.payload.clone(),
                        )
                        .with_security_epoch(frame.header.security_epoch);
                        response.header.set_flag(FLAG_IS_RESPONSE);
                        responder_log
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .push(format!(
                                "respond node-{node_index} t={} op={:?}",
                                turmoil::elapsed().as_nanos(),
                                frame.header.opcode
                            ));
                        Ok(response)
                    })
                    .await;
                    assert!(result.is_err(), "turmoil responder should not exit: {result:?}");
                });

                let mut recv_buf = vec![0u8; TURMOIL_MAX_UDP_FRAME_BYTES.min(4096)];
                let mut seq = 0u64;
                let mut ticker = tokio::time::interval(Duration::from_millis(1));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    tokio::select! {
                        biased;
                        receive = heartbeat_socket.recv_from(&mut recv_buf) => {
                            let (len, from) = receive?;
                            let frame = decode_frame(&recv_buf[..len])
                                .expect("valid framed turmoil datagram");
                            let body = String::from_utf8_lossy(&frame.payload);
                            log.lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())
                                .push(format!(
                                    "recv node-{node_index} t={} from={from} op={:?} epoch={} body={body}",
                                    turmoil::elapsed().as_nanos(),
                                    frame.header.opcode,
                                    frame.header.security_epoch
                                ));
                        }
                        _ = ticker.tick() => {
                            seq += 1;
                            for peer_index in 1..=5usize {
                                if peer_index == node_index {
                                    continue;
                                }
                                let frame = TransportFrame::new(
                                    RpcOpcode::Ping,
                                    format!("n{node_index}:{seq}").into_bytes(),
                                )
                                .with_security_epoch(seq);
                                let encoded = encode_frame(&frame)?;
                                let peer = SocketAddr::new(
                                    turmoil::lookup(format!("node-{peer_index}")),
                                    9100,
                                );
                                if heartbeat_socket.send_to(&encoded, peer).await.is_ok() {
                                    log.lock()
                                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                                        .push(format!(
                                            "send node-{node_index}->node-{peer_index} t={} seq={seq}",
                                            turmoil::elapsed().as_nanos()
                                        ));
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    let client_log = Arc::clone(&log);
    sim.client("client", async move {
        let local: SocketAddr = "0.0.0.0:0".parse().expect("ephemeral bind");
        let peer_one = SocketAddr::new(turmoil::lookup("node-1"), 9200);
        let probe =
            TransportFrame::new(RpcOpcode::Ping, b"client-probe".to_vec()).with_security_epoch(42);
        let mut response = None;
        for _ in 0..8 {
            match tokio::time::timeout(
                Duration::from_millis(12),
                run_turmoil_frame_exchange(local, peer_one, &probe),
            )
            .await
            {
                Ok(Ok(frame)) => {
                    response = Some(frame);
                    break;
                }
                Ok(Err(err)) => {
                    client_log
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(format!("client retry1 err={err}"));
                }
                Err(_) => {
                    client_log
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push("client retry1 timeout".to_owned());
                }
            }
        }
        let response = response.expect("first turmoil exchange did not complete");
        assert_eq!(response.header.opcode, RpcOpcode::Pong);
        assert_eq!(response.header.security_epoch, 42);
        client_log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(format!(
                "client rx op={:?} epoch={}",
                response.header.opcode, response.header.security_epoch
            ));

        tokio::time::sleep(Duration::from_millis(12)).await;
        let peer_two = SocketAddr::new(turmoil::lookup("node-2"), 9200);
        let probe_two = TransportFrame::new(RpcOpcode::Control, b"client-probe-2".to_vec())
            .with_security_epoch(43);
        let mut response_two = None;
        for _ in 0..8 {
            match tokio::time::timeout(
                Duration::from_millis(12),
                run_turmoil_frame_exchange(local, peer_two, &probe_two),
            )
            .await
            {
                Ok(Ok(frame)) => {
                    response_two = Some(frame);
                    break;
                }
                Ok(Err(err)) => {
                    client_log
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(format!("client retry2 err={err}"));
                }
                Err(_) => {
                    client_log
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push("client retry2 timeout".to_owned());
                }
            }
        }
        let response_two = response_two.expect("second turmoil exchange did not complete");
        assert_eq!(response_two.header.opcode, RpcOpcode::Pong);
        assert_eq!(response_two.header.security_epoch, 43);
        client_log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(format!(
                "client rx2 op={:?} epoch={}",
                response_two.header.opcode, response_two.header.security_epoch
            ));
        Ok(())
    });

    let mut partitioned = false;
    let mut healed = false;
    loop {
        if !partitioned && sim.elapsed() >= Duration::from_millis(2) {
            sim.partition_oneway("node-1", "node-2");
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push("EVENT partition node-1->node-2".to_owned());
            partitioned = true;
        }
        if !healed && sim.elapsed() >= Duration::from_millis(8) {
            sim.repair_oneway("node-1", "node-2");
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push("EVENT heal node-1->node-2".to_owned());
            healed = true;
        }
        if sim.step().expect("turmoil simulation step") {
            break;
        }
    }

    let lines = log
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    assert!(
        lines
            .iter()
            .any(|line| line.contains("send node-1->node-2"))
    );
    assert!(lines.iter().any(|line| line.contains("recv node-2")));
    assert!(
        lines
            .iter()
            .any(|line| line == "EVENT partition node-1->node-2")
    );
    assert!(lines.iter().any(|line| line == "EVENT heal node-1->node-2"));
    stable_string_digest(&lines)
}

#[tokio::test(flavor = "current_thread")]
async fn turmoil_five_node_framed_mesh_is_deterministic() {
    let started = Instant::now();
    let digest_a = tokio::task::spawn_blocking(|| run_turmoil_five_node(777))
        .await
        .expect("turmoil run A join");
    let digest_b = tokio::task::spawn_blocking(|| run_turmoil_five_node(777))
        .await
        .expect("turmoil run B join");
    let digest_c = tokio::task::spawn_blocking(|| run_turmoil_five_node(888))
        .await
        .expect("turmoil run C join");
    assert_eq!(digest_a, digest_b, "identical turmoil seeds must match");
    assert_ne!(digest_a, digest_c, "different turmoil seeds must diverge");
    assert!(
        started.elapsed() < Duration::from_millis(2_000),
        "turmoil test took {:?}",
        started.elapsed()
    );
}
