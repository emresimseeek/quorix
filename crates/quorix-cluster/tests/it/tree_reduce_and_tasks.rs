#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use quorix_cluster::{
    AdaptiveReplicaSelector, ArsConfig, AsyncSearchState, CollectionStatistics,
    DEFAULT_PERCENTILE_SCALE, DistributedAsyncSearchManager, DistributedPitManager,
    DistributedScrollManager, DistributedSearchRequest, DistributedTaskCoordinator, FetchedDoc,
    HopContext, PartialAggResult, PartialAggSpec, PercentileSketch, PitPinBackend,
    ScatterGatherCoordinator, ShardDocHit, ShardFetchRequest, ShardFetchResponse, ShardPinHandle,
    ShardQueryRequest, ShardQueryResponse, ShardSearchExecutor, TaskListFilter, TreeReduceConfig,
    TreeReduceCoordinator,
};
use quorix_common::{
    BoxFuture, CancellationToken, ClusterState, CoarseMap, IndexMapping, IndexMetadata,
    IndexSettings, IndexUuid, NodeId, PrimaryTerm, Principal, QuorixError, QuorixResult,
    SecurityContext, ShardId, ShardRouting, ShardState, SimClock, SimRng, Tenant,
};
use quorix_transport::wire::W3cTraceContext;
use quorix_transport::{
    BulkWalBatch, FLAG_IS_RESPONSE, QuicServerHandler, RpcOpcode, SearchHitBlock,
    SegmentChunkBlock, SegmentFetchRequest, SimNetworkHub, SimQuorixNetwork, TransportFrame,
    TransportSearchRequest,
};

fn build_cluster_state(
    index_name: &str,
    num_shards: u32,
    node_count: usize,
) -> (ClusterState, Vec<NodeId>) {
    let cluster_uuid = IndexUuid::from_bytes([10u8; 16]);
    let index_uuid = IndexUuid::from_bytes([20u8; 16]);
    let settings = IndexSettings::new(num_shards, 0);

    let nodes: Vec<NodeId> = (0..node_count)
        .map(|i| NodeId::new(format!("node-{i}")).expect("valid node id"))
        .collect();
    let mut shards = Vec::with_capacity(num_shards as usize);
    for s in 0..num_shards {
        let node_idx = (s as usize) % nodes.len();
        shards.push(ShardRouting {
            index_uuid,
            shard_id: ShardId::new(s),
            primary: true,
            node_id: Some(nodes[node_idx].clone()),
            state: ShardState::Started,
            primary_term: PrimaryTerm::new(1),
        });
    }

    let meta = Arc::new(IndexMetadata {
        uuid: index_uuid,
        name: index_name.to_owned(),
        settings,
        mapping: IndexMapping::new(),
        shards: Arc::from(shards),
        allocation: Default::default(),
        shard_allocations: Vec::new(),
    });

    let mut indices = CoarseMap::new();
    indices.insert(index_uuid, meta);
    let mut indices_by_name = CoarseMap::new();
    indices_by_name.insert(index_name.to_owned(), index_uuid);

    let mut state = ClusterState::empty(cluster_uuid, "quorix-tree-reduce-test");
    state.indices = Arc::new(indices);
    state.indices_by_name = Arc::new(indices_by_name);
    (state, nodes)
}

#[derive(Clone)]
struct SyntheticDoc {
    id: String,
    category: String,
    ts_ms: i64,
    latency: f64,
    score: f32,
    source: Vec<u8>,
}

struct SyntheticShardExecutor {
    shards: BTreeMap<ShardId, Vec<SyntheticDoc>>,
}

impl SyntheticShardExecutor {
    fn build(num_shards: u32, docs_per_shard: usize) -> Self {
        let mut shards = BTreeMap::new();
        for s in 0..num_shards {
            let mut docs = Vec::with_capacity(docs_per_shard);
            for d in 0..docs_per_shard {
                let category = format!("cat-{:02}", (s as usize * 7 + d * 3) % 24);
                let ts_ms = 1_700_000_000_000i64 + (((s as i64) * 5 + d as i64) % 12) * 3_600_000;
                let latency = ((s as usize * 13 + d * 17) % 1000) as f64 / 4.0;
                let score = ((s * 31 + d as u32 * 97) % 10_000) as f32 / 100.0;
                docs.push(SyntheticDoc {
                    id: format!("s{s}-d{d}"),
                    category,
                    ts_ms,
                    latency,
                    score,
                    source: format!("{{\"s\":{s},\"d\":{d}}}").into_bytes(),
                });
            }
            shards.insert(ShardId::new(s), docs);
        }
        Self { shards }
    }
}

impl ShardSearchExecutor for SyntheticShardExecutor {
    fn collect_dfs_stats<'a>(
        &'a self,
        _node_id: &'a NodeId,
        _index: &'a str,
        shard_id: ShardId,
        _query_terms: &'a [(String, String)],
        _remaining_timeout_ms: u64,
        _security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<CollectionStatistics>> {
        let count = self.shards.get(&shard_id).map_or(0, Vec::len) as u64;
        Box::pin(async move {
            Ok(CollectionStatistics {
                doc_count: count,
                field_sum_total_term_freq: BTreeMap::new(),
                term_doc_freqs: BTreeMap::new(),
            })
        })
    }

    fn execute_query_phase<'a>(
        &'a self,
        _node_id: &'a NodeId,
        request: &'a ShardQueryRequest,
        _security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardQueryResponse>> {
        let docs = self
            .shards
            .get(&request.shard_id)
            .cloned()
            .unwrap_or_default();
        let req = request.clone();
        Box::pin(async move {
            let mut hits: Vec<ShardDocHit> = docs
                .iter()
                .enumerate()
                .map(|(doc_id, d)| ShardDocHit {
                    shard_id: req.shard_id,
                    doc_id: doc_id as u32,
                    score: d.score,
                })
                .collect();
            hits.sort_by(quorix_cluster::compare_shard_hits);
            let total_hits = hits.len() as u64;
            hits.truncate(req.from_plus_size);

            let mut aggregations = BTreeMap::new();
            for (name, spec) in &req.aggregations {
                let res = match spec {
                    PartialAggSpec::Terms { .. } => {
                        let mut buckets = BTreeMap::new();
                        for d in &docs {
                            *buckets.entry(d.category.clone()).or_insert(0) += 1;
                        }
                        PartialAggResult::Terms { buckets }
                    }
                    PartialAggSpec::DateHistogram {
                        fixed_interval_ms, ..
                    } => {
                        let mut buckets = BTreeMap::new();
                        for d in &docs {
                            let key = d.ts_ms.div_euclid(*fixed_interval_ms) * *fixed_interval_ms;
                            *buckets.entry(key).or_insert(0) += 1;
                        }
                        PartialAggResult::DateHistogram { buckets }
                    }
                    PartialAggSpec::Percentiles { scale, .. } => PartialAggResult::Percentiles {
                        sketch: PercentileSketch::from_values(
                            docs.iter().map(|d| d.latency),
                            *scale,
                        ),
                    },
                    _ => PartialAggResult::ValueCount(docs.len() as u64),
                };
                aggregations.insert(name.clone(), res);
            }

            Ok(ShardQueryResponse {
                shard_id: req.shard_id,
                total_hits,
                hits,
                aggregations,
                queue_depth: 0.0,
            })
        })
    }

    fn execute_fetch_phase<'a>(
        &'a self,
        _node_id: &'a NodeId,
        request: &'a ShardFetchRequest,
        _security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardFetchResponse>> {
        let docs = self
            .shards
            .get(&request.shard_id)
            .cloned()
            .unwrap_or_default();
        let req = request.clone();
        Box::pin(async move {
            let mut out = Vec::with_capacity(req.doc_ids.len());
            for doc_id in req.doc_ids {
                let d = &docs[doc_id as usize];
                out.push(FetchedDoc {
                    shard_id: req.shard_id,
                    doc_id,
                    id: d.id.clone(),
                    source: d.source.clone(),
                });
            }
            Ok(ShardFetchResponse {
                shard_id: req.shard_id,
                docs: out,
                queue_depth: 0.0,
            })
        })
    }
}

#[tokio::test(start_paused = true)]
async fn tree_reduce_200_shards_matches_flat_bit_exact_with_5x_less_coordinator_ram() {
    const NUM_SHARDS: u32 = 200;
    const NODE_COUNT: usize = 10;
    const DOCS_PER_SHARD: usize = 40;

    let (state, nodes) = build_cluster_state("logs-200", NUM_SHARDS, NODE_COUNT);
    let clock = Arc::new(SimClock::new(1_700_000_000_000_000_000));
    let ars = Arc::new(AdaptiveReplicaSelector::new(
        clock.clone(),
        ArsConfig::default(),
    ));
    let executor = Arc::new(SyntheticShardExecutor::build(NUM_SHARDS, DOCS_PER_SHARD));

    let mut request = DistributedSearchRequest::new("logs-200");
    request.from = 5;
    request.size = 15;
    request.aggregations.insert(
        "by_cat".to_owned(),
        PartialAggSpec::Terms {
            field: "category".to_owned(),
            size: 10,
        },
    );
    request.aggregations.insert(
        "by_hour".to_owned(),
        PartialAggSpec::DateHistogram {
            field: "ts".to_owned(),
            fixed_interval_ms: 3_600_000,
        },
    );
    request.aggregations.insert(
        "lat_pcts".to_owned(),
        PartialAggSpec::Percentiles {
            field: "latency".to_owned(),
            percents: vec![50.0, 95.0, 99.0],
            scale: DEFAULT_PERCENTILE_SCALE,
        },
    );

    let security = SecurityContext::new(
        Principal::new("alice"),
        Tenant::Custom("acme".to_owned()),
        42,
    );
    let trace = W3cTraceContext::new([0x11; 16], [0x22; 8], 0x01);
    let hop_ctx = HopContext::root(5_000, &security, trace);

    // Baseline: flat ScatterGatherCoordinator.
    let flat_coord = ScatterGatherCoordinator::new(ars.clone(), clock, executor.clone());
    let mut rng_flat = SimRng::from_seed(7);
    let flat_resp = flat_coord
        .execute(&state, &request, &security, &mut rng_flat)
        .await
        .expect("flat execute");

    // 2-Level Tree-Reduce coordinator (threshold = 100 -> active for 200 shards).
    let tree_coord =
        TreeReduceCoordinator::new(nodes[0].clone(), TreeReduceConfig::default(), ars, executor);
    let mut rng_tree = SimRng::from_seed(7);
    let tree_out = tree_coord
        .execute(&state, &request, &security, &hop_ctx, &mut rng_tree)
        .await
        .expect("tree execute");

    assert!(tree_out.telemetry.used_tree_reduce);
    assert_eq!(tree_out.telemetry.target_shards, NUM_SHARDS as usize);
    assert_eq!(tree_out.telemetry.intermediate_nodes, NODE_COUNT);

    // Bit-exact identical Top-K hits, total_hits, and merged aggregations.
    assert_eq!(tree_out.response.total_hits, flat_resp.total_hits);
    assert_eq!(tree_out.response.hits, flat_resp.hits);
    assert_eq!(tree_out.response.aggregations, flat_resp.aggregations);

    let tree_pcts =
        tree_out.response.aggregations["lat_pcts"].percentile_values(&[50.0, 95.0, 99.0]);
    let flat_pcts = flat_resp.aggregations["lat_pcts"].percentile_values(&[50.0, 95.0, 99.0]);
    assert_eq!(tree_pcts, flat_pcts);

    // Assert >= 5x coordinator peak RAM reduction.
    let peak = tree_out.telemetry.coordinator_peak_buffered_bytes;
    let flat_peak = tree_out.telemetry.flat_equivalent_peak_bytes;
    assert!(
        peak * 5 <= flat_peak,
        "expected >= 5x RAM reduction: coordinator_peak={peak}, flat_equivalent_peak={flat_peak}"
    );
    let ratio = (flat_peak as f64) / (peak as f64);
    eprintln!(
        "200-shard Tree-Reduce peak RAM reduction: {ratio:.2}x (coordinator={peak}B, flat={flat_peak}B)"
    );
}

#[tokio::test(start_paused = true)]
async fn hop_context_propagates_timeout_epoch_and_w3c_trace_and_rejects_expired() {
    let (state, nodes) = build_cluster_state("logs-100", 100, 5);
    let clock = Arc::new(SimClock::new(1_700_000_000_000_000_000));
    let ars = Arc::new(AdaptiveReplicaSelector::new(clock, ArsConfig::default()));
    let executor = Arc::new(SyntheticShardExecutor::build(100, 4));
    let coord =
        TreeReduceCoordinator::new(nodes[0].clone(), TreeReduceConfig::default(), ars, executor);

    let mut request = DistributedSearchRequest::new("logs-100");
    request.size = 5;
    let security = SecurityContext::new(
        Principal::new("bob"),
        Tenant::Custom("tenant-b".to_owned()),
        99,
    );
    let root_trace = W3cTraceContext::new([0xAA; 16], [0xBB; 8], 0x01);
    let hop_ctx = HopContext::root(5_000, &security, root_trace);
    let mut rng = SimRng::from_seed(11);

    let out = coord
        .execute(&state, &request, &security, &hop_ctx, &mut rng)
        .await
        .expect("tree execute");

    let trace = &out.telemetry.hops_trace;
    assert!(!trace.is_empty());
    let root_hop = &trace[0];
    assert_eq!(root_hop.hop_level, 0);
    assert_eq!(root_hop.trace_id, [0xAA; 16]);
    assert_eq!(root_hop.span_id, [0xBB; 8]);
    assert_eq!(root_hop.security_epoch, 99);

    let mut node_spans = BTreeSet::new();
    let mut saw_shard_hop = false;
    for hop in &trace[1..] {
        assert_eq!(hop.trace_id, [0xAA; 16]);
        assert_eq!(hop.security_epoch, 99);
        assert!(hop.remaining_timeout_ms <= root_hop.remaining_timeout_ms);
        if hop.hop_level == 1 {
            assert_eq!(hop.parent_span_id, [0xBB; 8]);
            node_spans.insert(hop.span_id);
        } else if hop.hop_level == 2 {
            assert!(node_spans.contains(&hop.parent_span_id));
            saw_shard_hop = true;
        }
    }
    assert_eq!(node_spans.len(), 5);
    assert!(saw_shard_hop);

    // Expired remaining_timeout_ms (0 ms) fails fast with QuorixError::Timeout.
    let expired_ctx = HopContext::root(0, &security, root_trace);
    let err = coord
        .execute(&state, &request, &security, &expired_ctx, &mut rng)
        .await
        .expect_err("expired deadline must fail");
    assert!(matches!(err, QuorixError::Timeout { .. }), "got {err:?}");
}

struct SlowCancelHandler {
    started: AtomicUsize,
    cancelled: AtomicUsize,
}

impl SlowCancelHandler {
    fn new() -> Self {
        Self {
            started: AtomicUsize::new(0),
            cancelled: AtomicUsize::new(0),
        }
    }
}

impl QuicServerHandler for SlowCancelHandler {
    fn handle_control(
        &self,
        _peer: SocketAddr,
        mut frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            frame.header.set_flag(FLAG_IS_RESPONSE);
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
            let mut frame = TransportFrame::new(RpcOpcode::BulkWal, Vec::new());
            frame.header.set_flag(FLAG_IS_RESPONSE);
            Ok(frame)
        })
    }

    fn handle_search_stream(
        &self,
        _peer: SocketAddr,
        _req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    fn handle_search_stream_cancellable(
        &self,
        _peer: SocketAddr,
        _req: TransportSearchRequest,
        cancel: CancellationToken,
        _remaining_timeout_ms: u32,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(async move {
            self.started.fetch_add(1, Ordering::AcqRel);
            loop {
                if cancel.is_cancelled() {
                    self.cancelled.fetch_add(1, Ordering::AcqRel);
                    return Err(QuorixError::TaskCancelled {
                        reason: "cancelled via RESET_STREAM/STOP_SENDING".to_owned(),
                    });
                }
                tokio::task::yield_now().await;
            }
        })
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

async fn yield_until(cond: impl Fn() -> bool, max_yields: usize) -> bool {
    for _ in 0..max_yields {
        if cond() {
            return true;
        }
        tokio::task::yield_now().await;
    }
    cond()
}

#[tokio::test(start_paused = true)]
async fn distributed_tasks_list_and_cancel_resets_all_3_remote_plane1_streams() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000_000_000));
    let hub = SimNetworkHub::new(42);
    let coord_id = NodeId::new("coord-0").expect("node id");
    let coord_handler = Arc::new(SlowCancelHandler::new());
    let coord_net: SimQuorixNetwork = hub.register_node(coord_id.clone(), coord_handler);

    let mut data_nodes = Vec::new();
    let mut data_handlers = Vec::new();
    for i in 1..=3 {
        let nid = NodeId::new(format!("data-{i}")).expect("node id");
        let handler = Arc::new(SlowCancelHandler::new());
        let _net = hub.register_node(nid.clone(), handler.clone());
        data_nodes.push(nid);
        data_handlers.push(handler);
    }

    let security =
        SecurityContext::new(Principal::new("ops"), Tenant::Custom("acme".to_owned()), 7);
    let task_coord = DistributedTaskCoordinator::new(clock);
    let (parent_id, parent_cancel) = task_coord.register_parent_task(
        coord_id.clone(),
        "indices:data/read/search",
        "search logs",
        &security,
    );

    let mut active_streams = Vec::new();
    for (idx, nid) in data_nodes.iter().enumerate() {
        let stream_cancel = CancellationToken::new();
        let shard_id = ShardId::new(idx as u32);
        let req = TransportSearchRequest {
            index: "logs".to_owned(),
            shard_id: shard_id.as_u32(),
            query_bytes: b"{\"match_all\":{}}".to_vec(),
            from: 0,
            size: 10,
            remaining_timeout_ms: 5_000,
            security_epoch: security.security_epoch,
            trace: None,
        };
        let stream = coord_net
            .open_search_stream_with_cancel(nid.clone(), req, stream_cancel.clone(), 5_000)
            .await
            .expect("open plane 1 stream");
        task_coord.register_child_task(
            parent_id.clone(),
            nid.clone(),
            shard_id,
            "indices:data/read/search[phase/query]",
            format!("shard {idx}"),
            stream_cancel,
            &security,
        );
        active_streams.push(stream);
    }

    // Wait until all 3 remote shard handlers are running.
    for handler in &data_handlers {
        assert!(
            yield_until(|| handler.started.load(Ordering::Acquire) == 1, 20_000).await,
            "remote handler did not start"
        );
    }

    // list_tasks sees parent + 3 children.
    let all_tasks = task_coord.list_tasks(&TaskListFilter::default(), &security);
    assert_eq!(all_tasks.len(), 4);

    let children = task_coord.list_tasks(
        &TaskListFilter {
            parent_task_id: Some(parent_id.clone()),
            ..TaskListFilter::default()
        },
        &security,
    );
    assert_eq!(children.len(), 3);

    // Filter by single node.
    let single_node = task_coord.list_tasks(
        &TaskListFilter {
            nodes: vec![data_nodes[1].clone()],
            ..TaskListFilter::default()
        },
        &security,
    );
    assert_eq!(single_node.len(), 1);
    assert_eq!(single_node[0].task_id.node_id, data_nodes[1]);

    // Cancel parent task -> cancels parent + all 3 remote Plane 1 streams!
    let report = task_coord
        .cancel_task(&parent_id, &security)
        .expect("cancel task");
    assert!(parent_cancel.is_cancelled());
    assert_eq!(report.cancelled_tasks.len(), 4);
    assert_eq!(report.remote_streams_reset, 3);
    assert_eq!(report.nodes_notified.len(), 4);

    for handler in &data_handlers {
        assert!(
            yield_until(|| handler.cancelled.load(Ordering::Acquire) == 1, 20_000).await,
            "remote shard task did not observe cancellation"
        );
    }
    drop(active_streams);
}

struct MockPitBackend {
    active_pins: Mutex<BTreeSet<(String, NodeId, ShardId)>>,
}

impl MockPitBackend {
    fn new() -> Self {
        Self {
            active_pins: Mutex::new(BTreeSet::new()),
        }
    }

    fn count(&self) -> usize {
        self.active_pins.lock().expect("pins lock").len()
    }
}

impl PitPinBackend for MockPitBackend {
    fn pin_shard<'a>(
        &'a self,
        pit_id: &'a str,
        node_id: &'a NodeId,
        index: &'a str,
        shard_id: ShardId,
        _security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardPinHandle>> {
        self.active_pins.lock().expect("pins lock").insert((
            pit_id.to_owned(),
            node_id.clone(),
            shard_id,
        ));
        let handle = ShardPinHandle {
            node_id: node_id.clone(),
            index: index.to_owned(),
            shard_id,
            reader_generation: 100 + u64::from(shard_id.as_u32()),
        };
        Box::pin(async move { Ok(handle) })
    }

    fn release_pin<'a>(
        &'a self,
        pit_id: &'a str,
        handle: &'a ShardPinHandle,
        _security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<()>> {
        self.active_pins.lock().expect("pins lock").remove(&(
            pit_id.to_owned(),
            handle.node_id.clone(),
            handle.shard_id,
        ));
        Box::pin(async move { Ok(()) })
    }
}

#[tokio::test]
async fn distributed_pit_scroll_and_async_search_lifecycle() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000_000_000));
    let coord_id = NodeId::new("coord-0").expect("node id");
    let n1 = NodeId::new("data-1").expect("node id");
    let n2 = NodeId::new("data-2").expect("node id");
    let n3 = NodeId::new("data-3").expect("node id");

    let security = SecurityContext::new(
        Principal::new("alice"),
        Tenant::Custom("acme".to_owned()),
        3,
    );
    let other_tenant = SecurityContext::new(
        Principal::new("mallory"),
        Tenant::Custom("evil".to_owned()),
        3,
    );

    // 1. Distributed PIT lifecycle.
    let backend = Arc::new(MockPitBackend::new());
    let pit_mgr = DistributedPitManager::new(coord_id.clone(), clock.clone(), backend.clone());
    let targets = vec![
        (n1.clone(), "orders".to_owned(), ShardId::new(0)),
        (n2.clone(), "orders".to_owned(), ShardId::new(1)),
        (n3.clone(), "orders".to_owned(), ShardId::new(2)),
    ];
    let pit = pit_mgr
        .create_pit(&targets, 10_000, &security)
        .await
        .expect("create pit");
    assert_eq!(pit.pins.len(), 3);
    assert_eq!(backend.count(), 3);

    // Tenant isolation check.
    assert!(matches!(
        pit_mgr.get_pit(&pit.pit_id, &other_tenant),
        Err(QuorixError::Forbidden { .. })
    ));

    // Extend & delete PIT.
    let extended = pit_mgr
        .extend_pit(&pit.pit_id, 60_000, &security)
        .expect("extend pit");
    assert!(extended.expires_at_nanos > pit.expires_at_nanos);

    let released = pit_mgr
        .delete_pit(&pit.pit_id, &security)
        .await
        .expect("delete pit");
    assert_eq!(released, 3);
    assert_eq!(backend.count(), 0);

    // Expiry reap.
    let expiring = pit_mgr
        .create_pit(&targets, 1_000, &security)
        .await
        .expect("create expiring pit");
    assert_eq!(backend.count(), 3);
    clock.advance_ms(1_500);
    let reaped = pit_mgr.reap_expired(&security).await.expect("reap pits");
    assert_eq!(reaped, 1);
    assert_eq!(backend.count(), 0);
    assert!(pit_mgr.get_pit(&expiring.pit_id, &security).is_err());

    // 2. Distributed Scroll lifecycle.
    let scroll_mgr = DistributedScrollManager::new(coord_id.clone(), clock.clone());
    let scroll = scroll_mgr
        .create_scroll(
            "orders",
            None,
            &[(n1.clone(), ShardId::new(0)), (n2.clone(), ShardId::new(1))],
            5_000,
            &security,
        )
        .expect("create scroll");
    assert_eq!(scroll.shard_cursors.len(), 2);
    let advanced = scroll_mgr
        .advance_scroll(
            &scroll.scroll_id,
            &[(ShardId::new(0), 250, false), (ShardId::new(1), 500, true)],
            5_000,
            &security,
        )
        .expect("advance scroll");
    assert_eq!(advanced.shard_cursors[0].cursor_offset, 250);
    assert!(advanced.shard_cursors[1].exhausted);
    assert!(
        scroll_mgr
            .clear_scroll(&scroll.scroll_id, &security)
            .expect("clear")
    );

    // 3. Distributed AsyncSearch lifecycle.
    let async_mgr = DistributedAsyncSearchManager::new(coord_id, clock.clone());
    let job = async_mgr
        .submit(3, 5_000, &security)
        .expect("submit async search");
    assert_eq!(job.state, AsyncSearchState::Running);

    let partial = async_mgr
        .update_partial(&job.id, 1, 0, b"{\"partial\":true}".to_vec(), &security)
        .expect("partial");
    assert_eq!(partial.state, AsyncSearchState::Partial);
    assert_eq!(partial.shards_successful, 1);

    let done = async_mgr
        .complete(&job.id, 3, 0, b"{\"hits\":42}".to_vec(), &security)
        .expect("complete");
    assert_eq!(done.state, AsyncSearchState::Succeeded);
    assert_eq!(
        async_mgr
            .get_status(&job.id, &security)
            .expect("poll")
            .payload_bytes,
        b"{\"hits\":42}"
    );
    assert!(async_mgr.delete(&job.id, &security).expect("delete"));

    let _exp_job = async_mgr.submit(2, 500, &security).expect("expiring job");
    clock.advance_ms(600);
    assert_eq!(async_mgr.reap_expired(), 1);
}
