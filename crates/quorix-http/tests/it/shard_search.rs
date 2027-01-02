//! Multi-unit shard search tests: single-unit vs 5-unit parity, hand-computed per-unit BM25
//! scores and DFS, routing/preference without double emulation, PIT + `search_after` stability
//! during concurrent writes, a node holding only unit 2 of a 3-unit index, and per-unit WAL
//! failure isolation in `flush_wal_batch`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    ApplyOutcome, BoxFuture, BreakerLimits, CircuitBreakerRegistry, ClusterNode, ClusterState,
    ClusterStateDelta, IndexAllocation, IndexSettings, IndexUuid, LocalWalMetadataStore,
    MetadataStore, NodeId, QuorixError, QuorixResult, SegmentUlid, ShardKey, ShardMath,
    ThreadPoolRegistry,
};
use quorix_http::cluster_service::{
    GENERATED_ID_HEADER, GENERATED_IDS_HEADER, NODE_CALL_HEADER, PIPELINE_DONE_HEADER,
    StandaloneCluster,
};
use quorix_http::engine::{
    DEFAULT_INDEXING_BUFFER_BYTES, EngineMetadataStore, NodePersistence, ShardWalBatch,
    SyncMetadataStore, WalBatchEntry, WalOp, WriteOptions,
};
use quorix_http::replication::{OpBatch, ReplicationHook, ShardAck, WritePermit};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

struct Node {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    _handle: ServerHandle,
}

async fn read_body(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

async fn start_node_with_engine_and_secret(
    engine: Arc<SingleNodeEngine>,
    secret: Option<&str>,
) -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let limit = 64 * 1024 * 1024;
    let breakers = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    );
    let mut server = QuorixHttpServer::bind(config, breakers)
        .await
        .expect("bind");
    if let Some(secret) = secret {
        server = server.with_node_identity_secret(secret);
    }
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    Node {
        addr,
        engine,
        _handle: handle,
    }
}

async fn start_node_with_engine(engine: Arc<SingleNodeEngine>) -> Node {
    start_node_with_engine_and_secret(engine, None).await
}

async fn start_node() -> Node {
    let engine = quorix_http::new_engine().expect("engine");
    start_node_with_engine(engine).await
}

impl Node {
    async fn send(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
        self.send_with_headers(method, path, body, &[]).await
    }

    async fn send_with_headers(
        &self,
        method: &str,
        path: &str,
        body: &str,
        headers: &[(&str, &str)],
    ) -> (StatusCode, Value) {
        let ndjson = path.contains("_bulk");
        let mut builder = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(
                CONTENT_TYPE,
                if ndjson {
                    "application/x-ndjson"
                } else {
                    "application/json"
                },
            );
        for &(name, value) in headers {
            builder = builder.header(name, value);
        }
        let req = builder
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("response");
        let status = resp.status();
        let bytes = read_body(resp.into_body()).await;
        drop(sender);
        let _ = task.await;
        let json: Value = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
            panic!("invalid json ({err}): {}", String::from_utf8_lossy(&bytes))
        });
        (status, json)
    }
}

fn shard_math_of(engine: &SingleNodeEngine, index: &str) -> ShardMath {
    let meta = engine.get_index_metadata(index).expect("meta");
    ShardMath {
        routing_num_shards: meta.settings.routing_num_shards,
        routing_factor: meta.settings.routing_factor,
        partition_size: 1,
    }
}

fn id_for_unit(math: ShardMath, wanted: u32, prefix: &str) -> String {
    for i in 0..50_000 {
        let candidate = format!("{prefix}-{i}");
        if math.doc_shard(&candidate, None) == wanted {
            return candidate;
        }
    }
    panic!("no id found for unit {wanted}");
}

fn hit_ids(resp: &Value) -> Vec<String> {
    resp["hits"]["hits"]
        .as_array()
        .expect("hits array")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").to_owned())
        .collect()
}

fn test_node(id: &NodeId) -> ClusterNode {
    ClusterNode {
        raft_id: ClusterNode::raft_id_for(id),
        name: id.as_str().to_owned(),
        id: id.clone(),
        control_addr: "127.0.0.1:9301".to_owned(),
        data_addr: "127.0.0.1:9300".to_owned(),
        http_addr: "127.0.0.1:9200".to_owned(),
        roles: vec![
            "cluster_manager".to_owned(),
            "data".to_owned(),
            "ingest".to_owned(),
        ],
        version: env!("CARGO_PKG_VERSION").to_owned(),
        attributes: BTreeMap::new(),
        present: true,
        placement_version: 2,
        process_id: String::new(),
    }
}

struct FixedStateStore {
    state: Arc<ClusterState>,
}

impl MetadataStore for FixedStateStore {
    fn current_state(&self) -> Arc<ClusterState> {
        Arc::clone(&self.state)
    }

    fn last_leader_contact_ms(&self) -> u64 {
        0
    }

    fn wait_for_security_epoch(
        &self,
        _epoch: u64,
        _timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        Box::pin(async { Ok(()) })
    }

    fn apply_delta(&self, _delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        Box::pin(async {
            Err(QuorixError::UnsupportedOperation {
                reason: "fixed state store".to_owned(),
            })
        })
    }
}

impl SyncMetadataStore for FixedStateStore {
    fn apply_delta_sync(&self, _delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        Err(QuorixError::UnsupportedOperation {
            reason: "fixed state store".to_owned(),
        })
    }
}

struct FailShardOneWal;

impl NodePersistence for FailShardOneWal {
    fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        key: ShardKey,
        _expected_epoch: u64,
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        if key.shard == 1 {
            return Err(QuorixError::Internal {
                reason: "injected wal failure on shard 1".to_owned(),
                caused_by: None,
            });
        }
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        key: ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        _records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        if key.shard == 1 {
            return Err(QuorixError::Internal {
                reason: "injected wal failure on shard 1".to_owned(),
                caused_by: None,
            });
        }
        Ok(())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }
}

struct RecordingHook {
    replicated_ids: Mutex<Vec<String>>,
}

impl ReplicationHook for RecordingHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        let mut ids = self.replicated_ids.lock().expect("lock");
        for op in batch.ops {
            ids.push(op.id);
        }
        Ok(ShardAck {
            total: 2,
            successful: 2,
            failed: Vec::new(),
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_unit_and_five_units_match_totals_sorts_aggs_and_pages() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("split5");
    let create = r#"{"settings":{"number_of_shards":5,"number_of_replicas":0},"mappings":{"properties":{"cat":{"type":"keyword"},"val":{"type":"long"}}}}"#;
    assert_eq!(node.send("PUT", "/whole5", create).await.0, StatusCode::OK);
    assert_eq!(node.send("PUT", "/split5", create).await.0, StatusCode::OK);

    let cats = ["alpha", "beta", "gamma", "delta"];
    let mut bulk = String::new();
    for i in 0..40_u64 {
        let id = format!("doc-{i:02}");
        let cat = cats[(i as usize) % cats.len()];
        let val = i * 3;
        for index in ["whole5", "split5"] {
            bulk.push_str(&format!(
                "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{id}\"}}}}\n{{\"cat\":\"{cat}\",\"val\":{val}}}\n"
            ));
        }
    }
    let (status, resp) = node.send("POST", "/_bulk?refresh=true", &bulk).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], false);

    // Paging with explicit sort matches across all 4 pages.
    for from in [0, 10, 20, 30] {
        let query = json!({
            "from": from,
            "size": 10,
            "sort": [{"val": "asc"}, {"_id": "asc"}],
            "query": {"match_all": {}}
        })
        .to_string();
        let (ws, whole) = node.send("POST", "/whole5/_search", &query).await;
        let (ss, split) = node.send("POST", "/split5/_search", &query).await;
        assert_eq!(ws, StatusCode::OK);
        assert_eq!(ss, StatusCode::OK);
        assert_eq!(whole["hits"]["total"]["value"], 40);
        assert_eq!(split["hits"]["total"]["value"], 40);
        assert_eq!(hit_ids(&whole), hit_ids(&split));
    }

    // Aggregations match across single-unit and 5-unit execution.
    let agg_query = json!({
        "size": 0,
        "aggs": {
            "by_cat": {"terms": {"field": "cat", "size": 10, "shard_size": 2}},
            "avg_val": {"avg": {"field": "val"}},
            "sum_val": {"sum": {"field": "val"}},
            "min_val": {"min": {"field": "val"}},
            "max_val": {"max": {"field": "val"}},
            "uniq_cat": {"cardinality": {"field": "cat"}}
        }
    })
    .to_string();
    let (ws, whole) = node.send("POST", "/whole5/_search", &agg_query).await;
    let (ss, split) = node.send("POST", "/split5/_search", &agg_query).await;
    assert_eq!(ws, StatusCode::OK);
    assert_eq!(ss, StatusCode::OK);
    assert_eq!(split["hits"]["total"]["value"], 40);
    assert_eq!(split["aggregations"], whole["aggregations"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn per_unit_bm25_scores_match_hand_computed_values_and_dfs_matches_single_unit() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("scored_split");
    let create_split = r#"{"settings":{"number_of_shards":3,"number_of_replicas":0},"mappings":{"properties":{"body":{"type":"text"}}}}"#;
    let create_whole = r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"body":{"type":"text"}}}}"#;
    assert_eq!(
        node.send("PUT", "/scored_split", create_split).await.0,
        StatusCode::OK
    );
    assert_eq!(
        node.send("PUT", "/scored_whole", create_whole).await.0,
        StatusCode::OK
    );

    let math = shard_math_of(&node.engine, "scored_split");
    let d0 = id_for_unit(math, 0, "u0");
    let d1_a = id_for_unit(math, 1, "u1a");
    let d1_b = id_for_unit(math, 1, "u1b");
    let d1_c = id_for_unit(math, 1, "u1c");

    // Unit 0: N=1, df("alpha")=1, dl=1, avgdl=1.
    // Unit 1: N=3, df("alpha")=1, dl=1, avgdl=1.
    let docs = [
        (&d0, "alpha"),
        (&d1_a, "alpha"),
        (&d1_b, "beta"),
        (&d1_c, "gamma"),
    ];
    let mut bulk = String::new();
    for (id, body) in docs {
        for index in ["scored_split", "scored_whole"] {
            bulk.push_str(&format!(
                "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{id}\"}}}}\n{{\"body\":\"{body}\"}}\n"
            ));
        }
    }
    assert_eq!(
        node.send("POST", "/_bulk?refresh=true", &bulk).await.0,
        StatusCode::OK
    );

    let search = json!({"query": {"term": {"body": "alpha"}}}).to_string();
    let (status, split_resp) = node.send("POST", "/scored_split/_search", &search).await;
    assert_eq!(status, StatusCode::OK);
    let hits = split_resp["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 2);

    // Lucene 10 BM25 with k1=1.2, b=0.75, tf=1, dl=1, avgdl=1.0:
    // score = ln(1 + (N - df + 0.5) / (df + 0.5)) / 2.2.
    let expected_u0 = ((4.0_f64 / 3.0_f64).ln() / 2.2_f64) as f32;
    let expected_u1 = ((8.0_f64 / 3.0_f64).ln() / 2.2_f64) as f32;
    let by_id: BTreeMap<String, f32> = hits
        .iter()
        .map(|h| {
            (
                h["_id"].as_str().expect("id").to_owned(),
                h["_score"].as_f64().expect("score") as f32,
            )
        })
        .collect();
    assert!(
        (by_id[&d0] - expected_u0).abs() < 1e-5,
        "u0 got={} expected={expected_u0}",
        by_id[&d0]
    );
    assert!(
        (by_id[&d1_a] - expected_u1).abs() < 1e-5,
        "u1 got={} expected={expected_u1}",
        by_id[&d1_a]
    );

    // DFS computes global stats across all units (N=4, df=2 -> ln(2) / 2.2), matching single-unit.
    let (ds, dfs_resp) = node
        .send(
            "POST",
            "/scored_split/_search?search_type=dfs_query_then_fetch",
            &search,
        )
        .await;
    let (ws, whole_resp) = node.send("POST", "/scored_whole/_search", &search).await;
    assert_eq!(ds, StatusCode::OK);
    assert_eq!(ws, StatusCode::OK);
    let expected_global = (2.0_f64.ln() / 2.2_f64) as f32;
    let whole_score = whole_resp["hits"]["hits"][0]["_score"]
        .as_f64()
        .expect("score") as f32;
    for h in dfs_resp["hits"]["hits"].as_array().expect("hits") {
        let s = h["_score"].as_f64().expect("score") as f32;
        assert!(
            (s - expected_global).abs() < 1e-5 && (s - whole_score).abs() < 1e-5,
            "dfs={s} expected={expected_global} whole={whole_score}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn routing_and_preference_search_only_selected_unit_without_double_filter() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("routed5");
    let create = r#"{"settings":{"number_of_shards":5,"number_of_replicas":0},"mappings":{"properties":{"tag":{"type":"keyword"}}}}"#;
    assert_eq!(node.send("PUT", "/routed5", create).await.0, StatusCode::OK);

    let math = shard_math_of(&node.engine, "routed5");
    let r0 = id_for_unit(math, 0, "r0");
    let r2 = id_for_unit(math, 2, "r2");
    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"shared\",\"routing\":\"{r0}\"}}}}\n{{\"tag\":\"in-0\"}}\n",
            "{{\"index\":{{\"_id\":\"shared\",\"routing\":\"{r2}\"}}}}\n{{\"tag\":\"in-2\"}}\n",
        ),
        r0 = r0,
        r2 = r2,
    );
    assert_eq!(
        node.send("POST", "/routed5/_bulk?refresh=true", &bulk)
            .await
            .0,
        StatusCode::OK
    );

    // Split index routing must NOT attach `_quorix_shards` double-emulation filters.
    let mut resolved = node
        .engine
        .resolve_search_targets_expanding(Some("routed5"), false, true, false)
        .expect("resolve");
    let params = BTreeMap::from([("routing".to_owned(), r0.clone())]);
    node.engine
        .restrict_search_routing(&mut resolved, Some("routed5"), &params)
        .expect("restrict");
    assert!(
        resolved.filters_for("routed5").is_empty(),
        "split index must not add _quorix_shards emulation filter"
    );
    assert_eq!(
        resolved
            .index_shards
            .get("routed5")
            .expect("selected shards")
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![0]
    );

    let (s0, resp0) = node
        .send(
            "POST",
            &format!("/routed5/_search?routing={r0}"),
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(s0, StatusCode::OK);
    assert_eq!(resp0["_shards"]["total"], 1);
    assert_eq!(resp0["_shards"]["successful"], 1);
    assert_eq!(resp0["hits"]["hits"].as_array().expect("hits").len(), 1);
    assert_eq!(resp0["hits"]["hits"][0]["_source"]["tag"], "in-0");

    let (sp, respp) = node
        .send(
            "POST",
            "/routed5/_search?preference=_shards:2",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(sp, StatusCode::OK);
    assert_eq!(respp["_shards"]["total"], 1);
    assert_eq!(respp["hits"]["hits"].as_array().expect("hits").len(), 1);
    assert_eq!(respp["hits"]["hits"][0]["_source"]["tag"], "in-2");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pit_and_search_after_stay_stable_while_documents_are_written() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("pit5");
    let create = r#"{"settings":{"number_of_shards":5,"number_of_replicas":0},"mappings":{"properties":{"num":{"type":"long"}}}}"#;
    assert_eq!(node.send("PUT", "/pit5", create).await.0, StatusCode::OK);

    let mut bulk = String::new();
    for i in 0..25_u64 {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_id\":\"orig-{i:02}\"}}}}\n{{\"num\":{i}}}\n"
        ));
    }
    assert_eq!(
        node.send("POST", "/pit5/_bulk?refresh=true", &bulk).await.0,
        StatusCode::OK
    );

    let (ps, pit_resp) = node
        .send("POST", "/pit5/_search/point_in_time?keep_alive=1m", "")
        .await;
    assert_eq!(ps, StatusCode::OK);
    let pit_id = pit_resp["pit_id"].as_str().expect("pit id").to_owned();

    let mut seen = Vec::new();
    let mut after: Option<Value> = None;
    let mut wrote_new = false;
    loop {
        let mut body = json!({
            "size": 10,
            "pit": {"id": pit_id, "keep_alive": "1m"},
            "sort": [{"num": "asc"}, {"_shard_doc": "asc"}],
            "query": {"match_all": {}}
        });
        if let Some(cursor) = after.take() {
            body["search_after"] = cursor;
        }
        let (ss, resp) = node.send("POST", "/_search", &body.to_string()).await;
        assert_eq!(ss, StatusCode::OK);
        let hits = resp["hits"]["hits"].as_array().expect("hits");
        if hits.is_empty() {
            break;
        }
        for hit in hits {
            seen.push(hit["_id"].as_str().expect("id").to_owned());
        }
        after = hits.last().and_then(|h| h.get("sort").cloned());
        if !wrote_new {
            wrote_new = true;
            let mut more = String::new();
            for i in 0..10_u64 {
                more.push_str(&format!(
                    "{{\"index\":{{\"_id\":\"new-{i:02}\"}}}}\n{{\"num\":{i}}}\n"
                ));
            }
            assert_eq!(
                node.send("POST", "/pit5/_bulk?refresh=true", &more).await.0,
                StatusCode::OK
            );
        }
    }

    let expected: Vec<String> = (0..25_u64).map(|i| format!("orig-{i:02}")).collect();
    assert_eq!(seen, expected);

    let (ds, _) = node
        .send(
            "DELETE",
            "/_search/point_in_time",
            &json!({"pit_id": pit_id}).to_string(),
        )
        .await;
    assert_eq!(ds, StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn node_holding_only_unit_two_refuses_other_units_and_serves_reads() {
    let local_id: NodeId = "node-local".parse().expect("node id");
    let other_id: NodeId = "node-other".parse().expect("node id");
    let base = Arc::new(LocalWalMetadataStore::in_memory(
        IndexUuid::from_bytes([1; 16]),
        "unit-two",
    ));
    for id in [&other_id, &local_id] {
        base.apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: test_node(id),
        })
        .expect("join");
    }
    let idx_uuid = IndexUuid::from_bytes([2; 16]);
    let mut mapping = quorix_common::IndexMapping::new();
    mapping.fields.insert(
        "x".to_owned(),
        quorix_common::FieldMapping::new("x", quorix_common::FieldType::Long),
    );
    base.apply_delta_sync(ClusterStateDelta::CreateIndex {
        uuid: idx_uuid,
        name: "tri".to_owned(),
        settings: IndexSettings::new(3, 0),
        mapping,
        shards: Vec::new(),
        primary_terms: Vec::new(),
    })
    .expect("create");

    let mut state = (*base.current_state()).clone();
    let other_alloc = IndexAllocation {
        primary_term: 1,
        primary: Some(other_id.clone()),
        in_sync: vec![other_id.clone()],
        wanted: vec![other_id],
        ..IndexAllocation::default()
    };
    let local_alloc = IndexAllocation {
        primary_term: 1,
        primary: Some(local_id.clone()),
        in_sync: vec![local_id.clone()],
        wanted: vec![local_id.clone()],
        ..IndexAllocation::default()
    };
    let mut meta = (**state.index_by_uuid(&idx_uuid).expect("meta")).clone();
    meta.allocation = other_alloc.clone();
    meta.shard_allocations = vec![other_alloc, local_alloc];
    Arc::make_mut(&mut state.indices).insert(idx_uuid, Arc::new(meta));
    state.state_version += 1;

    let store = EngineMetadataStore::from_sync(Arc::new(FixedStateStore {
        state: Arc::new(state),
    }));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_engine_store_and_persistence(
        store,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new(local_id)));
    engine.apply_cluster_state().expect("follow");

    let node = start_node_with_engine(Arc::clone(&engine)).await;
    let math = shard_math_of(&engine, "tri");
    let id_u0 = id_for_unit(math, 0, "miss0");
    let id_u1 = id_for_unit(math, 1, "miss1");
    let id_u2 = id_for_unit(math, 2, "hit2");

    // Writes to units 0 and 1 must return NoLocalCopy naming the missing shard, never unit 2.
    let opts = WriteOptions::default();
    let err0 = engine
        .index_doc("tri", Some(&id_u0), br#"{"x":1}"#, &opts)
        .expect_err("unit 0 missing");
    assert!(
        matches!(err0, QuorixError::NoLocalCopy { ref index } if index.ends_with("[0]")),
        "unexpected error for unit 0: {err0:?}"
    );
    let err1 = engine
        .index_doc("tri", Some(&id_u1), br#"{"x":1}"#, &opts)
        .expect_err("unit 1 missing");
    assert!(
        matches!(err1, QuorixError::NoLocalCopy { ref index } if index.ends_with("[1]")),
        "unexpected error for unit 1: {err1:?}"
    );
    assert_eq!(engine.index_stats("tri").expect("stats").docs_count, 0);

    // Bulk write interleaving unit 0 (error) and unit 2 (ok).
    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"{u0}\"}}}}\n{{\"x\":1}}\n",
            "{{\"index\":{{\"_id\":\"{u2}\"}}}}\n{{\"x\":2}}\n",
        ),
        u0 = id_u0,
        u2 = id_u2,
    );
    let (bs, bulk_resp) = node.send("POST", "/tri/_bulk?refresh=true", &bulk).await;
    assert_eq!(bs, StatusCode::OK);
    assert_eq!(bulk_resp["errors"], true);
    assert_eq!(bulk_resp["items"][0]["index"]["status"], 503);
    assert_eq!(bulk_resp["items"][1]["index"]["status"], 201);
    assert_eq!(engine.index_stats("tri").expect("stats").docs_count, 1);

    // A search over all units answers with the local one. A search routed to unit 0 is refused, so
    // that it is asked of another node instead of answering that nothing matches.
    let (s_all, r_all) = node
        .send("POST", "/tri/_search", r#"{"query":{"match_all":{}}}"#)
        .await;
    assert_eq!(s_all, StatusCode::OK);
    assert_eq!(hit_ids(&r_all), vec![id_u2]);

    let (s_r0, r_r0) = node
        .send(
            "POST",
            &format!("/tri/_search?routing={id_u0}"),
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(s_r0, StatusCode::SERVICE_UNAVAILABLE, "{r_r0}");
    assert_eq!(
        r_r0["error"]["type"], "no_shard_available_action_exception",
        "{r_r0}"
    );

    assert_eq!(
        node.send("GET", "/tri/_search_shards", "").await.0,
        StatusCode::OK
    );
    assert_eq!(
        node.send("GET", "/tri/_field_caps?fields=*", "").await.0,
        StatusCode::OK
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flush_wal_batch_acknowledges_durable_unit_and_fails_broken_unit() {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        IndexUuid::from_bytes([3; 16]),
        "wal-partial",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(store),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::new(FailShardOneWal)),
    )
    .expect("engine");
    let hook = Arc::new(RecordingHook {
        replicated_ids: Mutex::new(Vec::new()),
    });
    engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
        .expect("hook");
    engine.enable_multi_shard_for_test("wal2");

    let node = start_node_with_engine(Arc::clone(&engine)).await;
    assert_eq!(
        node.send(
            "PUT",
            "/wal2",
            r#"{"settings":{"number_of_shards":2,"number_of_replicas":1}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    let math = shard_math_of(&engine, "wal2");
    let id_u0 = id_for_unit(math, 0, "ok0");
    let id_u1 = id_for_unit(math, 1, "bad1");
    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"{u0}\"}}}}\n{{\"v\":0}}\n",
            "{{\"index\":{{\"_id\":\"{u1}\"}}}}\n{{\"v\":1}}\n",
        ),
        u0 = id_u0,
        u1 = id_u1,
    );
    let (status, resp) = node.send("POST", "/wal2/_bulk", &bulk).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], true);
    let items = resp["items"].as_array().expect("items");
    assert_eq!(items[0]["index"]["_id"], id_u0);
    assert_eq!(items[0]["index"]["status"], 201);
    assert_eq!(items[0]["index"]["_shards"]["successful"], 2);
    assert_eq!(items[1]["index"]["_id"], id_u1);
    assert_eq!(items[1]["index"]["status"], 500);

    // A WAL-failed bulk unit must not replicate operations that are missing from the primary's
    // WAL; only the durable unit replicates while the broken unit fails with 500 and `wal_failed`.
    let replicated = hook.replicated_ids.lock().expect("lock").clone();
    assert_eq!(replicated, vec![id_u0]);
}

struct BarrierWalPersistence {
    single_calls: std::sync::atomic::AtomicUsize,
    batch_calls: std::sync::atomic::AtomicUsize,
    barrier: Arc<std::sync::Barrier>,
    shard2_entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    shard2_release: Arc<(Mutex<bool>, std::sync::Condvar)>,
}

impl NodePersistence for BarrierWalPersistence {
    fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        _records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.single_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    fn on_wal_records_batches(
        &self,
        batches: Vec<ShardWalBatch>,
    ) -> BTreeMap<ShardKey, QuorixError> {
        self.batch_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut errors = BTreeMap::new();
        let mut shard2_entered = self.shard2_entered.lock().expect("entered lock").take();
        let results: Vec<(ShardKey, QuorixResult<()>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = batches
                .into_iter()
                .map(|batch| {
                    let barrier = Arc::clone(&self.barrier);
                    let release = Arc::clone(&self.shard2_release);
                    let entered_tx = if batch.key.shard == 2 {
                        shard2_entered.take()
                    } else {
                        None
                    };
                    scope.spawn(move || {
                        // All 3 shard syncs must reach the barrier together before any returns.
                        barrier.wait();
                        if batch.key.shard == 1 {
                            return (
                                batch.key,
                                Err(QuorixError::Io {
                                    reason: "injected wal sync failure on shard 1".to_owned(),
                                    caused_by: None,
                                }),
                            );
                        }
                        if batch.key.shard == 2 {
                            if let Some(tx) = entered_tx {
                                let _ = tx.send(());
                            }
                            let (lock, cv) = &*release;
                            let mut open = lock.lock().expect("release lock");
                            while !*open {
                                open = cv.wait(open).expect("release wait");
                            }
                        }
                        (batch.key, Ok(()))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("wal barrier thread"))
                .collect()
        });
        for (key, res) in results {
            if let Err(err) = res {
                errors.insert(key, err);
            }
        }
        errors
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn flush_wal_batch_overlaps_shards_waits_for_all_and_isolates_failure() {
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let persistence = Arc::new(BarrierWalPersistence {
        single_calls: std::sync::atomic::AtomicUsize::new(0),
        batch_calls: std::sync::atomic::AtomicUsize::new(0),
        barrier: Arc::new(std::sync::Barrier::new(3)),
        shard2_entered: Mutex::new(Some(entered_tx)),
        shard2_release: Arc::clone(&release),
    });
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        IndexUuid::from_bytes([4; 16]),
        "wal-concurrent",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(store),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
    )
    .expect("engine");
    let hook = Arc::new(RecordingHook {
        replicated_ids: Mutex::new(Vec::new()),
    });
    engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
        .expect("hook");
    engine.enable_multi_shard_for_test("wal3");

    let node = Arc::new(start_node_with_engine(Arc::clone(&engine)).await);
    assert_eq!(
        node.send(
            "PUT",
            "/wal3",
            r#"{"settings":{"number_of_shards":3,"number_of_replicas":1}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    let math = shard_math_of(&engine, "wal3");
    let id_u0_single = id_for_unit(math, 0, "single0");
    let id_u0 = id_for_unit(math, 0, "ok0");
    let id_u1 = id_for_unit(math, 1, "bad1");
    let id_u2 = id_for_unit(math, 2, "ok2");

    // Single-shard bulk stays on `on_wal_records_batch` directly.
    let single_bulk = format!("{{\"index\":{{\"_id\":\"{id_u0_single}\"}}}}\n{{\"v\":0}}\n");
    let (single_status, single_resp) = node.send("POST", "/wal3/_bulk", &single_bulk).await;
    assert_eq!(single_status, StatusCode::OK);
    assert_eq!(single_resp["errors"], false);
    assert_eq!(
        persistence
            .single_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        persistence
            .batch_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    hook.replicated_ids.lock().expect("lock").clear();

    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"{u0}\"}}}}\n{{\"v\":0}}\n",
            "{{\"index\":{{\"_id\":\"{u1}\"}}}}\n{{\"v\":1}}\n",
            "{{\"index\":{{\"_id\":\"{u2}\"}}}}\n{{\"v\":2}}\n",
        ),
        u0 = id_u0,
        u1 = id_u1,
        u2 = id_u2,
    );
    let bulk_node = Arc::clone(&node);
    let bulk_task = tokio::spawn(async move { bulk_node.send("POST", "/wal3/_bulk", &bulk).await });

    // Shard 2 only signals after all 3 shards entered the barrier together.
    entered_rx.await.expect("all 3 shards reached barrier");
    assert!(
        !bulk_task.is_finished(),
        "bulk response must wait until every shard sync completes"
    );
    assert!(
        hook.replicated_ids.lock().expect("lock").is_empty(),
        "replication must not start before every local shard sync finishes"
    );

    {
        let (lock, cv) = &*release;
        *lock.lock().expect("release lock") = true;
        cv.notify_all();
    }

    let (status, resp) = bulk_task.await.expect("join bulk task");
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], true);
    let items = resp["items"].as_array().expect("items");
    assert_eq!(items[0]["index"]["_id"], id_u0);
    assert_eq!(items[0]["index"]["status"], 201);
    assert_eq!(items[1]["index"]["_id"], id_u1);
    assert_eq!(items[1]["index"]["status"], 500);
    assert_eq!(items[2]["index"]["_id"], id_u2);
    assert_eq!(items[2]["index"]["status"], 201);
    assert_eq!(
        persistence
            .batch_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        hook.replicated_ids.lock().expect("lock").clone(),
        vec![id_u0, id_u2]
    );
}

struct KeyRecordingCopyHook {
    copy: Arc<SingleNodeEngine>,
    copy_uuid: IndexUuid,
    recorded_keys: Mutex<Vec<ShardKey>>,
}

impl ReplicationHook for KeyRecordingCopyHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        self.recorded_keys.lock().expect("lock").push(batch.key);
        let copy_key = ShardKey::new(self.copy_uuid, batch.key.shard);
        self.copy.apply_replicated_ops_of(
            copy_key,
            batch.primary_term,
            batch.ops,
            batch.refresh,
        )?;
        Ok(ShardAck {
            total: 2,
            successful: 2,
            failed: Vec::new(),
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn op_batch_carries_shard_key_and_copy_applies_to_matching_unit() {
    let primary_node = start_node().await;
    let copy_node = start_node().await;
    primary_node.engine.enable_multi_shard_for_test("repl3");
    copy_node.engine.enable_multi_shard_for_test("repl3");
    let create = r#"{"settings":{"number_of_shards":3,"number_of_replicas":1},"mappings":{"properties":{"u":{"type":"long"}}}}"#;
    assert_eq!(
        primary_node.send("PUT", "/repl3", create).await.0,
        StatusCode::OK
    );
    assert_eq!(
        copy_node.send("PUT", "/repl3", create).await.0,
        StatusCode::OK
    );
    let copy_uuid = copy_node
        .engine
        .get_index_metadata("repl3")
        .expect("meta")
        .uuid;
    let hook = Arc::new(KeyRecordingCopyHook {
        copy: Arc::clone(&copy_node.engine),
        copy_uuid,
        recorded_keys: Mutex::new(Vec::new()),
    });
    primary_node
        .engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
        .expect("hook");

    let math = shard_math_of(&primary_node.engine, "repl3");
    let d0 = id_for_unit(math, 0, "p0");
    let d1 = id_for_unit(math, 1, "p1");
    let d2 = id_for_unit(math, 2, "p2");
    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"{d0}\"}}}}\n{{\"u\":0}}\n",
            "{{\"index\":{{\"_id\":\"{d1}\"}}}}\n{{\"u\":1}}\n",
            "{{\"index\":{{\"_id\":\"{d2}\"}}}}\n{{\"u\":2}}\n",
        ),
        d0 = d0,
        d1 = d1,
        d2 = d2,
    );
    let (status, resp) = primary_node
        .send("POST", "/repl3/_bulk?refresh=true", &bulk)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], false);

    let mut shards: Vec<u32> = hook
        .recorded_keys
        .lock()
        .expect("lock")
        .iter()
        .map(|k| k.shard)
        .collect();
    shards.sort_unstable();
    assert_eq!(shards, vec![0, 1, 2]);

    for (unit, id) in [(0, &d0), (1, &d1), (2, &d2)] {
        let (s, r) = copy_node
            .send(
                "POST",
                &format!("/repl3/_search?preference=_shards:{unit}"),
                r#"{"query":{"match_all":{}}}"#,
            )
            .await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(hit_ids(&r), vec![id.clone()]);
    }
}

struct FailUnitOneHook {
    fenced_keys: Mutex<Vec<ShardKey>>,
}

impl ReplicationHook for FailUnitOneHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        if batch.ops.is_empty() {
            self.fenced_keys.lock().expect("lock").push(batch.key);
        }
        if batch.key.shard == 1 {
            return Err(QuorixError::Internal {
                reason: "unit 1 replication failed".to_owned(),
                caused_by: None,
            });
        }
        Ok(ShardAck {
            total: 2,
            successful: 2,
            failed: Vec::new(),
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_acks_and_fences_isolate_per_unit_replication_failure() {
    let node = start_node().await;
    let hook = Arc::new(FailUnitOneHook {
        fenced_keys: Mutex::new(Vec::new()),
    });
    node.engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
        .expect("hook");
    node.engine.enable_multi_shard_for_test("ack3");
    assert_eq!(
        node.send(
            "PUT",
            "/ack3",
            r#"{"settings":{"number_of_shards":3,"number_of_replicas":1}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );

    let math = shard_math_of(&node.engine, "ack3");
    let d0 = id_for_unit(math, 0, "a0");
    let d1 = id_for_unit(math, 1, "a1");
    let d2_existing = id_for_unit(math, 2, "a2");
    assert_eq!(
        node.send("PUT", &format!("/ack3/_doc/{d2_existing}"), r#"{"v":2}"#)
            .await
            .0,
        StatusCode::CREATED
    );
    hook.fenced_keys.lock().expect("lock").clear();
    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"{d0}\"}}}}\n{{\"v\":0}}\n",
            "{{\"index\":{{\"_id\":\"{d1}\"}}}}\n{{\"v\":1}}\n",
            "{{\"create\":{{\"_id\":\"{d2_existing}\"}}}}\n{{\"v\":2}}\n",
        ),
        d0 = d0,
        d1 = d1,
        d2_existing = d2_existing,
    );
    let (status, resp) = node.send("POST", "/ack3/_bulk", &bulk).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], true);
    let items = resp["items"].as_array().expect("items");
    assert_eq!(items[0]["index"]["status"], 201);
    assert_eq!(items[0]["index"]["_shards"]["successful"], 2);
    assert_eq!(items[1]["index"]["status"], 500);
    assert_eq!(items[2]["create"]["status"], 409);

    let fenced: Vec<u32> = hook
        .fenced_keys
        .lock()
        .expect("lock")
        .iter()
        .map(|k| k.shard)
        .collect();
    assert_eq!(fenced, vec![2]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn forwarding_headers_skip_pipelines_and_are_stripped_without_cluster() {
    let node = start_node().await;
    assert_eq!(
        node.send(
            "PUT",
            "/_ingest/pipeline/p_def",
            r#"{"processors":[{"set":{"field":"def_ran","value":true}}]}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            "PUT",
            "/_ingest/pipeline/p_fin",
            r#"{"processors":[{"set":{"field":"fin_ran","value":true}}]}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            "PUT",
            "/pipe_hdr",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0,"index.default_pipeline":"p_def","index.final_pipeline":"p_fin"}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );

    // Without cluster (`search_steps_enabled() == false`), client-supplied headers are stripped.
    let (s1, _) = node
        .send_with_headers(
            "PUT",
            "/pipe_hdr/_doc/untrusted?refresh=true",
            r#"{"x":1}"#,
            &[(PIPELINE_DONE_HEADER, "1"), (GENERATED_ID_HEADER, "1")],
        )
        .await;
    assert_eq!(s1, StatusCode::CREATED);
    let (_, g1) = node.send("GET", "/pipe_hdr/_doc/untrusted", "").await;
    assert_eq!(g1["_source"]["def_ran"], true);
    assert_eq!(g1["_source"]["fin_ran"], true);

    // With cluster search steps enabled, untrusted calls still lose the headers; verified node
    // calls carrying `NODE_CALL_HEADER` skip both initial and final pipelines.
    let clustered_engine = quorix_http::new_engine().expect("engine");
    clustered_engine.enable_search_steps();
    let clustered = start_node_with_engine_and_secret(clustered_engine, Some("test-secret")).await;
    assert_eq!(
        clustered
            .send(
                "PUT",
                "/_ingest/pipeline/p_def",
                r#"{"processors":[{"set":{"field":"def_ran","value":true}}]}"#,
            )
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        clustered
            .send(
                "PUT",
                "/_ingest/pipeline/p_fin",
                r#"{"processors":[{"set":{"field":"fin_ran","value":true}}]}"#,
            )
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        clustered
            .send(
                "PUT",
                "/pipe_hdr",
                r#"{"settings":{"number_of_shards":1,"number_of_replicas":0,"index.default_pipeline":"p_def","index.final_pipeline":"p_fin"}}"#,
            )
            .await
            .0,
        StatusCode::OK
    );
    let (su, _) = clustered
        .send_with_headers(
            "PUT",
            "/pipe_hdr/_doc/untrusted_clustered?refresh=true",
            r#"{"x":2}"#,
            &[(PIPELINE_DONE_HEADER, "1"), (GENERATED_ID_HEADER, "1")],
        )
        .await;
    assert_eq!(su, StatusCode::CREATED);
    let (_, gu) = clustered
        .send("GET", "/pipe_hdr/_doc/untrusted_clustered", "")
        .await;
    assert_eq!(gu["_source"]["def_ran"], true);
    assert_eq!(gu["_source"]["fin_ran"], true);

    let (s2, _) = clustered
        .send_with_headers(
            "PUT",
            "/pipe_hdr/_doc/trusted?refresh=true",
            r#"{"x":2}"#,
            &[
                (NODE_CALL_HEADER, "test-secret"),
                (PIPELINE_DONE_HEADER, "1"),
                (GENERATED_ID_HEADER, "1"),
            ],
        )
        .await;
    assert_eq!(s2, StatusCode::CREATED);
    let (_, g2) = clustered.send("GET", "/pipe_hdr/_doc/trusted", "").await;
    assert!(g2["_source"].get("def_ran").is_none());
    assert!(g2["_source"].get("fin_ran").is_none());

    let bulk = "{\"index\":{\"_index\":\"pipe_hdr\",\"_id\":\"b0\"}}\n{\"x\":3}\n";
    let (sb, rb) = clustered
        .send_with_headers(
            "POST",
            "/_bulk?refresh=true",
            bulk,
            &[
                (NODE_CALL_HEADER, "test-secret"),
                (PIPELINE_DONE_HEADER, "1"),
                (GENERATED_IDS_HEADER, "0"),
            ],
        )
        .await;
    assert_eq!(sb, StatusCode::OK);
    assert_eq!(rb["errors"], false);
    let (_, gb) = clustered.send("GET", "/pipe_hdr/_doc/b0", "").await;
    assert!(gb["_source"].get("def_ran").is_none());
    assert!(gb["_source"].get("fin_ran").is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn write_to_unit_with_stale_mapping_syncs_and_commits_before_answer() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("map2");
    assert_eq!(
        node.send(
            "PUT",
            "/map2",
            r#"{"settings":{"number_of_shards":2,"number_of_replicas":0}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    let math = shard_math_of(&node.engine, "map2");
    let d0 = id_for_unit(math, 0, "m0");
    let d1 = id_for_unit(math, 1, "m1");
    assert_eq!(
        node.send("PUT", &format!("/map2/_doc/{d0}"), r#"{"field_a":1}"#)
            .await
            .0,
        StatusCode::CREATED
    );
    assert_eq!(
        node.send("PUT", &format!("/map2/_doc/{d1}"), r#"{"field_b":"ok"}"#)
            .await
            .0,
        StatusCode::CREATED
    );
    let meta = node.engine.get_index_metadata("map2").expect("meta");
    assert!(meta.mapping.fields.contains_key("field_a"));
    assert!(meta.mapping.fields.contains_key("field_b"));
    for unit_fields in node
        .engine
        .unit_mapping_fields_for_test("map2")
        .expect("unit fields")
    {
        assert!(unit_fields.iter().any(|f| f == "field_a"));
        assert!(unit_fields.iter().any(|f| f == "field_b"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn terminate_after_counts_duplicate_id_per_unit_without_collision() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("term2");
    assert_eq!(
        node.send(
            "PUT",
            "/term2",
            r#"{"settings":{"number_of_shards":2,"number_of_replicas":0},"mappings":{"properties":{"k":{"type":"keyword"}}}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    let math = shard_math_of(&node.engine, "term2");
    let r0 = id_for_unit(math, 0, "tr0");
    let r1 = id_for_unit(math, 1, "tr1");
    let extra_a = id_for_unit(math, 0, "ea");
    let extra_b = id_for_unit(math, 0, "eb");
    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"shared\",\"routing\":\"{r0}\"}}}}\n{{\"k\":\"x\"}}\n",
            "{{\"index\":{{\"_id\":\"shared\",\"routing\":\"{r1}\"}}}}\n{{\"k\":\"x\"}}\n",
            "{{\"index\":{{\"_id\":\"{ea}\",\"routing\":\"{r0}\"}}}}\n{{\"k\":\"x\"}}\n",
            "{{\"index\":{{\"_id\":\"{eb}\",\"routing\":\"{r0}\"}}}}\n{{\"k\":\"x\"}}\n",
        ),
        r0 = r0,
        r1 = r1,
        ea = extra_a,
        eb = extra_b,
    );
    assert_eq!(
        node.send("POST", "/term2/_bulk?refresh=true", &bulk)
            .await
            .0,
        StatusCode::OK
    );
    let (status, resp) = node
        .send(
            "POST",
            "/term2/_search?terminate_after=1",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["terminated_early"], true);
    assert_eq!(resp["hits"]["total"]["value"], 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_bulk_preserves_same_id_order_and_contiguous_seq_nos() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("pbulk_ord");
    assert_eq!(
        node.send(
            "PUT",
            "/pbulk_ord",
            r#"{"settings":{"number_of_shards":3,"number_of_replicas":0},"mappings":{"properties":{"v":{"type":"long"}}}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    let math = shard_math_of(&node.engine, "pbulk_ord");
    let dup_id = id_for_unit(math, 1, "hot-dup");
    let mixed_id = id_for_unit(math, 2, "hot-mix");
    let mut body = String::new();
    let mut expected_ids = Vec::with_capacity(96);
    for unit in 0..3u32 {
        for n in 0..30u32 {
            let id = id_for_unit(math, unit, &format!("u{unit}-{n}"));
            body.push_str(&format!(
                "{{\"index\":{{\"_id\":\"{id}\"}}}}\n{{\"v\":{n}}}\n"
            ));
            expected_ids.push(id);
        }
    }
    // Duplicate index ops on one _id plus mixed index/create/index on another _id.
    body.push_str(&format!(
        concat!(
            "{{\"index\":{{\"_id\":\"{dup}\"}}}}\n{{\"v\":1}}\n",
            "{{\"index\":{{\"_id\":\"{dup}\"}}}}\n{{\"v\":2}}\n",
            "{{\"index\":{{\"_id\":\"{dup}\"}}}}\n{{\"v\":3}}\n",
            "{{\"index\":{{\"_id\":\"{mix}\"}}}}\n{{\"v\":10}}\n",
            "{{\"create\":{{\"_id\":\"{mix}\"}}}}\n{{\"v\":99}}\n",
            "{{\"index\":{{\"_id\":\"{mix}\"}}}}\n{{\"v\":20}}\n",
        ),
        dup = dup_id,
        mix = mixed_id,
    ));
    expected_ids.extend([
        dup_id.clone(),
        dup_id.clone(),
        dup_id.clone(),
        mixed_id.clone(),
        mixed_id.clone(),
        mixed_id.clone(),
    ]);

    let (status, resp) = node
        .send("POST", "/pbulk_ord/_bulk?refresh=true", &body)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], true);
    let items = resp["items"].as_array().expect("items");
    assert_eq!(items.len(), expected_ids.len());
    for (pos, (item, expected_id)) in items.iter().zip(&expected_ids).enumerate() {
        let inner = item
            .get("index")
            .or_else(|| item.get("create"))
            .expect("action");
        assert_eq!(inner["_id"], expected_id.as_str(), "item {pos} id order");
    }
    // The conflicting `create` on `mixed_id` failed with 409, while the final `index` won.
    assert_eq!(items[94]["create"]["status"], 409);
    assert_eq!(items[95]["index"]["status"], 200);

    let (_, dup_doc) = node
        .send("GET", &format!("/pbulk_ord/_doc/{dup_id}"), "")
        .await;
    assert_eq!(dup_doc["_source"]["v"], 3);
    assert_eq!(dup_doc["_version"], 3);
    let (_, mix_doc) = node
        .send("GET", &format!("/pbulk_ord/_doc/{mixed_id}"), "")
        .await;
    assert_eq!(mix_doc["_source"]["v"], 20);
    assert_eq!(mix_doc["_version"], 2);

    // Every unit's sequence numbers are contiguous (local_checkpoint == max_seq_no).
    let uuid = node
        .engine
        .get_index_metadata("pbulk_ord")
        .expect("meta")
        .uuid;
    for unit in 0..3u32 {
        let cp = node
            .engine
            .checkpoints_of(ShardKey::new(uuid, unit))
            .expect("checkpoints");
        assert_eq!(cp.local, cp.max_seq_no, "gap on shard {unit}");
    }
}

struct ParallelBulkHook {
    fail_shard: Option<u32>,
    drain_shard: Option<u32>,
    permits_live: Arc<std::sync::atomic::AtomicUsize>,
    drain_saw_zero_permits: Arc<std::sync::atomic::AtomicBool>,
    replicate_batches_calls: Arc<std::sync::atomic::AtomicUsize>,
    replicated_shards: Mutex<Vec<u32>>,
}

struct CountingPermit(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for CountingPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl ReplicationHook for ParallelBulkHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        self.permits_live
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(WritePermit {
            term: 1,
            guard: Box::new(CountingPermit(Arc::clone(&self.permits_live))),
        })
    }

    fn begin_write_shard(
        &self,
        key: ShardKey,
        index: &str,
        _wait_for_active_shards: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> QuorixResult<WritePermit> {
        if self.fail_shard == Some(key.shard) {
            return Err(QuorixError::Replication {
                fault: quorix_common::ReplicationFault::NotPrimary,
                reason: "shard moved".to_owned(),
            });
        }
        if self.drain_shard == Some(key.shard) {
            if timeout == Some(std::time::Duration::ZERO) {
                return Err(QuorixError::UnavailableShards {
                    index: index.to_owned(),
                    index_uuid: Some(key.uuid.to_string()),
                    shard: Some(quorix_common::ShardId::new(key.shard)),
                    reason: "promotion drain in progress".to_owned(),
                });
            }
            // Blocking acquisition must only happen once earlier shard permits were released.
            assert_eq!(
                self.permits_live.load(std::sync::atomic::Ordering::Acquire),
                0,
                "blocked on draining shard while holding sibling write permits"
            );
            self.drain_saw_zero_permits
                .store(true, std::sync::atomic::Ordering::Release);
        }
        self.permits_live
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(WritePermit {
            term: 1,
            guard: Box::new(CountingPermit(Arc::clone(&self.permits_live))),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        self.replicated_shards
            .lock()
            .expect("lock")
            .push(batch.key.shard);
        Ok(ShardAck::single())
    }

    fn replicate_batches(
        &self,
        batches: Vec<(OpBatch, Option<WritePermit>)>,
    ) -> std::collections::BTreeMap<ShardKey, QuorixResult<ShardAck>> {
        self.replicate_batches_calls
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let mut out = std::collections::BTreeMap::new();
        for (batch, permit) in batches {
            let key = batch.key;
            let res = self.replicate(batch);
            drop(permit);
            out.insert(key, res);
        }
        out
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_bulk_isolates_failed_shard_while_siblings_succeed() {
    let permits_live = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hook = Arc::new(ParallelBulkHook {
        fail_shard: Some(1),
        drain_shard: None,
        permits_live: Arc::clone(&permits_live),
        drain_saw_zero_permits: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        replicate_batches_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        replicated_shards: Mutex::new(Vec::new()),
    });
    let engine = quorix_http::new_engine().expect("engine");
    engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
        .expect("hook");
    engine.enable_multi_shard_for_test("pbulk_fail");
    let node = start_node_with_engine(engine).await;
    assert_eq!(
        node.send(
            "PUT",
            "/pbulk_fail",
            r#"{"settings":{"number_of_shards":3,"number_of_replicas":1}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    let math = shard_math_of(&node.engine, "pbulk_fail");
    let mut body = String::new();
    let mut units = Vec::with_capacity(90);
    for n in 0..30u32 {
        for unit in 0..3u32 {
            let id = id_for_unit(math, unit, &format!("f{unit}-{n}"));
            body.push_str(&format!(
                "{{\"index\":{{\"_id\":\"{id}\"}}}}\n{{\"v\":{n}}}\n"
            ));
            units.push((unit, id));
        }
    }
    let (status, resp) = node
        .send("POST", "/pbulk_fail/_bulk?refresh=true", &body)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], true);
    let items = resp["items"].as_array().expect("items");
    assert_eq!(items.len(), 90);
    for (item, (unit, id)) in items.iter().zip(&units) {
        let inner = &item["index"];
        assert_eq!(inner["_id"], id.as_str());
        if *unit == 1 {
            assert!(inner["error"].is_object(), "expected error for shard 1");
        } else {
            assert_eq!(inner["status"], 201, "expected 201 for shard {unit}");
        }
    }
    assert_eq!(permits_live.load(std::sync::atomic::Ordering::Acquire), 0);
    assert_eq!(
        hook.replicate_batches_calls
            .load(std::sync::atomic::Ordering::Acquire),
        1
    );
    let mut replicated = hook.replicated_shards.lock().expect("lock").clone();
    replicated.sort_unstable();
    assert_eq!(replicated, vec![0, 2]);
    let (_, search) = node
        .send(
            "POST",
            "/pbulk_fail/_search",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(search["hits"]["total"]["value"], 60);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_bulk_releases_held_permits_before_waiting_on_draining_shard() {
    let permits_live = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let drain_saw_zero = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let hook = Arc::new(ParallelBulkHook {
        fail_shard: None,
        drain_shard: Some(1),
        permits_live: Arc::clone(&permits_live),
        drain_saw_zero_permits: Arc::clone(&drain_saw_zero),
        replicate_batches_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        replicated_shards: Mutex::new(Vec::new()),
    });
    let engine = quorix_http::new_engine().expect("engine");
    engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
        .expect("hook");
    engine.enable_multi_shard_for_test("pbulk_drain");
    let node = start_node_with_engine(engine).await;
    assert_eq!(
        node.send(
            "PUT",
            "/pbulk_drain",
            r#"{"settings":{"number_of_shards":3,"number_of_replicas":1}}"#,
        )
        .await
        .0,
        StatusCode::OK
    );
    let math = shard_math_of(&node.engine, "pbulk_drain");
    let mut body = String::new();
    for unit in 0..3u32 {
        for n in 0..30u32 {
            let id = id_for_unit(math, unit, &format!("d{unit}-{n}"));
            body.push_str(&format!(
                "{{\"index\":{{\"_id\":\"{id}\"}}}}\n{{\"v\":{n}}}\n"
            ));
        }
    }
    let (status, resp) = node
        .send("POST", "/pbulk_drain/_bulk?refresh=true", &body)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["errors"], false);
    assert!(drain_saw_zero.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(permits_live.load(std::sync::atomic::Ordering::Acquire), 0);
    let mut replicated = hook.replicated_shards.lock().expect("lock").clone();
    replicated.sort_unstable();
    assert_eq!(replicated, vec![0, 1, 2]);
    let (_, search) = node
        .send(
            "POST",
            "/pbulk_drain/_search",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(search["hits"]["total"]["value"], 90);
}

/// Stored queries and percolated documents are read by the analyzers of their fields.
#[tokio::test]
async fn percolate_analyzes_by_the_analyzers_of_the_fields() {
    let node = start_node_with_engine(quorix_http::new_engine().expect("engine")).await;
    let index = r#"{
      "settings": {"number_of_replicas": 0, "analysis": {
        "analyzer": {"tags": {"type": "custom", "tokenizer": "whitespace"},
          "edges": {"type": "custom", "tokenizer": "edges", "filter": ["lowercase"]}},
        "tokenizer": {"edges": {"type": "edge_ngram", "min_gram": 2, "max_gram": 10,
          "token_chars": ["letter"]}}}},
      "mappings": {"properties": {
        "q": {"type": "percolator"},
        "english": {"type": "text", "analyzer": "english"},
        "tags": {"type": "text", "analyzer": "tags"},
        "prefix": {"type": "text", "analyzer": "edges", "search_analyzer": "standard"},
        "multi": {"type": "text", "fields": {"en": {"type": "text", "analyzer": "english"}}},
        "obj": {"properties": {"title": {"type": "text", "analyzer": "english"}}}}}}"#;
    let (st, body) = node.send("PUT", "/perc_a", index).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    for (id, query) in [
        ("en_match", r#"{"match":{"english":"running"}}"#),
        ("en_phrase", r#"{"match_phrase":{"english":"quick foxes"}}"#),
        ("tags", r#"{"term":{"tags":"C++"}}"#),
        ("prefix", r#"{"match":{"prefix":"quo"}}"#),
        ("prefix_long", r#"{"match":{"prefix":"quorum"}}"#),
        ("multi", r#"{"match":{"multi.en":"running"}}"#),
        ("multi_plain", r#"{"match":{"multi":"running"}}"#),
        ("obj", r#"{"match":{"obj.title":"running"}}"#),
    ] {
        let target = format!("/perc_a/_doc/{id}?refresh=true");
        let (st, body) = node
            .send("PUT", &target, &format!(r#"{{"q":{query}}}"#))
            .await;
        assert_eq!(st, StatusCode::CREATED, "{body}");
    }
    // What OpenSearch 3.10.1 matches.
    for (document, expected) in [
        (
            r#"{"english":"he runs a quick fox"}"#,
            &["en_match", "en_phrase"][..],
        ),
        (r#"{"tags":"C++ and c"}"#, &["tags"]),
        (r#"{"prefix":"Quorix engine"}"#, &["prefix"]),
        (r#"{"multi":"she runs"}"#, &["multi"]),
        (r#"{"obj":{"title":"runs"}}"#, &["obj"]),
    ] {
        let search = format!(
            r#"{{"query":{{"percolate":{{"field":"q","document":{document}}}}},"size":20}}"#
        );
        let (st, body) = node.send("POST", "/perc_a/_search", &search).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let mut matched: Vec<&str> = body["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|hit| hit["_id"].as_str().expect("id"))
            .collect();
        matched.sort_unstable();
        assert_eq!(matched, expected, "{document}");
    }
}

#[tokio::test]
async fn percolate_emits_document_slots_and_highlights() {
    let node = start_node_with_engine(quorix_http::new_engine().expect("engine")).await;
    let (st, _) = node
        .send(
            "PUT",
            "/perc_q",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"pq":{"type":"percolator"},"t":{"type":"text"},"n":{"type":"integer"}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            "PUT",
            "/perc_q/_doc/q0?refresh=true",
            r#"{"pq":{"match":{"t":"red"}}}"#,
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, _) = node
        .send(
            "PUT",
            "/perc_q/_doc/q1?refresh=true",
            r#"{"pq":{"range":{"n":{"gte":10}}}}"#,
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, _) = node
        .send(
            "PUT",
            "/perc_q/_doc/q2?refresh=true",
            r#"{"pq":{"match":{"t":"blue"}}}"#,
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);

    // Single document + highlight + stored_fields: _none_
    let (st, body) = node
        .send(
            "POST",
            "/perc_q/_search",
            r#"{"stored_fields":"_none_","query":{"percolate":{"field":"pq","document":{"t":"red fox","n":25}}},"highlight":{"fields":{"t":{}}},"sort":[{"_id":"asc"}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let hits = body["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 2, "{body}");
    assert!(hits[0].get("_id").is_none(), "{body}");
    assert_eq!(
        hits[0]["fields"]["_percolator_document_slot"],
        serde_json::json!([0])
    );
    assert_eq!(
        hits[0]["highlight"]["t"],
        serde_json::json!(["<em>red</em> fox"])
    );
    assert!(hits[1].get("_id").is_none(), "{body}");
    assert_eq!(
        hits[1]["fields"]["_percolator_document_slot"],
        serde_json::json!([0])
    );
    assert!(hits[1].get("highlight").is_none(), "{hits:?}");

    // Single-element documents array keeps unprefixed highlight keys.
    let (st, body) = node
        .send(
            "POST",
            "/perc_q/_search",
            r#"{"query":{"percolate":{"field":"pq","documents":[{"t":"red fox"}]}},"highlight":{"fields":{"t":{}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(
        body["hits"]["hits"][0]["fields"]["_percolator_document_slot"],
        serde_json::json!([0])
    );
    assert_eq!(
        body["hits"]["hits"][0]["highlight"]["t"],
        serde_json::json!(["<em>red</em> fox"])
    );

    // Multiple documents emit all matching slots and slot-prefixed highlights.
    let (st, body) = node
        .send(
            "POST",
            "/perc_q/_search",
            r#"{"query":{"percolate":{"field":"pq","documents":[{"t":"blue","n":15},{"t":"red","n":25}]}},"highlight":{"fields":{"t":{}}},"sort":[{"_id":"asc"}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let hits = body["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 3, "{body}");
    assert_eq!(hits[0]["_id"], "q0");
    assert_eq!(
        hits[0]["fields"]["_percolator_document_slot"],
        serde_json::json!([1])
    );
    assert_eq!(
        hits[0]["highlight"]["1_t"],
        serde_json::json!(["<em>red</em>"])
    );
    assert_eq!(hits[1]["_id"], "q1");
    assert_eq!(
        hits[1]["fields"]["_percolator_document_slot"],
        serde_json::json!([0, 1])
    );
    assert!(hits[1].get("highlight").is_none(), "{hits:?}");
    assert_eq!(hits[2]["_id"], "q2");
    assert_eq!(
        hits[2]["fields"]["_percolator_document_slot"],
        serde_json::json!([0])
    );
    assert_eq!(
        hits[2]["highlight"]["0_t"],
        serde_json::json!(["<em>blue</em>"])
    );

    // Multiple percolate clauses suffix the slot field with the field name (or explicit name).
    let (st, body) = node
        .send(
            "POST",
            "/perc_q/_search",
            r#"{"query":{"bool":{"must":[{"percolate":{"field":"pq","document":{"t":"red"}}}],"filter":[{"percolate":{"field":"pq","document":{"t":"red","n":25}}}]}},"sort":[{"_id":"asc"}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let hits = body["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 1, "{body}");
    assert_eq!(hits[0]["_id"], "q0");
    assert_eq!(
        hits[0]["fields"]["_percolator_document_slot_pq"],
        serde_json::json!([0, 0])
    );
}
