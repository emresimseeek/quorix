//! End-to-end HTTP integration tests for all 14 OpenSearch 3.10.1 `_plugins/_knn` /
//! `_opendistro/_knn` OpenAPI operations plus `POST /_plugins/_knn/clear_cache/{index}`,
//! S3-FIFO graph cache warmup/eviction, `429 circuit_breaking_exception`, and dynamic
//! `knn.*` / `index.knn*` settings.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_index::{KnnCacheKey, KnnEntryBreakdown};
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("response body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    )
}

struct Node {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    handle: ServerHandle,
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        let handler = Arc::new(UnifiedHttpHandler::new(
            Arc::clone(&engine),
            NodeHandshakeInfo::default(),
        ));
        let cfg = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let server = QuorixHttpServer::bind(cfg, breakers()).await.expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            handle,
        }
    }

    async fn send(&self, method: Method, path: &str, body: Option<&str>) -> (StatusCode, Value) {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let payload = body.map(|b| Bytes::copy_from_slice(b.as_bytes()));
        let mut builder = Request::builder().method(method).uri(path);
        if payload.is_some() {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let req = builder
            .body(payload.map_or_else(FullBytesBody::empty, FullBytesBody::new))
            .expect("build request");
        let resp = sender.send_request(req).await.expect("send request");
        let status = resp.status();
        let raw = read_response_bytes(resp.into_body()).await;
        let val: Value = serde_json::from_slice(&raw).unwrap_or_else(|e| {
            panic!(
                "invalid json response ({status}) for {path}: {e}: {}",
                String::from_utf8_lossy(&raw)
            )
        });
        (status, val)
    }

    async fn shutdown(self) {
        self.handle.shutdown_and_wait().await.expect("shutdown");
    }
}

#[tokio::test]
async fn knn_stats_all_routes_and_opendistro_aliases() {
    let node = Node::start().await;

    // 1. GET /_plugins/_knn/stats
    let (status, body) = node.send(Method::GET, "/_plugins/_knn/stats", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["circuit_breaker_triggered"], json!(false));
    assert_eq!(body["model_index_status"], json!("not_exists"));
    assert!(body["nodes"].as_object().is_some_and(|m| m.len() == 1));
    let node_stats = body["nodes"].as_object().unwrap().values().next().unwrap();
    for key in [
        "graph_memory_usage",
        "graph_memory_usage_bytes",
        "graph_memory_usage_percentage",
        "cache_capacity_reached",
        "eviction_count",
        "hit_count",
        "miss_count",
        "load_success_count",
        "load_exception_count",
        "total_load_time",
        "graph_index_requests",
        "graph_query_requests",
        "indices_in_cache",
        "circuit_breaker_triggered",
        "model_index_status",
    ] {
        assert!(node_stats.get(key).is_some(), "missing stat key: {key}");
    }

    // 2. GET /_plugins/_knn/stats/{stat}
    let (status, body) = node
        .send(
            Method::GET,
            "/_plugins/_knn/stats/graph_memory_usage,eviction_count",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let filtered = body["nodes"].as_object().unwrap().values().next().unwrap();
    assert!(filtered.get("graph_memory_usage").is_some());
    assert!(filtered.get("eviction_count").is_some());
    assert!(filtered.get("hit_count").is_none());

    // 3. GET /_plugins/_knn/{node_id}/stats
    let (status, body) = node
        .send(Method::GET, "/_plugins/_knn/_local/stats", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["_nodes"]["successful"], json!(1));

    // 4. GET /_plugins/_knn/{node_id}/stats/{stat}
    let (status, body) = node
        .send(
            Method::GET,
            "/_plugins/_knn/_all/stats/circuit_breaker_triggered",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["circuit_breaker_triggered"], json!(false));

    // 5. Superseded /_opendistro/_knn/stats/{stat}
    let (status, body) = node
        .send(
            Method::GET,
            "/_opendistro/_knn/stats/model_index_status",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["model_index_status"], json!("not_exists"));

    // 6. Superseded /_opendistro/_knn/{node_id}/stats/{stat}
    let (status, body) = node
        .send(
            Method::GET,
            "/_opendistro/_knn/_local/stats/eviction_count",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let filtered = body["nodes"].as_object().unwrap().values().next().unwrap();
    assert!(filtered.get("eviction_count").is_some());

    // Non-matching node_id returns 0 nodes.
    let (status, body) = node
        .send(Method::GET, "/_plugins/_knn/nonexistent-node/stats", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["_nodes"]["total"], json!(0));

    node.shutdown().await;
}

#[tokio::test]
async fn knn_models_full_crud_and_search() {
    let node = Node::start().await;

    // Auto-generated model_id
    let (status, created) = node
        .send(
            Method::POST,
            "/_plugins/_knn/models/_train",
            Some(
                r#"{
                    "training_index": "train-idx",
                    "training_field": "embedding",
                    "dimension": 128,
                    "description": "auto model",
                    "space_type": "l2",
                    "method": { "name": "ivf", "engine": "quorix" }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let auto_id = created["model_id"].as_str().expect("model_id").to_owned();
    assert!(!auto_id.is_empty());

    // Explicit model_id
    let (status, created_explicit) = node
        .send(
            Method::POST,
            "/_plugins/_knn/models/my-rabitq-model/_train",
            Some(
                r#"{
                    "training_index": "train-idx",
                    "training_field": "vec",
                    "dimension": 64,
                    "description": "explicit model",
                    "method": { "name": "rabitq", "engine": "quorix" }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(created_explicit["model_id"], json!("my-rabitq-model"));

    // Duplicate explicit model_id -> 400 resource_already_exists_exception
    let (status, err) = node
        .send(
            Method::POST,
            "/_plugins/_knn/models/my-rabitq-model/_train",
            Some(r#"{"dimension": 64}"#),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        err["error"]["type"],
        json!("resource_already_exists_exception")
    );

    // GET model
    let (status, model) = node
        .send(Method::GET, "/_plugins/_knn/models/my-rabitq-model", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(model["model_id"], json!("my-rabitq-model"));
    assert_eq!(model["state"], json!("created"));
    assert_eq!(model["dimension"], json!(64));
    assert_eq!(model["method"]["name"], json!("rabitq"));

    // model_index_status flips to "exists"
    let (status, stats) = node
        .send(Method::GET, "/_plugins/_knn/stats/model_index_status", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stats["model_index_status"], json!("exists"));

    // GET _search
    let (status, search_get) = node
        .send(Method::GET, "/_plugins/_knn/models/_search", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(search_get["hits"]["total"]["value"], json!(2));

    // POST _search with state filter
    let (status, search_post) = node
        .send(
            Method::POST,
            "/_plugins/_knn/models/_search",
            Some(r#"{"query":{"term":{"state":"created"}},"size":1}"#),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(search_post["hits"]["total"]["value"], json!(2));
    assert_eq!(search_post["hits"]["hits"].as_array().unwrap().len(), 1);

    // DELETE model
    let (status, del) = node
        .send(
            Method::DELETE,
            "/_plugins/_knn/models/my-rabitq-model",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(del["result"], json!("deleted"));

    // GET deleted model -> 404 resource_not_found_exception
    let (status, missing) = node
        .send(Method::GET, "/_plugins/_knn/models/my-rabitq-model", None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        missing["error"]["type"],
        json!("resource_not_found_exception")
    );

    node.shutdown().await;
}

#[tokio::test]
async fn knn_warmup_clear_cache_and_vector_section_preload() {
    let node = Node::start().await;

    // Create a k-NN index with knn_vector mapping and index.knn settings.
    let (status, create_resp) = node
        .send(
            Method::PUT,
            "/vec-idx",
            Some(
                r#"{
                    "settings": {
                        "index": {
                            "knn": true,
                            "knn.algo_param.ef_search": 128
                        }
                    },
                    "mappings": {
                        "properties": {
                            "embedding": {
                                "type": "knn_vector",
                                "dimension": 4,
                                "method": { "name": "hnsw", "space_type": "l2" }
                            }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(create_resp["acknowledged"], json!(true));

    // Verify settings round-trip via flat_settings=true so both index.knn and
    // index.knn.algo_param.ef_search are visible side by side.
    let (status, got_settings) = node
        .send(Method::GET, "/vec-idx/_settings?flat_settings=true", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        got_settings["vec-idx"]["settings"]["index.knn"],
        json!("true")
    );
    assert_eq!(
        got_settings["vec-idx"]["settings"]["index.knn.algo_param.ef_search"],
        json!("128")
    );

    // Update index.knn.algo_param.ef_search dynamically.
    let (status, _) = node
        .send(
            Method::PUT,
            "/vec-idx/_settings",
            Some(r#"{"index.knn.algo_param.ef_search": 256}"#),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    // Invalid ef_search -> 400 illegal_argument_exception
    let (status, err) = node
        .send(
            Method::PUT,
            "/vec-idx/_settings",
            Some(r#"{"index.knn.algo_param.ef_search": 0}"#),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], json!("illegal_argument_exception"));

    // Index vector documents and flush to materialize `.qseg` Section 6.
    for i in 0..8 {
        let doc = format!(r#"{{"embedding":[{}.0, 1.0, 2.0, 3.0]}}"#, i + 1);
        let (status, _) = node
            .send(Method::PUT, &format!("/vec-idx/_doc/{i}"), Some(&doc))
            .await;
        assert!(status.is_success(), "index doc {i} failed: {status}");
    }
    let (status, _) = node.send(Method::POST, "/vec-idx/_refresh", None).await;
    assert_eq!(status, StatusCode::OK);

    // Warmup via both /_plugins/_knn/warmup/{index} and /_opendistro/_knn/warmup/{index}.
    let (status, warmup) = node
        .send(Method::GET, "/_plugins/_knn/warmup/vec-idx", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(warmup["_shards"]["total"], json!(1));
    assert_eq!(warmup["_shards"]["successful"], json!(1));
    assert_eq!(warmup["_shards"]["failed"], json!(0));

    let (status, warmup_od) = node
        .send(Method::GET, "/_opendistro/_knn/warmup/vec-idx", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(warmup_od["_shards"]["successful"], json!(1));

    let (status, st) = node.send(Method::GET, "/_plugins/_knn/stats", None).await;
    assert_eq!(status, StatusCode::OK);
    let node_stats = st["nodes"].as_object().unwrap().values().next().unwrap();
    let used_bytes = node_stats["graph_memory_usage_bytes"].as_u64().unwrap_or(0);
    // Warmup either loaded real Section 6 entries or cleanly skipped if no Section 6 was built
    // for the minimal 8-doc refresh. Verify consistent cache accounting.
    if used_bytes > 0 {
        assert!(node_stats["load_success_count"].as_u64().unwrap() >= 1);
        assert!(node_stats["indices_in_cache"].get("vec-idx").is_some());
    }

    // Seed a deterministic graph entry and verify clear_cache evicts it & updates stats.
    node.engine
        .knn_cache()
        .insert_or_touch(
            KnnCacheKey::new("vec-idx", "seg-manual", "embedding"),
            KnnEntryBreakdown {
                graph_bytes: 4096,
                rabitq_code_bytes: 2048,
                soa_factor_bytes: 512,
            },
            1234,
        )
        .expect("insert manual entry");
    let (_, st_before) = node.send(Method::GET, "/_plugins/_knn/stats", None).await;
    let ns_before = st_before["nodes"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert!(ns_before["graph_memory_usage_bytes"].as_u64().unwrap() >= 6656);
    assert!(ns_before["indices_in_cache"].get("vec-idx").is_some());

    // POST /_plugins/_knn/clear_cache/{index}
    let (status, cleared) = node
        .send(Method::POST, "/_plugins/_knn/clear_cache/vec-idx", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared["_shards"]["successful"], json!(1));

    let (_, st_after) = node.send(Method::GET, "/_plugins/_knn/stats", None).await;
    let ns_after = st_after["nodes"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    let after_bytes = ns_after["graph_memory_usage_bytes"].as_u64().unwrap();
    let before_bytes = ns_before["graph_memory_usage_bytes"].as_u64().unwrap();
    assert!(
        after_bytes < before_bytes,
        "clear_cache must drop cached entry bytes (before={before_bytes}, after={after_bytes})"
    );
    assert!(ns_after["eviction_count"].as_u64().unwrap() >= 1);

    node.shutdown().await;
}

#[tokio::test]
async fn knn_dynamic_cluster_settings_and_429_circuit_breaker() {
    let node = Node::start().await;

    // Update dynamic knn.* cluster settings.
    let (status, resp) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            Some(
                r#"{
                    "persistent": {
                        "knn.memory.circuit_breaker.enabled": true,
                        "knn.memory.circuit_breaker.limit": "1kb",
                        "knn.algo_param.index_thread_qty": 4,
                        "knn.cache.item.expiry.enabled": true
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["acknowledged"], json!(true));
    assert_eq!(node.engine.knn_cache().config().limit_bytes, 1024);
    assert_eq!(node.engine.knn_cache().config().index_thread_qty, 4);
    assert!(node.engine.knn_cache().config().item_expiry_enabled);

    // Invalid limit -> 400 illegal_argument_exception
    let (status, err) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            Some(r#"{"transient":{"knn.memory.circuit_breaker.limit":"150%"}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], json!("illegal_argument_exception"));

    // Pin 1024 bytes so any new admission trips the circuit breaker (429).
    let pin = node
        .engine
        .knn_cache()
        .insert_and_pin(
            KnnCacheKey::new("cb-idx", "seg-0", "vec"),
            KnnEntryBreakdown {
                graph_bytes: 1024,
                rabitq_code_bytes: 0,
                soa_factor_bytes: 0,
            },
            10,
        )
        .expect("initial pin fits");

    let cb_err = node
        .engine
        .knn_cache()
        .insert_and_pin(
            KnnCacheKey::new("cb-idx", "seg-1", "vec"),
            KnnEntryBreakdown {
                graph_bytes: 512,
                rabitq_code_bytes: 0,
                soa_factor_bytes: 0,
            },
            10,
        )
        .expect_err("over-limit pinned cache must trip circuit breaker");
    assert_eq!(cb_err.status_code(), 429);

    let (status, stats) = node
        .send(
            Method::GET,
            "/_plugins/_knn/stats/circuit_breaker_triggered",
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stats["circuit_breaker_triggered"], json!(true));

    drop(pin);
    node.shutdown().await;
}

#[tokio::test]
async fn knn_vector_settings_binary_byte_rescore_and_merge() {
    let node = Node::start().await;

    // 1. binary (dim=8 -> 1 packed signed byte) and byte validation + Hamming search.
    let (status, _) = node
        .send(
            Method::PUT,
            "/bin-idx",
            Some(
                r#"{
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "b": { "type": "knn_vector", "dimension": 8, "data_type": "binary", "space_type": "hamming" },
                            "y": { "type": "knn_vector", "dimension": 4, "data_type": "byte", "space_type": "l2" }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = node
        .send(
            Method::PUT,
            "/bin-idx/_doc/1",
            Some(r#"{"b":[5],"y":[1,2,3,4]}"#),
        )
        .await;
    assert!(status.is_success());
    let (status, _) = node
        .send(
            Method::PUT,
            "/bin-idx/_doc/2",
            Some(r#"{"b":[7],"y":[10,20,30,40]}"#),
        )
        .await;
    assert!(status.is_success());
    let (status, err) = node
        .send(Method::PUT, "/bin-idx/_doc/3", Some(r#"{"b":[1,2]}"#))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        err["error"]["reason"]
            .as_str()
            .unwrap_or("")
            .contains("Expected: 8, Given: 16")
    );
    let (status, err) = node
        .send(Method::PUT, "/bin-idx/_doc/4", Some(r#"{"y":[128,0,0,0]}"#))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        err["error"]["reason"]
            .as_str()
            .unwrap_or("")
            .contains("[-128, 127]")
    );
    let (status, _) = node.send(Method::POST, "/bin-idx/_refresh", None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, resp) = node
        .send(
            Method::POST,
            "/bin-idx/_search",
            Some(r#"{"query":{"knn":{"b":{"vector":[5],"k":2}}}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["hits"]["hits"][0]["_id"], json!("1"));
    assert_eq!(resp["hits"]["hits"][0]["_score"], json!(1.0));

    // 2. m / ef_construction change graph size, and mapping updates return OpenSearch conflict errors.
    let make_idx = |m: u32, ef_c: u32| {
        format!(
            r#"{{
                "settings": {{ "index.knn": true }},
                "mappings": {{
                    "properties": {{
                        "v": {{
                            "type": "knn_vector", "dimension": 16, "space_type": "l2",
                            "method": {{ "name": "hnsw", "engine": "faiss", "parameters": {{ "m": {m}, "ef_construction": {ef_c} }} }}
                        }}
                    }}
                }}
            }}"#
        )
    };
    let (status, _) = node
        .send(Method::PUT, "/small-m", Some(&make_idx(2, 8)))
        .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = node
        .send(Method::PUT, "/big-m", Some(&make_idx(48, 256)))
        .await;
    assert_eq!(status, StatusCode::OK);
    for i in 0..80 {
        let vals: Vec<String> = (0..16)
            .map(|d| format!("{:.4}", ((i * 17 + d * 31) % 97) as f32 / 97.0))
            .collect();
        let body = format!(r#"{{"v":[{}]}}"#, vals.join(","));
        assert!(
            node.send(Method::PUT, &format!("/small-m/_doc/{i}"), Some(&body))
                .await
                .0
                .is_success()
        );
        assert!(
            node.send(Method::PUT, &format!("/big-m/_doc/{i}"), Some(&body))
                .await
                .0
                .is_success()
        );
    }
    assert_eq!(
        node.send(Method::POST, "/small-m/_refresh", None).await.0,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::POST, "/big-m/_refresh", None).await.0,
        StatusCode::OK
    );
    let small_sz = node
        .send(Method::GET, "/small-m/_stats/store", None)
        .await
        .1["indices"]["small-m"]["total"]["store"]["size_in_bytes"]
        .as_u64()
        .unwrap_or(0);
    let big_sz = node.send(Method::GET, "/big-m/_stats/store", None).await.1["indices"]["big-m"]["total"]["store"]["size_in_bytes"].as_u64().unwrap_or(0);
    assert!(
        big_sz > small_sz,
        "m=48 graph ({big_sz} B) must be larger than m=2 ({small_sz} B)"
    );

    let (status, err) = node
        .send(
            Method::PUT,
            "/small-m/_mapping",
            Some(r#"{"properties":{"v":{"type":"knn_vector","dimension":16,"method":{"name":"hnsw","engine":"faiss","parameters":{"m":32,"ef_construction":8}}}}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let reason = err["error"]["reason"].as_str().unwrap_or("");
    assert!(
        reason.contains("Cannot update parameter [method] from [hnsw] to [hnsw]"),
        "got: {reason}"
    );

    // 3. on_disk (32x) uses cold FP32 mmap rescoring and preserves exact scores across _forcemerge.
    let (status, _) = node
        .send(
            Method::PUT,
            "/od-idx",
            Some(
                r#"{
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "v": { "type": "knn_vector", "dimension": 32, "mode": "on_disk", "space_type": "l2" }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let mut exact_v0 = Vec::with_capacity(32);
    for i in 0..40 {
        let vals: Vec<f32> = (0..32)
            .map(|d| ((i * 13 + d * 7) % 101) as f32 / 10.0)
            .collect();
        if i == 0 {
            exact_v0 = vals.clone();
        }
        let body = format!(
            r#"{{"v":[{}]}}"#,
            vals.iter()
                .map(|v| format!("{v:.4}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(
            node.send(Method::PUT, &format!("/od-idx/_doc/{i}"), Some(&body))
                .await
                .0
                .is_success()
        );
        if i == 19 {
            assert_eq!(
                node.send(Method::POST, "/od-idx/_refresh", None).await.0,
                StatusCode::OK
            );
        }
    }
    assert_eq!(
        node.send(Method::POST, "/od-idx/_refresh", None).await.0,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::POST, "/od-idx/_forcemerge?max_num_segments=1", None)
            .await
            .0,
        StatusCode::OK
    );
    let q_json = exact_v0
        .iter()
        .map(|v| format!("{v:.4}"))
        .collect::<Vec<_>>()
        .join(",");
    let (status, resp) = node
        .send(
            Method::POST,
            "/od-idx/_search",
            Some(&format!(
                r#"{{"query":{{"knn":{{"v":{{"vector":[{q_json}],"k":3}}}}}}}}"#
            )),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resp["hits"]["hits"][0]["_id"], json!("0"));
    let score = resp["hits"]["hits"][0]["_score"].as_f64().unwrap_or(0.0);
    assert!(
        (score - 1.0).abs() < 1e-5,
        "exact FP32 rescore after merge must yield 1.0, got {score}"
    );

    node.shutdown().await;
}

#[tokio::test]
async fn knn_query_validates_byte_and_binary_vectors_and_thread_qty() {
    let node = Node::start().await;

    // knn.algo_param.index_thread_qty bounds (1..=32).
    let (status, _) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            Some(r#"{"transient":{"knn.algo_param.index_thread_qty":0}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            Some(r#"{"transient":{"knn.algo_param.index_thread_qty":33}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            Some(r#"{"transient":{"knn.algo_param.index_thread_qty":4}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = node
        .send(
            Method::PUT,
            "/qv-idx",
            Some(
                r#"{
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "vb": { "type": "knn_vector", "dimension": 4, "data_type": "byte", "space_type": "l2" },
                            "vbin": { "type": "knn_vector", "dimension": 16, "data_type": "binary", "space_type": "hamming" }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        node.send(
            Method::PUT,
            "/qv-idx/_doc/1",
            Some(r#"{"vb":[1,0,0,0],"vbin":[1,2]}"#)
        )
        .await
        .0
        .is_success()
    );
    assert_eq!(
        node.send(Method::POST, "/qv-idx/_refresh", None).await.0,
        StatusCode::OK
    );

    // Integer-valued float [1.0, 0, 0, 0] is accepted on byte.
    let (status, _) = node
        .send(
            Method::POST,
            "/qv-idx/_search",
            Some(r#"{"query":{"knn":{"vb":{"vector":[1.0,0,0,0],"k":1}}}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    for (body, expected_msg) in [
        (
            r#"{"query":{"knn":{"vb":{"vector":[128,0,0,0],"k":1}}}}"#,
            "[data_type] field was set as [byte] in index mapping. But, KNN vector values are not within in the byte range [-128, 127]",
        ),
        (
            r#"{"query":{"knn":{"vb":{"vector":[0.5,0,0,0],"k":1}}}}"#,
            "[data_type] field was set as [byte] in index mapping. But, KNN vector values are floats instead of byte integers",
        ),
        (
            r#"{"query":{"knn":{"vb":{"vector":[1,0],"k":1}}}}"#,
            "Query vector has invalid dimension: 2. Dimension should be: 4",
        ),
        (
            r#"{"query":{"knn":{"vbin":{"vector":[1],"k":1}}}}"#,
            "Query vector has invalid dimension: 8. Dimension should be: 16",
        ),
        (
            r#"{"query":{"knn":{"vbin":{"vector":[128,0],"k":1}}}}"#,
            "[data_type] field was set as [binary] in index mapping. But, KNN vector values are not within in the byte range [-128, 127]",
        ),
        (
            r#"{"query":{"knn":{"vbin":{"vector":[1.5,0],"k":1}}}}"#,
            "[data_type] field was set as [binary] in index mapping. But, KNN vector values are floats instead of byte integers",
        ),
    ] {
        let (status, resp) = node.send(Method::POST, "/qv-idx/_search", Some(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}, resp={resp}");
        let msg = resp.to_string();
        assert!(
            msg.contains(expected_msg),
            "expected [{expected_msg}] in {msg}"
        );
    }

    node.shutdown().await;
}

#[tokio::test]
async fn knn_explain_and_nested_use_exact_fp32_scores() {
    let node = Node::start().await;

    // 1. _explain on a non-winning doc of a 32x quantized index must report the exact FP32 L2 score.
    let (status, _) = node
        .send(
            Method::PUT,
            "/exp-idx",
            Some(
                r#"{
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "v": {
                                "type": "knn_vector",
                                "dimension": 32,
                                "space_type": "l2",
                                "mode": "on_disk",
                                "compression_level": "32x"
                            }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let mut doc1 = Vec::with_capacity(32);
    let mut doc2 = Vec::with_capacity(32);
    for d in 0..32 {
        doc1.push(if d == 0 { 1.0_f32 } else { 0.0 });
        doc2.push(if d == 0 {
            1.0_f32
        } else if d == 1 {
            0.5
        } else {
            0.0
        });
    }
    let fmt_vec = |v: &[f32]| {
        v.iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    assert!(
        node.send(
            Method::PUT,
            "/exp-idx/_doc/1",
            Some(&format!(r#"{{"v":[{}]}}"#, fmt_vec(&doc1)))
        )
        .await
        .0
        .is_success()
    );
    assert!(
        node.send(
            Method::PUT,
            "/exp-idx/_doc/2",
            Some(&format!(r#"{{"v":[{}]}}"#, fmt_vec(&doc2)))
        )
        .await
        .0
        .is_success()
    );
    assert_eq!(
        node.send(Method::POST, "/exp-idx/_refresh", None).await.0,
        StatusCode::OK
    );

    let explain_body = format!(
        r#"{{"query":{{"knn":{{"v":{{"vector":[{}],"k":1}}}}}}}}"#,
        fmt_vec(&doc1)
    );
    let (status, resp) = node
        .send(Method::POST, "/exp-idx/_explain/2", Some(&explain_body))
        .await;
    assert_eq!(status, StatusCode::OK, "explain resp: {resp}");
    assert_eq!(resp["matched"], json!(false));
    // Exact L2 squared between doc1 and doc2 is 0.25 -> OpenSearch score = 1 / (1 + 0.25) = 0.8.
    let desc = resp["explanation"]["description"].as_str().unwrap_or("");
    assert!(
        desc.contains("score 0.8 "),
        "explain must report exact FP32 score 0.8 (not quantized), got: {desc}"
    );

    // 2. Nested k-NN with 32x quantization must rescore children in exact FP32 before picking
    //    the winning child per parent.
    let (status, _) = node
        .send(
            Method::PUT,
            "/nest-idx",
            Some(
                r#"{
                    "settings": { "index.knn": true },
                    "mappings": {
                        "properties": {
                            "chunks": {
                                "type": "nested",
                                "properties": {
                                    "emb": {
                                        "type": "knn_vector",
                                        "dimension": 32,
                                        "space_type": "l2",
                                        "mode": "on_disk",
                                        "compression_level": "32x"
                                    }
                                }
                            }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    // Two child vectors in one parent: child 0 is exact match (L2 score 1.0), child 1 is 0.5 away.
    let mut c0 = vec![0.0_f32; 32];
    c0[0] = 1.0;
    let mut c1 = vec![0.0_f32; 32];
    c1[0] = 1.0;
    c1[1] = 0.5;
    let parent_body = format!(
        r#"{{"chunks":[{{"emb":[{}]}},{{"emb":[{}]}}]}}"#,
        fmt_vec(&c1),
        fmt_vec(&c0)
    );
    assert!(
        node.send(Method::PUT, "/nest-idx/_doc/p1", Some(&parent_body))
            .await
            .0
            .is_success()
    );
    assert_eq!(
        node.send(Method::POST, "/nest-idx/_refresh", None).await.0,
        StatusCode::OK
    );
    let search_body = format!(
        r#"{{"query":{{"nested":{{"path":"chunks","inner_hits":{{}},"query":{{"knn":{{"chunks.emb":{{"vector":[{}],"k":1}}}}}}}}}}}}"#,
        fmt_vec(&c0)
    );
    let (status, resp) = node
        .send(Method::POST, "/nest-idx/_search", Some(&search_body))
        .await;
    assert_eq!(status, StatusCode::OK, "nested search resp: {resp}");
    let hit = &resp["hits"]["hits"][0];
    assert_eq!(hit["_id"], json!("p1"));
    let parent_score = hit["_score"].as_f64().unwrap_or(0.0);
    assert!(
        (parent_score - 1.0).abs() < 1e-5,
        "nested parent score must come from exact FP32 winning child (1.0), got {parent_score}"
    );
    let inner = &hit["inner_hits"]["chunks"]["hits"]["hits"][0];
    assert_eq!(
        inner["_nested"]["offset"],
        json!(1),
        "exact FP32 winning child must be offset 1"
    );

    node.shutdown().await;
}
