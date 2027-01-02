//! End-to-end HTTP integration tests for `neural` query execution, `hybrid(match + neural)`,
//! missing-provider `400 illegal_argument_exception`, search pipeline processor counters, and
//! all 4 OpenSearch 3.10.1 `_plugins/_neural` stats endpoints.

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
use quorix_query::DeterministicMockEmbeddingProvider;
use serde_json::Value;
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
    info: NodeHandshakeInfo,
    handle: ServerHandle,
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        let info = NodeHandshakeInfo::default();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info.clone()));
        let cfg = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let server = QuorixHttpServer::bind(cfg, breakers()).await.expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            info,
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
        let req_body = payload.map_or_else(FullBytesBody::empty, FullBytesBody::new);
        let mut req = Request::builder().method(method).uri(path);
        if body.is_some() {
            req = req.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let resp = sender
            .send_request(req.body(req_body).expect("request"))
            .await
            .expect("send");
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        let json: Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            panic!(
                "invalid json response ({e}): {}",
                String::from_utf8_lossy(&bytes)
            )
        });
        (status, json)
    }

    async fn shutdown(self) {
        self.handle.shutdown_and_wait().await.expect("shutdown");
    }
}

async fn setup_vector_index(node: &Node) {
    let (status, _) = node
        .send(
            Method::PUT,
            "/docs",
            Some(
                r#"{
                    "settings": { "index": { "knn": true } },
                    "mappings": {
                        "properties": {
                            "title": { "type": "text" },
                            "category": { "type": "keyword" },
                            "embedding": {
                                "type": "knn_vector",
                                "dimension": 3,
                                "space_type": "l2"
                            }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    let docs = [
        (
            "1",
            r#"{"title":"rust search engine","category":"systems","embedding":[1.0,0.0,0.0]}"#,
        ),
        (
            "2",
            r#"{"title":"vector neural retrieval","category":"ml","embedding":[0.0,1.0,0.0]}"#,
        ),
        (
            "3",
            r#"{"title":"distributed raft storage","category":"systems","embedding":[0.0,0.0,1.0]}"#,
        ),
    ];
    for (id, body) in docs {
        let (st, _) = node
            .send(Method::PUT, &format!("/docs/_doc/{id}"), Some(body))
            .await;
        assert!(st.is_success(), "index doc {id} failed: {st}");
    }
    let (st, _) = node.send(Method::POST, "/docs/_refresh", None).await;
    assert_eq!(st, StatusCode::OK);
}

#[tokio::test]
async fn neural_query_without_provider_returns_400() {
    let node = Node::start().await;
    setup_vector_index(&node).await;

    let (status, body) = node
        .send(
            Method::POST,
            "/docs/_search",
            Some(r#"{"query":{"neural":{"embedding":{"query_text":"alpha","k":2}}}}"#),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["type"], "illegal_argument_exception");

    node.shutdown().await;
}

#[tokio::test]
async fn neural_and_hybrid_search_plus_all_four_stats_endpoints() {
    let node = Node::start().await;
    setup_vector_index(&node).await;

    let provider = DeterministicMockEmbeddingProvider::new(3)
        .with_text_embedding(Some("m1"), "find systems", vec![1.0, 0.0, 0.0])
        .with_text_embedding(None, "find ml", vec![0.0, 1.0, 0.0]);
    node.engine.set_embedding_provider(Arc::new(provider));

    // 1. Standalone neural query hits doc 1 first.
    let (st, resp) = node
        .send(
            Method::POST,
            "/docs/_search",
            Some(
                r#"{
                    "query": {
                        "neural": {
                            "embedding": {
                                "query_text": "find systems",
                                "model_id": "m1",
                                "k": 2
                            }
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let hits = resp["hits"]["hits"].as_array().expect("hits array");
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["_id"], "1");

    // 2. Hybrid (match + neural) query with normalization-processor search pipeline.
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/norm_pipe",
            Some(
                r#"{
                    "phase_results_processors": [
                        {
                            "normalization-processor": {
                                "normalization": { "technique": "min_max" },
                                "combination": {
                                    "technique": "arithmetic_mean",
                                    "parameters": { "weights": [0.4, 0.6] }
                                }
                            }
                        }
                    ]
                }"#,
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let (st, hresp) = node
        .send(
            Method::POST,
            "/docs/_search?search_pipeline=norm_pipe",
            Some(
                r#"{
                    "query": {
                        "hybrid": {
                            "queries": [
                                { "match": { "title": "neural" } },
                                { "neural": { "embedding": { "query_text": "find ml", "k": 2 } } }
                            ]
                        }
                    }
                }"#,
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "hybrid search failed: {hresp}");
    let hhits = hresp["hits"]["hits"].as_array().expect("hybrid hits");
    assert!(!hhits.is_empty());
    assert_eq!(hhits[0]["_id"], "2");

    // 3. Score ranker processor pipeline increments score_ranker_processor_executions.
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/rrf_pipe",
            Some(
                r#"{
                    "phase_results_processors": [
                        {
                            "score-ranker-processor": {
                                "combination": { "technique": "rrf" }
                            }
                        }
                    ]
                }"#,
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::POST,
            "/docs/_search?search_pipeline=rrf_pipe",
            Some(r#"{"query":{"hybrid":{"queries":[{"match":{"title":"rust"}}]}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Endpoint 1: GET /_plugins/_neural/stats
    let (st, stats_all) = node
        .send(Method::GET, "/_plugins/_neural/stats", None)
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(stats_all["_nodes"]["total"], 1);
    assert_eq!(stats_all["_nodes"]["successful"], 1);
    assert_eq!(stats_all["_nodes"]["failed"], 0);
    let nid = &node.info.name;
    assert_eq!(stats_all["nodes"][nid]["neural_query_requests"], 2);
    assert_eq!(stats_all["nodes"][nid]["hybrid_query_requests"], 2);
    assert_eq!(
        stats_all["nodes"][nid]["normalization_processor_executions"],
        1
    );
    assert_eq!(
        stats_all["nodes"][nid]["score_ranker_processor_executions"],
        1
    );
    assert_eq!(stats_all["all_nodes"]["neural_query_requests"], 2);
    assert_eq!(stats_all["all_nodes"]["text_embedding_requests"], 2);

    // Endpoint 2: GET /_plugins/_neural/stats/{stat}
    let (st, stats_filtered) = node
        .send(
            Method::GET,
            "/_plugins/_neural/stats/neural_query_requests,hybrid_query_requests",
            None,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(stats_filtered["all_nodes"]["neural_query_requests"], 2);
    assert_eq!(stats_filtered["all_nodes"]["hybrid_query_requests"], 2);
    assert!(
        stats_filtered["all_nodes"]
            .get("neural_sparse_query_requests")
            .is_none()
    );

    // Endpoint 3: GET /_plugins/_neural/{node_id}/stats
    let (st, node_stats) = node
        .send(
            Method::GET,
            &format!("/_plugins/_neural/{nid}/stats?flat_stat_paths=true"),
            None,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let flat_key = format!("nodes.{nid}.neural_query_requests");
    assert_eq!(node_stats[&flat_key], 2);
    assert_eq!(node_stats["all_nodes.hybrid_query_requests"], 2);

    // Non-matching node_id returns 0 nodes.
    let (st, empty_node) = node
        .send(
            Method::GET,
            "/_plugins/_neural/nonexistent-node/stats",
            None,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(empty_node["_nodes"]["total"], 0);

    // Endpoint 4: GET /_plugins/_neural/{node_id}/stats/{stat}
    let (st, node_stat_one) = node
        .send(
            Method::GET,
            "/_plugins/_neural/_local/stats/neural_query_requests?include_metadata=true",
            None,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        node_stat_one["nodes"][nid]["neural_query_requests"]["value"],
        2
    );
    assert_eq!(
        node_stat_one["nodes"][nid]["neural_query_requests"]["stat_type"],
        "node_stat"
    );

    // Unknown stat returns 400.
    let (st, err) = node
        .send(Method::GET, "/_plugins/_neural/stats/does_not_exist", None)
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");

    node.shutdown().await;
}
