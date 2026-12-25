//! End-to-end HTTP integration tests for OpenSearch 3.10.1 `search_pipeline`:
//! - All 4 `search_pipeline` CRUD routes: `PUT`, `GET`, `GET /{id}`, `DELETE`
//!   (including wildcard/CSV matching, `404` on missing id, `400` on invalid config)
//! - `_search` with `hybrid` query + `normalization-processor` (Min-Max & L2 with weights)
//!   and `score-ranker-processor` (RRF) matching exact fused scores (`< 1e-5`)
//! - `request_processors` (`filter_query`) and `response_processors`
//!   (`rename_field`, `truncate_hits`, `collapse`)
//! - `index.search.default_pipeline` auto-application AND `?search_pipeline=_none` bypass
//! - `?verbose_pipeline=true` and `profile: true` execution telemetry.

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
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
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
    handle: Option<ServerHandle>,
}

impl Node {
    async fn start() -> Self {
        let engine = SingleNodeEngine::new().expect("engine");
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
        let handle = server.start(handler);
        Self {
            addr,
            handle: Some(handle),
        }
    }

    async fn send(&self, method: Method, uri: &str, body: &str) -> (StatusCode, Value) {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut req = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "127.0.0.1")
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("request");
        if !body.is_empty() {
            req.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        let json: Value = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("invalid JSON from {uri} ({status}): {e}: {:?}", bytes));
        (status, json)
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

fn assert_approx(actual: f64, expected: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff < 1e-5,
        "expected {expected:.8}, got {actual:.8} (diff={diff:.8})"
    );
}

#[tokio::test]
async fn search_pipeline_crud_four_ops_and_errors() {
    let node = Node::start().await;

    // GET missing -> 404 {}
    let (st, err) = node
        .send(Method::GET, "/_search/pipeline/missing", "")
        .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(err, serde_json::json!({}));

    // DELETE missing -> 404
    let (st, err) = node
        .send(Method::DELETE, "/_search/pipeline/missing", "")
        .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(err["error"]["type"], "resource_not_found_exception");

    // PUT invalid processor config -> 400
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/bad",
            r#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"invalid"}}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // PUT valid pipelines
    let (st, body) = node
        .send(
            Method::PUT,
            "/_search/pipeline/p-alpha",
            r#"{"description":"alpha","phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"min_max"},"combination":{"technique":"arithmetic_mean","parameters":{"weights":[0.7,0.3]}}}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["acknowledged"], true);

    let (st, body) = node
        .send(
            Method::PUT,
            "/_search/pipeline/p-beta",
            r#"{"description":"beta","phase_results_processors":[{"score-ranker-processor":{"combination":{"technique":"rrf","rank_constant":60}}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["acknowledged"], true);

    // GET all
    let (st, all) = node.send(Method::GET, "/_search/pipeline", "").await;
    assert_eq!(st, StatusCode::OK);
    assert!(all.get("p-alpha").is_some());
    assert!(all.get("p-beta").is_some());

    // GET by explicit id
    let (st, one) = node
        .send(Method::GET, "/_search/pipeline/p-alpha", "")
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(one["p-alpha"]["description"], "alpha");
    assert!(one.get("p-beta").is_none());

    // GET by wildcard
    let (st, wc) = node.send(Method::GET, "/_search/pipeline/p-*", "").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(wc.as_object().expect("obj").len(), 2);

    // DELETE existing
    let (st, del) = node
        .send(Method::DELETE, "/_search/pipeline/p-alpha", "")
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(del["acknowledged"], true);

    // GET deleted -> 404
    let (st, _) = node
        .send(Method::GET, "/_search/pipeline/p-alpha", "")
        .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    node.shutdown().await;
}

#[tokio::test]
async fn search_hybrid_with_normalization_l2_rrf_default_and_telemetry() {
    let node = Node::start().await;

    // Create index with mapping
    let (st, _) = node
        .send(
            Method::PUT,
            "/articles",
            r#"{
                "mappings": {
                    "properties": {
                        "title": { "type": "text" },
                        "body": { "type": "text" },
                        "category": { "type": "keyword" }
                    }
                }
            }"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Index 4 docs with distinct lexical ranks for title vs body queries
    let docs = [
        (
            "1",
            r#"{"title":"rust rust fast","body":"db","category":"tech"}"#,
        ),
        (
            "2",
            r#"{"title":"rust fast","body":"vector vector","category":"tech"}"#,
        ),
        (
            "3",
            r#"{"title":"guide","body":"vector","category":"books"}"#,
        ),
        (
            "4",
            r#"{"title":"rust","body":"vector vector vector","category":"books"}"#,
        ),
    ];
    for (id, doc) in docs {
        let (st, _) = node
            .send(Method::PUT, &format!("/articles/_doc/{id}"), doc)
            .await;
        assert_eq!(st, StatusCode::CREATED);
    }
    let (st, _) = node.send(Method::POST, "/articles/_refresh", "").await;
    assert_eq!(st, StatusCode::OK);

    let hybrid_query = r#"{
        "size": 10,
        "query": {
            "hybrid": {
                "queries": [
                    { "term": { "title": "rust" } },
                    { "term": { "body": "vector" } }
                ]
            }
        }
    }"#;

    // Collect raw sub-query scores to compute exact expected fused scores
    let (_, r1) = node
        .send(
            Method::POST,
            "/articles/_search",
            r#"{"size":10,"query":{"term":{"title":"rust"}}}"#,
        )
        .await;
    let (_, r2) = node
        .send(
            Method::POST,
            "/articles/_search",
            r#"{"size":10,"query":{"term":{"body":"vector"}}}"#,
        )
        .await;
    let q1_hits: Vec<(String, f64)> = r1["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| {
            (
                h["_id"].as_str().unwrap().to_owned(),
                h["_score"].as_f64().unwrap(),
            )
        })
        .collect();
    let q2_hits: Vec<(String, f64)> = r2["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| {
            (
                h["_id"].as_str().unwrap().to_owned(),
                h["_score"].as_f64().unwrap(),
            )
        })
        .collect();

    // 1. Register Min-Max normalization pipeline with weights [0.7, 0.3]
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/minmax-pipe",
            r#"{
                "phase_results_processors": [
                    {
                        "normalization-processor": {
                            "tag": "mm",
                            "normalization": { "technique": "min_max" },
                            "combination": {
                                "technique": "arithmetic_mean",
                                "parameters": { "weights": [0.7, 0.3] }
                            }
                        }
                    }
                ]
            }"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let (st, res_mm) = node
        .send(
            Method::POST,
            "/articles/_search?search_pipeline=minmax-pipe&verbose_pipeline=true",
            hybrid_query,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    // Verify telemetry is attached
    assert_eq!(
        res_mm["ext"]["search_pipeline"]["pipeline_id"],
        "minmax-pipe"
    );
    let proc_results = res_mm["ext"]["search_pipeline"]["processor_results"]
        .as_array()
        .expect("processor_results");
    assert_eq!(proc_results.len(), 1);
    assert_eq!(proc_results[0]["processor_type"], "normalization-processor");
    assert_eq!(proc_results[0]["tag"], "mm");
    assert_eq!(proc_results[0]["status"], "success");

    // Compute exact expected Min-Max weighted arithmetic mean (OpenSearch 3.10.1 MIN_SCORE = 0.001f)
    let mm_norm = |hits: &[(String, f64)]| {
        let min = hits.iter().map(|(_, s)| *s as f32).fold(f32::MAX, f32::min);
        let max = hits
            .iter()
            .map(|(_, s)| *s as f32)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut map = std::collections::BTreeMap::new();
        for (id, s) in hits {
            let norm = (*s as f32 - min) / (max - min);
            let floored = if norm == 0.0_f32 { 0.001_f32 } else { norm };
            map.insert(id.clone(), f64::from(floored));
        }
        map
    };
    let n1 = mm_norm(&q1_hits);
    let n2 = mm_norm(&q2_hits);
    for h in res_mm["hits"]["hits"].as_array().unwrap() {
        let id = h["_id"].as_str().unwrap();
        let expected =
            0.7 * n1.get(id).copied().unwrap_or(0.0) + 0.3 * n2.get(id).copied().unwrap_or(0.0);
        assert_approx(h["_score"].as_f64().unwrap(), expected);
    }

    // 2. Register L2 normalization pipeline with weights [0.5, 0.5]
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/l2-pipe",
            r#"{
                "phase_results_processors": [
                    {
                        "normalization-processor": {
                            "normalization": { "technique": "l2" },
                            "combination": {
                                "technique": "arithmetic_mean",
                                "parameters": { "weights": [0.5, 0.5] }
                            }
                        }
                    }
                ]
            }"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, res_l2) = node
        .send(
            Method::POST,
            "/articles/_search?search_pipeline=l2-pipe",
            hybrid_query,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    // No telemetry without verbose_pipeline / profile
    assert!(res_l2.get("ext").is_none());

    let l2_norm = |hits: &[(String, f64)]| {
        let norm = hits.iter().map(|(_, s)| s * s).sum::<f64>().sqrt();
        let mut map = std::collections::BTreeMap::new();
        for (id, s) in hits {
            map.insert(id.clone(), s / norm);
        }
        map
    };
    let l1 = l2_norm(&q1_hits);
    let l2 = l2_norm(&q2_hits);
    for h in res_l2["hits"]["hits"].as_array().unwrap() {
        let id = h["_id"].as_str().unwrap();
        let expected =
            0.5 * l1.get(id).copied().unwrap_or(0.0) + 0.5 * l2.get(id).copied().unwrap_or(0.0);
        assert_approx(h["_score"].as_f64().unwrap(), expected);
    }

    // 3. Register RRF pipeline (`score-ranker-processor`) and test `profile: true`
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/rrf-pipe",
            r#"{
                "phase_results_processors": [
                    {
                        "score-ranker-processor": {
                            "combination": {
                                "technique": "rrf",
                                "rank_constant": 60,
                                "parameters": {
                                    "weights": [0.6, 0.4]
                                }
                            }
                        }
                    }
                ]
            }"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, res_rrf) = node
        .send(
            Method::POST,
            "/articles/_search?search_pipeline=rrf-pipe",
            r#"{
                "profile": true,
                "size": 10,
                "query": {
                    "hybrid": {
                        "queries": [
                            { "term": { "title": "rust" } },
                            { "term": { "body": "vector" } }
                        ]
                    }
                }
            }"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(res_rrf["ext"]["search_pipeline"]["pipeline_id"], "rrf-pipe");

    let mut rrf_expected = std::collections::BTreeMap::<String, f64>::new();
    for (rank, (id, _)) in q1_hits.iter().enumerate() {
        *rrf_expected.entry(id.clone()).or_insert(0.0) += 0.6 / (60.0 + (rank + 1) as f64);
    }
    for (rank, (id, _)) in q2_hits.iter().enumerate() {
        *rrf_expected.entry(id.clone()).or_insert(0.0) += 0.4 / (60.0 + (rank + 1) as f64);
    }
    for h in res_rrf["hits"]["hits"].as_array().unwrap() {
        let id = h["_id"].as_str().unwrap();
        assert_approx(h["_score"].as_f64().unwrap(), rrf_expected[id]);
    }

    // 4. Request + Response processors (`filter_query`, `rename_field`, `collapse`, `truncate_hits`)
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/transform-pipe",
            r#"{
                "request_processors": [
                    { "filter_query": { "filter": { "term": { "category": "tech" } } } }
                ],
                "response_processors": [
                    { "rename_field": { "field": "title", "target_field": "heading", "ignore_missing": true } },
                    { "collapse": { "field": "category" } },
                    { "truncate_hits": { "size": 1 } }
                ]
            }"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Set as `index.search.default_pipeline`
    let (st, _) = node
        .send(
            Method::PUT,
            "/articles/_settings",
            r#"{"index":{"search":{"default_pipeline":"transform-pipe"}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Default pipeline applies automatically
    let (st, def_res) = node
        .send(
            Method::POST,
            "/articles/_search",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let hits = def_res["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["_source"]["category"], "tech");
    assert!(hits[0]["_source"].get("heading").is_some());
    assert!(hits[0]["_source"].get("title").is_none());

    // `?search_pipeline=_none` explicitly bypasses `index.search.default_pipeline`
    let (st, bypass_res) = node
        .send(
            Method::POST,
            "/articles/_search?search_pipeline=_none",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let bypass_hits = bypass_res["hits"]["hits"].as_array().unwrap();
    assert_eq!(bypass_hits.len(), 4);
    assert!(bypass_hits[0]["_source"].get("title").is_some());

    // Unknown `?search_pipeline=` -> 400 illegal_argument_exception
    let (st, err) = node
        .send(
            Method::POST,
            "/articles/_search?search_pipeline=does-not-exist",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["type"], "illegal_argument_exception");
    assert_eq!(
        err["error"]["reason"],
        "Pipeline does-not-exist is not defined"
    );

    node.shutdown().await;
}

struct RecordingRerankProvider {
    queries: std::sync::Mutex<Vec<(String, Vec<String>)>>,
}

impl quorix_search::NeuralInferenceProvider for RecordingRerankProvider {
    fn embed_dense(
        &self,
        _model_id: &str,
        _texts: &[String],
    ) -> quorix_common::QuorixResult<Vec<Vec<f32>>> {
        unimplemented!()
    }
    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> quorix_common::QuorixResult<Vec<f32>> {
        unimplemented!()
    }
    fn encode_sparse(
        &self,
        _model_id: &str,
        _texts: &[String],
    ) -> quorix_common::QuorixResult<Vec<std::collections::HashMap<String, f32>>> {
        unimplemented!()
    }
    fn rerank(
        &self,
        _model_id: &str,
        query: &str,
        documents: &[String],
    ) -> quorix_common::QuorixResult<Vec<f32>> {
        self.queries
            .lock()
            .unwrap()
            .push((query.to_owned(), documents.to_vec()));
        Ok(documents
            .iter()
            .enumerate()
            .map(|(i, _)| 0.1 + 0.3 * (i as f32))
            .collect())
    }
    fn generate_rag(
        &self,
        _model_id: &str,
        _prompt: &str,
        _context_docs: &[String],
    ) -> quorix_common::QuorixResult<String> {
        unimplemented!()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rerank_ext_by_field_msearch_scroll_and_pit() {
    let provider = Arc::new(RecordingRerankProvider {
        queries: std::sync::Mutex::new(Vec::new()),
    });
    let engine = SingleNodeEngine::new().expect("engine");
    engine.set_neural_provider(provider.clone());
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let handle = server.start(Arc::new(UnifiedHttpHandler::new(engine, info)));
    let node = Node {
        addr,
        handle: Some(handle),
    };

    let (st, _) = node
        .send(
            Method::PUT,
            "/rr",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    for (id, body) in [
        ("1", r#"{"title":"alpha","rank":2.0}"#),
        ("2", r#"{"title":"beta","rank":9.0}"#),
        ("3", r#"{"title":"gamma","rank":"5.0"}"#),
    ] {
        let path = if id == "3" {
            "/rr/_doc/3?refresh=true".to_owned()
        } else {
            format!("/rr/_doc/{id}")
        };
        let (st, _) = node.send(Method::PUT, &path, body).await;
        assert_eq!(st, StatusCode::CREATED);
    }

    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/rr_bf",
            r#"{"response_processors":[{"rerank":{"by_field":{"target_field":"rank","remove_target_field":true,"keep_previous_score":true}}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/_search/pipeline/rr_ml",
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m1"},"context":{"document_fields":["title"]}}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // by_field reorders, updates max_score, keeps previous_score, removes target_field.
    let (st, bf) = node
        .send(
            Method::POST,
            "/rr/_search?search_pipeline=rr_bf",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{bf}");
    assert_eq!(bf["hits"]["max_score"], 9.0);
    assert_eq!(bf["hits"]["hits"][0]["_id"], "2");
    assert_eq!(bf["hits"]["hits"][1]["_id"], "3");
    assert_eq!(bf["hits"]["hits"][2]["_id"], "1");
    assert_eq!(bf["hits"]["hits"][0]["_source"]["previous_score"], 1.0);
    assert!(bf["hits"]["hits"][0]["_source"].get("rank").is_none());

    // Non-object ext.rerank refused at 400 parsing_exception.
    let (st, bad_ext) = node
        .send(
            Method::POST,
            "/rr/_search?search_pipeline=rr_ml",
            r#"{"query":{"match_all":{}},"ext":{"rerank":"nope"}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{bad_ext}");
    assert_eq!(bad_ext["error"]["type"], "parsing_exception");

    // Missing ext returns 500 null_pointer_exception.
    let (st, missing_ext) = node
        .send(
            Method::POST,
            "/rr/_search?search_pipeline=rr_ml",
            r#"{"query":{"match":{"title":"alpha"}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{missing_ext}");
    assert_eq!(missing_ext["error"]["type"], "null_pointer_exception");

    // query_text_path works with shorthand match query.
    let (st, qp) = node
        .send(
            Method::POST,
            "/rr/_search?search_pipeline=rr_ml",
            r#"{"query":{"match":{"title":"alpha"}},"ext":{"rerank":{"query_context":{"query_text_path":"query.match.title.query"}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{qp}");
    assert_eq!(provider.queries.lock().unwrap().last().unwrap().0, "alpha");

    // _msearch with ext.rerank.
    let ndjson = "{\"index\":\"rr\"}\n{\"search_pipeline\":\"rr_ml\",\"query\":{\"match_all\":{}},\"ext\":{\"rerank\":{\"query_context\":{\"query_text\":\"ms\"}}}}\n";
    let stream = TcpStream::connect(node.addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(Method::POST)
        .uri("/_msearch")
        .header("host", "127.0.0.1")
        .header(
            CONTENT_TYPE,
            HeaderValue::from_static("application/x-ndjson"),
        )
        .body(FullBytesBody::new(Bytes::from_static(ndjson.as_bytes())))
        .expect("msearch req");
    let resp = sender.send_request(req).await.expect("msearch send");
    assert_eq!(resp.status(), StatusCode::OK);
    let ms_bytes = read_response_bytes(resp.into_body()).await;
    let ms: Value = serde_json::from_slice(&ms_bytes).expect("msearch json");
    assert_eq!(ms["responses"][0]["hits"]["hits"][0]["_id"], "3", "{ms}");
    assert_eq!(provider.queries.lock().unwrap().last().unwrap().0, "ms");

    // scroll page 1 reranks (1 call); page 2 does not re-run rerank (0 extra calls).
    provider.queries.lock().unwrap().clear();
    let (st, sc1) = node
        .send(
            Method::POST,
            "/rr/_search?scroll=1m&search_pipeline=rr_ml",
            r#"{"size":2,"query":{"match_all":{}},"ext":{"rerank":{"query_context":{"query_text":"sc"}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{sc1}");
    assert_eq!(provider.queries.lock().unwrap().len(), 1);
    let scroll_id = sc1["_scroll_id"].as_str().expect("scroll_id");
    let (st, sc2) = node
        .send(
            Method::POST,
            "/_search/scroll",
            &serde_json::json!({"scroll": "1m", "scroll_id": scroll_id}).to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{sc2}");
    assert_eq!(provider.queries.lock().unwrap().len(), 1);
    assert_eq!(sc2["hits"]["hits"][0]["_score"], 1.0);

    // PIT search with ext.rerank.
    let (st, pit) = node
        .send(Method::POST, "/rr/_search/point_in_time?keep_alive=1m", "")
        .await;
    assert_eq!(st, StatusCode::OK, "{pit}");
    let pit_id = pit["pit_id"].as_str().expect("pit_id");
    let (st, pr) = node
        .send(
            Method::POST,
            "/_search?search_pipeline=rr_ml",
            &serde_json::json!({
                "pit": { "id": pit_id, "keep_alive": "1m" },
                "query": { "match_all": {} },
                "ext": { "rerank": { "query_context": { "query_text": "pitq" } } }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{pr}");
    assert_eq!(provider.queries.lock().unwrap().last().unwrap().0, "pitq");
    assert_eq!(pr["hits"]["hits"][0]["_id"], "3");

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compat_108_gate_and_107_canonicalization_for_search_pipelines() {
    use quorix_common::{ClusterNode, ClusterStateDelta, HISTORY_PLACEMENT_VERSION, NodeId};

    let engine = SingleNodeEngine::new().expect("engine");
    // Simulate a rolling update with a 1.0.7 node lacking `compat_108`.
    engine
        .metadata_store()
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: ClusterNode {
                id: NodeId::new("node-107").expect("id"),
                raft_id: 2,
                name: "node-107".to_owned(),
                control_addr: "127.0.0.1:9301".to_owned(),
                data_addr: "127.0.0.1:9300".to_owned(),
                http_addr: "127.0.0.1:9200".to_owned(),
                roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
                version: "3.10.1".to_owned(),
                attributes: std::collections::BTreeMap::new(),
                present: true,
                placement_version: HISTORY_PLACEMENT_VERSION,
                process_id: String::new(),
            },
        })
        .expect("join 1.0.7 node");
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let handle = server.start(Arc::new(UnifiedHttpHandler::new(engine, info)));
    let node = Node {
        addr,
        handle: Some(handle),
    };

    for (name, body) in [
        (
            "rr-by-field",
            r#"{"response_processors":[{"rerank":{"by_field":{"target_field":"n","keep_previous_score":true}}}]}"#,
        ),
        (
            "rr-empty-model",
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"   "},"context":{"document_fields":["t"]}}}]}"#,
        ),
        (
            "norm-rrf",
            r#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"rrf"},"combination":{"technique":"arithmetic_mean"}}}]}"#,
        ),
        (
            "z-bad-lb",
            r#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"z_score","parameters":{"lower_bounds":"nope"}}}}]}"#,
        ),
    ] {
        let (st, resp) = node
            .send(Method::PUT, &format!("/_search/pipeline/{name}"), body)
            .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{name}: {resp}");
        assert!(
            resp.to_string().contains(quorix_common::COMPAT_108_ATTR),
            "{name}: {resp}"
        );
    }

    // Forms that 1.0.7 reads cleanly (or after safe canonicalization) are accepted.
    let (st, resp) = node
        .send(
            Method::PUT,
            "/_search/pipeline/norm-defaults",
            r#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"parameters":{"lower_bounds":[{"mode":"clip","min_score":"0.2"}]}},"combination":{}}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    let (st, got) = node
        .send(Method::GET, "/_search/pipeline/norm-defaults", "")
        .await;
    assert_eq!(st, StatusCode::OK, "{got}");
    let norm = &got["norm-defaults"]["phase_results_processors"][0]["normalization-processor"];
    assert_eq!(norm["normalization"]["technique"], "min_max");
    assert_eq!(norm["combination"]["technique"], "arithmetic_mean");
    assert!(norm["normalization"]["parameters"]["lower_bounds"][0]["min_score"].is_number());

    let (st, resp) = node
        .send(
            Method::PUT,
            "/_search/pipeline/rrf-defaults",
            r#"{"phase_results_processors":[{"score-ranker-processor":{}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    let (st, got) = node
        .send(Method::GET, "/_search/pipeline/rrf-defaults", "")
        .await;
    assert_eq!(st, StatusCode::OK, "{got}");
    assert_eq!(
        got["rrf-defaults"]["phase_results_processors"][0]["score-ranker-processor"]["combination"]
            ["technique"],
        "rrf"
    );

    node.shutdown().await;
}
