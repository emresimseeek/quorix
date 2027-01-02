//! End-to-end HTTP integration tests for built-in `bert-uncased` and `mbert-uncased` analyzers,
//! analyzer-backed `neural_sparse` queries on `rank_features` and `sparse_vector`,
//! `semantic_field_search_analyzer`, `_explain`, `_validate/query`, and OpenSearch 3.10.1 errors.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry, QuorixResult};
use quorix_http::{
    FullBytesBody, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_search::NeuralInferenceProvider;
use serde_json::{Value, json};
use tokio::net::TcpStream;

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
        let cfg = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(10));
        let server = QuorixHttpServer::bind(cfg, breakers).await.expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            handle,
        }
    }

    async fn send(&self, method: Method, path: &str, body: Option<Value>) -> (StatusCode, Value) {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let payload = body.map(|v| Bytes::from(serde_json::to_vec(&v).expect("json")));
        let has_body = payload.is_some();
        let req_body = payload.map_or_else(FullBytesBody::empty, FullBytesBody::new);
        let mut builder = Request::builder().method(method).uri(path);
        if has_body {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let resp = sender
            .send_request(builder.body(req_body).expect("req"))
            .await
            .expect("send");
        let status = resp.status();
        let bytes = read_body(resp.into_body()).await;
        let parsed = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("invalid json ({e}): {}", String::from_utf8_lossy(&bytes)));
        (status, parsed)
    }

    async fn shutdown(self) {
        self.handle.shutdown_and_wait().await.expect("shutdown");
    }
}

#[tokio::test]
async fn neural_sparse_analyzer_queries_explain_validate_and_errors() {
    let n = Node::start().await;

    let (st, _) = n
        .send(
            Method::PUT,
            "/rf",
            Some(json!({
                "settings": {
                    "analysis": {
                        "analyzer": {
                            "my_bert": {"type": "custom", "tokenizer": "bert-uncased"},
                            "my_bert_stop": {"type": "custom", "tokenizer": "bert-uncased", "filter": ["stop"]}
                        }
                    }
                },
                "mappings": {
                    "properties": {
                        "tag": {"type": "keyword"},
                        "title": {"type": "text", "analyzer": "bert-uncased", "search_analyzer": "mbert-uncased"},
                        "s": {"type": "rank_features"}
                    }
                }
            })),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = n
        .send(
            Method::PUT,
            "/rf/_doc/1?refresh=true",
            Some(json!({
                "tag": "a",
                "title": "hello world",
                "s": {"hello": 2.0, "world": 3.0, "the": 5.0, "東": 1.0, "京": 2.0}
            })),
        )
        .await;
    assert!(st.is_success());

    // Default analyzer (bert-uncased) without any ML provider configured.
    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_search",
            Some(json!({"explain": true, "query": {"neural_sparse": {"s": {"query_text": "hello world"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    let score = res["hits"]["hits"][0]["_score"].as_f64().unwrap();
    let expected = 2.0 * 6.937_756_5 + 3.0 * 3.420_868_6;
    assert!(
        (score - expected).abs() < 1e-3,
        "got {score}, expected {expected}"
    );
    let exp_val = res["hits"]["hits"][0]["_explanation"]["value"]
        .as_f64()
        .unwrap();
    assert!((exp_val - expected).abs() < 1e-3);

    // max_token_score is ignored on rank_features (matching OpenSearch 3.10.1), boost multiplies.
    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_search",
            Some(json!({"query": {"neural_sparse": {"s": {"query_text": "hello", "max_token_score": 0.5, "boost": 2.0}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    let score = res["hits"]["hits"][0]["_score"].as_f64().unwrap();
    assert!((score - 27.751_026).abs() < 1e-3, "got {score}");

    // Custom index analyzer with tokenizer bert-uncased + stop filter drops "the".
    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_search",
            Some(json!({"query": {"neural_sparse": {"s": {"query_text": "the", "analyzer": "my_bert_stop"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["hits"]["total"]["value"], 0);

    // Empty query_tokens does not fall back to analyzer.
    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_search",
            Some(json!({"query": {"neural_sparse": {"s": {"query_tokens": {}, "query_text": "hello"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["hits"]["total"]["value"], 0);

    // Standard analyzer assigns weight 1.0 per unique token.
    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_search",
            Some(json!({"query": {"neural_sparse": {"s": {"query_text": "Hello World hello", "analyzer": "standard"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert!((res["hits"]["hits"][0]["_score"].as_f64().unwrap() - 5.0).abs() < 1e-4);

    // Nested + bool + hybrid.
    let (st, _) = n
        .send(
            Method::PUT,
            "/nst",
            Some(json!({
                "mappings": {"properties": {"chunks": {"type": "nested", "properties": {"s": {"type": "rank_features"}}}}}
            })),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let _ = n
        .send(
            Method::PUT,
            "/nst/_doc/1?refresh=true",
            Some(json!({"chunks": [{"s": {"hello": 1.0}}, {"s": {"hello": 2.0}}]})),
        )
        .await;
    let (st, res) = n
        .send(
            Method::POST,
            "/nst/_search",
            Some(json!({"query": {"nested": {"path": "chunks", "score_mode": "max", "query": {"neural_sparse": {"chunks.s": {"query_text": "hello"}}}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert!((res["hits"]["hits"][0]["_score"].as_f64().unwrap() - 2.0 * 6.937_756_5).abs() < 1e-3);

    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_search",
            Some(json!({"query": {"bool": {"must": [{"neural_sparse": {"s": {"query_text": "hello"}}}], "filter": [{"term": {"tag": "a"}}]}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["hits"]["total"]["value"], 1);

    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_search",
            Some(json!({"query": {"hybrid": {"queries": [{"match": {"title": "hello"}}, {"neural_sparse": {"s": {"query_text": "hello"}}}]}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["hits"]["total"]["value"], 1);

    // Doc _explain and _validate/query.
    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_explain/1",
            Some(json!({"query": {"neural_sparse": {"s": {"query_text": "hello"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["matched"], true);
    assert!((res["explanation"]["value"].as_f64().unwrap() - 2.0 * 6.937_756_5).abs() < 1e-3);

    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_validate/query?explain=true",
            Some(json!({"query": {"neural_sparse": {"s": {"query_text": "hello"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["valid"], true);
    assert!(
        res["explanations"][0]["explanation"]
            .as_str()
            .unwrap()
            .contains("FeatureQuery(field=s, feature=hello, function=LinearFunction)")
    );

    let (st, res) = n
        .send(
            Method::POST,
            "/rf/_validate/query?explain=true",
            Some(json!({"query": {"neural_sparse": {"s": {"query_text": "hello", "analyzer": "no_such"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["valid"], false);

    // Error envelopes match OpenSearch 3.10.1.
    for (body, expected_type) in [
        (
            json!({"query": {"neural_sparse": {"s": {"query_text": "hello", "model_id": "m1", "analyzer": "bert-uncased"}}}}),
            "illegal_argument_exception",
        ),
        (
            json!({"query": {"neural_sparse": {"s": {"query_text": "hello", "analyzer": ""}}}}),
            "illegal_argument_exception",
        ),
        (
            json!({"query": {"neural_sparse": {"s": {"query_text": "hello", "analyzer": "no_such"}}}}),
            "search_phase_execution_exception",
        ),
        (
            json!({"query": {"neural_sparse": {"s": {"query_text": ""}}}}),
            "illegal_argument_exception",
        ),
        (
            json!({"query": {"neural_sparse": {"s": {"query_text": "hello", "model_id": ""}}}}),
            "illegal_argument_exception",
        ),
        (
            json!({"query": {"neural_sparse": {"s": {"analyzer": "bert-uncased"}}}}),
            "illegal_argument_exception",
        ),
    ] {
        let (st, err) = n.send(Method::POST, "/rf/_search", Some(body)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");
        assert_eq!(err["error"]["type"], expected_type, "{err}");
    }

    // sparse_vector supports analyzer-backed neural_sparse.
    let (st, _) = n
        .send(
            Method::PUT,
            "/sv",
            Some(json!({
                "settings": {"index.sparse": true},
                "mappings": {"properties": {"sv": {"type": "sparse_vector", "method": {"name": "seismic"}}}}
            })),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let _ = n
        .send(
            Method::PUT,
            "/sv/_doc/1?refresh=true",
            Some(json!({"sv": {"hello": 2.0}})),
        )
        .await;
    let (st, res) = n
        .send(
            Method::POST,
            "/sv/_search",
            Some(json!({"query": {"neural_sparse": {"sv": {"query_text": "hello"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["hits"]["total"]["value"], 1);
    let sv_score = res["hits"]["hits"][0]["_score"].as_f64().unwrap();
    assert!(
        (sv_score - 2.0 * 6.937_756_5).abs() < 0.6,
        "sv_score={sv_score}"
    );

    n.shutdown().await;
}

struct CountingSparseProvider {
    calls: AtomicUsize,
}

impl NeuralInferenceProvider for CountingSparseProvider {
    fn embed_dense(&self, _model_id: &str, _texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        Ok(Vec::new())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        Ok(Vec::new())
    }

    fn encode_sparse(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|_| HashMap::from([("hello".to_owned(), 2.0_f32)]))
            .collect())
    }

    fn rerank(&self, _model_id: &str, _query: &str, _docs: &[String]) -> QuorixResult<Vec<f32>> {
        Ok(Vec::new())
    }

    fn generate_rag(
        &self,
        _model_id: &str,
        _prompt: &str,
        _context_docs: &[String],
    ) -> QuorixResult<String> {
        Ok(String::new())
    }
}

#[tokio::test]
async fn semantic_field_search_analyzer_runs_without_model_call() {
    let n = Node::start().await;
    let provider = Arc::new(CountingSparseProvider {
        calls: AtomicUsize::new(0),
    });
    n.engine.set_neural_provider(provider.clone());

    let (st, reg_sparse) = n
        .send(
            Method::POST,
            "/_plugins/_ml/models/_register",
            Some(json!({
                "name": "remote-sparse",
                "function_name": "remote",
                "model_config": {"model_type": "SPARSE_ENCODING"}
            })),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{reg_sparse}");
    let model_id = reg_sparse["model_id"].as_str().unwrap().to_owned();

    let (st, res) = n
        .send(
            Method::PUT,
            "/sem",
            Some(json!({
                "mappings": {
                    "properties": {
                        "body": {
                            "type": "semantic",
                            "model_id": model_id,
                            "semantic_field_search_analyzer": "bert-uncased"
                        }
                    }
                }
            })),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");

    let (st, _) = n
        .send(
            Method::PUT,
            "/sem/_doc/1?refresh=true",
            Some(json!({"body": "hello"})),
        )
        .await;
    assert!(st.is_success());
    let after_ingest = provider.calls.load(Ordering::SeqCst);
    assert_eq!(after_ingest, 1);

    // Without explicit model_id, uses semantic_field_search_analyzer without calling provider.
    let (st, res) = n
        .send(
            Method::POST,
            "/sem/_search",
            Some(json!({"query": {"neural": {"body": {"query_text": "hello"}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["hits"]["total"]["value"], 1);
    assert_eq!(provider.calls.load(Ordering::SeqCst), after_ingest);
    let score = res["hits"]["hits"][0]["_score"].as_f64().unwrap();
    assert!((score - 2.0 * 6.937_756_5).abs() < 1e-3, "score={score}");

    // With explicit model_id, overrides search analyzer and calls the provider.
    let (st, res) = n
        .send(
            Method::POST,
            "/sem/_search",
            Some(json!({"query": {"neural": {"body": {"query_text": "hello", "model_id": model_id}}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(provider.calls.load(Ordering::SeqCst), after_ingest + 1);
    assert!((res["hits"]["hits"][0]["_score"].as_f64().unwrap() - 4.0).abs() < 1e-3);

    n.shutdown().await;
}
