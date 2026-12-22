//! End-to-end HTTP integration tests:
//! stored scripts CRUD, `/ _scripts/painless/_execute` across all 4 contexts,
//! S3-FIFO cache/rate limiter behavior over HTTP (429 circuit_breaking_exception),
//! and dynamic `script.cache.max_size` / `script.max_compilations_rate` settings.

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
    engine: Arc<SingleNodeEngine>,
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
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
        let handle = server.start(handler);
        Self {
            addr,
            handle: Some(handle),
            engine,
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

#[tokio::test]
async fn stored_scripts_crud_and_validation() {
    let node = Node::start().await;

    // PUT create.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_scripts/my-script",
            r#"{"script":{"lang":"painless","source":"return params.x + 1;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json, serde_json::json!({ "acknowledged": true }));

    // GET returns stored script.
    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json,
        serde_json::json!({
            "_id": "my-script",
            "found": true,
            "script": {
                "lang": "painless",
                "source": "return params.x + 1;"
            }
        })
    );

    // POST updates stored script; legacy string script body is accepted.
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/my-script",
            r#"{"script":"return 2 + 2;"}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["script"]["source"], "return 2 + 2;");

    // PUT with explicit context.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_scripts/my-script/score",
            r#"{"script":{"lang":"painless","source":"return _score + 1.0;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["script"]["source"], "return _score + 1.0;");

    // OpenSearch 3.10.1 accepts PUT /_scripts/{id} without compile-time Painless validation.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_scripts/broken-script",
            r#"{"script":{"lang":"painless","source":"return 1 + ;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::GET, "/_scripts/broken-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["script"]["source"], "return 1 + ;");

    let (status, json) = node
        .send(Method::DELETE, "/_scripts/broken-script", "")
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    // Unknown context returns 400.
    let (status, _json) = node
        .send(
            Method::PUT,
            "/_scripts/bad-context/unknown_context",
            r#"{"script":{"source":"return 1;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Missing script GET returns 404 `{_id, found:false}`.
    let (status, json) = node.send(Method::GET, "/_scripts/does-not-exist", "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        json,
        serde_json::json!({ "_id": "does-not-exist", "found": false })
    );

    // DELETE succeeds once, then 404 resource_not_found_exception.
    let (status, json) = node.send(Method::DELETE, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::DELETE, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json["error"]["type"], "resource_not_found_exception");

    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        json,
        serde_json::json!({ "_id": "my-script", "found": false })
    );

    node.shutdown().await;
}

#[tokio::test]
async fn execute_painless_test_context_with_params() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {
                    "source": "return params.message;",
                    "params": {"message": "hello"}
                },
                "context": "painless_test"
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], "hello");

    // GET route is also wired in the OpenAPI table.
    let (status, json) = node
        .send(
            Method::GET,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return params.a + params.b;", "params": {"a": 2, "b": 3}}
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], "5");

    node.shutdown().await;
}

#[tokio::test]
async fn execute_score_context_binds_score_and_params() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {
                    "source": "return _score + params.bonus;",
                    "params": {"bonus": 1.5}
                },
                "context": "score",
                "context_setup": {"index": "test", "_score": 2.5}
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        json["result"].is_f64(),
        "score result must serialize as a JSON float: {json}"
    );
    let score = json["result"]
        .as_f64()
        .expect("score result must be a float");
    assert!(
        (score - 4.0).abs() < 1e-6,
        "unexpected score result {score}"
    );
    node.shutdown().await;
}

#[tokio::test]
async fn execute_filter_context_returns_boolean_from_document() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return doc['views'].value > 5;"},
                "context": "filter",
                "context_setup": {
                    "index": "test",
                    "document": {"views": 10}
                }
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], true);

    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return doc['views'].value > 5;"},
                "context": "filter",
                "context_setup": {
                    "index": "test",
                    "document": {"views": 2}
                }
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], false);

    node.shutdown().await;
}

#[tokio::test]
async fn execute_field_context_returns_array_from_document() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return doc['price'].value * 2;"},
                "context": "field",
                "context_setup": {
                    "index": "test",
                    "document": {"price": 10.5}
                }
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let result = json["result"]
        .as_array()
        .expect("field result must be array");
    assert_eq!(result.len(), 1);
    let value = result[0].as_f64().expect("numeric field result");
    assert!(
        (value - 21.0).abs() < 1e-6,
        "unexpected field result {value}"
    );

    node.shutdown().await;
}

#[tokio::test]
async fn execute_rate_limiter_returns_429_and_cached_hits_bypass_limit() {
    let node = Node::start().await;

    let (status, _json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.max_compilations_rate":"2/5m"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let limit = node.engine.script_cache().rate_limit();
    assert_eq!(limit.max_compilations, 2);
    assert_eq!(limit.window, Duration::from_secs(300));

    for i in 0..2 {
        let body = format!(
            r#"{{"script":{{"source":"return {};"}},"context":"painless_test"}}"#,
            i + 1
        );
        let (status, json) = node
            .send(Method::POST, "/_scripts/painless/_execute", &body)
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["result"], format!("{}", i + 1));
    }

    // 3rd distinct uncached script within the window is rejected with 429.
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{"script":{"source":"return 3;"},"context":"painless_test"}"#,
        )
        .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(json["error"]["type"], "circuit_breaking_exception");
    assert_eq!(json["status"], 429);

    // Already-cached script still executes while the limiter is saturated.
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{"script":{"source":"return 1;"},"context":"painless_test"}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], "1");

    let stats = node.engine.script_cache().stats();
    assert_eq!(stats.compilations, 2);
    assert_eq!(stats.compilation_limit_triggered, 1);
    assert_eq!(stats.hits, 1);

    // Resetting the rate setting restores compilation (and clearing/resetting window
    // is covered by unit tests with the injectable clock).
    let (status, _json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.max_compilations_rate":"use-context"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        node.engine.script_cache().rate_limit().max_compilations,
        150
    );

    // Invalid rate value is rejected with 400.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.max_compilations_rate":"not-a-rate"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["type"], "illegal_argument_exception");

    node.shutdown().await;
}

#[tokio::test]
async fn dynamic_script_cache_max_size_setting_evicts_entries() {
    let node = Node::start().await;

    let (status, _json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.cache.max_size":2,"script.max_compilations_rate":"150/5m"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(node.engine.script_cache().config().max_size, 2);

    for i in 0..5 {
        let body = format!(
            r#"{{"script":{{"source":"return {};"}},"context":"painless_test"}}"#,
            i + 10
        );
        let (status, _json) = node
            .send(Method::POST, "/_scripts/painless/_execute", &body)
            .await;
        assert_eq!(status, StatusCode::OK);
    }
    let stats = node.engine.script_cache().stats();
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.compilations, 5);
    assert_eq!(stats.cache_evictions, 3);

    // Invalid max_size is rejected.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.cache.max_size":0}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["type"], "illegal_argument_exception");

    node.shutdown().await;
}
