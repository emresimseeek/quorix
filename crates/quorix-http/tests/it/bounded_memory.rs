//! Integration test verifying that searches exceeding the request circuit breaker return HTTP
//! 429 `circuit_breaking_exception` while normal searches keep succeeding.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerKind, BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, SingleNodeEngine, UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_body(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        if let Ok(chunk) = frame_res.expect("frame").into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

async fn send(addr: SocketAddr, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(Method::from_bytes(method.as_bytes()).expect("method"))
        .uri(format!("http://{addr}{path}"))
        .header(CONTENT_TYPE, "application/json")
        .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
        .expect("request");
    let stream = TcpStream::connect(addr).await.expect("connect");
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
    let value = serde_json::from_slice(&bytes).expect("json response");
    (status, value)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_over_request_breaker_returns_429_and_node_continues() {
    let breakers = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: 64 * 1024 * 1024,
            request: 4 * 1024,
            in_flight_requests: 64 * 1024 * 1024,
            fielddata: 32 * 1024 * 1024,
            knn: 32 * 1024 * 1024,
            script: 1024 * 1024,
        },
        0,
    );
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let engine = SingleNodeEngine::new().expect("engine");
    // Match `quorix-cli/src/node.rs`: share the server's breaker registry with the engine.
    let server = QuorixHttpServer::bind(config, breakers.clone())
        .await
        .expect("bind")
        .with_observability_engine(Arc::clone(&engine))
        .expect("bind breakers");
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let handle = server.start(handler);

    let (st, _) = send(
        addr,
        "PUT",
        "/texts",
        &json!({
            "mappings": {
                "properties": { "body": { "type": "text" } }
            }
        })
        .to_string(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let big = "alpha ".repeat(1_000);
    let (st, _) = send(
        addr,
        "PUT",
        "/texts/_doc/1?refresh=true",
        &json!({ "body": big }).to_string(),
    )
    .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);

    // Full _source search exceeds the 4 KiB request breaker and must return 429.
    let (st, err_body) = send(
        addr,
        "POST",
        "/texts/_search",
        r#"{"size":1,"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(st, StatusCode::TOO_MANY_REQUESTS, "body={err_body}");
    assert_eq!(
        err_body["error"]["type"].as_str(),
        Some("circuit_breaking_exception"),
        "body={err_body}"
    );
    assert!(breakers.tripped_count(BreakerKind::Request) >= 1);

    // A small search without _source still succeeds on the same node.
    let (st, ok_body) = send(
        addr,
        "POST",
        "/texts/_search",
        r#"{"size":1,"_source":false,"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={ok_body}");
    assert_eq!(ok_body["hits"]["total"]["value"].as_u64(), Some(1));

    handle.shutdown_and_wait().await.expect("shutdown");
}
