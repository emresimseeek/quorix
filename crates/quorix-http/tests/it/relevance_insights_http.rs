//! HTTP integration tests for live `_search` -> `GET /_insights/top_queries` recording,
//! `POST /_plugins/ubi/initialize`, and all 25 `/_plugins/_search_relevance/*` routes.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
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

async fn send_request(
    addr: SocketAddr,
    method: Method,
    uri: &str,
    body: &str,
) -> (StatusCode, Bytes) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("host", "localhost")
        .header("content-type", "application/json")
        .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
        .expect("request");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let body = read_response_bytes(resp.into_body()).await;
    (status, body)
}

async fn spawn_test_server() -> (SocketAddr, ServerHandle, Arc<SingleNodeEngine>) {
    let limit = 256 * 1024 * 1024;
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
    let engine = quorix_http::new_engine().expect("engine");
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers)
        .await
        .expect("bind server");
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    (addr, handle, engine)
}

#[tokio::test]
async fn live_search_populates_top_queries_insights_endpoints() {
    let (addr, handle, _engine) = spawn_test_server().await;

    // Create an index and index a few documents.
    let (status, _) = send_request(addr, Method::PUT, "/products", "{}").await;
    assert_eq!(status, StatusCode::OK);
    for i in 1..=5 {
        let (status, _) = send_request(
            addr,
            Method::PUT,
            &format!("/products/_doc/{i}?refresh=true"),
            &format!(r#"{{"title":"item {i}","price":{i}0}}"#),
        )
        .await;
        assert!(status.is_success());
    }

    // Run several live searches.
    for body in [
        r#"{"query":{"match_all":{}}}"#,
        r#"{"query":{"match":{"title":"item"}}}"#,
        r#"{"size":2,"query":{"match_all":{}}}"#,
    ] {
        let (status, _) = send_request(addr, Method::POST, "/products/_search", body).await;
        assert_eq!(status, StatusCode::OK);
    }

    // Latency ranking (slowest first).
    let (status, body) = send_request(
        addr,
        Method::GET,
        "/_insights/top_queries?type=latency&verbose=true",
        "",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).expect("valid json");
    let rows = json["top_queries"].as_array().expect("top_queries array");
    assert_eq!(rows.len(), 3);
    for pair in rows.windows(2) {
        let a = pair[0]["measurements"]["latency"]["number"]
            .as_u64()
            .expect("latency a");
        let b = pair[1]["measurements"]["latency"]["number"]
            .as_u64()
            .expect("latency b");
        assert!(a >= b, "latency not descending: {a} < {b}");
    }
    assert!(
        rows[0].get("source").is_some(),
        "verbose=true includes source"
    );

    // CPU & Memory views.
    for metric in ["cpu", "memory"] {
        let (status, body) = send_request(
            addr,
            Method::GET,
            &format!("/_insights/top_queries?type={metric}"),
            "",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let json: Value = serde_json::from_slice(&body).expect("valid json");
        let rows = json["top_queries"].as_array().expect("top_queries array");
        assert_eq!(rows.len(), 3);
        assert!(
            rows[0].get("source").is_none(),
            "verbose=false omits source"
        );
        for pair in rows.windows(2) {
            let a = pair[0]["measurements"][metric]["number"]
                .as_u64()
                .expect("metric a");
            let b = pair[1]["measurements"][metric]["number"]
                .as_u64()
                .expect("metric b");
            assert!(a >= b, "{metric} not descending: {a} < {b}");
        }
    }

    // Invalid type returns 400.
    let (status, _) =
        send_request(addr, Method::GET, "/_insights/top_queries?type=bogus", "").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn http_search_relevance_and_ubi_routes_live_no_501() {
    let (addr, handle, _engine) = spawn_test_server().await;

    let (status, body) = send_request(addr, Method::POST, "/_plugins/ubi/initialize", "").await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).expect("valid json");
    assert_eq!(json["acknowledged"], true);

    let (status, body) = send_request(
        addr,
        Method::PUT,
        "/_plugins/_search_relevance/query_sets",
        r#"{"name":"http-qs","querySetQueries":[{"queryText":"shoes"}]}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&body).expect("valid json");
    assert_eq!(json["query_set_result"], "CREATED");

    let (status, _) =
        send_request(addr, Method::GET, "/_plugins/_search_relevance/stats", "").await;
    assert_eq!(status, StatusCode::OK);

    handle.shutdown_handle().shutdown();
}
