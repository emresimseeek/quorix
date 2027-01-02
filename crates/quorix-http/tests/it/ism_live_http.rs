//! End-to-end HTTP tests for the live ISM backend wired into `SingleNodeEngine`.

#![cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
#![cfg(not(miri))]
#![deny(unsafe_code)]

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

const DAY_MS: u64 = 86_400_000;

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

async fn send(addr: SocketAddr, method: Method, uri: &str, body: &[u8]) -> (StatusCode, Bytes) {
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
        .body(FullBytesBody::new(Bytes::copy_from_slice(body)))
        .expect("request");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_response_bytes(resp.into_body()).await;
    (status, bytes)
}

async fn spawn_server() -> (SocketAddr, ServerHandle, Arc<SingleNodeEngine>) {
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

fn json(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).expect("valid JSON response")
}

#[tokio::test]
async fn live_ism_retired_index_waits_for_alias_removal_before_delete() {
    let (addr, handle, engine) = spawn_server().await;

    // Create a real index and attach a rollback alias to it.
    let (status, body) = send(addr, Method::PUT, "/orders-000001", b"{}").await;
    assert_eq!(
        status,
        StatusCode::OK,
        "create index: {}",
        String::from_utf8_lossy(&body)
    );
    let (status, body) = send(
        addr,
        Method::POST,
        "/_aliases",
        br#"{"actions":[{"add":{"index":"orders-000001","alias":"orders-rollback"}}]}"#,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "add alias: {}",
        String::from_utf8_lossy(&body)
    );

    let policy = br#"{
      "description": "retired -> wait_for_no_alias -> delete",
      "default_state": "retired",
      "schema_version": 21,
      "states": [
        {
          "name": "retired",
          "actions": [],
          "transitions": [
            {"state_name": "wait_for_no_alias", "conditions": {"min_state_age": "7d"}}
          ]
        },
        {
          "name": "wait_for_no_alias",
          "actions": [],
          "transitions": [
            {"state_name": "delete", "conditions": {"no_alias": true}}
          ]
        },
        {
          "name": "delete",
          "actions": [{"delete": {}}],
          "transitions": []
        }
      ],
      "ism_template": []
    }"#;
    let (status, body) = send(
        addr,
        Method::PUT,
        "/_plugins/_ism/policies/retire-policy",
        policy,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::CREATED,
        "put policy: {}",
        String::from_utf8_lossy(&body)
    );

    let (status, body) = send(
        addr,
        Method::POST,
        "/_plugins/_ism/add/orders-000001",
        br#"{"policy_id":"retire-policy"}"#,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "attach policy: {}",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(json(&body)["updated_indices"], 1);

    let (status, body) = send(
        addr,
        Method::GET,
        "/_plugins/_ism/explain/orders-000001",
        b"",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json(&body)["orders-000001"]["state"]["name"],
        Value::String("retired".to_owned())
    );

    // After seven days in the retired state, transition to wait_for_no_alias.
    engine.advance_ism_clock_ms(7 * DAY_MS + 1_000);
    let tick = engine.tick_ism();
    assert_eq!(tick.transitions, 1);
    let (status, body) = send(
        addr,
        Method::GET,
        "/_plugins/_ism/explain/orders-000001",
        b"",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json(&body)["orders-000001"]["state"]["name"],
        Value::String("wait_for_no_alias".to_owned())
    );

    // The rollback alias protects the index even as more time passes.
    engine.advance_ism_clock_ms(DAY_MS);
    let tick = engine.tick_ism();
    assert_eq!(tick.transitions, 0);
    assert_eq!(tick.actions_executed, 0);
    let (status, body) = send(addr, Method::GET, "/orders-000001", b"").await;
    assert_eq!(
        status,
        StatusCode::OK,
        "index should still exist: {}",
        String::from_utf8_lossy(&body)
    );
    let (status, body) = send(
        addr,
        Method::GET,
        "/_plugins/_ism/explain/orders-000001",
        b"",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json(&body)["orders-000001"]["state"]["name"],
        Value::String("wait_for_no_alias".to_owned())
    );

    // Remove the alias via POST /_aliases; the next tick transitions to delete.
    let (status, body) = send(
        addr,
        Method::POST,
        "/_aliases",
        br#"{"actions":[{"remove":{"index":"orders-000001","alias":"orders-rollback"}}]}"#,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "remove alias: {}",
        String::from_utf8_lossy(&body)
    );

    let tick = engine.tick_ism();
    assert_eq!(tick.transitions, 1);
    let (status, body) = send(
        addr,
        Method::GET,
        "/_plugins/_ism/explain/orders-000001",
        b"",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json(&body)["orders-000001"]["state"]["name"],
        Value::String("delete".to_owned())
    );

    // The following tick executes the delete action against the live engine.
    let tick = engine.tick_ism();
    assert!(tick.actions_executed >= 1);
    let (status, body) = send(addr, Method::GET, "/orders-000001", b"").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        json(&body)["error"]["type"],
        Value::String("index_not_found_exception".to_owned())
    );

    handle.shutdown_handle().shutdown();
}
