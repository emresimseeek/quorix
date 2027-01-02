//! HTTP integration tests for all 16 `snapshot` ops and all 8 `sm` ops.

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

async fn send(
    addr: SocketAddr,
    method: Method,
    uri: &str,
    body: &'static [u8],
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
        .body(FullBytesBody::new(Bytes::from_static(body)))
        .expect("request");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_body(resp.into_body()).await;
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
        .expect("bind");
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    (addr, handle, engine)
}

#[tokio::test]
async fn all_16_snapshot_routes_work_over_http() {
    let (addr, handle, _engine) = spawn_server().await;

    // 1. PUT /_snapshot/{repo}
    let (st, _) = send(
        addr,
        Method::PUT,
        "/_snapshot/myrepo",
        br#"{"type":"sim","settings":{"base_path":"cluster-a"}}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 2. POST /_snapshot/{repo} (update)
    let (st, _) = send(
        addr,
        Method::POST,
        "/_snapshot/myrepo",
        br#"{"type":"sim"}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 3. GET /_snapshot
    let (st, b) = send(addr, Method::GET, "/_snapshot", b"").await;
    assert_eq!(st, StatusCode::OK);
    let repos: Value = serde_json::from_slice(&b).expect("json");
    assert!(repos.get("myrepo").is_some());

    // 4. GET /_snapshot/{repo}
    let (st, _) = send(addr, Method::GET, "/_snapshot/myrepo", b"").await;
    assert_eq!(st, StatusCode::OK);

    // 5. POST /_snapshot/{repo}/_verify
    let (st, b) = send(addr, Method::POST, "/_snapshot/myrepo/_verify", b"").await;
    assert_eq!(st, StatusCode::OK);
    let verify: Value = serde_json::from_slice(&b).expect("json");
    assert!(verify["nodes"]["quorix-node-1"].is_object());

    // 6. PUT /_snapshot/{repo}/{snap}?wait_for_completion=true
    let (st, b) = send(
        addr,
        Method::PUT,
        "/_snapshot/myrepo/snap1?wait_for_completion=true",
        b"{}",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let snap1: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(snap1["snapshot"]["state"], "SUCCESS");

    // 7. POST /_snapshot/{repo}/{snap}?wait_for_completion=true
    let (st, b) = send(
        addr,
        Method::POST,
        "/_snapshot/myrepo/snap2?wait_for_completion=true",
        b"{}",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let snap2: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(snap2["snapshot"]["state"], "SUCCESS");

    // 8. GET /_snapshot/{repo}/{snap}
    let (st, b) = send(addr, Method::GET, "/_snapshot/myrepo/snap1", b"").await;
    assert_eq!(st, StatusCode::OK);
    let get_s: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(get_s["snapshots"].as_array().expect("arr").len(), 1);

    // 9. PUT /_snapshot/{repo}/{snap}/_clone/{target}
    let (st, b) = send(
        addr,
        Method::PUT,
        "/_snapshot/myrepo/snap1/_clone/snap1-clone",
        b"{}",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let cloned: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(cloned["acknowledged"], true);

    // 10. POST /_snapshot/{repo}/{snap}/_restore
    let (st, b) = send(
        addr,
        Method::POST,
        "/_snapshot/myrepo/snap1/_restore",
        br#"{"rename_pattern":"app-(.+)","rename_replacement":"restored-$1"}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let restored: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(restored["accepted"], true);

    // 11-13. _status (global, repo, snapshot)
    for uri in [
        "/_snapshot/_status",
        "/_snapshot/myrepo/_status",
        "/_snapshot/myrepo/snap1/_status",
    ] {
        let (st, _) = send(addr, Method::GET, uri, b"").await;
        assert_eq!(st, StatusCode::OK, "failed status route {uri}");
    }

    // 14. DELETE /_snapshot/{repo}/{snap}
    let (st, _) = send(addr, Method::DELETE, "/_snapshot/myrepo/snap1", b"").await;
    assert_eq!(st, StatusCode::OK);
    let _ = send(addr, Method::DELETE, "/_snapshot/myrepo/snap2", b"").await;
    let _ = send(addr, Method::DELETE, "/_snapshot/myrepo/snap1-clone", b"").await;

    // 15. POST /_snapshot/{repo}/_cleanup
    let (st, b) = send(addr, Method::POST, "/_snapshot/myrepo/_cleanup", b"").await;
    assert_eq!(st, StatusCode::OK);
    let cleanup: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(cleanup["results"]["deleted_blobs"], 0);

    // 16. DELETE /_snapshot/{repo}
    let (st, _) = send(addr, Method::DELETE, "/_snapshot/myrepo", b"").await;
    assert_eq!(st, StatusCode::OK);

    handle.shutdown_handle().shutdown();
}

#[tokio::test]
async fn all_8_sm_routes_work_over_http() {
    let (addr, handle, _engine) = spawn_server().await;

    let body = br#"{"description":"nightly","enabled":true,"creation":{"schedule":{"interval":"1h"}},"deletion":{"condition":{"max_count":5,"min_count":1,"max_age":"7d"}},"snapshot_config":{"repository":"myrepo","indices":"*"}}"#;

    // 1. POST /_plugins/_sm/policies/{name}
    let (st, created_body) = send(addr, Method::POST, "/_plugins/_sm/policies/nightly", body).await;
    assert_eq!(st, StatusCode::CREATED);
    let created: Value = serde_json::from_slice(&created_body).expect("json");
    let seq_no = created["_seq_no"].as_u64().expect("seq_no");
    let primary_term = created["_primary_term"].as_u64().expect("primary_term");

    // 2. PUT /_plugins/_sm/policies/{name}
    let (st, _) = send(
        addr,
        Method::PUT,
        &format!(
            "/_plugins/_sm/policies/nightly?if_seq_no={seq_no}&if_primary_term={primary_term}"
        ),
        body,
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 3. GET /_plugins/_sm/policies
    let (st, b) = send(addr, Method::GET, "/_plugins/_sm/policies", b"").await;
    assert_eq!(st, StatusCode::OK);
    let list: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(list["total_policies"], 1);

    // 4. GET /_plugins/_sm/policies/{name}
    let (st, _) = send(addr, Method::GET, "/_plugins/_sm/policies/nightly", b"").await;
    assert_eq!(st, StatusCode::OK);

    // 5. GET /_plugins/_sm/policies/{name}/_explain
    let (st, b) = send(
        addr,
        Method::GET,
        "/_plugins/_sm/policies/nightly/_explain",
        b"",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let exp: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(exp["policies"][0]["name"], "nightly");

    // 6. POST /_plugins/_sm/policies/{name}/_stop
    let (st, _) = send(
        addr,
        Method::POST,
        "/_plugins/_sm/policies/nightly/_stop",
        b"",
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 7. POST /_plugins/_sm/policies/{name}/_start
    let (st, _) = send(
        addr,
        Method::POST,
        "/_plugins/_sm/policies/nightly/_start",
        b"",
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 8. DELETE /_plugins/_sm/policies/{name}
    let (st, _) = send(addr, Method::DELETE, "/_plugins/_sm/policies/nightly", b"").await;
    assert_eq!(st, StatusCode::OK);

    handle.shutdown_handle().shutdown();
}
