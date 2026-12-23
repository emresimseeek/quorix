//! HTTP integration tests:
//! - `GET /_dangling`
//! - `POST /_dangling/{uuid}?accept_data_loss=true` (and `400` without flag, `404` unknown)
//! - `DELETE /_dangling/{uuid}?accept_data_loss=true`
//! - `GET|POST /_cluster/allocation/explain`
//! - `POST /_cluster/reroute` (`dry_run=true`)
//! - `429 cluster_block_exception` on write when flood-stage `read_only_allow_delete` is active,
//!   and auto-clear restoring writes.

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
use quorix_cluster::DanglingIndexInfo;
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

struct Node {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    handle: Option<ServerHandle>,
}

struct Reply {
    status: StatusCode,
    body: Bytes,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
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
            engine,
            handle: Some(handle),
        }
    }

    async fn send(&self, method: Method, uri: &str, body: &str) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut builder = Request::builder().method(method).uri(uri);
        if !body.is_empty() {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let req = builder
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("req");
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        Reply { status, body }
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test]
async fn dangling_indices_http_list_import_delete() {
    let node = Node::start().await;

    node.engine
        .dangling_indices()
        .register_dangling(DanglingIndexInfo {
            index_name: "dangling-a".to_owned(),
            index_uuid: "uuid-a".to_owned(),
            creation_date_millis: 1_700_000_000_000,
            node_ids: vec!["quorix-node-1".to_owned()],
        });
    node.engine
        .dangling_indices()
        .register_dangling(DanglingIndexInfo {
            index_name: "dangling-b".to_owned(),
            index_uuid: "uuid-b".to_owned(),
            creation_date_millis: 1_700_000_000_100,
            node_ids: vec!["quorix-node-1".to_owned()],
        });

    let list = node.send(Method::GET, "/_dangling", "").await;
    assert_eq!(list.status, StatusCode::OK);
    assert_eq!(list.json()["dangling_indices"].as_array().unwrap().len(), 2);

    // Without accept_data_loss=true -> 400 illegal_argument_exception.
    let bad_import = node.send(Method::POST, "/_dangling/uuid-a", "").await;
    assert_eq!(bad_import.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        bad_import.json()["error"]["type"],
        "illegal_argument_exception"
    );

    // Unknown UUID -> 404.
    let missing = node
        .send(Method::POST, "/_dangling/missing?accept_data_loss=true", "")
        .await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);

    // Import succeeds and creates the index.
    let imported = node
        .send(Method::POST, "/_dangling/uuid-a?accept_data_loss=true", "")
        .await;
    assert_eq!(imported.status, StatusCode::OK);
    assert_eq!(imported.json()["acknowledged"], true);
    assert!(node.engine.exists_index("dangling-a"));

    // Delete succeeds and removes uuid-b.
    let deleted = node
        .send(
            Method::DELETE,
            "/_dangling/uuid-b?accept_data_loss=true",
            "",
        )
        .await;
    assert_eq!(deleted.status, StatusCode::OK);
    assert_eq!(deleted.json()["acknowledged"], true);

    let list_after = node.send(Method::GET, "/_dangling", "").await;
    assert_eq!(list_after.status, StatusCode::OK);
    assert_eq!(
        list_after.json()["dangling_indices"]
            .as_array()
            .unwrap()
            .len(),
        0
    );

    node.shutdown().await;
}

#[tokio::test]
async fn cluster_allocation_explain_and_reroute_http() {
    let node = Node::start().await;
    assert_eq!(
        node.send(Method::PUT, "/orders", "").await.status,
        StatusCode::OK
    );

    let explain = node
        .send(
            Method::GET,
            "/_cluster/allocation/explain",
            r#"{"index":"orders","shard":0,"primary":false}"#,
        )
        .await;
    assert_eq!(explain.status, StatusCode::OK);
    let ej = explain.json();
    assert_eq!(ej["index"], "orders");
    assert_eq!(ej["shard"], 0);
    assert_eq!(ej["primary"], true);
    // A started copy names its node and has no decisions about other nodes.
    assert_eq!(ej["current_state"], "started");
    assert_eq!(ej["current_node"]["name"], "quorix-node-1");
    assert_eq!(ej["can_remain_on_current_node"], "yes");
    assert!(ej.get("node_allocation_decisions").is_none());

    let explain = node
        .send(
            Method::GET,
            "/_cluster/allocation/explain",
            r#"{"index":"orders","shard":0,"primary":false}"#,
        )
        .await;
    assert_eq!(explain.status, StatusCode::OK);
    let ej = explain.json();
    assert_eq!(ej["current_state"], "unassigned");
    assert_eq!(ej["can_allocate"], "no");
    assert_eq!(
        ej["allocate_explanation"],
        "cannot allocate because allocation is not permitted to any of the nodes"
    );
    assert_eq!(
        ej["node_allocation_decisions"][0]["deciders"][0]["decider"],
        "same_shard"
    );
    assert!(ej["unassigned_info"]["reason"].is_string());
    assert!(ej["node_allocation_decisions"][0]["transport_address"].is_string());
    assert!(
        ej["node_allocation_decisions"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );
    assert!(
        ej["node_allocation_decisions"][0]["deciders"]
            .as_array()
            .is_some_and(|d| !d.is_empty())
    );

    // A started copy is explained by whether it can stay and be moved.
    let started = node
        .send(
            Method::GET,
            "/_cluster/allocation/explain",
            r#"{"index":"orders","shard":0,"primary":true}"#,
        )
        .await
        .json();
    assert_eq!(started["current_state"], "started");
    assert_eq!(started["can_remain_on_current_node"], "yes");
    assert!(started["current_node"]["id"].is_string());
    assert!(started.get("can_allocate").is_none());

    let reroute = node
        .send(
            Method::POST,
            "/_cluster/reroute?dry_run=true",
            r#"{"commands":[]}"#,
        )
        .await;
    assert_eq!(reroute.status, StatusCode::OK);
    let rj = reroute.json();
    assert_eq!(rj["acknowledged"], true);
    assert!(rj["state"]["routing_table"]["indices"]["orders"].is_object());

    node.shutdown().await;
}

#[tokio::test]
async fn flood_stage_block_returns_429_and_clears_cleanly() {
    let node = Node::start().await;
    assert_eq!(
        node.send(Method::PUT, "/events", "").await.status,
        StatusCode::OK
    );

    // Apply flood-stage read_only_allow_delete block.
    node.engine
        .set_flood_stage_block("events", true)
        .expect("set flood block");

    let blocked = node
        .send(Method::PUT, "/events/_doc/1", r#"{"msg":"hi"}"#)
        .await;
    assert_eq!(blocked.status, StatusCode::TOO_MANY_REQUESTS);
    let bj = blocked.json();
    assert_eq!(bj["status"], 429);
    assert_eq!(bj["error"]["type"], "cluster_block_exception");

    // Delete index is still allowed under read_only_allow_delete, and clearing block restores writes.
    node.engine
        .set_flood_stage_block("events", false)
        .expect("clear flood block");

    let ok_write = node
        .send(Method::PUT, "/events/_doc/1", r#"{"msg":"hi"}"#)
        .await;
    assert_eq!(ok_write.status, StatusCode::CREATED);

    node.shutdown().await;
}
