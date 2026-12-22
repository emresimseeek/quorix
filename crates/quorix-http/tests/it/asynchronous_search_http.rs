//! End-to-end HTTP tests for the asynchronous search plugin API.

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
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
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

struct Node {
    addr: SocketAddr,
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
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

async fn node() -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = SingleNodeEngine::new().expect("engine");
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

impl Node {
    async fn send(&self, method: &str, path: &str, body: &str) -> Reply {
        let req = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(CONTENT_TYPE, "application/json")
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        Reply { status, body }
    }

    async fn get(&self, path: &str) -> Reply {
        self.send("GET", path, "").await
    }

    async fn put(&self, path: &str, body: &str) -> Reply {
        self.send("PUT", path, body).await
    }

    async fn post(&self, path: &str, body: &str) -> Reply {
        self.send("POST", path, body).await
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.shutdown_and_wait().await;
        }
    }
}

const BASE: &str = "/_plugins/_asynchronous_search";

async fn seeded() -> Node {
    let n = node().await;
    let create = n
        .put(
            "/docs",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK, "{}", create.text());
    let doc = n
        .put("/docs/_doc/1?refresh=true", r#"{"title":"alpha"}"#)
        .await;
    assert!(doc.status.is_success(), "{}", doc.text());
    n
}

#[tokio::test]
async fn kept_search_runs_and_can_be_read_and_deleted() {
    let n = seeded().await;
    let query = r#"{"query":{"match":{"title":"alpha"}}}"#;
    let sub = n
        .post(
            &format!("{BASE}?index=docs&keep_on_completion=true&wait_for_completion_timeout=59s"),
            query,
        )
        .await;
    assert_eq!(sub.status, StatusCode::OK, "{}", sub.text());
    let body = sub.json();
    assert_eq!(body["state"], json!("PERSISTING"));
    assert_eq!(body["response"]["hits"]["total"]["value"], json!(1));
    assert!(body["start_time_in_millis"].as_i64().unwrap() > 0);
    assert!(body.get("error").is_none());
    let id = body["id"].as_str().expect("id").to_owned();

    let got = n.get(&format!("{BASE}/{id}?keep_alive=2d")).await;
    assert_eq!(got.status, StatusCode::OK, "{}", got.text());
    let got = got.json();
    assert_eq!(got["state"], json!("STORE_RESIDENT"));
    assert_eq!(got["response"]["hits"]["total"]["value"], json!(1));
    assert!(
        got["expiration_time_in_millis"].as_i64().unwrap()
            > body["expiration_time_in_millis"].as_i64().unwrap()
    );

    let stats = n.get(&format!("{BASE}/stats")).await.json();
    let counts = &stats["nodes"]["quorix-node-1"]["asynchronous_search_stats"];
    assert_eq!(counts["submitted"], json!(1));
    assert_eq!(counts["search_completed"], json!(1));
    assert_eq!(counts["persisted"], json!(1));
    assert_eq!(counts["running_current"], json!(0));

    let deleted = n.send("DELETE", &format!("{BASE}/{id}"), "").await;
    assert_eq!(deleted.json(), json!({"acknowledged": true}));
    let gone = n.get(&format!("{BASE}/{id}")).await;
    assert_eq!(gone.status, StatusCode::NOT_FOUND);
    assert_eq!(
        gone.json()["error"]["reason"],
        json!(format!(
            "Either the resource [{id}] does not exist or you do not have access"
        ))
    );
    n.shutdown().await;
}

#[tokio::test]
async fn search_that_is_not_kept_is_closed_and_failures_are_reported() {
    let n = seeded().await;
    let done = n
        .post(
            &format!("{BASE}?index=docs&wait_for_completion_timeout=59s"),
            r#"{"query":{"match_all":{}}}"#,
        )
        .await
        .json();
    assert_eq!(done["state"], json!("CLOSED"));
    assert_eq!(done["response"]["hits"]["total"]["value"], json!(1));
    let id = done["id"].as_str().expect("id");
    assert_eq!(
        n.get(&format!("{BASE}/{id}")).await.status,
        StatusCode::NOT_FOUND
    );

    let missing = n
        .post(
            &format!("{BASE}?index=nope&wait_for_completion_timeout=59s"),
            "{}",
        )
        .await;
    assert_eq!(missing.status, StatusCode::OK, "{}", missing.text());
    let missing = missing.json();
    assert_eq!(missing["state"], json!("CLOSED"));
    assert_eq!(missing["error"]["type"], json!("index_not_found_exception"));
    let stats = n.get(&format!("{BASE}/stats")).await.json();
    let counts = &stats["nodes"]["quorix-node-1"]["asynchronous_search_stats"];
    assert_eq!(counts["search_failed"], json!(1));
    assert_eq!(counts["search_completed"], json!(1));
    n.shutdown().await;
}

#[tokio::test]
async fn invalid_requests_are_rejected_with_the_messages_of_the_plugin() {
    let n = seeded().await;
    let short = n
        .post(&format!("{BASE}?index=docs&keep_alive=30s"), "{}")
        .await;
    assert_eq!(short.status, StatusCode::BAD_REQUEST);
    let short = short.json();
    assert_eq!(
        short["error"]["type"],
        json!("action_request_validation_exception")
    );
    assert_eq!(
        short["error"]["reason"],
        json!("Validation Failed: 1: [keep_alive] must be greater than 1 minute, got: 30s;")
    );

    let long = n
        .post(&format!("{BASE}?index=docs&keep_alive=6d"), "{}")
        .await;
    assert_eq!(long.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        long.json()["error"]["reason"],
        json!(
            "Keep alive for asynchronous search (518400000) is too large. It must be less than (5d).This limit can be set by changing the [plugins.asynchronous_search.max_keep_alive] cluster level setting."
        )
    );

    let wait = n
        .post(
            &format!("{BASE}?index=docs&wait_for_completion_timeout=2m"),
            "{}",
        )
        .await;
    assert_eq!(wait.status, StatusCode::BAD_REQUEST);
    assert!(
        wait.text().contains("Wait for completion timeout for asynchronous search (120000) is too large. It must be less than (1m).")
    );

    let scroll = n.post(&format!("{BASE}?index=docs&scroll=1m"), "{}").await;
    assert_eq!(scroll.status, StatusCode::BAD_REQUEST);
    assert!(scroll.text().contains("scrolls are not supported"));

    let unknown = n.get(&format!("{BASE}/not-an-id")).await;
    assert_eq!(unknown.status, StatusCode::NOT_FOUND);
    n.shutdown().await;
}

#[tokio::test]
async fn limit_on_running_searches_rejects_new_ones() {
    let n = seeded().await;
    let set = n
        .put(
            "/_cluster/settings",
            r#"{"transient":{"plugins.asynchronous_search.node_concurrent_running_searches":"0"}}"#,
        )
        .await;
    assert_eq!(set.status, StatusCode::OK, "{}", set.text());
    let rejected = n.post(&format!("{BASE}?index=docs"), "{}").await;
    assert_eq!(rejected.status, StatusCode::TOO_MANY_REQUESTS);
    let rejected = rejected.json();
    assert_eq!(
        rejected["error"]["type"],
        json!("rejected_execution_exception")
    );
    assert!(rejected["error"]["reason"].as_str().unwrap().starts_with(
        "Trying to create too many concurrent searches. Must be less than or equal to: [0]."
    ));
    let stats = n.get(&format!("{BASE}/stats")).await.json();
    assert_eq!(
        stats["nodes"]["quorix-node-1"]["asynchronous_search_stats"]["rejected"],
        json!(1)
    );
    n.shutdown().await;
}
