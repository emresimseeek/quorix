//! The `profile` section of a search response over a real `QuorixHttpServer`.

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
    async fn call(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
        let (status, value, _raw) = self.call_raw(method, path, body).await;
        (status, value)
    }

    /// Like [`Self::call`] but also returns the response text, which keeps number tokens exact
    /// (the default `serde_json` reader is not correctly rounded for every double).
    async fn call_raw(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value, String) {
        let ndjson = path.contains("_bulk");
        let req = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(
                CONTENT_TYPE,
                if ndjson {
                    "application/x-ndjson"
                } else {
                    "application/json"
                },
            )
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("response");
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        let value = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&bytes)
            )
        });
        (status, value, String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

async fn seed(n: &Node) {
    let mapping = r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{"t":{"type":"text"},"k":{"type":"keyword"},"n":{"type":"integer"}}}}"#;
    let (status, reply) = n.call("PUT", "/p", mapping).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let docs = "{\"index\":{\"_id\":\"1\"}}\n{\"t\":\"hello world\",\"k\":\"a\",\"n\":1}\n\
                {\"index\":{\"_id\":\"2\"}}\n{\"t\":\"hello\",\"k\":\"b\",\"n\":2}\n\
                {\"index\":{\"_id\":\"3\"}}\n{\"t\":\"world\",\"k\":\"a\",\"n\":3}\n";
    let (status, reply) = n.call("POST", "/p/_bulk?refresh=true", docs).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn profile_has_query_tree_aggregators_and_fetch_phases() {
    let n = node().await;
    seed(&n).await;
    let body = json!({
        "profile": true,
        "query": {"bool": {"filter": [{"term": {"k": "a"}}], "must": [{"match": {"t": "hello world"}}]}},
        "aggs": {"by_k": {"terms": {"field": "k"}, "aggs": {"top": {"max": {"field": "n"}}}}},
    });
    let (status, reply) = n.call("POST", "/p/_search", &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let shard = &reply["profile"]["shards"][0];
    assert!(shard["id"].as_str().expect("id").ends_with("][p][0]"));

    let query = &shard["searches"][0]["query"][0];
    assert_eq!(query["type"], "BooleanQuery");
    let kinds: Vec<&str> = query["children"]
        .as_array()
        .expect("children")
        .iter()
        .map(|c| c["type"].as_str().expect("type"))
        .collect();
    assert_eq!(kinds, ["BooleanQuery", "TermQuery"]);
    // The term clause on `k` matched two documents; that count is measured.
    let on_k = query["children"]
        .as_array()
        .expect("children")
        .iter()
        .find(|c| c["description"] == "k:a")
        .expect("clause on k");
    assert_eq!(on_k["breakdown"]["next_doc_count"], 2);

    let terms = &shard["aggregations"][0];
    assert_eq!(terms["type"], "GlobalOrdinalsStringTermsAggregator");
    assert_eq!(terms["description"], "by_k");
    assert_eq!(terms["breakdown"]["collect_count"], 2);
    assert_eq!(terms["children"][0]["type"], "MaxAggregator");
    assert_eq!(terms["children"][0]["breakdown"]["collect_count"], 2);

    let fetch = shard["fetch"].as_array().expect("fetch");
    assert_eq!(fetch[0]["type"], "fetch");
    assert_eq!(fetch[0]["breakdown"]["load_source_count"], 2);
    assert_eq!(fetch[0]["children"][0]["type"], "FetchSourcePhase");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn profile_is_absent_without_the_flag_and_fetch_is_empty_without_hits() {
    let n = node().await;
    seed(&n).await;
    let (_, plain) = n.call("POST", "/p/_search", "{}").await;
    assert!(plain.get("profile").is_none());
    let (_, sized) = n
        .call("POST", "/p/_search", r#"{"profile":true,"size":0}"#)
        .await;
    assert_eq!(sized["profile"]["shards"][0]["fetch"], json!([]));
    n.shutdown().await;
}
