//! Nested documents below nested documents over a real `QuorixHttpServer`: queries, inner hits
//! and aggregations on every level.
//!
//! The expected values were recorded from OpenSearch 3.10.1.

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

const MAPPING: &str = r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{
"comments":{"type":"nested","properties":{"author":{"type":"keyword"},
"replies":{"type":"nested","properties":{"who":{"type":"keyword"}}}}},
"reviews":{"type":"nested","properties":{"who":{"type":"keyword"}}}}}}"#;

const DOC_1: &str = r#"{"comments":[{"author":"a","replies":[{"who":"x"},{"who":"y"}]},
{"author":"b","replies":[{"who":"z"}]}],"reviews":[{"who":"r1"},{"who":"r2"}]}"#;
const DOC_2: &str = r#"{"comments":[{"author":"c"}]}"#;

async fn fixture() -> Node {
    let node = node().await;
    let (status, _) = node.call("PUT", "/nl", MAPPING).await;
    assert_eq!(status, StatusCode::OK);
    for (id, doc) in [("1", DOC_1), ("2", DOC_2)] {
        let (status, _) = node.call("PUT", &format!("/nl/_doc/{id}"), doc).await;
        assert!(status.is_success(), "{id}");
    }
    let (status, _) = node.call("POST", "/nl/_refresh", "").await;
    assert_eq!(status, StatusCode::OK);
    node
}

/// `(hit id, inner hits name, total, offsets of the inner hits)` of every hit.
fn inner_hit_offsets(value: &Value) -> Vec<(String, String, u64, Vec<String>)> {
    let mut out = Vec::new();
    for hit in value["hits"]["hits"].as_array().expect("hits") {
        for (name, inner) in hit["inner_hits"].as_object().expect("inner_hits") {
            let offsets = inner["hits"]["hits"]
                .as_array()
                .expect("inner hits")
                .iter()
                .map(|h| {
                    let mut parts = Vec::new();
                    let mut level = &h["_nested"];
                    while level.is_object() {
                        parts.push(format!("{}:{}", level["field"], level["offset"]));
                        level = &level["_nested"];
                    }
                    parts.join("/")
                })
                .collect();
            out.push((
                hit["_id"].as_str().expect("id").to_owned(),
                name.clone(),
                inner["hits"]["total"]["value"].as_u64().expect("total"),
                offsets,
            ));
        }
    }
    out
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|s| (*s).to_owned()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inner_hits_of_a_path_two_levels_down_list_the_documents_of_every_parent() {
    let node = fixture().await;
    let body = r#"{"query":{"nested":{"path":"comments.replies","query":{"match_all":{}},
"inner_hits":{"_source":false}}}}"#;
    let (status, value) = node.call("POST", "/nl/_search", body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        inner_hit_offsets(&value),
        vec![(
            "1".to_owned(),
            "comments.replies".to_owned(),
            3,
            strings(&[
                "\"comments\":0/\"replies\":0",
                "\"comments\":0/\"replies\":1",
                "\"comments\":1/\"replies\":0"
            ])
        )]
    );
    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nested_documents_of_other_paths_are_neither_children_nor_siblings() {
    let node = fixture().await;
    let body = r#"{"query":{"nested":{"path":"reviews","query":{"match_all":{}},
"inner_hits":{"_source":false}}}}"#;
    let (_, value) = node.call("POST", "/nl/_search", body).await;
    assert_eq!(
        inner_hit_offsets(&value),
        vec![(
            "1".to_owned(),
            "reviews".to_owned(),
            2,
            strings(&["\"reviews\":0", "\"reviews\":1"])
        )]
    );
    // The replies sit in the blocks of the comments but are not comments.
    let body = r#"{"query":{"nested":{"path":"comments","query":{"match_all":{}},
"inner_hits":{"size":0}}}}"#;
    let (_, value) = node.call("POST", "/nl/_search", body).await;
    let totals: Vec<u64> = inner_hit_offsets(&value).iter().map(|h| h.2).collect();
    assert_eq!(totals, vec![2, 1]);
    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nested_aggregations_count_the_documents_of_their_own_path() {
    let node = fixture().await;
    let body = r#"{"size":0,"aggs":{"c":{"nested":{"path":"comments"}},
"r":{"nested":{"path":"comments.replies"},"aggs":{"w":{"terms":{"field":"comments.replies.who"}}}}}}"#;
    let (_, value) = node.call("POST", "/nl/_search", body).await;
    assert_eq!(value["aggregations"]["c"]["doc_count"], 3);
    assert_eq!(value["aggregations"]["r"]["doc_count"], 3);
    let keys: Vec<&str> = value["aggregations"]["r"]["w"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| b["key"].as_str().expect("key"))
        .collect();
    assert_eq!(keys, vec!["x", "y", "z"]);
    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_nested_query_on_an_unmapped_path_is_refused_unless_told_to_ignore_it() {
    let node = fixture().await;
    let body = r#"{"query":{"nested":{"path":"nope","query":{"match_all":{}}}}}"#;
    let (status, value) = node.call("POST", "/nl/_search", body).await;
    assert_eq!(status.as_u16(), 400);
    assert_eq!(
        value["error"]["root_cause"][0]["reason"],
        "failed to create query: [nested] failed to find nested object under path [nope]"
    );
    let body =
        r#"{"query":{"nested":{"path":"nope","ignore_unmapped":true,"query":{"match_all":{}}}}}"#;
    let (_, value) = node.call("POST", "/nl/_search", body).await;
    assert_eq!(value["hits"]["total"]["value"], 0);
    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn documents_add_fields_below_a_mapped_nested_field() {
    let node = node().await;
    let mapping = r#"{"mappings":{"properties":{
"bare":{"type":"nested"},
"n":{"type":"nested","properties":{"a":{"type":"integer"},"r":{"type":"nested"}}}}}}"#;
    let (status, _) = node.call("PUT", "/nd", mapping).await;
    assert_eq!(status, StatusCode::OK);
    let doc = r#"{"bare":[{"x":1},{"x":2}],"n":[{"a":1,"b":2,"r":[{"y":3},{"y":4}]}]}"#;
    let (status, value) = node.call("PUT", "/nd/_doc/1?refresh=true", doc).await;
    assert!(status.is_success(), "{value}");
    let (_, value) = node.call("GET", "/nd/_mapping", "").await;
    assert_eq!(
        value["nd"]["mappings"]["properties"],
        serde_json::json!({
            "bare": {"type": "nested", "properties": {"x": {"type": "long"}}},
            "n": {"type": "nested", "properties": {
                "a": {"type": "integer"},
                "b": {"type": "long"},
                "r": {"type": "nested", "properties": {"y": {"type": "long"}}}
            }}
        })
    );
    for (path, field, term) in [("bare", "x", 2), ("n", "b", 2), ("n.r", "y", 4)] {
        let body = format!(
            r#"{{"query":{{"nested":{{"path":"{path}","query":{{"term":{{"{path}.{field}":{term}}}}},"inner_hits":{{}}}}}}}}"#
        );
        let (_, value) = node.call("POST", "/nd/_search", &body).await;
        assert_eq!(value["hits"]["total"]["value"], 1, "{path}: {value}");
        let inner = &value["hits"]["hits"][0]["inner_hits"][path]["hits"]["total"]["value"];
        assert_eq!(*inner, 1, "{path}");
    }
    // A later object of the same document follows the type that an earlier one gave the field.
    let doc = r#"{"bare":[{"z":"red"},{"z":7}]}"#;
    let (status, value) = node.call("PUT", "/nd/_doc/2?refresh=true", doc).await;
    assert!(status.is_success(), "{value}");
    let (_, value) = node.call("GET", "/nd/_mapping", "").await;
    let bare = &value["nd"]["mappings"]["properties"]["bare"]["properties"];
    assert_eq!(bare["z"]["type"], "text");
    node.shutdown().await;
}
