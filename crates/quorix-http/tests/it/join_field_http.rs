//! `join` fields over a real `QuorixHttpServer`: the mapping, the documents, the joining queries
//! and the joining aggregations.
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
"j":{"type":"join","relations":{"q":["a","c"],"a":"v"}},"t":{"type":"text"},"n":{"type":"integer"}}}}"#;

const BULK: &str = r#"{"index":{"_id":"q1"}}
{"j":"q","t":"red apple","n":1}
{"index":{"_id":"q2"}}
{"j":{"name":"q"},"t":"green pear","n":2}
{"index":{"_id":"q3"}}
{"j":"q","t":"red cherry","n":3}
{"index":{"_id":"a1","routing":"q1"}}
{"j":{"name":"a","parent":"q1"},"t":"red answer","n":10}
{"index":{"_id":"a2","routing":"q1"}}
{"j":{"name":"a","parent":"q1"},"t":"blue answer","n":20}
{"index":{"_id":"a3","routing":"q2"}}
{"j":{"name":"a","parent":"q2"},"t":"red answer two","n":30}
{"index":{"_id":"c1","routing":"q1"}}
{"j":{"name":"c","parent":"q1"},"t":"red comment","n":40}
{"index":{"_id":"v1","routing":"q1"}}
{"j":{"name":"v","parent":"a1"},"t":"red vote","n":50}
"#;

async fn search_ids(node: &Node, query: &str) -> Result<Vec<String>, String> {
    let body = format!(r#"{{"size":20,"query":{query}}}"#);
    let (status, value) = node.call("POST", "/jt/_search", &body).await;
    if status != StatusCode::OK {
        return Err(value["error"]["root_cause"][0]["reason"]
            .as_str()
            .unwrap_or_default()
            .to_owned());
    }
    let mut ids: Vec<String> = value["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").to_owned())
        .collect();
    ids.sort();
    Ok(ids)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn join_field_mapping_documents_and_queries() {
    let node = node().await;
    let (status, _) = node.call("PUT", "/jt", MAPPING).await;
    assert_eq!(status, StatusCode::OK);

    // The mapping comes back with the defaults of OpenSearch.
    let (_, mapping) = node.call("GET", "/jt/_mapping", "").await;
    assert_eq!(
        mapping["jt"]["mappings"]["properties"]["j"],
        serde_json::json!({
            "type": "join",
            "eager_global_ordinals": true,
            "relations": {"q": ["a", "c"], "a": "v"}
        })
    );

    // Relations can grow but not shrink, and an index holds one join field.
    let grow = r#"{"properties":{"j":{"type":"join","relations":{"q":["a","c","n"],"a":"v"}}}}"#;
    assert_eq!(
        node.call("PUT", "/jt/_mapping", grow).await.0,
        StatusCode::OK
    );
    let shrink = r#"{"properties":{"j":{"type":"join","relations":{"q":["a","n"],"a":"v"}}}}"#;
    let (status, error) = node.call("PUT", "/jt/_mapping", shrink).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error["error"]["reason"],
        "Mapper for [j] conflicts with existing mapping:\n[cannot remove child [c] in join field [j]]"
    );
    let second = r#"{"properties":{"k":{"type":"join","relations":{"x":"y"}}}}"#;
    let (status, error) = node.call("PUT", "/jt/_mapping", second).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        error["error"]["reason"],
        "Field [_parent_join] is defined more than once"
    );

    // Documents are checked.
    for (id, routing, doc, reason) in [
        (
            "z1",
            "",
            r#"{"j":"zzz"}"#,
            "unknown join name [zzz] for field [j]",
        ),
        (
            "z2",
            "?routing=q1",
            r#"{"j":"a"}"#,
            "[parent] is missing for join field [j]",
        ),
        (
            "z3",
            "",
            r#"{"j":{"name":"a","parent":"q1"}}"#,
            "[routing] is missing for join field [j]",
        ),
    ] {
        let path = format!("/jt/_doc/{id}{routing}");
        let (status, error) = node.call("PUT", &path, doc).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{id}");
        assert_eq!(error["error"]["caused_by"]["reason"], reason, "{id}");
    }

    let (_, bulk) = node.call("POST", "/jt/_bulk?refresh=true", BULK).await;
    assert_eq!(bulk["errors"], false);

    let cases: &[(&str, Result<&[&str], &str>)] = &[
        (
            r#"{"has_child":{"type":"a","query":{"match":{"t":"red"}}}}"#,
            Ok(&["q1", "q2"]),
        ),
        (
            r#"{"has_child":{"type":"a","query":{"match_all":{}},"min_children":2}}"#,
            Ok(&["q1"]),
        ),
        (
            r#"{"has_child":{"type":"a","query":{"match_all":{}},"max_children":1}}"#,
            Ok(&["q2"]),
        ),
        (
            r#"{"has_child":{"type":"v","query":{"match":{"t":"red"}}}}"#,
            Ok(&["a1"]),
        ),
        (
            r#"{"has_child":{"type":"q","query":{"match_all":{}}}}"#,
            Err("[has_child] join field [j] doesn't hold [q] as a child"),
        ),
        (
            r#"{"has_child":{"type":"q","query":{"match_all":{}},"ignore_unmapped":true}}"#,
            Ok(&[]),
        ),
        (
            r#"{"has_parent":{"parent_type":"q","query":{"match":{"t":"red"}}}}"#,
            Ok(&["a1", "a2", "c1"]),
        ),
        (
            r#"{"has_parent":{"parent_type":"a","query":{"match_all":{}}}}"#,
            Ok(&["v1"]),
        ),
        (
            r#"{"has_parent":{"parent_type":"v","query":{"match_all":{}}}}"#,
            Err("[has_parent] join field [j] doesn't hold [v] as a parent"),
        ),
        (r#"{"parent_id":{"type":"a","id":"q1"}}"#, Ok(&["a1", "a2"])),
        (r#"{"parent_id":{"type":"v","id":"a1"}}"#, Ok(&["v1"])),
        (
            r#"{"parent_id":{"type":"q","id":"q1"}}"#,
            Err("[parent_id] no relation found for child [q]"),
        ),
        (r#"{"term":{"j":"a"}}"#, Ok(&["a1", "a2", "a3"])),
        (r#"{"term":{"j#q":"q1"}}"#, Ok(&["a1", "a2", "c1", "q1"])),
    ];
    for (query, expected) in cases {
        let got = search_ids(&node, query).await;
        match expected {
            Ok(ids) => {
                let want: Vec<String> = ids.iter().map(|id| (*id).to_owned()).collect();
                assert_eq!(got, Ok(want), "{query}");
            }
            Err(reason) => assert_eq!(got, Err((*reason).to_owned()), "{query}"),
        }
    }

    // `has_child` scores like OpenSearch, and the hit carries its children.
    let body = r#"{"query":{"has_child":{"type":"a","query":{"match":{"t":"red"}},"score_mode":"sum","inner_hits":{}}}}"#;
    let (_, value) = node.call("POST", "/jt/_search", body).await;
    let hits = value["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 2);
    let inner = &hits[0]["inner_hits"]["a"]["hits"]["hits"][0];
    assert_eq!(hits[0]["_id"], "q1");
    assert_eq!(inner["_id"], "a1");
    assert_eq!(inner["_routing"], "q1");
    assert_eq!(inner["_source"]["j"]["parent"], "q1");

    // Aggregations: `type` is the child relation for both.
    let aggs = r#"{"size":0,"aggs":{
"c":{"children":{"type":"a"},"aggs":{"s":{"sum":{"field":"n"}},"p":{"parent":{"type":"a"}}}},
"p":{"parent":{"type":"v"}},
"u":{"children":{"type":"nope"}}}}"#;
    let (_, value) = node.call("POST", "/jt/_search", aggs).await;
    let a = &value["aggregations"];
    assert_eq!(a["c"]["doc_count"], 3);
    assert_eq!(a["c"]["s"]["value"], 60.0);
    assert_eq!(a["c"]["p"]["doc_count"], 2);
    assert_eq!(a["p"]["doc_count"], 1);
    assert_eq!(a["u"]["doc_count"], 0);

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parents_and_children_written_and_refreshed_one_by_one_still_join() {
    let node = node().await;
    let mapping = r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{
"j":{"type":"join","relations":{"q":"a"}},"t":{"type":"text"}}}}"#;
    let (status, _) = node.call("PUT", "/js", mapping).await;
    assert_eq!(status, StatusCode::OK);
    for id in ["q1", "q2", "q3"] {
        let doc = r#"{"j":"q","t":"red question"}"#;
        let (status, _) = node
            .call("PUT", &format!("/js/_doc/{id}?refresh=true"), doc)
            .await;
        assert!(status.is_success(), "{id}");
    }
    for (id, parent) in [("a1", "q1"), ("a2", "q1"), ("a3", "q2")] {
        let doc = format!(r#"{{"j":{{"name":"a","parent":"{parent}"}},"t":"red answer"}}"#);
        let path = format!("/js/_doc/{id}?routing={parent}&refresh=true");
        let (status, _) = node.call("PUT", &path, &doc).await;
        assert!(status.is_success(), "{id}");
    }
    let ids = |value: &Value| -> Vec<String> {
        value["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| h["_id"].as_str().expect("id").to_owned())
            .collect()
    };
    let cases = [
        (
            r#"{"query":{"has_child":{"type":"a","query":{"match_all":{}},"min_children":2}}}"#,
            vec!["q1"],
        ),
        (
            r#"{"query":{"has_child":{"type":"a","query":{"match_all":{}},"max_children":1}}}"#,
            vec!["q2"],
        ),
        (
            r#"{"query":{"has_parent":{"parent_type":"q","query":{"ids":{"values":["q1"]}}}}}"#,
            vec!["a1", "a2"],
        ),
    ];
    for (body, expected) in cases {
        let (_, value) = node.call("POST", "/js/_search", body).await;
        assert_eq!(ids(&value), expected, "{body}");
    }
    // The hits keep the routing they were written with and carry their children.
    let body = r#"{"query":{"has_child":{"type":"a","query":{"match_all":{}},"inner_hits":{"_source":false}}}}"#;
    let (_, value) = node.call("POST", "/js/_search", body).await;
    let inner: Vec<Vec<String>> = value["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| ids(&h["inner_hits"]["a"]))
        .collect();
    assert_eq!(inner, vec![vec!["a1", "a2"], vec!["a3"]]);
    let (_, value) = node.call("GET", "/js/_doc/a3?routing=q2", "").await;
    assert_eq!(value["_routing"], "q2");
    node.shutdown().await;
}

/// The names `jan` and `jc0` have the same Java string hash.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_over_several_indices_joins_each_index_on_its_own() {
    let node = node().await;
    let mapping = r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{
"j":{"type":"join","relations":{"q":"a"}},"t":{"type":"text"}}}}"#;
    for index in ["jan", "jc0", "jplain"] {
        let (status, _) = node.call("PUT", &format!("/{index}"), mapping).await;
        assert_eq!(status, StatusCode::OK, "{index}");
    }
    let parent = r#"{"j":"q","t":"red"}"#;
    let child = |parent: &str| format!(r#"{{"j":{{"name":"a","parent":"{parent}"}},"t":"red"}}"#);
    let docs = [
        ("jan", "q1", parent.to_owned()),
        ("jan", "q2", parent.to_owned()),
        ("jan", "a2", child("q2")),
        ("jc0", "a1", child("q1")),
        ("jplain", "p1", r#"{"t":"red"}"#.to_owned()),
    ];
    for (index, id, doc) in &docs {
        let path = format!("/{index}/_doc/{id}?routing=r&refresh=true");
        let (status, _) = node.call("PUT", &path, doc).await;
        assert!(status.is_success(), "{index}/{id}");
    }
    let cases = [
        (
            r#"{"query":{"has_child":{"type":"a","query":{"match_all":{}}}}}"#,
            vec!["jan/q2"],
        ),
        (
            r#"{"query":{"has_parent":{"parent_type":"q","query":{"match_all":{}}}}}"#,
            vec!["jan/a2"],
        ),
    ];
    for (body, expected) in cases {
        let (_, value) = node.call("POST", "/jan,jc0,jplain/_search", body).await;
        let found: Vec<String> = value["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| {
                let part = |key: &str| h[key].as_str().expect("text").to_owned();
                format!("{}/{}", part("_index"), part("_id"))
            })
            .collect();
        assert_eq!(found, expected, "{body}");
        assert_eq!(value["_shards"]["failed"], 0, "{body}");
    }
    node.shutdown().await;
}
