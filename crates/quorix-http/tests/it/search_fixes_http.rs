//! Search checks that follow OpenSearch 3.10.1: date bounds, sort `unmapped_type`, nested object
//! limits, mapping `boost` and phrases on fields without positions.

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

async fn bulk(n: &Node, index: &str, docs: &[(String, String)]) {
    let mut body = String::new();
    for (id, src) in docs {
        body.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{id}\"}}}}\n{src}\n"
        ));
    }
    let (status, reply) = n.call("POST", "/_bulk?refresh=true", &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["errors"], false, "bulk: {reply}");
}

async fn put(n: &Node, index: &str, body: Value) {
    let (status, reply) = n.call("PUT", &format!("/{index}"), &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "create {index}: {reply}");
}

async fn search(n: &Node, index: &str, body: Value) -> (StatusCode, Value) {
    n.call("POST", &format!("/{index}/_search"), &body.to_string())
        .await
}

#[tokio::test(flavor = "multi_thread")]
async fn date_bounds_must_fit_their_format() {
    let n = node().await;
    put(
        &n,
        "d1",
        json!({"settings": {"number_of_replicas": 0},
               "mappings": {"properties": {"day": {"type": "date", "format": "dd/MM/yyyy"}}}}),
    )
    .await;
    bulk(&n, "d1", &[("1".into(), r#"{"day":"05/01/2024"}"#.into())]).await;
    // The field format reads the bound.
    let (status, reply) = search(
        &n,
        "d1",
        json!({"query": {"range": {"day": {"gte": "01/01/2024"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 1);
    // An ISO bound does not fit the field format.
    let (status, _) = search(
        &n,
        "d1",
        json!({"query": {"range": {"day": {"gte": "2024-01-01"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // A bound does not fit the format of the query.
    let (status, _) = search(
        &n,
        "d1",
        json!({"query": {"range": {"day": {"gte": "05/01/2024", "format": "yyyy-MM-dd"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // A date math unit that does not exist.
    let (status, _) = search(
        &n,
        "d1",
        json!({"query": {"range": {"day": {"gte": "now+1x"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn sort_unmapped_type_and_missing_are_checked() {
    let n = node().await;
    put(
        &n,
        "s1",
        json!({"settings": {"number_of_replicas": 0},
               "mappings": {"properties": {"n": {"type": "long"}}}}),
    )
    .await;
    bulk(&n, "s1", &[("1".into(), r#"{"n":1}"#.into())]).await;
    let (status, reply) = search(
        &n,
        "s1",
        json!({"sort": [{"nosuch": {"unmapped_type": "long"}}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(
        reply["hits"]["hits"][0]["sort"][0].to_string(),
        "9223372036854775807"
    );
    for bad in ["text", "bogus", "geo_point", "scaled_float", "binary"] {
        let (status, _) = search(
            &n,
            "s1",
            json!({"sort": [{"nosuch": {"unmapped_type": bad}}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "unmapped_type {bad}");
    }
    // A `missing` that a number cannot read.
    let (status, _) = search(&n, "s1", json!({"sort": [{"n": {"missing": "abc"}}]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // `order` is read without regard to case, and only as a string.
    let (status, _) = search(&n, "s1", json!({"sort": [{"n": {"order": "ASC"}}]})).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = search(&n, "s1", json!({"sort": [{"n": {"order": 1}}]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn nested_objects_limit_applies_at_indexing() {
    let n = node().await;
    put(
        &n,
        "n1",
        json!({"settings": {"number_of_replicas": 0, "index.mapping.nested_objects.limit": 2},
               "mappings": {"properties": {"c": {"type": "nested"}}}}),
    )
    .await;
    let (status, reply) = n
        .call("PUT", "/n1/_doc/1", r#"{"c":[{"a":1},{"a":2},{"a":3}]}"#)
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    let (status, reply) = n
        .call("PUT", "/n1/_doc/2", r#"{"c":[{"a":1},{"a":2}]}"#)
        .await;
    assert!(status.is_success(), "{reply}");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn mapping_boost_and_positionless_phrases() {
    let n = node().await;
    put(
        &n,
        "b1",
        json!({"settings": {"number_of_replicas": 0},
               "mappings": {"properties": {
                   "plain": {"type": "text"},
                   "loud": {"type": "text", "boost": 3},
                   "flat": {"type": "text", "index_options": "docs"}}}}),
    )
    .await;
    bulk(
        &n,
        "b1",
        &[(
            "1".into(),
            r#"{"plain":"quick fox","loud":"quick fox","flat":"quick fox"}"#.into(),
        )],
    )
    .await;
    let score = |field: &'static str| json!({"query": {"query_string": {"query": "quick", "fields": [field]}}});
    let (_, plain) = search(&n, "b1", score("plain")).await;
    let (_, loud) = search(&n, "b1", score("loud")).await;
    let p = plain["hits"]["max_score"].as_f64().expect("plain score");
    let l = loud["hits"]["max_score"].as_f64().expect("loud score");
    assert!((l / p - 3.0).abs() < 1e-3, "plain {p} loud {l}");
    // An explicit field without positions refuses a phrase.
    let (status, reply) = search(
        &n,
        "b1",
        json!({"query": {"query_string": {"query": "\"quick fox\"", "default_field": "flat"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    // With implicit fields the same phrase runs on the fields that have positions.
    let (status, reply) = search(
        &n,
        "b1",
        json!({"query": {"query_string": {"query": "\"quick fox\""}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 1);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn date_range_aggregation_reads_bounds_strictly() {
    let n = node().await;
    put(
        &n,
        "g1",
        json!({"settings": {"number_of_replicas": 0},
               "mappings": {"properties": {
                   "day": {"type": "date", "format": "dd/MM/yyyy"},
                   "at": {"type": "date"}}}}),
    )
    .await;
    bulk(
        &n,
        "g1",
        &[(
            "1".into(),
            r#"{"day":"05/01/2024","at":"2024-01-05"}"#.into(),
        )],
    )
    .await;
    let agg = |field: &str, range: Value| json!({"size": 0, "aggs": {"a": {"date_range": {"field": field, "ranges": [range]}}}});
    // A `null` bound is no bound.
    let (status, reply) = search(&n, "g1", agg("at", json!({"from": null}))).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["aggregations"]["a"]["buckets"][0]["key"], "*-*");
    // The field format reads the bound; an ISO date does not fit it.
    let (status, _) = search(&n, "g1", agg("day", json!({"from": "05/01/2024"}))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = search(&n, "g1", agg("day", json!({"from": "2024-01-05"}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = search(&n, "g1", agg("at", json!({"from": "2024-01-05||+1q"}))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // An unknown time zone name is refused, in queries and aggregations.
    let (status, _) = search(
        &n,
        "g1",
        json!({"query": {"range": {"at": {"gte": "2024-01-05", "time_zone": "Nowhere/Land"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // An expanded year with a sign is a date of the default format.
    let (status, reply) = search(
        &n,
        "g1",
        json!({"query": {"range": {"at": {"gte": "+002024-01-05"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 1);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn sort_missing_is_read_as_the_type_of_the_field() {
    let n = node().await;
    put(
        &n,
        "m1",
        json!({"settings": {"number_of_replicas": 0},
               "mappings": {"properties": {
                   "n": {"type": "long"}, "k": {"type": "keyword"},
                   "bin": {"type": "binary", "doc_values": true},
                   "o": {"type": "nested"}}}}),
    )
    .await;
    bulk(
        &n,
        "m1",
        &[
            ("1".into(), r#"{"n":1,"k":"a"}"#.into()),
            ("2".into(), r#"{"z":1}"#.into()),
        ],
    )
    .await;
    // A numeric string is a number for a number field and a number is text for a keyword.
    let (_, reply) = search(&n, "m1", json!({"sort": [{"n": {"missing": "5"}}]})).await;
    assert_eq!(reply["hits"]["hits"][1]["sort"][0], 5);
    let (_, reply) = search(&n, "m1", json!({"sort": [{"k": {"missing": 7}}]})).await;
    assert_eq!(reply["hits"]["hits"][0]["sort"][0], "7");
    // Whole-number types do not read exponents; objects and binary fields cannot be sorted on.
    for sort in [
        json!({"n": {"missing": "1e3"}}),
        json!({"bin": {}}),
        json!({"o": {}}),
    ] {
        let (status, _) = search(&n, "m1", json!({"sort": [sort]})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn dynamic_nested_fields_respect_their_limit() {
    let n = node().await;
    put(
        &n,
        "l1",
        json!({"settings": {"number_of_replicas": 0, "index.mapping.nested_fields.limit": 1},
               "mappings": {"dynamic_templates": [
                   {"n": {"match": "dn*", "mapping": {"type": "nested"}}}]}}),
    )
    .await;
    let (status, reply) = n.call("PUT", "/l1/_doc/1", r#"{"dn1":[{"a":1}]}"#).await;
    assert!(status.is_success(), "{reply}");
    let (status, _) = n.call("PUT", "/l1/_doc/2", r#"{"dn2":[{"a":1}]}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    // The settings `mapping.depth.limit` and `field_name_length.limit` can be changed.
    let (status, reply) = n
        .call(
            "PUT",
            "/l1/_settings",
            r#"{"index":{"mapping.depth.limit":5,"mapping.field_name_length.limit":100}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    n.shutdown().await;
}
