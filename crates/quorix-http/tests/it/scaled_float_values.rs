//! `scaled_float` values over a real `QuorixHttpServer`.
//!
//! The mapping, documents and expected answers were recorded from OpenSearch 3.10.1: every
//! consumer reads the stored `round(value * scaling_factor)` long as `stored * (1.0 / factor)`,
//! every query type rounds its literal to the nearest stored long, and `collapse` on a
//! `scaled_float` is rejected.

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

const MAPPING: &str = r#"{"mappings":{"properties":{"k":{"type":"keyword"},"t":{"type":"text"},"sf":{"type":"scaled_float","scaling_factor":100},"i":{"type":"integer"}}}}"#;

const DOCS: [&str; 5] = [
    r#"{"k":"a","t":"quick brown fox","sf":1.23,"i":1}"#,
    r#"{"k":"b","t":"lazy dog","sf":1.235,"i":2}"#,
    r#"{"k":"c","t":"brown dog","sf":10,"i":3}"#,
    r#"{"k":"a","t":"fox","sf":-0.005,"i":4}"#,
    r#"{"k":"d","t":"quick quick fox","sf":99.999,"i":5}"#,
];

/// `(query, expected hit ids)`; the same literal must select the same documents through
/// `term`, `match`, `query_string` (term, range and comparison forms) and `simple_query_string`.
const CASES: &[(&str, &str)] = &[
    (r#"{"match":{"sf":1.23}}"#, "[0]"),
    (r#"{"query_string":{"query":"sf:\"1.23\""}}"#, "[0]"),
    (
        r#"{"query_string":{"query":"sf:[1.23 TO *]"}}"#,
        "[0,1,2,4]",
    ),
    (r#"{"query_string":{"query":"sf:>=1.23"}}"#, "[0,1,2,4]"),
    (r#"{"match":{"sf":1.235}}"#, "[1]"),
    (r#"{"query_string":{"query":"sf:\"1.235\""}}"#, "[1]"),
    (r#"{"query_string":{"query":"sf:[1.235 TO *]"}}"#, "[1,2,4]"),
    (r#"{"query_string":{"query":"sf:>=1.235"}}"#, "[1,2,4]"),
    (r#"{"match":{"sf":1.24}}"#, "[1]"),
    (r#"{"query_string":{"query":"sf:\"1.24\""}}"#, "[1]"),
    (r#"{"query_string":{"query":"sf:[1.24 TO *]"}}"#, "[1,2,4]"),
    (r#"{"query_string":{"query":"sf:>=1.24"}}"#, "[1,2,4]"),
    (r#"{"match":{"sf":1.2349}}"#, "[0]"),
    (r#"{"term":{"sf":1.2349}}"#, "[0]"),
    (r#"{"query_string":{"query":"sf:\"1.2349\""}}"#, "[0]"),
    (
        r#"{"query_string":{"query":"sf:[1.2349 TO *]"}}"#,
        "[0,1,2,4]",
    ),
    (r#"{"query_string":{"query":"sf:>=1.2349"}}"#, "[0,1,2,4]"),
    (r#"{"match":{"sf":-0.005}}"#, "[3]"),
    (r#"{"query_string":{"query":"sf:\"-0.005\""}}"#, "[3]"),
    (r#"{"query_string":{"query":"sf:>=-0.005"}}"#, "[0,1,2,3,4]"),
    (r#"{"match":{"sf":100}}"#, "[4]"),
    (r#"{"query_string":{"query":"sf:\"100\""}}"#, "[4]"),
    (r#"{"query_string":{"query":"sf:[100 TO *]"}}"#, "[4]"),
    (r#"{"query_string":{"query":"sf:>=100"}}"#, "[4]"),
    (r#"{"match":{"sf":10}}"#, "[2]"),
    (r#"{"query_string":{"query":"sf:[10 TO *]"}}"#, "[2,4]"),
    (r#"{"query_string":{"query":"sf:>=10"}}"#, "[2,4]"),
    (
        r#"{"simple_query_string":{"query":"1.2349","fields":["sf"]}}"#,
        "[0]",
    ),
    (r#"{"multi_match":{"query":"1.24","fields":["sf"]}}"#, "[1]"),
];

async fn seeded(n: &Node) {
    let (st, r) = n.call("PUT", "/tmp_fix_known", MAPPING).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let mut body = String::new();
    for (i, doc) in DOCS.iter().enumerate() {
        body.push_str(&format!(
            "{{\"index\":{{\"_index\":\"tmp_fix_known\",\"_id\":\"{i}\"}}}}\n{doc}\n"
        ));
    }
    let (status, reply) = n.call("POST", "/_bulk?refresh=true", &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["errors"], false, "bulk: {reply}");
}

fn hit_ids(v: &Value) -> String {
    let mut ids: Vec<u32> = v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").parse().expect("numeric id"))
        .collect();
    ids.sort_unstable();
    format!(
        "[{}]",
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
    )
}

async fn search(n: &Node, body: &str) -> (StatusCode, Value) {
    n.call("POST", "/tmp_fix_known/_search", body).await
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scaled_float_queries_match_opensearch() {
    let n = node().await;
    seeded(&n).await;
    let mut failures = Vec::new();
    for (query, expected) in CASES {
        let body = format!(r#"{{"size":20,"sort":["_doc"],"query":{query}}}"#);
        let (status, value) = search(&n, &body).await;
        assert_eq!(status, StatusCode::OK, "{query}: {value}");
        let got = hit_ids(&value);
        if got != *expected {
            failures.push(format!("{query}: expected {expected}, got {got}"));
        }
    }
    n.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scaled_float_aggregations_decode_the_stored_long() {
    let n = node().await;
    seeded(&n).await;

    let (_, v) = search(&n, r#"{"size":0,"aggs":{"a":{"terms":{"field":"sf"}}}}"#).await;
    let keys: Vec<f64> = v["aggregations"]["a"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| b["key"].as_f64().expect("key"))
        .collect();
    assert_eq!(keys, vec![0.0, 1.23, 1.24, 10.0, 100.0]);

    let (_, v) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"extended_stats":{"field":"sf"}},"mx":{"max":{"field":"sf"}},"mn":{"min":{"field":"sf"}}}}"#,
    )
    .await;
    let stats = &v["aggregations"]["a"];
    assert_eq!(stats["count"], 5);
    assert_eq!(stats["min"].as_f64(), Some(0.0));
    assert_eq!(stats["max"].as_f64(), Some(100.0));
    assert!((stats["avg"].as_f64().expect("avg") - 22.494).abs() < 1e-9);
    assert!((stats["sum"].as_f64().expect("sum") - 112.47).abs() < 1e-9);
    assert!((stats["sum_of_squares"].as_f64().expect("ss") - 10103.0505).abs() < 1e-6);
    assert_eq!(v["aggregations"]["mx"]["value"].as_f64(), Some(100.0));
    assert_eq!(v["aggregations"]["mn"]["value"].as_f64(), Some(0.0));

    let (_, v) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"percentiles":{"field":"sf"}}}}"#,
    )
    .await;
    let p = &v["aggregations"]["a"]["values"];
    assert_eq!(p["25.0"].as_f64(), Some(1.23));
    assert_eq!(p["50.0"].as_f64(), Some(1.24));
    assert_eq!(p["75.0"].as_f64(), Some(10.0));
    assert_eq!(p["95.0"].as_f64(), Some(100.0));

    let (_, v) = search(
        &n,
        r#"{"size":0,"query":{"range":{"sf":{"lte":100}}},"aggs":{"a":{"histogram":{"field":"sf","interval":0.5,"min_doc_count":1}}}}"#,
    )
    .await;
    let buckets: Vec<(f64, u64)> = v["aggregations"]["a"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| {
            (
                b["key"].as_f64().expect("key"),
                b["doc_count"].as_u64().expect("count"),
            )
        })
        .collect();
    assert_eq!(buckets, vec![(0.0, 1), (1.0, 2), (10.0, 1), (100.0, 1)]);

    let (_, v) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"range":{"field":"sf","ranges":[{"to":1.23},{"from":1.23,"to":3},{"from":3}]}}}}"#,
    )
    .await;
    let counts: Vec<u64> = v["aggregations"]["a"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| b["doc_count"].as_u64().expect("count"))
        .collect();
    assert_eq!(counts, vec![1, 2, 2]);

    let (_, v) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"composite":{"sources":[{"x":{"terms":{"field":"sf"}}}]}}}}"#,
    )
    .await;
    assert_eq!(
        v["aggregations"]["a"]["after_key"]["x"].as_f64(),
        Some(100.0)
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scaled_float_fields_and_scripts_decode_the_stored_long() {
    let n = node().await;
    seeded(&n).await;
    let expected = [1.23, 1.24, 10.0, 0.0, 100.0];

    for body in [
        r#"{"docvalue_fields":["sf"],"_source":false,"sort":["i"]}"#,
        r#"{"fields":["sf"],"_source":false,"sort":["i"]}"#,
    ] {
        let (_, v) = search(&n, body).await;
        let got: Vec<f64> = v["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| nums(&h["fields"]["sf"])[0])
            .collect();
        assert_eq!(got, expected, "{body}");
    }

    let (_, v) = search(
        &n,
        r#"{"script_fields":{"v":{"script":"doc['sf'].size()==0 ? null : doc['sf'].value"}},"sort":["i"]}"#,
    )
    .await;
    let got: Vec<f64> = v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| nums(&h["fields"]["v"])[0])
        .collect();
    assert_eq!(got, expected);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn collapse_on_scaled_float_is_rejected() {
    let n = node().await;
    seeded(&n).await;
    let (status, v) = search(&n, r#"{"collapse":{"field":"sf"},"sort":["i"]}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["type"], "search_phase_execution_exception");
    assert_eq!(v["error"]["reason"], "all shards failed");
    assert_eq!(
        v["error"]["root_cause"][0]["reason"],
        "unknown type for collapse field `sf`, only keywords and numbers are accepted"
    );
    n.shutdown().await;
}

/// `filter` / `filters` aggregations, `script_score` and function filters encode their
/// `scaled_float` literals like the top-level query does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scaled_float_literals_in_nested_query_positions_are_encoded() {
    let n = node().await;
    seeded(&n).await;

    let (_, v) = search(
        &n,
        r#"{"size":0,"aggs":{"f":{"filter":{"range":{"sf":{"gte":1.24}}}},"t":{"filter":{"term":{"sf":1.23}}},"g":{"filter":{"range":{"sf":{"gte":10}}}},"m":{"filters":{"filters":{"lo":{"term":{"sf":1.2349}},"hi":{"range":{"sf":{"gte":10}}}}}}}}"#,
    )
    .await;
    let a = &v["aggregations"];
    assert_eq!(a["f"]["doc_count"], 3, "{v}");
    assert_eq!(a["t"]["doc_count"], 1, "{v}");
    assert_eq!(a["g"]["doc_count"], 2, "{v}");
    assert_eq!(a["m"]["buckets"]["lo"]["doc_count"], 1, "{v}");
    assert_eq!(a["m"]["buckets"]["hi"]["doc_count"], 2, "{v}");

    let (status, v) = search(
        &n,
        r#"{"size":20,"query":{"script_score":{"query":{"range":{"sf":{"gte":10}}},"script":{"source":"1"}}}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(hit_ids(&v), "[2,4]");

    let (status, v) = search(
        &n,
        r#"{"size":20,"query":{"function_score":{"query":{"match_all":{}},"functions":[{"filter":{"term":{"sf":1.23}},"weight":5}],"boost_mode":"replace","min_score":5}}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(hit_ids(&v), "[0]");
    n.shutdown().await;
}

/// A lenient `query_string` that names a `scaled_float` field next to a text field drops the
/// clause on the number field instead of failing the request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lenient_query_string_skips_text_on_a_scaled_float_field() {
    let n = node().await;
    seeded(&n).await;
    let (status, v) = search(
        &n,
        r#"{"size":20,"query":{"query_string":{"query":"fox","fields":["t","sf"],"lenient":true}}}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(hit_ids(&v), "[0,3,4]");
    n.shutdown().await;
}

/// `fields` on a `float` that `_source` lookup cannot reach (object array) falls back to doc
/// values.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn float_fields_inside_object_arrays_fall_back_to_doc_values() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"arr":{"properties":{"f":{"type":"float"}}}}}}"#;
    let (st, r) = n.call("PUT", "/tmp_float_arr", mapping).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let (st, r) = n
        .call(
            "PUT",
            "/tmp_float_arr/_doc/1?refresh=true",
            r#"{"arr":[{"f":1.5},{"f":2.5}]}"#,
        )
        .await;
    assert!(st.is_success(), "{r}");
    let (st, v) = n
        .call(
            "POST",
            "/tmp_float_arr/_search",
            r#"{"fields":["arr.f"],"_source":false}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(
        v["hits"]["hits"][0]["fields"]["arr.f"],
        serde_json::json!([1.5, 2.5])
    );
    n.shutdown().await;
}
