//! `_seq_no` as a field of queries, sorts, aggregations, scores and scripts, refused `random_score`
//! fields, and sorting on `flat_object` subfields over a real `QuorixHttpServer`.
//!
//! Documents and expected answers follow OpenSearch 3.10.1: eight documents are indexed in one
//! bulk, then `3` is updated, `5` deleted and `9` indexed, which leaves the sequence numbers
//! `1:0 2:1 4:3 6:5 7:6 8:7 3:8 9:10`.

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

const MAPPING: &str = r#"{
  "settings":{"number_of_shards":1,"number_of_replicas":0},
  "mappings":{"properties":{
    "t":{"type":"text"},"k":{"type":"keyword"},"n":{"type":"long"},"fo":{"type":"flat_object"}
  }}
}"#;

async fn seeded(n: &Node) {
    let (st, _) = n.call("PUT", "/tmp_meta", MAPPING).await;
    assert_eq!(st, StatusCode::OK);
    let mut bulk = String::new();
    for i in 1..=8 {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_id\":\"{i}\"}}}}\n{{\"t\":\"w{}\",\"k\":\"k{}\",\"n\":{i},\"fo\":{{\"lvl\":{{\"z\":\"v{}\"}}}}}}\n",
            i % 3,
            i % 2,
            i
        ));
    }
    let (st, v) = n.call("POST", "/tmp_meta/_bulk?refresh=true", &bulk).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    for (method, path, body) in [
        (
            "POST",
            "/tmp_meta/_update/3?refresh=true",
            r#"{"doc":{"n":33}}"#,
        ),
        ("DELETE", "/tmp_meta/_doc/5?refresh=true", ""),
        (
            "PUT",
            "/tmp_meta/_doc/9?refresh=true",
            r#"{"t":"w0","k":"k1","n":9}"#,
        ),
    ] {
        let (st, v) = n.call(method, path, body).await;
        assert!(st.is_success(), "{method} {path}: {v}");
    }
}

fn hit_ids(v: &Value) -> Vec<String> {
    v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("_id").to_owned())
        .collect()
}

async fn search(n: &Node, body: &str) -> Value {
    let (st, v) = n.call("POST", "/tmp_meta/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{body}: {v}");
    v
}

async fn ids(n: &Node, body: &str) -> Vec<String> {
    hit_ids(&search(n, body).await)
}

fn sorted(mut ids: Vec<String>) -> Vec<String> {
    ids.sort();
    ids
}

async fn error_of(n: &Node, body: &str) -> (Value, Value) {
    let (st, v) = n.call("POST", "/tmp_meta/_search", body).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}: {v}");
    (v["error"]["root_cause"][0].clone(), v)
}

fn assert_close(actual: &Value, expected: f64) {
    let actual = actual.as_f64().expect("number");
    assert!(
        (actual - expected).abs() < 1.0e-3,
        "{actual} is not {expected}"
    );
}

#[tokio::test]
async fn seq_no_is_searched_like_a_long() {
    let n = node().await;
    seeded(&n).await;
    assert_eq!(ids(&n, r#"{"query":{"term":{"_seq_no":3}}}"#).await, ["4"]);
    assert_eq!(ids(&n, r#"{"query":{"match":{"_seq_no":3}}}"#).await, ["4"]);
    assert_eq!(
        ids(&n, r#"{"query":{"terms":{"_seq_no":[1,4,100]}}}"#).await,
        ["2"]
    );
    assert_eq!(
        sorted(ids(&n, r#"{"query":{"range":{"_seq_no":{"gte":4}}}}"#).await),
        ["3", "6", "7", "8", "9"]
    );
    assert_eq!(
        sorted(ids(&n, r#"{"query":{"range":{"_seq_no":{"gt":2,"lt":6}}}}"#).await),
        ["4", "6"]
    );
    assert_eq!(
        search(&n, r#"{"query":{"exists":{"field":"_seq_no"}}}"#).await["hits"]["total"]["value"],
        8
    );
    assert_eq!(
        ids(
            &n,
            r#"{"query":{"query_string":{"query":"_seq_no:[2 TO 4]"}}}"#
        )
        .await,
        ["4"]
    );
    let (count_status, count) = n
        .call(
            "POST",
            "/tmp_meta/_count",
            r#"{"query":{"range":{"_seq_no":{"gte":3}}}}"#,
        )
        .await;
    assert_eq!(count_status, StatusCode::OK);
    assert_eq!(count["count"], 6);
    n.shutdown().await;
}

#[tokio::test]
async fn seq_no_values_that_are_not_sequence_numbers_are_refused() {
    let n = node().await;
    seeded(&n).await;
    for (query, reason) in [
        (
            r#"{"term":{"_seq_no":2.5}}"#,
            "failed to create query: Value [2.5] has a decimal part",
        ),
        (
            r#"{"term":{"_seq_no":"abc"}}"#,
            "failed to create query: For input string: \"abc\"",
        ),
        (
            r#"{"terms":{"_seq_no":["a"]}}"#,
            "failed to create query: For input string: \"a\"",
        ),
        (
            r#"{"range":{"_seq_no":{"gte":1.5}}}"#,
            "failed to create query: Value [1.5] has a decimal part",
        ),
        (
            r#"{"range":{"_seq_no":{"lte":"x"}}}"#,
            "failed to create query: For input string: \"x\"",
        ),
        (
            r#"{"match":{"_seq_no":"abc"}}"#,
            "failed to create query: For input string: \"abc\"",
        ),
    ] {
        let (root, _) = error_of(&n, &format!(r#"{{"query":{query}}}"#)).await;
        assert_eq!(root["type"], "query_shard_exception", "{query}");
        assert_eq!(root["reason"], reason, "{query}");
    }
    // Text that Java reads as a number is accepted.
    assert_eq!(
        sorted(ids(&n, r#"{"query":{"range":{"_seq_no":{"gte":"6"}}}}"#).await),
        ["3", "7", "8", "9"]
    );
    n.shutdown().await;
}

#[tokio::test]
async fn seq_no_sorts_pages_and_survives_a_merge() {
    let n = node().await;
    seeded(&n).await;
    for round in 0..2 {
        let v = search(&n, r#"{"sort":[{"_seq_no":"asc"}],"size":20}"#).await;
        assert_eq!(
            hit_ids(&v),
            ["1", "2", "4", "6", "7", "8", "3", "9"],
            "round {round}"
        );
        let values: Vec<i64> = v["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| h["sort"][0].as_i64().expect("sort value"))
            .collect();
        assert_eq!(values, [0, 1, 3, 5, 6, 7, 8, 10], "round {round}");
        assert_eq!(
            ids(&n, r#"{"sort":[{"_seq_no":"desc"}],"size":20}"#).await,
            ["9", "3", "8", "7", "6", "4", "2", "1"]
        );
        assert_eq!(
            ids(
                &n,
                r#"{"sort":[{"_seq_no":"asc"}],"search_after":[3],"size":20}"#
            )
            .await,
            ["6", "7", "8", "3", "9"]
        );
        assert_eq!(
            ids(
                &n,
                r#"{"sort":[{"_seq_no":"desc"}],"search_after":[5],"size":3}"#
            )
            .await,
            ["4", "2", "1"]
        );
        let (st, _) = n
            .call("POST", "/tmp_meta/_forcemerge?max_num_segments=1", "")
            .await;
        assert_eq!(st, StatusCode::OK);
    }
    n.shutdown().await;
}

#[tokio::test]
async fn seq_no_feeds_doc_values_aggregations_scores_and_scripts() {
    let n = node().await;
    seeded(&n).await;
    let v = search(
        &n,
        r#"{"sort":[{"_seq_no":"asc"}],"docvalue_fields":["_seq_no"],"size":2}"#,
    )
    .await;
    assert_eq!(
        v["hits"]["hits"][0]["fields"]["_seq_no"],
        serde_json::json!([0])
    );
    assert_eq!(
        v["hits"]["hits"][1]["fields"]["_seq_no"],
        serde_json::json!([1])
    );
    let (root, _) = error_of(
        &n,
        r#"{"docvalue_fields":[{"field":"_seq_no","format":"0000"}]}"#,
    )
    .await;
    assert_eq!(
        root["reason"],
        "Field [_seq_no] of type [_seq_no] does not support custom formats"
    );

    let v = search(
        &n,
        r#"{"size":0,"aggs":{"mn":{"min":{"field":"_seq_no"}},"mx":{"max":{"field":"_seq_no"}},
            "sm":{"sum":{"field":"_seq_no"}},"vc":{"value_count":{"field":"_seq_no"}},
            "h":{"histogram":{"field":"_seq_no","interval":4}},
            "t":{"terms":{"field":"_seq_no","size":3,"order":{"_key":"desc"}}}}}"#,
    )
    .await;
    let aggs = &v["aggregations"];
    assert_eq!(aggs["mn"]["value"], 0.0);
    assert_eq!(aggs["mx"]["value"], 10.0);
    assert_eq!(aggs["sm"]["value"], 40.0);
    assert_eq!(aggs["vc"]["value"], 8);
    let counts: Vec<(f64, i64)> = aggs["h"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| {
            (
                b["key"].as_f64().expect("key"),
                b["doc_count"].as_i64().expect("count"),
            )
        })
        .collect();
    assert_eq!(counts, [(0.0, 3), (4.0, 3), (8.0, 2)]);
    let keys: Vec<i64> = aggs["t"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| b["key"].as_i64().expect("key"))
        .collect();
    assert_eq!(keys, [10, 8, 7]);

    // field_value_factor, script_score and random_score read the same values.
    let v = search(
        &n,
        r#"{"size":3,"query":{"function_score":{"field_value_factor":{"field":"_seq_no","factor":2.0,"modifier":"log1p"},"boost_mode":"replace"}}}"#,
    )
    .await;
    assert_eq!(hit_ids(&v), ["9", "3", "8"]);
    assert_close(&v["hits"]["hits"][0]["_score"], 1.3222);
    assert_close(&v["hits"]["hits"][2]["_score"], 1.1761);
    let v = search(
        &n,
        r#"{"size":2,"query":{"script_score":{"query":{"match_all":{}},"script":{"source":"doc['_seq_no'].value * 2"}}}}"#,
    )
    .await;
    assert_eq!(hit_ids(&v), ["9", "3"]);
    assert_close(&v["hits"]["hits"][0]["_score"], 20.0);
    let v = search(
        &n,
        r#"{"size":3,"query":{"function_score":{"random_score":{"seed":3,"field":"_seq_no"}}}}"#,
    )
    .await;
    assert_eq!(hit_ids(&v), ["9", "3", "6"]);
    assert_close(&v["hits"]["hits"][0]["_score"], 0.9801);
    assert_close(&v["hits"]["hits"][1]["_score"], 0.6188);
    assert_eq!(
        sorted(
            ids(
                &n,
                r#"{"query":{"script":{"script":{"source":"doc['_seq_no'].value > 4"}}}}"#
            )
            .await
        ),
        ["3", "6", "7", "8", "9"]
    );
    n.shutdown().await;
}

#[tokio::test]
async fn primary_term_cannot_be_sorted_on() {
    let n = node().await;
    seeded(&n).await;
    let (root, _) = error_of(&n, r#"{"sort":[{"_primary_term":"asc"}]}"#).await;
    assert_eq!(root["type"], "query_shard_exception");
    assert_eq!(
        root["reason"],
        "No mapping found for [_primary_term] in order to sort on"
    );
    n.shutdown().await;
}

#[tokio::test]
async fn random_score_refuses_fields_that_cannot_feed_it() {
    let n = node().await;
    seeded(&n).await;
    let (root, v) = error_of(
        &n,
        r#"{"query":{"function_score":{"random_score":{"seed":1,"field":"missing"}}}}"#,
    )
    .await;
    assert_eq!(v["error"]["type"], "search_phase_execution_exception");
    assert_eq!(root["type"], "query_shard_exception");
    let reason = root["reason"].as_str().expect("reason");
    assert!(
        reason.starts_with("failed to create query: Field [missing] is not mapped on [[tmp_meta/")
            && reason.ends_with("]] and cannot be used as a source of random numbers."),
        "{reason}"
    );
    let (root, _) = error_of(
        &n,
        r#"{"query":{"function_score":{"random_score":{"seed":1,"field":"t"}}}}"#,
    )
    .await;
    assert_eq!(root["type"], "query_shard_exception");
    let reason = root["reason"].as_str().expect("reason");
    assert!(
        reason.starts_with("failed to create query: Text fields are not optimised")
            && reason.contains("set fielddata=true on [t]"),
        "{reason}"
    );
    let (root, _) = error_of(
        &n,
        r#"{"query":{"function_score":{"random_score":{"seed":1,"field":"_primary_term"}}}}"#,
    )
    .await;
    assert!(
        root["reason"]
            .as_str()
            .expect("reason")
            .starts_with("failed to create query: Field [_primary_term] is not mapped on"),
    );
    // Mapped keyword and numeric fields keep working.
    for field in ["k", "n", "_id"] {
        let query = format!(
            r#"{{"query":{{"function_score":{{"random_score":{{"seed":1,"field":"{field}"}}}}}}}}"#
        );
        assert_eq!(ids(&n, &query).await.len(), 8, "{field}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn flat_object_subfields_sort_and_read_in_scripts() {
    let n = node().await;
    seeded(&n).await;
    // Descending order is what OpenSearch answers; its ascending order fails on a sentinel
    // value, so only the sensible answer is checked there. Documents without the subfield
    // come last.
    let v = search(&n, r#"{"sort":[{"fo.lvl.z":"desc"}],"size":20}"#).await;
    assert_eq!(hit_ids(&v), ["8", "7", "6", "4", "3", "2", "1", "9"]);
    assert_eq!(v["hits"]["hits"][0]["sort"], serde_json::json!(["v8"]));
    let v = search(&n, r#"{"sort":[{"fo.lvl.z":"asc"}],"size":3}"#).await;
    assert_eq!(hit_ids(&v), ["1", "2", "3"]);
    let v = search(
        &n,
        r#"{"size":2,"sort":[{"_seq_no":"asc"}],"script_fields":{"z":{"script":{"source":"doc['fo.lvl.z'].size() > 0 ? doc['fo.lvl.z'].value : 'none'"}}}}"#,
    )
    .await;
    assert_eq!(
        v["hits"]["hits"][0]["fields"]["z"],
        serde_json::json!(["v1"])
    );
    assert_eq!(
        v["hits"]["hits"][1]["fields"]["z"],
        serde_json::json!(["v2"])
    );
    n.shutdown().await;
}
