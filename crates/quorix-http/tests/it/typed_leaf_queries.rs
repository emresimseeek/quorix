//! Leaf queries by field type over a real `QuorixHttpServer`: literals on integer, boolean, ip,
//! date, `date_nanos` and `constant_keyword` fields, `match_bool_prefix` on non-text fields,
//! `query_string` prefixes and the `q` URL parameter, and the error types of queries that cannot
//! be built.
//!
//! Mapping, documents and expected answers follow OpenSearch 3.10.1.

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

pub(crate) struct Node {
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

pub(crate) async fn node() -> Node {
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
    pub(crate) async fn call(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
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

    pub(crate) async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

const MAPPING: &str = r#"{
  "settings":{"number_of_shards":1,"number_of_replicas":0},
  "mappings":{"properties":{
    "s":{"type":"short"},
    "bo":{"type":"boolean"},
    "k":{"type":"keyword"},
    "ck":{"type":"constant_keyword","value":"cc"},
    "ip":{"type":"ip"},
    "dt":{"type":"date"},
    "dn":{"type":"date_nanos"},
    "w":{"type":"wildcard"},
    "ir":{"type":"integer_range"},
    "dr":{"type":"date_range"},
    "t":{"type":"text"}}}}"#;

const DOCS: [&str; 4] = [
    r#"{"s":6,"bo":true,"k":"a","ip":"10.0.1.7","dt":"2021-02-02T01:30:00Z","dn":"2024-01-05T00:00:00.000000004Z","w":"alpha-1","ir":{"gte":0,"lt":10},"dr":{"gte":"2024-01-01","lt":"2024-02-01"},"t":"quick fox"}"#,
    r#"{"s":9,"bo":false,"k":"b","ip":"10.0.2.7","dt":"2021-03-02T01:30:00Z","dn":"2024-01-05T00:00:00.000000009Z","w":"beta-22","ir":{"gte":5,"lt":15},"dr":{"gte":"2024-03-01","lt":"2024-04-01"},"t":"lazy dog"}"#,
    r#"{"s":12,"bo":true,"k":"a","ip":"2001:db8::1","dt":"2022-02-02T01:30:00Z","dn":"2024-01-06T00:00:00.000000001Z","w":"alpha-1","ir":{"gte":20,"lt":30},"t":"quick dog"}"#,
    r#"{"s":15,"k":"c","t":"fox"}"#,
];

async fn seeded(n: &Node) {
    let (st, r) = n.call("PUT", "/tmp_typed", MAPPING).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let mut body = String::new();
    for (i, doc) in DOCS.iter().enumerate() {
        body.push_str(&format!(
            "{{\"index\":{{\"_index\":\"tmp_typed\",\"_id\":\"{i}\"}}}}\n{doc}\n"
        ));
    }
    let (status, reply) = n.call("POST", "/_bulk?refresh=true", &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["errors"], false, "bulk: {reply}");
}

fn hit_ids(v: &Value) -> Vec<String> {
    let mut ids: Vec<String> = v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").to_owned())
        .collect();
    ids.sort();
    ids
}

async fn search(n: &Node, query: &str) -> Value {
    let body = format!(r#"{{"size":10,"_source":false,"query":{query}}}"#);
    let (st, v) = n.call("POST", "/tmp_typed/_search", &body).await;
    assert_eq!(st, StatusCode::OK, "{query}: {v}");
    v
}

async fn ids(n: &Node, query: &str) -> Vec<String> {
    hit_ids(&search(n, query).await)
}

fn score(v: &Value, id: &str) -> f64 {
    v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .find(|h| h["_id"] == id)
        .and_then(|h| h["_score"].as_f64())
        .expect("score")
}

#[tokio::test]
async fn integer_literals_with_a_zero_fraction_name_the_integer() {
    let n = node().await;
    seeded(&n).await;
    for q in [
        r#"{"term":{"s":6.0}}"#,
        r#"{"match":{"s":6.0}}"#,
        r#"{"match_phrase":{"s":6.0}}"#,
        r#"{"terms":{"s":[6.0]}}"#,
        r#"{"match_bool_prefix":{"s":6}}"#,
        r#"{"query_string":{"query":"s:\"6.0\""}}"#,
    ] {
        assert_eq!(ids(&n, q).await, ["0"], "{q}");
    }
    assert!(ids(&n, r#"{"term":{"s":6.5}}"#).await.is_empty());
    n.shutdown().await;
}

#[tokio::test]
async fn boolean_terms_score_like_terms_and_ranges_compare_the_two_values() {
    let n = node().await;
    seeded(&n).await;
    let by_terms = search(&n, r#"{"terms":{"bo":[true]}}"#).await;
    let by_term = search(&n, r#"{"term":{"bo":true}}"#).await;
    assert!((score(&by_terms, "0") - score(&by_term, "0")).abs() < 1e-6);
    assert!(score(&by_terms, "0") < 1.0);
    assert_eq!(
        ids(&n, r#"{"range":{"bo":{"gte":true}}}"#).await,
        ["0", "2"]
    );
    assert_eq!(
        ids(&n, r#"{"range":{"bo":{"gte":"false"}}}"#).await,
        ["0", "1", "2"]
    );
    assert_eq!(ids(&n, r#"{"range":{"bo":{"lt":true}}}"#).await, ["1"]);
    n.shutdown().await;
}

#[tokio::test]
async fn single_term_phrases_on_exact_fields_are_constant_score_terms() {
    let n = node().await;
    seeded(&n).await;
    for q in [
        r#"{"match_phrase":{"k":"a"}}"#,
        r#"{"query_string":{"query":"k:\"a\""}}"#,
        r#"{"match_phrase":{"w":"alpha-1"}}"#,
        r#"{"match":{"w":"alpha-1"}}"#,
    ] {
        let v = search(&n, q).await;
        assert_eq!(hit_ids(&v).len(), 2, "{q}");
        assert!((score(&v, &hit_ids(&v)[0]) - 1.0).abs() < 1e-6, "{q}");
    }
    n.shutdown().await;
}

/// Recorded from OpenSearch 3.10.1: a query string over all fields is lenient by default, one
/// with a field list is not.
#[tokio::test]
async fn query_strings_over_all_fields_skip_text_that_is_no_value() {
    let n = node().await;
    seeded(&n).await;
    for q in [
        r#"{"query_string":{"query":"bo:\"True\""}}"#,
        r#"{"query_string":{"query":"bo:zzz"}}"#,
        r#"{"query_string":{"query":"s:\"zzz\""}}"#,
        r#"{"query_string":{"query":"ip:zzz"}}"#,
    ] {
        assert!(ids(&n, q).await.is_empty(), "{q}");
    }
    for (q, reason) in [
        (
            r#"{"query_string":{"query":"True","fields":["bo"]}}"#,
            "failed to create query: Can't parse boolean value [True], expected [true] or [false]",
        ),
        (
            r#"{"query_string":{"query":"s:zzz","lenient":false}}"#,
            "failed to create query: For input string: \"zzz\"",
        ),
        (
            r#"{"simple_query_string":{"query":"zzz","fields":["s"]}}"#,
            "failed to create query: For input string: \"zzz\"",
        ),
    ] {
        let body = format!(r#"{{"query":{q}}}"#);
        let (st, v) = n.call("POST", "/tmp_typed/_search", &body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{q}: {v}");
        assert_eq!(v["error"]["root_cause"][0]["reason"], reason, "{q}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn ip_cidr_literals_match_in_every_leaf_but_not_in_ranges() {
    let n = node().await;
    seeded(&n).await;
    for q in [
        r#"{"term":{"ip":"10.0.1.0/24"}}"#,
        r#"{"match":{"ip":"10.0.1.0/24"}}"#,
        r#"{"match_phrase":{"ip":"10.0.1.0/24"}}"#,
        r#"{"match_bool_prefix":{"ip":"10.0.1.0/24"}}"#,
        r#"{"query_string":{"query":"ip:\"10.0.1.0/24\""}}"#,
    ] {
        assert_eq!(ids(&n, q).await, ["0"], "{q}");
    }
    let (st, v) = n
        .call(
            "POST",
            "/tmp_typed/_search",
            r#"{"query":{"range":{"ip":{"gte":"10.0.1.0/24"}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["type"], "search_phase_execution_exception");
    assert_eq!(
        v["error"]["root_cause"][0]["reason"],
        "failed to create query: '10.0.1.0/24' is not an IP string literal."
    );
    n.shutdown().await;
}

#[tokio::test]
async fn date_literals_name_the_period_they_spell_out() {
    let n = node().await;
    seeded(&n).await;
    for q in [
        r#"{"term":{"dt":"2021-02-02"}}"#,
        r#"{"match":{"dt":"2021-02-02"}}"#,
        r#"{"terms":{"dt":["2021-02-02"]}}"#,
        r#"{"term":{"dt":"2021-02||/M"}}"#,
        r#"{"match_bool_prefix":{"dt":"2021-02-02T01:30:00Z"}}"#,
        r#"{"range":{"dt":{"gte":"2021-02","lt":"2021-03"}}}"#,
        r#"{"range":{"dt":{"lte":"2021-02-02"}}}"#,
    ] {
        assert_eq!(ids(&n, q).await, ["0"], "{q}");
    }
    // A missing day is the first one, so the upper edge ends with 1 February.
    assert_eq!(
        ids(&n, r#"{"range":{"dt":{"lte":"2021-02"}}}"#).await,
        Vec::<String>::new()
    );
    assert_eq!(
        ids(&n, r#"{"range":{"dt":{"gt":"2021-02-02"}}}"#).await,
        ["1", "2"]
    );
    assert_eq!(
        ids(&n, r#"{"range":{"dt":{"lt":"2021-02||/M"}}}"#).await,
        Vec::<String>::new()
    );
    n.shutdown().await;
}

#[tokio::test]
async fn date_nanos_literals_keep_the_nanoseconds() {
    let n = node().await;
    seeded(&n).await;
    assert_eq!(
        ids(&n, r#"{"term":{"dn":"2024-01-05T00:00:00.000000004Z"}}"#).await,
        ["0"]
    );
    assert_eq!(
        ids(
            &n,
            r#"{"range":{"dn":{"gte":"2024-01-05T00:00:00.000000005Z"}}}"#
        )
        .await,
        ["1", "2"]
    );
    assert_eq!(
        ids(&n, r#"{"range":{"dn":{"gte":"2024-01-06"}}}"#).await,
        ["2"]
    );
    n.shutdown().await;
}

#[tokio::test]
async fn constant_keyword_matches_all_or_none() {
    let n = node().await;
    seeded(&n).await;
    for q in [
        r#"{"term":{"ck":"cc"}}"#,
        r#"{"match":{"ck":"cc"}}"#,
        r#"{"prefix":{"ck":"c"}}"#,
        r#"{"wildcard":{"ck":"?c"}}"#,
        r#"{"range":{"ck":{"gte":"cc"}}}"#,
    ] {
        assert_eq!(ids(&n, q).await.len(), 4, "{q}");
    }
    assert!(ids(&n, r#"{"term":{"ck":"dd"}}"#).await.is_empty());
    assert!(ids(&n, r#"{"range":{"ck":{"lt":"cc"}}}"#).await.is_empty());
    n.shutdown().await;
}

#[tokio::test]
async fn query_string_prefixes_and_the_q_parameter() {
    let n = node().await;
    seeded(&n).await;
    let both = ids(
        &n,
        r#"{"query_string":{"query":"+quick +dog","fields":["t"]}}"#,
    )
    .await;
    assert_eq!(both, ["2"]);
    let not_fox = ids(
        &n,
        r#"{"query_string":{"query":"-fox quick","fields":["t"]}}"#,
    )
    .await;
    assert_eq!(not_fox, ["2"]);
    let (st, v) = n
        .call("GET", "/tmp_typed/_search?df=t&q=%2Bquick%20%2Bdog", "")
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(hit_ids(&v), ["2"]);
    let (st, v) = n
        .call("GET", "/tmp_typed/_search?df=t&q=fox%20%26%26", "")
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["type"], "search_phase_execution_exception");
    n.shutdown().await;
}

#[tokio::test]
async fn queries_that_cannot_be_built_fail_in_the_search_phase() {
    let n = node().await;
    seeded(&n).await;
    for (q, reason) in [
        (
            r#"{"fuzzy":{"w":"alpha"}}"#,
            "failed to create query: Can only use fuzzy queries on keyword and text fields - not on [w] which is of type [wildcard]",
        ),
        (
            r#"{"fuzzy":{"s":"6"}}"#,
            "failed to create query: Can only use fuzzy queries on keyword and text fields - not on [s] which is of type [short]",
        ),
        (
            r#"{"multi_match":{"query":"lazy dog","fields":["t*","s*"],"type":"best_fields"}}"#,
            "failed to create query: For input string: \"lazy dog\"",
        ),
    ] {
        let body = format!(r#"{{"query":{q}}}"#);
        let (st, v) = n.call("POST", "/tmp_typed/_search", &body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{q}: {v}");
        assert_eq!(
            v["error"]["type"], "search_phase_execution_exception",
            "{q}"
        );
        assert_eq!(v["error"]["root_cause"][0]["reason"], reason, "{q}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn range_fields_answer_points_and_relations() {
    let n = node().await;
    seeded(&n).await;
    assert_eq!(ids(&n, r#"{"term":{"ir":5}}"#).await, ["0", "1"]);
    assert_eq!(ids(&n, r#"{"match":{"ir":5}}"#).await, ["0", "1"]);
    assert_eq!(ids(&n, r#"{"term":{"dr":"2024-01-15"}}"#).await, ["0"]);
    let range = |relation: &str, gte: u32, lte: u32| {
        format!(r#"{{"range":{{"ir":{{"gte":{gte},"lte":{lte},"relation":"{relation}"}}}}}}"#)
    };
    assert_eq!(ids(&n, &range("contains", 8, 9)).await, ["0", "1"]);
    assert_eq!(ids(&n, &range("within", 0, 12)).await, ["0"]);
    assert_eq!(ids(&n, &range("intersects", 12, 22)).await, ["1", "2"]);
    assert_eq!(ids(&n, r#"{"range":{"ir":{"lt":5}}}"#).await, ["0"]);
    let v = search(&n, r#"{"term":{"ir":5}}"#).await;
    assert!((score(&v, "0") - 1.0).abs() < 1e-6);
    n.shutdown().await;
}

#[tokio::test]
async fn geo_queries_need_a_mapped_geo_field() {
    let n = node().await;
    let (st, v) = n
        .call(
            "PUT",
            "/tmp_geo",
            r#"{"mappings":{"properties":{"loc":{"type":"geo_point"},"tag":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let (st, v) = n
        .call(
            "PUT",
            "/tmp_geo/_doc/1?refresh=true",
            r#"{"loc":{"lat":41.0,"lon":29.0},"tag":"a"}"#,
        )
        .await;
    assert_eq!(st, StatusCode::CREATED, "{v}");
    let query = |kind: &str, field: &str, extra: &str| {
        let body = match kind {
            "geo_distance" => format!(r#""distance":"1km","{field}":"41,29""#),
            "geo_bounding_box" => {
                format!(r#""{field}":{{"top_left":"42,28","bottom_right":"40,30"}}"#)
            }
            "geo_polygon" => format!(r#""{field}":{{"points":["40,28","42,28","42,30","40,30"]}}"#),
            _ => format!(
                r#""{field}":{{"shape":{{"type":"envelope","coordinates":[[28,42],[30,40]]}}}}"#
            ),
        };
        format!(r#"{{"query":{{"{kind}":{{{body}{extra}}}}}}}"#)
    };
    for (kind, reason) in [
        ("geo_distance", "failed to find geo field [gone]"),
        ("geo_bounding_box", "failed to find geo field [gone]"),
        ("geo_polygon", "failed to find geo_point field [gone]"),
        ("geo_shape", "failed to find type for field [gone]"),
    ] {
        let (st, v) = n
            .call("POST", "/tmp_geo/_search", &query(kind, "loc", ""))
            .await;
        assert_eq!(st, StatusCode::OK, "{kind}: {v}");
        assert_eq!(v["hits"]["total"]["value"], 1, "{kind}: {v}");
        let (st, v) = n
            .call("POST", "/tmp_geo/_search", &query(kind, "gone", ""))
            .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{kind}: {v}");
        assert_eq!(v["error"]["root_cause"][0]["reason"], reason, "{kind}");
        assert_eq!(
            v["error"]["root_cause"][0]["type"], "query_shard_exception",
            "{kind}"
        );
        assert_eq!(v["error"]["root_cause"][0]["index"], "tmp_geo", "{kind}");
        let ignoring = query(kind, "gone", r#","ignore_unmapped":true"#);
        let (st, v) = n.call("POST", "/tmp_geo/_search", &ignoring).await;
        assert_eq!(st, StatusCode::OK, "{kind}: {v}");
        assert_eq!(v["hits"]["total"]["value"], 0, "{kind}: {v}");
        let ignoring = query(kind, "tag", r#","ignore_unmapped":true"#);
        let (st, v) = n.call("POST", "/tmp_geo/_search", &ignoring).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{kind}: {v}");
    }
    n.shutdown().await;
}
