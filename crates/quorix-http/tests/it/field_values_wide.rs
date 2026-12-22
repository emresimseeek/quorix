//! Field values over a real `QuorixHttpServer`: keyword `normalizer`, `null_value` and
//! `ignore_above`, custom date `format`, boolean and `alias` fields, `flat_object` roots and the
//! `term_vector` mapping parameter.
//!
//! Mapping, documents and expected answers were recorded from OpenSearch 3.10.1.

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

const SETTINGS_MAPPING: &str = r#"{
  "settings":{"number_of_shards":1,"number_of_replicas":0,
    "analysis":{"normalizer":{"low":{"type":"custom","filter":["lowercase","asciifolding"]}}}},
  "mappings":{"properties":{
    "s":{"type":"short"},
    "bo":{"type":"boolean"},
    "kn":{"type":"keyword","normalizer":"low"},
    "kz":{"type":"keyword","null_value":"NULLV","ignore_above":8},
    "tv":{"type":"text","term_vector":"with_positions_offsets"},
    "de":{"type":"date","format":"epoch_second||yyyy/MM/dd"},
    "fo":{"type":"flat_object"},
    "al":{"type":"alias","path":"s"}}}}"#;

const DOCS: [&str; 4] = [
    r#"{"s":0,"bo":true,"kn":"Foo","kz":null,"tv":"quick fox dog","de":1700000000,"fo":{"lvl":{"z":"u"}}}"#,
    r#"{"s":3,"bo":false,"kn":"\u00c9lan","kz":"muchtoolongvalue","tv":"lazy dog","de":1700086400,"fo":{"lvl":{"z":"v"}}}"#,
    r#"{"s":6,"bo":true,"kn":"FOO","kz":"short","tv":"fox","de":1700172800,"fo":{"lvl":{"z":"u"}}}"#,
    r#"{"s":9,"kn":"bar","tv":"dog dog","de":"2023/11/18"}"#,
];

async fn seeded(n: &Node) {
    let (st, r) = n.call("PUT", "/tmp_fix_wide", SETTINGS_MAPPING).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let mut body = String::new();
    for (i, doc) in DOCS.iter().enumerate() {
        body.push_str(&format!(
            "{{\"index\":{{\"_index\":\"tmp_fix_wide\",\"_id\":\"{i}\"}}}}\n{doc}\n"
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

async fn search(n: &Node, body: &str) -> (StatusCode, Value) {
    n.call("POST", "/tmp_fix_wide/_search", body).await
}

#[tokio::test]
async fn term_vector_parameter_is_accepted_and_returned() {
    let n = node().await;
    seeded(&n).await;
    let (st, m) = n.call("GET", "/tmp_fix_wide/_mapping", "").await;
    assert_eq!(st, StatusCode::OK, "{m}");
    assert_eq!(
        m["tmp_fix_wide"]["mappings"]["properties"]["tv"]["term_vector"],
        "with_positions_offsets"
    );
    let (st, r) = n
        .call(
            "PUT",
            "/tmp_fix_bad_tv",
            r#"{"mappings":{"properties":{"t":{"type":"text","term_vector":"sometimes"}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn fvh_highlights_a_field_mapped_with_offsets_without_source() {
    let n = node().await;
    seeded(&n).await;
    let (st, r) = search(
        &n,
        r#"{"_source":false,"query":{"match":{"tv":"fox dog"}},"highlight":{"fields":{"tv":{"type":"fvh","number_of_fragments":0}}}}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let first = &r["hits"]["hits"][0]["highlight"]["tv"][0];
    assert!(first.as_str().is_some_and(|s| s.contains("<em>")), "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn keyword_normalizer_applies_to_terms_doc_values_and_queries() {
    let n = node().await;
    seeded(&n).await;
    let (_, r) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"terms":{"field":"kn","order":{"_key":"asc"}}}}}"#,
    )
    .await;
    let keys: Vec<&str> = r["aggregations"]["a"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| b["key"].as_str().expect("key"))
        .collect();
    assert_eq!(keys, ["bar", "elan", "foo"], "{r}");
    for q in [
        r#"{"term":{"kn":"FOO"}}"#,
        r#"{"terms":{"kn":["FOO"]}}"#,
        r#"{"match":{"kn":"FOO"}}"#,
        r#"{"match_phrase":{"kn":"FOO"}}"#,
        r#"{"wildcard":{"kn":"F?o"}}"#,
    ] {
        let (_, r) = search(&n, &format!(r#"{{"_source":false,"query":{q}}}"#)).await;
        assert_eq!(hit_ids(&r), ["0", "2"], "{q}: {r}");
    }
    let (_, r) = search(
        &n,
        r#"{"_source":false,"query":{"term":{"kn":"\u00e9lan"}}}"#,
    )
    .await;
    assert_eq!(hit_ids(&r), ["1"], "{r}");
    let (_, r) = search(
        &n,
        r#"{"_source":false,"query":{"ids":{"values":["1"]}},"docvalue_fields":["kn"]}"#,
    )
    .await;
    assert_eq!(r["hits"]["hits"][0]["fields"]["kn"][0], "elan", "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn null_value_and_ignore_above_shape_fields_and_collapse() {
    let n = node().await;
    seeded(&n).await;
    let (_, r) = search(
        &n,
        r#"{"_source":false,"query":{"match_all":{}},"fields":["kz"],"sort":[{"s":"asc"}]}"#,
    )
    .await;
    let hits = r["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits[0]["fields"]["kz"][0], "NULLV", "{r}");
    assert!(hits[1]["fields"].get("kz").is_none(), "{r}");
    assert_eq!(hits[2]["fields"]["kz"][0], "short", "{r}");
    let (_, r) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"terms":{"field":"kz","missing":"NULLV"}}}}"#,
    )
    .await;
    let buckets = r["aggregations"]["a"]["buckets"]
        .as_array()
        .expect("buckets");
    assert_eq!(buckets.len(), 2, "{r}");
    assert_eq!(buckets[0]["key"], "NULLV", "{r}");
    assert_eq!(buckets[0]["doc_count"], 3, "{r}");
    let (st, r) = search(
        &n,
        r#"{"_source":false,"query":{"match_all":{}},"collapse":{"field":"kn"},"sort":[{"s":"asc"}]}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    assert_eq!(r["hits"]["hits"][0]["fields"]["kn"][0], "foo", "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn collapse_rejects_boolean_date_and_flat_object() {
    let n = node().await;
    seeded(&n).await;
    for f in ["bo", "de", "fo"] {
        let (st, r) = search(
            &n,
            &format!(r#"{{"query":{{"match_all":{{}}}},"collapse":{{"field":"{f}"}}}}"#),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{f}: {r}");
        assert_eq!(
            r["error"]["type"], "search_phase_execution_exception",
            "{f}: {r}"
        );
    }
    n.shutdown().await;
}

#[tokio::test]
async fn custom_date_format_drives_output_and_literals() {
    let n = node().await;
    seeded(&n).await;
    let (_, r) = search(
        &n,
        r#"{"_source":false,"query":{"match_all":{}},"docvalue_fields":["de"],"sort":[{"s":"asc"}],"size":1}"#,
    )
    .await;
    assert_eq!(r["hits"]["hits"][0]["fields"]["de"][0], "1700000000", "{r}");
    let (_, r) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"terms":{"field":"de","order":{"_key":"asc"}}}}}"#,
    )
    .await;
    assert_eq!(
        r["aggregations"]["a"]["buckets"][0]["key_as_string"], "1700000000",
        "{r}"
    );
    let (_, r) = search(
        &n,
        r#"{"_source":false,"query":{"range":{"de":{"gte":1700086400}}}}"#,
    )
    .await;
    assert_eq!(hit_ids(&r), ["1", "2", "3"], "{r}");
    let (_, r) = search(
        &n,
        r#"{"_source":false,"query":{"term":{"de":"2023/11/18"}}}"#,
    )
    .await;
    assert_eq!(hit_ids(&r), ["3"], "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn boolean_missing_merges_and_sorts_with_int_sentinels() {
    let n = node().await;
    seeded(&n).await;
    let (_, r) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"terms":{"field":"bo","missing":true,"order":{"_key":"asc"}}}}}"#,
    )
    .await;
    let buckets = r["aggregations"]["a"]["buckets"]
        .as_array()
        .expect("buckets");
    assert_eq!(buckets.len(), 2, "{r}");
    assert_eq!(buckets[1]["key_as_string"], "true", "{r}");
    assert_eq!(buckets[1]["doc_count"], 3, "{r}");
    let (_, r) = search(
        &n,
        r#"{"_source":false,"query":{"match_all":{}},"sort":[{"bo":{"order":"asc"}},{"s":"asc"}]}"#,
    )
    .await;
    assert_eq!(r["hits"]["hits"][3]["sort"][0], 2_147_483_647, "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn alias_resolves_in_aggregations_and_field_caps() {
    let n = node().await;
    seeded(&n).await;
    let (_, r) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"cardinality":{"field":"al"}}}}"#,
    )
    .await;
    assert_eq!(r["aggregations"]["a"]["value"], 4, "{r}");
    let (_, r) = n
        .call("GET", "/tmp_fix_wide/_field_caps?fields=al", "")
        .await;
    assert_eq!(r["fields"]["al"]["short"]["type"], "short", "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn flat_object_root_has_no_doc_values() {
    let n = node().await;
    seeded(&n).await;
    for body in [
        r#"{"size":0,"aggs":{"a":{"terms":{"field":"fo"}}}}"#,
        r#"{"query":{"match_all":{}},"sort":[{"fo":"asc"}]}"#,
        r#"{"query":{"match_all":{}},"docvalue_fields":["fo"]}"#,
    ] {
        let (st, r) = search(&n, body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}: {r}");
        assert_eq!(
            r["error"]["type"], "search_phase_execution_exception",
            "{body}: {r}"
        );
    }
    let (_, r) = n
        .call("GET", "/tmp_fix_wide/_field_caps?fields=fo", "")
        .await;
    assert_eq!(
        r["fields"]["fo"]["flat_object"]["aggregatable"], false,
        "{r}"
    );
    n.shutdown().await;
}

#[tokio::test]
async fn query_strings_apply_normalizers_and_aliases() {
    let n = node().await;
    seeded(&n).await;
    for (body, want) in [
        (
            r#"{"query":{"query_string":{"query":"kn:FOO"}}}"#,
            vec!["0", "2"],
        ),
        (
            r#"{"query":{"query_string":{"query":"kn:\"FOO\""}}}"#,
            vec!["0", "2"],
        ),
        (
            r#"{"query":{"simple_query_string":{"query":"\"FOO\"","fields":["kn"]}}}"#,
            vec!["0", "2"],
        ),
        (
            r#"{"query":{"query_string":{"query":"al:\"6\""}}}"#,
            vec!["2"],
        ),
        (
            r#"{"query":{"match_bool_prefix":{"kn":"FO"}}}"#,
            vec!["0", "2"],
        ),
    ] {
        let (st, r) = search(&n, body).await;
        assert_eq!(st, StatusCode::OK, "{body}: {r}");
        assert_eq!(hit_ids(&r), want, "{body}: {r}");
    }
    let (st, r) = search(
        &n,
        r#"{"query":{"multi_match":{"query":"bar","fields":["kn"],"type":"phrase"}}}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    assert_eq!(r["hits"]["hits"][0]["_score"], 1.0, "{r}");
    n.shutdown().await;
}

#[tokio::test]
async fn flat_object_leaf_sorts_and_reads_in_scripts() {
    let n = node().await;
    seeded(&n).await;
    let (st, r) = search(
        &n,
        r#"{"query":{"match_all":{}},"sort":[{"fo.lvl.z":"asc"},{"s":"asc"}]}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let order: Vec<&str> = r["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id"))
        .collect();
    assert_eq!(order, ["0", "2", "1", "3"], "{r}");
    let (st, r) = search(
        &n,
        r#"{"query":{"ids":{"values":["0","3"]}},"script_fields":{"f":{"script":{"source":"doc['fo.lvl.z'].size() == 0 ? 'none' : doc['fo.lvl.z'].value"}}}}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    for hit in r["hits"]["hits"].as_array().expect("hits") {
        let want = if hit["_id"] == "0" { "u" } else { "none" };
        assert_eq!(hit["fields"]["f"][0], want, "{r}");
    }
    let (_, m) = n.call("GET", "/tmp_fix_wide/_mapping", "").await;
    assert!(
        m["tmp_fix_wide"]["mappings"]["properties"]["fo"]
            .get("properties")
            .is_none(),
        "{m}"
    );
    n.shutdown().await;
}
