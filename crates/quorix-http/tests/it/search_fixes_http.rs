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
async fn aggregations_read_numeric_bounds_in_the_format_of_the_field() {
    let n = node().await;
    put(
        &n,
        "seconds",
        json!({"mappings": {"properties": {"at": {"type": "date", "format": "epoch_second"}}}}),
    )
    .await;
    let docs: Vec<_> = (0..10)
        .map(|i| (i.to_string(), json!({"at": 1_764_547_200 + i}).to_string()))
        .collect();
    bulk(&n, "seconds", &docs).await;

    let range = json!({"range": {"at": {"gte": 1_764_547_203, "lte": 1_764_547_206}}});
    let (status, answer) = search(
        &n,
        "seconds",
        json!({
            "size": 0,
            "query": range,
            "aggs": {
                "counted": {"value_count": {"field": "at"}},
                "filtered": {"filter": range}
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["hits"]["total"]["value"], 4);
    assert_eq!(answer["aggregations"]["counted"]["value"], 4);
    assert_eq!(answer["aggregations"]["filtered"]["doc_count"], 4);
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

// A field that is mapped but that no document has a value for is in no segment.
#[tokio::test(flavor = "multi_thread")]
async fn a_mapped_field_without_values_sorts_and_counts_as_its_type() {
    let n = node().await;
    for index in ["v1", "v2"] {
        put(
            &n,
            index,
            json!({"settings": {"number_of_replicas": 0},
                   "mappings": {"properties": {
                       "l": {"type": "long"}, "i": {"type": "integer"}, "d": {"type": "double"},
                       "at": {"type": "date"}, "k": {"type": "keyword"}}}}),
        )
        .await;
        bulk(&n, index, &[("1".into(), r#"{"z":1}"#.into())]).await;
    }
    let sort = json!([{"l": "asc"}, {"i": "desc"}, {"d": "asc"}, {"at": "desc"}, {"k": "asc"}]);
    let (_, reply) = search(&n, "v1", json!({ "sort": sort })).await;
    let shown = reply["hits"]["hits"][0]["sort"].clone();
    assert_eq!(
        shown,
        json!([i64::MAX, i32::MIN, "Infinity", i64::MIN, Value::Null])
    );
    // The shown values lead past the document they came from.
    let (_, reply) = search(&n, "v1", json!({"sort": sort, "search_after": shown})).await;
    assert_eq!(reply["hits"]["hits"], json!([]), "{reply}");

    let significant = json!({"size": 0, "aggs": {"s": {"significant_terms": {"field": "l"}}}});
    let (_, reply) = search(&n, "v1", significant.clone()).await;
    assert_eq!(
        reply["aggregations"]["s"],
        json!({"doc_count": 1, "bg_count": 1, "buckets": []})
    );
    // An index with values and one without: both count.
    bulk(&n, "v2", &[("2".into(), r#"{"l":7}"#.into())]).await;
    let (_, reply) = search(&n, "v1,v2", significant).await;
    assert_eq!(reply["aggregations"]["s"]["doc_count"], 3, "{reply}");
    assert_eq!(reply["aggregations"]["s"]["bg_count"], 3, "{reply}");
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

/// Months 1 to 5 of two indices. The sums of `n` are 5, 2, 0, 9 and 0: nothing is in month 3 and
/// the document of month 5 has no `n`.
async fn months(n: &Node) {
    let mapping = json!({"mappings": {"properties": {"d": {"type": "date"},
        "x": {"type": "integer"}, "n": {"type": "integer"}}}});
    for (index, docs) in [
        ("h1", vec![(1, Some(5)), (2, Some(2)), (4, Some(4))]),
        ("h2", vec![(4, Some(5)), (5, None)]),
    ] {
        put(n, index, mapping.clone()).await;
        let docs: Vec<(String, String)> = docs
            .into_iter()
            .map(|(month, value)| {
                let mut doc = json!({"d": format!("2024-{month:02}-10"), "x": month});
                if let Some(value) = value {
                    doc["n"] = json!(value);
                }
                (month.to_string(), doc.to_string())
            })
            .collect();
        bulk(n, index, &docs).await;
    }
}

fn ordered_histogram(kind: &str, order: &Value) -> Value {
    let mut options = match kind {
        "histogram" => json!({"field": "x", "interval": 1}),
        _ => json!({"field": "d", "calendar_interval": "month"}),
    };
    options["order"] = order.clone();
    json!({"size": 0, "aggs": {"h": {kind: options, "aggs": {
        "s": {"sum": {"field": "n"}},
        "a": {"avg": {"field": "n"}},
        "lo": {"min": {"field": "n"}},
        "st": {"stats": {"field": "n"}},
        "es": {"extended_stats": {"field": "n"}},
        "p": {"percentiles": {"field": "n", "percents": [50]}},
        "big": {"filter": {"range": {"n": {"gte": 4}}}, "aggs": {"s": {"sum": {"field": "n"}}, "in": {"avg": {"field": "n"}}}},
        "t": {"terms": {"field": "n"}},
        "c": {"cumulative_sum": {"buckets_path": "s"}}
    }}}})
}

#[tokio::test(flavor = "multi_thread")]
async fn histograms_are_ordered_by_a_sub_aggregation() {
    let n = node().await;
    months(&n).await;
    for kind in ["histogram", "date_histogram"] {
        for (order, expected) in [
            (json!({"s": "desc"}), [4, 1, 2, 3, 5]),
            (json!({"s": "asc"}), [3, 5, 2, 1, 4]),
            (json!({"st.max": "desc"}), [1, 4, 2, 3, 5]),
            // Without a value the maximum is minus infinity, the minimum infinity and the average
            // not a number, which comes last in both directions.
            (json!({"st.max": "asc"}), [3, 5, 2, 1, 4]),
            (json!({"lo": "desc"}), [3, 5, 1, 4, 2]),
            (json!({"a": "asc"}), [2, 4, 1, 3, 5]),
            (json!({"a.value": "desc"}), [1, 4, 2, 3, 5]),
            (json!({"es.sum_of_squares": "desc"}), [4, 1, 2, 3, 5]),
            // An empty extended_stats bucket keeps null in the response but sorts sum_of_squares as 0.
            (json!({"es.sum_of_squares": "asc"}), [3, 5, 2, 1, 4]),
            (json!({"p[50]": "desc"}), [1, 4, 2, 3, 5]),
            (json!({"big>s": "desc"}), [4, 1, 2, 3, 5]),
            (json!({"big>s": "asc"}), [2, 3, 5, 1, 4]),
            (json!({"big>in": "desc"}), [1, 4, 2, 3, 5]),
            (json!({"big>in": "asc"}), [4, 1, 2, 3, 5]),
            (json!({"big": "asc"}), [2, 3, 5, 1, 4]),
            (
                json!([{"st.count": "desc"}, {"_key": "desc"}]),
                [4, 2, 1, 5, 3],
            ),
            (json!({"_count": "desc"}), [4, 1, 2, 5, 3]),
            (json!({"_key": "desc"}), [5, 4, 3, 2, 1]),
        ] {
            let (status, v) = search(&n, "h1,h2", ordered_histogram(kind, &order)).await;
            assert_eq!(status, StatusCode::OK, "{kind} {order}: {v}");
            let found: Vec<i64> = v["aggregations"]["h"]["buckets"]
                .as_array()
                .expect("buckets")
                .iter()
                .map(|bucket| match bucket["key_as_string"].as_str() {
                    Some(date) => date[5..7].parse().expect("month"),
                    None => bucket["key"].as_f64().expect("key") as i64,
                })
                .collect();
            assert_eq!(found, expected, "{kind} {order}");
        }
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_order_path_of_a_histogram_must_lead_to_a_number() {
    let missing = |path: &str| {
        format!(
            "The provided aggregation [{path}] either does not exist, or is a pipeline aggregation and cannot be used to sort the buckets."
        )
    };
    let not_sortable = "Buckets can only be sorted on a sub-aggregator path that is built out of zero or more single-bucket aggregations within the path and a final single-bucket or a metrics aggregation at the path end.";
    let n = node().await;
    months(&n).await;
    for kind in ["histogram", "date_histogram"] {
        for (path, why) in [
            ("nope", missing("nope")),
            ("c", missing("c")),
            ("big>nope", missing("nope")),
            ("t", not_sortable.to_owned()),
            ("t>s", format!("{not_sortable} [t] is not single-bucket.")),
            (
                "st",
                "When ordering on a multi-value metrics aggregation a metric name must be specified."
                    .to_owned(),
            ),
            (
                "st.median",
                "Unknown metric name [median] on multi-value metrics aggregation [st]".to_owned(),
            ),
            (
                "s.max",
                "Ordering on a single-value metrics aggregation can only be done on its value. Either drop the key (a la \"s\") or change it to \"value\" (a la \"s.value\")"
                    .to_owned(),
            ),
        ] {
            let body = ordered_histogram(kind, &json!({path: "desc"}));
            let (status, v) = search(&n, "h1,h2", body).await;
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{path}: {v}");
            let error = &v["error"];
            assert_eq!(error["type"], "search_phase_execution_exception", "{v}");
            assert_eq!(error["reason"], "all shards failed", "{v}");
            let cause = &error["failed_shards"][0]["reason"];
            assert_eq!(cause["type"], "aggregation_execution_exception", "{v}");
            assert_eq!(
                cause["reason"],
                format!("Invalid aggregation order path [{path}]. {why}")
            );
            assert_eq!(cause["caused_by"]["type"], "illegal_argument_exception");
            assert_eq!(cause["caused_by"]["reason"], why);
        }
        for bad in [".max", "s[", "s[max"] {
            let body = ordered_histogram(kind, &json!({bad: "desc"}));
            let (status, v) = search(&n, "h1,h2", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{kind} {bad}: {v}");
            let error = &v["error"];
            assert_eq!(error["type"], "x_content_parse_exception", "{v}");
            assert!(
                error["reason"].as_str().is_some_and(
                    |r| r.ends_with(&format!("[{kind}] failed to parse field [order]"))
                ),
                "{v}"
            );
            assert_eq!(
                error["caused_by"]["type"], "aggregation_execution_exception",
                "{v}"
            );
            assert_eq!(
                error["caused_by"]["reason"],
                format!("Invalid path element [{bad}] in path [{bad}]"),
                "{v}"
            );
        }
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn empty_single_buckets_return_their_sub_aggregations() {
    let n = node().await;
    put(
        &n,
        "e1",
        json!({"settings": {"number_of_replicas": 0},
               "mappings": {"properties": {
                   "n": {"type": "integer"},
                   "k": {"type": "keyword"},
                   "d": {"type": "date", "format": "yyyy-MM-dd"},
                   "items": {"type": "nested", "properties": {"p": {"type": "integer"}}}}}}),
    )
    .await;
    bulk(
        &n,
        "e1",
        &[("1".into(), r#"{"n":5,"k":"x","d":"2026-01-02"}"#.into())],
    )
    .await;
    let subs = json!({
        "s": {"sum": {"field": "n"}},
        "a": {"avg": {"field": "n"}},
        "hi": {"max": {"field": "n"}}
    });
    let nested_subs = json!({
        "s": {"sum": {"field": "items.p"}},
        "a": {"avg": {"field": "items.p"}},
        "hi": {"max": {"field": "items.p"}}
    });
    let (status, v) = search(
        &n,
        "e1",
        json!({"size": 0, "aggs": {
            "f": {"filter": {"range": {"n": {"gte": 10}}}, "aggs": subs},
            "m": {"missing": {"field": "n"}, "aggs": subs},
            "n": {"nested": {"path": "items"}, "aggs": nested_subs},
            // Terms and formats come from the index, also when no document matches.
            "index": {"filter": {"range": {"n": {"gte": 10}}}, "aggs": {
                "t": {"terms": {"field": "k", "min_doc_count": 0}},
                "d": {"sum": {"field": "d"}}}}
        }}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    for name in ["f", "m", "n"] {
        let bucket = &v["aggregations"][name];
        assert_eq!(bucket["doc_count"], 0, "{name}: {v}");
        assert_eq!(bucket["s"]["value"], 0.0, "{name}: {v}");
        assert!(bucket["a"]["value"].is_null(), "{name}: {v}");
        assert!(bucket["hi"]["value"].is_null(), "{name}: {v}");
    }
    let index = &v["aggregations"]["index"];
    assert_eq!(
        index["t"]["buckets"],
        json!([{"key": "x", "doc_count": 0}]),
        "{v}"
    );
    assert_eq!(index["d"]["value_as_string"], "1970-01-01", "{v}");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn hdr_percentiles_across_multiple_indices() {
    let n = node().await;
    let mapping = json!({
        "settings": {"number_of_replicas": 0},
        "mappings": {"properties": {"n": {"type": "integer"}}}
    });
    for (index, range) in [("hdr_a", 0..=7_i64), ("hdr_b", 100..=103_i64)] {
        put(&n, index, mapping.clone()).await;
        let docs: Vec<(String, String)> = range
            .map(|v| (v.to_string(), json!({"n": v}).to_string()))
            .collect();
        bulk(&n, index, &docs).await;
    }
    let (status, v) = search(
        &n,
        "hdr_a,hdr_b",
        json!({
            "size": 0,
            "aggs": {
                "p": {
                    "percentiles": {
                        "field": "n",
                        "hdr": {"number_of_significant_value_digits": 2}
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let values = &v["aggregations"]["p"]["values"];
    assert_eq!(values["1.0"], json!(0.0), "{v}");
    assert_eq!(values["5.0"], json!(0.0), "{v}");
    assert_eq!(values["25.0"], json!(2.0078125), "{v}");
    assert_eq!(values["50.0"], json!(5.0234375), "{v}");
    assert_eq!(values["75.0"], json!(100.4921875), "{v}");
    assert_eq!(values["95.0"], json!(103.4921875), "{v}");
    assert_eq!(values["99.0"], json!(103.4921875), "{v}");
    n.shutdown().await;
}

/// Exact OpenSearch 3.10.1 scores for `function_score`, `match_only_text` phrases,
/// `combined_fields` with missing fields, and `parent_id` with multiple parents (#93).
#[tokio::test(flavor = "multi_thread")]
async fn scores_match_opensearch_93() {
    let n = node().await;
    put(
        &n,
        "s93",
        json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "a": {"type": "text"},
                    "b": {"type": "text"},
                    "m": {"type": "match_only_text"},
                    "n": {"type": "integer"},
                    "j": {"type": "join", "relations": {"p": "c"}}
                }
            }
        }),
    )
    .await;
    let docs = [
        (
            "p1",
            json!({"a": "quick brown fox", "b": "lazy dog", "m": "quick brown fox", "n": 1, "j": "p"}),
        ),
        (
            "p2",
            json!({"a": "quick quick dog", "m": "brown fox quick brown", "n": 5, "j": "p"}),
        ),
        (
            "d3",
            json!({"b": "brown fox jumps over the lazy dog", "n": 3, "m": "fox"}),
        ),
        ("d4", json!({"a": "dog", "b": "quick", "n": 9})),
        ("c1", json!({"n": 2, "j": {"name": "c", "parent": "p1"}})),
    ];
    for (id, doc) in docs {
        let (status, reply) = n
            .call(
                "PUT",
                &format!("/s93/_doc/{id}?routing=1"),
                &doc.to_string(),
            )
            .await;
        assert!(
            status == StatusCode::OK || status == StatusCode::CREATED,
            "{id}: {reply}"
        );
    }
    let (status, _) = n.call("POST", "/s93/_refresh", "").await;
    assert_eq!(status, StatusCode::OK);

    type ScoreCase = (&'static str, Value, &'static [(&'static str, f64)]);
    let cases: &[ScoreCase] = &[
        (
            "fs_avg_replace",
            json!({"query": {"function_score": {
                "query": {"match": {"a": "quick"}},
                "score_mode": "avg",
                "boost_mode": "replace",
                "functions": [
                    {"filter": {"range": {"n": {"gte": 3}}}, "weight": 2},
                    {"field_value_factor": {"field": "n"}, "weight": 3}
                ]
            }}}),
            &[("p2", 3.4), ("p1", 1.0)],
        ),
        (
            "fs_none_replace",
            json!({"query": {"function_score": {
                "query": {"match": {"a": "quick"}},
                "boost_mode": "replace",
                "functions": [{"filter": {"term": {"n": 1000}}, "weight": 2}]
            }}}),
            &[("p1", 1.0), ("p2", 1.0)],
        ),
        (
            "fs_none_sum",
            json!({"query": {"function_score": {
                "query": {"match": {"a": "quick"}},
                "boost_mode": "sum",
                "functions": [{"filter": {"term": {"n": 1000}}, "weight": 2}]
            }}}),
            &[("p2", 1.271_902_9), ("p1", 1.191_280_6)],
        ),
        (
            "fs_zero_w_sum",
            json!({"query": {"function_score": {
                "query": {"match": {"a": "quick"}},
                "score_mode": "sum",
                "boost_mode": "replace",
                "functions": [{"filter": {"range": {"n": {"gte": 0}}}, "weight": 0}]
            }}}),
            &[("p1", 1.0), ("p2", 1.0)],
        ),
        (
            "fs_zero_w_avg",
            json!({"query": {"function_score": {
                "query": {"match": {"a": "quick"}},
                "score_mode": "avg",
                "boost_mode": "replace",
                "functions": [{"filter": {"range": {"n": {"gte": 0}}}, "weight": 0}]
            }}}),
            &[("p1", 1.0), ("p2", 1.0)],
        ),
        (
            "fs_fvf_log",
            json!({"query": {"function_score": {
                "query": {"match": {"a": "quick"}},
                "field_value_factor": {"field": "n", "modifier": "log1p", "factor": 1.2}
            }}}),
            &[("p2", 0.229_784_62), ("p1", 0.065_498_8)],
        ),
        (
            "fs_gauss",
            json!({"query": {"function_score": {
                "query": {"match": {"a": "quick"}},
                "gauss": {"n": {"origin": 1, "scale": 3}}
            }}}),
            &[("p1", 0.191_280_54), ("p2", 0.079_295_665)],
        ),
        (
            "mo_phrase",
            json!({"query": {"match_phrase": {"m": {"query": "quick brown", "boost": 2.5}}}}),
            &[("p1", 2.5), ("p2", 2.5)],
        ),
        (
            "mo_phrase_prefix",
            json!({"query": {"match_phrase_prefix": {"m": {"query": "quick br", "boost": 1.5}}}}),
            &[("p1", 1.5), ("p2", 1.5)],
        ),
        (
            "mo_qs_phrase",
            json!({"query": {"query_string": {"query": "m:\"quick brown\"^1.75"}}}),
            &[("p1", 1.75), ("p2", 1.75)],
        ),
        (
            "combined",
            json!({"query": {"combined_fields": {"query": "quick dog", "fields": ["a", "b"]}}}),
            &[
                ("p2", 0.603_133_44),
                ("d4", 0.581_095_4),
                ("p1", 0.448_879_84),
                ("d3", 0.194_879_53),
            ],
        ),
        (
            "combined_boost",
            json!({"query": {"combined_fields": {"query": "quick dog", "fields": ["a^2", "b"]}}}),
            &[
                ("p2", 0.693_861_2),
                ("d4", 0.643_425_94),
                ("p1", 0.507_390_26),
                ("d3", 0.225_151_43),
            ],
        ),
        (
            "parent_id",
            json!({"query": {"parent_id": {"type": "c", "id": "p1"}}}),
            &[("c1", 0.213_638_01)],
        ),
        (
            "parent_id_boost",
            json!({"query": {"parent_id": {"type": "c", "id": "p1", "boost": 2.0}}}),
            &[("c1", 0.427_276_02)],
        ),
    ];

    for (name, body, expected) in cases {
        let (status, v) = search(&n, "s93", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{name}: {v}");
        let got: Vec<(&str, f64)> = v["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| (h["_id"].as_str().unwrap(), h["_score"].as_f64().unwrap()))
            .collect();
        assert_eq!(got.len(), expected.len(), "{name}: {got:?}");
        for ((gid, gs), (eid, es)) in got.iter().zip(expected.iter()) {
            assert_eq!(gid, eid, "{name}: {got:?}");
            assert!(
                (gs - es).abs() < 1e-6,
                "{name} doc {gid}: got {gs}, want {es}"
            );
        }
    }
    n.shutdown().await;
}

/// Parity checks for `_id`/`_index`/`_routing` query families, keyword wildcard normalization,
/// ASCII-only wildcard folding, and `copy_to` highlight `sourcePaths` (#108).
#[tokio::test(flavor = "multi_thread")]
async fn metadata_queries_keyword_wildcards_and_copy_to_highlight_108() {
    let n = node().await;
    put(
        &n,
        "q108",
        json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "fold_a": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase", "asciifolding"]
                        }
                    },
                    "normalizer": {
                        "fold_n": {
                            "type": "custom",
                            "filter": ["lowercase", "asciifolding"]
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "label": {
                        "type": "text",
                        "analyzer": "fold_a",
                        "fields": {"keyword": {"type": "keyword", "normalizer": "fold_n"}}
                    },
                    "tag": {
                        "type": "text",
                        "analyzer": "fold_a",
                        "fields": {"keyword": {"type": "keyword", "normalizer": "fold_n"}}
                    },
                    "place": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                    "src_code": {"type": "keyword", "copy_to": "dst_search"},
                    "dst_search": {"type": "text", "analyzer": "fold_a"}
                }
            }
        }),
    )
    .await;
    let (st, _) = n
        .call(
            "PUT",
            "/q108/_doc/d1?routing=rt1&refresh=true",
            r#"{"label":"Rüya","tag":"Ruya.Test","place":"İsland","src_code":"REF-42"}"#,
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, _) = n
        .call(
            "PUT",
            "/q108/_doc/d2?routing=rt2&refresh=true",
            r#"{"label":"Bora","tag":"bora.test","place":"island","dst_search":"REF-42 9"}"#,
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);
    let (st, _) = n
        .call(
            "PUT",
            "/q108/_doc/d3?routing=rt3&refresh=true",
            r#"{"label":"Deniz","tag":"deniz.test","place":"valley","src_code":"REF-42","dst_search":"REF-42 9"}"#,
        )
        .await;
    assert!(st == StatusCode::OK || st == StatusCode::CREATED);

    // Allowed `_id`, `_index`, and `_routing` queries.
    for (label, q, expected_ids) in [
        ("match _id", json!({"match": {"_id": "d1"}}), vec!["d1"]),
        (
            "match _id untokenized",
            json!({"match": {"_id": "d1 d2"}}),
            vec![],
        ),
        (
            "match_phrase _id",
            json!({"match_phrase": {"_id": "d1"}}),
            vec!["d1"],
        ),
        (
            "multi_match _id",
            json!({"multi_match": {"query": "d1", "fields": ["_id"]}}),
            vec!["d1"],
        ),
        (
            "query_string _id",
            json!({"query_string": {"query": "_id:d1"}}),
            vec!["d1"],
        ),
        (
            "query_string default_field _id",
            json!({"query_string": {"default_field": "_id", "query": "d1"}}),
            vec!["d1"],
        ),
        (
            "query_string _id wildcard lenient",
            json!({"query_string": {"query": "_id:d*"}}),
            vec![],
        ),
        (
            "simple_query_string _id",
            json!({"simple_query_string": {"fields": ["_id"], "query": "d1"}}),
            vec!["d1"],
        ),
        (
            "term _id ci verbatim",
            json!({"term": {"_id": {"value": "d1", "case_insensitive": true}}}),
            vec!["d1"],
        ),
        (
            "multi_match _index",
            json!({"multi_match": {"query": "q108", "fields": ["_index"]}}),
            vec!["d1", "d2", "d3"],
        ),
        (
            "prefix _index",
            json!({"prefix": {"_index": "q10"}}),
            vec!["d1", "d2", "d3"],
        ),
        (
            "wildcard _index ci",
            json!({"wildcard": {"_index": {"value": "Q10*", "case_insensitive": true}}}),
            vec!["d1", "d2", "d3"],
        ),
        (
            "query_string _index regexp lenient",
            json!({"query_string": {"query": "_index:/q10.*/"}}),
            vec![],
        ),
        (
            "match _routing",
            json!({"match": {"_routing": "rt1"}}),
            vec!["d1"],
        ),
        (
            "prefix _routing",
            json!({"prefix": {"_routing": "rt1"}}),
            vec!["d1"],
        ),
        (
            "wildcard _routing",
            json!({"wildcard": {"_routing": "rt*"}}),
            vec!["d1", "d2", "d3"],
        ),
        (
            "regexp _routing",
            json!({"regexp": {"_routing": "rt1"}}),
            vec!["d1"],
        ),
        (
            "match_bool_prefix _id",
            json!({"match_bool_prefix": {"_id": "d"}}),
            vec![],
        ),
        (
            "match_bool_prefix _index",
            json!({"match_bool_prefix": {"_index": "q10"}}),
            vec![],
        ),
        (
            "match_bool_prefix _routing",
            json!({"match_bool_prefix": {"_routing": "rt"}}),
            vec![],
        ),
    ] {
        let (st, v) = search(&n, "q108", json!({"query": q, "sort": [{"_id": "asc"}]})).await;
        assert_eq!(st, StatusCode::OK, "{label}: {v}");
        let ids: Vec<&str> = v["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| h["_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, expected_ids, "{label}: {v}");
    }

    // Refused metadata queries.
    for (label, q) in [
        ("prefix _id", json!({"prefix": {"_id": "d"}})),
        ("wildcard _id", json!({"wildcard": {"_id": "d*"}})),
        ("regexp _id", json!({"regexp": {"_id": "d.*"}})),
        ("fuzzy _id", json!({"fuzzy": {"_id": "d2"}})),
        (
            "match_phrase_prefix _id",
            json!({"match_phrase_prefix": {"_id": "d"}}),
        ),
        (
            "sqs prefix _id",
            json!({"simple_query_string": {"fields": ["_id"], "query": "d*"}}),
        ),
        ("match _id empty", json!({"match": {"_id": ""}})),
        ("regexp _index", json!({"regexp": {"_index": "q10.*"}})),
        ("fuzzy _index", json!({"fuzzy": {"_index": "q10"}})),
        (
            "match_phrase_prefix _index",
            json!({"match_phrase_prefix": {"_index": "q10"}}),
        ),
        (
            "match_phrase_prefix _routing",
            json!({"match_phrase_prefix": {"_routing": "rt"}}),
        ),
    ] {
        let (st, v) = search(&n, "q108", json!({"query": q})).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{label}: {v}");
    }

    // Keyword wildcard normalizes `*rüya*`, text wildcard does not.
    let (_, kw) = search(
        &n,
        "q108",
        json!({"query": {"wildcard": {"tag.keyword": {"value": "*rüya*"}}}}),
    )
    .await;
    assert_eq!(kw["hits"]["total"]["value"], 1, "{kw}");
    assert_eq!(kw["hits"]["hits"][0]["_score"], 1.0, "{kw}");
    let (_, txt) = search(
        &n,
        "q108",
        json!({"query": {"wildcard": {"label": {"value": "*rüya*"}}}}),
    )
    .await;
    assert_eq!(txt["hits"]["total"]["value"], 0, "{txt}");

    // Case-insensitive wildcard on a standard text field folds ASCII only.
    let (_, ci) = search(
        &n,
        "q108",
        json!({"query": {"wildcard": {"place": {"value": "*\u{0130}sland*", "case_insensitive": true}}}}),
    )
    .await;
    assert_eq!(ci["hits"]["total"]["value"], 0, "{ci}");

    // Highlighting a copy_to target follows OpenSearch `sourcePaths`: both paths must be present.
    let (st, hl) = search(
        &n,
        "q108",
        json!({
            "query": {"match": {"dst_search": {"query": "REF-42", "operator": "and"}}},
            "sort": [{"_id": "asc"}],
            "_source": false,
            "highlight": {"fields": {"dst_search": {}}}
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{hl}");
    let hits = hl["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 3, "{hl}");
    assert!(hits[0].get("highlight").is_none(), "d1: {hits:?}");
    assert!(hits[1].get("highlight").is_none(), "d2: {hits:?}");
    assert!(hits[2].get("highlight").is_some(), "d3: {hits:?}");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn package1_query_and_highlight_fixes() {
    let n = node().await;
    put(
        &n,
        "p1",
        json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "edge_idx": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase", "edge_1_10"]
                        },
                        "edge_srch": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase"]
                        }
                    },
                    "filter": {
                        "edge_1_10": {
                            "type": "edge_ngram",
                            "min_gram": 1,
                            "max_gram": 10
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "fuzzy_f": {"type": "text"},
                    "body_multi": {"type": "text"},
                    "sayt": {"type": "search_as_you_type"},
                    "notes": {"type": "text"},
                    "edge_name": {
                        "type": "text",
                        "analyzer": "edge_idx",
                        "search_analyzer": "edge_srch"
                    }
                }
            }
        }),
    )
    .await;

    bulk(
        &n,
        "p1",
        &[
            (
                "d1".into(),
                json!({
                    "fuzzy_f": "siparis",
                    "body_multi": ["birinci de\u{011f}er", "\u{0130}stanbul'da ikinci de\u{011f}er"],
                    "sayt": "Istanbul",
                    "notes": "sipari siparis sipari\u{015f}",
                    "edge_name": "Anadolu"
                })
                .to_string(),
            ),
            (
                "d2".into(),
                json!({
                    "fuzzy_f": "sipari",
                    "sayt": "ispanya",
                    "notes": "sipari\u{015f}ler anahtar",
                    "edge_name": "Ankara"
                })
                .to_string(),
            ),
            (
                "d3".into(),
                json!({
                    "fuzzy_f": "siparsa",
                    "sayt": "internet",
                    "notes": "siparis",
                    "edge_name": "Atlas"
                })
                .to_string(),
            ),
            (
                "d4".into(),
                json!({
                    "fuzzy_f": "siparsx",
                    "sayt": "Ankara",
                    "notes": "sipari\u{015f}ler",
                    "edge_name": "Ahmet"
                })
                .to_string(),
            ),
            (
                "d5".into(),
                json!({
                    "fuzzy_f": "siparsz",
                    "sayt": "Izmir",
                    "notes": "sipari",
                    "edge_name": "Ege"
                })
                .to_string(),
            ),
            (
                "d6".into(),
                json!({
                    "fuzzy_f": "fatura",
                    "sayt": "Kuzey",
                    "notes": "sipari\u{015f}ler",
                    "edge_name": "Kuzey"
                })
                .to_string(),
            ),
        ],
    )
    .await;
    let (st, _) = n
        .call("POST", "/p1/_forcemerge?max_num_segments=1", "")
        .await;
    assert_eq!(st, StatusCode::OK);

    // 1. fuzzy with rewrite: constant_score ignores max_expansions.
    let (st, fz) = search(
        &n,
        "p1",
        json!({
            "query": {
                "fuzzy": {
                    "fuzzy_f": {
                        "value": "sipars",
                        "fuzziness": "AUTO",
                        "prefix_length": 5,
                        "max_expansions": 1,
                        "rewrite": "constant_score"
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "fuzzy cs: {fz}");
    assert_eq!(fz["hits"]["total"]["value"], 5, "fuzzy cs: {fz}");

    // 2. match_phrase on ._index_prefix: single-term matches lowercased token; multi-term returns 400.
    let (st, mp_ok) = search(
        &n,
        "p1",
        json!({"query": {"match_phrase": {"sayt._index_prefix": "I "}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mp single: {mp_ok}");
    assert_eq!(mp_ok["hits"]["total"]["value"], 4, "mp single: {mp_ok}");

    let (st, mp_err) = search(
        &n,
        "p1",
        json!({"query": {"match_phrase": {"sayt._index_prefix": "foo bar"}}}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "mp multi: {mp_err}");
    let err_text = mp_err.to_string();
    assert!(
        err_text.contains("which is of type [prefix]"),
        "mp multi error: {err_text}"
    );

    // 3. plain highlighter with no_match_size skips fallback when another value matched.
    let (st, hl) = search(
        &n,
        "p1",
        json!({
            "query": {"match_phrase": {"body_multi": "birinci de\u{011f}er"}},
            "highlight": {
                "type": "plain",
                "fields": {
                    "body_multi": {
                        "number_of_fragments": 3,
                        "no_match_size": 150
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "plain hl: {hl}");
    assert_eq!(
        hl["hits"]["hits"][0]["highlight"]["body_multi"],
        json!(["<em>birinci</em> <em>de\u{011f}er</em>"]),
        "plain hl: {hl}"
    );

    // 4. single-slot match_phrase_prefix scores each expanded term with its own IDF.
    let (st, mpp) = search(
        &n,
        "p1",
        json!({"query": {"match_phrase_prefix": {"notes": {"query": "sip"}}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mpp: {mpp}");
    let mpp_hits = mpp["hits"]["hits"].as_array().expect("mpp hits");
    let d5_score = mpp_hits
        .iter()
        .find(|h| h["_id"] == "d5")
        .and_then(|h| h["_score"].as_f64())
        .expect("d5 score");
    let d4_score = mpp_hits
        .iter()
        .find(|h| h["_id"] == "d4")
        .and_then(|h| h["_score"].as_f64())
        .expect("d4 score");
    assert!(
        d5_score > d4_score + 0.1,
        "rare term d5 ({d5_score}) should outscore common term d4 ({d4_score}): {mpp}"
    );

    // 5. multi_match(bool_prefix) honors field search_analyzer instead of edge_ngram index analyzer.
    let (st, mm) = search(
        &n,
        "p1",
        json!({
            "query": {
                "multi_match": {
                    "query": "ana",
                    "type": "bool_prefix",
                    "fields": ["edge_name"]
                }
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mm search_analyzer: {mm}");
    assert_eq!(mm["hits"]["total"]["value"], 1, "mm search_analyzer: {mm}");
    assert_eq!(
        mm["hits"]["hits"][0]["_id"], "d1",
        "mm search_analyzer: {mm}"
    );

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn package2_analysis_version_privacy_and_sayt() {
    let n = node().await;

    // 1. User cannot set the private analysis version key in create, _settings, or templates.
    for (method, path, body) in [
        (
            "PUT",
            "/priv_bad1",
            json!({"settings": {"__quorix_analysis_version": "1"}}),
        ),
        (
            "PUT",
            "/priv_bad2",
            json!({"settings": {"index.__quorix_analysis_version": "1"}}),
        ),
        (
            "PUT",
            "/_index_template/tpl_bad",
            json!({
                "index_patterns": ["tpl_*"],
                "template": {"settings": {"index.__quorix_analysis_version": "1"}}
            }),
        ),
    ] {
        let (st, resp) = n.call(method, path, &body.to_string()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{path}: {resp}");
    }

    put(
        &n,
        "p2",
        json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "tr_custom": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["tr_lower", "tr_stop"]
                        }
                    },
                    "filter": {
                        "tr_lower": {
                            "type": "lowercase",
                            "language": "turkish"
                        },
                        "tr_stop": {
                            "type": "stop",
                            "stopwords": "_turkish_"
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "sayt_title": {"type": "search_as_you_type", "analyzer": "tr_custom"},
                    "sayt_default": {"type": "search_as_you_type"},
                    "company": {
                        "properties": {
                            "name": {
                                "type": "text",
                                "analyzer": "tr_custom",
                                "fields": {
                                    "sayt": {"type": "search_as_you_type", "analyzer": "tr_custom"}
                                }
                            }
                        }
                    }
                }
            }
        }),
    )
    .await;

    // _settings update refuses the hidden setting.
    let (st, upd) = n
        .call(
            "PUT",
            "/p2/_settings",
            &json!({"index.__quorix_analysis_version": "1"}).to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "update hidden setting: {upd}");

    // The hidden setting never appears in GET _settings or GET /_cluster/state.
    for path in ["/p2/_settings", "/_cluster/state/metadata/p2"] {
        let (st, resp) = n.call("GET", path, "").await;
        assert_eq!(st, StatusCode::OK, "{path}: {resp}");
        assert!(
            !resp.to_string().contains("__quorix_analysis_version"),
            "{path} leaked hidden setting: {resp}"
        );
    }

    bulk(
        &n,
        "p2",
        &[
            (
                "d1".into(),
                json!({
                    "sayt_title": "\u{0130}stanbul \u{015f}irketi",
                    "sayt_default": "Istanbul one two",
                    "company": {"name": "Anadolu Finans"}
                })
                .to_string(),
            ),
            (
                "d2".into(),
                json!({
                    "sayt_title": "I\u{015f}\u{0131}klar",
                    "sayt_default": "ispanya",
                    "company": {"name": "I\u{015f}\u{0131}k Group"}
                })
                .to_string(),
            ),
        ],
    )
    .await;
    let (st, _) = n
        .call("POST", "/p2/_forcemerge?max_num_segments=1", "")
        .await;
    assert_eq!(st, StatusCode::OK);

    // 2. search_as_you_type honors Turkish analyzer ("Işıklar" does not match prefix "i").
    let (st, pref) = search(
        &n,
        "p2",
        json!({"query": {"prefix": {"sayt_title": {"value": "i"}}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "sayt prefix: {pref}");
    assert_eq!(pref["hits"]["total"]["value"], 1, "sayt prefix: {pref}");
    assert_eq!(pref["hits"]["hits"][0]["_id"], "d1", "sayt prefix: {pref}");

    // 3. ._2gram is indexed as text with a shingle analyzer (partial words do not match,
    // full 2-word shingle does).
    let (st, g2) = search(
        &n,
        "p2",
        json!({"query": {"match_phrase_prefix": {"sayt_title._2gram": "istanbul"}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "sayt _2gram mpp: {g2}");
    assert_eq!(
        g2["hits"]["total"]["value"], 0,
        "sayt _2gram single word: {g2}"
    );
    let (st, g2_partial) = search(
        &n,
        "p2",
        json!({"query": {"match_bool_prefix": {"sayt_title._2gram": "ist \u{015f}ir"}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "sayt _2gram mbp partial: {g2_partial}");
    assert_eq!(
        g2_partial["hits"]["total"]["value"], 0,
        "sayt _2gram mbp partial: {g2_partial}"
    );
    let (st, g2_exact) = search(
        &n,
        "p2",
        json!({"query": {"match": {"sayt_title._2gram": "\u{0130}stanbul \u{015f}irketi"}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "sayt _2gram exact: {g2_exact}");
    assert_eq!(
        g2_exact["hits"]["total"]["value"], 1,
        "sayt _2gram exact: {g2_exact}"
    );

    // 4. Multi-field search_as_you_type emits ._index_prefix (rejects multi-term match_phrase,
    // and inherits parent Turkish stopword analyzer so "İÇİN ğ" reduces to 1 term and returns 200).
    let (st, mf_ok) = search(
        &n,
        "p2",
        json!({"query": {"match_phrase": {"company.name.sayt._index_prefix": "\u{0130}\u{00c7}\u{0130}N \u{011f}"}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "sayt subfield mp stopword: {mf_ok}");
    let (st, mf_err) = search(
        &n,
        "p2",
        json!({"query": {"match_phrase": {"company.name.sayt._index_prefix": "\u{015f} \u{00e7}al"}}}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "sayt subfield mp: {mf_err}");
    assert!(
        mf_err.to_string().contains("which is of type [prefix]"),
        "sayt subfield mp error: {mf_err}"
    );

    // 5. ._index_prefix omits norms so d1 ("Istanbul one two") and d2 ("ispanya") tie in BM25,
    // and match_phrase_prefix is always rejected on ._index_prefix even for one token.
    let (st, ip) = search(
        &n,
        "p2",
        json!({"query": {"match_phrase": {"sayt_default._index_prefix": "I "}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "sayt _index_prefix norm: {ip}");
    let hits = ip["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), 2, "sayt _index_prefix norm: {ip}");
    let s0 = hits[0]["_score"].as_f64().expect("s0");
    let s1 = hits[1]["_score"].as_f64().expect("s1");
    assert!(
        (s0 - s1).abs() < 1e-6,
        "expected equal norms: s0={s0} s1={s1} ({ip})"
    );
    let (st, mpp_ip) = search(
        &n,
        "p2",
        json!({"query": {"match_phrase_prefix": {"sayt_title._index_prefix": "\u{0130}\u{00c7}\u{0130}N \u{015f}"}}}),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "sayt _index_prefix mpp: {mpp_ip}"
    );

    // 6. case_insensitive prefix with scoring_boolean on ._index_prefix returns 200 (score 1.0).
    let (st, pref_sb) = search(
        &n,
        "p2",
        json!({"query": {"prefix": {"sayt_title._index_prefix": {"value": "i", "case_insensitive": true, "rewrite": "scoring_boolean"}}}}),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "prefix scoring_boolean on ip: {pref_sb}"
    );
    if let Some(max_s) = pref_sb["hits"]["max_score"].as_f64() {
        assert!(
            (max_s - 1.0).abs() < 1e-6,
            "expected 1.0 max_score: {pref_sb}"
        );
    }

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn package3_query_and_highlight_fixes() {
    let n = node().await;
    put(
        &n,
        "p3",
        json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "t": {"type": "text"},
                    "tags": {"type": "keyword"},
                    "mv": {"type": "text"}
                }
            }
        }),
    )
    .await;
    let docs: Vec<(String, String)> = vec![
        ("d1".into(), json!({"t": "\u{015f}irket", "tags": ["g\u{00fc}venli", "a"], "mv": ["first value here", "second \u{00f6}demeler value"]}).to_string()),
        ("d2".into(), json!({"t": "\u{015f}irket a b \u{015f}ablon", "tags": ["g\u{00fc}vende", "b"]}).to_string()),
        ("d3".into(), json!({"t": "\u{015f}irket \u{015f}ablon", "tags": ["g\u{00fc}venli", "c", "d"]}).to_string()),
        ("d4".into(), json!({"t": "\u{015f}ablon \u{015f}irket", "tags": ["g\u{00fc}venli"]}).to_string()),
        ("d5".into(), json!({"t": "\u{015f}irket x y z \u{015f}ablon", "tags": ["g\u{00fc}vende", "e"]}).to_string()),
        ("d6".into(), json!({"t": "\u{015f}irket a \u{015f}ablon", "tags": ["g\u{00fc}venli", "f", "g", "h"]}).to_string()),
        ("d7".into(), json!({"t": "\u{015f}irket \u{015f}irket", "tags": ["g\u{00fc}vende", "i"]}).to_string()),
        ("d8".into(), json!({"t": "other", "tags": ["g\u{00fc}vende", "j"]}).to_string()),
    ];
    bulk(&n, "p3", &docs).await;
    let (st, _) = n
        .call("POST", "/p3/_forcemerge?max_num_segments=1", "")
        .await;
    assert_eq!(st, StatusCode::OK);

    // 1. match_phrase_prefix with slop=1 matches OpenSearch 3.10.1 (d3, d6, d7 only).
    let (st, mpp) = search(
        &n,
        "p3",
        json!({"query": {"match_phrase_prefix": {"t": {"query": "\u{015f}irket \u{015f}", "slop": 1}}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "mpp slop 1: {mpp}");
    let mut ids: Vec<&str> = mpp["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id"))
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, vec!["d3", "d6", "d7"], "mpp slop 1: {mpp}");

    // 2. fuzzy on multi-valued keyword uses real avgdl (2.25, top score 0.34948596).
    let (st, fz) = search(
        &n,
        "p3",
        json!({"query": {"fuzzy": {"tags": {"value": "g\u{00fc}venlx", "fuzziness": 2}}}}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "fuzzy tags: {fz}");
    let top_score = fz["hits"]["hits"][0]["_score"].as_f64().expect("score");
    assert!(
        (top_score - 0.349_485_96).abs() < 1e-5,
        "expected OS 3.10.1 score 0.34948596, got {top_score} ({fz})"
    );

    // 3. unified multi-value highlight with number_of_fragments: 0 defers no_match_size.
    let (st, hl) = search(
        &n,
        "p3",
        json!({
            "query": {"prefix": {"mv": {"value": "\u{00f6}de"}}},
            "highlight": {
                "type": "unified",
                "fields": {"mv": {"fragment_size": 0, "number_of_fragments": 0, "no_match_size": 150}}
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "unified mv no_match: {hl}");
    let frags = hl["hits"]["hits"][0]["highlight"]["mv"]
        .as_array()
        .expect("frags");
    assert_eq!(frags.len(), 1, "expected 1 matching fragment: {hl}");

    // 4. mapping char filter rejects invalid \uZZZZ escape with 500 runtime_exception.
    let (st, bad) = n
        .call(
            "POST",
            "/_analyze",
            &json!({
                "char_filter": [{"type": "mapping", "mappings": ["a => \\uZZZZ"]}],
                "tokenizer": "keyword",
                "text": "a"
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "bad unicode: {bad}");
    assert_eq!(bad["error"]["type"], "runtime_exception", "{bad}");
    assert!(
        bad["error"]["reason"]
            .as_str()
            .unwrap_or("")
            .contains("For input string: \"ZZZZ\" under radix 16"),
        "{bad}"
    );

    n.shutdown().await;
}
