//! Signed zero, `half_float`/`float` value rendering, `range` syntax and `simple_query_string`
//! operators over a real `QuorixHttpServer`.
//!
//! The mapping, documents and expected answers were recorded from OpenSearch 3.10.1.

#![deny(unsafe_code)]
#![allow(clippy::approx_constant)]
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

const MAPPING: &str = r#"{"mappings":{"properties":{"k":{"type":"keyword"},"t":{"type":"text"},"sf":{"type":"scaled_float","scaling_factor":100},"hf":{"type":"half_float"},"f":{"type":"float"},"d":{"type":"double"},"i":{"type":"integer"},"dt":{"type":"date"}}}}"#;

const DOCS: [&str; 5] = [
    r#"{"k":"a","t":"quick brown fox","sf":1.23,"hf":0.1,"f":0.1,"d":-0.0,"i":1,"dt":"2024-01-01"}"#,
    r#"{"k":"b","t":"lazy dog","sf":1.235,"hf":3.14159,"f":3.14159,"d":0.0,"i":2,"dt":"2024-02-01"}"#,
    r#"{"k":"c","t":"brown dog","sf":10,"hf":65504,"f":10000000000.0,"d":1.5,"i":3,"dt":"2024-03-01"}"#,
    r#"{"k":"a","t":"fox","sf":-0.005,"hf":1.0005,"f":16777217,"d":1e+300,"i":4,"dt":"2024-04-01"}"#,
    r#"{"k":"d","t":"quick quick fox","sf":99.999,"hf":-0.0,"f":-0.0,"d":2.5,"i":5}"#,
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

async fn search(n: &Node, body: &str) -> (StatusCode, Value) {
    n.call("POST", "/tmp_fix_known/_search", body).await
}

fn hit_ids(v: &Value) -> Vec<u32> {
    let mut ids: Vec<u32> = v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").parse().expect("numeric id"))
        .collect();
    ids.sort_unstable();
    ids
}

fn num(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

/// Signed zero must survive: `-0.0` and `0.0` are different keys, ranks and distinct values.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn signed_zero_stays_apart_in_terms_composite_cardinality_and_percentiles() {
    let n = node().await;
    seeded(&n).await;

    for (field, expected_buckets) in [("d", 5_usize), ("f", 5), ("hf", 5)] {
        let (st, terms) = search(
            &n,
            &format!(r#"{{"size":0,"aggs":{{"a":{{"terms":{{"field":"{field}"}}}}}}}}"#),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{terms}");
        let buckets = terms["aggregations"]["a"]["buckets"]
            .as_array()
            .expect("buckets");
        assert_eq!(buckets.len(), expected_buckets, "terms {field}");
        let first = num(&buckets[0]["key"]);
        assert!(
            first == 0.0 && first.is_sign_negative(),
            "terms {field}: {first:?}"
        );
        if field == "d" {
            let second = num(&buckets[1]["key"]);
            assert!(
                second == 0.0 && second.is_sign_positive(),
                "terms d second key"
            );
        }

        let (st, composite) = search(
            &n,
            &format!(
                r#"{{"size":0,"aggs":{{"a":{{"composite":{{"sources":[{{"x":{{"terms":{{"field":"{field}"}}}}}}]}}}}}}}}"#
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{composite}");
        let buckets = composite["aggregations"]["a"]["buckets"]
            .as_array()
            .expect("buckets");
        assert_eq!(buckets.len(), expected_buckets, "composite {field}");
        let first = num(&buckets[0]["key"]["x"]);
        assert!(
            first == 0.0 && first.is_sign_negative(),
            "composite {field}"
        );
    }

    let (_, card) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"cardinality":{"field":"d"}}}}"#,
    )
    .await;
    assert_eq!(card["aggregations"]["a"]["value"], 5);

    for field in ["d", "f", "hf"] {
        let (_, pct) = search(
            &n,
            &format!(r#"{{"size":0,"aggs":{{"a":{{"percentiles":{{"field":"{field}"}}}}}}}}"#),
        )
        .await;
        let values = &pct["aggregations"]["a"]["values"];
        for key in ["1.0", "5.0"] {
            let v = num(&values[key]);
            assert!(v == 0.0 && v.is_sign_negative(), "pct {field} {key}: {v:?}");
        }
    }
    let (_, pct) = search(
        &n,
        r#"{"size":0,"aggs":{"a":{"percentiles":{"field":"d"}}}}"#,
    )
    .await;
    let values = &pct["aggregations"]["a"]["values"];
    assert_eq!(num(&values["25.0"]), 0.0);
    assert!(num(&values["25.0"]).is_sign_positive());
    assert_eq!(num(&values["50.0"]), 1.5);
    n.shutdown().await;
}

/// `fields` renders the `_source` number converted by the field type; `collapse` renders the
/// doc value.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn half_float_fields_and_collapse_values() {
    let n = node().await;
    seeded(&n).await;

    let (_, fields) = search(&n, r#"{"fields":["hf"],"_source":false,"sort":["i"]}"#).await;
    let got: Vec<f64> = fields["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| num(&h["fields"]["hf"][0]))
        .collect();
    assert_eq!(got[..4], [0.1, 3.14159, 65504.0, 1.0005]);
    assert!(got[4] == 0.0 && got[4].is_sign_negative());

    let (_, collapsed) = search(&n, r#"{"collapse":{"field":"hf"},"sort":["i"]}"#).await;
    let got: Vec<f64> = collapsed["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| num(&h["fields"]["hf"][0]))
        .collect();
    assert_eq!(got[..4], [0.0999755859375, 3.140625, 65504.0, 1.0009765625]);

    let (_, collapsed) = search(&n, r#"{"collapse":{"field":"f"},"sort":["i"]}"#).await;
    let got: Vec<f64> = collapsed["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| num(&h["fields"]["f"][0]))
        .collect();
    assert_eq!(got[0], 0.100_000_001_490_116_12);
    assert_eq!(got[3], 16_777_216.0);
    n.shutdown().await;
}

/// `range` accepts `from`/`to` with `include_lower`/`include_upper` (booleans or strings) and
/// rejects two bounds of the same side.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn range_query_bound_syntax() {
    let n = node().await;
    seeded(&n).await;

    let ok: &[(&str, Vec<u32>)] = &[
        (
            r#"{"range":{"i":{"from":2,"to":4,"include_lower":false,"include_upper":false}}}"#,
            vec![2],
        ),
        (
            r#"{"range":{"dt":{"from":"2024-02-01","to":"2024-04-01","include_lower":false,"include_upper":false}}}"#,
            vec![2],
        ),
        (
            r#"{"range":{"i":{"from":2,"include_lower":"false"}}}"#,
            vec![2, 3, 4],
        ),
        (
            r#"{"range":{"dt":{"from":"2024-02-01","include_lower":"false"}}}"#,
            vec![2, 3],
        ),
    ];
    for (query, expected) in ok {
        let (st, r) = search(&n, &format!(r#"{{"query":{query}}}"#)).await;
        assert_eq!(st, StatusCode::OK, "{query}: {r}");
        assert_eq!(&hit_ids(&r), expected, "{query}");
    }

    for query in [
        r#"{"range":{"i":{"gt":1,"gte":3}}}"#,
        r#"{"range":{"dt":{"gt":"2024-01-01","gte":"2024-03-01"}}}"#,
    ] {
        let (st, r) = search(&n, &format!(r#"{{"query":{query}}}"#)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{query}: {r}");
        assert_eq!(r["error"]["type"], "parsing_exception");
        assert_eq!(
            r["error"]["reason"],
            "invalid lower bound for [range] query"
        );
    }
    n.shutdown().await;
}

/// A negative number after a comparison operator is the bound, not a negation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn query_string_comparison_with_negative_zero() {
    let n = node().await;
    seeded(&n).await;
    let (st, r) = search(&n, r#"{"query":{"query_string":{"query":"d:>=-0.0"}}}"#).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    assert_eq!(hit_ids(&r), vec![0, 1, 2, 3, 4]);
    n.shutdown().await;
}

/// `fox + quick -lazy`: the infix `+` makes `fox` and `quick` required together, and the
/// negated term is a separate optional clause matching every document without `lazy`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn simple_query_string_plus_and_minus_tree() {
    let n = node().await;
    seeded(&n).await;
    let (st, r) = search(
        &n,
        r#"{"query":{"simple_query_string":{"query":"fox + quick -lazy","fields":["t"]}}}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");
    assert_eq!(hit_ids(&r), vec![0, 2, 3, 4]);
    let score_of = |id: &str| -> f64 {
        r["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .find(|h| h["_id"] == id)
            .map(|h| num(&h["_score"]))
            .expect("hit")
    };
    assert!((score_of("4") - 1.709_671_7).abs() < 1e-4);
    assert!((score_of("0") - 1.559_680_5).abs() < 1e-4);
    assert!((score_of("2") - 1.0).abs() < 1e-6);
    assert!((score_of("3") - 1.0).abs() < 1e-6);
    n.shutdown().await;
}
