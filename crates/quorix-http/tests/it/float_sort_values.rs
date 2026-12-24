//! Sort-value rendering and `search_after` round trips for floating point fields over a real
//! `QuorixHttpServer` backed by `SingleNodeEngine`.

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

/// Raw text of every `"sort":[...]` array in a search response, in hit order.
fn sort_arrays(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(pos) = rest.find("\"sort\":[") {
        let after = &rest[pos + "\"sort\":".len()..];
        let end = after.find(']').expect("closing bracket") + 1;
        out.push(after[..end].to_owned());
        rest = &after[end..];
    }
    out
}

fn hit_ids(v: &Value) -> Vec<String> {
    v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").to_owned())
        .collect()
}

const MAPPING: &str = r#"{"mappings":{"properties":{"f":{"type":"float"},"h":{"type":"half_float"},"d":{"type":"double"},"s":{"type":"scaled_float","scaling_factor":100},"n":{"type":"long"}}}}"#;

async fn create(n: &Node, index: &str) {
    let (st, r) = n.call("PUT", &format!("/{index}"), MAPPING).await;
    assert_eq!(st, StatusCode::OK, "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn float_family_sort_values_render_at_field_precision() {
    let n = node().await;
    create(&n, "t").await;
    bulk(
        &n,
        "t",
        &[
            (
                "1".into(),
                json!({"f":1999.98,"h":1.1,"d":1999.98,"s":19.99}).to_string(),
            ),
            (
                "2".into(),
                json!({"f":0.1,"h":1000.3,"d":0.1,"s":0.1}).to_string(),
            ),
            ("3".into(), json!({"n":1}).to_string()),
        ],
    )
    .await;
    // Values and order verified against OpenSearch 3.10.1.
    let expect_asc = [
        r#"[0.1,1000.5,0.1,0.1]"#,
        r#"[1999.98,1.0996094,1999.98,19.990000000000002]"#,
        r#"["Infinity","Infinity","Infinity","Infinity"]"#,
    ];
    let expect_desc = [
        r#"[1999.98,1.0996094,1999.98,19.990000000000002]"#,
        r#"[0.1,1000.5,0.1,0.1]"#,
        r#"["-Infinity","-Infinity","-Infinity","-Infinity"]"#,
    ];
    for (order, expect) in [("asc", expect_asc), ("desc", expect_desc)] {
        let body = format!(
            r#"{{"sort":[{{"f":"{order}"}},{{"h":"{order}"}},{{"d":"{order}"}},{{"s":"{order}"}}]}}"#
        );
        let (st, _v, raw) = n.call_raw("POST", "/t/_search", &body).await;
        assert_eq!(st, StatusCode::OK, "{raw}");
        assert_eq!(sort_arrays(&raw), expect, "order {order}");
    }
    // Aggregations keep the widened double (OpenSearch prints it unchanged).
    let (_, _v, raw) = n
        .call_raw(
            "POST",
            "/t/_search",
            r#"{"size":0,"aggs":{"mx":{"max":{"field":"f"}}}}"#,
        )
        .await;
    assert!(raw.contains("1999.97998046875"), "{raw}");
    n.shutdown().await;
}

const FLOAT_POOL: [(&str, &str, &str); 5] = [
    ("1999.98", "1.1", "19.99"),
    ("0.1", "1000.3", "0.1"),
    ("3.3", "0.1", "3.33"),
    ("7.77", "3.3", "7.77"),
    ("16777.217", "2048.7", "100.01"),
];

async fn seed_ties(n: &Node, index: &str) {
    create(n, index).await;
    let mut docs = Vec::new();
    for i in 0..60_u32 {
        let id = format!("{i:03}");
        let src = if i % 12 == 11 {
            // No float values at all: exercises the missing sentinel inside a cursor.
            format!(r#"{{"n":{i}}}"#)
        } else {
            let (f, h, s) = FLOAT_POOL[(i % 5) as usize];
            format!(r#"{{"f":{f},"h":{h},"s":{s},"n":{i}}}"#)
        };
        docs.push((id, src));
    }
    bulk(n, index, &docs).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_after_pages_float_family_ties_without_skips_or_repeats() {
    let n = node().await;
    seed_ties(&n, "ties").await;
    for field in ["f", "h", "s"] {
        for order in ["asc", "desc"] {
            let sort = format!(r#"[{{"{field}":"{order}"}},{{"n":"asc"}}]"#);
            let (st, full, full_raw) = n
                .call_raw(
                    "POST",
                    "/ties/_search",
                    &format!(r#"{{"size":100,"sort":{sort}}}"#),
                )
                .await;
            assert_eq!(st, StatusCode::OK, "{full_raw}");
            let expected = hit_ids(&full);
            assert_eq!(expected.len(), 60);

            let mut paged = Vec::new();
            let mut after: Option<String> = None;
            for _ in 0..40 {
                let body = match &after {
                    None => format!(r#"{{"size":7,"sort":{sort}}}"#),
                    Some(a) => format!(r#"{{"size":7,"sort":{sort},"search_after":{a}}}"#),
                };
                let (st, page, raw) = n.call_raw("POST", "/ties/_search", &body).await;
                assert_eq!(st, StatusCode::OK, "{raw}");
                let ids = hit_ids(&page);
                if ids.is_empty() {
                    break;
                }
                paged.extend(ids);
                after = sort_arrays(&raw).pop();
            }
            assert_eq!(paged, expected, "field {field} order {order}");
        }
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scroll_over_float_sort_visits_every_document_once() {
    let n = node().await;
    seed_ties(&n, "scr").await;
    for field in ["f", "h", "s"] {
        let sort = format!(r#"[{{"{field}":"asc"}},{{"n":"asc"}}]"#);
        let (_, full, _) = n
            .call_raw(
                "POST",
                "/scr/_search",
                &format!(r#"{{"size":100,"sort":{sort}}}"#),
            )
            .await;
        let expected = hit_ids(&full);
        let (st, first, raw) = n
            .call_raw(
                "POST",
                "/scr/_search?scroll=12h",
                &format!(r#"{{"size":7,"sort":{sort}}}"#),
            )
            .await;
        assert_eq!(st, StatusCode::OK, "{raw}");
        let mut got = hit_ids(&first);
        let scroll_id = first["_scroll_id"].as_str().expect("scroll id").to_owned();
        for _ in 0..40 {
            let (st, page, raw) = n
                .call_raw(
                    "POST",
                    "/_search/scroll",
                    &json!({"scroll":"12h","scroll_id":scroll_id}).to_string(),
                )
                .await;
            assert_eq!(st, StatusCode::OK, "{raw}");
            let ids = hit_ids(&page);
            if ids.is_empty() {
                break;
            }
            got.extend(ids);
        }
        assert_eq!(got, expected, "scroll over {field}");
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn null_value_float_family_sorts_and_pages_at_field_precision() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"f":{"type":"float","null_value":"0.1"},"h":{"type":"half_float","null_value":"1.1"},"s":{"type":"scaled_float","scaling_factor":100,"null_value":"19.99"},"n":{"type":"long"}}}}"#;
    let (st, r) = n.call("PUT", "/nulls", mapping).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let docs: Vec<(String, String)> = (0..20_u32)
        .map(|i| {
            let src = if i % 2 == 0 {
                format!(r#"{{"f":null,"h":null,"s":null,"n":{i}}}"#)
            } else {
                format!(r#"{{"f":0.1,"h":1.1,"s":19.99,"n":{i}}}"#)
            };
            (format!("{i:03}"), src)
        })
        .collect();
    bulk(&n, "nulls", &docs).await;
    // Value verified against OpenSearch 3.10.1: null-valued docs sort at the field precision.
    let (st, _v, raw) = n
        .call_raw(
            "POST",
            "/nulls/_search",
            r#"{"size":1,"sort":[{"f":"asc"},{"h":"asc"},{"s":"asc"},{"n":"asc"}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{raw}");
    assert_eq!(
        sort_arrays(&raw),
        [r#"[0.1,1.0996094,19.990000000000002,0]"#]
    );
    for field in ["f", "h", "s"] {
        for order in ["asc", "desc"] {
            let sort = format!(r#"[{{"{field}":"{order}"}},{{"n":"asc"}}]"#);
            let (_, full, _) = n
                .call_raw(
                    "POST",
                    "/nulls/_search",
                    &format!(r#"{{"size":100,"sort":{sort}}}"#),
                )
                .await;
            let expected = hit_ids(&full);
            assert_eq!(expected.len(), 20);
            let mut paged = Vec::new();
            let mut after: Option<String> = None;
            for _ in 0..30 {
                let body = match &after {
                    None => format!(r#"{{"size":3,"sort":{sort}}}"#),
                    Some(a) => format!(r#"{{"size":3,"sort":{sort},"search_after":{a}}}"#),
                };
                let (st, page, raw) = n.call_raw("POST", "/nulls/_search", &body).await;
                assert_eq!(st, StatusCode::OK, "{raw}");
                let ids = hit_ids(&page);
                if ids.is_empty() {
                    break;
                }
                paged.extend(ids);
                after = sort_arrays(&raw).pop();
            }
            assert_eq!(paged, expected, "field {field} order {order}");
        }
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_after_with_id_tiebreak_excludes_the_cursor_document() {
    let n = node().await;
    create(&n, "idsort").await;
    // Two refreshes so the documents live in more than one segment.
    bulk(
        &n,
        "idsort",
        &[
            ("a".to_owned(), r#"{"n":1}"#.to_owned()),
            ("b".to_owned(), r#"{"n":2}"#.to_owned()),
            ("c".to_owned(), r#"{"n":2}"#.to_owned()),
        ],
    )
    .await;
    bulk(
        &n,
        "idsort",
        &[
            ("d".to_owned(), r#"{"n":3}"#.to_owned()),
            ("e".to_owned(), r#"{"n":2}"#.to_owned()),
        ],
    )
    .await;
    let (st, page, raw) = n
        .call_raw(
            "POST",
            "/idsort/_search",
            r#"{"size":2,"sort":[{"n":"asc"},{"_id":"asc"}],"search_after":[2,"b"]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{raw}");
    assert_eq!(hit_ids(&page), ["c", "e"]);
    let (st, page, raw) = n
        .call_raw(
            "POST",
            "/idsort/_search",
            r#"{"size":2,"sort":[{"n":"asc"},{"_id":"desc"}],"search_after":[2,"c"]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{raw}");
    assert_eq!(hit_ids(&page), ["b", "d"]);
    n.shutdown().await;
}

/// Pages through `index` with the shown sort values as cursor and returns the ids in order.
async fn page_ids(n: &Node, index: &str, sort: &str, size: usize) -> Vec<String> {
    let mut paged = Vec::new();
    let mut after: Option<String> = None;
    for _ in 0..200 {
        let cursor = after
            .as_ref()
            .map_or_else(String::new, |a| format!(r#","search_after":{a}"#));
        let body = format!(r#"{{"size":{size},"sort":{sort}{cursor}}}"#);
        let (st, page, raw) = n
            .call_raw("POST", &format!("/{index}/_search"), &body)
            .await;
        assert_eq!(st, StatusCode::OK, "{raw}");
        let ids = hit_ids(&page);
        if ids.is_empty() {
            return paged;
        }
        paged.extend(ids);
        after = sort_arrays(&raw).pop();
    }
    panic!("the pages of {sort} do not end");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn numeric_type_is_applied_before_values_are_compared() {
    let n = node().await;
    create(&n, "cast").await;
    let mut docs: Vec<(String, String)> = [(1.9, 1), (1.2, 2), (1.5, 3), (0.9, 4), (2.1, 5)]
        .iter()
        .map(|(v, k)| {
            (
                k.to_string(),
                format!(r#"{{"f":{v},"h":{v},"d":{v},"s":{v},"n":{k}}}"#),
            )
        })
        .collect();
    // A document without the fields sorts last and shows the sentinel of a long.
    docs.push(("6".to_owned(), r#"{"n":6}"#.to_owned()));
    bulk(&n, "cast", &docs).await;
    for field in ["f", "h", "d", "s"] {
        // 1.9, 1.2 and 1.5 are all 1, so `n` decides.
        let sort =
            format!(r#"[{{"{field}":{{"numeric_type":"long","order":"asc"}}}},{{"n":"desc"}}]"#);
        let (st, v, raw) = n
            .call_raw("POST", "/cast/_search", &format!(r#"{{"sort":{sort}}}"#))
            .await;
        assert_eq!(st, StatusCode::OK, "{raw}");
        assert_eq!(hit_ids(&v), ["4", "3", "2", "1", "5", "6"], "{field}");
        assert_eq!(
            sort_arrays(&raw),
            [
                "[0,4]",
                "[1,3]",
                "[1,2]",
                "[1,1]",
                "[2,5]",
                "[9223372036854775807,6]"
            ],
            "{field}"
        );
        for size in [1, 2, 4] {
            let paged = page_ids(&n, "cast", &sort, size).await;
            assert_eq!(paged, ["4", "3", "2", "1", "5", "6"], "{field} size {size}");
        }
        // As the only clause, equal values keep the order of the documents.
        for missing in ["1", "1.7"] {
            let body = format!(
                r#"{{"sort":[{{"{field}":{{"numeric_type":"long","order":"asc","missing":{missing}}}}}]}}"#
            );
            let (st, v) = n.call("POST", "/cast/_search", &body).await;
            assert_eq!(st, StatusCode::OK, "{v}");
            assert_eq!(
                hit_ids(&v),
                ["4", "1", "2", "3", "6", "5"],
                "{field} missing {missing}: {v}"
            );
        }
        let body = format!(
            r#"{{"size":3,"sort":[{{"{field}":{{"numeric_type":"long","order":"asc"}}}}]}}"#
        );
        let (st, v) = n.call("POST", "/cast/_search", &body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(hit_ids(&v), ["4", "1", "2"], "{field}: {v}");
    }
    // Every value of a document is cast, then the mode is applied: 1 + 1 + 1.
    bulk(
        &n,
        "cast",
        &[("7".to_owned(), r#"{"d":[1.9,1.9,1.9],"n":7}"#.to_owned())],
    )
    .await;
    let body = r#"{"query":{"term":{"n":7}},"sort":[{"d":{"numeric_type":"long","mode":"sum"}}]}"#;
    let (st, v, raw) = n.call_raw("POST", "/cast/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(sort_arrays(&raw), ["[3]"]);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn numeric_type_of_dates_pages_over_many_windows_and_indices() {
    let n = node().await;
    for (index, kind) in [("ms", "date"), ("ns", "date_nanos")] {
        let mapping = format!(
            r#"{{"mappings":{{"properties":{{"t":{{"type":"{kind}"}},"n":{{"type":"long"}}}}}}}}"#
        );
        let (st, r) = n.call("PUT", &format!("/{index}"), &mapping).await;
        assert_eq!(st, StatusCode::OK, "{r}");
    }
    // More than one window of 1024 documents, with the best values of both orders in the middle.
    const DOCS: i64 = 3000;
    let time = |k: i64| 1_600_000_000_000 + ((k * 7919) % DOCS) / 2;
    for (index, rest) in [("ms", 0), ("ns", 1)] {
        let docs: Vec<(String, String)> = (0..DOCS)
            .filter(|k| k % 2 == rest)
            .map(|k| (k.to_string(), format!(r#"{{"t":{},"n":{k}}}"#, time(k))))
            .collect();
        bulk(&n, index, &docs).await;
    }
    for (numeric_type, scale) in [("date_nanos", 1_000_000), ("date", 1)] {
        for (order, indices) in [("asc", "ms,ns"), ("desc", "ms,ns"), ("desc", "ms")] {
            let mut expected: Vec<i64> = (0..DOCS)
                .filter(|k| indices != "ms" || k % 2 == 0)
                .collect();
            expected.sort_by_key(|&k| (if order == "asc" { time(k) } else { -time(k) }, k));
            let expected: Vec<String> = expected.iter().map(ToString::to_string).collect();
            let sort = format!(
                r#"[{{"t":{{"numeric_type":"{numeric_type}","order":"{order}"}}}},{{"n":"asc"}}]"#
            );
            let (st, v) = n
                .call(
                    "POST",
                    &format!("/{indices}/_search"),
                    &format!(r#"{{"size":10,"sort":{sort}}}"#),
                )
                .await;
            assert_eq!(st, StatusCode::OK, "{v}");
            assert_eq!(hit_ids(&v), expected[..10], "{numeric_type} {order}");
            let first: i64 = expected[0].parse().expect("number");
            assert_eq!(
                v["hits"]["hits"][0]["sort"][0],
                json!(time(first) * scale),
                "{numeric_type} {order}"
            );
            let paged = page_ids(&n, indices, &sort, 700).await;
            assert_eq!(paged, expected, "{numeric_type} {order} {indices}");
        }
    }
    // A date as text is read in the unit that the clause compares.
    let body = r#"{"size":1,"sort":[{"t":{"numeric_type":"date_nanos"}},{"n":"asc"}],"search_after":["2020-09-13T12:26:40.001Z",-1]}"#;
    let (st, v) = n.call("POST", "/ms/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(
        v["hits"]["hits"][0]["sort"][0],
        json!(1_600_000_000_001_000_000_i64),
        "{v}"
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn numeric_type_compares_scaled_floats_of_several_indices() {
    let n = node().await;
    for (index, factor) in [("s10", 10), ("s1000", 1000)] {
        let mapping = format!(
            r#"{{"mappings":{{"properties":{{"s":{{"type":"scaled_float","scaling_factor":{factor}}},"n":{{"type":"long"}}}}}}}}"#
        );
        let (st, r) = n.call("PUT", &format!("/{index}"), &mapping).await;
        assert_eq!(st, StatusCode::OK, "{r}");
    }
    let doc = |k: i64, v: f64| (k.to_string(), format!(r#"{{"s":{v},"n":{k}}}"#));
    bulk(&n, "s10", &[doc(1, 1.9), doc(2, 3.1), doc(3, 2.5)]).await;
    bulk(&n, "s1000", &[doc(4, 1.2), doc(5, 2.9), doc(6, 3.7)]).await;
    let sort = r#"[{"s":{"numeric_type":"long","order":"desc"}},{"n":"asc"}]"#;
    let (st, v, raw) = n
        .call_raw(
            "POST",
            "/s10,s1000/_search",
            &format!(r#"{{"sort":{sort}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{raw}");
    assert_eq!(hit_ids(&v), ["2", "6", "3", "5", "1", "4"], "{raw}");
    assert_eq!(
        sort_arrays(&raw),
        ["[3,2]", "[3,6]", "[2,3]", "[2,5]", "[1,1]", "[1,4]"]
    );
    let paged = page_ids(&n, "s10,s1000", sort, 2).await;
    assert_eq!(paged, ["2", "6", "3", "5", "1", "4"]);
    n.shutdown().await;
}
