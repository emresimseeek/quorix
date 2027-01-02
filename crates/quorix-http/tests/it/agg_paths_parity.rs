//! Differential parity tests for request cache eligibility, multi-index `scaled_float` / `ip`
//! aggregation rewriting, and cross-cluster / remote sort merging.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::cmp::Ordering;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::remote_clusters::merge::{SortKey, compare_sort};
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

struct Reply {
    status: StatusCode,
    body: Bytes,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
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
    async fn send(&self, method: &str, path: &str, body: &str) -> Reply {
        let req = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(CONTENT_TYPE, "application/json")
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        Reply { status, body }
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.shutdown_and_wait().await;
        }
    }
}

#[tokio::test]
async fn request_cache_skips_dynamic_now_and_script_queries() {
    let n = node().await;
    let create = n
        .send(
            "PUT",
            "/rc-dyn",
            &json!({"mappings": {"properties": {"ts": {"type": "date"}, "k": {"type": "keyword"}}}})
                .to_string(),
        )
        .await;
    assert_eq!(
        create.status,
        200,
        "{}",
        String::from_utf8_lossy(&create.body)
    );

    // Index a document 2 seconds in the future so `ts <= now` flips from 0 -> 1 as time advances.
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_millis() as i64;
    let future_ts = now_ms + 1_500;
    let idx = n
        .send(
            "POST",
            "/rc-dyn/_doc/1?refresh=true",
            &json!({"ts": future_ts, "k": "a"}).to_string(),
        )
        .await;
    assert!(idx.status.is_success());

    // 1. query_string with unquoted [now-10m TO now]
    let qs_body = json!({
        "size": 0,
        "query": {"query_string": {"query": "ts:[now-10m TO now]"}}
    })
    .to_string();
    let r1 = n.send("POST", "/rc-dyn/_search", &qs_body).await.json();
    assert_eq!(r1["hits"]["total"]["value"], 0);

    // 2. URI ?q= with relative now
    let uri_path = "/rc-dyn/_search?size=0&q=ts:[now-10m+TO+now]";
    let u1 = n.send("GET", uri_path, "").await.json();
    assert_eq!(u1["hits"]["total"]["value"], 0);

    // 3. simple_query_string with unquoted now
    let sqs_body = json!({
        "size": 0,
        "query": {"simple_query_string": {"query": "now"}}
    })
    .to_string();
    let _ = n.send("POST", "/rc-dyn/_search", &sqs_body).await;

    // 4. Painless script query reading current time
    let script_body = json!({
        "size": 0,
        "query": {
            "script": {
                "script": {
                    "source": "doc['ts'].value.toInstant().toEpochMilli() <= System.currentTimeMillis()"
                }
            }
        }
    })
    .to_string();
    let s1 = n.send("POST", "/rc-dyn/_search", &script_body).await.json();
    assert_eq!(s1["hits"]["total"]["value"], 0);

    // Also check a JSON range query with relative `now`, which flips from 0 -> 1 after sleep.
    let range_body = json!({
        "size": 0,
        "query": {"range": {"ts": {"gte": "now-10m", "lte": "now"}}}
    })
    .to_string();
    let d1 = n.send("POST", "/rc-dyn/_search", &range_body).await.json();
    assert_eq!(d1["hits"]["total"]["value"], 0);

    tokio::time::sleep(Duration::from_millis(1_800)).await;

    let r2 = n.send("POST", "/rc-dyn/_search", &qs_body).await.json();
    let r2_uncached = n
        .send("POST", "/rc-dyn/_search?request_cache=false", &qs_body)
        .await
        .json();
    let d2 = n.send("POST", "/rc-dyn/_search", &range_body).await.json();
    let stats_after_dyn = n
        .send("GET", "/rc-dyn/_stats/request_cache", "")
        .await
        .json();
    let dyn_rc = &stats_after_dyn["_all"]["primaries"]["request_cache"];
    assert_eq!(
        dyn_rc["hit_count"], 0,
        "dynamic queries must never hit request cache: {stats_after_dyn}"
    );
    assert_eq!(
        dyn_rc["miss_count"], 0,
        "dynamic queries must never enter request cache: {stats_after_dyn}"
    );

    assert_eq!(
        d2["hits"]["total"]["value"], 1,
        "range with relative now must not serve stale cached count: {d2}"
    );
    assert_eq!(
        r2["hits"]["total"]["value"], r2_uncached["hits"]["total"]["value"],
        "query_string now must match uncached: {r2} vs {r2_uncached}"
    );

    let u2 = n.send("GET", uri_path, "").await.json();
    let u2_uncached = n
        .send("GET", &format!("{uri_path}&request_cache=false"), "")
        .await
        .json();
    assert_eq!(
        u2["hits"]["total"]["value"], u2_uncached["hits"]["total"]["value"],
        "URI ?q= now must match uncached: {u2} vs {u2_uncached}"
    );

    let s2 = n.send("POST", "/rc-dyn/_search", &script_body).await.json();
    let s2_uncached = n
        .send("POST", "/rc-dyn/_search?request_cache=false", &script_body)
        .await
        .json();
    assert_eq!(
        s2["hits"]["total"]["value"], s2_uncached["hits"]["total"]["value"],
        "script query reading clock must not serve stale cached count: {s2} vs {s2_uncached}"
    );
    assert_eq!(s2["hits"]["total"]["value"], 1, "{s2}");

    // Confirm a static size:0 query is still cacheable (miss then hit).
    let static_body = json!({"size": 0, "query": {"term": {"k": "a"}}}).to_string();
    let c1 = n.send("POST", "/rc-dyn/_search", &static_body).await.json();
    let c2 = n.send("POST", "/rc-dyn/_search", &static_body).await.json();
    assert_eq!(c1["hits"]["total"]["value"], 1);
    assert_eq!(c1["hits"]["total"], c2["hits"]["total"]);
    let stats_after_static = n
        .send("GET", "/rc-dyn/_stats/request_cache", "")
        .await
        .json();
    let static_rc = &stats_after_static["_all"]["primaries"]["request_cache"];
    assert_eq!(static_rc["miss_count"], 1, "{stats_after_static}");
    assert_eq!(static_rc["hit_count"], 1, "{stats_after_static}");

    n.shutdown().await;
}

#[tokio::test]
async fn multi_index_filter_agg_scaled_float_and_ip_missing_validation() {
    let n = node().await;
    // idx_a has no `price` or `client_ip`; idx_b maps `price` as scaled_float(100) and `client_ip` as ip.
    let a = n
        .send(
            "PUT",
            "/mi-a",
            &json!({"mappings": {"properties": {"tag": {"type": "keyword"}}}}).to_string(),
        )
        .await;
    let b = n
        .send(
            "PUT",
            "/mi-b",
            &json!({"mappings": {"properties": {
                "tag": {"type": "keyword"},
                "price": {"type": "scaled_float", "scaling_factor": 100.0},
                "client_ip": {"type": "ip"}
            }}})
            .to_string(),
        )
        .await;
    // idx_c maps `price` as scaled_float(10) to test conflicting scaling_factors across indices.
    let c = n
        .send(
            "PUT",
            "/mi-c",
            &json!({"mappings": {"properties": {
                "tag": {"type": "keyword"},
                "price": {"type": "scaled_float", "scaling_factor": 10.0}
            }}})
            .to_string(),
        )
        .await;
    assert_eq!(a.status, 200);
    assert_eq!(b.status, 200);
    assert_eq!(c.status, 200);

    // Same docs in a single combined index vs spread across mi-a, mi-b, mi-c.
    assert!(
        n.send(
            "POST",
            "/mi-a/_doc/1?refresh=true",
            &json!({"tag": "x"}).to_string()
        )
        .await
        .status
        .is_success()
    );
    assert!(
        n.send(
            "POST",
            "/mi-b/_doc/1?refresh=true",
            &json!({"tag": "x", "price": 12.5, "client_ip": "10.0.0.1"}).to_string()
        )
        .await
        .status
        .is_success()
    );
    assert!(
        n.send(
            "POST",
            "/mi-b/_doc/2?refresh=true",
            &json!({"tag": "x", "price": 2.0, "client_ip": "10.0.0.2"}).to_string()
        )
        .await
        .status
        .is_success()
    );
    assert!(
        n.send(
            "POST",
            "/mi-c/_doc/1?refresh=true",
            &json!({"tag": "x", "price": 15.0}).to_string()
        )
        .await
        .status
        .is_success()
    );

    let filter_agg = json!({
        "size": 0,
        "aggs": {
            "expensive": {
                "filter": {"range": {"price": {"gte": 10.0}}}
            },
            "buckets": {
                "filters": {
                    "filters": {
                        "high": {"range": {"price": {"gte": 10.0}}},
                        "low": {"range": {"price": {"lt": 10.0}}}
                    }
                }
            }
        }
    })
    .to_string();

    // When mi-a (no `price`) comes before mi-b (scaled_float 100), mi-b doc 1 (12.5) must match >= 10.0.
    let res_ab = n.send("POST", "/mi-a,mi-b/_search", &filter_agg).await;
    assert_eq!(
        res_ab.status,
        200,
        "{}",
        String::from_utf8_lossy(&res_ab.body)
    );
    let jab = res_ab.json();
    assert_eq!(jab["aggregations"]["expensive"]["doc_count"], 1, "{jab}");
    assert_eq!(
        jab["aggregations"]["buckets"]["buckets"]["high"]["doc_count"], 1,
        "{jab}"
    );
    assert_eq!(
        jab["aggregations"]["buckets"]["buckets"]["low"]["doc_count"], 1,
        "{jab}"
    );

    // When mi-c (scaled_float 10) and mi-b (scaled_float 100) are queried together, both docs >= 10.0 match.
    let res_cb = n.send("POST", "/mi-c,mi-b/_search", &filter_agg).await;
    assert_eq!(
        res_cb.status,
        200,
        "{}",
        String::from_utf8_lossy(&res_cb.body)
    );
    let jcb = res_cb.json();
    assert_eq!(jcb["aggregations"]["expensive"]["doc_count"], 2, "{jcb}");
    assert_eq!(
        jcb["aggregations"]["buckets"]["buckets"]["high"]["doc_count"], 2,
        "{jcb}"
    );
    assert_eq!(
        jcb["aggregations"]["buckets"]["buckets"]["low"]["doc_count"], 1,
        "{jcb}"
    );

    // Invalid IP literal in terms.missing must be rejected even when mi-a (first index) does not map `client_ip`.
    let bad_ip = json!({
        "size": 0,
        "aggs": {
            "ips": {"terms": {"field": "client_ip", "missing": "not-an-ip"}}
        }
    })
    .to_string();
    let res_ip = n.send("POST", "/mi-a,mi-b/_search", &bad_ip).await;
    let jip = res_ip.json();
    assert_eq!(
        jip["_shards"]["failed"], 1,
        "invalid ip missing must fail on non-first index mi-b: {jip}"
    );
    assert_eq!(jip["_shards"]["failures"][0]["index"], "mi-b", "{jip}");
    assert_eq!(
        jip["_shards"]["failures"][0]["reason"]["reason"],
        "'not-an-ip' is not an IP string literal.",
        "{jip}"
    );

    n.shutdown().await;
}

#[test]
fn remote_compare_sort_orders_infinity_large_ints_and_ips() {
    let asc_last = [SortKey {
        descending: false,
        missing_first: false,
    }];
    let desc_last = [SortKey {
        descending: true,
        missing_first: false,
    }];
    let asc_first = [SortKey {
        descending: false,
        missing_first: true,
    }];

    // Default desc with missing "_last": missing float sentinel is "-Infinity"; real number must come FIRST.
    assert_eq!(
        compare_sort(&desc_last, &[json!(1.0)], &[json!("-Infinity")]),
        Ordering::Less
    );
    assert_eq!(
        compare_sort(&desc_last, &[json!(-999.0)], &[json!("-Infinity")]),
        Ordering::Less
    );

    // Asc with missing "_first": "-Infinity" must come FIRST before real numbers.
    assert_eq!(
        compare_sort(&asc_first, &[json!("-Infinity")], &[json!(-100.0)]),
        Ordering::Less
    );

    // Asc with missing "_last": "Infinity" must come LAST after real numbers.
    assert_eq!(
        compare_sort(&asc_last, &[json!(1e30)], &[json!("Infinity")]),
        Ordering::Less
    );

    // Seeded sweep over merged pages vs single sort across numbers, ±Infinity, and IPs.
    let mut vals = vec![
        json!("-Infinity"),
        json!(-1e12),
        json!(-1.5),
        json!(0),
        json!(42),
        json!(9_007_199_254_740_993_u64),
        json!(9_007_199_254_740_994_u64),
        json!(u64::MAX),
        json!("Infinity"),
    ];
    let mut sorted = vals.clone();
    sorted
        .sort_by(|a, b| compare_sort(&asc_last, std::slice::from_ref(a), std::slice::from_ref(b)));
    assert_eq!(sorted, vals);

    vals.reverse();
    let mut sorted_desc = vals.clone();
    sorted_desc
        .sort_by(|a, b| compare_sort(&desc_last, std::slice::from_ref(a), std::slice::from_ref(b)));
    assert_eq!(sorted_desc, vals);

    // IP ordering must follow numeric network order, not lexicographical string order.
    let mut ips = vec![
        json!("10.0.0.2"),
        json!("10.0.0.10"),
        json!("2.0.0.1"),
        json!("192.168.1.1"),
    ];
    ips.sort_by(|a, b| compare_sort(&asc_last, std::slice::from_ref(a), std::slice::from_ref(b)));
    assert_eq!(
        ips,
        vec![
            json!("2.0.0.1"),
            json!("10.0.0.2"),
            json!("10.0.0.10"),
            json!("192.168.1.1"),
        ]
    );
}
