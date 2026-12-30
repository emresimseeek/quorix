//! SQL and PPL over `scaled_float`, `half_float` and `float` fields on a real
//! `QuorixHttpServer`.
//!
//! The mapping, documents and expected answers were recorded from OpenSearch 3.10.1: a plain
//! projection shows the `_source` number, aggregations and filters read the indexed values, and
//! the columns follow the `java.util.HashMap` order of the mapping.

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

async fn ppl(n: &Node, query: &str) -> Value {
    let body = serde_json::json!({ "query": query }).to_string();
    let (status, value) = n.call("POST", "/_plugins/_ppl", &body).await;
    assert_eq!(status, StatusCode::OK, "{query}: {value}");
    value
}

async fn sql(n: &Node, query: &str) -> Value {
    let body = serde_json::json!({ "query": query }).to_string();
    let (status, value) = n.call("POST", "/_plugins/_sql", &body).await;
    assert_eq!(status, StatusCode::OK, "{query}: {value}");
    value
}

fn column_names(v: &Value) -> Vec<String> {
    v["schema"]
        .as_array()
        .expect("schema")
        .iter()
        .map(|c| c["name"].as_str().expect("name").to_owned())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ppl_projection_shows_source_numbers_and_orders_columns_like_opensearch() {
    let n = node().await;
    seeded(&n).await;

    let v = ppl(&n, "source=tmp_fix_known | sort - i | fields i,k").await;
    assert_eq!(
        v["datarows"],
        serde_json::json!([[5, "d"], [4, "a"], [3, "c"], [2, "b"], [1, "a"]])
    );

    let v = ppl(
        &n,
        "source=tmp_fix_known | where sf=1.23 | fields sf,hf,f,d",
    )
    .await;
    assert_eq!(v["datarows"], serde_json::json!([[1.23, 0.1, 0.1, -0.0]]));

    let v = ppl(&n, "source=tmp_fix_known | fields - k,t").await;
    assert_eq!(column_names(&v), ["dt", "sf", "d", "f", "i", "hf"]);
    assert_eq!(
        v["datarows"][3],
        serde_json::json!(["2024-04-01 00:00:00", -0.005, 1e300, 16777216.0, 4, 1.0005])
    );

    let v = ppl(&n, "source=tmp_fix_known | dedup k | sort i | fields k,i").await;
    assert_eq!(
        v["datarows"],
        serde_json::json!([["a", 1], ["b", 2], ["c", 3], ["d", 5]])
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ppl_aggregations_read_the_indexed_values() {
    let n = node().await;
    seeded(&n).await;
    let v = ppl(
        &n,
        "source=tmp_fix_known | stats avg(sf), max(hf), min(f) by k",
    )
    .await;
    assert_eq!(
        v["datarows"],
        serde_json::json!([
            [0.615, 1.0009766, 0.1, "a"],
            [1.24, 3.140625, 3.14159, "b"],
            [10.0, 65504.0, 10000000000.0, "c"],
            [100.0, -0.0, -0.0, "d"]
        ])
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ppl_describe_follows_the_hash_map_order() {
    let n = node().await;
    seeded(&n).await;
    let v = ppl(&n, "describe tmp_fix_known").await;
    let names: Vec<&str> = v["datarows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| r[3].as_str().expect("column"))
        .collect();
    assert_eq!(names, ["dt", "sf", "d", "t", "f", "i", "k", "hf"]);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_projection_and_aggregates_match_opensearch() {
    let n = node().await;
    seeded(&n).await;

    let v = sql(&n, "select k, sf, hf, f, d from tmp_fix_known order by i").await;
    assert_eq!(
        v["datarows"],
        serde_json::json!([
            ["a", 1.23, 0.1, 0.1, -0.0],
            ["b", 1.235, 3.14159, 3.14159, 0.0],
            ["c", 10.0, 65504.0, 10000000000.0, 1.5],
            ["a", -0.005, 1.0005, 16777216.0, 1e300],
            ["d", 99.999, -0.0, -0.0, 2.5]
        ])
    );

    let v = sql(&n, "select max(hf), min(sf), avg(f) from tmp_fix_known").await;
    assert_eq!(
        v["datarows"],
        serde_json::json!([[65504.0, 0.0, 2003355443.848318]])
    );

    let v = sql(&n, "select sf, count(*) from tmp_fix_known group by sf").await;
    let rows: Vec<(f64, i64)> = v["datarows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| (r[0].as_f64().expect("key"), r[1].as_i64().expect("count")))
        .collect();
    assert_eq!(
        rows,
        vec![(0.0, 1), (1.23, 1), (1.24, 1), (10.0, 1), (100.0, 1)],
        "GROUP BY without ORDER BY lists the buckets by ascending key"
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_float_column_filled_by_copy_to_reads_its_doc_value() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"a":{"type":"half_float","copy_to":"b"},"b":{"type":"half_float"}}}}"#;
    let (st, r) = n.call("PUT", "/tmp_copy_to", mapping).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let (st, r) = n
        .call("PUT", "/tmp_copy_to/_doc/1?refresh=true", r#"{"a":1.5}"#)
        .await;
    assert!(st.is_success(), "{r}");
    let v = sql(&n, "select b from tmp_copy_to").await;
    assert_eq!(v["datarows"], serde_json::json!([[1.5]]));
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_and_ppl_preserve_keyword_array_order_and_duplicates_from_source() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"k":{"type":"keyword"}}}}"#;
    let (st, r) = n.call("PUT", "/mv_src", mapping).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let (st, r) = n
        .call(
            "PUT",
            "/mv_src/_doc/1?refresh=true",
            r#"{"k":["c","a","c","b"]}"#,
        )
        .await;
    assert!(st.is_success(), "{r}");

    // SQL and PPL projections return `_source` order and duplicates as in OpenSearch 3.10.1.
    let v = sql(&n, "SELECT k FROM mv_src").await;
    assert_eq!(v["datarows"], serde_json::json!([[["c", "a", "c", "b"]]]));

    let (st, ppl_fields) = n
        .call(
            "POST",
            "/_plugins/_ppl",
            r#"{"query":"source=mv_src | fields k"}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{ppl_fields}");
    assert_eq!(
        ppl_fields["datarows"],
        serde_json::json!([[["c", "a", "c", "b"]]])
    );

    // Doc values stay a sorted set: `terms` and `value_count` count each distinct value once.
    let (st, agg_res) = n
        .call(
            "POST",
            "/mv_src/_search",
            r#"{"size":0,"aggs":{"t":{"terms":{"field":"k"}},"vc":{"value_count":{"field":"k"}}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{agg_res}");
    assert_eq!(agg_res["aggregations"]["vc"]["value"], 3, "{agg_res}");
    let mut buckets: Vec<(String, i64)> = agg_res["aggregations"]["t"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| {
            (
                b["key"].as_str().expect("key").to_owned(),
                b["doc_count"].as_i64().expect("doc_count"),
            )
        })
        .collect();
    buckets.sort();
    assert_eq!(
        buckets,
        vec![
            ("a".to_owned(), 1),
            ("b".to_owned(), 1),
            ("c".to_owned(), 1)
        ]
    );

    n.shutdown().await;
}
