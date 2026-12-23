//! Search behaviours over a real `QuorixHttpServer`: `terms` lookups in every part of a body,
//! the keep alive limit of a point in time, `explain` with `q`, normalized `query_string` terms,
//! templates that break their own mapping limits, `error_trace` in `_msearch` and the slice of
//! `_search_shards`.
//!
//! Expected answers were recorded from OpenSearch 3.10.1.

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

async fn seeded() -> Node {
    let node = node().await;
    let (status, _) = node
        .call(
            "PUT",
            "/docs",
            r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{"k":{"type":"keyword"},"t":{"type":"text"}}}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    for (id, body) in [
        ("1", r#"{"k":"a","t":"foo bar"}"#),
        ("2", r#"{"k":"b","t":"foo"}"#),
    ] {
        let (status, _) = node
            .call("PUT", &format!("/docs/_doc/{id}?refresh=true"), body)
            .await;
        assert!(status.is_success());
    }
    node
}

#[tokio::test]
async fn terms_lookups_resolve_inside_aggregations_and_rescore() {
    let node = seeded().await;
    let lookup = r#"{"terms":{"k":{"index":"docs","id":"1","path":"k"}}}"#;
    let body = format!(r#"{{"size":0,"aggs":{{"f":{{"filter":{lookup}}}}}}}"#);
    let (status, value) = node.call("POST", "/docs/_search", &body).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["aggregations"]["f"]["doc_count"], 1);
    let body = format!(
        r#"{{"query":{{"match_all":{{}}}},"rescore":{{"query":{{"rescore_query":{lookup}}}}}}}"#
    );
    let (status, value) = node.call("POST", "/docs/_search", &body).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    node.shutdown().await;
}

#[tokio::test]
async fn point_in_time_keep_alive_is_limited() {
    let node = seeded().await;
    let (status, value) = node
        .call("POST", "/docs/_search/point_in_time?keep_alive=2d", "")
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    assert_eq!(
        value["error"]["reason"],
        "Keep alive for request (2d) is too large. It must be less than (1d). This limit can be set by changing the [point_in_time.max_keep_alive] cluster level setting."
    );
    node.shutdown().await;
}

#[tokio::test]
async fn explain_with_q_runs_the_query_on_the_document() {
    let node = seeded().await;
    for (query, matched) in [
        ("q=t:foo%20t:xyz", true),
        ("q=t:foo%20t:xyz&default_operator=AND", false),
        ("q=t:BA*", true),
    ] {
        let (status, value) = node
            .call("GET", &format!("/docs/_explain/1?{query}"), "")
            .await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["matched"], matched, "{query}: {value}");
    }
    node.shutdown().await;
}

#[tokio::test]
async fn query_string_normalizes_terms_of_text_fields() {
    let node = seeded().await;
    for query in [
        r#"{"query_string":{"query":"t:BA*"}}"#,
        r#"{"query_string":{"query":"t:BAR~1"}}"#,
        r#"{"query_string":{"query":"t:/BA./"}}"#,
        r#"{"simple_query_string":{"query":"BA*","fields":["t"]}}"#,
    ] {
        let (_, value) = node
            .call("POST", "/docs/_search", &format!(r#"{{"query":{query}}}"#))
            .await;
        assert_eq!(value["hits"]["total"]["value"], 1, "{query}: {value}");
    }
    // The keyword field keeps its case, and a plain `wildcard` query is not normalized.
    for query in [
        r#"{"query_string":{"query":"k:A*"}}"#,
        r#"{"wildcard":{"t":"BA*"}}"#,
    ] {
        let (_, value) = node
            .call("POST", "/docs/_search", &format!(r#"{{"query":{query}}}"#))
            .await;
        assert_eq!(value["hits"]["total"]["value"], 0, "{query}: {value}");
    }
    node.shutdown().await;
}

#[tokio::test]
async fn a_template_that_breaks_its_own_limits_is_refused() {
    let node = node().await;
    let template = |limit: u32| {
        format!(
            r#"{{"index_patterns":["zz*"],"template":{{"settings":{{"index.mapping.total_fields.limit":{limit}}},"mappings":{{"properties":{{"a":{{"type":"keyword"}},"b":{{"type":"keyword"}}}}}}}}}}"#
        )
    };
    let (status, value) = node.call("PUT", "/_index_template/t", &template(1)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    let (status, value) = node.call("PUT", "/_index_template/t", &template(5)).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    node.shutdown().await;
}

#[tokio::test]
async fn msearch_errors_carry_a_stack_trace_on_request() {
    let node = seeded().await;
    let body = "{\"index\":\"missing_idx\"}\n{\"query\":{\"match_all\":{}}}\n";
    let (_, with) = node.call("POST", "/_msearch?error_trace=true", body).await;
    let trace = with["responses"][0]["error"]["stack_trace"]
        .as_str()
        .unwrap_or("");
    assert!(
        trace.contains("[missing_idx]") && trace.contains("IndexNotFoundException"),
        "{with}"
    );
    let cause = with["responses"][0]["error"]["root_cause"][0]["stack_trace"].as_str();
    assert!(cause.is_some(), "{with}");
    let (_, without) = node.call("POST", "/_msearch", body).await;
    assert!(without["responses"][0]["error"]["stack_trace"].is_null());
    node.shutdown().await;
}

#[tokio::test]
async fn search_shards_follow_the_slice_of_the_body() {
    let node = node().await;
    let (status, _) = node
        .call(
            "PUT",
            "/seven",
            r#"{"settings":{"number_of_shards":7,"number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    for (id, max, expected) in [
        (0, 3, vec![0, 3, 6]),
        (1, 3, vec![1, 4]),
        (2, 3, vec![2, 5]),
    ] {
        let body = format!(r#"{{"slice":{{"id":{id},"max":{max}}}}}"#);
        let (_, value) = node.call("POST", "/seven/_search_shards", &body).await;
        let shards: Vec<u64> = value["shards"]
            .as_array()
            .expect("shards")
            .iter()
            .map(|group| group[0]["shard"].as_u64().expect("shard"))
            .collect();
        assert_eq!(shards, expected, "{value}");
    }
    let (_, value) = node
        .call(
            "POST",
            "/seven/_search_shards?preference=_shards:0,2,4,6",
            r#"{"slice":{"id":0,"max":3}}"#,
        )
        .await;
    assert_eq!(value["shards"].as_array().map(Vec::len), Some(2), "{value}");
    node.shutdown().await;
}
