//! End-to-end HTTP tests for dynamically configurable cluster/index limits:
//! `indices.query.bool.max_clause_count`, `index.mapping.total_fields.limit`, and
//! `index.refresh_interval` round-trips through `_cluster/settings` and `_settings`.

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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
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

    async fn call(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
        let reply = self.send(method, path, body).await;
        (
            reply.status,
            serde_json::from_slice(&reply.body).unwrap_or(Value::Null),
        )
    }

    async fn get(&self, path: &str) -> Reply {
        self.send("GET", path, "").await
    }

    async fn put(&self, path: &str, body: &str) -> Reply {
        self.send("PUT", path, body).await
    }

    async fn post(&self, path: &str, body: &str) -> Reply {
        self.send("POST", path, body).await
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.shutdown_and_wait().await;
        }
    }
}

fn bool_query_with_clauses(clauses: usize) -> String {
    let should: Vec<Value> = (0..clauses).map(|i| json!({"term": {"n": i}})).collect();
    json!({"query": {"bool": {"should": should}}}).to_string()
}

#[tokio::test]
async fn bool_max_clause_count_is_enforced_and_dynamically_updatable() {
    let n = node().await;
    let create = n
        .put(
            "/clauses",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK, "{}", create.text());

    // Default limit (1024) allows a 6-clause bool query.
    let query = bool_query_with_clauses(6);
    let ok = n.post("/clauses/_search", &query).await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.text());

    // Lower limit dynamically via transient cluster setting.
    let lower = n
        .put(
            "/_cluster/settings?flat_settings=true",
            r#"{"transient":{"indices.query.bool.max_clause_count":"4"}}"#,
        )
        .await;
    assert_eq!(lower.status, StatusCode::OK, "{}", lower.text());
    assert_eq!(
        lower.json()["transient"]["indices.query.bool.max_clause_count"],
        json!("4")
    );

    let rejected = n.post("/clauses/_search", &query).await;
    assert_eq!(
        rejected.status,
        StatusCode::BAD_REQUEST,
        "{}",
        rejected.text()
    );
    let rejected_json = rejected.json();
    assert_eq!(
        rejected_json["error"]["type"],
        json!("illegal_argument_exception")
    );
    let combined = rejected.text();
    assert!(
        combined.contains("too_many_clauses"),
        "expected too_many_clauses in error: {combined}"
    );
    assert!(
        combined.contains("indices.query.bool.max_clause_count"),
        "expected setting name in error: {combined}"
    );

    // _count uses the same live limit.
    let rejected_count = n.post("/clauses/_count", &query).await;
    assert_eq!(
        rejected_count.status,
        StatusCode::BAD_REQUEST,
        "{}",
        rejected_count.text()
    );

    // Raise via persistent setting after clearing the transient override.
    let raised = n
        .put(
            "/_cluster/settings?flat_settings=true",
            r#"{"persistent":{"indices.query.bool.max_clause_count":"4096"},"transient":{"indices.query.bool.max_clause_count":null}}"#,
        )
        .await;
    assert_eq!(raised.status, StatusCode::OK, "{}", raised.text());
    assert_eq!(
        raised.json()["persistent"]["indices.query.bool.max_clause_count"],
        json!("4096")
    );
    assert!(
        raised.json()["transient"]
            .get("indices.query.bool.max_clause_count")
            .is_none()
    );

    let accepted = n.post("/clauses/_search", &query).await;
    assert_eq!(accepted.status, StatusCode::OK, "{}", accepted.text());

    // Large clause count succeeds immediately once the limit is raised.
    let large_query = bool_query_with_clauses(2000);
    let accepted_large = n.post("/clauses/_search", &large_query).await;
    assert_eq!(
        accepted_large.status,
        StatusCode::OK,
        "{}",
        accepted_large.text()
    );

    // Invalid non-positive value is rejected with 400.
    let invalid = n
        .put(
            "/_cluster/settings",
            r#"{"transient":{"indices.query.bool.max_clause_count":"0"}}"#,
        )
        .await;
    assert_eq!(invalid.status, StatusCode::BAD_REQUEST);

    let settings = n
        .get("/_cluster/settings?include_defaults=true&flat_settings=true")
        .await;
    assert_eq!(settings.status, StatusCode::OK);
    let json = settings.json();
    // The defaults list only the settings that are not set.
    assert_eq!(
        json["persistent"]["indices.query.bool.max_clause_count"],
        json!("4096")
    );
    assert_eq!(
        json["defaults"]["indices.query.bool.max_clause_count"],
        json!(null)
    );

    n.shutdown().await;
}

#[tokio::test]
async fn total_fields_limit_is_enforced_and_dynamically_updatable() {
    let n = node().await;
    let create = n
        .put(
            "/limits",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"f1":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK, "{}", create.text());

    // Lower index.mapping.total_fields.limit to 3 via PUT /{index}/_settings.
    let lower = n
        .put(
            "/limits/_settings",
            r#"{"index":{"mapping":{"total_fields":{"limit":3}}}}"#,
        )
        .await;
    assert_eq!(lower.status, StatusCode::OK, "{}", lower.text());
    let settings = n.get("/limits/_settings?flat_settings=true").await;
    assert_eq!(settings.status, StatusCode::OK);
    assert_eq!(
        settings.json()["limits"]["settings"]["index.mapping.total_fields.limit"],
        json!("3")
    );

    // Dynamic field indexing exceeding the limit fails with 400 illegal_argument_exception
    // mentioning index.mapping.total_fields.limit.
    let doc = r#"{"f1":"a","f2":"b","f3":"c","f4":"d"}"#;
    let rejected = n.put("/limits/_doc/1", doc).await;
    assert_eq!(
        rejected.status,
        StatusCode::BAD_REQUEST,
        "{}",
        rejected.text()
    );
    let rejected_json = rejected.json();
    assert_eq!(
        rejected_json["error"]["type"],
        json!("illegal_argument_exception")
    );
    assert!(
        rejected.text().contains("total_fields.limit"),
        "expected total_fields.limit mention: {}",
        rejected.text()
    );

    // Explicit mapping update also enforces the live limit.
    let map_rejected = n
        .put(
            "/limits/_mapping",
            r#"{"properties":{"f2":{"type":"keyword"},"f3":{"type":"keyword"},"f4":{"type":"keyword"}}}"#,
        )
        .await;
    assert_eq!(
        map_rejected.status,
        StatusCode::BAD_REQUEST,
        "{}",
        map_rejected.text()
    );
    assert!(map_rejected.text().contains("total_fields.limit"));

    // Raise the limit dynamically and verify the same indexing succeeds immediately.
    let raise = n
        .put(
            "/limits/_settings",
            r#"{"index.mapping.total_fields.limit":5000}"#,
        )
        .await;
    assert_eq!(raise.status, StatusCode::OK, "{}", raise.text());
    let indexed = n.put("/limits/_doc/1", doc).await;
    assert_eq!(indexed.status, StatusCode::CREATED, "{}", indexed.text());

    n.shutdown().await;
}

#[tokio::test]
async fn refresh_interval_round_trips_through_settings() {
    let n = node().await;
    let create = n
        .put(
            "/refreshable",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK, "{}", create.text());

    for (input, expected) in [("60s", "60s"), ("-1", "-1"), ("1s", "1s")] {
        let body = format!(r#"{{"index":{{"refresh_interval":"{input}"}}}}"#);
        let put = n.put("/refreshable/_settings", &body).await;
        assert_eq!(put.status, StatusCode::OK, "{}", put.text());
        let get = n.get("/refreshable/_settings?flat_settings=true").await;
        assert_eq!(get.status, StatusCode::OK, "{}", get.text());
        assert_eq!(
            get.json()["refreshable"]["settings"]["index.refresh_interval"],
            json!(expected),
            "refresh_interval mismatch after PUT {input}"
        );
    }

    // Nested (non-flat) settings path exposes the same canonical value.
    let nested = n.get("/refreshable/_settings").await;
    assert_eq!(
        nested.json()["refreshable"]["settings"]["index"]["refresh_interval"],
        json!("1s")
    );

    n.shutdown().await;
}
#[tokio::test]
async fn search_max_buckets_is_enforced_and_dynamically_updatable() {
    let n = node().await;
    let create = n
        .put(
            "/buckets",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"k":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(create.status, StatusCode::OK, "{}", create.text());
    let indexed = n.put("/buckets/_doc/1?refresh=true", r#"{"k":"a"}"#).await;
    assert_eq!(indexed.status, StatusCode::CREATED, "{}", indexed.text());

    // Default search.max_buckets (65535) rejects oversized declared bucket requests with 429.
    let huge = n
        .post(
            "/buckets/_search",
            r#"{"size":0,"aggs":{"t":{"terms":{"field":"k","size":70000}}}}"#,
        )
        .await;
    assert_eq!(
        huge.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "{}",
        huge.text()
    );
    let huge_json = huge.json();
    assert_eq!(
        huge_json["error"]["type"],
        json!("search_phase_execution_exception")
    );
    assert_eq!(
        huge_json["error"]["root_cause"][0]["type"],
        json!("too_many_buckets_exception")
    );
    assert_eq!(huge_json["status"], json!(503));
    assert!(huge.text().contains("65535"), "{}", huge.text());

    // Lower search.max_buckets dynamically via cluster settings.
    let lower = n
        .put(
            "/_cluster/settings?flat_settings=true",
            r#"{"transient":{"search.max_buckets":"2"}}"#,
        )
        .await;
    assert_eq!(lower.status, StatusCode::OK, "{}", lower.text());

    let rejected = n
        .post(
            "/buckets/_search",
            r#"{"size":0,"aggs":{"t":{"terms":{"field":"k","size":3}}}}"#,
        )
        .await;
    assert_eq!(
        rejected.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "{}",
        rejected.text()
    );
    let rejected_json = rejected.json();
    assert_eq!(
        rejected_json["error"]["type"],
        json!("search_phase_execution_exception")
    );
    assert_eq!(
        rejected_json["error"]["root_cause"][0]["type"],
        json!("too_many_buckets_exception")
    );

    let accepted = n
        .post(
            "/buckets/_search",
            r#"{"size":0,"aggs":{"t":{"terms":{"field":"k","size":2}}}}"#,
        )
        .await;
    assert_eq!(accepted.status, StatusCode::OK, "{}", accepted.text());
    assert_eq!(
        accepted.json()["aggregations"]["t"]["buckets"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );

    n.shutdown().await;
}

#[tokio::test]
async fn an_index_sort_keeps_every_part_of_a_document_together() {
    let n = node().await;
    let settings = r#"{"settings":{"index":{"sort.field":["n"],"sort.order":["desc"]}},
        "mappings":{"properties":{"n":{"type":"integer"},"k":{"type":"keyword"},
        "t":{"type":"text"}}}}"#;
    let (st, v) = n.call("PUT", "/sorted", settings).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    // Three segments, each written out of the order of the sort, with terms shared by documents.
    for part in 0..3u32 {
        let mut body = String::new();
        for i in 0..40u32 {
            let value = (i * 7) % 40 * 3 + part;
            body.push_str(&format!(
                "{{\"index\":{{\"_id\":\"d{value}\"}}}}\n{{\"n\":{value},\"k\":\"k{}\",\"t\":\"common word{} text {}\"}}\n",
                value % 4,
                value % 5,
                "filler ".repeat((value % 9) as usize)
            ));
        }
        let (st, v) = n.call("POST", "/sorted/_bulk?refresh=true", &body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["errors"], false, "{v}");
    }
    let (st, v) = n.call("DELETE", "/sorted/_doc/d50?refresh=true", "").await;
    assert_eq!(st, StatusCode::OK, "{v}");
    for step in ["segments", "merged"] {
        if step == "merged" {
            let (st, v) = n
                .call("POST", "/sorted/_forcemerge?max_num_segments=1", "")
                .await;
            assert_eq!(st, StatusCode::OK, "{v}");
        }
        for (query, expected) in [
            (r#"{"match_all":{}}"#, 119),
            (r#"{"term":{"k":"k1"}}"#, 30),
            (r#"{"match_phrase":{"t":"common word3 text"}}"#, 24),
            (r#"{"range":{"n":{"gte":100}}}"#, 20),
        ] {
            let body = format!(r#"{{"size":200,"docvalue_fields":["n","k"],"query":{query}}}"#);
            let (st, v) = n.call("POST", "/sorted/_search", &body).await;
            assert_eq!(st, StatusCode::OK, "{v}");
            let hits = v["hits"]["hits"].as_array().expect("hits");
            assert_eq!(hits.len(), expected, "{step} {query}");
            for hit in hits {
                let value = hit["_source"]["n"].as_u64().expect("n");
                assert_eq!(hit["_id"], format!("d{value}"), "{step} {query}");
                assert_eq!(hit["fields"]["n"][0], value, "{step} {query}");
                assert_eq!(hit["fields"]["k"][0], hit["_source"]["k"], "{step} {query}");
            }
        }
        let (st, v) = n.call("GET", "/sorted/_doc/d33", "").await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["_source"]["n"], 33, "{step}");
    }
    let (_, v) = n
        .call(
            "POST",
            "/sorted/_search",
            r#"{"size":200,"query":{"match_all":{}}}"#,
        )
        .await;
    let order: Vec<u64> = v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|hit| hit["_source"]["n"].as_u64().expect("n"))
        .collect();
    assert!(order.is_sorted_by(|a, b| a > b), "{order:?}");
    n.shutdown().await;
}
