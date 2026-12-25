//! End-to-end HTTP round-trip tests for mapping field types:
//! `PUT /{index}` / `PUT /{index}/_mapping` -> `PUT /{index}/_doc/{id}` ->
//! `POST /{index}/_refresh` -> `POST /{index}/_search` -> `GET /{index}/_mapping`.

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
async fn mapping_http_round_trip_and_flat_object_limit() {
    let n = node().await;

    // 1. Create index with total_fields.limit = 10 and flat_object + specialized types.
    let create_body = json!({
        "settings": {
            "index.number_of_shards": 1,
            "index.number_of_replicas": 0,
            "index.mapping.total_fields.limit": 20
        },
        "mappings": {
            "properties": {
                "service": { "type": "keyword" },
                "svc_alias": { "type": "alias", "path": "service" },
                "labels": { "type": "flat_object" },
                "bytes_u64": { "type": "unsigned_long" },
                "price": { "type": "scaled_float", "scaling_factor": 100.0 },
                "env": { "type": "constant_keyword", "value": "prod" },
                "pat": { "type": "wildcard" },
                "tokens": { "type": "token_count", "analyzer": "standard" },
                "ver": { "type": "version" },
                "blob": { "type": "binary", "doc_values": true },
                "win": { "type": "integer_range" },
                "meta_raw": { "type": "object", "enabled": false }
            }
        }
    });
    let r = n.send("PUT", "/logs", &create_body.to_string()).await;
    assert_eq!(
        r.status,
        StatusCode::OK,
        "create: {}",
        String::from_utf8_lossy(&r.body)
    );

    // 2. Index a document with 200 unique nested keys inside `flat_object`, u64::MAX, version, binary, etc.
    let mut labels = serde_json::Map::new();
    for i in 0..200 {
        let mut inner = serde_json::Map::new();
        inner.insert("key".to_owned(), json!(format!("val_{i}")));
        labels.insert(format!("nested_{i}"), Value::Object(inner));
    }
    let doc1 = json!({
        "service": "billing",
        "labels": Value::Object(labels),
        "bytes_u64": u64::MAX,
        "price": 42.50,
        "env": "prod",
        "pat": "err-timeout-504",
        "tokens": "alpha beta gamma",
        "ver": "1.9.0",
        "blob": "SGVsbG8=",
        "win": { "gte": 1, "lte": 10 },
        "meta_raw": { "ignored_x": "kept_in_source" }
    });
    let doc2 = json!({
        "service": "search",
        "labels": { "env": { "key": "canary" } },
        "bytes_u64": 42,
        "price": 10.00,
        "env": "prod",
        "pat": "ok-200",
        "tokens": "one",
        "ver": "1.10.0",
        "blob": "V29ybGQ=",
        "win": { "gte": 20, "lte": 30 },
        "meta_raw": { "ignored_y": 123 }
    });
    let doc3 = json!({
        "service": "auth",
        "labels": { "env": { "key": "staging" } },
        "bytes_u64": 7,
        "price": 5.00,
        "env": "prod",
        "pat": "ok-201",
        "tokens": "two words",
        "ver": "2.0.0-alpha",
        "blob": "AA==",
        "win": { "gte": 5, "lt": 15 },
        "meta_raw": {}
    });
    let doc4 = json!({
        "service": "edge",
        "labels": { "env": { "key": "prod" } },
        "bytes_u64": 9,
        "price": 1.00,
        "env": "prod",
        "pat": "ok-202",
        "tokens": "three words here",
        "ver": "2.0.0-beta",
        "blob": "AQ==",
        "win": { "gte": 1, "lt": 2 },
        "meta_raw": {}
    });

    for (id, doc) in [("1", doc1), ("2", doc2), ("3", doc3), ("4", doc4)] {
        let r = n
            .send("PUT", &format!("/logs/_doc/{id}"), &doc.to_string())
            .await;
        assert_eq!(
            r.status,
            StatusCode::CREATED,
            "index {id}: {}",
            String::from_utf8_lossy(&r.body)
        );
    }

    // Invalid base64 must be rejected with 400.
    let bad = n
        .send("PUT", "/logs/_doc/bad", r#"{"blob":"not!base64"}"#)
        .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);

    // Refresh
    let rf = n.send("POST", "/logs/_refresh", "").await;
    assert_eq!(rf.status, StatusCode::OK);

    // 3. Alias resolves transparently in _search.
    let s = n
        .send(
            "POST",
            "/logs/_search",
            r#"{"query":{"term":{"svc_alias":"billing"}}}"#,
        )
        .await;
    assert_eq!(
        s.status,
        StatusCode::OK,
        "alias search: {}",
        String::from_utf8_lossy(&s.body)
    );
    let sj = s.json();
    assert_eq!(sj["hits"]["total"]["value"], 1);
    assert_eq!(sj["hits"]["hits"][0]["_id"], "1");
    assert_eq!(
        sj["hits"]["hits"][0]["_source"]["meta_raw"]["ignored_x"],
        "kept_in_source"
    );

    // 4. flat_object is queryable on BOTH root `labels` AND nested dot-path `labels.nested_42.key`.
    let sf_root = n
        .send(
            "POST",
            "/logs/_search",
            r#"{"query":{"term":{"labels":"val_42"}}}"#,
        )
        .await;
    assert_eq!(sf_root.status, StatusCode::OK);
    assert_eq!(sf_root.json()["hits"]["total"]["value"], 1);

    let sf_nested = n
        .send(
            "POST",
            "/logs/_search",
            r#"{"query":{"term":{"labels.nested_42.key":"val_42"}}}"#,
        )
        .await;
    assert_eq!(sf_nested.status, StatusCode::OK);
    assert_eq!(sf_nested.json()["hits"]["total"]["value"], 1);

    // 5. unsigned_long preserves u64::MAX without precision loss.
    let su = n
        .send(
            "POST",
            "/logs/_search",
            r#"{"query":{"term":{"bytes_u64":18446744073709551615}}}"#,
        )
        .await;
    assert_eq!(su.status, StatusCode::OK);
    let suj = su.json();
    assert_eq!(suj["hits"]["total"]["value"], 1);
    assert_eq!(suj["hits"]["hits"][0]["_id"], "1");

    // 6. version sorts 1.9.0 < 1.10.0 < 2.0.0-alpha < 2.0.0-beta.
    let sv = n
        .send(
            "POST",
            "/logs/_search",
            r#"{"query":{"match_all":{}},"sort":[{"ver":{"order":"asc"}}]}"#,
        )
        .await;
    assert_eq!(
        sv.status,
        StatusCode::OK,
        "ver sort: {}",
        String::from_utf8_lossy(&sv.body)
    );
    let svj = sv.json();
    let ids: Vec<&str> = svj["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["1", "2", "3", "4"]);

    // 7. GET /logs/_mapping preserves flat_object and alias definitions without bloated dynamic fields.
    let gm = n.send("GET", "/logs/_mapping", "").await;
    assert_eq!(gm.status, StatusCode::OK);
    let gmj = gm.json();
    let props = gmj["logs"]["mappings"]["properties"]
        .as_object()
        .expect("props");
    assert_eq!(props["labels"]["type"], "flat_object");
    assert_eq!(props["svc_alias"]["type"], "alias");
    assert_eq!(props["svc_alias"]["path"], "service");
    assert!(!props.contains_key("meta_raw") || props["meta_raw"]["enabled"] == false);
    assert_eq!(props.len(), 12);

    n.shutdown().await;
}

#[tokio::test]
async fn sparse_vector_method_round_trip_and_neural_sparse_search() {
    let n = node().await;

    let created = n
        .send(
            "PUT",
            "/sv",
            r#"{"settings":{"index.sparse":true},"mappings":{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":1}}}}}}"#,
        )
        .await;
    assert_eq!(
        created.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&created.body)
    );

    let map = n.send("GET", "/sv/_mapping", "").await;
    assert_eq!(map.status, StatusCode::OK);
    assert_eq!(
        map.json()["sv"]["mappings"]["properties"]["a"],
        serde_json::json!({"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":1}}})
    );
    let settings = n.send("GET", "/sv/_settings", "").await;
    assert_eq!(settings.json()["sv"]["settings"]["index"]["sparse"], "true");
    let upd_sparse = n
        .send("PUT", "/sv/_settings", r#"{"index.sparse":false}"#)
        .await;
    assert_eq!(upd_sparse.status, StatusCode::BAD_REQUEST);

    let put_doc = n
        .send(
            "PUT",
            "/sv/_doc/1?refresh=true",
            r#"{"a":{"rust":1.8,"fast":0.9}}"#,
        )
        .await;
    assert_eq!(
        put_doc.status,
        StatusCode::CREATED,
        "{}",
        String::from_utf8_lossy(&put_doc.body)
    );

    let hits = n
        .send(
            "POST",
            "/sv/_search",
            r#"{"query":{"neural_sparse":{"a":{"query_tokens":{"rust":2.0}}}}}"#,
        )
        .await;
    assert_eq!(
        hits.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&hits.body)
    );
    let hj = hits.json();
    assert_eq!(hj["hits"]["total"]["value"], 1);
    assert_eq!(hj["hits"]["hits"][0]["_id"], "1");

    let tpl = n
        .send(
            "PUT",
            "/_index_template/sv_tpl",
            r#"{"index_patterns":["svt-*"],"template":{"mappings":{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic"}}}}}}"#,
        )
        .await;
    assert_eq!(
        tpl.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&tpl.body)
    );

    let tpl_idx = n.send("PUT", "/svt-1", "{}").await;
    assert_eq!(
        tpl_idx.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&tpl_idx.body)
    );
    let tpl_map = n.send("GET", "/svt-1/_mapping", "").await;
    assert_eq!(
        tpl_map.json()["svt-1"]["mappings"]["properties"]["a"],
        serde_json::json!({"type":"sparse_vector","method":{"name":"seismic","parameters":{}}})
    );

    let upd = n
        .send(
            "PUT",
            "/sv/_mapping",
            r#"{"properties":{"b":{"type":"sparse_vector","method":{"name":"seismic"}}}}"#,
        )
        .await;
    assert_eq!(
        upd.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&upd.body)
    );
    let upd_map = n.send("GET", "/sv/_mapping", "").await;
    assert_eq!(
        upd_map.json()["sv"]["mappings"]["properties"]["b"],
        serde_json::json!({"type":"sparse_vector","method":{"name":"seismic","parameters":{}}})
    );

    let no_method = n
        .send(
            "PUT",
            "/sv_bad",
            r#"{"mappings":{"properties":{"a":{"type":"sparse_vector"}}}}"#,
        )
        .await;
    assert_eq!(no_method.status, StatusCode::BAD_REQUEST);
    assert!(
        no_method.json()["error"]["reason"]
            .as_str()
            .unwrap_or("")
            .contains("[sparse_vector] requires [method] parameter")
    );

    n.shutdown().await;
}
