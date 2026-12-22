//! End-to-end HTTP round-trip tests for dynamic mapping rules:
//! `index.mapping.depth.limit`, `index.mapping.ignore_malformed`, `index.mapping.coerce`,
//! `dynamic_templates`, `copy_to` (preserving original `_source`), multi-fields, `ignore_above`,
//! and `null_value` via `PUT /{index}` -> `PUT /_doc` -> `POST /_refresh` -> `POST /_search` ->
//! `GET /_mapping`.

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
async fn http_dynamic_templates_copy_to_and_settings_round_trip() {
    let n = node().await;

    let create = n
        .send(
            "PUT",
            "/dyn-logs",
            &json!({
                "settings": {
                    "index.mapping.depth.limit": 3,
                    "index.mapping.ignore_malformed": true,
                    "index.mapping.coerce": false
                },
                "mappings": {
                    "date_detection": false,
                    "numeric_detection": true,
                    "dynamic_templates": [
                        {
                            "kw_template": {
                                "match_mapping_type": "string",
                                "match": "env_*",
                                "mapping": {
                                    "type": "keyword",
                                    "ignore_above": 32,
                                    "copy_to": "all_envs"
                                }
                            }
                        }
                    ],
                    "properties": {
                        "count": { "type": "long" },
                        "all_envs": { "type": "keyword" },
                        "note": { "type": "keyword", "null_value": "NONE" }
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(
        create.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&create.body)
    );

    // Malformed coerced string ignored due to index.mapping.ignore_malformed: true + coerce: false,
    // while `env_name` triggers dynamic_template + copy_to and `_source` stays original.
    let put = n
        .send(
            "PUT",
            "/dyn-logs/_doc/1",
            &json!({
                "count": "not-a-number",
                "env_name": "staging",
                "ts": "2026-12-19",
                "note": null
            })
            .to_string(),
        )
        .await;
    assert_eq!(
        put.status,
        StatusCode::CREATED,
        "{}",
        String::from_utf8_lossy(&put.body)
    );

    // Depth limit 3 enforced over HTTP (depth 4 rejected with 400).
    let deep = n
        .send(
            "PUT",
            "/dyn-logs/_doc/2",
            &json!({"a": {"b": {"c": {"d": 1}}}}).to_string(),
        )
        .await;
    assert_eq!(
        deep.status,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&deep.body)
    );

    let refresh = n.send("POST", "/dyn-logs/_refresh", "").await;
    assert_eq!(refresh.status, StatusCode::OK);

    // Search on copy_to target finds doc 1 and preserves original `_source` (no `all_envs`).
    let search = n
        .send(
            "POST",
            "/dyn-logs/_search",
            &json!({"query": {"term": {"all_envs": "staging"}}}).to_string(),
        )
        .await;
    assert_eq!(
        search.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&search.body)
    );
    let body = search.json();
    assert_eq!(body["hits"]["total"]["value"], 1);
    let src = &body["hits"]["hits"][0]["_source"];
    assert_eq!(src["env_name"], "staging");
    assert!(src.get("all_envs").is_none());

    // GET /_mapping returns dynamic_templates, date_detection, numeric_detection, copy_to.
    let mapping = n.send("GET", "/dyn-logs/_mapping", "").await;
    assert_eq!(mapping.status, StatusCode::OK);
    let m = mapping.json();
    assert_eq!(m["dyn-logs"]["mappings"]["date_detection"], false);
    assert_eq!(m["dyn-logs"]["mappings"]["numeric_detection"], true);
    assert!(m["dyn-logs"]["mappings"]["dynamic_templates"].is_array());
    assert_eq!(
        m["dyn-logs"]["mappings"]["properties"]["env_name"]["copy_to"],
        json!(["all_envs"])
    );
    // `date_detection: false` kept `ts` as text.
    assert_eq!(
        m["dyn-logs"]["mappings"]["properties"]["ts"]["type"],
        "text"
    );

    n.shutdown().await;
}

#[tokio::test]
async fn http_strict_coerce_false_rejects_string_to_long() {
    let n = node().await;

    let create = n
        .send(
            "PUT",
            "/strict-coerce",
            &json!({
                "settings": {
                    "mapping": {
                        "coerce": false,
                        "ignore_malformed": false
                    }
                },
                "mappings": {
                    "properties": {
                        "qty": { "type": "long" }
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(
        create.status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&create.body)
    );

    let bad = n
        .send(
            "PUT",
            "/strict-coerce/_doc/1",
            &json!({"qty": "42"}).to_string(),
        )
        .await;
    assert_eq!(
        bad.status,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&bad.body)
    );

    let ok = n
        .send(
            "PUT",
            "/strict-coerce/_doc/2",
            &json!({"qty": 42}).to_string(),
        )
        .await;
    assert_eq!(
        ok.status,
        StatusCode::CREATED,
        "{}",
        String::from_utf8_lossy(&ok.body)
    );

    n.shutdown().await;
}
