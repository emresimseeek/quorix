//! End-to-end HTTP checks for the hidden completion companion field: invisibility across
//! `_mapping`, `_field_caps`, `_stats`, `exists`, direct term queries, and suggest parity across
//! bulk indexing, single writes, deletes, and `_forcemerge`.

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

async fn read_body(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        if let Ok(chunk) = frame.expect("frame").into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

impl Node {
    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
    async fn start() -> Self {
        let limit = 256 * 1024 * 1024;
        let breakers = CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                parent: limit,
                request: limit,
                in_flight_requests: limit,
                fielddata: limit,
                knn: limit,
                script: limit,
            },
            0,
        );
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers)
            .await
            .expect("bind");
        let addr = server.local_addr();
        let engine = SingleNodeEngine::new().expect("engine");
        let handle = server.start(Arc::new(UnifiedHttpHandler::new(engine, info)));
        Self {
            addr,
            handle: Some(handle),
        }
    }

    async fn call(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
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
        let task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("response");
        let status = resp.status();
        let bytes = read_body(resp.into_body()).await;
        drop(sender);
        let _ = task.await;
        let value = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("invalid json ({e}): {}", String::from_utf8_lossy(&bytes)));
        (status, value)
    }
}

#[tokio::test]
async fn completion_companion_stays_hidden_and_answers_across_merge_and_deletes() {
    let node = Node::start().await;
    let (st, _) = node
        .call(
            "PUT",
            "/items",
            &json!({
                "settings": {"number_of_shards": 1, "number_of_replicas": 0},
                "mappings": {"properties": {
                    "suggest": {
                        "type": "completion",
                        "contexts": [{"name": "cat", "type": "category"}]
                    }
                }}
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Two bulk batches (> 64 terms per segment) to exercise summary levels and multi-segment lookup.
    for batch in 0..2 {
        let mut ndjson = String::new();
        for i in 0..90 {
            let id = batch * 90 + i;
            let cat = if id % 2 == 0 { "books" } else { "music" };
            let input = match id % 3 {
                0 => format!("apple {id:03}"),
                1 => format!("apricot {id:03}"),
                _ => format!("alpha {id:03}"),
            };
            ndjson.push_str(&format!("{{\"index\":{{\"_id\":\"{id}\"}}}}\n"));
            ndjson.push_str(
                &json!({
                    "suggest": {
                        "input": [input],
                        "weight": id + 1,
                        "contexts": {"cat": [cat]}
                    }
                })
                .to_string(),
            );
            ndjson.push('\n');
        }
        let (st, res) = node
            .call("POST", "/items/_bulk?refresh=true", &ndjson)
            .await;
        assert_eq!(st, StatusCode::OK, "bulk failed: {res}");
        assert_eq!(res["errors"], false, "bulk errors: {res}");
    }

    // Single write with highest weight and delete of second-highest.
    let (st, _) = node
        .call(
            "PUT",
            "/items/_doc/top?refresh=true",
            &json!({
                "suggest": {
                    "input": ["Apple Top"],
                    "weight": 500,
                    "contexts": {"cat": ["books"]}
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(st, StatusCode::CREATED);
    let (st, _) = node
        .call("DELETE", "/items/_doc/178?refresh=true", "")
        .await;
    assert_eq!(st, StatusCode::OK);

    // Invisibility checks.
    let (_, mapping) = node.call("GET", "/items/_mapping", "").await;
    assert!(!mapping.to_string().contains("_index_completion"));
    let (_, caps) = node.call("GET", "/items/_field_caps?fields=*", "").await;
    assert!(!caps.to_string().contains("_index_completion"));
    let (_, stats) = node
        .call("GET", "/items/_stats?completion_fields=*", "")
        .await;
    assert!(!stats.to_string().contains("_index_completion"));

    let (_, exists) = node
        .call(
            "POST",
            "/items/_search",
            &json!({"query": {"exists": {"field": "suggest._index_completion"}}}).to_string(),
        )
        .await;
    assert_eq!(exists["hits"]["total"]["value"], 0);
    let (_, direct) = node
        .call(
            "POST",
            "/items/_search",
            &json!({"query": {"term": {"suggest._index_completion": "apple"}}}).to_string(),
        )
        .await;
    assert_eq!(direct["hits"]["total"]["value"], 0);

    let query = json!({
        "suggest": {
            "s": {
                "prefix": "a",
                "completion": {
                    "field": "suggest",
                    "size": 5,
                    "contexts": {"cat": ["books"]}
                }
            },
            "f": {
                "prefix": "aple",
                "completion": {
                    "field": "suggest",
                    "size": 5,
                    "fuzzy": {"fuzziness": 1},
                    "contexts": {"cat": ["books"]}
                }
            }
        }
    })
    .to_string();

    let (st, before) = node.call("POST", "/items/_search", &query).await;
    assert_eq!(st, StatusCode::OK, "suggest failed: {before}");
    let opts = before["suggest"]["s"][0]["options"]
        .as_array()
        .expect("options");
    assert_eq!(opts.len(), 5);
    assert_eq!(opts[0]["text"], "Apple Top");
    assert_eq!(opts[0]["_score"], 500.0);
    assert!(
        opts.iter().all(|o| o["_id"] != "178"),
        "deleted doc leaked: {opts:?}"
    );
    assert!(
        !before["suggest"]["f"][0]["options"]
            .as_array()
            .expect("fuzzy options")
            .is_empty()
    );

    // Force-merge to 1 segment and verify answers remain identical.
    let (st, _) = node
        .call("POST", "/items/_forcemerge?max_num_segments=1", "")
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, after) = node.call("POST", "/items/_search", &query).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        before["suggest"]["s"][0]["options"],
        after["suggest"]["s"][0]["options"]
    );
    assert_eq!(
        before["suggest"]["f"][0]["options"],
        after["suggest"]["f"][0]["options"]
    );
    node.shutdown().await;
}
