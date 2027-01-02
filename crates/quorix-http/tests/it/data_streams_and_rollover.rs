//! End-to-end HTTP tests for `_data_stream`, auto-create from composable template,
//! append-only `op_type: create`, mandatory `@timestamp`, atomic `_rollover` (data stream &
//! write alias + `dry_run`), cross-backing-index `_search`, and concurrent `_bulk` + `_rollover`
//! `StaleWriteIndex` retry stress test.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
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

impl Node {
    async fn start_with_engine(engine: Arc<SingleNodeEngine>) -> Self {
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
        let handle = server.start(handler);
        Self {
            addr,
            handle: Some(handle),
        }
    }

    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        Self::start_with_engine(engine).await
    }

    async fn send(&self, method: Method, uri: &str, body: &str, content_type: &str) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut req = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", self.addr.to_string())
            .header(
                CONTENT_TYPE,
                HeaderValue::from_str(content_type).expect("ct"),
            )
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("build req");
        if body.is_empty() {
            req.headers_mut().remove(CONTENT_TYPE);
        }
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        Reply { status, body }
    }

    async fn json_req(&self, method: Method, uri: &str, body: &str) -> Reply {
        self.send(method, uri, body, "application/json").await
    }

    async fn ndjson_req(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::POST, uri, body, "application/x-ndjson")
            .await
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

async fn install_ds_template(node: &Node, pattern: &str, name: &str) {
    let body = json!({
        "index_patterns": [pattern],
        "priority": 200,
        "data_stream": {},
        "template": {
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "@timestamp": { "type": "date" },
                    "message": { "type": "text" },
                    "service": { "type": "keyword" }
                }
            }
        }
    })
    .to_string();
    let r = node
        .json_req(Method::PUT, &format!("/_index_template/{name}"), &body)
        .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.json());
}

#[tokio::test]
async fn data_stream_lifecycle_append_only_timestamp_and_rollover() {
    let node = Node::start().await;

    // Creating a data stream without matching template must return 400.
    let no_tpl = node
        .json_req(Method::PUT, "/_data_stream/logs-missing", "")
        .await;
    assert_eq!(no_tpl.status, StatusCode::BAD_REQUEST);
    assert_eq!(no_tpl.json()["error"]["type"], "illegal_argument_exception");

    install_ds_template(&node, "logs-*", "logs-ds-tpl").await;

    // Explicit PUT /_data_stream/{name}.
    let created = node
        .json_req(Method::PUT, "/_data_stream/logs-app", "")
        .await;
    assert_eq!(created.status, StatusCode::OK);
    assert_eq!(created.json()["acknowledged"], true);

    // GET /_data_stream/{name}.
    let get = node
        .json_req(Method::GET, "/_data_stream/logs-app", "")
        .await;
    assert_eq!(get.status, StatusCode::OK);
    let ds = &get.json()["data_streams"][0];
    assert_eq!(ds["name"], "logs-app");
    assert_eq!(ds["generation"], 1);
    let backing_1 = ds["indices"][0]["index_name"].as_str().unwrap().to_owned();
    assert_eq!(backing_1, ".ds-logs-app-000001");

    // Reject PUT /{ds}/_doc/1 (op_type: index).
    let bad_op = node
        .json_req(
            Method::PUT,
            "/logs-app/_doc/1",
            r#"{"@timestamp":"2026-12-19T00:00:00Z","message":"bad"}"#,
        )
        .await;
    assert_eq!(bad_op.status, StatusCode::BAD_REQUEST);
    assert_eq!(bad_op.json()["error"]["type"], "illegal_argument_exception");
    assert!(
        bad_op.json()["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("op_type of create")
    );

    // Reject missing @timestamp.
    let no_ts = node
        .json_req(
            Method::POST,
            "/logs-app/_doc",
            r#"{"message":"missing timestamp"}"#,
        )
        .await;
    assert_eq!(no_ts.status, StatusCode::BAD_REQUEST);
    assert_eq!(no_ts.json()["error"]["type"], "mapper_parsing_exception");

    // Reject invalid @timestamp.
    let bad_ts = node
        .json_req(
            Method::POST,
            "/logs-app/_doc",
            r#"{"@timestamp":"not-a-date","message":"invalid timestamp"}"#,
        )
        .await;
    assert_eq!(bad_ts.status, StatusCode::BAD_REQUEST);
    assert_eq!(bad_ts.json()["error"]["type"], "mapper_parsing_exception");

    // Accept POST /{ds}/_doc (auto-ID) and PUT /{ds}/_create/{id}.
    let ok1 = node
        .json_req(
            Method::POST,
            "/logs-app/_doc?refresh=true",
            r#"{"@timestamp":"2026-12-19T00:00:01Z","message":"first"}"#,
        )
        .await;
    assert_eq!(ok1.status, StatusCode::CREATED, "{}", ok1.json());
    assert_eq!(ok1.json()["_index"], backing_1);

    // Reject DELETE /{ds}/_doc/{id}.
    let del_doc = node
        .json_req(Method::DELETE, "/logs-app/_doc/some-id", "")
        .await;
    assert_eq!(del_doc.status, StatusCode::BAD_REQUEST);

    // Reject direct DELETE /{active_backing_index}.
    let del_backing = node
        .json_req(Method::DELETE, &format!("/{backing_1}"), "")
        .await;
    assert_eq!(del_backing.status, StatusCode::BAD_REQUEST);

    // Dry-run rollover does not advance generation.
    let dry = node
        .json_req(
            Method::POST,
            "/logs-app/_rollover?dry_run=true",
            r#"{"conditions":{"max_docs":1}}"#,
        )
        .await;
    assert_eq!(dry.status, StatusCode::OK, "{}", dry.json());
    assert_eq!(dry.json()["acknowledged"], false);
    assert_eq!(dry.json()["rolled_over"], false);
    assert_eq!(dry.json()["dry_run"], true);
    assert_eq!(dry.json()["conditions"]["[max_docs: 1]"], true);

    // Real rollover with unmet condition does not roll over.
    let unmet = node
        .json_req(
            Method::POST,
            "/logs-app/_rollover",
            r#"{"conditions":{"max_docs":999}}"#,
        )
        .await;
    assert_eq!(unmet.status, StatusCode::OK);
    assert_eq!(unmet.json()["rolled_over"], false);
    assert_eq!(unmet.json()["acknowledged"], false);

    // Real rollover with met condition advances to -000002.
    let ro = node
        .json_req(
            Method::POST,
            "/logs-app/_rollover",
            r#"{"conditions":{"max_docs":1}}"#,
        )
        .await;
    assert_eq!(ro.status, StatusCode::OK, "{}", ro.json());
    assert_eq!(ro.json()["acknowledged"], true);
    assert_eq!(ro.json()["shards_acknowledged"], true);
    assert_eq!(ro.json()["rolled_over"], true);
    assert_eq!(ro.json()["old_index"], backing_1);
    let backing_2 = ro.json()["new_index"].as_str().unwrap().to_owned();
    assert!(backing_2.ends_with("-000002"));

    // Write second doc — must land in backing_2.
    let ok2 = node
        .json_req(
            Method::POST,
            "/logs-app/_doc?refresh=true",
            r#"{"@timestamp":"2026-12-19T00:00:02Z","message":"second"}"#,
        )
        .await;
    assert_eq!(ok2.status, StatusCode::CREATED);
    assert_eq!(ok2.json()["_index"], backing_2);

    // Cross-backing-index _search returns both documents.
    let search = node
        .json_req(
            Method::POST,
            "/logs-app/_search",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(search.status, StatusCode::OK, "{}", search.json());
    assert_eq!(search.json()["hits"]["total"]["value"], 2);

    // Auto-create data stream on _bulk create.
    let bulk_body = concat!(
        r#"{"create":{"_index":"logs-auto"}}"#,
        "\n",
        r#"{"@timestamp":"2026-12-19T00:00:03Z","message":"auto"}"#,
        "\n"
    );
    let bulk = node.ndjson_req("/_bulk?refresh=true", bulk_body).await;
    assert_eq!(bulk.status, StatusCode::OK);
    assert_eq!(bulk.json()["errors"], false, "{}", bulk.json());

    // Stats endpoint lists both data streams.
    let stats = node.json_req(Method::GET, "/_data_stream/_stats", "").await;
    assert_eq!(stats.status, StatusCode::OK);
    assert_eq!(stats.json()["data_stream_count"], 2);
    assert_eq!(stats.json()["backing_indices"], 3);

    // Delete data stream removes all backing indices.
    let del_ds = node
        .json_req(Method::DELETE, "/_data_stream/logs-app", "")
        .await;
    assert_eq!(del_ds.status, StatusCode::OK);
    let gone = node
        .json_req(Method::GET, "/_data_stream/logs-app", "")
        .await;
    assert_eq!(gone.status, StatusCode::NOT_FOUND);

    node.shutdown().await;
}

#[tokio::test]
async fn alias_rollover_swaps_write_index() {
    let node = Node::start().await;

    let c = node
        .json_req(
            Method::PUT,
            "/mylogs-000001",
            r#"{"aliases":{"mylogs":{"is_write_index":true}}}"#,
        )
        .await;
    assert_eq!(c.status, StatusCode::OK, "{}", c.json());

    let doc1 = node
        .json_req(
            Method::PUT,
            "/mylogs/_doc/1?refresh=true",
            r#"{"msg":"one"}"#,
        )
        .await;
    assert_eq!(doc1.status, StatusCode::CREATED);
    assert_eq!(doc1.json()["_index"], "mylogs-000001");

    let ro = node
        .json_req(
            Method::POST,
            "/mylogs/_rollover",
            r#"{"conditions":{"max_docs":1}}"#,
        )
        .await;
    assert_eq!(ro.status, StatusCode::OK, "{}", ro.json());
    assert_eq!(ro.json()["rolled_over"], true);
    assert_eq!(ro.json()["old_index"], "mylogs-000001");
    assert_eq!(ro.json()["new_index"], "mylogs-000002");

    let doc2 = node
        .json_req(
            Method::PUT,
            "/mylogs/_doc/2?refresh=true",
            r#"{"msg":"two"}"#,
        )
        .await;
    assert_eq!(doc2.status, StatusCode::CREATED);
    assert_eq!(doc2.json()["_index"], "mylogs-000002");

    let search = node
        .json_req(
            Method::POST,
            "/mylogs/_search",
            r#"{"query":{"match_all":{}}}"#,
        )
        .await;
    assert_eq!(search.status, StatusCode::OK);
    assert_eq!(search.json()["hits"]["total"]["value"], 2);

    node.shutdown().await;
}

#[tokio::test]
async fn concurrent_bulk_and_rollover_drops_zero_docs() {
    let engine = quorix_http::new_engine().expect("engine");
    let node = Node::start_with_engine(Arc::clone(&engine)).await;
    install_ds_template(&node, "stress-*", "stress-tpl").await;
    let create = node
        .json_req(Method::PUT, "/_data_stream/stress-logs", "")
        .await;
    assert_eq!(create.status, StatusCode::OK);

    let writers = 4usize;
    let batches_per_writer = 10usize;
    let docs_per_batch = 10usize;
    let total_expected = (writers * batches_per_writer * docs_per_batch) as u64;

    let mut handles = Vec::new();
    for w in 0..writers {
        let addr = node.addr;
        handles.push(tokio::spawn(async move {
            for b in 0..batches_per_writer {
                let mut ndjson = String::new();
                for d in 0..docs_per_batch {
                    let id = format!("w{w}-b{b}-d{d}");
                    ndjson.push_str(&format!(
                        "{{\"create\":{{\"_index\":\"stress-logs\",\"_id\":\"{id}\"}}}}\n{{\"@timestamp\":\"2026-12-19T00:00:00Z\",\"w\":{w},\"b\":{b},\"d\":{d}}}\n"
                    ));
                }
                let stream = TcpStream::connect(addr).await.expect("connect");
                let (mut sender, conn) =
                    hyper::client::conn::http1::handshake(TokioIo::new(stream))
                        .await
                        .expect("handshake");
                tokio::spawn(async move {
                    let _ = conn.await;
                });
                let req = Request::builder()
                    .method(Method::POST)
                    .uri("/_bulk")
                    .header("host", addr.to_string())
                    .header(CONTENT_TYPE, "application/x-ndjson")
                    .body(FullBytesBody::new(Bytes::from(ndjson)))
                    .expect("req");
                let resp = sender.send_request(req).await.expect("send");
                assert_eq!(resp.status(), StatusCode::OK);
                let bytes = read_response_bytes(resp.into_body()).await;
                let v: Value = serde_json::from_slice(&bytes).expect("json");
                assert_eq!(v["errors"], false, "bulk had errors: {v}");
            }
        }));
    }

    let roll_engine = Arc::clone(&engine);
    let roller = tokio::spawn(async move {
        for _ in 0..4 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            let e = Arc::clone(&roll_engine);
            let _ = tokio::task::spawn_blocking(move || {
                e.rollover("stress-logs", None, &Default::default(), b"", false)
            })
            .await
            .expect("join");
        }
    });

    for h in handles {
        h.await.expect("writer join");
    }
    roller.await.expect("roller join");

    // Refresh all backing indices and verify zero dropped docs across the stream.
    engine.refresh_all().expect("refresh all");
    let search = node
        .json_req(
            Method::POST,
            "/stress-logs/_search",
            r#"{"query":{"match_all":{}},"size":0}"#,
        )
        .await;
    assert_eq!(search.status, StatusCode::OK);
    assert_eq!(search.json()["hits"]["total"]["value"], total_expected);

    let ds = engine.get_data_streams(Some("stress-logs"));
    assert_eq!(ds.len(), 1);
    assert!(ds[0].generation >= 2, "expected at least one rollover");

    node.shutdown().await;
}
