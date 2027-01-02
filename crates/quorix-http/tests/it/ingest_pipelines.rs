//! End-to-end integration tests:
//! - All 5 `ingest.*` op groups (9 routes): PUT/GET/DELETE `/_ingest/pipeline/{id}`,
//!   GET/POST `_simulate` (inline + stored + `?verbose=true`), GET `/_ingest/processor/grok`.
//! - All 23 core processors (`set`, `remove`, `rename`, `append`, `convert`, `lowercase`,
//!   `uppercase`, `trim`, `split`, `join`, `gsub`, `kv`, `dissect`, `grok`, `date`, `json`,
//!   `dot_expander`, `drop`, `fail`, `foreach`, `pipeline` + cycle guard, `urldecode`,
//!   `fingerprint`), plus `if`, `ignore_failure`, and `on_failure`.
//! - Live `_doc` and `_bulk` hooks honoring explicit `?pipeline=`, `_none` bypass,
//!   `index.default_pipeline`, `index.final_pipeline`, `drop`, `_index` rerouting, and
//!   `_reindex` `DocTransformFn` helper.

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
use quorix_http::ingest::{IngestDoc, PipelineExecutor, make_reindex_doc_transform};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use quorix_search::ByQuerySourceDoc;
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

struct Node {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    handle: Option<ServerHandle>,
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            handle: Some(handle),
        }
    }

    async fn send(&self, method: Method, uri: &str, body: &str) -> (StatusCode, String) {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut builder = Request::builder().method(method).uri(uri);
        if !body.is_empty() {
            let ct = if uri.contains("_bulk") {
                "application/x-ndjson"
            } else {
                "application/json"
            };
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static(ct));
        }
        let req = builder
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("req");
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        let text = String::from_utf8(bytes.to_vec()).expect("utf8 response");
        (status, text)
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test]
async fn pipeline_crud_wildcard_grok_and_validation() {
    let node = Node::start().await;
    let store = Arc::clone(node.engine.metadata_store());

    // GET built-in grok patterns.
    let (st, body) = node.send(Method::GET, "/_ingest/processor/grok", "").await;
    assert_eq!(st, StatusCode::OK);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(parsed["patterns"]["COMBINEDAPACHELOG"].is_string());
    assert!(parsed["patterns"]["IPV4"].is_string());

    // Reject unknown processor with 400.
    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/bad",
            r#"{"processors":[{"does_not_exist":{}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Put valid pipelines.
    let (st, body) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/logs-main",
            r#"{"description":"main logs","version":2,"processors":[{"set":{"field":"env","value":"prod"}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert!(body.contains("\"acknowledged\":true"));

    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/logs-aux",
            r#"{"processors":[{"lowercase":{"field":"msg"}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Verify stored in MetadataStore.
    assert_eq!(store.current_state().ingest_pipelines.len(), 2);

    // Wildcard GET.
    let (st, body) = node.send(Method::GET, "/_ingest/pipeline/logs-*", "").await;
    assert_eq!(st, StatusCode::OK);
    assert!(body.contains("\"logs-main\""));
    assert!(body.contains("\"logs-aux\""));

    // Exact missing GET returns 404.
    let (st, _) = node.send(Method::GET, "/_ingest/pipeline/nope", "").await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Delete & verify 404 afterwards.
    let (st, _) = node
        .send(Method::DELETE, "/_ingest/pipeline/logs-aux", "")
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(Method::GET, "/_ingest/pipeline/logs-aux", "")
        .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    node.shutdown().await;
}

#[tokio::test]
async fn simulate_covers_all_23_processors_verbose_and_on_failure() {
    let node = Node::start().await;

    // Register sub-pipeline invoked by `pipeline` processor.
    let (st, _) = node
        .send(
            Method::PUT,
            "/_ingest/pipeline/enrich-sub",
            r#"{"processors":[{"set":{"field":"from_sub","value":"yes"}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let sim_body = r#"{
        "pipeline": {
            "processors": [
                {"trim": {"field": "title"}},
                {"uppercase": {"field": "title", "target_field": "title_upper"}},
                {"lowercase": {"field": "title_upper", "target_field": "title_lower"}},
                {"set": {"field": "greeting", "value": "hi {{title}}", "if": "ctx.title == 'Hello World'"}},
                {"rename": {"field": "old_key", "target_field": "new_key"}},
                {"remove": {"field": "secret"}},
                {"append": {"field": "tags", "value": ["rust", "search"], "allow_duplicates": false}},
                {"convert": {"field": "count_str", "type": "integer"}},
                {"split": {"field": "csv", "separator": ","}},
                {"join": {"field": "csv", "target_field": "rejoined", "separator": "|"}},
                {"gsub": {"field": "rejoined", "pattern": "b", "replacement": "B"}},
                {"kv": {"field": "attrs", "target_field": "parsed_kv", "field_split": " ", "value_split": "="}},
                {"dissect": {"field": "line", "pattern": "%{level} %{?skip} %{detail}"}},
                {"grok": {"field": "ip_line", "patterns": ["%{IPV4:client_ip} %{INT:status:int}"]}},
                {"date": {"field": "raw_ts", "formats": ["ISO8601"]}},
                {"json": {"field": "payload_str", "target_field": "payload_obj"}},
                {"dot_expander": {"field": "a.b"}},
                {"urldecode": {"field": "encoded"}},
                {"foreach": {"field": "nums", "processor": {"convert": {"field": "_ingest._value", "type": "integer"}}}},
                {"pipeline": {"name": "enrich-sub"}},
                {"fingerprint": {"fields": ["title"], "hash_method": "SHA-256@2.16.0", "target_field": "fp"}}
            ]
        },
        "docs": [{
            "_index": "events",
            "_id": "1",
            "_source": {
                "title": "  Hello World  ",
                "old_key": "moved",
                "secret": "hidden",
                "tags": ["rust"],
                "count_str": "42",
                "csv": "a,b,c",
                "attrs": "k1=v1 k2=v2",
                "line": "ERROR ignored boom",
                "ip_line": "10.0.0.1 200",
                "raw_ts": "2026-12-20T01:00:00Z",
                "payload_str": "{\"nested\":true}",
                "a.b": "expanded",
                "encoded": "hello+world%21",
                "nums": ["1", "2"]
            }
        }]
    }"#;

    let (st, body) = node
        .send(
            Method::POST,
            "/_ingest/pipeline/_simulate?verbose=true",
            sim_body,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    let results = v["docs"][0]["processor_results"].as_array().unwrap();
    // The step of the called pipeline has its own entry.
    assert_eq!(results.len(), 22);
    let final_doc = &results.last().unwrap()["doc"]["_source"];
    assert_eq!(final_doc["title"], "Hello World");
    assert_eq!(final_doc["title_upper"], "HELLO WORLD");
    assert_eq!(final_doc["title_lower"], "hello world");
    assert_eq!(final_doc["greeting"], "hi Hello World");
    assert_eq!(final_doc["new_key"], "moved");
    assert!(final_doc.get("secret").is_none());
    assert_eq!(final_doc["tags"], serde_json::json!(["rust", "search"]));
    assert_eq!(final_doc["count_str"], 42);
    assert_eq!(final_doc["rejoined"], "a|B|c");
    assert_eq!(final_doc["parsed_kv"]["k1"], "v1");
    assert_eq!(final_doc["level"], "ERROR");
    assert_eq!(final_doc["detail"], "boom");
    assert_eq!(final_doc["client_ip"], "10.0.0.1");
    assert_eq!(final_doc["status"], 200);
    assert_eq!(final_doc["@timestamp"], "2026-12-20T01:00:00.000Z");
    assert_eq!(final_doc["payload_obj"]["nested"], true);
    assert_eq!(final_doc["a"]["b"], "expanded");
    assert_eq!(final_doc["encoded"], "hello world!");
    assert_eq!(final_doc["nums"], serde_json::json!([1, 2]));
    assert_eq!(final_doc["from_sub"], "yes");
    assert_eq!(
        final_doc["fp"],
        "SHA-256@2.16.0:raC9VfG1YdT/HGxwB1IdJNKbQMtK7AY1UAkfjO2xAzA="
    );

    // Test `fail`, `ignore_failure`, and `on_failure` metadata + `drop`.
    let err_sim = r#"{
        "pipeline": {
            "processors": [
                {"fail": {"tag": "boom", "message": "bad {{id}}", "on_failure": [
                    {"set": {"field": "err_msg", "value": "{{_ingest.on_failure_message}}"}},
                    {"set": {"field": "err_tag", "value": "{{_ingest.on_failure_processor_tag}}"}}
                ]}},
                {"fail": {"message": "ignored", "ignore_failure": true}},
                {"drop": {"if": "ctx.should_drop == true"}}
            ]
        },
        "docs": [
            {"_index": "i", "_id": "1", "_source": {"id": "X", "should_drop": false}},
            {"_index": "i", "_id": "2", "_source": {"id": "Y", "should_drop": true}}
        ]
    }"#;
    let (st, body) = node
        .send(Method::POST, "/_ingest/pipeline/_simulate", err_sim)
        .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["docs"][0]["doc"]["_source"]["err_msg"], "bad X");
    assert_eq!(v["docs"][0]["doc"]["_source"]["err_tag"], "boom");
    assert_eq!(v["docs"][1], serde_json::Value::Null);
    assert_eq!(v["docs"].as_array().unwrap().len(), 2);

    node.shutdown().await;
}

#[tokio::test]
async fn pipeline_cycle_guard_and_doc_bulk_reindex_hooks() {
    let node = Node::start().await;
    let store = Arc::clone(node.engine.metadata_store());

    // Register recursive self-calling pipeline -> must fail cleanly without stack overflow.
    node.send(
        Method::PUT,
        "/_ingest/pipeline/loop-a",
        r#"{"processors":[{"pipeline":{"name":"loop-a"}}]}"#,
    )
    .await;
    let (st, body) = node
        .send(
            Method::POST,
            "/_ingest/pipeline/loop-a/_simulate",
            r#"{"docs":[{"_source":{"x":1}}]}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["docs"][0]["error"]["type"], "illegal_state_exception");
    assert_eq!(
        v["docs"][0]["error"]["reason"],
        "Cycle detected for pipeline: loop-a"
    );

    // Register default, final, and override pipelines.
    node.send(
        Method::PUT,
        "/_ingest/pipeline/def-p",
        r#"{"processors":[{"set":{"field":"stage","value":"default"}}]}"#,
    )
    .await;
    node.send(
        Method::PUT,
        "/_ingest/pipeline/fin-p",
        r#"{"processors":[{"set":{"field":"finalized","value":true}}]}"#,
    )
    .await;
    node.send(
        Method::PUT,
        "/_ingest/pipeline/drop-p",
        r#"{"processors":[{"drop":{"if":"ctx.spam == true"}}]}"#,
    )
    .await;
    node.send(
        Method::PUT,
        "/_ingest/pipeline/reroute-p",
        r#"{"processors":[{"set":{"field":"_index","value":"rerouted"}}]}"#,
    )
    .await;

    // Create index with default_pipeline and final_pipeline.
    let (st, _) = node
        .send(
            Method::PUT,
            "/logs",
            r#"{"settings":{"index":{"default_pipeline":"def-p","final_pipeline":"fin-p"}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // 1. Default + final pipeline run on `_doc`.
    let (st, _) = node
        .send(Method::PUT, "/logs/_doc/1?refresh=true", r#"{"msg":"ok"}"#)
        .await;
    assert_eq!(st, StatusCode::CREATED);
    let (_, doc1) = node.send(Method::GET, "/logs/_doc/1", "").await;
    assert!(doc1.contains("\"stage\":\"default\""));
    assert!(doc1.contains("\"finalized\":true"));

    // 2. `_none` bypasses default_pipeline while final_pipeline still runs.
    let (st, _) = node
        .send(
            Method::PUT,
            "/logs/_doc/2?pipeline=_none&refresh=true",
            r#"{"msg":"raw"}"#,
        )
        .await;
    assert_eq!(st, StatusCode::CREATED);
    let (_, doc2) = node.send(Method::GET, "/logs/_doc/2", "").await;
    assert!(!doc2.contains("\"stage\":\"default\""));
    assert!(doc2.contains("\"finalized\":true"));

    // 3. `_bulk` respects per-item `pipeline` (drop + reroute).
    let bulk = concat!(
        r#"{"index":{"_index":"logs","_id":"3","pipeline":"drop-p"}}"#,
        "\n",
        r#"{"spam":true}"#,
        "\n",
        r#"{"index":{"_index":"logs","_id":"4","pipeline":"reroute-p"}}"#,
        "\n",
        r#"{"msg":"moved"}"#,
        "\n",
    );
    let (st, bresp) = node.send(Method::POST, "/_bulk?refresh=true", bulk).await;
    assert_eq!(st, StatusCode::OK, "bulk={bresp}");
    assert!(bresp.contains("\"result\":\"noop\""));
    let (st, _) = node.send(Method::GET, "/logs/_doc/3", "").await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, rerouted) = node.send(Method::GET, "/rerouted/_doc/4", "").await;
    assert_eq!(st, StatusCode::OK, "rerouted={rerouted}");

    // 4. `_reindex` DocTransformFn helper transforms and drops docs.
    let store_ref = Arc::clone(&store);
    let transform = make_reindex_doc_transform(store, "drop-p".to_owned());
    let mut keep = ByQuerySourceDoc {
        index: "src".to_owned(),
        id: "a".to_owned(),
        routing: None,
        seq_no: None,
        primary_term: None,
        version: None,
        source_json: r#"{"spam":false}"#.to_owned(),
    };
    let mut drop_me = ByQuerySourceDoc {
        index: "src".to_owned(),
        id: "b".to_owned(),
        routing: None,
        seq_no: None,
        primary_term: None,
        version: None,
        source_json: r#"{"spam":true}"#.to_owned(),
    };
    assert!(transform(&mut keep).unwrap());
    assert!(!transform(&mut drop_me).unwrap());

    // Sanity check `IngestDoc::from_json_source` keeps valid JSON.
    let d = IngestDoc::from_json_source("x", None, None, br#"{"a":1}"#).unwrap();
    let _ = PipelineExecutor::load_pipeline(&store_ref.current_state(), "def-p");
    assert_eq!(d.source_to_json_bytes(), br#"{"a":1}"#);

    node.shutdown().await;
}
