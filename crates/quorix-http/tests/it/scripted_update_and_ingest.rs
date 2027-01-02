//! End-to-end tests for scripted `POST /{index}/_update/{id}` (`ctx._source` mutation,
//! `ctx.op = 'noop'`, `ctx.op = 'delete'`), scripted `_update_by_query` / `_reindex`, and the
//! ingest pipeline `script` processor.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BoxFuture, BreakerLimits, CircuitBreakerRegistry, QuorixResult, SecurityContext,
};
use quorix_http::ingest::{IngestDoc, PipelineDef, execute_pipeline};
use quorix_http::{
    CoreHttpHandler, FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_search::{
    ByQueryExecutionResult, ByQueryIndexBackend, ByQueryScanBatch, ByQueryService,
    ByQuerySourceDoc, ByQueryWriteOp, ByQueryWriteOutcome, ReindexDest, ReindexRequest,
    ReindexSource, RemoteWhitelist, TaskRegistry, UpdateByQueryRequest,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.shutdown_handle();
        }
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

async fn start_node() -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = SingleNodeEngine::new().expect("engine");
    let handler = Arc::new(CoreHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

async fn read_body(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

async fn send(node: &Node, method: Method, path: &str, body: Option<Value>) -> (StatusCode, Value) {
    let stream = TcpStream::connect(node.addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload = body
        .map(|v| Bytes::from(serde_json::to_vec(&v).expect("json")))
        .unwrap_or_default();
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header(CONTENT_TYPE, "application/json")
        .body(FullBytesBody::new(payload))
        .expect("req");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_body(resp.into_body()).await;
    let json: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

#[tokio::test]
async fn http_scripted_update_mutate_noop_and_delete() {
    let node = start_node().await;

    // 1. Index doc 1 with count=10.
    let (status, body) = send(
        &node,
        Method::PUT,
        "/items/_doc/1?refresh=true",
        Some(json!({"count": 10, "name": "widget"})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["_version"], 1);

    // 2. Mutate via script: ctx._source.count += params.inc
    let (status, body) = send(
        &node,
        Method::POST,
        "/items/_update/1?refresh=true",
        Some(json!({
            "script": {
                "source": "ctx._source.count += params.inc",
                "params": { "inc": 7 }
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(body["result"], "updated");
    assert_eq!(body["_version"], 2);

    let (status, doc) = send(&node, Method::GET, "/items/_doc/1", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(doc["_version"], 2);
    assert_eq!(doc["_source"]["count"], 17);

    // 3. ctx.op = 'noop' skips write and keeps _version unchanged.
    let (status, body) = send(
        &node,
        Method::POST,
        "/items/_update/1?refresh=true",
        Some(json!({
            "script": {
                "source": "ctx.op = 'noop'"
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(body["result"], "noop");
    assert_eq!(body["_version"], 2);

    let (status, doc) = send(&node, Method::GET, "/items/_doc/1", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(doc["_version"], 2);
    assert_eq!(doc["_source"]["count"], 17);

    // 4. ctx.op = 'delete' tombstones the document (GET -> 404).
    let (status, body) = send(
        &node,
        Method::POST,
        "/items/_update/1?refresh=true",
        Some(json!({
            "script": {
                "source": "ctx.op = 'delete'"
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(body["result"], "deleted");

    let (status, doc) = send(&node, Method::GET, "/items/_doc/1", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "doc={doc}");
}

struct InMemBackend {
    docs: Arc<Mutex<BTreeMap<(String, String), String>>>,
}

impl ByQueryIndexBackend for InMemBackend {
    fn source_shard_count<'a>(
        &'a self,
        _indices: &'a [String],
        _sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<usize>> {
        Box::pin(async { Ok(1) })
    }

    fn scan_batch<'a>(
        &'a self,
        indices: &'a [String],
        _query_json: Option<&'a str>,
        _routing: Option<&'a str>,
        _slice: Option<quorix_search::SliceRef>,
        cursor: Option<&'a str>,
        _batch_size: usize,
        _sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ByQueryScanBatch>> {
        let docs = if cursor.is_some() {
            Vec::new()
        } else {
            self.docs
                .lock()
                .unwrap()
                .iter()
                .filter(|((idx, _), _)| indices.contains(idx))
                .map(|((idx, id), src)| ByQuerySourceDoc {
                    index: idx.clone(),
                    id: id.clone(),
                    routing: None,
                    seq_no: None,
                    primary_term: None,
                    version: Some(1),
                    source_json: src.clone(),
                })
                .collect()
        };
        Box::pin(async move {
            Ok(ByQueryScanBatch {
                docs,
                next_cursor: None,
                total: 0,
            })
        })
    }

    fn apply_write<'a>(
        &'a self,
        op: ByQueryWriteOp,
        doc: ByQuerySourceDoc,
        _routing: Option<&'a str>,
        _sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ByQueryWriteOutcome>> {
        let mut map = self.docs.lock().unwrap();
        let outcome = match op {
            ByQueryWriteOp::Delete => {
                map.remove(&(doc.index, doc.id));
                ByQueryWriteOutcome::Deleted
            }
            ByQueryWriteOp::Update => {
                map.insert((doc.index, doc.id), doc.source_json);
                ByQueryWriteOutcome::Updated
            }
            ByQueryWriteOp::Index | ByQueryWriteOp::Create => {
                map.insert((doc.index, doc.id), doc.source_json);
                ByQueryWriteOutcome::Created
            }
        };
        Box::pin(async move { Ok(outcome) })
    }
}

#[tokio::test]
async fn update_by_query_and_reindex_execute_painless_script() {
    let store = Arc::new(Mutex::new(BTreeMap::new()));
    store.lock().unwrap().insert(
        ("src".to_owned(), "1".to_owned()),
        r#"{"count":5,"keep":true}"#.to_owned(),
    );
    store.lock().unwrap().insert(
        ("src".to_owned(), "2".to_owned()),
        r#"{"count":1,"keep":false}"#.to_owned(),
    );

    let backend = Arc::new(InMemBackend {
        docs: Arc::clone(&store),
    });
    let svc = ByQueryService::new(
        backend,
        Arc::new(TaskRegistry::new("node-1", "node-1", vec![])),
        RemoteWhitelist::default(),
    );
    let sec = SecurityContext::unrestricted();

    // _update_by_query: increment keep==true, delete keep==false.
    let ubq = UpdateByQueryRequest {
        indices: vec!["src".to_owned()],
        query_json: None,
        script_source: Some(
            "if (ctx._source.keep) { ctx._source.count += 10; } else { ctx.op = 'delete'; }"
                .to_owned(),
        ),
        script_lang: None,
        routing: None,
        conflicts: quorix_search::ConflictsPolicy::Abort,
        max_docs: None,
        size: None,
        slices: None,
        requests_per_second: None,
        wait_for_completion: true,
        refresh: false,
    };
    let ByQueryExecutionResult::Completed(res) = svc.update_by_query(ubq, &sec).await.unwrap()
    else {
        panic!("expected completed");
    };
    assert_eq!(res.updated, 1);
    assert_eq!(res.deleted, 1);
    assert_eq!(
        store
            .lock()
            .unwrap()
            .get(&("src".to_owned(), "1".to_owned())),
        Some(&r#"{"count":15,"keep":true}"#.to_owned())
    );
    assert!(
        !store
            .lock()
            .unwrap()
            .contains_key(&("src".to_owned(), "2".to_owned()))
    );

    // _reindex with script transforming source into destination index.
    let rreq = ReindexRequest {
        source: ReindexSource {
            index: vec!["src".to_owned()],
            query_json: None,
            size: None,
            slice: None,
            routing: None,
            remote: None,
            source_fields: None,
        },
        dest: ReindexDest {
            index: "dst".to_owned(),
            op_type: quorix_search::OpType::Index,
            version_type: None,
            routing: None,
            pipeline: None,
        },
        conflicts: quorix_search::ConflictsPolicy::Abort,
        max_docs: None,
        size: None,
        slices: None,
        requests_per_second: None,
        wait_for_completion: true,
        refresh: false,
        routing: None,
        scroll: None,
        script_source: Some("ctx._source.count *= 2;".to_owned()),
        script_lang: None,
    };
    let ByQueryExecutionResult::Completed(rres) = svc.reindex(rreq, &sec).await.unwrap() else {
        panic!("expected completed");
    };
    assert_eq!(rres.created, 1);
    assert_eq!(
        store
            .lock()
            .unwrap()
            .get(&("dst".to_owned(), "1".to_owned())),
        Some(&r#"{"count":30,"keep":true}"#.to_owned())
    );
}

#[test]
fn ingest_pipeline_script_processor_mutates_and_keeps_op_as_a_field() {
    let pipeline_json = br#"{
        "description": "painless script test",
        "processors": [
            {
                "script": {
                    "source": "if (ctx.drop == true) { ctx.op = 'delete'; } else { ctx.score = ctx.score + params.bonus; }",
                    "params": { "bonus": 100 }
                }
            }
        ]
    }"#;
    let pipeline = PipelineDef::parse("add_bonus", pipeline_json).unwrap();
    let no_lookup = |_: &str| None;

    let mut doc = IngestDoc::from_json_source(
        "logs",
        Some("d1".to_owned()),
        None,
        br#"{"score":5,"drop":false}"#,
    )
    .unwrap();
    execute_pipeline(&pipeline, &mut doc, &no_lookup, false, 0).unwrap();
    assert!(!doc.dropped);
    let encoded: Value = serde_json::from_slice(&doc.source_to_json_bytes()).unwrap();
    assert_eq!(encoded["score"], 105);

    let mut drop_doc = IngestDoc::from_json_source(
        "logs",
        Some("d2".to_owned()),
        None,
        br#"{"score":1,"drop":true}"#,
    )
    .unwrap();
    execute_pipeline(&pipeline, &mut drop_doc, &no_lookup, false, 0).unwrap();
    // Only the `drop` processor discards a document; `ctx.op` is an ordinary field here.
    assert!(!drop_doc.dropped);
    let encoded: Value = serde_json::from_slice(&drop_doc.source_to_json_bytes()).unwrap();
    assert_eq!(
        encoded,
        serde_json::json!({"score": 1, "drop": true, "op": "delete"})
    );
}

async fn send_raw(
    node: &Node,
    method: Method,
    path: &str,
    content_type: &str,
    payload: &str,
) -> (StatusCode, Value) {
    let stream = TcpStream::connect(node.addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header(CONTENT_TYPE, content_type)
        .body(FullBytesBody::new(Bytes::from(payload.to_owned())))
        .expect("req");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_body(resp.into_body()).await;
    let json: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

async fn start_full_node() -> Node {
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

#[tokio::test]
async fn bulk_update_keeps_stored_routing_while_single_update_replaces_it() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/rt",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/rt/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"index\":{\"_id\":\"u1\",\"routing\":\"r1\"}}\n{\"a\":1}\n\
         {\"update\":{\"_id\":\"u1\",\"routing\":\"r2\"}}\n{\"doc\":{\"a\":2}}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["errors"], json!(false));

    let (st, doc) = send(&node, Method::GET, "/rt/_doc/u1?routing=r1", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(doc["_routing"], json!("r1"));
    assert_eq!(doc["_source"], json!({"a": 2}));

    // Single `_update` on the same shard replaces `_routing` as OpenSearch 3.10.1 does.
    let (st, _) = send(
        &node,
        Method::POST,
        "/rt/_update/u1?routing=r2&refresh=true",
        Some(json!({"doc": {"a": 3}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, doc) = send(&node, Method::GET, "/rt/_doc/u1?routing=r1", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(doc["_routing"], json!("r2"));
    assert_eq!(doc["_source"], json!({"a": 3}));

    // On a multi-shard index, a `_bulk` update keeps the stored routing and a subsequent
    // GET/DELETE with the old routing still targets that shard and succeeds.
    let (st, _) = send(
        &node,
        Method::PUT,
        "/rt_multi",
        Some(json!({"settings": {"number_of_shards": 3, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let r1_shard = quorix_common::calculate_shard_id("r1", 3, 1).expect("shard");
    let mut same_shard = None;
    for i in 0..32 {
        let cand = format!("alt{i}");
        if quorix_common::calculate_shard_id(&cand, 3, 1).expect("shard") == r1_shard {
            same_shard = Some(cand);
            break;
        }
    }
    let alt = same_shard.expect("same shard routing pair");
    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/rt_multi/_bulk?refresh=true",
        "application/x-ndjson",
        &format!(
            "{{\"index\":{{\"_id\":\"m1\",\"routing\":\"r1\"}}}}\n{{\"a\":1}}\n\
             {{\"update\":{{\"_id\":\"m1\",\"routing\":\"{alt}\"}}}}\n{{\"doc\":{{\"a\":2}}}}\n"
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["errors"], json!(false));
    let (st, doc) = send(&node, Method::GET, "/rt_multi/_doc/m1?routing=r1", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(doc["_routing"], json!("r1"));
    assert_eq!(doc["_source"], json!({"a": 2}));
    let (st, del) = send(&node, Method::DELETE, "/rt_multi/_doc/m1?routing=r1", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(del["result"], json!("deleted"));
}

#[tokio::test]
async fn settings_pipeline_updates_apply_immediately_and_through_alias() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/_ingest/pipeline/dp",
        Some(json!({"processors": [{"set": {"field": "dp", "value": "v1"}}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send(
        &node,
        Method::PUT,
        "/_ingest/pipeline/fp",
        Some(json!({"processors": [{"set": {"field": "fp", "value": "f1"}}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send(
        &node,
        Method::PUT,
        "/ps",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send(
        &node,
        Method::POST,
        "/_aliases",
        Some(json!({"actions": [{"add": {"index": "ps", "alias": "ps_al"}}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send(
        &node,
        Method::PUT,
        "/ps/_settings",
        Some(json!({"index.default_pipeline": "dp", "index.final_pipeline": "fp"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // First write immediately after `_settings` must run both pipelines.
    let (st, _) = send(
        &node,
        Method::PUT,
        "/ps/_doc/d1?refresh=true",
        Some(json!({"a": 1})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let (_, doc) = send(&node, Method::GET, "/ps/_doc/d1", None).await;
    assert_eq!(doc["_source"], json!({"a": 1, "dp": "v1", "fp": "f1"}));

    // Bulk write through alias must also resolve both pipelines.
    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/ps_al/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"index\":{\"_id\":\"d2\"}}\n{\"a\":2}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["errors"], json!(false));
    let (_, doc) = send(&node, Method::GET, "/ps/_doc/d2", None).await;
    assert_eq!(doc["_source"], json!({"a": 2, "dp": "v1", "fp": "f1"}));
}

#[tokio::test]
async fn scripted_upsert_passes_create_op() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/su",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let script = "if (ctx.op == 'create') { ctx._source.created = true; } else { ctx._source.updated = true; }";
    let (st, _) = send(
        &node,
        Method::POST,
        "/su/_update/d1?refresh=true",
        Some(json!({
            "script": {"source": script},
            "upsert": {"a": 1},
            "scripted_upsert": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let (_, doc) = send(&node, Method::GET, "/su/_doc/d1", None).await;
    assert_eq!(doc["_source"], json!({"a": 1, "created": true}));
}

#[tokio::test]
async fn bulk_update_runs_default_pipeline_on_doc_as_upsert() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/_ingest/pipeline/dp_drop",
        Some(json!({"processors": [{"drop": {"if": "ctx.n != null && ctx.n < 0"}}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send(
        &node,
        Method::PUT,
        "/bu",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0, "default_pipeline": "dp_drop"}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/bu/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"update\":{\"_id\":\"d1\"}}\n{\"doc\":{\"n\":10},\"doc_as_upsert\":true}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["items"][0]["update"]["status"], json!(201));

    // Existing doc updated via `_bulk` `doc_as_upsert: true` runs `default_pipeline` and is dropped.
    let (st, _) = send_raw(
        &node,
        Method::POST,
        "/bu/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"update\":{\"_id\":\"d1\"}}\n{\"doc\":{\"n\":-5},\"doc_as_upsert\":true}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (_, doc) = send(&node, Method::GET, "/bu/_doc/d1", None).await;
    assert_eq!(doc["_source"], json!({"n": 10}));

    // Plain `_bulk` `update` (without `doc_as_upsert`) does not run `default_pipeline`.
    let (st, _) = send_raw(
        &node,
        Method::POST,
        "/bu/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"update\":{\"_id\":\"d1\"}}\n{\"doc\":{\"n\":-5}}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (_, doc) = send(&node, Method::GET, "/bu/_doc/d1", None).await;
    assert_eq!(doc["_source"], json!({"n": -5}));
}

#[tokio::test]
async fn script_updates_ignore_detect_noop() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/sn",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send(
        &node,
        Method::PUT,
        "/sn/_doc/d1?refresh=true",
        Some(json!({"a": 1})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);

    // Unchanged scripted update must still index and bump `_version`.
    let (st, res) = send(
        &node,
        Method::POST,
        "/sn/_update/d1?refresh=true",
        Some(json!({"script": {"source": "ctx._source.a = 1;"}, "detect_noop": true})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(res["result"], json!("updated"));
    assert_eq!(res["_version"], json!(2));

    // Explicit `ctx.op = 'none'` remains a noop.
    let (st, res) = send(
        &node,
        Method::POST,
        "/sn/_update/d1?refresh=true",
        Some(json!({"script": {"source": "ctx.op = 'none';"}, "detect_noop": true})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(res["result"], json!("noop"));
    assert_eq!(res["_version"], json!(2));
}

#[tokio::test]
async fn bulk_update_ignores_item_pipeline() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/bp",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // Per-item `pipeline` on `_bulk` `update` is ignored; following `create` conflicts (409).
    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/bp/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"update\":{\"_id\":\"d1\",\"pipeline\":\"missing-pipe\"}}\n{\"doc\":{\"n\":10},\"doc_as_upsert\":true}\n\
         {\"create\":{\"_id\":\"d1\"}}\n{\"n\":20}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["items"][0]["update"]["status"], json!(201));
    assert_eq!(body["items"][1]["create"]["status"], json!(409));
    let (_, doc) = send(&node, Method::GET, "/bp/_doc/d1", None).await;
    assert_eq!(doc["_source"], json!({"n": 10}));
}

#[tokio::test]
async fn bulk_and_single_validation_reject_invalid_versions_seq_no_and_update_bodies() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/bv2",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // Whole `_bulk` is refused (400) and `ok1` must not be written.
    for payload in [
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"update\":{\"_id\":\"u1\",\"if_seq_no\":0,\"if_primary_term\":1}}\n{\"doc\":{\"a\":1},\"doc_as_upsert\":true}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"update\":{\"_id\":\"u2\",\"if_seq_no\":0,\"if_primary_term\":1}}\n{\"script\":{\"source\":\"ctx._source.a=1\"},\"upsert\":{\"a\":1}}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"update\":{\"_id\":\"u3\",\"if_seq_no\":0,\"if_primary_term\":1,\"retry_on_conflict\":2}}\n{\"doc\":{\"a\":1}}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"update\":{\"_id\":\"u4\",\"if_seq_no\":0,\"if_primary_term\":1}}\n{\"doc\":123}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"create\":{\"_id\":\"c1\",\"if_seq_no\":0,\"if_primary_term\":1}}\n{\"a\":1}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"index\":{\"_id\":\"v1\",\"version\":-4,\"version_type\":\"external\"}}\n{\"a\":1}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"delete\":{\"_id\":\"v2\",\"version\":-1,\"version_type\":\"external_gte\"}}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"index\":{\"_id\":\"v3\",\"if_primary_term\":1}}\n{\"a\":1}\n",
        "{\"index\":{\"_id\":\"ok1\"}}\n{\"a\":1}\n{\"index\":{\"_id\":\"v4\",\"if_seq_no\":0,\"if_primary_term\":1,\"version\":2,\"version_type\":\"external\"}}\n{\"a\":1}\n",
    ] {
        let (st, body) = send_raw(
            &node,
            Method::POST,
            "/bv2/_bulk?refresh=true",
            "application/x-ndjson",
            payload,
        )
        .await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "payload: {payload} body: {body}"
        );
    }
    let (st, _) = send(&node, Method::GET, "/bv2/_doc/ok1", None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Single-document create + if_seq_no and negative external versions are rejected.
    let (st, _) = send(
        &node,
        Method::PUT,
        "/bv2/_create/sc1?if_seq_no=0&if_primary_term=1",
        Some(json!({"a": 1})),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let (st, _) = send(
        &node,
        Method::PUT,
        "/bv2/_doc/sv1?version=-4&version_type=external",
        Some(json!({"a": 1})),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let (st, _) = send(
        &node,
        Method::DELETE,
        "/bv2/_doc/sv1?version=-4&version_type=external",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Valid edge cases: `version: 0` with `external`/`external_gte` and `if_seq_no: -2, if_primary_term: 0`.
    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/bv2/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"index\":{\"_id\":\"z1\",\"version\":0,\"version_type\":\"external\"}}\n{\"a\":1}\n\
         {\"index\":{\"_id\":\"z2\",\"version\":0,\"version_type\":\"external_gte\"}}\n{\"a\":2}\n\
         {\"create\":{\"_id\":\"z3\",\"if_seq_no\":-2,\"if_primary_term\":0}}\n{\"a\":3}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body: {body}");
    assert_eq!(body["errors"], json!(false));
    assert_eq!(body["items"][0]["index"]["_version"], json!(0));
    assert_eq!(body["items"][1]["index"]["_version"], json!(0));
    assert_eq!(body["items"][2]["create"]["status"], json!(201));
}

#[tokio::test]
async fn array_write_preserves_numeric_coerce_and_ignore_malformed() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/im",
        Some(json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "i_num": {"type": "integer", "coerce": true, "ignore_malformed": true}
                }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/im/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"index\":{\"_id\":\"d1\"}}\n{\"i_num\":[[1,2],[3]]}\n\
         {\"index\":{\"_id\":\"d2\"}}\n{\"i_num\":[1,\"bad\"]}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["errors"], json!(false), "{body}");
    assert_eq!(body["items"][1]["index"]["status"], json!(201));

    let (st, mapping) = send(&node, Method::GET, "/im/_mapping", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        mapping["im"]["mappings"]["properties"]["i_num"]["coerce"],
        json!(true)
    );
    assert_eq!(
        mapping["im"]["mappings"]["properties"]["i_num"]["ignore_malformed"],
        json!(true)
    );
}

#[tokio::test]
async fn put_alias_rejects_unknown_array_fields() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/al_idx",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, body) = send(
        &node,
        Method::PUT,
        "/al_idx/_alias/a_bad",
        Some(json!({"unknown_arr": [1, 2]})),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], json!("illegal_argument_exception"));
}

#[tokio::test]
async fn bulk_update_script_delete_omits_get_source() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/usd",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/usd/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"index\":{\"_id\":\"d1\"}}\n{\"a\":1}\n\
         {\"update\":{\"_id\":\"d1\",\"_source\":true}}\n{\"script\":{\"source\":\"ctx.op = 'delete'\"}}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body["items"][1]["update"]["result"], json!("deleted"));
    let get_obj = body["items"][1]["update"]["get"]
        .as_object()
        .expect("get object");
    assert_eq!(get_obj.get("found"), Some(&json!(true)));
    assert!(
        !get_obj.contains_key("_source"),
        "deleted update must not emit get._source: {get_obj:?}"
    );
}

#[tokio::test]
async fn ignore_above_counts_utf16_code_units() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/ia",
        Some(json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {"properties": {"kw": {"type": "keyword", "ignore_above": 8}}}
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send_raw(
        &node,
        Method::POST,
        "/ia/_bulk?refresh=true",
        "application/x-ndjson",
        "{\"index\":{\"_id\":\"1\"}}\n{\"kw\":\"İstanbul\"}\n\
         {\"index\":{\"_id\":\"2\"}}\n{\"kw\":\"Istanbul\"}\n\
         {\"index\":{\"_id\":\"3\"}}\n{\"kw\":\"İstanbul1\"}\n\
         {\"index\":{\"_id\":\"4\"}}\n{\"kw\":\"😀😀😀😀\"}\n\
         {\"index\":{\"_id\":\"5\"}}\n{\"kw\":\"😀😀😀😀a\"}\n",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, body) = send(
        &node,
        Method::POST,
        "/ia/_search",
        Some(json!({"size": 0, "aggs": {"k": {"terms": {"field": "kw"}}}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let mut keys: Vec<&str> = body["aggregations"]["k"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .filter_map(|b| b["key"].as_str())
        .collect();
    keys.sort();
    assert_eq!(keys, vec!["Istanbul", "İstanbul", "😀😀😀😀"]);
}

#[tokio::test]
async fn put_mapping_rejects_omitted_or_null_null_value_update() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/nv",
        Some(json!({
            "mappings": {"properties": {"kw": {"type": "keyword", "ignore_above": 20, "null_value": "NULL_KW"}}}
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    for payload in [
        json!({"properties": {"kw": {"type": "keyword", "ignore_above": 64}}}),
        json!({"properties": {"kw": {"type": "keyword", "ignore_above": 64, "null_value": null}}}),
    ] {
        let (st, body) = send(&node, Method::PUT, "/nv/_mapping", Some(payload)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["reason"]
                .as_str()
                .unwrap_or_default()
                .contains("Cannot update parameter [null_value] from [NULL_KW] to [null]"),
            "{body}"
        );
    }
}

#[tokio::test]
async fn top_hits_sort_on_unmapped_field_fails_on_empty_index() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/th_empty",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, body) = send(
        &node,
        Method::POST,
        "/th_empty/_search",
        Some(json!({"size": 0, "aggs": {"a": {"top_hits": {"sort": [{"n": "asc"}]}}}})),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["root_cause"][0]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("No mapping found for [n] in order to sort on"),
        "{body}"
    );
}

#[tokio::test]
async fn script_ctx_op_create_noop_bulk_forced_refresh_and_ingest_drop_response() {
    let node = start_full_node().await;
    let (st, _) = send(
        &node,
        Method::PUT,
        "/_ingest/pipeline/drop_all",
        Some(json!({"processors": [{"drop": {}}]})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send(
        &node,
        Method::PUT,
        "/w4x",
        Some(json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // scripted_upsert with ctx.op='create' twice in _bulk?refresh=true: first creates (v1),
    // second is a noop (v1, forced_refresh: true).
    let bulk_body = concat!(
        r#"{"update":{"_index":"w4x","_id":"new_3"}}"#,
        "\n",
        r#"{"script":{"source":"ctx._source.v = 77; ctx.op = 'create'"},"scripted_upsert":true,"upsert":{}}"#,
        "\n",
        r#"{"update":{"_index":"w4x","_id":"new_3"}}"#,
        "\n",
        r#"{"script":{"source":"ctx._source.v = 77; ctx.op = 'create'"},"scripted_upsert":true,"upsert":{}}"#,
        "\n",
    );
    let (st, body) = send_raw(
        &node,
        Method::POST,
        "/_bulk?refresh=true",
        "application/x-ndjson",
        bulk_body,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(body["items"][0]["update"]["result"], json!("created"));
    assert_eq!(body["items"][0]["update"]["_version"], json!(1));
    assert_eq!(body["items"][1]["update"]["result"], json!("noop"));
    assert_eq!(body["items"][1]["update"]["_version"], json!(1));
    assert_eq!(body["items"][1]["update"]["forced_refresh"], json!(true));

    // Single _update with ctx.op='create' mutating ctx._source still returns noop and leaves doc unchanged.
    let (st, upd) = send(
        &node,
        Method::POST,
        "/w4x/_update/new_3?refresh=true",
        Some(json!({"script": {"source": "ctx._source.v = 88; ctx.op = 'create'"}})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{upd}");
    assert_eq!(upd["result"], json!("noop"));
    assert_eq!(upd["_version"], json!(1));
    let (_, doc) = send(&node, Method::GET, "/w4x/_doc/new_3", None).await;
    assert_eq!(doc["_source"]["v"], json!(77));

    // Ingest drop on single PUT and _bulk returns _version: -3, zero shards, no _seq_no/_primary_term.
    let (st, single_drop) = send(
        &node,
        Method::PUT,
        "/w4x/_doc/dropped1?pipeline=drop_all&refresh=true",
        Some(json!({"v": 1})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{single_drop}");
    assert_eq!(single_drop["_version"], json!(-3));
    assert_eq!(single_drop["result"], json!("noop"));
    assert_eq!(
        single_drop["_shards"],
        json!({"total": 0, "successful": 0, "failed": 0})
    );
    assert!(single_drop.get("_seq_no").is_none());
    assert!(single_drop.get("_primary_term").is_none());

    let drop_bulk = "{\"index\":{\"_index\":\"w4x\",\"_id\":\"dropped2\",\"pipeline\":\"drop_all\"}}\n{\"v\":1}\n";
    let (st, bulk_drop) = send_raw(
        &node,
        Method::POST,
        "/_bulk?refresh=true",
        "application/x-ndjson",
        drop_bulk,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{bulk_drop}");
    let item = &bulk_drop["items"][0]["index"];
    assert_eq!(item["_version"], json!(-3));
    assert_eq!(item["result"], json!("noop"));
    assert_eq!(
        item["_shards"],
        json!({"total": 0, "successful": 0, "failed": 0})
    );
    assert!(item.get("_seq_no").is_none());
    assert!(item.get("_primary_term").is_none());
    assert!(item.get("forced_refresh").is_none());
}
