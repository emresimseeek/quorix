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
    SingleNodeEngine,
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
