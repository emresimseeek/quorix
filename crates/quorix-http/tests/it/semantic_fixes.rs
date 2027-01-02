//! Regression tests for `semantic` field locking, optimistic conflict retry, `_bulk` `update`,
//! null/removed field cleanup, bounded batching and fallback, routed bulk pipeline batching, and
//! mixed dotted/object mappings.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, IndexUuid, QuorixError, QuorixResult, ShardKey,
};
use quorix_http::engine::RoutedPipelineJob;
use quorix_http::replication::{OpBatch, ReplicationHook, ShardAck, WritePermit};
use quorix_http::{
    FullBytesBody, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_search::NeuralInferenceProvider;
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
    handle: ServerHandle,
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        let handler = Arc::new(UnifiedHttpHandler::new(
            Arc::clone(&engine),
            NodeHandshakeInfo::default(),
        ));
        let cfg = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(10));
        let server = QuorixHttpServer::bind(cfg, breakers()).await.expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            engine,
            handle,
        }
    }

    async fn send(&self, method: Method, path: &str, body: Option<&str>) -> (StatusCode, Value) {
        send_to(self.addr, method, path, body).await
    }

    async fn shutdown(self) {
        self.handle.shutdown_and_wait().await.expect("shutdown");
    }
}

async fn send_to(
    addr: SocketAddr,
    method: Method,
    path: &str,
    body: Option<&str>,
) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload = body.map(|b| Bytes::copy_from_slice(b.as_bytes()));
    let req_body = payload.map_or_else(FullBytesBody::empty, FullBytesBody::new);
    let mut builder = Request::builder().method(method).uri(path);
    if body.is_some() {
        builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    let req = builder.body(req_body).expect("request");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_response_bytes(resp.into_body()).await;
    let json: Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        panic!(
            "invalid json response ({e}): {}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, json)
}

struct Gate {
    entered_tx: SyncSender<()>,
    release_rx: Mutex<Receiver<()>>,
    armed: AtomicBool,
}

struct ControllableProvider {
    embed_calls: AtomicUsize,
    batch_sizes: Mutex<Vec<usize>>,
    fail_all: AtomicBool,
    gate: Mutex<Option<Arc<Gate>>>,
}

impl ControllableProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            embed_calls: AtomicUsize::new(0),
            batch_sizes: Mutex::new(Vec::new()),
            fail_all: AtomicBool::new(false),
            gate: Mutex::new(None),
        })
    }

    fn arm_gate(&self) -> (Receiver<()>, SyncSender<()>) {
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        *self.gate.lock().unwrap() = Some(Arc::new(Gate {
            entered_tx,
            release_rx: Mutex::new(release_rx),
            armed: AtomicBool::new(true),
        }));
        (entered_rx, release_tx)
    }

    fn clear_gate(&self) {
        *self.gate.lock().unwrap() = None;
    }

    fn reset_stats(&self) {
        self.embed_calls.store(0, Ordering::SeqCst);
        self.batch_sizes.lock().unwrap().clear();
    }

    fn calls(&self) -> usize {
        self.embed_calls.load(Ordering::SeqCst)
    }

    fn sizes(&self) -> Vec<usize> {
        self.batch_sizes.lock().unwrap().clone()
    }

    fn vec_for(text: &str) -> Vec<f32> {
        let lower = text.to_lowercase();
        let mut v = vec![0.0_f32; 4];
        if lower.contains("rust") {
            v[0] = 1.0;
        } else if lower.contains("pasta") {
            v[1] = 1.0;
        } else if lower.contains("alpha") {
            v[2] = 1.0;
        } else {
            v[3] = 1.0;
        }
        v
    }
}

impl NeuralInferenceProvider for ControllableProvider {
    fn embed_dense(&self, _model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        self.embed_calls.fetch_add(1, Ordering::SeqCst);
        self.batch_sizes.lock().unwrap().push(texts.len());
        if texts.iter().any(|t| t.contains("HOLD_ME"))
            && let Some(gate) = self.gate.lock().unwrap().clone()
            && gate.armed.swap(false, Ordering::SeqCst)
        {
            let _ = gate.entered_tx.send(());
            let _ = gate.release_rx.lock().unwrap().recv();
        }
        if self.fail_all.load(Ordering::SeqCst) || texts.iter().any(|t| t.contains("FAIL_NOW")) {
            return Err(QuorixError::IllegalArgument {
                reason: "simulated model failure".to_owned(),
            });
        }
        Ok(texts.iter().map(|t| Self::vec_for(t)).collect())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        Ok(vec![1.0, 0.0, 0.0, 0.0])
    }

    fn encode_sparse(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        self.embed_calls.fetch_add(1, Ordering::SeqCst);
        self.batch_sizes.lock().unwrap().push(texts.len());
        Ok(texts
            .iter()
            .map(|t| HashMap::from([(t.clone(), 1.0)]))
            .collect())
    }

    fn rerank(
        &self,
        _model_id: &str,
        _query: &str,
        documents: &[String],
    ) -> QuorixResult<Vec<f32>> {
        Ok(vec![0.5; documents.len()])
    }

    fn generate_rag(
        &self,
        _model_id: &str,
        _prompt: &str,
        _contexts: &[String],
    ) -> QuorixResult<String> {
        Ok("ok".to_owned())
    }
}

async fn register_dense_model(node: &Node, name: &str) -> String {
    let body = json!({
        "name": name,
        "function_name": "TEXT_EMBEDDING",
        "model_config": {
            "embedding_dimension": 4,
            "additional_config": { "space_type": "l2" }
        }
    });
    let (st, reg) = node
        .send(
            Method::POST,
            "/_plugins/_ml/models/_register",
            Some(&body.to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{reg}");
    let id = reg["model_id"].as_str().expect("model_id").to_owned();
    let (st, dep) = node
        .send(
            Method::POST,
            &format!("/_plugins/_ml/models/{id}/_deploy"),
            None,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{dep}");
    id
}

async fn create_semantic_index_with_skip(
    node: &Node,
    index: &str,
    model_id: &str,
    chunked: bool,
    skip_existing: bool,
) {
    let mut passage = if chunked {
        json!({
            "type": "semantic",
            "model_id": model_id,
            "chunking": [{
                "algorithm": "fixed_token_length",
                "parameters": { "token_limit": 1, "overlap_rate": 0.0 }
            }]
        })
    } else {
        json!({
            "type": "semantic",
            "model_id": model_id
        })
    };
    if skip_existing {
        passage
            .as_object_mut()
            .unwrap()
            .insert("skip_existing_embedding".to_owned(), json!(true));
    }
    let body = json!({
        "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
        "mappings": { "properties": { "passage": passage } }
    });
    let (st, resp) = node
        .send(Method::PUT, &format!("/{index}"), Some(&body.to_string()))
        .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
}

async fn create_semantic_index(node: &Node, index: &str, model_id: &str, chunked: bool) {
    create_semantic_index_with_skip(node, index, model_id, chunked, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_update_releases_shard_lock_skips_unchanged_and_retries_conflicts() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    let model_id = register_dense_model(&node, "m-lock").await;
    create_semantic_index_with_skip(&node, "sem_lock", &model_id, false, true).await;

    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_lock/_doc/1?refresh=true",
            Some(r#"{"title":"t1","passage":"rust"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);

    // 1. Unrelated field update skips the model call and keeps existing *_semantic_info.
    let calls_before = provider.calls();
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_lock/_update/1",
            Some(r#"{"doc":{"title":"t1-renamed"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        provider.calls(),
        calls_before,
        "unchanged semantic field must not call the model"
    );
    let (_, doc1) = node.send(Method::GET, "/sem_lock/_doc/1", None).await;
    assert_eq!(doc1["_source"]["title"], "t1-renamed");
    assert_eq!(
        doc1["_source"]["passage_semantic_info"]["embedding"],
        json!([1.0, 0.0, 0.0, 0.0])
    );

    // 2. While the model call for doc 1 is held, another write and refresh on the same shard
    //    complete without waiting for the model.
    let (entered_rx, release_tx) = provider.arm_gate();
    let addr = node.addr;
    let upd_task = tokio::spawn(async move {
        send_to(
            addr,
            Method::POST,
            "/sem_lock/_update/1",
            Some(r#"{"doc":{"passage":"HOLD_ME pasta"}}"#),
        )
        .await
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("model entered"))
        .await
        .expect("join entered");

    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_lock/_doc/2",
            Some(r#"{"title":"concurrent-doc","passage":"alpha"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (st, _) = node.send(Method::POST, "/sem_lock/_refresh", None).await;
    assert_eq!(st, StatusCode::OK);

    release_tx.send(()).expect("release model");
    let (st, upd_resp) = upd_task.await.expect("join update");
    assert_eq!(st, StatusCode::OK, "{upd_resp}");
    let (_, doc1) = node.send(Method::GET, "/sem_lock/_doc/1", None).await;
    assert_eq!(
        doc1["_source"]["passage_semantic_info"]["embedding"],
        json!([0.0, 1.0, 0.0, 0.0])
    );

    // 3. Concurrent change to doc 1 during the model call retries when no retry_on_conflict was
    //    given, preserving both updates.
    let (entered_rx, release_tx) = provider.arm_gate();
    let addr = node.addr;
    let retry_task = tokio::spawn(async move {
        send_to(
            addr,
            Method::POST,
            "/sem_lock/_update/1",
            Some(r#"{"doc":{"passage":"HOLD_ME alpha"}}"#),
        )
        .await
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("model entered"))
        .await
        .expect("join entered");
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_lock/_update/1",
            Some(r#"{"doc":{"title":"winner"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    release_tx.send(()).expect("release");
    let (st, retry_resp) = retry_task.await.expect("join retry");
    assert_eq!(st, StatusCode::OK, "{retry_resp}");
    let (_, doc1) = node.send(Method::GET, "/sem_lock/_doc/1", None).await;
    assert_eq!(doc1["_source"]["title"], "winner");
    assert_eq!(
        doc1["_source"]["passage_semantic_info"]["embedding"],
        json!([0.0, 0.0, 1.0, 0.0])
    );

    // 4. Explicit retry_on_conflict=0 returns 409 when doc 1 changed during the model call.
    let (entered_rx, release_tx) = provider.arm_gate();
    let addr = node.addr;
    let conflict_task = tokio::spawn(async move {
        send_to(
            addr,
            Method::POST,
            "/sem_lock/_update/1?retry_on_conflict=0",
            Some(r#"{"doc":{"passage":"HOLD_ME rust"}}"#),
        )
        .await
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("model entered"))
        .await
        .expect("join entered");
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_lock/_update/1",
            Some(r#"{"doc":{"title":"kept"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    release_tx.send(()).expect("release");
    let (st, conflict_resp) = conflict_task.await.expect("join conflict");
    assert_eq!(st, StatusCode::CONFLICT, "{conflict_resp}");
    assert_eq!(
        conflict_resp["error"]["type"],
        "version_conflict_engine_exception"
    );
    provider.clear_gate();

    // 5. Explicit retry_on_conflict=1 succeeds after one conflict.
    let (entered_rx, release_tx) = provider.arm_gate();
    let addr = node.addr;
    let retry1_task = tokio::spawn(async move {
        send_to(
            addr,
            Method::POST,
            "/sem_lock/_update/1?retry_on_conflict=1",
            Some(r#"{"doc":{"passage":"HOLD_ME rust"}}"#),
        )
        .await
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("model entered"))
        .await
        .expect("join entered");
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_lock/_update/1",
            Some(r#"{"doc":{"title":"kept-2"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    release_tx.send(()).expect("release");
    let (st, retry1_resp) = retry1_task.await.expect("join retry1");
    assert_eq!(st, StatusCode::OK, "{retry1_resp}");
    provider.clear_gate();

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_bulk_update_embeds_existing_isolates_failures_and_releases_lock() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    let model_id = register_dense_model(&node, "m-bulk-upd").await;
    create_semantic_index_with_skip(&node, "sem_bulk_upd", &model_id, false, true).await;

    let seed = [
        r#"{"index":{"_id":"1"}}"#,
        r#"{"title":"a","passage":"rust"}"#,
        r#"{"index":{"_id":"2"}}"#,
        r#"{"title":"b","passage":"rust"}"#,
        r#"{"index":{"_id":"3"}}"#,
        r#"{"title":"c","passage":"rust"}"#,
        "",
    ]
    .join("\n");
    let (st, sresp) = node
        .send(Method::POST, "/sem_bulk_upd/_bulk", Some(&seed))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(sresp["errors"], false, "{sresp}");

    provider.reset_stats();
    let bulk_upd = [
        r#"{"update":{"_id":"1"}}"#,
        r#"{"doc":{"passage":"pasta"}}"#,
        r#"{"update":{"_id":"2"}}"#,
        r#"{"doc":{"passage":"FAIL_NOW pasta"}}"#,
        r#"{"update":{"_id":"3"}}"#,
        r#"{"doc":{"title":"c-only"}}"#,
        "",
    ]
    .join("\n");
    let (st, bresp) = node
        .send(Method::POST, "/sem_bulk_upd/_bulk", Some(&bulk_upd))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bresp["errors"], true, "{bresp}");
    let items = bresp["items"].as_array().unwrap();
    assert_eq!(items[0]["update"]["status"], 200, "{bresp}");
    assert!(
        items[1]["update"]["status"].as_u64().unwrap() >= 400,
        "{bresp}"
    );
    assert_eq!(items[2]["update"]["status"], 200, "{bresp}");
    // Only docs 1 and 2 called the model; doc 3 kept its existing embedding without calling it.
    assert_eq!(provider.calls(), 2);

    let (_, d1) = node.send(Method::GET, "/sem_bulk_upd/_doc/1", None).await;
    assert_eq!(
        d1["_source"]["passage_semantic_info"]["embedding"],
        json!([0.0, 1.0, 0.0, 0.0])
    );
    let (_, d2) = node.send(Method::GET, "/sem_bulk_upd/_doc/2", None).await;
    assert_eq!(
        d2["_source"]["passage_semantic_info"]["embedding"],
        json!([1.0, 0.0, 0.0, 0.0])
    );
    let (_, d3) = node.send(Method::GET, "/sem_bulk_upd/_doc/3", None).await;
    assert_eq!(d3["_source"]["title"], "c-only");
    assert_eq!(
        d3["_source"]["passage_semantic_info"]["embedding"],
        json!([1.0, 0.0, 0.0, 0.0])
    );

    // Bulk update also releases the shard lock during the model call.
    let (entered_rx, release_tx) = provider.arm_gate();
    let addr = node.addr;
    let hold_bulk = [
        r#"{"update":{"_id":"1"}}"#,
        r#"{"doc":{"passage":"HOLD_ME alpha"}}"#,
        "",
    ]
    .join("\n");
    let task = tokio::spawn(async move {
        send_to(addr, Method::POST, "/sem_bulk_upd/_bulk", Some(&hold_bulk)).await
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("bulk model entered"))
        .await
        .expect("join entered");
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_bulk_upd/_doc/4",
            Some(r#"{"title":"while-held","passage":"alpha"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    release_tx.send(()).expect("release");
    let (st, resp) = task.await.expect("join bulk");
    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], false, "{resp}");
    provider.clear_gate();

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_null_and_removed_field_clears_semantic_info() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    let model_id = register_dense_model(&node, "m-null").await;
    let body = json!({
        "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
        "mappings": {
            "properties": {
                "passage": { "type": "semantic", "model_id": model_id },
                "nested": { "properties": { "note": { "type": "semantic", "model_id": model_id } } }
            }
        }
    });
    let (st, _) = node
        .send(Method::PUT, "/sem_null", Some(&body.to_string()))
        .await;
    assert_eq!(st, StatusCode::OK);

    for (id, doc) in [
        ("1", r#"{"passage":"rust"}"#),
        ("2", r#"{"passage":"pasta"}"#),
        ("3", r#"{"nested":{"note":"alpha"}}"#),
        ("4", r#"{"passage":["rust","pasta"]}"#),
    ] {
        let (st, _) = node
            .send(Method::PUT, &format!("/sem_null/_doc/{id}"), Some(doc))
            .await;
        assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    }

    let calls_before = provider.calls();

    // Null keeps sibling *_semantic_info (OpenSearch 3.10.1 behavior).
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_null/_update/1",
            Some(r#"{"doc":{"passage":null}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (_, d1) = node.send(Method::GET, "/sem_null/_doc/1", None).await;
    assert_eq!(
        d1["_source"]["passage_semantic_info"]["embedding"],
        json!([1.0, 0.0, 0.0, 0.0]),
        "{d1}"
    );

    // Script removal keeps sibling *_semantic_info.
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_null/_update/2",
            Some(r#"{"script":{"source":"ctx._source.remove('passage')"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (_, d2) = node.send(Method::GET, "/sem_null/_doc/2", None).await;
    assert!(d2["_source"].get("passage").is_none(), "{d2}");
    let d2_emb: Vec<f64> = d2["_source"]["passage_semantic_info"]["embedding"]
        .as_array()
        .expect("embedding array")
        .iter()
        .map(|v| v.as_f64().expect("float"))
        .collect();
    assert_eq!(d2_emb, vec![0.0, 1.0, 0.0, 0.0], "{d2}");

    // Nested null keeps nested *_semantic_info.
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_null/_update/3",
            Some(r#"{"doc":{"nested":{"note":null}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (_, d3) = node.send(Method::GET, "/sem_null/_doc/3", None).await;
    assert_eq!(
        d3["_source"]["nested"]["note_semantic_info"]["embedding"],
        json!([0.0, 0.0, 1.0, 0.0]),
        "{d3}"
    );

    // OpenSearch 3.10.1 rejects top-level string arrays on `semantic` fields
    // (`SemanticFieldProcessor.java:526`: "Expect the semantic field ... to be a string").
    // In Quorix, null elements inside an array clear their slot, shrinking truncates trailing
    // vectors, and an empty array removes `*_semantic_info`.
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_null/_update/4",
            Some(r#"{"doc":{"passage":["rust",null]}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (_, d4) = node.send(Method::GET, "/sem_null/_doc/4", None).await;
    let arr4 = d4["_source"]["passage_semantic_info"]
        .as_array()
        .expect("array info");
    assert_eq!(arr4.len(), 2, "{d4}");
    assert!(
        arr4[1].is_null(),
        "null element must clear its info slot: {d4}"
    );

    let (st, _) = node
        .send(
            Method::POST,
            "/sem_null/_update/4",
            Some(r#"{"doc":{"passage":["rust"]}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (_, d4) = node.send(Method::GET, "/sem_null/_doc/4", None).await;
    assert_eq!(
        d4["_source"]["passage_semantic_info"]
            .as_array()
            .unwrap()
            .len(),
        1,
        "{d4}"
    );
    let calls_after_shrink = provider.calls();
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_null/_update/4",
            Some(r#"{"doc":{"passage":[]}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (_, d4) = node.send(Method::GET, "/sem_null/_doc/4", None).await;
    assert!(
        d4["_source"].get("passage_semantic_info").is_none(),
        "empty array must remove *_semantic_info: {d4}"
    );
    assert_eq!(
        provider.calls(),
        calls_after_shrink,
        "empty array must not call the model"
    );
    assert_eq!(
        calls_after_shrink,
        calls_before + 2,
        "skip_existing_embedding defaults to false so updating non-empty arrays re-embeds"
    );

    // A fresh array with leading/trailing nulls keeps aligned `null` slots (no `{}`).
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_null/_doc/5",
            Some(r#"{"passage":[null,"rust",null]}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (_, d5) = node.send(Method::GET, "/sem_null/_doc/5", None).await;
    let arr5 = d5["_source"]["passage_semantic_info"]
        .as_array()
        .expect("array info");
    assert_eq!(arr5.len(), 3, "{d5}");
    assert!(arr5[0].is_null(), "{d5}");
    assert_eq!(arr5[1]["embedding"], json!([1.0, 0.0, 0.0, 0.0]), "{d5}");
    assert!(arr5[2].is_null(), "{d5}");

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_batch_size_is_fixed_and_fallback_is_bounded() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    let model_id = register_dense_model(&node, "m-batch").await;
    create_semantic_index(&node, "sem_batch", &model_id, false).await;
    create_semantic_index(&node, "sem_chunk_batch", &model_id, true).await;

    // 1. 25 unique docs batch in sizes [10, 10, 5].
    let mut bulk = String::new();
    for i in 0..25 {
        bulk.push_str(&format!("{{\"index\":{{\"_id\":\"d{i}\"}}}}\n"));
        bulk.push_str(&format!("{{\"passage\":\"doc-{i}\"}}\n"));
    }
    provider.reset_stats();
    let (st, resp) = node
        .send(Method::POST, "/sem_batch/_bulk", Some(&bulk))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], false, "{resp}");
    assert_eq!(provider.sizes(), vec![10, 10, 5]);

    // 2. Single chunked doc with 25 chunks batches in sizes [10, 10, 5].
    let words: Vec<String> = (0..25).map(|i| format!("tok{i}")).collect();
    let doc = json!({ "passage": words.join(" ") }).to_string();
    provider.reset_stats();
    let (st, resp) = node
        .send(Method::PUT, "/sem_chunk_batch/_doc/c1", Some(&doc))
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK, "{resp}");
    assert_eq!(provider.sizes(), vec![10, 10, 5]);

    // 3. When all calls fail for 25 docs, fallback stops at budget (3 batch + 10 fallback = 13).
    provider.fail_all.store(true, Ordering::SeqCst);
    provider.reset_stats();
    let (st, resp) = node
        .send(Method::POST, "/sem_batch/_bulk", Some(&bulk))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], true);
    assert_eq!(provider.calls(), 13, "sizes={:?}", provider.sizes());

    // 4. When all calls fail for one 25-chunk doc, it stops after the first batch (1 call).
    provider.reset_stats();
    let (st, _) = node
        .send(Method::PUT, "/sem_chunk_batch/_doc/c2", Some(&doc))
        .await;
    assert!(st.as_u16() >= 400);
    assert_eq!(provider.calls(), 1, "sizes={:?}", provider.sizes());

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn routed_pipeline_batch_coalesces_semantic_calls() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    let model_id = register_dense_model(&node, "m-route-batch").await;
    create_semantic_index(&node, "sem_routed", &model_id, false).await;

    let payloads: Vec<String> = (0..12)
        .map(|i| format!("{{\"passage\":\"routed-{i}\"}}"))
        .collect();
    let jobs: Vec<RoutedPipelineJob<'_>> = payloads
        .iter()
        .enumerate()
        .map(|(i, body)| RoutedPipelineJob {
            index: "sem_routed",
            id: Some(if i % 2 == 0 { "even" } else { "odd" }),
            routing: None,
            source: body.as_bytes(),
            override_pipeline: None,
        })
        .collect();

    provider.reset_stats();
    let results = node.engine.run_ingest_pipeline_batch(&jobs, None);
    assert_eq!(results.len(), 12);
    for res in results {
        let out = res.expect("pipeline ok").expect("pipeline output");
        let parsed: Value = serde_json::from_slice(&out.source).expect("json");
        assert!(
            parsed["passage_semantic_info"]["embedding"]
                .as_array()
                .is_some_and(|a| a.len() == 4),
            "{parsed}"
        );
    }
    assert_eq!(provider.sizes(), vec![10, 2]);

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mixed_object_and_dotted_semantic_mapping_indexes_and_searches() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    let model_id = register_dense_model(&node, "m-mixed").await;

    let create = json!({
        "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
        "mappings": {
            "properties": {
                "a": { "properties": { "b": { "type": "text" } } },
                "a.c": { "type": "semantic", "model_id": model_id }
            }
        }
    });
    let (st, resp) = node
        .send(Method::PUT, "/sem_mixed", Some(&create.to_string()))
        .await;
    assert_eq!(st, StatusCode::OK, "{resp}");

    let (st, map_resp) = node.send(Method::GET, "/sem_mixed/_mapping", None).await;
    assert_eq!(st, StatusCode::OK, "{map_resp}");
    let props = map_resp["sem_mixed"]["mappings"]["properties"]
        .as_object()
        .expect("props");
    assert!(!props.contains_key("a.c"), "{map_resp}");
    let a_props = props["a"]["properties"].as_object().expect("a.props");
    assert_eq!(a_props["c"]["type"], "semantic");
    assert_eq!(
        a_props["c_semantic_info"]["properties"]["embedding"]["type"],
        "knn_vector"
    );

    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_mixed/_doc/1?refresh=true",
            Some(r#"{"a":{"b":"hello","c":"rust"}}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (_, doc1) = node.send(Method::GET, "/sem_mixed/_doc/1", None).await;
    assert_eq!(
        doc1["_source"]["a"]["c_semantic_info"]["embedding"],
        json!([1.0, 0.0, 0.0, 0.0])
    );

    let (st, sresp) = node
        .send(
            Method::POST,
            "/sem_mixed/_search",
            Some(r#"{"query":{"neural":{"a.c":{"query_text":"rust","k":1}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{sresp}");
    assert_eq!(sresp["hits"]["hits"][0]["_id"], "1");

    node.shutdown().await;
}

struct PermitDrop(Arc<(Mutex<usize>, Condvar)>);

impl Drop for PermitDrop {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut live = lock.lock().unwrap();
        *live -= 1;
        if *live == 0 {
            cvar.notify_all();
        }
    }
}

struct DrainHook {
    live: Arc<(Mutex<usize>, Condvar)>,
    replicated_ids: Mutex<Vec<Vec<String>>>,
}

impl DrainHook {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            live: Arc::new((Mutex::new(0), Condvar::new())),
            replicated_ids: Mutex::new(Vec::new()),
        })
    }

    fn wait_drained(&self) {
        let (lock, cvar) = &*self.live;
        let mut live = lock.lock().unwrap();
        while *live > 0 {
            live = cvar.wait(live).unwrap();
        }
    }

    fn reset(&self) {
        self.replicated_ids.lock().unwrap().clear();
    }

    fn replicated_ids(&self) -> Vec<Vec<String>> {
        self.replicated_ids.lock().unwrap().clone()
    }
}

impl ReplicationHook for DrainHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn begin_write_shard(
        &self,
        _key: ShardKey,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
        _timeout: Option<Duration>,
    ) -> QuorixResult<WritePermit> {
        *self.live.0.lock().unwrap() += 1;
        Ok(WritePermit {
            term: 1,
            guard: Box::new(PermitDrop(Arc::clone(&self.live))),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        let ids: Vec<String> = batch.ops.into_iter().map(|op| op.id).collect();
        self.replicated_ids.lock().unwrap().push(ids);
        Ok(ShardAck::single())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_bulk_update_flushes_and_releases_write_permit_before_model_call() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    let hook = DrainHook::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    node.engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn ReplicationHook>)
        .expect("set replication hook");
    let model_id = register_dense_model(&node, "m-permit").await;
    create_semantic_index_with_skip(&node, "sem_permit", &model_id, false, true).await;

    // 1. No extra flush when the semantic update does not need a model call.
    provider.reset_stats();
    hook.reset();
    let unchanged_bulk = [
        r#"{"index":{"_id":"u1"}}"#,
        r#"{"title":"v1","passage":"rust"}"#,
        r#"{"update":{"_id":"u1"}}"#,
        r#"{"doc":{"title":"v2"}}"#,
        "",
    ]
    .join("\n");
    let (st, uresp) = node
        .send(Method::POST, "/sem_permit/_bulk", Some(&unchanged_bulk))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(uresp["errors"], false, "{uresp}");
    assert_eq!(provider.calls(), 1);
    assert_eq!(hook.replicated_ids().len(), 1);
    assert_eq!(hook.replicated_ids()[0], vec!["u1", "u1"]);
    let uitems = uresp["items"].as_array().unwrap();
    assert_eq!(uitems[0]["index"]["status"], 201);
    assert_eq!(uitems[1]["update"]["status"], 200);
    assert_eq!(uitems[0]["index"]["_seq_no"], 0);
    assert_eq!(uitems[1]["update"]["_seq_no"], 1);

    // 2. Index and semantic update for the same _id: before the held model call runs, the bulk
    //    flushes the index item and releases its WritePermit so a shard drain completes.
    hook.reset();
    let (entered_rx, release_tx) = provider.arm_gate();
    let addr = node.addr;
    let same_id_bulk = [
        r#"{"index":{"_id":"1"}}"#,
        r#"{"title":"v1","passage":"rust"}"#,
        r#"{"update":{"_id":"1"}}"#,
        r#"{"doc":{"passage":"HOLD_ME pasta"}}"#,
        "",
    ]
    .join("\n");
    let task = tokio::spawn(async move {
        send_to(addr, Method::POST, "/sem_permit/_bulk", Some(&same_id_bulk)).await
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("model entered"))
        .await
        .expect("join entered");

    let drain_hook = Arc::clone(&hook);
    tokio::task::spawn_blocking(move || drain_hook.wait_drained())
        .await
        .expect("shard drain completed while model was held");
    assert_eq!(hook.replicated_ids(), vec![vec!["1".to_owned()]]);

    release_tx.send(()).expect("release model");
    let (st, resp) = task.await.expect("join bulk");
    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], false, "{resp}");
    let items = resp["items"].as_array().unwrap();
    assert_eq!(items[0]["index"]["_id"], "1");
    assert_eq!(items[0]["index"]["status"], 201);
    assert_eq!(items[0]["index"]["_seq_no"], 2);
    assert_eq!(items[0]["index"]["_shards"]["successful"], 1);
    assert_eq!(items[1]["update"]["_id"], "1");
    assert_eq!(items[1]["update"]["status"], 200);
    assert_eq!(items[1]["update"]["_seq_no"], 3);
    assert_eq!(items[1]["update"]["_shards"]["successful"], 1);
    assert_eq!(
        hook.replicated_ids(),
        vec![vec!["1".to_owned()], vec!["1".to_owned()]]
    );
    let (_, doc1) = node.send(Method::GET, "/sem_permit/_doc/1", None).await;
    assert_eq!(doc1["_source"]["title"], "v1");
    assert_eq!(
        doc1["_source"]["passage_semantic_info"]["embedding"],
        json!([0.0, 1.0, 0.0, 0.0])
    );

    // 3. Fast-path index and semantic update on a different _id on the same shard also flush
    //    and release before the model call.
    hook.reset();
    let (entered_rx, release_tx) = provider.arm_gate();
    let addr = node.addr;
    let mixed_bulk = [
        r#"{"index":{"_id":"f1"}}"#,
        r#"{"title":"fast","passage":"rust"}"#,
        r#"{"update":{"_id":"1"}}"#,
        r#"{"doc":{"passage":"HOLD_ME alpha"}}"#,
        "",
    ]
    .join("\n");
    let task = tokio::spawn(async move {
        send_to(addr, Method::POST, "/sem_permit/_bulk", Some(&mixed_bulk)).await
    });
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("model entered"))
        .await
        .expect("join entered");

    let drain_hook = Arc::clone(&hook);
    tokio::task::spawn_blocking(move || drain_hook.wait_drained())
        .await
        .expect("shard drain completed while model was held");
    assert_eq!(hook.replicated_ids(), vec![vec!["f1".to_owned()]]);

    release_tx.send(()).expect("release model");
    let (st, resp) = task.await.expect("join bulk");
    assert_eq!(st, StatusCode::OK);
    assert_eq!(resp["errors"], false, "{resp}");
    let items = resp["items"].as_array().unwrap();
    assert_eq!(items[0]["index"]["_id"], "f1");
    assert_eq!(items[0]["index"]["status"], 201);
    assert_eq!(items[1]["update"]["_id"], "1");
    assert_eq!(items[1]["update"]["status"], 200);
    assert_eq!(
        hook.replicated_ids(),
        vec![vec!["f1".to_owned()], vec!["1".to_owned()]]
    );
    provider.clear_gate();

    node.shutdown().await;
}

struct LiveParityProvider;

impl LiveParityProvider {
    fn vec_for(text: &str) -> Vec<f32> {
        let lower = text.to_lowercase();
        if lower.contains("pasta") {
            // cos([0.6, 0.8, 0, 0], [1, 0, 0, 0]) = 0.6 -> OpenSearch score = 0.8
            vec![0.6, 0.8, 0.0, 0.0]
        } else if lower.contains("cat") {
            // cos([0.0, 1.0, 0, 0], [1, 0, 0, 0]) = 0.0 -> OpenSearch score = 0.5
            vec![0.0, 1.0, 0.0, 0.0]
        } else if lower.contains("alpha") {
            // cos([0.8, 0.6, 0, 0], [1, 0, 0, 0]) = 0.8 -> OpenSearch score = 0.9
            vec![0.8, 0.6, 0.0, 0.0]
        } else {
            vec![1.0, 0.0, 0.0, 0.0]
        }
    }
}

impl NeuralInferenceProvider for LiveParityProvider {
    fn embed_dense(&self, model_id: &str, texts: &[String]) -> QuorixResult<Vec<Vec<f32>>> {
        if model_id == "missing_mid" {
            return Err(QuorixError::Typed {
                status: 404,
                error_type: "status_exception".to_owned(),
                reason: format!("Failed to find model with the provided model id: {model_id}"),
                caused_by: None,
            });
        }
        Ok(texts.iter().map(|t| Self::vec_for(t)).collect())
    }

    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> QuorixResult<Vec<f32>> {
        Ok(vec![1.0, 0.0, 0.0, 0.0])
    }

    fn encode_sparse(
        &self,
        _model_id: &str,
        texts: &[String],
    ) -> QuorixResult<Vec<HashMap<String, f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                if t.contains("prune_check") {
                    HashMap::from([
                        ("a".to_owned(), 0.4_f32),
                        ("b".to_owned(), 0.3_f32),
                        ("c".to_owned(), 0.3_f32),
                    ])
                } else {
                    HashMap::from([("rust".to_owned(), 1.5_f32), ("engine".to_owned(), 0.5_f32)])
                }
            })
            .collect())
    }

    fn rerank(
        &self,
        _model_id: &str,
        _query: &str,
        documents: &[String],
    ) -> QuorixResult<Vec<f32>> {
        Ok(vec![0.5; documents.len()])
    }

    fn generate_rag(
        &self,
        _model_id: &str,
        _prompt: &str,
        _contexts: &[String],
    ) -> QuorixResult<String> {
        Ok("ok".to_owned())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_live_comparison_parity_fixes() {
    let node = Node::start().await;
    node.engine
        .set_neural_provider(Arc::new(LiveParityProvider));

    // 1. Lowercase `function_name: "remote"` normalizes to `REMOTE` and auto-deploys unless deploy=false.
    let (st, reg_remote) = node
        .send(
            Method::POST,
            "/_plugins/_ml/models/_register",
            Some(
                &json!({
                    "name": "remote-dense",
                    "function_name": "remote",
                    "model_config": {
                        "model_type": "TEXT_EMBEDDING",
                        "embedding_dimension": 4,
                        "additional_config": { "space_type": "cosinesimil" }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{reg_remote}");
    let dense_id = reg_remote["model_id"].as_str().unwrap().to_owned();
    let (_, m_get) = node
        .send(
            Method::GET,
            &format!("/_plugins/_ml/models/{dense_id}"),
            None,
        )
        .await;
    assert_eq!(m_get["algorithm"], "REMOTE");
    assert_eq!(m_get["model_state"], "DEPLOYED");

    let (st, reg_no_deploy) = node
        .send(
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=false",
            Some(
                &json!({
                    "name": "remote-no-deploy",
                    "function_name": "remote",
                    "model_config": {
                        "model_type": "TEXT_EMBEDDING",
                        "embedding_dimension": 4,
                        "additional_config": { "space_type": "cosinesimil" }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{reg_no_deploy}");
    let no_dep_id = reg_no_deploy["model_id"].as_str().unwrap().to_owned();
    let (_, m_nd) = node
        .send(
            Method::GET,
            &format!("/_plugins/_ml/models/{no_dep_id}"),
            None,
        )
        .await;
    assert_eq!(m_nd["model_state"], "REGISTERED");

    let (st, reg_sparse) = node
        .send(
            Method::POST,
            "/_plugins/_ml/models/_register",
            Some(
                &json!({
                    "name": "remote-sparse",
                    "function_name": "remote",
                    "model_config": { "model_type": "SPARSE_ENCODING" }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{reg_sparse}");
    let sparse_id = reg_sparse["model_id"].as_str().unwrap().to_owned();

    // 2. Mapping error type (`mapper_parsing_exception`) and missing model message.
    let (st, bad_raw) = node
        .send(
            Method::PUT,
            "/sem_bad_raw",
            Some(
                &json!({
                    "settings": { "index": { "knn": true } },
                    "mappings": { "properties": { "p": { "type": "semantic", "model_id": dense_id, "raw_field_type": "integer" } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{bad_raw}");
    assert_eq!(bad_raw["error"]["type"], "mapper_parsing_exception");

    let (st, miss_m) = node
        .send(
            Method::PUT,
            "/sem_miss_m",
            Some(
                &json!({
                    "settings": { "index": { "knn": true } },
                    "mappings": { "properties": { "p": { "type": "semantic", "model_id": "no_such_model" } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{miss_m}");
    assert!(
        miss_m["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("Failed to find model with the provided model id: no_such_model"),
        "{miss_m}"
    );

    // 3. Dense index across multiple segments: `k` truncates merged hits, `_explain` works,
    //    and coordinator-level neural errors are not wrapped in `search_phase_execution_exception`.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_d",
            Some(
                &json!({
                    "settings": { "index": { "knn": true, "number_of_shards": 1, "number_of_replicas": 0 } },
                    "mappings": { "properties": { "passage": { "type": "semantic", "model_id": dense_id } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    for (id, text) in [("1", "rust"), ("2", "alpha"), ("3", "pasta")] {
        let (st, _) = node
            .send(
                Method::PUT,
                &format!("/sem_d/_doc/{id}?refresh=true"),
                Some(&json!({ "passage": text }).to_string()),
            )
            .await;
        assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    }

    let (st, k2) = node
        .send(
            Method::POST,
            "/sem_d/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust","k":2}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{k2}");
    assert_eq!(k2["hits"]["total"]["value"], 2);
    assert_eq!(k2["hits"]["hits"].as_array().unwrap().len(), 2);

    let (st, expl_d) = node
        .send(
            Method::POST,
            "/sem_d/_explain/1",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust","k":2}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{expl_d}");
    assert_eq!(expl_d["matched"], true, "{expl_d}");

    let (st, empty_q) = node
        .send(
            Method::POST,
            "/sem_d/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"","k":2}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{empty_q}");
    assert_eq!(empty_q["error"]["type"], "illegal_argument_exception");

    let (st, wrong_q) = node
        .send(
            Method::POST,
            "/sem_d/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust","model_id":"missing_mid","k":2}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::NOT_FOUND, "{wrong_q}");
    assert_eq!(wrong_q["error"]["type"], "status_exception");

    // 4. Chunked defaults (384), trailing space, trailing delimiter, empty docs error,
    //    omitting `chunking` on PUT _mapping, cosine score translation, and `_explain`.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_ct",
            Some(
                &json!({
                    "settings": { "index": { "knn": true } },
                    "mappings": { "properties": { "passage": { "type": "semantic", "model_id": dense_id, "chunking": true } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let words_150: Vec<String> = (1..=150).map(|i| format!("w{i}")).collect();
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_ct/_doc/1?refresh=true",
            Some(&json!({ "passage": words_150.join(" ") }).to_string()),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (_, ct_doc) = node.send(Method::GET, "/sem_ct/_doc/1", None).await;
    assert_eq!(
        ct_doc["_source"]["passage_semantic_info"]["chunks"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let (st, omit_c) = node
        .send(
            Method::PUT,
            "/sem_ct/_mapping",
            Some(
                &json!({ "properties": { "passage": { "type": "semantic", "model_id": no_dep_id } } })
                    .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{omit_c}");
    assert!(
        omit_c["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("Cannot update parameter [chunking] from [true] to [null]"),
        "{omit_c}"
    );

    let (st, empty_c) = node
        .send(
            Method::PUT,
            "/sem_ct/_doc/empty",
            Some(r#"{"passage":"   "}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{empty_c}");
    assert_eq!(empty_c["error"]["reason"], "empty docs");

    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_cd",
            Some(
                &json!({
                    "settings": { "index": { "knn": true } },
                    "mappings": { "properties": { "passage": { "type": "semantic", "model_id": dense_id, "chunking": [{ "algorithm": "delimiter", "parameters": { "delimiter": "\n\n" } }] } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_cd/_doc/1?refresh=true",
            Some(&json!({ "passage": "alpha\n\npasta" }).to_string()),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (_, cd_doc) = node.send(Method::GET, "/sem_cd/_doc/1", None).await;
    assert_eq!(
        cd_doc["_source"]["passage_semantic_info"]["chunks"][0]["text"],
        "alpha\n\n"
    );
    let (st, cd_search) = node
        .send(
            Method::POST,
            "/sem_cd/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust","k":1}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{cd_search}");
    let cd_score = cd_search["hits"]["hits"][0]["_score"].as_f64().unwrap();
    // cos([0.8, 0.6], [1, 0]) = 0.8 -> (1 + 0.8) / 2 = 0.9
    assert!((cd_score - 0.9).abs() < 1e-5, "got {cd_score}");

    let (st, expl_cd) = node
        .send(
            Method::POST,
            "/sem_cd/_explain/1",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust","k":1}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{expl_cd}");
    assert_eq!(expl_cd["matched"], true, "{expl_cd}");

    // 5. Fixed token chunk keeps trailing space on non-final chunks.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_ft",
            Some(
                &json!({
                    "settings": { "index": { "knn": true } },
                    "mappings": { "properties": { "passage": { "type": "semantic", "model_id": dense_id, "chunking": [{ "algorithm": "fixed_token_length", "parameters": { "token_limit": 2, "overlap_rate": 0.0 } }] } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_ft/_doc/1?refresh=true",
            Some(r#"{"passage":"a b c"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (_, ft_doc) = node.send(Method::GET, "/sem_ft/_doc/1", None).await;
    let chunks = ft_doc["_source"]["passage_semantic_info"]["chunks"]
        .as_array()
        .unwrap();
    assert_eq!(chunks[0]["text"], "a b ");
    assert_eq!(chunks[1]["text"], "c");

    // 6. Nested `knn` with default `score_mode: avg` picks best child and translates cosine score.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_nested",
            Some(
                &json!({
                    "settings": { "index": { "knn": true } },
                    "mappings": { "properties": { "items": { "type": "nested", "properties": { "note": { "type": "semantic", "model_id": dense_id } } } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_nested/_doc/1?refresh=true",
            Some(r#"{"items":[{"note":"cat"},{"note":"alpha"}]}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (st, n_search) = node
        .send(
            Method::POST,
            "/sem_nested/_search",
            Some(r#"{"query":{"nested":{"path":"items","query":{"neural":{"items.note":{"query_text":"rust","k":2}}}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{n_search}");
    let n_score = n_search["hits"]["hits"][0]["_score"].as_f64().unwrap();
    assert!((n_score - 0.9).abs() < 1e-5, "got {n_score}");

    // 7. Sparse `alpha_mass` stops before exceeding target, `_explain` works on sparse semantic,
    //    and sparse coordinator-level validation errors are unwrapped.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_s",
            Some(
                &json!({
                    "mappings": { "properties": { "passage": { "type": "semantic", "model_id": sparse_id, "sparse_encoding_config": { "prune_type": "alpha_mass", "prune_ratio": 0.5 } } } }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_s/_doc/1?refresh=true",
            Some(r#"{"passage":"prune_check"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (_, s_doc) = node.send(Method::GET, "/sem_s/_doc/1", None).await;
    let emb = s_doc["_source"]["passage_semantic_info"]["embedding"]
        .as_object()
        .unwrap();
    assert_eq!(emb.len(), 1, "{s_doc}");
    assert!(emb.contains_key("a"), "{s_doc}");

    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_s/_doc/2?refresh=true",
            Some(r#"{"passage":"rust engine"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (st, expl_s) = node
        .send(
            Method::POST,
            "/sem_s/_explain/2",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust"}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{expl_s}");
    assert_eq!(expl_s["matched"], true, "{expl_s}");

    let (st, s_bad_k) = node
        .send(
            Method::POST,
            "/sem_s/_search",
            Some(r#"{"query":{"neural":{"passage":{"query_text":"rust","k":2}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{s_bad_k}");
    assert_eq!(s_bad_k["error"]["type"], "illegal_argument_exception");

    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_model_selection_fixed_char_length_and_skip_existing() {
    let node = Node::start().await;
    let provider = ControllableProvider::new();
    node.engine
        .set_neural_provider(Arc::clone(&provider) as Arc<dyn NeuralInferenceProvider>);
    let dense1 = register_dense_model(&node, "m-ms-d1").await;
    let dense2 = register_dense_model(&node, "m-ms-d2").await;

    // Register a sparse model too.
    let (st, sp_reg) = node
        .send(
            Method::POST,
            "/_plugins/_ml/models/_register",
            Some(r#"{"name":"m-ms-s1","function_name":"SPARSE_ENCODING"}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{sp_reg}");
    let sparse1 = sp_reg["model_id"].as_str().unwrap().to_owned();
    let (st, _) = node
        .send(
            Method::POST,
            &format!("/_plugins/_ml/models/{sparse1}/_deploy"),
            None,
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // 1. model_selection resolves cluster settings, rejects unset/mismatch/wrong-type.
    let (st, err) = node
        .send(
            Method::PUT,
            "/sem_ms_unset",
            Some(r#"{"settings":{"index.knn":true},"mappings":{"properties":{"p":{"type":"semantic","model_selection":{"language_option":"ENGLISH","model_type":"DENSE"}}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");
    assert_eq!(err["error"]["type"], "illegal_argument_exception");
    assert!(
        err["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("plugins.neural_search.model_selection.model_id.dense.english"),
        "{err}"
    );

    let (st, cs_resp) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            Some(
                &json!({
                    "persistent": {
                        "plugins.neural_search.model_selection.model_id.dense.english": dense1,
                        "plugins.neural_search.model_selection.model_id.sparse.english": sparse1,
                        "plugins.neural_search.model_selection.model_id.dense.multilingual": sparse1
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{cs_resp}");

    // Wrong model type behind profile.
    let (st, err) = node
        .send(
            Method::PUT,
            "/sem_ms_wrong_type",
            Some(r#"{"settings":{"index.knn":true},"mappings":{"properties":{"p":{"type":"semantic","model_selection":{"language_option":"MULTILINGUAL","model_type":"DENSE"}}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");
    assert!(
        err["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("is a SPARSE model, which does not match"),
        "{err}"
    );

    // Mismatched explicit model_id.
    let (st, err) = node
        .send(
            Method::PUT,
            "/sem_ms_mismatch",
            Some(
                &json!({
                    "settings": {"index.knn": true},
                    "mappings": {"properties": {"p": {"type": "semantic", "model_id": dense2, "model_selection": {"language_option": "english", "model_type": "dense"}}}}
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");
    assert!(
        err["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("does not match the model_id"),
        "{err}"
    );

    // Valid lowercase model_selection + default empty object + GET mapping reapply.
    let (st, ok) = node
        .send(
            Method::PUT,
            "/sem_ms_ok",
            Some(r#"{"settings":{"index.knn":true,"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"p":{"type":"semantic","model_selection":{"language_option":"english","model_type":"dense"}},"sp":{"type":"semantic","model_selection":{}}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{ok}");
    let (_, mapped) = node.send(Method::GET, "/sem_ms_ok/_mapping", None).await;
    let p_map = &mapped["sem_ms_ok"]["mappings"]["properties"]["p"];
    assert_eq!(p_map["model_id"], dense1);
    assert_eq!(
        p_map["model_selection"],
        json!({"language_option": "ENGLISH", "model_type": "DENSE"})
    );
    assert_eq!(
        mapped["sem_ms_ok"]["mappings"]["properties"]["sp"]["model_id"],
        sparse1
    );
    let (st, reapply) = node
        .send(
            Method::PUT,
            "/sem_ms_ok/_mapping",
            Some(&json!({"properties": {"p": p_map}}).to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{reapply}");

    // 2. fixed_char_length chunking with overlap, max_chunk_limit, cascaded delimiter, and empty docs.
    let (st, resp) = node
        .send(
            Method::PUT,
            "/sem_fcl",
            Some(
                &json!({
                    "settings": {"index.knn": true, "number_of_shards": 1, "number_of_replicas": 0},
                    "mappings": {
                        "properties": {
                            "p": {"type": "semantic", "model_id": dense1, "skip_existing_embedding": true, "chunking": [{"algorithm": "fixed_char_length", "parameters": {"char_limit": 5, "overlap_rate": 0.2}}]},
                            "c": {"type": "semantic", "model_id": dense1, "chunking": [{"algorithm": "delimiter", "parameters": {"delimiter": "|"}}, {"algorithm": "fixed_char_length", "parameters": {"char_limit": 4}}]},
                            "m": {"type": "semantic", "model_id": dense1, "chunking": [{"algorithm": "fixed_char_length", "parameters": {"char_limit": 3, "max_chunk_limit": 2}}]}
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{resp}");

    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_fcl/_doc/1?refresh=true",
            Some(r#"{"p":"abcdefghijklm","c":"abcdef|123456|xy","m":"abcdefghijklm"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    let (_, d1) = node.send(Method::GET, "/sem_fcl/_doc/1", None).await;
    let p_chunks: Vec<&str> = d1["_source"]["p_semantic_info"]["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap())
        .collect();
    assert_eq!(p_chunks, vec!["abcde", "efghi", "ijklm"]);
    let c_chunks: Vec<&str> = d1["_source"]["c_semantic_info"]["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap())
        .collect();
    assert_eq!(c_chunks, vec!["abcd", "ef|", "1234", "56|", "xy"]);
    let m_chunks: Vec<&str> = d1["_source"]["m_semantic_info"]["chunks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap())
        .collect();
    assert_eq!(m_chunks, vec!["abc", "defghijklm"]);

    // skip_existing_embedding: true reuses stored chunked info and overwrites bogus incoming info.
    provider.reset_stats();
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_fcl/_doc/1?refresh=true",
            Some(
                &json!({
                    "p": "abcdefghijklm",
                    "p_semantic_info": {
                        "chunks": [{"text": "wrong", "embedding": [9.0, 9.0, 9.0, 9.0]}],
                        "model": {"id": dense1, "name": "bogus", "type": "REMOTE_TEXT_EMBEDDING"}
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(provider.calls(), 0, "matching chunked doc must skip model");
    let (_, d1) = node.send(Method::GET, "/sem_fcl/_doc/1", None).await;
    assert_eq!(
        d1["_source"]["p_semantic_info"]["chunks"][0]["text"],
        "abcde"
    );

    // Changing model_id invalidates reuse and re-embeds.
    let (st, mr) = node
        .send(
            Method::PUT,
            "/sem_fcl/_mapping",
            Some(
                &json!({
                    "properties": {
                        "p": {
                            "type": "semantic",
                            "model_id": dense2,
                            "skip_existing_embedding": true,
                            "chunking": [{"algorithm": "fixed_char_length", "parameters": {"char_limit": 5, "overlap_rate": 0.2}}]
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{mr}");
    provider.reset_stats();
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_fcl/_doc/1?refresh=true",
            Some(r#"{"p":"abcdefghijklm"}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(provider.calls(), 1, "model_id change must re-embed");
    let (_, d1) = node.send(Method::GET, "/sem_fcl/_doc/1", None).await;
    assert_eq!(d1["_source"]["p_semantic_info"]["model"]["id"], dense2);

    // Empty string on chunked field fails with 400 empty docs.
    let (st, err) = node
        .send(Method::PUT, "/sem_fcl/_doc/2", Some(r#"{"p":""}"#))
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");
    assert_eq!(err["error"]["reason"], "empty docs");

    // 3. skip_existing_embedding: false re-embeds on unrelated _update; true skips.
    create_semantic_index_with_skip(&node, "sem_skip_f", &dense1, false, false).await;
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_skip_f/_doc/1",
            Some(r#"{"title":"v1","passage":"rust"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);
    provider.reset_stats();
    let (st, _) = node
        .send(
            Method::POST,
            "/sem_skip_f/_update/1",
            Some(r#"{"doc":{"title":"v2"}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        provider.calls(),
        1,
        "skip_existing_embedding=false must re-embed on _update"
    );

    // 4. Finding #2 security: callers without unmasked read access to the semantic field must
    //    not reuse the stored embedding (no equality oracle).
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_sec_skip",
            Some(
                &json!({
                    "settings": {"index.knn": true, "number_of_shards": 1, "number_of_replicas": 0},
                    "mappings": {
                        "properties": {
                            "passage": {
                                "type": "semantic",
                                "model_id": dense1,
                                "skip_existing_embedding": true
                            }
                        }
                    }
                })
                .to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_sec_skip/_doc/1?refresh=true",
            Some(r#"{"passage":"secret rust"}"#),
        )
        .await;
    assert!(st == StatusCode::CREATED || st == StatusCode::OK);

    let fls_sec = quorix_common::SecurityContext::unrestricted().with_fls(
        quorix_common::FlsPolicy::Exclude(vec!["passage".to_owned()]),
    );
    provider.reset_stats();
    node.engine
        .index_doc(
            "sem_sec_skip",
            Some("1"),
            br#"{"passage":"secret rust"}"#,
            &quorix_http::WriteOptions {
                user: Some(fls_sec),
                ..quorix_http::WriteOptions::default()
            },
        )
        .expect("index with FLS caller");
    assert_eq!(
        provider.calls(),
        1,
        "FLS-hidden semantic field must not reuse existing embedding"
    );

    let masked_sec = quorix_common::SecurityContext::unrestricted().with_masking(vec![
        quorix_common::FieldMaskingRule::new("passage", quorix_common::MaskingAlgorithm::Redact),
    ]);
    provider.reset_stats();
    node.engine
        .index_doc(
            "sem_sec_skip",
            Some("1"),
            br#"{"passage":"secret rust"}"#,
            &quorix_http::WriteOptions {
                user: Some(masked_sec),
                ..quorix_http::WriteOptions::default()
            },
        )
        .expect("index with masked caller");
    assert_eq!(
        provider.calls(),
        1,
        "masked semantic field must not reuse existing embedding"
    );

    #[derive(Debug)]
    struct WriteOnlyPolicy;
    impl quorix_common::AccessPolicy for WriteOnlyPolicy {
        fn allows_cluster(&self, _action: &str) -> bool {
            true
        }
        fn allows_index(&self, action: &str, _names: &[&str]) -> bool {
            !action.starts_with("indices:data/read/")
        }
        fn index_rules(&self, _names: &[&str]) -> quorix_common::IndexRules {
            quorix_common::IndexRules::default()
        }
        fn has_rules(&self) -> bool {
            false
        }
    }
    let write_only = quorix_common::SecurityContext::new(
        quorix_common::Principal::new("writer"),
        quorix_common::Tenant::Global,
        0,
    )
    .with_access(Arc::new(WriteOnlyPolicy));
    provider.reset_stats();
    node.engine
        .index_doc(
            "sem_sec_skip",
            Some("1"),
            br#"{"passage":"secret rust"}"#,
            &quorix_http::WriteOptions {
                user: Some(write_only),
                ..quorix_http::WriteOptions::default()
            },
        )
        .expect("index with write-only caller");
    assert_eq!(
        provider.calls(),
        1,
        "write-only caller without read permission must not reuse existing embedding"
    );

    // Unrestricted caller with the same text DOES reuse the stored embedding.
    provider.reset_stats();
    node.engine
        .index_doc(
            "sem_sec_skip",
            Some("1"),
            br#"{"passage":"secret rust"}"#,
            &quorix_http::WriteOptions::default(),
        )
        .expect("index with unrestricted caller");
    assert_eq!(provider.calls(), 0);

    // Caller granted read permission only through an alias DOES reuse via `access_names`.
    let (st, ar) = node
        .send(
            Method::POST,
            "/_aliases",
            Some(r#"{"actions":[{"add":{"index":"sem_sec_skip","alias":"sem_sec_alias"}}]}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{ar}");
    #[derive(Debug)]
    struct AliasReadPolicy;
    impl quorix_common::AccessPolicy for AliasReadPolicy {
        fn allows_cluster(&self, _action: &str) -> bool {
            true
        }
        fn allows_index(&self, action: &str, names: &[&str]) -> bool {
            if action.starts_with("indices:data/read/") {
                names.contains(&"sem_sec_alias")
            } else {
                true
            }
        }
        fn index_rules(&self, _names: &[&str]) -> quorix_common::IndexRules {
            quorix_common::IndexRules::default()
        }
        fn has_rules(&self) -> bool {
            false
        }
    }
    let alias_reader = quorix_common::SecurityContext::new(
        quorix_common::Principal::new("alias-reader"),
        quorix_common::Tenant::Global,
        0,
    )
    .with_access(Arc::new(AliasReadPolicy));
    provider.reset_stats();
    node.engine
        .index_doc(
            "sem_sec_skip",
            Some("1"),
            br#"{"passage":"secret rust"}"#,
            &quorix_http::WriteOptions {
                user: Some(alias_reader),
                ..quorix_http::WriteOptions::default()
            },
        )
        .expect("index with alias-authorized reader");
    assert_eq!(
        provider.calls(),
        0,
        "read permission granted via alias must allow embedding reuse"
    );

    // 5. Finding #5: updating model_id explicitly clears stale model_selection so GET _mapping
    //    can be re-applied cleanly.
    let (st, _) = node
        .send(
            Method::PUT,
            "/sem_ms_clear",
            Some(r#"{"settings":{"index.knn":true,"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"p":{"type":"semantic","model_selection":{"language_option":"ENGLISH","model_type":"DENSE"}}}}}"#),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let (st, mr) = node
        .send(
            Method::PUT,
            "/sem_ms_clear/_mapping",
            Some(
                &json!({"properties": {"p": {"type": "semantic", "model_id": dense2}}}).to_string(),
            ),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{mr}");
    let (_, mapped) = node.send(Method::GET, "/sem_ms_clear/_mapping", None).await;
    let p_map = &mapped["sem_ms_clear"]["mappings"]["properties"]["p"];
    assert_eq!(p_map["model_id"], dense2);
    assert!(p_map.get("model_selection").is_none(), "{p_map}");
    let (st, re_mr) = node
        .send(
            Method::PUT,
            "/sem_ms_clear/_mapping",
            Some(&json!({"properties": {"p": p_map}}).to_string()),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{re_mr}");

    node.shutdown().await;
}
