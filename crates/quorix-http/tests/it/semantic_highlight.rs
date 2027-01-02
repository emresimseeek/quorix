//! End-to-end integration tests for the `semantic` highlighter over HTTP using a local fake
//! remote sentence-highlighting endpoint (zero sleep, zero internet).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, IndexUuid, LocalWalMetadataStore, ThreadPoolRegistry,
};
use quorix_http::ml_runtime::MlHttpNeuralProvider;
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, FullBytesBody, HttpServerConfig, NodeHandshakeInfo,
    QuorixHttpServer, ServerHandle, SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_plugins::quorix_ml::{
    AeadAlgorithm, KeyEncryptionProvider, MockKmsProvider, RemoteClientConfig, SsrfPolicy,
};
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpStream};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "quorix-semantic-hl-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("mkdir");
        Self(p)
    }

    fn wal(&self) -> PathBuf {
        self.0.join("metadata.qwal")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct FakeHlState {
    calls: Mutex<Vec<(String, Value)>>,
}

impl FakeHlState {
    fn reset(&self) {
        self.calls.lock().expect("lock").clear();
    }

    fn take(&self) -> Vec<(String, Value)> {
        std::mem::take(&mut *self.calls.lock().expect("lock"))
    }
}

fn find_sentence_spans(context: &str, question: &str) -> Vec<Value> {
    let q_words: Vec<String> = question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 2)
        .map(str::to_lowercase)
        .collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = context.as_bytes();
    while start < bytes.len() {
        while start < bytes.len() && bytes[start].is_ascii_whitespace() {
            start += 1;
        }
        if start >= bytes.len() {
            break;
        }
        let mut end = start;
        while end < bytes.len() && !matches!(bytes[end], b'.' | b'!' | b'?' | b'\n') {
            end += 1;
        }
        if end < bytes.len() && matches!(bytes[end], b'.' | b'!' | b'?') {
            end += 1;
        }
        let mut trimmed_end = end;
        while trimmed_end > start && bytes[trimmed_end - 1].is_ascii_whitespace() {
            trimmed_end -= 1;
        }
        if trimmed_end > start {
            let sent = &context[start..trimmed_end];
            let low = sent.to_lowercase();
            if q_words.iter().any(|w| low.contains(w)) {
                let u_start = context[..start].encode_utf16().count();
                let u_end = context[..trimmed_end].encode_utf16().count();
                out.push(json!({ "start": u_start, "end": u_end }));
            }
        }
        start = end;
    }
    out
}

async fn start_fake_hl_server() -> (
    SocketAddr,
    Arc<FakeHlState>,
    tokio::sync::oneshot::Sender<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind fake");
    let addr = listener.local_addr().expect("addr");
    let state = Arc::new(FakeHlState::default());
    let bg = Arc::clone(&state);
    let (tx, mut rx) = tokio::sync::oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    let st = Arc::clone(&bg);
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(move |req: Request<Incoming>| {
                            let st = Arc::clone(&st);
                            async move {
                                let path = req.uri().path().to_owned();
                                let raw = read_body(req.into_body()).await;
                                let payload: Value =
                                    serde_json::from_slice(&raw).unwrap_or(Value::Null);
                                st.calls.lock().expect("lock").push((path.clone(), payload.clone()));

                                if path == "/embed" {
                                    let n = payload
                                        .get("texts")
                                        .and_then(Value::as_array)
                                        .map_or(1, Vec::len);
                                    let vecs: Vec<Vec<f32>> =
                                        (0..n).map(|_| vec![0.5, 0.5, 0.0, 0.0]).collect();
                                    let body = serde_json::to_vec(&json!({ "embeddings": vecs })).unwrap();
                                    return Ok::<_, std::convert::Infallible>(
                                        Response::builder()
                                            .status(StatusCode::OK)
                                            .header(CONTENT_TYPE, "application/json")
                                            .body(FullBytesBody::new(Bytes::from(body)))
                                            .unwrap(),
                                    );
                                }

                                let inputs = payload
                                    .get("inputs")
                                    .and_then(Value::as_array)
                                    .cloned()
                                    .unwrap_or_default();
                                let mut batch = Vec::with_capacity(inputs.len());
                                for item in &inputs {
                                    let q = item.get("question").and_then(Value::as_str).unwrap_or("");
                                    let ctx = item.get("context").and_then(Value::as_str).unwrap_or("");
                                    if ctx.contains("__ERR_500__") {
                                        return Ok(Response::builder()
                                            .status(StatusCode::INTERNAL_SERVER_ERROR)
                                            .header(CONTENT_TYPE, "application/json")
                                            .body(FullBytesBody::new(Bytes::from_static(
                                                br#"{"error":"simulated model 500"}"#,
                                            )))
                                            .unwrap());
                                    }
                                    if ctx.contains("__BAD_JSON__") {
                                        return Ok(Response::builder()
                                            .status(StatusCode::OK)
                                            .header(CONTENT_TYPE, "application/json")
                                            .body(FullBytesBody::new(Bytes::from_static(b"not-json")))
                                            .unwrap());
                                    }
                                    if ctx.contains("__NOT_LIST__") {
                                        return Ok(Response::builder()
                                            .status(StatusCode::OK)
                                            .header(CONTENT_TYPE, "application/json")
                                            .body(FullBytesBody::new(Bytes::from_static(
                                                br#"{"highlights":"bad"}"#,
                                            )))
                                            .unwrap());
                                    }
                                    if ctx.contains("__EMPTY_HL__") {
                                        batch.push(json!([]));
                                        continue;
                                    }
                                    if ctx.contains("__OOB__") {
                                        let len = ctx.encode_utf16().count();
                                        batch.push(json!([{ "start": 0, "end": len + 20 }]));
                                        continue;
                                    }
                                    if ctx.contains("__UNSORTED__") {
                                        batch.push(json!([
                                            { "start": 5, "end": 8 },
                                            { "start": 0, "end": 3 }
                                        ]));
                                        continue;
                                    }
                                    if ctx.contains("__DUP_START__") {
                                        batch.push(json!([
                                            { "start": 0, "end": 3 },
                                            { "start": 0, "end": 5 }
                                        ]));
                                        continue;
                                    }
                                    if ctx.contains("__OVERLAP__") {
                                        batch.push(json!([
                                            { "start": 0, "end": 6 },
                                            { "start": 3, "end": 8 }
                                        ]));
                                        continue;
                                    }
                                    if ctx.contains("__NON_NUMERIC__") {
                                        batch.push(json!([{ "start": "a", "end": 3 }]));
                                        continue;
                                    }
                                    batch.push(Value::Array(find_sentence_spans(ctx, q)));
                                }
                                let body = serde_json::to_vec(&json!({ "highlights": batch })).unwrap();
                                Ok(Response::builder()
                                    .status(StatusCode::OK)
                                    .header(CONTENT_TYPE, "application/json")
                                    .body(FullBytesBody::new(Bytes::from(body)))
                                    .unwrap())
                            }
                        });
                        let _ = hyper::server::conn::http1::Builder::new()
                            .serve_connection(io, svc)
                            .await;
                    });
                }
            }
        }
    });

    (addr, state, tx)
}

async fn read_body(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("frame");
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

async fn start_quorix(
    secure: bool,
    fake_addr: SocketAddr,
) -> (TempDir, Arc<SingleNodeEngine>, ServerHandle, SocketAddr) {
    let dir = TempDir::new(if secure { "sec" } else { "open" });
    let store = Arc::new(
        LocalWalMetadataStore::open(dir.wal(), IndexUuid::from_bytes([9; 16]), "sh-test")
            .expect("wal"),
    );
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-sh", AeadAlgorithm::Aes256Gcm).expect("kms"));
    engine.set_ml_kms(kms);
    let pattern = format!("^http://{fake_addr}/.*$");
    engine.ml_runtime().set_client_config(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern]).expect("policy"),
        max_retries: 0,
        ..RemoteClientConfig::default()
    });
    engine.set_neural_provider(Arc::new(MlHttpNeuralProvider::new(
        Arc::clone(engine.ml_state()),
        Arc::clone(engine.ml_runtime()),
    )));
    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        NodeHandshakeInfo::default(),
    ));
    let mut cfg = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    if secure {
        engine
            .bootstrap_initial_admin("AdminPass#123")
            .expect("bootstrap");
        cfg = cfg.with_security_mode(quorix_http::HttpSecurityMode::Enforced);
    }
    let mut server = QuorixHttpServer::bind(cfg, breakers()).await.expect("bind");
    if secure {
        server = server.with_security_store(Arc::clone(engine.security_config_store()));
    }
    let addr = server.local_addr();
    (dir, engine, server.start(handler), addr)
}

async fn send(
    addr: SocketAddr,
    auth: Option<&str>,
    method: Method,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let bytes = body
        .map(|v| Bytes::from(serde_json::to_vec(&v).unwrap()))
        .unwrap_or_default();
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header(CONTENT_TYPE, "application/json");
    if let Some(a) = auth {
        builder = builder.header(AUTHORIZATION, HeaderValue::from_str(a).expect("auth hdr"));
    }
    let req = builder.body(FullBytesBody::new(bytes)).expect("req");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let mut body_out = Vec::new();
    let mut b = pin!(resp.into_body());
    while let Some(fr) = std::future::poll_fn(|cx| b.as_mut().poll_frame(cx)).await {
        if let Ok(chunk) = fr.expect("chunk").into_data() {
            body_out.extend_from_slice(&chunk);
        }
    }
    let json = serde_json::from_slice(&body_out).unwrap_or(Value::Null);
    (status, json)
}

fn basic(user: &str, pass: &str) -> String {
    format!(
        "Basic {}",
        quorix_security::base64_encode(format!("{user}:{pass}").as_bytes())
    )
}

async fn setup_hl_and_embed_models(addr: SocketAddr, fake_addr: SocketAddr) -> (String, String) {
    let (st, c) = send(
        addr,
        None,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "hl_conn",
            "version": 1,
            "protocol": "http",
            "credential": { "key": "test" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/hl"),
                "headers": { "Content-Type": "application/json" },
                "request_body": r#"{ "inputs": ${parameters.inputs} }"#
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{c}");
    let cid = c["connector_id"].as_str().unwrap();
    let (st, m) = send(
        addr,
        None,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "hl_model",
            "function_name": "remote",
            "connector_id": cid
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{m}");
    let hl_model = m["model_id"].as_str().unwrap().to_owned();

    let (st, ce) = send(
        addr,
        None,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "emb_conn",
            "version": 1,
            "protocol": "http",
            "credential": { "key": "test" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed"),
                "headers": { "Content-Type": "application/json" },
                "request_body": r#"{ "texts": ${parameters.texts} }"#,
                "pre_process_function": "connector.pre_process.cohere.embedding",
                "post_process_function": "connector.post_process.cohere.embedding"
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{ce}");
    let ecid = ce["connector_id"].as_str().unwrap();
    let (st, me) = send(
        addr,
        None,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "emb_model",
            "function_name": "remote",
            "connector_id": ecid,
            "model_config": {
                "model_type": "TEXT_EMBEDDING",
                "embedding_dimension": 4,
                "framework_type": "SENTENCE_TRANSFORMERS",
                "all_config": "{}",
                "additional_config": { "space_type": "cosinesimil" }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{me}");
    let emb_model = me["model_id"].as_str().unwrap().to_owned();
    (hl_model, emb_model)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_highlight_sentences_batching_options_and_errors() {
    let (fake_addr, fake_state, stop_fake) = start_fake_hl_server().await;
    let (_dir, _engine, server, addr) = start_quorix(false, fake_addr).await;
    let (hl_model, emb_model) = setup_hl_and_embed_models(addr, fake_addr).await;

    let (st, r) = send(
        addr,
        None,
        Method::PUT,
        "/docs",
        Some(json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0, "index.knn": true },
            "mappings": {
                "properties": {
                    "body": { "type": "text" },
                    "title": { "type": "text" },
                    "tag": { "type": "keyword" },
                    "count": { "type": "integer" },
                    "active": { "type": "boolean" },
                    "notes": { "type": "text" },
                    "meta": { "type": "object" },
                    "vec": { "type": "knn_vector", "dimension": 4 },
                    "comments": { "type": "nested", "properties": { "text": { "type": "text" } } }
                }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{r}");

    let docs = [
        (
            "1",
            json!({
                "body": "Intro text. Rust search engine builds fast indices. Weather is sunny.",
                "title": "Rust search guide. Other sentence.",
                "tag": "rust",
                "count": 42,
                "active": true,
                "vec": [0.5, 0.5, 0.0, 0.0],
                "meta": { "k": "v" },
                "comments": [{ "text": "First comment. Rust is fast." }, { "text": "Unrelated." }]
            }),
        ),
        (
            "2",
            json!({
                "body": "Intro 😀 emoji. Rust 😀 works well. Bye.",
                "title": "Unicode rust title. End.",
                "tag": "emoji",
                "vec": [0.5, 0.5, 0.0, 0.0]
            }),
        ),
        (
            "3",
            json!({
                "body": "<b>Bold</b> & rust search. Another sentence.",
                "tag": "html",
                "vec": [0.5, 0.5, 0.0, 0.0]
            }),
        ),
        (
            "4",
            json!({
                "body": "",
                "notes": ["First alpha. Rust rocks.", "Second beta. Plain note."],
                "tag": "arr"
            }),
        ),
        (
            "5",
            json!({ "body": "Trigger __ERR_500__ rust.", "tag": "err500" }),
        ),
        (
            "6",
            json!({ "body": "Trigger __BAD_JSON__ rust.", "tag": "badjson" }),
        ),
        (
            "7",
            json!({ "body": "Trigger __NOT_LIST__ rust.", "tag": "notlist" }),
        ),
        (
            "8",
            json!({ "body": "Trigger __EMPTY_HL__ rust.", "tag": "emptyhl" }),
        ),
        (
            "9",
            json!({ "body": "Trigger __OOB__ rust.", "tag": "oob" }),
        ),
        (
            "10",
            json!({ "body": "Trigger __UNSORTED__ rust.", "tag": "unsorted" }),
        ),
        (
            "11",
            json!({ "body": "Trigger __DUP_START__ rust.", "tag": "dupstart" }),
        ),
        (
            "12",
            json!({ "body": "Trigger __OVERLAP__ rust.", "tag": "overlap" }),
        ),
        (
            "13",
            json!({ "body": "Trigger __NON_NUMERIC__ rust.", "tag": "nonnum" }),
        ),
    ];
    for (id, doc) in docs {
        let (st, _) = send(
            addr,
            None,
            Method::PUT,
            &format!("/docs/_doc/{id}"),
            Some(doc),
        )
        .await;
        assert!(st.is_success(), "{id}: {st}");
    }
    let _ = send(addr, None, Method::POST, "/docs/_refresh", None).await;

    // 1. Multiple fields and hits in a single batched call (no cluster setting needed when batch_inference unset).
    fake_state.reset();
    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "bool": { "must": [{ "match": { "body": "rust" } }], "filter": [{ "terms": { "tag": ["rust", "emoji"] } }] } },
            "highlight": {
                "fields": { "body": { "type": "semantic" }, "title": { "type": "semantic" } },
                "options": { "model_id": hl_model }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    let calls = fake_state.take();
    assert_eq!(calls.len(), 1, "expected 1 batched call, got {calls:?}");
    assert_eq!(calls[0].1["inputs"].as_array().unwrap().len(), 4);
    let hits = resp["hits"]["hits"].as_array().unwrap();
    for h in hits {
        if h["_id"] == "1" {
            assert_eq!(
                h["highlight"]["body"],
                json!([
                    "Intro text. <em>Rust search engine builds fast indices.</em> Weather is sunny."
                ])
            );
            assert_eq!(
                h["highlight"]["title"],
                json!(["<em>Rust search guide.</em> Other sentence."])
            );
        } else if h["_id"] == "2" {
            assert_eq!(
                h["highlight"]["body"],
                json!(["Intro 😀 emoji. <em>Rust 😀 works well.</em> Bye."])
            );
        }
    }

    // 2. max_inference_batch_size splits 4 rows into 2 calls of size 2.
    fake_state.reset();
    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "bool": { "must": [{ "match": { "body": "rust" } }], "filter": [{ "terms": { "tag": ["rust", "emoji"] } }] } },
            "highlight": {
                "fields": { "body": { "type": "semantic" }, "title": { "type": "semantic" } },
                "options": { "model_id": hl_model, "max_inference_batch_size": 2 }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    let calls = fake_state.take();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].1["inputs"].as_array().unwrap().len(), 2);
    assert_eq!(calls[1].1["inputs"].as_array().unwrap().len(), 2);

    // 3. Explicit batch_inference: true requires cluster.search.enabled_system_generated_factories.
    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "match": { "body": "rust" } },
            "highlight": {
                "fields": { "body": { "type": "semantic" } },
                "options": { "model_id": hl_model, "batch_inference": true }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR, "{resp}");
    assert_eq!(resp["error"]["type"], "illegal_state_exception");
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap()
            .contains("semantic-highlighter")
    );

    let (st, _) = send(
        addr,
        None,
        Method::PUT,
        "/_cluster/settings",
        Some(json!({
            "transient": { "cluster.search.enabled_system_generated_factories": ["semantic-highlighter"] }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 4. HTML encoder, custom tags, array field, nested inner_hits with ext.semantic_highlighting_batch, no_match_size, hybrid.
    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "bool": { "must": [{ "match": { "body": "bold" } }], "filter": [{ "term": { "tag": "html" } }] } },
            "highlight": {
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"],
                "fields": { "body": { "type": "semantic", "options": { "encoder": "html" } } },
                "options": { "model_id": hl_model, "batch_inference": true }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    assert_eq!(
        resp["hits"]["hits"][0]["highlight"]["body"],
        json!(["<mark>&lt;b&gt;Bold&lt;/b&gt; &amp; rust search.</mark> Another sentence."])
    );

    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "bool": { "must": [{ "match": { "notes": "rust" } }], "filter": [{ "term": { "tag": "arr" } }] } },
            "highlight": {
                "fields": { "notes": { "type": "semantic" } },
                "options": { "model_id": hl_model, "batch_inference": true }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    assert_eq!(
        resp["hits"]["hits"][0]["highlight"]["notes"],
        json!(["First alpha. <em>Rust rocks.</em>"])
    );

    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "bool": { "must": [{ "match": { "body": "rust" } }], "filter": [{ "term": { "tag": "emptyhl" } }] } },
            "highlight": {
                "fields": { "body": { "type": "semantic", "options": { "no_match_size": 7 } } },
                "options": { "model_id": hl_model }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    assert_eq!(
        resp["hits"]["hits"][0]["highlight"]["body"],
        json!(["Trigger"])
    );

    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": {
                "nested": {
                    "path": "comments",
                    "query": { "match": { "comments.text": "rust" } },
                    "inner_hits": {
                        "highlight": {
                            "fields": { "comments.text": { "type": "semantic" } },
                            "options": { "model_id": hl_model }
                        }
                    }
                }
            },
            "ext": { "semantic_highlighting_batch": true }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    assert_eq!(
        resp["hits"]["hits"][0]["inner_hits"]["comments"]["hits"]["hits"][0]["highlight"]["comments.text"],
        json!(["First comment. <em>Rust is fast.</em>"])
    );

    fake_state.reset();
    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "size": 1,
            "query": {
                "hybrid": {
                    "queries": [
                        { "match": { "body": "rust" } },
                        { "neural": { "vec": { "query_text": "engine", "model_id": emb_model, "k": 1 } } }
                    ]
                }
            },
            "highlight": {
                "fields": { "body": { "type": "semantic" } },
                "options": { "model_id": hl_model, "batch_inference": true }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    let hybrid_calls = fake_state.take();
    let hl_call = hybrid_calls
        .iter()
        .find(|(p, _)| p == "/hl")
        .expect("hl call");
    assert_eq!(hl_call.1["inputs"][0]["question"], "rust engine");

    // 5. Missing, empty, non-string, unknown model_id, and unsupported query errors.
    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "term": { "tag": "rust" } },
            "highlight": { "fields": { "body": { "type": "semantic" } } }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "illegal_argument_exception");

    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "term": { "tag": "rust" } },
            "highlight": { "fields": { "body": { "type": "semantic" } }, "options": { "model_id": 123 } }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(
        resp["error"]["reason"],
        "model_id must be a non-null string, but was Integer"
    );

    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "query": { "term": { "tag": "rust" } },
            "highlight": { "fields": { "body": { "type": "semantic" } }, "options": { "model_id": "no-such" } }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND, "{resp}");
    assert_eq!(resp["error"]["type"], "status_exception");

    let (st, resp) = send(
        addr,
        None,
        Method::POST,
        "/docs/_search",
        Some(json!({
            "size": 1,
            "query": { "match_all": {} },
            "highlight": { "fields": { "body": { "type": "semantic" } }, "options": { "model_id": hl_model } }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(resp["error"]["type"], "illegal_argument_exception");

    // 6. Remote model error shapes and span validation parity.
    for (tag, want_status, want_type) in [
        (
            "err500",
            StatusCode::INTERNAL_SERVER_ERROR,
            "status_exception",
        ),
        (
            "badjson",
            StatusCode::BAD_REQUEST,
            "illegal_argument_exception",
        ),
        (
            "notlist",
            StatusCode::INTERNAL_SERVER_ERROR,
            "illegal_state_exception",
        ),
        ("oob", StatusCode::INTERNAL_SERVER_ERROR, "exception"),
        ("unsorted", StatusCode::INTERNAL_SERVER_ERROR, "exception"),
        ("dupstart", StatusCode::INTERNAL_SERVER_ERROR, "exception"),
        ("overlap", StatusCode::INTERNAL_SERVER_ERROR, "exception"),
        ("nonnum", StatusCode::INTERNAL_SERVER_ERROR, "exception"),
    ] {
        let (st, resp) = send(
            addr,
            None,
            Method::POST,
            "/docs/_search",
            Some(json!({
                "query": { "bool": { "must": [{ "match": { "body": "rust" } }], "filter": [{ "term": { "tag": tag } }] } },
                "highlight": { "fields": { "body": { "type": "semantic" } }, "options": { "model_id": hl_model } }
            })),
        )
        .await;
        assert_eq!(st, want_status, "tag={tag}: {resp}");
        assert_eq!(resp["error"]["type"], want_type, "tag={tag}: {resp}");
    }

    let _ = stop_fake.send(());
    server.shutdown_and_wait().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_highlight_enforces_fls_and_model_group_access() {
    let (fake_addr, fake_state, stop_fake) = start_fake_hl_server().await;
    let (_dir, _engine, server, addr) = start_quorix(true, fake_addr).await;
    let admin = basic("admin", "AdminPass#123");

    // Create alice (private model owner + FLS role hiding `secret`) and bob (no model access).
    let (st, r) = send(
        addr,
        Some(&admin),
        Method::PUT,
        "/_plugins/_security/api/roles/fls_reader",
        Some(json!({
            "cluster_permissions": ["cluster_all"],
            "index_permissions": [{
                "index_patterns": ["sec_docs"],
                "fls": ["~secret"],
                "allowed_actions": ["*"]
            }]
        })),
    )
    .await;
    assert!((200..300).contains(&st.as_u16()), "{r}");
    for user in ["alice", "bob"] {
        let (st, r) = send(
            addr,
            Some(&admin),
            Method::PUT,
            &format!("/_plugins/_security/api/internalusers/{user}"),
            Some(json!({
                "password": format!("{user}-pass"),
                "opendistro_security_roles": ["fls_reader"]
            })),
        )
        .await;
        assert!((200..300).contains(&st.as_u16()), "{r}");
    }
    let alice = basic("alice", "alice-pass");
    let bob = basic("bob", "bob-pass");

    let (st, mg) = send(
        addr,
        Some(&alice),
        Method::POST,
        "/_plugins/_ml/model_groups/_register",
        Some(json!({ "name": "alice-private", "access_mode": "private" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mg}");
    let mg_id = mg["model_group_id"].as_str().unwrap();

    let (st, c) = send(
        addr,
        Some(&alice),
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "alice_hl_conn",
            "version": 1,
            "protocol": "http",
            "credential": { "key": "test" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/hl"),
                "headers": { "Content-Type": "application/json" },
                "request_body": r#"{ "inputs": ${parameters.inputs} }"#
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{c}");
    let cid = c["connector_id"].as_str().unwrap();

    let (st, m) = send(
        addr,
        Some(&alice),
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "alice_hl_model",
            "function_name": "remote",
            "model_group_id": mg_id,
            "connector_id": cid
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{m}");
    let model_id = m["model_id"].as_str().unwrap();

    let (st, _) = send(
        addr,
        Some(&admin),
        Method::PUT,
        "/sec_docs/_doc/1",
        Some(json!({
            "body": "Public note. Rust search is fast.",
            "secret": "Top secret rust password."
        })),
    )
    .await;
    assert!(st.is_success());
    let _ = send(addr, Some(&admin), Method::POST, "/sec_docs/_refresh", None).await;

    // FLS hides `secret`: never sent to remote model, never returned in highlight.
    fake_state.reset();
    let (st, resp) = send(
        addr,
        Some(&alice),
        Method::POST,
        "/sec_docs/_search",
        Some(json!({
            "query": { "match": { "body": "rust" } },
            "highlight": {
                "fields": { "body": { "type": "semantic" }, "secret": { "type": "semantic" } },
                "options": { "model_id": model_id }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    let calls = fake_state.take();
    assert_eq!(calls.len(), 1);
    let sent = serde_json::to_string(&calls[0].1).unwrap();
    assert!(
        !sent.contains("Top secret"),
        "FLS leaked secret to model: {sent}"
    );
    let hl = &resp["hits"]["hits"][0]["highlight"];
    assert!(hl.get("body").is_some(), "{resp}");
    assert!(hl.get("secret").is_none(), "{resp}");

    // Bob cannot invoke Alice's private model group.
    fake_state.reset();
    let (st, resp) = send(
        addr,
        Some(&bob),
        Method::POST,
        "/sec_docs/_search",
        Some(json!({
            "query": { "match": { "body": "rust" } },
            "highlight": {
                "fields": { "body": { "type": "semantic" } },
                "options": { "model_id": model_id }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{resp}");
    assert!(fake_state.take().is_empty());

    let _ = stop_fake.send(());
    server.shutdown_and_wait().await.expect("shutdown");
}
