//! End-to-end integration tests for remote ML connectors wired into `SingleNodeEngine`:
//! dense/sparse inference, Painless and built-in pre/post process functions, SSRF blocking,
//! credential redaction and fail-closed encryption, `_bulk` partial failure isolation,
//! OpenSearch 3.10.1 error parity, permissions, and restart durability.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue, LOCATION};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, ClusterStateDelta, IndexUuid, LocalWalMetadataStore,
    ThreadPoolRegistry,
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
            "quorix-remote-models-{tag}-{}-{n}",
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
struct FakeState {
    calls: Mutex<Vec<(String, Option<String>, Value)>>,
}

fn deterministic_vec(text: &str) -> Vec<f32> {
    if text.contains("alpha") {
        vec![1.0, 0.0, 0.0, 0.0]
    } else if text.contains("beta") {
        vec![0.0, 1.0, 0.0, 0.0]
    } else {
        vec![0.0, 0.0, 1.0, 0.0]
    }
}

fn deterministic_sparse(text: &str) -> Value {
    if text.contains("rust") {
        json!({ "rust": 2.5, "engine": 1.2 })
    } else {
        json!({ "pasta": 3.0, "sauce": 0.9 })
    }
}

async fn start_fake_ml_server() -> (SocketAddr, Arc<FakeState>, tokio::sync::oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fake ml");
    let addr = listener.local_addr().expect("fake addr");
    let state = Arc::new(FakeState::default());
    let state_bg = Arc::clone(&state);
    let (tx, mut rx) = tokio::sync::oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    let st = Arc::clone(&state_bg);
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(move |req: Request<Incoming>| {
                            let st = Arc::clone(&st);
                            async move {
                                let path = req.uri().path().to_owned();
                                let auth = req
                                    .headers()
                                    .get(AUTHORIZATION)
                                    .and_then(|v| v.to_str().ok())
                                    .map(str::to_owned);
                                let raw = read_body(req.into_body()).await;
                                let payload: Value =
                                    serde_json::from_slice(&raw).unwrap_or(Value::Null);
                                st.calls
                                    .lock()
                                    .unwrap()
                                    .push((path.clone(), auth, payload.clone()));

                                if path == "/redirect" {
                                    return Ok::<_, std::convert::Infallible>(
                                        Response::builder()
                                            .status(StatusCode::FOUND)
                                            .header(LOCATION, "http://127.0.0.1:1/never")
                                            .body(FullBytesBody::new(Bytes::new()))
                                            .unwrap(),
                                    );
                                }

                                let texts: Vec<String> = payload
                                    .get("texts")
                                    .or_else(|| payload.get("input"))
                                    .and_then(Value::as_array)
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(Value::as_str)
                                            .map(str::to_owned)
                                            .collect()
                                    })
                                    .unwrap_or_default();

                                if texts.iter().any(|t| t.contains("__FAIL_500__")) {
                                    let body = r#"{"error":"boom","echo":"sk-secret-xyz"}"#;
                                    return Ok(Response::builder()
                                        .status(StatusCode::INTERNAL_SERVER_ERROR)
                                        .header(CONTENT_TYPE, "application/json")
                                        .body(FullBytesBody::new(Bytes::from_static(
                                            body.as_bytes(),
                                        )))
                                        .unwrap());
                                }
                                if texts.iter().any(|t| t.contains("__BAD_JSON__")) {
                                    return Ok(Response::builder()
                                        .status(StatusCode::OK)
                                        .header(CONTENT_TYPE, "application/json")
                                        .body(FullBytesBody::new(Bytes::from_static(
                                            b"not valid json",
                                        )))
                                        .unwrap());
                                }
                                if texts.iter().any(|t| t.contains("__EMPTY__")) {
                                    return Ok(Response::builder()
                                        .status(StatusCode::OK)
                                        .header(CONTENT_TYPE, "application/json")
                                        .body(FullBytesBody::new(Bytes::from_static(
                                            br#"{"embeddings":[]}"#,
                                        )))
                                        .unwrap());
                                }
                                if texts.iter().any(|t| t.contains("__WRONG_DIM__")) {
                                    return Ok(Response::builder()
                                        .status(StatusCode::OK)
                                        .header(CONTENT_TYPE, "application/json")
                                        .body(FullBytesBody::new(Bytes::from_static(
                                            br#"{"embeddings":[[0.1,0.2]]}"#,
                                        )))
                                        .unwrap());
                                }

                                let out = match path.as_str() {
                                    "/embed" => {
                                        let vecs: Vec<Vec<f32>> =
                                            texts.iter().map(|t| deterministic_vec(t)).collect();
                                        json!({ "embeddings": vecs })
                                    }
                                    "/sparse" => {
                                        let maps: Vec<Value> = texts
                                            .iter()
                                            .map(|t| deterministic_sparse(t))
                                            .collect();
                                        json!({ "responses": maps })
                                    }
                                    "/multimodal" => {
                                        let txt = payload
                                            .get("text")
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        json!({ "embeddings": [deterministic_vec(txt)] })
                                    }
                                    "/rerank" => {
                                        let docs = payload
                                            .get("documents")
                                            .and_then(Value::as_array)
                                            .cloned()
                                            .unwrap_or_default();
                                        let results: Vec<Value> = docs
                                            .iter()
                                            .enumerate()
                                            .map(|(i, d)| {
                                                let s = if d
                                                    .as_str()
                                                    .is_some_and(|t| t.contains("winner"))
                                                {
                                                    0.99
                                                } else {
                                                    0.1
                                                };
                                                json!({ "index": i, "relevance_score": s })
                                            })
                                            .collect();
                                        json!({ "results": results })
                                    }
                                    _ => json!({ "error": "unknown path" }),
                                };
                                let bytes = serde_json::to_vec(&out).unwrap();
                                Ok(Response::builder()
                                    .status(StatusCode::OK)
                                    .header(CONTENT_TYPE, "application/json")
                                    .body(FullBytesBody::new(Bytes::from(bytes)))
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
        let frame = frame_res.expect("body frame");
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

fn open_engine_with_wal(
    wal_path: &std::path::Path,
    kms: Option<Arc<dyn KeyEncryptionProvider>>,
) -> Arc<SingleNodeEngine> {
    let store = Arc::new(
        LocalWalMetadataStore::open(
            wal_path,
            IndexUuid::from_bytes([7; 16]),
            "remote-models-test",
        )
        .expect("open wal"),
    );
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    if let Some(k) = kms {
        engine.set_ml_kms(k);
    }
    engine.set_neural_provider(Arc::new(MlHttpNeuralProvider::new(
        Arc::clone(engine.ml_state()),
        Arc::clone(engine.ml_runtime()),
    )));
    engine
}

async fn start_quorix(engine: Arc<SingleNodeEngine>) -> (ServerHandle, SocketAddr) {
    let handler = Arc::new(UnifiedHttpHandler::new(
        engine,
        NodeHandshakeInfo::default(),
    ));
    let cfg = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let server = QuorixHttpServer::bind(cfg, breakers())
        .await
        .expect("bind quorix");
    let addr = server.local_addr();
    (server.start(handler), addr)
}

async fn send_raw(
    addr: SocketAddr,
    method: Method,
    path: &str,
    raw_body: Bytes,
    content_type: &str,
) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut builder = Request::builder().method(method).uri(path);
    if !raw_body.is_empty() {
        builder = builder.header(CONTENT_TYPE, HeaderValue::from_str(content_type).unwrap());
    }
    let req = builder.body(FullBytesBody::new(raw_body)).expect("req");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let bytes = read_body(resp.into_body()).await;
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, val)
}

async fn send_json(
    addr: SocketAddr,
    method: Method,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let raw = body
        .map(|v| Bytes::from(serde_json::to_vec(&v).unwrap()))
        .unwrap_or_default();
    send_raw(addr, method, path, raw, "application/json").await
}

fn enable_loopback(engine: &SingleNodeEngine, fake_addr: SocketAddr) {
    let pat = format!(r"^http://127\.0\.0\.1:{}/.*$", fake_addr.port());
    engine.ml_runtime().set_client_config(RemoteClientConfig {
        max_retries: 0,
        retry_on_timeout: false,
        ssrf_policy: SsrfPolicy::from_patterns([pat])
            .expect("pattern")
            .with_private_ip_enabled(true),
        ..RemoteClientConfig::default()
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remote_models_happy_path_errors_redaction_and_restart() {
    let (fake_addr, fake_state, fake_stop) = start_fake_ml_server().await;
    let dir = TempDir::new("e2e");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));

    let (dense_model_id, sparse_model_id, conn_id) = {
        let engine = open_engine_with_wal(&dir.wal(), Some(Arc::clone(&kms)));
        enable_loopback(&engine, fake_addr);
        let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

        // 1. Missing / empty credential returns OpenSearch 3.10.1 exact 400.
        let (st, err) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(json!({
                "name": "no-cred",
                "version": 1,
                "protocol": "http",
                "actions": [{
                    "action_type": "predict",
                    "method": "POST",
                    "url": format!("http://{fake_addr}/embed"),
                }]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(err["error"]["type"], "illegal_argument_exception");
        assert_eq!(
            err["error"]["reason"],
            "Connector credential is null or empty list"
        );

        // 2. Create dense connector with built-in Cohere pre/post functions.
        let (st, c_dense) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(json!({
                "name": "dense-conn",
                "version": 1,
                "protocol": "http",
                "parameters": {},
                "credential": { "api_key": "sk-secret-xyz" },
                "actions": [{
                    "action_type": "predict",
                    "method": "POST",
                    "url": format!("http://{fake_addr}/embed"),
                    "headers": {
                        "Content-Type": "application/json",
                        "Authorization": "Bearer ${credential.api_key}"
                    },
                    "request_body": "{ \"texts\": ${parameters.texts} }",
                    "pre_process_function": "connector.pre_process.cohere.embedding",
                    "post_process_function": "connector.post_process.cohere.embedding"
                }]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "dense conn: {c_dense}");
        let conn_id = c_dense["connector_id"].as_str().unwrap().to_owned();

        // Credential must never appear in GET, _search, or persisted cluster state.
        let (st, g_conn) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/connectors/{conn_id}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!g_conn.to_string().contains("sk-secret-xyz"));
        assert!(g_conn.get("encrypted_credentials").is_none());
        let persisted = engine
            .metadata_store()
            .current_state()
            .custom_value("ml_state", "all")
            .expect("persisted ml_state")
            .to_owned();
        assert!(!persisted.contains("sk-secret-xyz"));
        assert!(persisted.contains("encrypted_credentials"));

        // 3. Register dense remote model (lowercase "remote" auto-deploys).
        let (st, m_dense) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=true",
            Some(json!({
                "name": "dense-model",
                "function_name": "remote",
                "connector_id": conn_id,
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
        assert_eq!(st, StatusCode::OK, "dense model: {m_dense}");
        let dm = m_dense["model_id"].as_str().unwrap().to_owned();

        // 4. Create sparse connector using Painless pre/post functions.
        let sparse_pre = r#"
            def docs = params.text_docs;
            def sb = new StringBuilder();
            sb.append('{"parameters":{"texts":[');
            for (int i = 0; i < docs.size(); i++) {
                if (i > 0) sb.append(',');
                String s = docs.get(i).toString().replace("\\", "\\\\").replace("\"", "\\\"");
                sb.append('"').append(s).append('"');
            }
            sb.append(']}}');
            return sb.toString();
        "#;
        let sparse_post = r#"
            def sb = new StringBuilder();
            sb.append('{"name":"response","dataAsMap":{"response":[');
            for (int i = 0; i < params.responses.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append('{');
                boolean first = true;
                for (def e : params.responses.get(i).entrySet()) {
                    if (!first) sb.append(',');
                    first = false;
                    sb.append('"').append(e.getKey()).append('":').append(e.getValue());
                }
                sb.append('}');
            }
            sb.append(']}}');
            return sb.toString();
        "#;
        let (st, c_sparse) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(json!({
                "name": "sparse-conn",
                "version": 1,
                "protocol": "http",
                "credential": { "api_key": "sk-sparse" },
                "actions": [{
                    "action_type": "predict",
                    "method": "POST",
                    "url": format!("http://{fake_addr}/sparse"),
                    "headers": { "Content-Type": "application/json" },
                    "request_body": "{ \"texts\": ${parameters.texts} }",
                    "pre_process_function": sparse_pre,
                    "post_process_function": sparse_post
                }]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "sparse conn: {c_sparse}");
        let sc = c_sparse["connector_id"].as_str().unwrap().to_owned();

        let (st, m_sparse) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=true",
            Some(json!({
                "name": "sparse-model",
                "function_name": "remote",
                "connector_id": sc,
                "model_config": {
                    "model_type": "SPARSE_ENCODING",
                    "framework_type": "HUGGINGFACE_TRANSFORMERS",
                    "all_config": "{}"
                }
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "sparse model: {m_sparse}");
        let sm = m_sparse["model_id"].as_str().unwrap().to_owned();

        // 5. Direct _predict for dense & sparse.
        let (st, pd) = send_json(
            addr,
            Method::POST,
            &format!("/_plugins/_ml/models/{dm}/_predict"),
            Some(json!({ "text_docs": ["alpha doc"] })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "dense predict: {pd}");
        assert_eq!(
            pd["inference_results"][0]["output"][0]["data"],
            json!([1.0, 0.0, 0.0, 0.0])
        );
        // Verify credential was decrypted and sent in Authorization header.
        let saw_auth = fake_state
            .calls
            .lock()
            .unwrap()
            .iter()
            .any(|(p, a, _)| p == "/embed" && a.as_deref() == Some("Bearer sk-secret-xyz"));
        assert!(saw_auth, "expected Authorization header on fake server");

        let (st, ps) = send_json(
            addr,
            Method::POST,
            &format!("/_plugins/_ml/models/{sm}/_predict"),
            Some(json!({ "text_docs": ["rust search"] })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "sparse predict: {ps}");
        assert_eq!(
            ps["inference_results"][0]["output"][0]["dataAsMap"]["response"][0]["rust"],
            json!(2.5)
        );

        // 6. Semantic index (dense + sparse) + neural search.
        let (st, _) = send_json(
            addr,
            Method::PUT,
            "/sem_d",
            Some(json!({
                "settings": { "index": { "knn": true } },
                "mappings": { "properties": { "passage": { "type": "semantic", "model_id": dm } } }
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        let (st, _) = send_json(
            addr,
            Method::PUT,
            "/sem_d/_doc/1?refresh=true",
            Some(json!({ "passage": "alpha systems" })),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED);
        let (st, g1) = send_json(addr, Method::GET, "/sem_d/_doc/1", None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            g1["_source"]["passage_semantic_info"]["embedding"],
            json!([1.0, 0.0, 0.0, 0.0])
        );

        let (st, sr) = send_json(
            addr,
            Method::POST,
            "/sem_d/_search",
            Some(json!({
                "query": { "neural": { "passage": { "query_text": "alpha query", "k": 1 } } }
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "dense neural search: {sr}");
        assert_eq!(sr["hits"]["hits"][0]["_id"], "1");

        // 7. Error parity: 500 (with secret redacted), bad JSON, empty, wrong dim.
        let (st, e500) = send_json(
            addr,
            Method::PUT,
            "/sem_d/_doc/e500",
            Some(json!({ "passage": "__FAIL_500__" })),
        )
        .await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(e500["error"]["type"], "status_exception");
        assert!(
            !e500.to_string().contains("sk-secret-xyz"),
            "error leaked credential: {e500}"
        );
        assert!(e500.to_string().contains("[REDACTED]"));

        let (st, ebad) = send_json(
            addr,
            Method::PUT,
            "/sem_d/_doc/ebad",
            Some(json!({ "passage": "__BAD_JSON__" })),
        )
        .await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(ebad["error"]["type"], "m_l_exception");
        assert_eq!(
            ebad["error"]["caused_by"]["type"],
            "path_not_found_exception"
        );

        let (st, eempty) = send_json(
            addr,
            Method::PUT,
            "/sem_d/_doc/eempty",
            Some(json!({ "passage": "__EMPTY__" })),
        )
        .await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(eempty["error"]["type"], "null_pointer_exception");

        let (st, ewrong) = send_json(
            addr,
            Method::PUT,
            "/sem_d/_doc/ewrong",
            Some(json!({ "passage": "__WRONG_DIM__" })),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(ewrong["error"]["type"], "mapper_parsing_exception");

        // 8. _bulk partial failure isolation.
        let bulk_ndjson = concat!(
            r#"{"index":{"_index":"sem_d","_id":"ok1"}}"#,
            "\n",
            r#"{"passage":"beta ok"}"#,
            "\n",
            r#"{"index":{"_index":"sem_d","_id":"bad1"}}"#,
            "\n",
            r#"{"passage":"__FAIL_500__"}"#,
            "\n"
        );
        let (st, bulk_resp) = send_raw(
            addr,
            Method::POST,
            "/_bulk?refresh=true",
            Bytes::from_static(bulk_ndjson.as_bytes()),
            "application/x-ndjson",
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(bulk_resp["errors"], json!(true));
        assert_eq!(bulk_resp["items"][0]["index"]["status"], json!(201));
        assert_eq!(bulk_resp["items"][1]["index"]["status"], json!(500));

        // 9. Multimodal + rerank processors over remote connector.
        let (st, c_mm) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(json!({
                "name": "mm-conn",
                "version": 1,
                "protocol": "http",
                "credential": { "api_key": "k" },
                "actions": [{
                    "action_type": "predict",
                    "method": "POST",
                    "url": format!("http://{fake_addr}/multimodal"),
                    "request_body": "{\"text\":\"${parameters.text}\"}"
                }]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let (_, m_mm) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=true",
            Some(json!({
                "name": "mm-model",
                "function_name": "remote",
                "connector_id": c_mm["connector_id"],
                "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
            })),
        )
        .await;
        let mm_id = m_mm["model_id"].as_str().unwrap().to_owned();

        let (st, _) = send_json(
            addr,
            Method::PUT,
            "/_ingest/pipeline/p_mm",
            Some(json!({
                "processors": [{
                    "text_image_embedding": {
                        "model_id": mm_id,
                        "embedding": "vec",
                        "field_map": { "text": "caption" }
                    }
                }]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let (st, _) = send_json(
            addr,
            Method::PUT,
            "/mm_idx/_doc/1?pipeline=p_mm&refresh=true",
            Some(json!({ "caption": "alpha picture" })),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED);
        let (_, gmm) = send_json(addr, Method::GET, "/mm_idx/_doc/1", None).await;
        assert_eq!(gmm["_source"]["vec"], json!([1.0, 0.0, 0.0, 0.0]));

        let (st, c_rr) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(json!({
                "name": "rr-conn",
                "version": 1,
                "protocol": "http",
                "credential": { "api_key": "k" },
                "actions": [{
                    "action_type": "predict",
                    "method": "POST",
                    "url": format!("http://{fake_addr}/rerank"),
                    "request_body": "{\"query\":\"${parameters.query}\",\"documents\":${parameters.documents}}",
                    "pre_process_function": "connector.pre_process.cohere.rerank",
                    "post_process_function": "connector.post_process.cohere.rerank"
                }]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let (_, m_rr) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=true",
            Some(json!({
                "name": "rr-model",
                "function_name": "remote",
                "connector_id": c_rr["connector_id"],
                "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
            })),
        )
        .await;
        let rr_id = m_rr["model_id"].as_str().unwrap().to_owned();
        let (st, _) = send_json(
            addr,
            Method::PUT,
            "/_search/pipeline/p_rr",
            Some(json!({
                "response_processors": [{
                    "rerank": {
                        "ml_opensearch": { "model_id": rr_id },
                        "context": { "document_fields": ["text"] }
                    }
                }]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let _ = send_json(
            addr,
            Method::PUT,
            "/rr_idx/_doc/1",
            Some(json!({ "text": "boring doc" })),
        )
        .await;
        let _ = send_json(
            addr,
            Method::PUT,
            "/rr_idx/_doc/2?refresh=true",
            Some(json!({ "text": "the winner doc" })),
        )
        .await;
        let (st, rsr) = send_json(
            addr,
            Method::POST,
            "/rr_idx/_search?search_pipeline=p_rr",
            Some(json!({
                "query": { "match": { "text": "doc" } },
                "ext": { "rerank": { "query_context": { "query_text": "doc" } } }
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "rerank search: {rsr}");
        assert_eq!(rsr["hits"]["hits"][0]["_id"], "2");

        srv.shutdown_handle().shutdown();
        (dm, sm, conn_id)
    };

    // 10. Reopen WAL from disk with the same KMS: models and encrypted connector survive and work.
    {
        let engine = open_engine_with_wal(&dir.wal(), Some(Arc::clone(&kms)));
        enable_loopback(&engine, fake_addr);
        let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

        let (st, gc) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/connectors/{conn_id}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(!gc.to_string().contains("sk-secret-xyz"));

        let (st, pd) = send_json(
            addr,
            Method::POST,
            &format!("/_plugins/_ml/models/{dense_model_id}/_predict"),
            Some(json!({ "text_docs": ["beta after restart"] })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "post-restart dense predict: {pd}");
        assert_eq!(
            pd["inference_results"][0]["output"][0]["data"],
            json!([0.0, 1.0, 0.0, 0.0])
        );

        let (st, ps) = send_json(
            addr,
            Method::POST,
            &format!("/_plugins/_ml/models/{sparse_model_id}/_predict"),
            Some(json!({ "text_docs": ["rust after restart"] })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "post-restart sparse predict: {ps}");

        srv.shutdown_handle().shutdown();
    }

    let _ = fake_stop.send(());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ssrf_defaults_redirects_and_missing_kms_fail_closed() {
    let (fake_addr, _fake_state, fake_stop) = start_fake_ml_server().await;
    let engine = quorix_http::new_engine().expect("engine");
    engine.set_neural_provider(Arc::new(MlHttpNeuralProvider::new(
        Arc::clone(engine.ml_state()),
        Arc::clone(engine.ml_runtime()),
    )));
    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

    // 1. Default policy rejects private/untrusted endpoint regex.
    let (st, err) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "blocked-local",
            "version": 1,
            "protocol": "http",
            "credential": { "api_key": "k" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed")
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(
        err["error"]["reason"],
        "Connector URL is not matching the trusted connector endpoint regex"
    );

    // 2. Even if regex matches private IP, private_ip_enabled defaults to false.
    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/_cluster/settings",
        Some(json!({
            "transient": {
                "plugins.ml_commons.trusted_connector_endpoints_regex": ["^http://.*$"]
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _err) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "blocked-priv",
            "version": 1,
            "protocol": "http",
            "credential": { "api_key": "k" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed")
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // 3. Node-local keystore settings cannot be set via cluster settings.
    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/_cluster/settings",
        Some(json!({
            "persistent": { "plugins.ml_commons.keystore_path": "/tmp/evil" }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 4. Without KMS, storing connector credentials fails closed (never plaintext).
    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/_cluster/settings",
        Some(json!({
            "transient": { "plugins.ml_commons.connector.private_ip_enabled": true }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, no_kms_err) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "no-kms-conn",
            "version": 1,
            "protocol": "http",
            "credential": { "api_key": "must-not-store" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed")
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(!no_kms_err.to_string().contains("must-not-store"));

    // 5. Redirects are not followed when private_ip_enabled=true and KMS is installed.
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-r", AeadAlgorithm::Aes256Gcm).expect("kms"));
    engine.set_ml_kms(kms);
    let (st, cr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "redir-conn",
            "version": 1,
            "protocol": "http",
            "credential": { "api_key": "k" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/redirect")
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (_, mr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "redir-model",
            "function_name": "remote",
            "connector_id": cr["connector_id"],
            "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
        })),
    )
    .await;
    let (st, redir_err) = send_json(
        addr,
        Method::POST,
        &format!(
            "/_plugins/_ml/models/{}/_predict",
            mr["model_id"].as_str().unwrap()
        ),
        Some(json!({ "text_docs": ["hi"] })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(
        redir_err.to_string().contains("redirect"),
        "expected redirect refusal: {redir_err}"
    );

    srv.shutdown_handle().shutdown();
    let _ = fake_stop.send(());
}

#[tokio::test]
async fn legacy_plaintext_connector_state_opens_and_strips_credential() {
    let dir = TempDir::new("legacy");
    {
        let store =
            LocalWalMetadataStore::open(dir.wal(), IndexUuid::from_bytes([8; 16]), "legacy-ml")
                .expect("wal");
        let legacy_json = json!({
            "seq": 2,
            "model_groups": {},
            "models": {},
            "chunks": {},
            "connectors": {
                "conn-000001": {
                    "connector_id": "conn-000001",
                    "name": "old-conn",
                    "version": "1",
                    "protocol": "http",
                    "credential": { "api_key": "legacy-secret-123" },
                    "actions": [{
                        "action_type": "predict",
                        "method": "POST",
                        "url": "https://api.openai.com/v1/embeddings"
                    }]
                }
            },
            "controllers": {},
            "tasks": {},
            "agents": {},
            "memories": {},
            "messages": {},
            "traces": {},
            "memory_containers": {},
            "agentic_memories": {}
        })
        .to_string();
        store
            .apply_delta_sync(ClusterStateDelta::PutCustom {
                kind: "ml_state".to_owned(),
                id: "all".to_owned(),
                value: legacy_json,
            })
            .expect("put legacy");
    }

    let engine = open_engine_with_wal(&dir.wal(), None);
    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;
    let (st, got) = send_json(
        addr,
        Method::GET,
        "/_plugins/_ml/connectors/conn-000001",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(!got.to_string().contains("legacy-secret-123"));
    assert!(got.get("credential").is_none());
    let wal_bytes = std::fs::read(dir.wal()).expect("read scrubbed wal");
    assert!(
        !wal_bytes
            .windows(b"legacy-secret-123".len())
            .any(|w| w == b"legacy-secret-123"),
        "legacy plaintext remained in metadata.qwal after startup scrub"
    );
    srv.shutdown_handle().shutdown();
}

#[tokio::test]
async fn ml_group_and_connector_access_enforced_across_models_and_predict() {
    let dir = TempDir::new("rbac");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let engine = open_engine_with_wal(&dir.wal(), Some(kms));
    engine.ml_runtime().set_client_config(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([r"https://api\.openai\.com/.*"])
            .expect("policy"),
        ..RemoteClientConfig::default()
    });
    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

    let send_as = |method: Method, path: &str, user: &str, roles: &str, body: Option<Value>| {
        let mut req_builder = Request::builder()
            .method(method)
            .uri(format!("http://{addr}{path}"))
            .header("content-type", "application/json")
            .header("x-quorix-user", user)
            .header("x-quorix-roles", roles);
        if user == "bob" {
            req_builder = req_builder.header("x-quorix-backend-roles", "other-team");
        } else {
            req_builder = req_builder.header("x-quorix-backend-roles", "ml-team");
        }
        let payload = body.map_or_else(Bytes::new, |v| Bytes::from(v.to_string()));
        let req = req_builder.body(FullBytesBody::new(payload)).expect("req");
        async move {
            let stream = TcpStream::connect(addr).await.expect("connect");
            let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
                .await
                .expect("handshake");
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let resp = sender.send_request(req).await.expect("send");
            let status = resp.status();
            let body_bytes = read_body(resp.into_body()).await;
            let json: Value = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);
            (status, json)
        }
    };

    // Uppercase PRIVATE must not fail open to public.
    let (st, mg) = send_as(
        Method::POST,
        "/_plugins/_ml/model_groups/_register",
        "alice",
        "ml_user",
        Some(json!({ "name": "secret-group", "access_mode": "PRIVATE" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mg}");
    let mg_id = mg["model_group_id"].as_str().expect("mg_id");

    let (st, conn) = send_as(
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        "alice",
        "ml_user",
        Some(json!({
            "name": "alice-conn",
            "version": 1,
            "protocol": "http",
            "access_mode": "PRIVATE",
            "credential": { "api_key": "alice-key" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": "https://api.openai.com/v1/embeddings"
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{conn}");
    let cid = conn["connector_id"].as_str().expect("cid");

    let (st, model) = send_as(
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        "alice",
        "ml_user",
        Some(json!({
            "name": "alice-model",
            "function_name": "REMOTE",
            "model_group_id": mg_id,
            "connector_id": cid,
            "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{model}");
    let mid = model["model_id"].as_str().expect("mid");

    // Bob must be blocked from connector, model, profile, register-with-alice-connector, and predict.
    for (method, path, payload) in [
        (Method::GET, format!("/_plugins/_ml/connectors/{cid}"), None),
        (Method::GET, format!("/_plugins/_ml/models/{mid}"), None),
        (
            Method::GET,
            format!("/_plugins/_ml/profile/models/{mid}"),
            None,
        ),
        (
            Method::POST,
            format!("/_plugins/_ml/models/{mid}/_predict"),
            Some(json!({ "text_docs": ["hi"] })),
        ),
        (
            Method::POST,
            format!("/_plugins/_ml/_predict/remote/{mid}"),
            Some(json!({ "text_docs": ["hi"] })),
        ),
        (
            Method::POST,
            "/_plugins/_ml/models/_register".to_owned(),
            Some(json!({
                "name": "bob-hijack",
                "function_name": "REMOTE",
                "connector_id": cid
            })),
        ),
        (
            Method::POST,
            "/_plugins/_ml/models/_register".to_owned(),
            Some(json!({
                "name": "bob-group-hijack",
                "function_name": "REMOTE",
                "model_group_id": mg_id
            })),
        ),
    ] {
        let (st, resp) = send_as(method.clone(), &path, "bob", "ml_user", payload).await;
        assert_eq!(
            st,
            StatusCode::FORBIDDEN,
            "bob should get 403 on {method} {path}, got {st}: {resp}"
        );
    }

    let (st, search_models) = send_as(
        Method::POST,
        "/_plugins/_ml/models/_search",
        "bob",
        "ml_user",
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(search_models["hits"]["total"]["value"], 0);

    let (st, search_conns) = send_as(
        Method::POST,
        "/_plugins/_ml/connectors/_search",
        "bob",
        "ml_user",
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(search_conns["hits"]["total"]["value"], 0);

    srv.shutdown_handle().shutdown();
}

#[tokio::test]
async fn ml_runtime_empty_allowlist_fails_closed_and_preserves_client_state() {
    let dir = TempDir::new("settings");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let engine = open_engine_with_wal(&dir.wal(), Some(kms));
    let client_before = engine.ml_runtime().client();
    engine
        .ml_runtime()
        .apply_node_defaults(
            quorix_http::ml_runtime::MlNodeDefaults {
                trusted_connector_endpoints_regex: Some(Vec::new()),
                ..Default::default()
            },
            &quorix_http::engine::ClusterSettings::default(),
        )
        .expect("apply empty allowlist");
    assert!(
        engine
            .ml_runtime()
            .ssrf_policy()
            .validate_url("https://api.openai.com/v1/embeddings")
            .is_err()
    );
    assert!(
        client_before.shares_state_with(&engine.ml_runtime().client()),
        "updating ml_commons settings must preserve shared semaphore and circuit breaker"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn async_predict_dispatch_works_on_current_thread_runtime() {
    let (fake_addr, _fake_state, fake_stop) = start_fake_ml_server().await;
    let dir = TempDir::new("ct-predict");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let engine = open_engine_with_wal(&dir.wal(), Some(kms));
    let pattern = format!("^http://{fake_addr}/.*$");
    engine.ml_runtime().set_client_config(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern]).expect("policy"),
        ..RemoteClientConfig::default()
    });
    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

    let (st, cr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "ct-conn",
            "version": 1,
            "protocol": "http",
            "credential": { "api_key": "k" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/v1/embeddings"),
                "request_body": "{\"texts\": ${parameters.texts}}"
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{cr}");
    let (st, mr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "ct-model",
            "function_name": "remote",
            "connector_id": cr["connector_id"],
            "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mr}");
    let (st, pr) = send_json(
        addr,
        Method::POST,
        &format!(
            "/_plugins/_ml/models/{}/_predict",
            mr["model_id"].as_str().unwrap()
        ),
        Some(json!({ "text_docs": ["hello"] })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{pr}");
    srv.shutdown_handle().shutdown();
    let _ = fake_stop.send(());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sync_waiter_cap_returns_429_without_blocking_normal_ops() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind gated ml");
    let fake_addr = listener.local_addr().expect("gated addr");
    let (entered_tx, mut entered_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    let entered_tx = entered_tx.clone();
                    let release_rx = release_rx.clone();
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(move |req: Request<Incoming>| {
                            let entered_tx = entered_tx.clone();
                            let mut release_rx = release_rx.clone();
                            async move {
                                let _ = read_body(req.into_body()).await;
                                let _ = entered_tx.send(());
                                while !*release_rx.borrow() {
                                    if release_rx.changed().await.is_err() {
                                        break;
                                    }
                                }
                                let body = serde_json::to_vec(
                                    &json!({ "embeddings": [[1.0, 0.0, 0.0, 0.0]] }),
                                )
                                .unwrap();
                                Ok::<_, std::convert::Infallible>(
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .header(CONTENT_TYPE, "application/json")
                                        .body(FullBytesBody::new(Bytes::from(body)))
                                        .unwrap(),
                                )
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

    let dir = TempDir::new("sync-waiters");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let engine = open_engine_with_wal(&dir.wal(), Some(kms));
    enable_loopback(&engine, fake_addr);
    engine.ml_runtime().set_max_sync_waiters(2);
    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

    let (st, cr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "gated-conn",
            "version": 1,
            "protocol": "http",
            "credential": { "api_key": "k" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed"),
                "request_body": "{\"texts\": ${parameters.texts}}"
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{cr}");
    let (st, mr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "gated-model",
            "function_name": "remote",
            "connector_id": cr["connector_id"],
            "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mr}");
    let mid = mr["model_id"].as_str().unwrap().to_owned();

    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/docs",
        Some(json!({
            "settings": { "index": { "knn": true } },
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "emb": { "type": "knn_vector", "dimension": 4 }
                }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/docs/_doc/1?refresh=true",
        Some(json!({ "title": "first", "emb": [1.0, 0.0, 0.0, 0.0] })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);

    let neural_body = json!({
        "query": {
            "neural": {
                "emb": { "query_text": "hello", "model_id": mid, "k": 1 }
            }
        }
    });
    let q1 = tokio::spawn(send_json(
        addr,
        Method::POST,
        "/docs/_search",
        Some(neural_body.clone()),
    ));
    let q2 = tokio::spawn(send_json(
        addr,
        Method::POST,
        "/docs/_search",
        Some(neural_body.clone()),
    ));
    assert!(entered_rx.recv().await.is_some());
    assert!(entered_rx.recv().await.is_some());

    // Both sync waiter slots are occupied: normal search and write still succeed.
    let (st, normal_search) = send_json(
        addr,
        Method::POST,
        "/docs/_search",
        Some(json!({ "query": { "match_all": {} } })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{normal_search}");
    let (st, normal_write) = send_json(
        addr,
        Method::PUT,
        "/docs/_doc/2?refresh=true",
        Some(json!({ "title": "second", "emb": [0.0, 1.0, 0.0, 0.0] })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "{normal_write}");

    // Third neural query must fail immediately with HTTP 429.
    let (st, throttled) = send_json(
        addr,
        Method::POST,
        "/docs/_search",
        Some(neural_body.clone()),
    )
    .await;
    assert_eq!(st, StatusCode::TOO_MANY_REQUESTS, "{throttled}");

    let _ = release_tx.send(true);
    let (st1, r1) = q1.await.expect("q1");
    let (st2, r2) = q2.await.expect("q2");
    assert_eq!(st1, StatusCode::OK, "{r1}");
    assert_eq!(st2, StatusCode::OK, "{r2}");

    let (st3, r3) = send_json(addr, Method::POST, "/docs/_search", Some(neural_body)).await;
    assert_eq!(st3, StatusCode::OK, "{r3}");

    srv.shutdown_handle().shutdown();
    let _ = stop_tx.send(());
}

#[tokio::test]
async fn rolling_upgrade_blocks_connector_credentials_and_legacy_drop_message_is_clear() {
    let dir = TempDir::new("rolling-upgrade");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let engine = open_engine_with_wal(&dir.wal(), Some(kms));
    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

    let conn_body = json!({
        "name": "upgrade-conn",
        "version": 1,
        "protocol": "http",
        "credential": { "api_key": "initial-key" },
        "actions": [{
            "action_type": "predict",
            "method": "POST",
            "url": "https://api.openai.com/v1/embeddings"
        }]
    });
    engine.ml_runtime().set_client_config(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([r"^https://api\.openai\.com/.*$"])
            .expect("policy"),
        ..RemoteClientConfig::default()
    });
    let (st, created) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(conn_body.clone()),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{created}");
    let cid = created["connector_id"].as_str().unwrap().to_owned();

    // Add a node lacking the encrypted-ML-credentials attribute (1.0.7) and a 1.0.8 node.
    // Both stay at placement_version = HISTORY_PLACEMENT_VERSION (4).
    for (raft_id, name, supports_ml_enc) in [(1, "node-old", false), (2, "node-new", true)] {
        let mut attributes = std::collections::BTreeMap::new();
        if supports_ml_enc {
            attributes.insert(
                quorix_common::ML_ENCRYPTED_CREDENTIALS_ATTR.to_owned(),
                "true".to_owned(),
            );
        }
        engine
            .metadata_store()
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: quorix_common::ClusterNode {
                    id: quorix_common::NodeId::new(name).expect("node id"),
                    raft_id,
                    name: name.to_owned(),
                    control_addr: format!("{name}:9301"),
                    data_addr: format!("{name}:9300"),
                    http_addr: format!("{name}:9200"),
                    roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
                    version: "1".to_owned(),
                    attributes,
                    present: true,
                    placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                    process_id: String::new(),
                },
            })
            .expect("join node");
    }
    assert!(
        engine.metadata_store().current_state().placement_version
            <= quorix_common::HISTORY_PLACEMENT_VERSION
    );

    let (st, refused_create) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(conn_body),
    )
    .await;
    assert_ne!(st, StatusCode::OK, "{refused_create}");
    assert!(
        refused_create
            .to_string()
            .contains(quorix_common::ML_ENCRYPTED_CREDENTIALS_ATTR),
        "{refused_create}"
    );

    let (st, refused_update) = send_json(
        addr,
        Method::PUT,
        &format!("/_plugins/_ml/connectors/{cid}"),
        Some(json!({ "credential": { "api_key": "rotated-key" } })),
    )
    .await;
    assert_ne!(st, StatusCode::OK, "{refused_update}");
    assert!(
        refused_update
            .to_string()
            .contains(quorix_common::ML_ENCRYPTED_CREDENTIALS_ATTR),
        "{refused_update}"
    );

    // Metadata-only connector updates without credential changes remain allowed.
    let (st, ok_meta_update) = send_json(
        addr,
        Method::PUT,
        &format!("/_plugins/_ml/connectors/{cid}"),
        Some(json!({ "description": "metadata-only" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{ok_meta_update}");

    // A legacy connector whose plaintext credential was dropped gives an actionable error on use.
    srv.shutdown_handle().shutdown();
    let legacy_dir = TempDir::new("rolling-legacy-drop");
    {
        let store = LocalWalMetadataStore::open(
            legacy_dir.wal(),
            IndexUuid::from_bytes([10; 16]),
            "legacy-drop-test",
        )
        .expect("wal");
        let legacy_json = json!({
            "seq": 2,
            "model_groups": {},
            "models": {},
            "chunks": {},
            "connectors": {
                "conn-dropped": {
                    "connector_id": "conn-dropped",
                    "name": "legacy-dropped",
                    "version": "1",
                    "protocol": "http",
                    "credential": { "api_key": "legacy-secret-xyz" },
                    "actions": [{
                        "action_type": "predict",
                        "method": "POST",
                        "url": "https://api.openai.com/v1/embeddings"
                    }]
                }
            },
            "controllers": {},
            "tasks": {},
            "agents": {},
            "memories": {},
            "messages": {},
            "traces": {},
            "memory_containers": {},
            "agentic_memories": {}
        })
        .to_string();
        store
            .apply_delta_sync(ClusterStateDelta::PutCustom {
                kind: "ml_state".to_owned(),
                id: "all".to_owned(),
                value: legacy_json,
            })
            .expect("seed legacy connector");
    }
    let kms2: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let legacy_engine = open_engine_with_wal(&legacy_dir.wal(), Some(kms2));
    legacy_engine
        .ml_runtime()
        .set_client_config(RemoteClientConfig {
            ssrf_policy: SsrfPolicy::for_tests_with_patterns([r"^https://api\.openai\.com/.*$"])
                .expect("policy"),
            ..RemoteClientConfig::default()
        });
    let (legacy_srv, legacy_addr) = start_quorix(Arc::clone(&legacy_engine)).await;
    let (st, mr) = send_json(
        legacy_addr,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "legacy-model",
            "function_name": "remote",
            "connector_id": "conn-dropped",
            "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mr}");
    let (st, pred_err) = send_json(
        legacy_addr,
        Method::POST,
        &format!(
            "/_plugins/_ml/models/{}/_predict",
            mr["model_id"].as_str().unwrap()
        ),
        Some(json!({ "text_docs": ["hello"] })),
    )
    .await;
    assert_ne!(st, StatusCode::OK, "{pred_err}");
    let msg = pred_err.to_string();
    assert!(
        msg.contains("enter the credential again") && msg.contains("conn-dropped"),
        "unexpected dropped-credential error: {msg}"
    );
    legacy_srv.shutdown_handle().shutdown();
}

#[tokio::test]
async fn neural_semantic_and_ingest_enforce_model_group_access() {
    let (fake_addr, _fake_state, fake_stop) = start_fake_ml_server().await;
    let dir = TempDir::new("neural-rbac");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let engine = open_engine_with_wal(&dir.wal(), Some(kms));
    enable_loopback(&engine, fake_addr);

    let store = Arc::clone(engine.security_config_store());
    for user in ["alice", "bob"] {
        store
            .upsert_resource(
                "roles",
                user,
                json!({
                    "cluster_permissions": ["cluster_all", "indices:data/write/bulk"],
                    "index_permissions": [{
                        "index_patterns": ["*"],
                        "allowed_actions": ["*"]
                    }]
                }),
                "system",
            )
            .expect("seed role");
        store
            .upsert_resource(
                "internalusers",
                user,
                json!({
                    "password": format!("{user}-pass"),
                    "roles": [user],
                    "backend_roles": [format!("{user}-team")]
                }),
                "system",
            )
            .expect("seed user");
    }

    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        NodeHandshakeInfo::default(),
    ));
    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_security_mode(quorix_http::HttpSecurityMode::Enforced),
        breakers(),
    )
    .await
    .expect("bind enforced")
    .with_security_store(Arc::clone(&store));
    let addr = server.local_addr();
    let srv = server.start(handler);

    let send_auth = |method: Method, path: &str, user: &str, body: Option<Value>| {
        let auth = format!(
            "Basic {}",
            quorix_security::base64_encode(format!("{user}:{user}-pass").as_bytes())
        );
        let payload = body.map_or_else(Bytes::new, |v| Bytes::from(v.to_string()));
        let req = Request::builder()
            .method(method)
            .uri(format!("http://{addr}{path}"))
            .header(CONTENT_TYPE, "application/json")
            .header(AUTHORIZATION, auth)
            .body(FullBytesBody::new(payload))
            .expect("req");
        async move {
            let stream = TcpStream::connect(addr).await.expect("connect");
            let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
                .await
                .expect("handshake");
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let resp = sender.send_request(req).await.expect("send");
            let status = resp.status();
            let raw = read_body(resp.into_body()).await;
            (
                status,
                serde_json::from_slice::<Value>(&raw).unwrap_or(Value::Null),
            )
        }
    };

    let (st, mg) = send_auth(
        Method::POST,
        "/_plugins/_ml/model_groups/_register",
        "alice",
        Some(json!({ "name": "alice-private", "access_mode": "private" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mg}");
    let mg_id = mg["model_group_id"].as_str().unwrap().to_owned();

    let (st, cr) = send_auth(
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        "alice",
        Some(json!({
            "name": "alice-conn",
            "version": 1,
            "protocol": "http",
            "access_mode": "private",
            "credential": { "api_key": "k" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed"),
                "request_body": "{\"texts\": ${parameters.texts}}"
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{cr}");
    let (st, mr) = send_auth(
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        "alice",
        Some(json!({
            "name": "alice-model",
            "function_name": "remote",
            "model_group_id": mg_id,
            "connector_id": cr["connector_id"],
            "model_config": {
                "model_type": "TEXT_EMBEDDING",
                "embedding_dimension": 4,
                "additional_config": { "space_type": "cosinesimil" }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mr}");
    let mid = mr["model_id"].as_str().unwrap().to_owned();

    let (st, _) = send_auth(
        Method::PUT,
        "/_ingest/pipeline/emb-pipe",
        "alice",
        Some(json!({
            "processors": [{
                "text_embedding": {
                    "model_id": mid,
                    "field_map": { "body": "emb" }
                }
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send_auth(
        Method::PUT,
        "/docs",
        "alice",
        Some(json!({
            "settings": { "index": { "knn": true, "default_pipeline": "emb-pipe" } },
            "mappings": {
                "properties": {
                    "body": { "type": "text" },
                    "emb": { "type": "knn_vector", "dimension": 4 }
                }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // Owner succeeds on ingest processor, neural search, and semantic/ingest update.
    let (st, resp) = send_auth(
        Method::PUT,
        "/docs/_doc/1?pipeline=emb-pipe&refresh=true",
        "alice",
        Some(json!({ "body": "alpha doc" })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "{resp}");

    let neural_query = json!({
        "query": { "neural": { "emb": { "query_text": "alpha", "model_id": mid, "k": 1 } } }
    });
    let (st, resp) = send_auth(
        Method::POST,
        "/docs/_search",
        "alice",
        Some(neural_query.clone()),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{resp}");

    // Bob is denied on neural query, ingest processor, update default pipeline, bulk ingest,
    // and semantic field indexing with the OpenSearch 403 message.
    let (st, resp) = send_auth(Method::POST, "/docs/_search", "bob", Some(neural_query)).await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{resp}");
    assert!(
        resp.to_string()
            .contains("User doesn't have privilege to perform this operation on this model"),
        "{resp}"
    );

    let (st, resp) = send_auth(
        Method::PUT,
        "/docs/_doc/2?pipeline=emb-pipe",
        "bob",
        Some(json!({ "body": "alpha forbidden" })),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{resp}");
    assert!(
        resp.to_string()
            .contains("User doesn't have privilege to perform this operation on this model"),
        "{resp}"
    );

    let (st, resp) = send_auth(
        Method::POST,
        "/docs/_update/1",
        "bob",
        Some(json!({ "doc": { "body": "alpha update forbidden" } })),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{resp}");
    assert!(
        resp.to_string()
            .contains("User doesn't have privilege to perform this operation on this model"),
        "{resp}"
    );

    let bulk_body = "{\"index\":{\"_index\":\"docs\",\"_id\":\"3\"}}\n{\"body\":\"alpha bulk\"}\n";
    let auth_bob = format!("Basic {}", quorix_security::base64_encode(b"bob:bob-pass"));
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{addr}/docs/_bulk?pipeline=emb-pipe"))
        .header(CONTENT_TYPE, "application/x-ndjson")
        .header(AUTHORIZATION, auth_bob)
        .body(FullBytesBody::new(Bytes::from_static(bulk_body.as_bytes())))
        .expect("bulk req");
    let stream = TcpStream::connect(addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let bulk_resp = sender.send_request(req).await.expect("send bulk");
    assert_eq!(bulk_resp.status(), StatusCode::OK);
    let bulk_json: Value = serde_json::from_slice(&read_body(bulk_resp.into_body()).await).unwrap();
    assert_eq!(bulk_json["items"][0]["index"]["status"], 403, "{bulk_json}");
    assert!(
        bulk_json["items"][0]["index"]["error"]["reason"]
            .as_str()
            .unwrap_or("")
            .contains("User doesn't have privilege to perform this operation on this model"),
        "{bulk_json}"
    );

    let (st, sem_create) = send_auth(
        Method::PUT,
        "/sem-docs",
        "alice",
        Some(json!({
            "settings": { "index": { "knn": true } },
            "mappings": {
                "properties": {
                    "passage": { "type": "semantic", "model_id": mid }
                }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{sem_create}");
    let (st, resp) = send_auth(
        Method::PUT,
        "/sem-docs/_doc/1",
        "bob",
        Some(json!({ "passage": "alpha semantic forbidden" })),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{resp}");
    assert!(
        resp.to_string()
            .contains("User doesn't have privilege to perform this operation on this model"),
        "{resp}"
    );

    srv.shutdown_handle().shutdown();
    let _ = fake_stop.send(());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sync_waiter_default_follows_two_thread_pool() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind gated ml");
    let fake_addr = listener.local_addr().expect("gated addr");
    let (entered_tx, mut entered_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    let entered_tx = entered_tx.clone();
                    let release_rx = release_rx.clone();
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(move |req: Request<Incoming>| {
                            let entered_tx = entered_tx.clone();
                            let mut release_rx = release_rx.clone();
                            async move {
                                let _ = read_body(req.into_body()).await;
                                let _ = entered_tx.send(());
                                while !*release_rx.borrow() {
                                    if release_rx.changed().await.is_err() {
                                        break;
                                    }
                                }
                                let body = serde_json::to_vec(
                                    &json!({ "embeddings": [[1.0, 0.0, 0.0, 0.0]] }),
                                )
                                .unwrap();
                                Ok::<_, std::convert::Infallible>(
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .header(CONTENT_TYPE, "application/json")
                                        .body(FullBytesBody::new(Bytes::from(body)))
                                        .unwrap(),
                                )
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

    let dir = TempDir::new("two-thread-pool");
    let store = Arc::new(
        LocalWalMetadataStore::open(dir.wal(), IndexUuid::from_bytes([11; 16]), "pool-2-test")
            .expect("open wal"),
    );
    let two = quorix_common::PoolConfig {
        threads: 2,
        queue_capacity: 64,
    };
    let pools = Arc::new(
        ThreadPoolRegistry::new(
            quorix_common::ThreadPoolRegistryConfig::default_for_cores(2)
                .with_search(two)
                .with_write(two),
        )
        .expect("2-thread pools"),
    );
    let engine = quorix_http::engine_with_store_and_persistence(
        store,
        Arc::clone(&pools),
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    engine.set_ml_kms(kms);
    engine.set_neural_provider(Arc::new(MlHttpNeuralProvider::new(
        Arc::clone(engine.ml_state()),
        Arc::clone(engine.ml_runtime()),
    )));
    enable_loopback(&engine, fake_addr);
    assert_eq!(engine.ml_runtime().max_sync_waiters(), 1);

    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;
    let (st, cr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(json!({
            "name": "pool-conn",
            "version": 1,
            "protocol": "http",
            "credential": { "api_key": "k" },
            "actions": [{
                "action_type": "predict",
                "method": "POST",
                "url": format!("http://{fake_addr}/embed"),
                "request_body": "{\"texts\": ${parameters.texts}}"
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{cr}");
    let (st, mr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({
            "name": "pool-model",
            "function_name": "remote",
            "connector_id": cr["connector_id"],
            "model_config": { "model_type": "TEXT_EMBEDDING", "embedding_dimension": 4 }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{mr}");
    let mid = mr["model_id"].as_str().unwrap().to_owned();

    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/docs",
        Some(json!({
            "settings": { "index": { "knn": true } },
            "mappings": {
                "properties": {
                    "emb": { "type": "knn_vector", "dimension": 4 }
                }
            }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/docs/_doc/1?refresh=true",
        Some(json!({ "emb": [1.0, 0.0, 0.0, 0.0] })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);

    let neural_body = json!({
        "query": { "neural": { "emb": { "query_text": "hello", "model_id": mid, "k": 1 } } }
    });
    let q1 = tokio::spawn(send_json(
        addr,
        Method::POST,
        "/docs/_search",
        Some(neural_body.clone()),
    ));
    assert!(entered_rx.recv().await.is_some());

    // The single sync waiter slot (half of the 2-thread pool) is occupied:
    // normal search, write, and tasks directly on both 2-thread pools succeed.
    let (st, _) = send_json(
        addr,
        Method::POST,
        "/docs/_search",
        Some(json!({ "query": { "match_all": {} } })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = send_json(
        addr,
        Method::PUT,
        "/docs/_doc/2?refresh=true",
        Some(json!({ "emb": [0.0, 1.0, 0.0, 0.0] })),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    for kind in [
        quorix_common::PoolKind::Search,
        quorix_common::PoolKind::Write,
    ] {
        let (tx, rx) = tokio::sync::oneshot::channel();
        pools
            .pool(kind)
            .try_spawn(move || {
                let _ = tx.send(());
            })
            .expect("pool accepts work");
        rx.await.expect("pool worker completed");
    }

    // Second neural query is immediately rejected with 429.
    let (st, throttled) = send_json(addr, Method::POST, "/docs/_search", Some(neural_body)).await;
    assert_eq!(st, StatusCode::TOO_MANY_REQUESTS, "{throttled}");

    let _ = release_tx.send(true);
    let (st1, r1) = q1.await.expect("q1");
    assert_eq!(st1, StatusCode::OK, "{r1}");

    srv.shutdown_handle().shutdown();
    let _ = stop_tx.send(());
}
