//! Integration tests for REST connector `client_config`, inline `models/_register` connectors,
//! retry execution counts, node-level limit precedence, and restart durability.
#![cfg(not(miri))]

use std::convert::Infallible;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, IndexUuid, LocalWalMetadataStore, ThreadPoolRegistry,
};
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, FullBytesBody, HttpServerConfig, NodeHandshakeInfo,
    QuorixHttpServer, ServerHandle, SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_plugins::quorix_ml::{
    AeadAlgorithm, KeyEncryptionProvider, MockKmsProvider, RemoteClientConfig, SsrfPolicy,
};
use quorix_search::NeuralInferenceProvider;
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("quorix-conn-cc-{tag}-{}-{n}", std::process::id()));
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

struct OneShotBody(Option<Bytes>);

impl Body for OneShotBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.0.take() {
            Some(b) if !b.is_empty() => Poll::Ready(Some(Ok(Frame::data(b)))),
            _ => Poll::Ready(None),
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

fn open_engine(wal_path: &PathBuf, kms: Arc<dyn KeyEncryptionProvider>) -> Arc<SingleNodeEngine> {
    let wal = Arc::new(
        LocalWalMetadataStore::open(wal_path, IndexUuid::from_bytes([9; 16]), "cc-cluster")
            .expect("wal"),
    );
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_store_and_persistence(
        wal,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_ml_kms(kms);
    engine.set_neural_provider(Arc::new(
        quorix_http::ml_runtime::MlHttpNeuralProvider::new(
            Arc::clone(engine.ml_state()),
            Arc::clone(engine.ml_runtime()),
        ),
    ));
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
    let server = QuorixHttpServer::bind(cfg, breakers()).await.expect("bind");
    let addr = server.local_addr();
    (server.start(handler), addr)
}

async fn send_json(
    addr: SocketAddr,
    method: Method,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let raw = body
        .map(|v| Bytes::from(serde_json::to_vec(&v).expect("ser")))
        .unwrap_or_default();
    let mut builder = Request::builder().method(method).uri(path);
    if !raw.is_empty() {
        builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    let req = builder.body(FullBytesBody::new(raw)).expect("req");
    let resp = sender.send_request(req).await.expect("send");
    let status = resp.status();
    let mut out = Vec::new();
    let mut rb = resp.into_body();
    while let Some(frame) = std::future::poll_fn(|cx| Pin::new(&mut rb).poll_frame(cx)).await {
        if let Ok(data) = frame.expect("frame").into_data() {
            out.extend_from_slice(&data);
        }
    }
    let val = serde_json::from_slice(&out).unwrap_or(Value::Null);
    (status, val)
}

async fn spawn_counting_503_server() -> (
    SocketAddr,
    Arc<Mutex<std::collections::HashMap<String, usize>>>,
) {
    let counts = Arc::new(Mutex::new(std::collections::HashMap::<String, usize>::new()));
    let c_bg = Arc::clone(&counts);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let counts = Arc::clone(&c_bg);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let counts = Arc::clone(&counts);
                    async move {
                        let p = req.uri().path().to_owned();
                        *counts.lock().expect("lock").entry(p).or_insert(0) += 1;
                        Ok::<_, Infallible>(
                            Response::builder()
                                .status(StatusCode::SERVICE_UNAVAILABLE)
                                .header(CONTENT_TYPE, "application/json")
                                .body(OneShotBody(Some(Bytes::from_static(
                                    br#"{"error":"down"}"#,
                                ))))
                                .expect("resp"),
                        )
                    }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .keep_alive(false)
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });
    (addr, counts)
}

fn conn_body(name: &str, url: &str, client_config: Option<Value>) -> Value {
    let mut obj = json!({
        "name": name,
        "version": 1,
        "protocol": "http",
        "credential": { "api_key": "sk-secret-cc" },
        "actions": [{
            "action_type": "predict",
            "method": "POST",
            "url": url,
            "request_body": "{}"
        }]
    });
    if let Some(cc) = client_config {
        obj.as_object_mut()
            .expect("obj")
            .insert("client_config".to_owned(), cc);
    }
    obj
}

#[tokio::test]
async fn connector_client_config_crud_inline_retry_and_durability() {
    let (fake_addr, counts) = spawn_counting_503_server().await;
    let dir = TempDir::new("e2e");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-cc-http", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let base = format!("http://{fake_addr}");
    let pattern = format!("^{base}/.*$");

    let (cid_partial, inline_mid, cid_none) = {
        let engine = open_engine(&dir.wal(), Arc::clone(&kms));
        engine.ml_runtime().set_client_config(RemoteClientConfig {
            max_retries: 0,
            retry_on_timeout: false,
            circuit_breaker_failure_threshold: 100,
            ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern.clone()]).expect("policy"),
            ..RemoteClientConfig::default()
        });
        let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

        // 1. Omitting client_config omits it on GET and runs 1 call.
        let (st, cr_none) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(conn_body("cc-none", &format!("{base}/none"), None)),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let cid_none = cr_none["connector_id"].as_str().expect("cid").to_owned();
        let (st, got_none) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/connectors/{cid_none}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(got_none.get("client_config").is_none());

        // 2. Empty {} writes all 9 defaults and omits keystore_type.
        let (st, cr_empty) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(conn_body(
                "cc-empty",
                &format!("{base}/empty"),
                Some(json!({})),
            )),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let cid_empty = cr_empty["connector_id"].as_str().expect("cid");
        let (st, got_empty) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/connectors/{cid_empty}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            got_empty["client_config"],
            json!({
                "max_connection": 30,
                "connection_timeout": 30,
                "read_timeout": 30,
                "retry_backoff_millis": 200,
                "retry_timeout_seconds": 30,
                "max_retry_times": 0,
                "retry_backoff_policy": "constant",
                "skip_ssl_verification": false,
                "mutual_tls_enabled": false
            })
        );

        // 3. Partial client_config normalizes policy casing, drops unknown fields, and retries.
        let (st, cr_p) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_create",
            Some(conn_body(
                "cc-partial",
                &format!("{base}/partial"),
                Some(json!({
                    "max_retry_times": 3,
                    "retry_backoff_millis": 1,
                    "retry_backoff_policy": "EXPONENTIAL_EQUAL_JITTER",
                    "unknown_foo": 42
                })),
            )),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let cid_p = cr_p["connector_id"].as_str().expect("cid").to_owned();
        let (st, got_p) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/connectors/{cid_p}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(got_p["client_config"]["max_retry_times"], 3);
        assert_eq!(
            got_p["client_config"]["retry_backoff_policy"],
            "exponential_equal_jitter"
        );
        assert!(got_p["client_config"].get("unknown_foo").is_none());
        assert!(got_p["client_config"].get("keystore_type").is_none());

        let (st, searched) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/connectors/_search",
            Some(json!({})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(
            searched["hits"]["hits"]
                .as_array()
                .expect("hits")
                .iter()
                .any(|h| h["_id"] == cid_p && h["_source"]["client_config"]["max_retry_times"] == 3)
        );

        // 4. Register remote models and verify call counts (1 for omitted, 4 for max_retry_times=3).
        let (st, m_none) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=true",
            Some(json!({ "name": "m-none", "function_name": "remote", "connector_id": cid_none })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let mid_none = m_none["model_id"].as_str().expect("mid");
        let _ = send_json(
            addr,
            Method::POST,
            &format!("/_plugins/_ml/models/{mid_none}/_predict"),
            Some(json!({ "parameters": {} })),
        )
        .await;
        assert_eq!(*counts.lock().expect("lock").get("/none").unwrap_or(&0), 1);

        let (st, m_p) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=true",
            Some(json!({ "name": "m-p", "function_name": "remote", "connector_id": cid_p })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let mid_p = m_p["model_id"].as_str().expect("mid");
        let _ = send_json(
            addr,
            Method::POST,
            &format!("/_plugins/_ml/models/{mid_p}/_predict"),
            Some(json!({ "parameters": {} })),
        )
        .await;
        assert_eq!(
            *counts.lock().expect("lock").get("/partial").unwrap_or(&0),
            4
        );

        // 5. Update without client_config preserves it; update with client_config replaces wholesale.
        let (st, _) = send_json(
            addr,
            Method::PUT,
            &format!("/_plugins/_ml/connectors/{cid_p}"),
            Some(json!({ "description": "kept" })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let (_, got_kept) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/connectors/{cid_p}"),
            None,
        )
        .await;
        assert_eq!(got_kept["client_config"]["max_retry_times"], 3);

        let (st, _) = send_json(
            addr,
            Method::PUT,
            &format!("/_plugins/_ml/connectors/{cid_p}"),
            Some(json!({ "client_config": { "max_connection": 5 } })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let (_, got_rep) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/connectors/{cid_p}"),
            None,
        )
        .await;
        assert_eq!(got_rep["client_config"]["max_connection"], 5);
        assert_eq!(got_rep["client_config"]["max_retry_times"], 0);
        assert_eq!(got_rep["client_config"]["retry_backoff_policy"], "constant");

        // 6. Reject null client_config, mTLS, keystore_type, bad policy, bad bool.
        for bad in [
            json!(null),
            json!({ "mutual_tls_enabled": true }),
            json!({ "keystore_type": "PEM" }),
            json!({ "retry_backoff_policy": "bad" }),
            json!({ "skip_ssl_verification": "abc" }),
        ] {
            let (st, _) = send_json(
                addr,
                Method::POST,
                "/_plugins/_ml/connectors/_create",
                Some(conn_body("cc-bad", &format!("{base}/bad"), Some(bad))),
            )
            .await;
            assert_eq!(st, StatusCode::BAD_REQUEST);
        }
        let (st, _) = send_json(
            addr,
            Method::PUT,
            &format!("/_plugins/_ml/connectors/{cid_p}"),
            Some(json!({ "client_config": null })),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // 7. Inline connector on models/_register stores normalized client_config, redacts creds, and retries.
        let (st, reg_in) = send_json(
            addr,
            Method::POST,
            "/_plugins/_ml/models/_register?deploy=true",
            Some(json!({
                "name": "m-inline",
                "function_name": "remote",
                "connector": conn_body(
                    "cc-inline",
                    &format!("{base}/inline"),
                    Some(json!({
                        "max_retry_times": 2,
                        "retry_backoff_millis": 1,
                        "retry_backoff_policy": "exponential_full_jitter"
                    }))
                )
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let inline_mid = reg_in["model_id"].as_str().expect("mid").to_owned();
        let (st, got_m) = send_json(
            addr,
            Method::GET,
            &format!("/_plugins/_ml/models/{inline_mid}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(got_m["connector"]["client_config"]["max_retry_times"], 2);
        assert_eq!(
            got_m["connector"]["client_config"]["retry_backoff_policy"],
            "exponential_full_jitter"
        );
        assert!(got_m["connector"].get("credential").is_none());
        assert!(got_m["connector"].get("encrypted_credentials").is_none());

        let (st, _) = send_json(
            addr,
            Method::PUT,
            &format!("/_plugins/_ml/models/{inline_mid}"),
            Some(json!({ "connector": { "name": "overwrite" } })),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        let _ = send_json(
            addr,
            Method::POST,
            &format!("/_plugins/_ml/models/{inline_mid}/_predict"),
            Some(json!({ "parameters": {} })),
        )
        .await;
        assert_eq!(
            *counts.lock().expect("lock").get("/inline").unwrap_or(&0),
            3
        );

        srv.shutdown_handle().shutdown();
        (cid_p, inline_mid, cid_none)
    };

    // 8. Reopen from WAL: client_config and inline connector survive restart.
    let engine2 = open_engine(&dir.wal(), Arc::clone(&kms));
    engine2.ml_runtime().set_client_config(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern]).expect("policy"),
        ..RemoteClientConfig::default()
    });
    let (srv2, addr2) = start_quorix(Arc::clone(&engine2)).await;
    let (st, got_p2) = send_json(
        addr2,
        Method::GET,
        &format!("/_plugins/_ml/connectors/{cid_partial}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(got_p2["client_config"]["max_connection"], 5);
    assert_eq!(got_p2["client_config"]["max_retry_times"], 0);

    let (st, got_m2) = send_json(
        addr2,
        Method::GET,
        &format!("/_plugins/_ml/models/{inline_mid}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(got_m2["connector"]["client_config"]["max_retry_times"], 2);
    assert!(got_m2["connector"].get("encrypted_credentials").is_none());

    // Confirm legacy WAL connector without client_config remains readable.
    let (st, got_none2) = send_json(
        addr2,
        Method::GET,
        &format!("/_plugins/_ml/connectors/{cid_none}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(got_none2.get("client_config").is_none());
    srv2.shutdown_handle().shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn node_sync_waiter_limit_returns_429_above_connector_client_config() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let entered_bg = Arc::clone(&entered);
    let release_bg = Arc::clone(&release);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let fake_addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let ent = Arc::clone(&entered_bg);
            let rel = Arc::clone(&release_bg);
            tokio::spawn(async move {
                let svc = service_fn(move |_req: Request<Incoming>| {
                    let ent = Arc::clone(&ent);
                    let rel = Arc::clone(&rel);
                    async move {
                        // `notify_one` is kept until somebody waits, so the order does not matter.
                        ent.notify_one();
                        rel.notified().await;
                        Ok::<_, Infallible>(
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_TYPE, "application/json")
                                .body(OneShotBody(Some(Bytes::from_static(
                                    br#"{"embeddings":[[0.1,0.2]]}"#,
                                ))))
                                .expect("resp"),
                        )
                    }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .keep_alive(false)
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });

    let dir = TempDir::new("waiters");
    let kms: Arc<dyn KeyEncryptionProvider> =
        Arc::new(MockKmsProvider::new("kek-wait", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let engine = open_engine(&dir.wal(), kms);
    let base = format!("http://{fake_addr}");
    engine.ml_runtime().set_client_config(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([format!("^{base}/.*$")]).expect("policy"),
        ..RemoteClientConfig::default()
    });
    engine.ml_runtime().set_max_sync_waiters(1);
    let (srv, addr) = start_quorix(Arc::clone(&engine)).await;

    let (_, cr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/connectors/_create",
        Some(conn_body(
            "cc-wait",
            &format!("{base}/slow"),
            Some(json!({ "max_connection": 100 })),
        )),
    )
    .await;
    let cid = cr["connector_id"].as_str().expect("cid");
    let (_, mr) = send_json(
        addr,
        Method::POST,
        "/_plugins/_ml/models/_register?deploy=true",
        Some(json!({ "name": "m-wait", "function_name": "remote", "connector_id": cid })),
    )
    .await;
    let mid = mr["model_id"].as_str().expect("mid").to_owned();

    // Sync path (MlHttpNeuralProvider) respects max_sync_waiters=1 even when connector allows 100.
    let provider = quorix_http::ml_runtime::MlHttpNeuralProvider::new(
        Arc::clone(engine.ml_state()),
        Arc::clone(engine.ml_runtime()),
    );
    let mid_bg = mid.clone();
    let first =
        tokio::task::spawn_blocking(move || provider.embed_dense(&mid_bg, &["hi".to_owned()]));
    entered.notified().await;

    let provider2 = quorix_http::ml_runtime::MlHttpNeuralProvider::new(
        Arc::clone(engine.ml_state()),
        Arc::clone(engine.ml_runtime()),
    );
    let err = provider2
        .embed_dense(&mid, &["second".to_owned()])
        .expect_err("second sync waiter must get 429");
    assert_eq!(err.status_code(), 429);

    release.notify_one();
    assert_eq!(first.await.expect("join").expect("ok").len(), 1);
    srv.shutdown_handle().shutdown();
}
