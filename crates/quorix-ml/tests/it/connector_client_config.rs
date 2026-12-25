//! Tests for `ConnectorClientConfig` parsing, validation, backoff schedules, retry rules,
//! per-connector concurrency limits, node-level limit precedence, and per-connector TLS bypass.
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::HeaderValue;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::QuorixError;
use quorix_common::outbound_tls::test_support::{TestPki, TestTlsServer};
use quorix_common::outbound_tls::{OutboundTls, VerificationMode};
use quorix_ml::{
    ActionType, AeadAlgorithm, Connector, ConnectorClientConfig, ConnectorConfig,
    ConnectorCredentials, HttpMethod, ML_CONNECTOR_ALLOWED_ROLES, MockKmsProvider, NodeRoleSet,
    RemoteClientConfig, RemoteConnectorClient, RetryBackoffPolicy, RetrySchedule, SsrfPolicy,
    blueprints, compute_retry_backoff,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Notify;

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

fn ml_role() -> NodeRoleSet {
    NodeRoleSet {
        is_cluster_manager_voter: false,
        is_data: false,
        is_ingest: false,
        is_ml: true,
    }
}

fn make_connector(
    id: &str,
    url: String,
    cc: Option<ConnectorClientConfig>,
    kms: &MockKmsProvider,
) -> Connector {
    let mut cfg = blueprints::custom_http_predict(
        id,
        HttpMethod::Post,
        url,
        BTreeMap::new(),
        Some("{}".to_owned()),
        BTreeMap::new(),
        None,
    );
    cfg.client_config = cc;
    Connector::create(
        id,
        cfg,
        &ConnectorCredentials::new().with("api_key", "sk-test"),
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        kms,
    )
    .expect("connector")
}

async fn spawn_server<F>(handler: F) -> SocketAddr
where
    F: Fn(Request<Incoming>) -> Option<Response<OneShotBody>> + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handler = Arc::new(handler);
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let h = Arc::clone(&handler);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<Incoming>| {
                    let resp = h(req);
                    async move {
                        match resp {
                            Some(r) => Ok::<_, std::io::Error>(r),
                            None => Err(std::io::Error::new(
                                std::io::ErrorKind::ConnectionReset,
                                "drop connection",
                            )),
                        }
                    }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .keep_alive(false)
                    .serve_connection(io, svc)
                    .await;
            });
        }
    });
    addr
}

fn status_resp(
    code: u16,
    body: &'static str,
    extra: Option<(&'static str, &'static str)>,
) -> Response<OneShotBody> {
    let mut b = Response::builder().status(StatusCode::from_u16(code).expect("status"));
    if let Some((k, v)) = extra {
        b = b.header(k, HeaderValue::from_static(v));
    }
    b.body(OneShotBody(Some(Bytes::from_static(body.as_bytes()))))
        .expect("resp")
}

#[test]
fn parse_value_defaults_order_and_backward_compat() {
    let empty = ConnectorClientConfig::parse_value(&json!({})).expect("empty");
    assert_eq!(
        serde_json::to_string(&empty).expect("json"),
        r#"{"max_connection":30,"connection_timeout":30,"read_timeout":30,"retry_backoff_millis":200,"retry_timeout_seconds":30,"max_retry_times":0,"retry_backoff_policy":"constant","skip_ssl_verification":false,"mutual_tls_enabled":false}"#
    );

    let partial = ConnectorClientConfig::parse_value(&json!({
        "max_retry_times": 3,
        "retry_backoff_policy": "EXPONENTIAL_EQUAL_JITTER",
        "keystore_type": null,
        "unknown_field": 123
    }))
    .expect("partial");
    assert_eq!(partial.max_retry_times, 3);
    assert_eq!(
        partial.retry_backoff_policy,
        RetryBackoffPolicy::ExponentialEqualJitter
    );
    assert_eq!(partial.max_connection, 30);
    assert!(partial.keystore_type.is_none());

    let legacy_json = json!({
        "name": "legacy",
        "version": "1",
        "protocol": { "type": "http" },
        "actions": [{
            "action_type": "predict",
            "method": "POST",
            "url": "https://api.example.com/v1/predict"
        }]
    });
    let cfg: ConnectorConfig = serde_json::from_value(legacy_json).expect("legacy");
    assert!(cfg.client_config.is_none());
    let re_encoded: Value = serde_json::to_value(&cfg).expect("re-encode");
    assert!(re_encoded.get("client_config").is_none());
}

#[test]
fn parse_value_rejects_invalid_and_unsupported() {
    let null_err = ConnectorClientConfig::parse_value(&Value::Null).expect_err("null");
    assert_eq!(null_err.status_code(), 400);
    assert!(
        matches!(&null_err, QuorixError::Typed { error_type, .. } if error_type == "parsing_exception"),
        "{null_err:?}"
    );
    assert!(null_err.formatted_reason().contains("VALUE_NULL"));

    let bad_policy =
        ConnectorClientConfig::parse_value(&json!({ "retry_backoff_policy": "linear" }))
            .expect_err("bad policy");
    assert_eq!(bad_policy.status_code(), 400);
    assert_eq!(
        bad_policy.formatted_reason(),
        "Unsupported retry backoff policy"
    );

    let bad_bool = ConnectorClientConfig::parse_value(&json!({ "skip_ssl_verification": "abc" }))
        .expect_err("bad bool");
    assert_eq!(bad_bool.status_code(), 400);
    assert!(
        bad_bool
            .formatted_reason()
            .contains("Failed to parse value [abc] as only [true] or [false] are allowed.")
    );

    let bad_int = ConnectorClientConfig::parse_value(&json!({ "max_connection": "abc" }))
        .expect_err("bad int");
    assert_eq!(bad_int.status_code(), 400);
    assert!(
        matches!(&bad_int, QuorixError::Typed { error_type, .. } if error_type == "number_format_exception"),
        "{bad_int:?}"
    );

    for unsupported in [
        json!({ "mutual_tls_enabled": true }),
        json!({ "keystore_type": "PEM" }),
        json!({ "keystore_type": "PKCS12" }),
        json!({ "max_connection": 0 }),
        json!({ "max_connection": -1 }),
        json!({ "connection_timeout": 0 }),
        json!({ "read_timeout": 0 }),
        json!({ "retry_backoff_millis": 0 }),
        json!({ "retry_timeout_seconds": -1 }),
        json!({ "max_retry_times": -2 }),
    ] {
        let err = ConnectorClientConfig::parse_value(&unsupported).expect_err("must reject");
        assert_eq!(err.status_code(), 400, "case={unsupported}");
    }
}

#[test]
fn compute_retry_backoff_and_schedule_are_deterministic() {
    assert_eq!(
        compute_retry_backoff(RetryBackoffPolicy::Constant, 200, 30, 5, |_| 999),
        Duration::from_millis(200)
    );

    // Equal jitter: half + [0..=half], capped at retry_timeout_seconds * 1000.
    assert_eq!(
        compute_retry_backoff(RetryBackoffPolicy::ExponentialEqualJitter, 200, 1, 0, |_| 0),
        Duration::from_millis(100)
    );
    assert_eq!(
        compute_retry_backoff(RetryBackoffPolicy::ExponentialEqualJitter, 200, 1, 0, |b| b
            - 1),
        Duration::from_millis(200)
    );
    assert_eq!(
        compute_retry_backoff(
            RetryBackoffPolicy::ExponentialEqualJitter,
            200,
            1,
            10,
            |b| b - 1
        ),
        Duration::from_millis(1000)
    );
    assert_eq!(
        compute_retry_backoff(
            RetryBackoffPolicy::ExponentialEqualJitter,
            200,
            1,
            50,
            |_| 0
        ),
        Duration::from_millis(500)
    );

    // Full jitter: [1..=current_delay], capped at i32::MAX.
    assert_eq!(
        compute_retry_backoff(RetryBackoffPolicy::ExponentialFullJitter, 200, 30, 0, |_| 0),
        Duration::from_millis(1)
    );
    assert_eq!(
        compute_retry_backoff(RetryBackoffPolicy::ExponentialFullJitter, 200, 30, 1, |b| b
            - 1),
        Duration::from_millis(400)
    );
    assert_eq!(
        compute_retry_backoff(RetryBackoffPolicy::ExponentialFullJitter, 1, 30, 40, |b| b
            - 1),
        Duration::from_millis(i32::MAX as u64)
    );

    let mut s0 = RetrySchedule::from_client_config(&ConnectorClientConfig::default());
    assert_eq!(s0.next_delay(true, false, Duration::ZERO, |_| 0), None);

    let mut s3 = RetrySchedule::from_client_config(&ConnectorClientConfig {
        max_retry_times: 3,
        retry_backoff_millis: 50,
        retry_timeout_seconds: 10,
        retry_backoff_policy: RetryBackoffPolicy::Constant,
        ..ConnectorClientConfig::default()
    });
    assert_eq!(
        s3.next_delay(true, false, Duration::from_millis(1), |_| 0),
        Some(Duration::from_millis(50))
    );
    assert_eq!(
        s3.next_delay(true, false, Duration::from_millis(2), |_| 0),
        Some(Duration::from_millis(50))
    );
    assert_eq!(
        s3.next_delay(true, false, Duration::from_millis(3), |_| 0),
        Some(Duration::from_millis(50))
    );
    assert_eq!(
        s3.next_delay(true, false, Duration::from_millis(4), |_| 0),
        None
    );

    let mut s_unbounded = RetrySchedule::from_client_config(&ConnectorClientConfig {
        max_retry_times: -1,
        retry_backoff_millis: 25,
        retry_timeout_seconds: 2,
        retry_backoff_policy: RetryBackoffPolicy::Constant,
        ..ConnectorClientConfig::default()
    });
    assert_eq!(
        s_unbounded.next_delay(true, false, Duration::from_millis(1999), |_| 0),
        Some(Duration::from_millis(25))
    );
    assert_eq!(
        s_unbounded.next_delay(true, false, Duration::from_secs(2), |_| 0),
        None
    );

    let mut s_zero_budget = RetrySchedule::from_client_config(&ConnectorClientConfig {
        max_retry_times: 5,
        retry_timeout_seconds: 0,
        ..ConnectorClientConfig::default()
    });
    assert_eq!(
        s_zero_budget.next_delay(true, false, Duration::ZERO, |_| 0),
        None
    );
}

#[tokio::test]
async fn retry_rules_and_ssrf_revalidation_match_opensearch() {
    let counts = Arc::new(Mutex::new(std::collections::HashMap::<String, usize>::new()));
    let c_bg = Arc::clone(&counts);
    let addr = spawn_server(move |req| {
        let p = req.uri().path().to_owned();
        *c_bg.lock().expect("lock").entry(p.clone()).or_insert(0) += 1;
        match p.as_str() {
            "/503" => Some(status_resp(503, r#"{"err":"down"}"#, None)),
            "/500" => Some(status_resp(500, r#"{"err":"boom"}"#, None)),
            "/502" => Some(status_resp(502, r#"{"err":"badgw"}"#, None)),
            "/504" => Some(status_resp(504, r#"{"err":"gwto"}"#, None)),
            "/429" => Some(status_resp(429, r#"{"err":"slow"}"#, None)),
            "/400" => Some(status_resp(400, r#"{"err":"bad"}"#, None)),
            "/404" => Some(status_resp(404, r#"{"err":"miss"}"#, None)),
            "/408" => Some(status_resp(408, r#"{"err":"reqto"}"#, None)),
            "/302" => Some(status_resp(
                302,
                "",
                Some(("location", "http://127.0.0.1:1/x")),
            )),
            "/amz400" => Some(status_resp(
                400,
                r#"{"m":"t"}"#,
                Some(("x-amzn-errortype", "ThrottlingException")),
            )),
            "/close" => None,
            "/big" => Some(status_resp(200, "0123456789abcdef0123456789abcdef", None)),
            _ => Some(status_resp(200, r#"{"ok":true}"#, None)),
        }
    })
    .await;

    let base = format!("http://{addr}");
    let policy = SsrfPolicy::for_tests_with_patterns([format!("^{base}/.*$")]).expect("policy");
    let client = RemoteConnectorClient::new(RemoteClientConfig {
        max_retries: 0,
        max_response_bytes: 16,
        ssrf_policy: policy.clone(),
        circuit_breaker_failure_threshold: 100,
        ..RemoteClientConfig::default()
    });
    let kms = MockKmsProvider::new("kek-cc", AeadAlgorithm::Aes256Gcm).expect("kms");

    let cases = [
        ("/503", 0, 1usize, false),
        ("/503", 3, 4, false),
        ("/500", 2, 3, false),
        ("/502", 2, 3, false),
        ("/504", 2, 3, false),
        ("/429", 2, 3, false),
        ("/400", 2, 1, false),
        ("/404", 2, 1, false),
        ("/408", 2, 1, false),
        ("/302", 2, 1, false),
        ("/amz400", 2, 3, true),
        ("/close", 2, 3, false),
        ("/big", 2, 1, false),
    ];

    for (idx, (path, max_r, expected_calls, expect_amz_thr)) in cases.into_iter().enumerate() {
        counts.lock().expect("lock").insert(path.to_owned(), 0);
        let cc = ConnectorClientConfig {
            max_retry_times: max_r,
            retry_backoff_millis: 1,
            retry_timeout_seconds: 10,
            ..ConnectorClientConfig::default()
        };
        let conn = make_connector(&format!("c-{idx}"), format!("{base}{path}"), Some(cc), &kms);
        let err = client
            .execute(
                &conn,
                ActionType::Predict,
                &BTreeMap::new(),
                ml_role(),
                &kms,
            )
            .await
            .expect_err("expected failure");
        let got = *counts.lock().expect("lock").get(path).unwrap_or(&0);
        assert_eq!(got, expected_calls, "path={path} max_r={max_r}");
        if expect_amz_thr {
            assert!(
                matches!(&err, QuorixError::Typed { error_type, .. } if error_type == "remote_connector_throttling_exception"),
                "{err:?}"
            );
            assert_eq!(err.status_code(), 400);
        }
    }

    // Flip SSRF policy to block private IPs during attempt 1; retry must fail before connecting.
    let ssrf_hits = Arc::new(AtomicUsize::new(0));
    let ssrf_hits_bg = Arc::clone(&ssrf_hits);
    let client_holder: Arc<Mutex<Option<RemoteConnectorClient>>> = Arc::new(Mutex::new(None));
    let client_holder_bg = Arc::clone(&client_holder);
    let ssrf_addr = spawn_server(move |_req| {
        ssrf_hits_bg.fetch_add(1, Ordering::SeqCst);
        if let Some(c) = client_holder_bg.lock().expect("lock").as_ref() {
            c.update_policy_and_limits(SsrfPolicy::default().with_private_ip_enabled(false), 1024);
        }
        Some(status_resp(503, r#"{"err":"retry"}"#, None))
    })
    .await;
    let ssrf_base = format!("http://{ssrf_addr}");
    let ssrf_client = RemoteConnectorClient::new(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([format!("^{ssrf_base}/.*$")])
            .expect("policy"),
        ..RemoteClientConfig::default()
    });
    *client_holder.lock().expect("lock") = Some(ssrf_client.clone());
    let ssrf_conn = make_connector(
        "c-ssrf-retry",
        format!("{ssrf_base}/flip"),
        Some(ConnectorClientConfig {
            max_retry_times: 3,
            retry_backoff_millis: 1,
            retry_timeout_seconds: 10,
            ..ConnectorClientConfig::default()
        }),
        &kms,
    );
    let err = ssrf_client
        .execute(
            &ssrf_conn,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect_err("ssrf flip must abort retry");
    assert!(matches!(err, QuorixError::Forbidden { .. }), "{err}");
    assert_eq!(ssrf_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn max_connection_and_node_limit_both_enforce_ceiling() {
    async fn run_peak(connector_max: i32, node_max: usize, expected_peak: usize) {
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let reached = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let total = 4usize;

        let in_bg = Arc::clone(&in_flight);
        let peak_bg = Arc::clone(&peak);
        let reached_bg = Arc::clone(&reached);
        let release_bg = Arc::clone(&release);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let in_f = Arc::clone(&in_bg);
                let pk = Arc::clone(&peak_bg);
                let rch = Arc::clone(&reached_bg);
                let rel = Arc::clone(&release_bg);
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let svc = service_fn(move |_req: Request<Incoming>| {
                        let in_f = Arc::clone(&in_f);
                        let pk = Arc::clone(&pk);
                        let rch = Arc::clone(&rch);
                        let rel = Arc::clone(&rel);
                        async move {
                            let cur = in_f.fetch_add(1, Ordering::SeqCst) + 1;
                            pk.fetch_max(cur, Ordering::SeqCst);
                            if cur == expected_peak {
                                // Kept until the test waits for it.
                                rch.notify_one();
                            }
                            rel.notified().await;
                            in_f.fetch_sub(1, Ordering::SeqCst);
                            Ok::<_, Infallible>(status_resp(200, r#"{"ok":true}"#, None))
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .keep_alive(false)
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        let base = format!("http://{addr}");
        let client = RemoteConnectorClient::new(RemoteClientConfig {
            max_concurrency: node_max,
            ssrf_policy: SsrfPolicy::for_tests_with_patterns([format!("^{base}/.*$")])
                .expect("policy"),
            ..RemoteClientConfig::default()
        });
        let kms =
            Arc::new(MockKmsProvider::new("kek-conc", AeadAlgorithm::Aes256Gcm).expect("kms"));
        let conn = make_connector(
            "conc",
            format!("{base}/slow"),
            Some(ConnectorClientConfig {
                max_connection: connector_max,
                ..ConnectorClientConfig::default()
            }),
            kms.as_ref(),
        );
        let mut tasks = Vec::with_capacity(total);
        for _ in 0..total {
            let c = client.clone();
            let cn = conn.clone();
            let k = Arc::clone(&kms);
            tasks.push(tokio::spawn(async move {
                c.execute(
                    &cn,
                    ActionType::Predict,
                    &BTreeMap::new(),
                    ml_role(),
                    k.as_ref(),
                )
                .await
                .expect("ok")
            }));
        }
        reached.notified().await;
        // Release in waves so every queued task unblocks deterministically without sleep.
        let done = Arc::new(AtomicUsize::new(0));
        let mut watchers = Vec::new();
        for t in tasks {
            let d = Arc::clone(&done);
            watchers.push(tokio::spawn(async move {
                let _ = t.await.expect("join");
                d.fetch_add(1, Ordering::SeqCst);
            }));
        }
        while done.load(Ordering::SeqCst) < total {
            release.notify_waiters();
            tokio::task::yield_now().await;
        }
        for w in watchers {
            w.await.expect("watch");
        }
        assert_eq!(peak.load(Ordering::SeqCst), expected_peak);
    }

    run_peak(2, 8, 2).await;
    run_peak(8, 2, 2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn skip_ssl_verification_applies_only_to_that_connector() {
    let server_pki = TestPki::new();
    let client_trust = TestPki::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let server = TestTlsServer::spawn_http(
        &server_pki.issue(&["127.0.0.1"], false),
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"ok\":true}",
        Arc::clone(&seen),
    );
    let base = format!("https://{}", server.addr);
    let pattern = format!("^{}/.*$", base.replace('.', "\\."));
    let client = RemoteConnectorClient::new(RemoteClientConfig {
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern]).expect("policy"),
        tls: Some(
            OutboundTls::from_pem(client_trust.ca_pem.as_bytes(), VerificationMode::Full)
                .expect("tls"),
        ),
        ..RemoteClientConfig::default()
    });
    let kms = MockKmsProvider::new("kek-tls", AeadAlgorithm::Aes256Gcm).expect("kms");

    let strict_conn = make_connector(
        "tls-strict",
        format!("{base}/v1"),
        Some(ConnectorClientConfig {
            skip_ssl_verification: false,
            ..ConnectorClientConfig::default()
        }),
        &kms,
    );
    let err = client
        .execute(
            &strict_conn,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect_err("strict connector must reject untrusted cert");
    assert!(err.to_string().contains("UnknownIssuer"), "{err}");
    assert_eq!(seen.lock().expect("lock").len(), 0);

    let skip_conn = make_connector(
        "tls-skip",
        format!("{base}/v1"),
        Some(ConnectorClientConfig {
            skip_ssl_verification: true,
            ..ConnectorClientConfig::default()
        }),
        &kms,
    );
    let resp = client
        .execute(
            &skip_conn,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect("skip_ssl_verification connector should succeed");
    assert_eq!(resp.status, 200);
    assert_eq!(seen.lock().expect("lock").len(), 1);

    // Confirm strict connector is still verifying after skip connector ran on the same client.
    let err2 = client
        .execute(
            &strict_conn,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect_err("strict connector must remain strict");
    assert!(err2.to_string().contains("UnknownIssuer"), "{err2}");
    assert_eq!(seen.lock().expect("lock").len(), 1);
}
