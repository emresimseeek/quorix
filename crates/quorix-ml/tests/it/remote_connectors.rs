//! Integration tests for pure-Rust remote ML/LLM connectors, envelope secrets, SSRF policy,
//! AWS SigV4 signing, retries, and circuit breaker behavior.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::QuorixError;
use quorix_ml::blueprints;
use quorix_ml::{
    ActionType, AeadAlgorithm, AwsCredentials, CircuitBreakerState, Connector,
    ConnectorCredentials, HttpMethod, ML_CONNECTOR_ALLOWED_ROLES, MockKmsProvider, NodeRoleSet,
    RemoteClientConfig, RemoteConnectorClient, SecretRoleScope, SsrfPolicy, extract_embeddings,
    extract_jsonpath, extract_rerank_scores, extract_sparse_weights, sign_request,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

struct BytesBody {
    data: Option<Bytes>,
}

impl BytesBody {
    fn from_string(s: String) -> Self {
        Self {
            data: Some(Bytes::from(s)),
        }
    }
}

impl Body for BytesBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.data.take() {
            Some(bytes) if !bytes.is_empty() => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            _ => Poll::Ready(None),
        }
    }
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    uri: String,
    headers: BTreeMap<String, String>,
    body: String,
}

async fn read_incoming_body(body: &mut Incoming) -> String {
    let mut out = Vec::new();
    while let Some(frame_res) = std::future::poll_fn(|cx| Pin::new(&mut *body).poll_frame(cx)).await
    {
        if let Ok(frame) = frame_res
            && let Ok(chunk) = frame.into_data()
        {
            out.extend_from_slice(&chunk);
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

async fn spawn_mock_server<F>(handler: F) -> (SocketAddr, Arc<Mutex<Vec<RecordedRequest>>>)
where
    F: Fn(RecordedRequest) -> (StatusCode, String) + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded);
    let handler = Arc::new(handler);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let rec = Arc::clone(&recorded_clone);
            let h = Arc::clone(&handler);

            tokio::spawn(async move {
                let svc = service_fn(move |mut req: Request<Incoming>| {
                    let rec = Arc::clone(&rec);
                    let h = Arc::clone(&h);
                    async move {
                        let method = req.method().as_str().to_owned();
                        let uri = req.uri().to_string();
                        let mut headers = BTreeMap::new();
                        for (k, v) in req.headers() {
                            if let Ok(val) = v.to_str() {
                                headers.insert(k.as_str().to_ascii_lowercase(), val.to_owned());
                            }
                        }
                        let body = read_incoming_body(req.body_mut()).await;
                        let rec_req = RecordedRequest {
                            method,
                            uri,
                            headers,
                            body,
                        };
                        rec.lock().await.push(rec_req.clone());
                        let (status, resp_body) = h(rec_req);
                        let resp = Response::builder()
                            .status(status)
                            .header("content-type", "application/json")
                            .body(BytesBody::from_string(resp_body))
                            .expect("build response");
                        Ok::<_, Infallible>(resp)
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, recorded)
}

fn ml_role() -> NodeRoleSet {
    NodeRoleSet {
        is_cluster_manager_voter: false,
        is_data: false,
        is_ingest: false,
        is_ml: true,
    }
}

fn ingest_role() -> NodeRoleSet {
    NodeRoleSet {
        is_cluster_manager_voter: false,
        is_data: false,
        is_ingest: true,
        is_ml: false,
    }
}

fn data_only_role() -> NodeRoleSet {
    NodeRoleSet {
        is_cluster_manager_voter: false,
        is_data: true,
        is_ingest: false,
        is_ml: false,
    }
}

fn voter_only_role() -> NodeRoleSet {
    NodeRoleSet::voter_only()
}

fn test_client(base_url: &str) -> RemoteConnectorClient {
    let pattern = format!("^{}/.*$", regex_escape(base_url));
    let ssrf_policy = SsrfPolicy::for_tests_with_patterns([pattern]).expect("ssrf policy");
    RemoteConnectorClient::new(RemoteClientConfig {
        timeout: Duration::from_secs(86_400),
        max_retries: 2,
        base_backoff: Duration::from_millis(10),
        max_backoff: Duration::from_millis(50),
        ssrf_policy,
        ..RemoteClientConfig::default()
    })
}

fn regex_escape(s: &str) -> String {
    s.replace('.', "\\.")
}

#[tokio::test]
async fn openai_cohere_and_custom_http_end_to_end() {
    let (addr, recorded) = spawn_mock_server(|req| match req.uri.as_str() {
        "/v1/embeddings" => (
            StatusCode::OK,
            json!({
                "data": [
                    {"embedding": [0.1, 0.2, 0.3]},
                    {"embedding": [0.4, 0.5, 0.6]}
                ]
            })
            .to_string(),
        ),
        "/v1/chat/completions" => (
            StatusCode::OK,
            json!({
                "choices": [{"message": {"content": "hello from openai"}}]
            })
            .to_string(),
        ),
        "/v1/embed" => (
            StatusCode::OK,
            json!({"embeddings": [[1.0, 2.0, 3.0]]}).to_string(),
        ),
        "/v1/rerank" => (
            StatusCode::OK,
            json!({
                "results": [
                    {"index": 0, "relevance_score": 0.91},
                    {"index": 1, "relevance_score": 0.42}
                ]
            })
            .to_string(),
        ),
        "/custom/sparse" => (
            StatusCode::OK,
            json!({"weights": {"rust": 2.5, "search": 1.75}}).to_string(),
        ),
        _ => (StatusCode::NOT_FOUND, "{}".to_owned()),
    })
    .await;

    let base_url = format!("http://{addr}");
    let client = test_client(&base_url);
    let kms = MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms");

    // 1. OpenAI Embeddings
    let openai_emb = Connector::create(
        "openai-emb",
        blueprints::openai_embeddings(Some(&base_url)),
        &ConnectorCredentials::new().with("openai_key", "sk-openai-secret"),
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("connector");
    let mut params = BTreeMap::new();
    params.insert("input".to_owned(), json!("hello world"));
    let resp = client
        .execute(&openai_emb, ActionType::Predict, &params, ml_role(), &kms)
        .await
        .expect("openai emb call");
    let embs = extract_embeddings(resp.output.as_ref().unwrap()).expect("embeddings");
    assert_eq!(embs.len(), 2);
    assert_eq!(embs[0], vec![0.1f32, 0.2, 0.3]);

    // 2. OpenAI Chat Completions
    let openai_chat = Connector::create(
        "openai-chat",
        blueprints::openai_chat_completions(Some(&base_url)),
        &ConnectorCredentials::new().with("openai_key", "sk-openai-secret"),
        SecretRoleScope::ML,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("connector");
    let mut params = BTreeMap::new();
    params.insert("prompt".to_owned(), json!("hi"));
    let resp = client
        .execute(&openai_chat, ActionType::Predict, &params, ml_role(), &kms)
        .await
        .expect("openai chat call");
    assert_eq!(resp.output, Some(json!("hello from openai")));

    // 3. Cohere Embed + Rerank
    let cohere_emb = Connector::create(
        "cohere-emb",
        blueprints::cohere_embed(Some(&base_url)),
        &ConnectorCredentials::new().with("cohere_key", "co-secret"),
        SecretRoleScope::INGEST,
        AeadAlgorithm::ChaCha20Poly1305,
        1,
        &kms,
    )
    .expect("connector");
    let mut params = BTreeMap::new();
    params.insert("text".to_owned(), json!("doc text"));
    let resp = client
        .execute(
            &cohere_emb,
            ActionType::Predict,
            &params,
            ingest_role(),
            &kms,
        )
        .await
        .expect("cohere emb");
    assert_eq!(
        extract_embeddings(resp.output.as_ref().unwrap()),
        Some(vec![vec![1.0f32, 2.0, 3.0]])
    );

    let cohere_rerank = Connector::create(
        "cohere-rerank",
        blueprints::cohere_rerank(Some(&base_url)),
        &ConnectorCredentials::new().with("cohere_key", "co-secret"),
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("connector");
    let mut params = BTreeMap::new();
    params.insert("query".to_owned(), json!("rust search"));
    params.insert(
        "documents_json".to_owned(),
        json!(r#"["rust engine","other"]"#),
    );
    let resp = client
        .execute(
            &cohere_rerank,
            ActionType::Predict,
            &params,
            ml_role(),
            &kms,
        )
        .await
        .expect("cohere rerank");
    assert_eq!(
        extract_rerank_scores(resp.output.as_ref().unwrap()),
        Some(vec![0.91, 0.42])
    );

    // 4. Custom HTTP (sparse weights)
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert("x-custom-token".to_owned(), "${credential.tok}".to_owned());
    let custom = Connector::create(
        "custom-sparse",
        blueprints::custom_http_predict(
            "Custom Sparse",
            HttpMethod::Post,
            format!("{base_url}/custom/sparse"),
            headers,
            Some(r#"{"text":"${parameters.text}"}"#.to_owned()),
            BTreeMap::new(),
            Some("$.weights".to_owned()),
        ),
        &ConnectorCredentials::new().with("tok", "custom-secret-tok"),
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("connector");
    let mut params = BTreeMap::new();
    params.insert("text".to_owned(), json!("rust search"));
    let resp = client
        .execute(&custom, ActionType::Predict, &params, ml_role(), &kms)
        .await
        .expect("custom sparse");
    let weights = extract_sparse_weights(resp.output.as_ref().unwrap()).expect("sparse weights");
    assert_eq!(weights.get("rust").copied(), Some(2.5));
    assert_eq!(weights.get("search").copied(), Some(1.75));

    // Verify outbound methods, bodies, and headers carried templated values accurately.
    let reqs = recorded.lock().await;
    assert_eq!(reqs.len(), 5);
    assert_eq!(reqs[0].method, "POST");
    assert!(reqs[0].body.contains(r#""input":"hello world""#));
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-openai-secret")
    );
    assert_eq!(
        reqs[4].headers.get("x-custom-token").map(String::as_str),
        Some("custom-secret-tok")
    );
}

#[tokio::test]
async fn bedrock_and_sagemaker_sigv4_headers_and_deterministic_vector() {
    // Deterministic SigV4 test vector check
    let creds = AwsCredentials::new(
        "AKIDEXAMPLE",
        "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        None,
    );
    let mut hdrs = BTreeMap::new();
    hdrs.insert("content-type".to_owned(), "application/json".to_owned());
    let payload = br#"{"inputText":"hello"}"#;
    let signed_a = sign_request(
        "POST",
        "/model/amazon.titan-embed-text-v2:0/invoke",
        "",
        "bedrock-runtime.us-east-1.amazonaws.com",
        &hdrs,
        payload,
        "us-east-1",
        "bedrock",
        &creds,
        "20261220T101500Z",
    );
    let signed_b = sign_request(
        "POST",
        "/model/amazon.titan-embed-text-v2:0/invoke",
        "",
        "bedrock-runtime.us-east-1.amazonaws.com",
        &hdrs,
        payload,
        "us-east-1",
        "bedrock",
        &creds,
        "20261220T101500Z",
    );
    assert_eq!(signed_a, signed_b);
    assert!(
        signed_a
            .authorization
            .starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20261220/us-east-1/bedrock/aws4_request, SignedHeaders=")
    );
    assert_eq!(signed_a.amz_date, "20261220T101500Z");
    assert_eq!(signed_a.content_sha256.len(), 64);

    // End-to-end Bedrock & SageMaker against mock server
    let (addr, recorded) = spawn_mock_server(|req| {
        if req.uri.starts_with("/model/amazon.titan") {
            (
                StatusCode::OK,
                json!({"embedding": [0.25, 0.75]}).to_string(),
            )
        } else {
            (
                StatusCode::OK,
                json!({"embeddings": [[0.5, 0.5]]}).to_string(),
            )
        }
    })
    .await;

    let base_url = format!("http://{addr}");
    let client = test_client(&base_url).with_fixed_amz_date("20261220T101500Z");
    let kms = MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms");
    let aws_creds = ConnectorCredentials::new()
        .with("access_key", "AKIAIOSFODNN7EXAMPLE")
        .with("secret_key", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
        .with("session_token", "IQoJb3JpZ2luX2VjE");

    let bedrock_titan = Connector::create(
        "bedrock-titan",
        blueprints::bedrock_titan_embeddings("us-east-1", Some(&base_url)),
        &aws_creds,
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("bedrock titan");
    let mut params = BTreeMap::new();
    params.insert("inputText".to_owned(), json!("hello bedrock"));
    let resp = client
        .execute(
            &bedrock_titan,
            ActionType::Predict,
            &params,
            ml_role(),
            &kms,
        )
        .await
        .expect("bedrock call");
    assert_eq!(
        extract_embeddings(resp.output.as_ref().unwrap()),
        Some(vec![vec![0.25f32, 0.75]])
    );

    let sagemaker = Connector::create(
        "sagemaker-1",
        blueprints::sagemaker_invoke("us-west-2", Some(&base_url)),
        &aws_creds,
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("sagemaker");
    let mut params = BTreeMap::new();
    params.insert("endpoint_name".to_owned(), json!("my-emb-endpoint"));
    params.insert("input".to_owned(), json!(r#"{"inputs":["hi"]}"#));
    let resp = client
        .execute(&sagemaker, ActionType::Predict, &params, ml_role(), &kms)
        .await
        .expect("sagemaker call");
    assert_eq!(
        extract_embeddings(resp.output.as_ref().unwrap()),
        Some(vec![vec![0.5f32, 0.5]])
    );

    let reqs = recorded.lock().await;
    assert_eq!(reqs.len(), 2);
    assert!(
        reqs[0]
            .headers
            .get("authorization")
            .unwrap()
            .contains("/20261220/us-east-1/bedrock/aws4_request")
    );
    assert_eq!(
        reqs[0].headers.get("x-amz-date").map(String::as_str),
        Some("20261220T101500Z")
    );
    assert_eq!(
        reqs[0]
            .headers
            .get("x-amz-security-token")
            .map(String::as_str),
        Some("IQoJb3JpZ2luX2VjE")
    );
    assert!(
        reqs[0]
            .headers
            .get("x-amz-content-sha256")
            .is_some_and(|h| h.len() == 64)
    );
    assert!(
        reqs[1]
            .headers
            .get("authorization")
            .unwrap()
            .contains("/20261220/us-west-2/sagemaker/aws4_request")
    );
}

#[test]
fn envelope_secrets_role_scope_rotation_and_redaction() {
    let kms = MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms");
    let secret_val = "sk-SUPER-SECRET-NEVER-LEAK-12345";
    let creds = ConnectorCredentials::new().with("openai_key", secret_val);

    // Reject unauthorized role scopes at creation time
    for forbidden_scope in [
        SecretRoleScope::DATA,
        SecretRoleScope::CLUSTER_MANAGER,
        SecretRoleScope::all(),
        SecretRoleScope::ML.union(SecretRoleScope::DATA),
    ] {
        let err = Connector::create(
            "conn-bad",
            blueprints::openai_embeddings(None),
            &creds,
            forbidden_scope,
            AeadAlgorithm::Aes256Gcm,
            1,
            &kms,
        )
        .expect_err("must reject unauthorized role scope");
        assert!(matches!(err, QuorixError::Forbidden { .. }));
    }

    // Create valid connector scoped to ml,ingest
    let conn = Connector::create(
        "conn-ok",
        blueprints::openai_embeddings(None),
        &creds,
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("create connector");

    // Unauthorized callers cannot decrypt
    assert!(matches!(
        conn.decrypt_credentials(data_only_role(), &kms),
        Err(QuorixError::Forbidden { .. })
    ));
    assert!(matches!(
        conn.decrypt_credentials(voter_only_role(), &kms),
        Err(QuorixError::Forbidden { .. })
    ));

    // Authorized callers can decrypt
    let decrypted_ml = conn
        .decrypt_credentials(ml_role(), &kms)
        .expect("ml decrypt");
    assert_eq!(decrypted_ml.get("openai_key"), Some(secret_val));
    let decrypted_ingest = conn
        .decrypt_credentials(ingest_role(), &kms)
        .expect("ingest decrypt");
    assert_eq!(decrypted_ingest.get("openai_key"), Some(secret_val));

    // Strict redaction in Debug and serialized ConnectorView (GET)
    let debug_conn = format!("{conn:?}");
    let debug_creds = format!("{creds:?}");
    let view_json = serde_json::to_string(&conn.to_view()).expect("serialize view");
    assert!(!debug_conn.contains(secret_val));
    assert!(!debug_creds.contains(secret_val));
    assert!(!view_json.contains(secret_val));
    assert!(view_json.contains("\"redacted\":true"));

    // Zero-downtime KEK rotation keeps payload nonce & ciphertext identical
    let orig_env = conn.credentials.envelope("openai_key").expect("env");
    let orig_nonce = orig_env.nonce;
    let orig_ct = orig_env.ciphertext_with_tag.clone();

    kms.rotate_kek("kek-v2").expect("rotate kek");
    let rotated_store = conn
        .credentials
        .rotate_kek(Some("kek-v2"), &kms)
        .expect("rotate store");
    let rot_env = rotated_store.envelope("openai_key").expect("rot env");
    assert_eq!(rot_env.kek_id, "kek-v2");
    assert_eq!(rot_env.nonce, orig_nonce);
    assert_eq!(rot_env.ciphertext_with_tag, orig_ct);
    let after_rot = rotated_store
        .decrypt_all(ml_role(), &kms)
        .expect("decrypt after rot");
    assert_eq!(after_rot.get("openai_key"), Some(secret_val));
}

#[test]
fn ssrf_blocks_private_loopback_metadata_and_untrusted_hosts() {
    // Allow regex to match anything so we prove IP blocklist fires independently.
    let policy = SsrfPolicy::from_patterns([r"^https?://.*"]).expect("policy");
    for blocked_url in [
        "http://127.0.0.1:8080/predict",
        "http://127.1.2.3/predict",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/predict",
        "http://172.16.0.1/predict",
        "http://192.168.1.10/predict",
        "http://0.0.0.0/predict",
        "http://[::1]:8080/predict",
        "http://[::ffff:127.0.0.1]/predict",
        "http://[fc00::1]/predict",
        "http://[fe80::1]/predict",
        "http://localhost:9200/",
        "file:///etc/passwd",
        "http://user:pass@api.openai.com/v1/embeddings",
    ] {
        let err = policy
            .validate_url(blocked_url)
            .expect_err(&format!("expected block for {blocked_url}"));
        assert!(
            matches!(err, QuorixError::Forbidden { .. }),
            "expected Forbidden for {blocked_url}, got {err:?}"
        );
    }

    // Default policy enforces trusted_connector_endpoints_regex
    let default_policy = SsrfPolicy::default();
    assert!(
        default_policy
            .validate_url("https://api.openai.com/v1/embeddings")
            .is_ok()
    );
    assert!(matches!(
        default_policy.validate_url("https://evil.example.com/v1/embeddings"),
        Err(QuorixError::Forbidden { .. })
    ));
}

#[tokio::test]
async fn retry_on_503_429_and_circuit_breaker_trips() {
    let counter = Arc::new(AtomicU32::new(0));
    let counter_clone = Arc::clone(&counter);
    let (addr, _recorded) = spawn_mock_server(move |req| {
        if req.uri == "/flaky" {
            let n = counter_clone.fetch_add(1, Ordering::SeqCst);
            match n {
                0 => (StatusCode::SERVICE_UNAVAILABLE, "{}".to_owned()),
                1 => (StatusCode::TOO_MANY_REQUESTS, "{}".to_owned()),
                _ => (
                    StatusCode::OK,
                    json!({"choices": [{"message": {"content": "recovered"}}]}).to_string(),
                ),
            }
        } else {
            (StatusCode::SERVICE_UNAVAILABLE, "{}".to_owned())
        }
    })
    .await;

    let base_url = format!("http://{addr}");
    let pattern = format!("^{}/.*$", regex_escape(&base_url));
    let ssrf_policy = SsrfPolicy::for_tests_with_patterns([pattern]).expect("ssrf");
    let client = RemoteConnectorClient::new(RemoteClientConfig {
        timeout: Duration::from_secs(86_400),
        max_retries: 2,
        base_backoff: Duration::from_millis(5),
        max_backoff: Duration::from_millis(20),
        circuit_breaker_failure_threshold: 2,
        // Never elapses during the test, so the breaker stays open.
        circuit_breaker_reset_timeout: Duration::from_secs(365 * 24 * 3600),
        ssrf_policy,
        ..RemoteClientConfig::default()
    });
    let kms = MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms");

    // 1. Flaky endpoint recovers on 3rd attempt (after 503 + 429)
    let flaky = Connector::create(
        "flaky",
        blueprints::custom_http_predict(
            "Flaky",
            HttpMethod::Post,
            format!("{base_url}/flaky"),
            BTreeMap::new(),
            Some("{}".to_owned()),
            BTreeMap::new(),
            Some("$.choices[0].message.content".to_owned()),
        ),
        &ConnectorCredentials::new(),
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("flaky connector");

    let resp = client
        .execute(
            &flaky,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect("should recover after retries");
    assert_eq!(resp.attempts, 3);
    assert_eq!(resp.output, Some(json!("recovered")));
    assert_eq!(client.circuit_breaker_state(), CircuitBreakerState::Closed);

    // 2. Always-failing endpoint trips circuit breaker after 2 failed calls
    let failing = Connector::create(
        "failing",
        blueprints::custom_http_predict(
            "Failing",
            HttpMethod::Post,
            format!("{base_url}/always-503"),
            BTreeMap::new(),
            Some("{}".to_owned()),
            BTreeMap::new(),
            None,
        ),
        &ConnectorCredentials::new(),
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("failing connector");

    let err1 = client
        .execute(
            &failing,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect_err("first failure");
    assert!(matches!(err1, QuorixError::ServiceUnavailable { .. }));

    let err2 = client
        .execute(
            &failing,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect_err("second failure trips breaker");
    assert!(matches!(err2, QuorixError::ServiceUnavailable { .. }));
    assert_eq!(client.circuit_breaker_state(), CircuitBreakerState::Open);

    // Third call fails fast with 429 circuit_breaking_exception
    let err3 = client
        .execute(
            &failing,
            ActionType::Predict,
            &BTreeMap::new(),
            ml_role(),
            &kms,
        )
        .await
        .expect_err("breaker open");
    assert!(matches!(err3, QuorixError::CircuitBreaking { .. }));
    assert_eq!(err3.status_code(), 429);
}

#[test]
fn jsonpath_extraction_edge_cases() {
    let val: Value = json!({
        "a": {"b": [{"c": 42}, {"c": 99}]}
    });
    assert_eq!(extract_jsonpath(&val, "$.a.b[1].c"), Some(json!(99)));
    assert_eq!(extract_jsonpath(&val, "$.a.b[*].c"), Some(json!([42, 99])));
    assert_eq!(extract_jsonpath(&val, "$.a.missing"), None);
    assert_eq!(extract_jsonpath(&val, "$"), Some(val));
}
