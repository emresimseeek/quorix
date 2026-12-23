//! Remote connectors over https against a local TLS server with a test certificate authority.
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::outbound_tls::test_support::{TestPki, TestTlsServer};
use quorix_common::outbound_tls::{OutboundTls, VerificationMode};
use quorix_ml::blueprints;
use quorix_ml::{
    ActionType, AeadAlgorithm, Connector, ConnectorCredentials, ML_CONNECTOR_ALLOWED_ROLES,
    MockKmsProvider, NodeRoleSet, RemoteClientConfig, RemoteConnectorClient, SsrfPolicy,
    extract_embeddings,
};
use serde_json::json;

const ANSWER: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"data\":[{\"embedding\":[0.5,0.25]}]}";

async fn call(
    trust: &TestPki,
    server_pki: &TestPki,
) -> (quorix_common::QuorixResult<Vec<Vec<f32>>>, usize) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let server = TestTlsServer::spawn_http(
        &server_pki.issue(&["127.0.0.1"], false),
        ANSWER,
        Arc::clone(&seen),
    );
    let base_url = format!("https://{}", server.addr);
    let pattern = format!("^{}/.*$", base_url.replace('.', "\\."));
    let client = RemoteConnectorClient::new(RemoteClientConfig {
        timeout: Duration::from_secs(20),
        max_retries: 0,
        ssrf_policy: SsrfPolicy::for_tests_with_patterns([pattern]).expect("policy"),
        tls: Some(
            OutboundTls::from_pem(trust.ca_pem.as_bytes(), VerificationMode::Full).expect("tls"),
        ),
        ..RemoteClientConfig::default()
    });
    let kms = MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms");
    let connector = Connector::create(
        "openai-emb",
        blueprints::openai_embeddings(Some(&base_url)),
        &ConnectorCredentials::new().with("openai_key", "sk-secret"),
        ML_CONNECTOR_ALLOWED_ROLES,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("connector");
    let mut params = BTreeMap::new();
    params.insert("input".to_owned(), json!("hello"));
    let role = NodeRoleSet {
        is_cluster_manager_voter: false,
        is_data: false,
        is_ingest: false,
        is_ml: true,
    };
    let result = client
        .execute(&connector, ActionType::Predict, &params, role, &kms)
        .await
        .map(|resp| extract_embeddings(resp.output.as_ref().expect("output")).expect("embeddings"));
    let requests = seen.lock().expect("lock").len();
    (result, requests)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn connector_call_over_https_checks_the_certificate() {
    let pki = TestPki::new();
    let (result, requests) = call(&pki, &pki).await;
    assert_eq!(result.expect("embeddings"), vec![vec![0.5f32, 0.25]]);
    assert_eq!(requests, 1);

    let (result, requests) = call(&TestPki::new(), &pki).await;
    let err = result.expect_err("unknown authority").to_string();
    assert!(err.contains("UnknownIssuer"), "{err}");
    assert_eq!(requests, 0);
}
