//! Reindex from a remote cluster over https, against a local TLS server with a test authority.
#![cfg(not(miri))]

use std::sync::{Arc, Mutex};

use quorix_common::outbound_tls::test_support::{TestPki, TestTlsServer};
use quorix_common::outbound_tls::{OutboundTls, VerificationMode};
use quorix_search::{
    HttpRemoteReindexClient, RemoteReindexClient, RemoteScrollPage, RemoteSourceConfig,
    RemoteWhitelist,
};

const PAGE: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"_scroll_id\":\"sc-1\",\"hits\":{\"total\":{\"value\":1,\"relation\":\"eq\"},\"hits\":[{\"_index\":\"src\",\"_id\":\"1\",\"_source\":{\"msg\":\"one\"}}]}}";

async fn open(
    trust: &TestPki,
    server_pki: &TestPki,
    mode: VerificationMode,
    server_name: &str,
) -> (quorix_common::QuorixResult<RemoteScrollPage>, usize) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let server = TestTlsServer::spawn_http(
        &server_pki.issue(&[server_name], false),
        PAGE,
        Arc::clone(&seen),
    );
    let whitelist = RemoteWhitelist::from_entries([server.addr.to_string()]).expect("allowlist");
    let client = HttpRemoteReindexClient::new(whitelist)
        .with_tls(OutboundTls::from_pem(trust.ca_pem.as_bytes(), mode).expect("tls"));
    let config = RemoteSourceConfig::new(format!("https://{}", server.addr));
    let page = client
        .open_scroll(&config, &["src".to_owned()], None, 10, None, "1m")
        .await;
    let requests = seen.lock().expect("lock").len();
    (page, requests)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remote_source_over_https_follows_the_verification_mode() {
    let pki = TestPki::new();
    let (page, requests) = open(&pki, &pki, VerificationMode::Full, "127.0.0.1").await;
    let page = page.expect("page over https");
    assert_eq!(page.hits.len(), 1);
    assert_eq!(requests, 1);

    let (page, requests) = open(&TestPki::new(), &pki, VerificationMode::Full, "127.0.0.1").await;
    assert!(
        page.expect_err("unknown authority")
            .to_string()
            .contains("UnknownIssuer")
    );
    assert_eq!(requests, 0);

    // The name of the certificate does not match: refused by `full`, accepted by `certificate`.
    let (page, _) = open(&pki, &pki, VerificationMode::Full, "other.example").await;
    assert!(
        page.expect_err("wrong name")
            .to_string()
            .contains("not valid for name")
    );
    let (page, _) = open(&pki, &pki, VerificationMode::Certificate, "other.example").await;
    assert_eq!(page.expect("certificate mode").hits.len(), 1);
}
