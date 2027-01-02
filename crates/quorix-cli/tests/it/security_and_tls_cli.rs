//! CLI node wiring tests for enforced HTTP security and real TLS termination (`C-1`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::{NodeConfig, NodeHttpTlsConfig, QuorixNode};
use quorix_security::base64_encode;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-cli-secure-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn client_config(ca_path: &Path) -> rustls::ClientConfig {
    let mut roots = rustls::RootCertStore::empty();
    let certs = CertificateDer::pem_file_iter(ca_path)
        .expect("open ca")
        .collect::<Result<Vec<_>, _>>()
        .expect("parse ca certs");
    roots.add_parsable_certificates(certs);
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls13")
        .with_root_certificates(roots)
        .with_no_client_auth()
}

async fn https_request(
    addr: SocketAddr,
    client: &rustls::ClientConfig,
    path: &str,
    auth: Option<&str>,
) -> (u16, String) {
    let tcp = TcpStream::connect(addr).await.expect("connect tls");
    let connector = TlsConnector::from(Arc::new(client.clone()));
    let server_name = ServerName::try_from("localhost").expect("sni");
    let tls = connector
        .connect(server_name, tcp)
        .await
        .expect("tls handshake");
    let (mut reader, mut writer) = tokio::io::split(tls);
    let mut req = format!(
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n"
    );
    if let Some(auth) = auth {
        req.push_str(&format!("Authorization: {auth}\r\n"));
    }
    req.push_str("\r\n");
    writer.write_all(req.as_bytes()).await.expect("write req");
    writer.flush().await.expect("flush");
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.expect("read resp");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    (status, text)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_node_enforces_security_and_serves_https_tls() {
    let tmp = TempDir::new("tls-secure");
    let tls_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tls");
    let ca_path = tls_dir.join("ca.crt");
    let cert_path = tls_dir.join("tls.crt");
    let key_path = tls_dir.join("tls.key");
    let client = client_config(&ca_path);

    let cfg = NodeConfig {
        cluster_name: "cli-secure-cluster".to_owned(),
        node_name: "cli-secure-node".to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![tmp.path.clone()],
        security_enabled: true,
        http_tls: Some(NodeHttpTlsConfig {
            cert_file: cert_path,
            key_file: key_path,
            ca_file: None,
            client_auth: false,
        }),
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg).await.expect("start secure node");
    let addr = node.local_addr();
    assert!(addr.port() > 0);

    let store = Arc::clone(node.engine().expect("engine").security_config_store());
    store
        .upsert_resource(
            "internalusers",
            "admin",
            json!({
                "password": "admin-pass",
                "roles": ["all_access"],
                "backend_roles": ["admin"],
            }),
            "system",
        )
        .expect("seed admin user");

    // Unauthenticated HTTPS request receives 401 + Basic challenge over real TLS.
    let (status, body) = https_request(addr, &client, "/_search", None).await;
    assert_eq!(status, 401, "{body}");
    assert!(
        body.to_ascii_lowercase()
            .contains("www-authenticate: basic realm=\"quorix\"")
    );

    // Valid Basic credentials succeed over TLS.
    let basic = format!("Basic {}", base64_encode(b"admin:admin-pass"));
    let (status, body) = https_request(addr, &client, "/", Some(&basic)).await;
    assert_eq!(status, 200, "{body}");

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}
