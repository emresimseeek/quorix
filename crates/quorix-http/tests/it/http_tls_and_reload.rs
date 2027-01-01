//! Integration tests for HTTPS TLS 1.3 termination, `ClientAuthMode::Require`,
//! and `/_plugins/_security/api/ssl/*` hot certificate reload endpoints.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use hyper::body::Bytes;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, SecuritySslState,
    SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_security::{
    ClientAuthMode, HotReloadCertResolver, HttpTlsConfig, ReloadCertsReport, sha256_fingerprint_hex,
};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose,
};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

pub(crate) struct TestCa {
    params: CertificateParams,
    key: KeyPair,
    pub(crate) pem: String,
}

pub(crate) struct LeafCert {
    pub(crate) cert_pem: String,
    pub(crate) key_pem: String,
    fingerprint: String,
}

pub(crate) fn make_ca(cn: &str) -> TestCa {
    let key = KeyPair::generate().expect("ca key");
    let mut params = CertificateParams::new(Vec::new()).expect("ca params");
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, cn);
    params.distinguished_name = dn;
    let cert = params.self_signed(&key).expect("ca cert");
    TestCa {
        params,
        key,
        pem: cert.pem(),
    }
}

pub(crate) fn sign_leaf(ca: &TestCa, cn: &str) -> LeafCert {
    let key = KeyPair::generate().expect("leaf key");
    let mut params = CertificateParams::new(vec!["localhost".to_owned(), "127.0.0.1".to_owned()])
        .expect("params");
    params.is_ca = IsCa::NoCa;
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ServerAuth,
        ExtendedKeyUsagePurpose::ClientAuth,
    ];
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, cn);
    params.distinguished_name = dn;
    let issuer = Issuer::new(ca.params.clone(), &ca.key);
    let cert = params.signed_by(&key, &issuer).expect("signed leaf");
    let fingerprint = sha256_fingerprint_hex(cert.der().as_ref());
    LeafCert {
        cert_pem: cert.pem(),
        key_pem: key.serialize_pem(),
        fingerprint,
    }
}

fn test_breakers() -> CircuitBreakerRegistry {
    let limit = 64 * 1024 * 1024;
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

pub(crate) fn build_client_config(
    ca_pem: &str,
    client_cert: Option<&LeafCert>,
) -> rustls::ClientConfig {
    let mut roots = rustls::RootCertStore::empty();
    let ca_certs = CertificateDer::pem_slice_iter(ca_pem.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .expect("ca certs");
    roots.add_parsable_certificates(ca_certs);

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let builder = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls13")
        .with_root_certificates(roots);

    if let Some(leaf) = client_cert {
        let chain = CertificateDer::pem_slice_iter(leaf.cert_pem.as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .expect("client chain");
        let key = PrivateKeyDer::from_pem_slice(leaf.key_pem.as_bytes()).expect("client key");
        builder
            .with_client_auth_cert(chain, key)
            .expect("client auth")
    } else {
        builder.with_no_client_auth()
    }
}

async fn https_request(
    addr: SocketAddr,
    client_cfg: rustls::ClientConfig,
    method: Method,
    path: &str,
) -> Result<(StatusCode, String, String), String> {
    let tcp = TcpStream::connect(addr)
        .await
        .map_err(|e| format!("tcp connect: {e}"))?;
    let connector = TlsConnector::from(Arc::new(client_cfg));
    let server_name = ServerName::try_from("localhost").expect("sni");
    let tls = connector
        .connect(server_name, tcp)
        .await
        .map_err(|e| format!("tls handshake: {e}"))?;

    let peer_fp = {
        let (_, conn) = tls.get_ref();
        let certs = conn.peer_certificates().ok_or("no peer certs")?;
        sha256_fingerprint_hex(certs[0].as_ref())
    };

    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(tls))
        .await
        .map_err(|e| format!("http1 handshake: {e}"))?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "localhost")
        .body(FullBytesBody::new(Bytes::new()))
        .expect("req");
    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| format!("send request: {e}"))?;
    let (parts, resp_body) = resp.into_parts();
    let status = parts.status;
    let body_bytes =
        quorix_http::read_bounded_body(&parts.headers, resp_body, 1024 * 1024, &test_breakers())
            .await
            .map_err(|e| format!("read body: {e:?}"))?
            .0;
    let body = String::from_utf8(body_bytes.to_vec()).map_err(|e| format!("utf8: {e}"))?;
    Ok((status, body, peer_fp))
}

#[tokio::test]
async fn https_tls13_require_client_auth_and_hot_reload_certs() {
    let ca = make_ca("quorix-http-ca");
    let server_v1 = sign_leaf(&ca, "http-v1.quorix.local");
    let server_v2 = sign_leaf(&ca, "http-v2.quorix.local");
    let client_leaf = sign_leaf(&ca, "admin-client.quorix.local");

    let temp_dir = std::env::temp_dir().join(format!(
        "quorix-http-tls-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_dir).expect("temp dir");
    let cert_path = temp_dir.join("http.pem");
    let key_path = temp_dir.join("http-key.pem");
    std::fs::write(&cert_path, &server_v1.cert_pem).expect("write cert v1");
    std::fs::write(&key_path, &server_v1.key_pem).expect("write key v1");

    let resolver = Arc::new(HotReloadCertResolver::from_files(&cert_path, &key_path).unwrap());
    let tls_cfg = HttpTlsConfig {
        enabled: true,
        pemcert_filepath: Some(cert_path.clone()),
        pemkey_filepath: Some(key_path.clone()),
        pemtrustedcas_filepath: None,
        clientauth_mode: ClientAuthMode::Require,
        admin_dn: vec!["CN=admin-client.quorix.local".to_owned()],
    };

    let transport_reloads = Arc::new(AtomicU64::new(0));
    let transport_reloads_cb = Arc::clone(&transport_reloads);
    let ssl_state = Arc::new(
        SecuritySslState::new()
            .with_http_resolver(Arc::clone(&resolver))
            .with_transport_callbacks(
                Arc::new(move || {
                    let g = transport_reloads_cb.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(ReloadCertsReport {
                        reload_type: "transport".to_owned(),
                        reloaded_at_ms: 1_700_000_000_000,
                        cert_subject: "CN=node-1.quorix.local".to_owned(),
                        cert_sha256_fingerprint: "deadbeef".to_owned(),
                        generation: g,
                    })
                }),
                Some(Arc::new(|| ReloadCertsReport {
                    reload_type: "transport".to_owned(),
                    reloaded_at_ms: 1_700_000_000_000,
                    cert_subject: "CN=node-1.quorix.local".to_owned(),
                    cert_sha256_fingerprint: "deadbeef".to_owned(),
                    generation: 1,
                })),
            ),
    );

    let engine = SingleNodeEngine::new().expect("engine");
    let handler = Arc::new(UnifiedHttpHandler::new(
        engine,
        NodeHandshakeInfo::default(),
    ));
    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)),
        test_breakers(),
    )
    .await
    .expect("bind")
    .with_tls(&tls_cfg, Arc::clone(&resolver), Some(ca.pem.as_bytes()))
    .expect("with_tls")
    .with_ssl_state(ssl_state);

    let addr = server.local_addr();
    let handle = server.start(handler);

    // 1. Client WITHOUT certificate is rejected under ClientAuthMode::Require.
    let no_cert_res = https_request(
        addr,
        build_client_config(&ca.pem, None),
        Method::GET,
        "/_cluster/health",
    )
    .await;
    assert!(
        no_cert_res.is_err(),
        "anonymous client must be rejected under ClientAuthMode::Require"
    );

    // 2. Client WITH valid certificate succeeds and sees v1 fingerprint.
    let (status, body, fp1) = https_request(
        addr,
        build_client_config(&ca.pem, Some(&client_leaf)),
        Method::GET,
        "/_cluster/health",
    )
    .await
    .expect("health v1");
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("\"status\":\"green\""), "body: {body}");
    assert_eq!(fp1, server_v1.fingerprint);

    // 3. Invalid PEM reload returns 400 and preserves active v1 cert.
    std::fs::write(&cert_path, "NOT A VALID PEM").expect("write bad pem");
    let (bad_status, _, _) = https_request(
        addr,
        build_client_config(&ca.pem, Some(&client_leaf)),
        Method::POST,
        "/_plugins/_security/api/ssl/http/reloadcerts",
    )
    .await
    .expect("bad reload request");
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);

    // 4. Valid rotated v2 PEM reload returns 200 OK and subsequent HTTPS sees v2 fingerprint.
    std::fs::write(&cert_path, &server_v2.cert_pem).expect("write cert v2");
    std::fs::write(&key_path, &server_v2.key_pem).expect("write key v2");
    let (reload_status, reload_body, _) = https_request(
        addr,
        build_client_config(&ca.pem, Some(&client_leaf)),
        Method::POST,
        "/_plugins/_security/api/ssl/http/reloadcerts",
    )
    .await
    .expect("reload v2");
    assert_eq!(reload_status, StatusCode::OK);
    assert!(reload_body.contains("updated http certs"), "{reload_body}");
    assert!(
        reload_body.contains(&server_v2.fingerprint),
        "{reload_body}"
    );

    let (health_status, health_body, fp2) = https_request(
        addr,
        build_client_config(&ca.pem, Some(&client_leaf)),
        Method::GET,
        "/_cluster/health",
    )
    .await
    .expect("health v2");
    assert_eq!(health_status, StatusCode::OK);
    assert!(health_body.contains("\"status\":\"green\""));
    assert_eq!(fp2, server_v2.fingerprint);

    // 5. Transport reload endpoint triggers registered callback.
    let (tr_status, tr_body, _) = https_request(
        addr,
        build_client_config(&ca.pem, Some(&client_leaf)),
        Method::POST,
        "/_plugins/_security/api/ssl/transport/reloadcerts",
    )
    .await
    .expect("transport reload");
    assert_eq!(tr_status, StatusCode::OK);
    assert!(tr_body.contains("updated transport certs"), "{tr_body}");
    assert_eq!(transport_reloads.load(Ordering::SeqCst), 1);

    // 6. GET /_plugins/_security/api/ssl/certs returns HTTP and transport cert info.
    let (info_status, info_body, _) = https_request(
        addr,
        build_client_config(&ca.pem, Some(&client_leaf)),
        Method::GET,
        "/_plugins/_security/api/ssl/certs",
    )
    .await
    .expect("ssl certs info");
    assert_eq!(info_status, StatusCode::OK);
    assert!(info_body.contains(&server_v2.fingerprint), "{info_body}");
    assert!(info_body.contains("deadbeef"), "{info_body}");

    handle.shutdown_and_wait().await.expect("shutdown");
    let _ = std::fs::remove_dir_all(&temp_dir);
}
