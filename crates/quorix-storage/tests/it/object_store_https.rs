//! The S3 client talks HTTPS through rustls and signs its requests (no system OpenSSL).
// Miri cannot run the C code of the TLS library.
#![cfg(not(miri))]
// The workspace uses the ring provider everywhere (no aws-lc-rs).
#![allow(deprecated)]

use std::sync::Arc;

use object_store::aws::AmazonS3Builder;
use object_store::path::Path;
use object_store::{Certificate, ClientOptions, ObjectStoreExt, PutPayload};
use quorix_storage::object_store_client::install_tls_provider;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;
use tokio_rustls::rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio_rustls::rustls::{ServerConfig, crypto::ring::default_provider};

/// Reads one request (head and body) and answers it as a stored object.
async fn serve_once(
    acceptor: TlsAcceptor,
    tcp: tokio::net::TcpStream,
    seen: Arc<tokio::sync::Mutex<Vec<String>>>,
) {
    let Ok(mut tls) = acceptor.accept(tcp).await else {
        return;
    };
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let Ok(read) = tls.read(&mut chunk).await else {
            return;
        };
        if read == 0 {
            return;
        }
        raw.extend_from_slice(&chunk[..read]);
        let text = String::from_utf8_lossy(&raw).to_string();
        let Some((head, body)) = text.split_once("\r\n\r\n") else {
            continue;
        };
        let wanted = head
            .lines()
            .find_map(|line| {
                line.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .and_then(|v| v.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        if body.len() >= wanted {
            seen.lock().await.push(head.to_owned());
            break;
        }
    }
    let _ = tls
        .write_all(
            b"HTTP/1.1 200 OK\r\nETag: \"abc\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
    let _ = tls.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn s3_put_over_https_is_signed_and_verified_by_rustls() {
    install_tls_provider();
    let key = rcgen::KeyPair::generate().expect("key");
    let cert = rcgen::CertificateParams::new(vec!["localhost".to_owned()])
        .expect("params")
        .self_signed(&key)
        .expect("certificate");
    let config = ServerConfig::builder_with_provider(Arc::new(default_provider()))
        .with_safe_default_protocol_versions()
        .expect("versions")
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der())),
        )
        .expect("server config");
    let acceptor = TlsAcceptor::from(Arc::new(config));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let server_seen = Arc::clone(&seen);
    tokio::spawn(async move {
        while let Ok((tcp, _)) = listener.accept().await {
            tokio::spawn(serve_once(acceptor.clone(), tcp, Arc::clone(&server_seen)));
        }
    });

    let store = AmazonS3Builder::new()
        .with_bucket_name("bucket")
        .with_region("us-east-1")
        .with_endpoint(format!("https://localhost:{port}"))
        .with_virtual_hosted_style_request(false)
        .with_access_key_id("AKIDEXAMPLE")
        .with_secret_access_key("secret")
        .with_client_options(ClientOptions::new().with_root_certificate(
            Certificate::from_pem(cert.pem().as_bytes()).expect("root certificate"),
        ))
        .build()
        .expect("build s3 store");
    store
        .put(
            &Path::from("dir/object"),
            PutPayload::from_static(b"payload"),
        )
        .await
        .expect("put over https");

    let heads = seen.lock().await;
    let head = heads.first().expect("the server saw the request");
    assert!(head.starts_with("PUT /bucket/dir/object "), "{head}");
    assert!(
        head.to_ascii_lowercase()
            .contains("authorization: aws4-hmac-sha256 credential=akidexample/"),
        "request must be signed: {head}"
    );
}
