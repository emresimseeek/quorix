//! Integration tests for mandatory node-to-node mTLS, X.509 DN/SAN allowlist enforcement,
//! and zero-drop hot certificate reload across all 3 planes (QUIC and TCP+TLS).

use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::time::Duration;

use quorix_common::NodeId;
use quorix_transport::{
    EchoServerHandler, Plane, QuicConfig, QuicTlsConfig, QuicTransport, QuorixNetwork, RpcOpcode,
    SegmentFetchRequest, TcpTransport, TransportDnAllowlist, TransportFrame,
    TransportSearchRequest, sha256_fingerprint_hex,
};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose,
};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};

struct TestCa {
    params: CertificateParams,
    key: KeyPair,
    pem: String,
}

struct NodeCert {
    cert_pem: String,
    key_pem: String,
    fingerprint: String,
}

fn make_ca(cn: &str) -> TestCa {
    let key = KeyPair::generate().expect("ca key");
    let mut params = CertificateParams::new(Vec::new()).expect("ca params");
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, cn);
    params.distinguished_name = dn;
    let cert = params.self_signed(&key).expect("self-signed ca");
    TestCa {
        params,
        key,
        pem: cert.pem(),
    }
}

fn sign_node_cert(ca: &TestCa, cn: &str, sans: &[&str]) -> NodeCert {
    let key = KeyPair::generate().expect("leaf key");
    let mut params =
        CertificateParams::new(sans.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>())
            .expect("leaf params");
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
    NodeCert {
        cert_pem: cert.pem(),
        key_pem: key.serialize_pem(),
        fingerprint,
    }
}

fn loopback_config(name: &str) -> QuicConfig {
    QuicConfig::new(NodeId::new(name).expect("node id"))
        .with_bind_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
        .with_control_port(0)
        .with_data_port(0)
        .with_server_name("localhost")
        .with_plane_idle_timeout(Duration::from_secs(3600))
}

fn allowlist() -> TransportDnAllowlist {
    TransportDnAllowlist::from_patterns(["CN=node-*.quorix.local"]).expect("allowlist")
}

async fn exercise_plane<N: QuorixNetwork>(
    client: &N,
    target: &NodeId,
    plane: Plane,
) -> Result<(), String> {
    match plane {
        Plane::Control => {
            let frame = TransportFrame::new(RpcOpcode::Ping, b"ping".to_vec());
            client
                .send_control(target.clone(), frame)
                .await
                .map(|_| ())
                .map_err(|e| format!("{e}"))
        }
        Plane::Search => {
            let req = TransportSearchRequest {
                index: "idx".to_owned(),
                shard_id: 0,
                query_bytes: b"q".to_vec(),
                remaining_timeout_ms: 3_600_000,
                ..Default::default()
            };
            let mut rx = client
                .open_search_stream(target.clone(), req)
                .await
                .map_err(|e| format!("{e}"))?;
            match rx.recv().await {
                Some(Err(e)) => Err(format!("{e}")),
                _ => Ok(()),
            }
        }
        Plane::Bulk => {
            let req = SegmentFetchRequest {
                index: "idx".to_owned(),
                shard_id: 0,
                segment_id: "seg-0".to_owned(),
                file_name: ".qseg".to_owned(),
                ..Default::default()
            };
            let mut rx = client
                .fetch_segment_chunks(target.clone(), req)
                .await
                .map_err(|e| format!("{e}"))?;
            match rx.recv().await {
                Some(Err(e)) => Err(format!("{e}")),
                _ => Ok(()),
            }
        }
    }
}

fn observe_tcp_server_fingerprint(
    addr: std::net::SocketAddr,
    ca_pem: &str,
    client_cert: &NodeCert,
    alpn: &[u8],
) -> String {
    let mut roots = rustls::RootCertStore::empty();
    let ca_certs = CertificateDer::pem_slice_iter(ca_pem.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .expect("ca certs");
    roots.add_parsable_certificates(ca_certs);

    let chain = CertificateDer::pem_slice_iter(client_cert.cert_pem.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .expect("client chain");
    let key = PrivateKeyDer::from_pem_slice(client_cert.key_pem.as_bytes()).expect("client key");

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls13")
        .with_root_certificates(roots)
        .with_client_auth_cert(chain, key)
        .expect("client auth");
    cfg.alpn_protocols = vec![alpn.to_vec()];

    let mut tcp = std::net::TcpStream::connect(addr).expect("tcp connect");
    let server_name = ServerName::try_from("localhost").expect("sni");
    let mut conn = rustls::ClientConnection::new(Arc::new(cfg), server_name).expect("tls client");
    while conn.is_handshaking() {
        conn.complete_io(&mut tcp).expect("tls handshake io");
    }
    let peer = conn.peer_certificates().expect("peer certs");
    sha256_fingerprint_hex(peer[0].as_ref())
}

#[tokio::test]
async fn quic_mtls_enforces_ca_and_dn_allowlist_on_all_three_planes() {
    let ca = make_ca("quorix-test-ca");
    let rogue_ca = make_ca("rogue-ca");

    let server_cert = sign_node_cert(&ca, "node-server.quorix.local", &["localhost", "127.0.0.1"]);
    let good_client = sign_node_cert(&ca, "node-client.quorix.local", &["localhost", "127.0.0.1"]);
    let wrong_dn_client =
        sign_node_cert(&ca, "rogue-client.evil.local", &["localhost", "127.0.0.1"]);
    let untrusted_client = sign_node_cert(
        &rogue_ca,
        "node-client.quorix.local",
        &["localhost", "127.0.0.1"],
    );

    let server_tls = QuicTlsConfig::from_pem_mtls(
        server_cert.cert_pem.as_bytes(),
        server_cert.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("server tls");
    let server_id = NodeId::new("server").unwrap();
    let server = QuicTransport::bind(
        loopback_config("server"),
        server_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("server bind");

    // 1. Authorized peer succeeds on all 3 planes.
    let good_tls = QuicTlsConfig::from_pem_mtls(
        good_client.cert_pem.as_bytes(),
        good_client.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("good tls");
    let good = QuicTransport::bind(
        loopback_config("good"),
        good_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("good bind");
    good.register_peer(server_id.clone(), server.control_addr(), server.data_addr());
    for plane in Plane::ALL {
        let res = exercise_plane(good.as_ref(), &server_id, plane).await;
        assert!(
            res.is_ok(),
            "authorized QUIC peer should succeed on {plane:?}: {res:?}"
        );
    }

    // 2. Trusted-CA peer with non-allowlisted DN/SAN is rejected on all 3 planes.
    let wrong_dn_tls = QuicTlsConfig::from_pem_mtls(
        wrong_dn_client.cert_pem.as_bytes(),
        wrong_dn_client.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("wrong dn tls");
    let wrong_dn = QuicTransport::bind(
        loopback_config("wrong-dn"),
        wrong_dn_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("wrong dn bind");
    wrong_dn.register_peer(server_id.clone(), server.control_addr(), server.data_addr());
    for plane in Plane::ALL {
        assert!(
            exercise_plane(wrong_dn.as_ref(), &server_id, plane)
                .await
                .is_err(),
            "non-allowlisted QUIC peer must be rejected on {plane:?}"
        );
    }

    // 3. Untrusted-CA peer is rejected on all 3 planes.
    let untrusted_tls = QuicTlsConfig::from_pem_mtls(
        untrusted_client.cert_pem.as_bytes(),
        untrusted_client.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("untrusted tls");
    let untrusted = QuicTransport::bind(
        loopback_config("untrusted"),
        untrusted_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("untrusted bind");
    untrusted.register_peer(server_id.clone(), server.control_addr(), server.data_addr());
    for plane in Plane::ALL {
        assert!(
            exercise_plane(untrusted.as_ref(), &server_id, plane)
                .await
                .is_err(),
            "untrusted-CA QUIC peer must be rejected on {plane:?}"
        );
    }

    good.shutdown().await;
    wrong_dn.shutdown().await;
    untrusted.shutdown().await;
    server.shutdown().await;
}

#[tokio::test]
async fn tcp_mtls_enforces_ca_and_dn_allowlist_and_hot_reloads_without_dropping_plane0() {
    let ca = make_ca("quorix-test-ca");
    let rogue_ca = make_ca("rogue-ca");

    let server_cert_v1 =
        sign_node_cert(&ca, "node-server.quorix.local", &["localhost", "127.0.0.1"]);
    let server_cert_v2 = sign_node_cert(
        &ca,
        "node-server-v2.quorix.local",
        &["localhost", "127.0.0.1"],
    );
    let good_client = sign_node_cert(&ca, "node-client.quorix.local", &["localhost", "127.0.0.1"]);
    let wrong_dn_client =
        sign_node_cert(&ca, "rogue-client.evil.local", &["localhost", "127.0.0.1"]);
    let untrusted_client = sign_node_cert(
        &rogue_ca,
        "node-client.quorix.local",
        &["localhost", "127.0.0.1"],
    );

    let server_tls = QuicTlsConfig::from_pem_mtls(
        server_cert_v1.cert_pem.as_bytes(),
        server_cert_v1.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("server tls");
    let server_id = NodeId::new("server").unwrap();
    let server = TcpTransport::bind(
        loopback_config("server"),
        server_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("server bind");

    // 1. Authorized peer succeeds on all 3 planes.
    let good_tls = QuicTlsConfig::from_pem_mtls(
        good_client.cert_pem.as_bytes(),
        good_client.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("good tls");
    let good = TcpTransport::bind(
        loopback_config("good"),
        good_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("good bind");
    good.register_peer(server_id.clone(), server.control_addr(), server.data_addr());
    for plane in Plane::ALL {
        let res = exercise_plane(good.as_ref(), &server_id, plane).await;
        assert!(
            res.is_ok(),
            "authorized TCP peer should succeed on {plane:?}: {res:?}"
        );
    }

    // 2. Trusted-CA peer with non-allowlisted DN/SAN is rejected on all 3 planes.
    let wrong_dn_tls = QuicTlsConfig::from_pem_mtls(
        wrong_dn_client.cert_pem.as_bytes(),
        wrong_dn_client.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("wrong dn tls");
    let wrong_dn = TcpTransport::bind(
        loopback_config("wrong-dn"),
        wrong_dn_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("wrong dn bind");
    wrong_dn.register_peer(server_id.clone(), server.control_addr(), server.data_addr());
    for plane in Plane::ALL {
        assert!(
            exercise_plane(wrong_dn.as_ref(), &server_id, plane)
                .await
                .is_err(),
            "non-allowlisted TCP peer must be rejected on {plane:?}"
        );
    }

    // 3. Untrusted-CA peer is rejected on all 3 planes.
    let untrusted_tls = QuicTlsConfig::from_pem_mtls(
        untrusted_client.cert_pem.as_bytes(),
        untrusted_client.key_pem.as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        allowlist(),
    )
    .expect("untrusted tls");
    let untrusted = TcpTransport::bind(
        loopback_config("untrusted"),
        untrusted_tls,
        Arc::new(EchoServerHandler),
    )
    .await
    .expect("untrusted bind");
    untrusted.register_peer(server_id.clone(), server.control_addr(), server.data_addr());
    for plane in Plane::ALL {
        assert!(
            exercise_plane(untrusted.as_ref(), &server_id, plane)
                .await
                .is_err(),
            "untrusted-CA TCP peer must be rejected on {plane:?}"
        );
    }

    // 4. Hot-reload server certificate to v2 while Plane 0 connection remains active.
    let control_addr = server.control_addr();
    let fp_before = tokio::task::spawn_blocking({
        let ca_pem = ca.pem.clone();
        let client_cert = NodeCert {
            cert_pem: good_client.cert_pem.clone(),
            key_pem: good_client.key_pem.clone(),
            fingerprint: good_client.fingerprint.clone(),
        };
        move || {
            observe_tcp_server_fingerprint(
                control_addr,
                &ca_pem,
                &client_cert,
                quorix_transport::CONTROL_ALPN,
            )
        }
    })
    .await
    .expect("observe before");
    assert_eq!(fp_before, server_cert_v1.fingerprint);

    let report = server
        .reload_transport_certs_pem(
            server_cert_v2.cert_pem.as_bytes(),
            server_cert_v2.key_pem.as_bytes(),
        )
        .expect("hot reload v2");
    assert_eq!(report.generation, 2);
    assert_eq!(report.cert_sha256_fingerprint, server_cert_v2.fingerprint);

    // Existing Plane 0 control connection remains healthy (0 dropped heartbeats).
    for seq in 0..5 {
        let frame = TransportFrame::new(RpcOpcode::Ping, format!("hb-{seq}").into_bytes());
        let resp = good
            .send_control(server_id.clone(), frame)
            .await
            .expect("existing Plane 0 heartbeat must survive cert reload");
        assert_eq!(resp.payload, format!("hb-{seq}").into_bytes());
    }

    // Newly established connection observes rotated v2 fingerprint.
    let fp_after = tokio::task::spawn_blocking({
        let ca_pem = ca.pem.clone();
        let client_cert = NodeCert {
            cert_pem: good_client.cert_pem.clone(),
            key_pem: good_client.key_pem.clone(),
            fingerprint: good_client.fingerprint.clone(),
        };
        move || {
            observe_tcp_server_fingerprint(
                control_addr,
                &ca_pem,
                &client_cert,
                quorix_transport::CONTROL_ALPN,
            )
        }
    })
    .await
    .expect("observe after");
    assert_eq!(fp_after, server_cert_v2.fingerprint);

    good.shutdown().await;
    wrong_dn.shutdown().await;
    untrusted.shutdown().await;
    server.shutdown().await;
}
