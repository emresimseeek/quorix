//! Streamed node calls over loopback on QUIC, TCP+TLS and the adaptive transport.
//!
//! Nothing here depends on timing for its result. Waits are on events (a handler saw its
//! cancellation, a stream ended); the timeouts only stop a hung test.

use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{BoxFuture, NodeId, QuorixResult};
use quorix_transport::config::test_support::{
    LoopbackCertificates, generate_loopback_certificates,
};
use quorix_transport::{
    AdaptiveTransport, BulkWalBatch, CALL_CHUNK_BYTES, CallClass, CallPeer, EchoServerHandler,
    NodeCallContext, NodeCallError, NodeCallRequest, NodeCallResponse, Plane, QuicConfig,
    QuicServerHandler, QuicTlsConfig, QuicTransport, QuorixNetwork, SearchHitBlock,
    SegmentChunkBlock, SegmentFetchRequest, TcpTransport, TransportDnAllowlist, TransportFrame,
    TransportMode, TransportSearchRequest, body_channel,
};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose,
};
use tokio::sync::Notify;

const HANG_GUARD: Duration = Duration::from_secs(120);

async fn guard<F: Future>(future: F) -> F::Output {
    tokio::time::timeout(HANG_GUARD, future)
        .await
        .expect("test step hung")
}

fn pattern(offset: usize, len: usize) -> Vec<u8> {
    (offset..offset + len)
        .map(|o| (o ^ (o >> 8) ^ (o >> 16)) as u8)
        .collect()
}

#[derive(Default)]
struct CallHandler {
    echo: EchoServerHandler,
    invoked: AtomicU64,
    started: Notify,
    cancel_seen: Notify,
    last_peer: Mutex<Option<CallPeer>>,
}

impl QuicServerHandler for CallHandler {
    fn handle_control(
        &self,
        peer: SocketAddr,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        self.echo.handle_control(peer, frame)
    }

    fn handle_bulk_wal(
        &self,
        peer: SocketAddr,
        mapping_version: u64,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        self.echo.handle_bulk_wal(peer, mapping_version, batch)
    }

    fn handle_search_stream(
        &self,
        peer: SocketAddr,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        self.echo.handle_search_stream(peer, req)
    }

    fn handle_segment_fetch(
        &self,
        peer: SocketAddr,
        req: SegmentFetchRequest,
        mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>> {
        self.echo.handle_segment_fetch(peer, req, mapping_version)
    }

    fn handle_node_call(
        &self,
        mut call: NodeCallContext,
    ) -> BoxFuture<'_, Result<(), NodeCallError>> {
        Box::pin(async move {
            self.invoked.fetch_add(1, Ordering::SeqCst);
            *self
                .last_peer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(call.peer.clone());
            match call.method.as_str() {
                // Answers the header, then the body as it arrives.
                "echo" => {
                    call.respond.send(call.header.clone()).await?;
                    while let Some(chunk) = call.body.recv().await? {
                        call.respond.send(chunk).await?;
                    }
                    Ok(())
                }
                // Answers `total` patterned bytes; `total` is the header.
                "generate" => {
                    let total = u64::from_le_bytes(
                        call.header
                            .as_slice()
                            .try_into()
                            .map_err(|_| NodeCallError::unsupported_method("generate"))?,
                    ) as usize;
                    let mut offset = 0;
                    while offset < total {
                        let len = CALL_CHUNK_BYTES.min(total - offset);
                        call.respond.send(pattern(offset, len)).await?;
                        offset += len;
                    }
                    Ok(())
                }
                "fail" => Err(NodeCallError::new(
                    409,
                    "version_conflict_engine_exception",
                    "boom",
                    true,
                )),
                // Rejects without reading the body.
                "reject" => Err(NodeCallError::new(
                    429,
                    "rejected_execution_exception",
                    "busy",
                    false,
                )),
                "wait" => {
                    self.started.notify_one();
                    call.cancel.cancelled().await;
                    self.cancel_seen.notify_one();
                    Err(NodeCallError::cancelled("cancelled"))
                }
                "first_then_wait" => {
                    call.respond.send(vec![7; 10]).await?;
                    self.started.notify_one();
                    call.cancel.cancelled().await;
                    self.cancel_seen.notify_one();
                    Err(NodeCallError::cancelled("cancelled"))
                }
                other => Err(NodeCallError::unsupported_method(other)),
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Quic,
    Tcp,
    Adaptive,
}

enum Transport {
    Quic(Arc<QuicTransport>),
    Tcp(Arc<TcpTransport>),
    Adaptive(Arc<AdaptiveTransport>),
}

struct Node {
    id: NodeId,
    transport: Transport,
    handler: Arc<CallHandler>,
}

impl Node {
    fn net(&self) -> Arc<dyn QuorixNetwork> {
        match &self.transport {
            Transport::Quic(t) => Arc::clone(t) as Arc<dyn QuorixNetwork>,
            Transport::Tcp(t) => Arc::clone(t) as Arc<dyn QuorixNetwork>,
            Transport::Adaptive(t) => Arc::clone(t) as Arc<dyn QuorixNetwork>,
        }
    }

    fn control_addr(&self) -> SocketAddr {
        match &self.transport {
            Transport::Quic(t) => t.control_addr(),
            Transport::Tcp(t) => t.control_addr(),
            Transport::Adaptive(t) => t.control_addr(),
        }
    }

    fn data_addr(&self) -> SocketAddr {
        match &self.transport {
            Transport::Quic(t) => t.data_addr(),
            Transport::Tcp(t) => t.data_addr(),
            Transport::Adaptive(t) => t.data_addr(),
        }
    }

    fn know(&self, other: &Node) {
        self.register(other.id.clone(), other.control_addr(), other.data_addr());
    }

    fn register(&self, peer: NodeId, control: SocketAddr, data: SocketAddr) {
        match &self.transport {
            Transport::Quic(t) => t.register_peer(peer, control, data),
            Transport::Tcp(t) => t.register_peer(peer, control, data),
            Transport::Adaptive(t) => t.register_peer(peer, control, data),
        }
    }

    fn remove(&self, peer: &NodeId) {
        match &self.transport {
            Transport::Quic(t) => t.remove_peer(peer),
            Transport::Tcp(t) => t.remove_peer(peer),
            Transport::Adaptive(t) => t.remove_peer(peer),
        }
    }

    fn set_cluster_uuid(&self, uuid: &str) {
        match &self.transport {
            Transport::Quic(t) => t.set_cluster_uuid(uuid),
            Transport::Tcp(t) => t.set_cluster_uuid(uuid),
            Transport::Adaptive(t) => t.set_cluster_uuid(uuid),
        }
    }

    async fn shutdown(&self) {
        match &self.transport {
            Transport::Quic(t) => t.shutdown().await,
            Transport::Tcp(t) => t.shutdown().await,
            Transport::Adaptive(t) => t.shutdown().await,
        }
    }

    fn call(
        &self,
        peer: &Node,
        request: NodeCallRequest,
    ) -> BoxFuture<'static, Result<NodeCallResponse, NodeCallError>> {
        let net = self.net();
        let peer = peer.id.clone();
        Box::pin(async move { net.node_call(peer, request).await })
    }
}

fn node_tls(certs: &LoopbackCertificates) -> QuicTlsConfig {
    QuicTlsConfig::from_pem(
        certs.server_cert_pem.as_bytes(),
        certs.server_key_pem.as_bytes(),
        certs.ca_pem.as_bytes(),
        "localhost",
    )
    .expect("tls config")
}

fn config(name: &str, cluster: &str, uuid: &str) -> QuicConfig {
    QuicConfig::new(NodeId::new(name).expect("node id"))
        .with_bind_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
        .with_control_port(0)
        .with_data_port(0)
        .with_cluster_name(cluster)
        .with_cluster_uuid(uuid)
        .with_connect_timeout(Duration::from_secs(60))
}

async fn start(kind: Kind, config: QuicConfig, tls: QuicTlsConfig) -> Node {
    let id = config.node_id.clone();
    let handler = Arc::new(CallHandler::default());
    let transport = match kind {
        Kind::Quic => Transport::Quic(
            QuicTransport::bind(config, tls, handler.clone())
                .await
                .expect("bind quic"),
        ),
        Kind::Tcp => Transport::Tcp(
            TcpTransport::bind(config, tls, handler.clone())
                .await
                .expect("bind tcp"),
        ),
        Kind::Adaptive => Transport::Adaptive(
            AdaptiveTransport::bind(config, tls, handler.clone(), TransportMode::AutoFallback)
                .await
                .expect("bind adaptive"),
        ),
    };
    Node {
        id,
        transport,
        handler,
    }
}

/// Two nodes of one cluster that know each other.
async fn pair(kind: Kind) -> (Node, Node) {
    let certs = generate_loopback_certificates().expect("certs");
    let a = start(kind, config("node-a", "test", ""), node_tls(&certs)).await;
    let b = start(kind, config("node-b", "test", ""), node_tls(&certs)).await;
    a.know(&b);
    b.know(&a);
    (a, b)
}

fn request(class: CallClass, method: &str, header: &[u8]) -> NodeCallRequest {
    NodeCallRequest::new(class, method, header.to_vec(), Duration::from_secs(60))
}

/// Result of a whole call, whether the failure comes at the start or in the stream.
async fn finish(
    call: BoxFuture<'_, Result<NodeCallResponse, NodeCallError>>,
    limit: usize,
) -> Result<Vec<u8>, NodeCallError> {
    guard(async { call.await?.collect(limit).await }).await
}

const KINDS: [Kind; 3] = [Kind::Quic, Kind::Tcp, Kind::Adaptive];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn large_body_and_large_answer_stream_through() {
    for kind in KINDS {
        let (a, b) = pair(kind).await;
        const CHUNKS: usize = 24;
        const CHUNK: usize = 512 * 1024;

        let (sender, body) = body_channel(4);
        let producer = tokio::spawn(async move {
            for i in 0..CHUNKS {
                sender
                    .send(pattern(i * CHUNK, CHUNK))
                    .await
                    .expect("body chunk");
            }
            sender.finish();
        });
        let req = request(CallClass::Bulk, "echo", b"header").with_body_stream(body);
        let mut response = guard(a.call(&b, req)).await.expect("call starts");
        let first = guard(response.chunks.recv())
            .await
            .expect("header")
            .expect("data");
        assert_eq!(first, b"header", "{kind:?}");
        let mut offset = 0;
        while let Some(chunk) = guard(response.chunks.recv()).await.expect("answer chunk") {
            assert_eq!(chunk, pattern(offset, chunk.len()), "{kind:?} at {offset}");
            offset += chunk.len();
        }
        assert_eq!(offset, CHUNKS * CHUNK, "{kind:?}");
        guard(producer).await.expect("producer");

        let total = 20 * 1024 * 1024usize;
        let req = request(CallClass::Bulk, "generate", &(total as u64).to_le_bytes());
        let mut response = guard(a.call(&b, req)).await.expect("generate starts");
        let mut offset = 0;
        while let Some(chunk) = guard(response.chunks.recv())
            .await
            .expect("generated chunk")
        {
            assert_eq!(chunk, pattern(offset, chunk.len()), "{kind:?} at {offset}");
            offset += chunk.len();
        }
        assert_eq!(offset, total, "{kind:?}");

        let peer = b
            .handler
            .last_peer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("handler saw the caller");
        assert_eq!(peer.node_id, a.id);
        assert_eq!(peer.node_name, "node-a");
        assert!(!peer.authenticated, "plain TLS does not authenticate peers");

        // Control calls use their own connection and the same engine.
        let small = finish(
            a.call(&b, request(CallClass::Control, "echo", b"ping")),
            1024,
        )
        .await
        .expect("control call");
        assert_eq!(small, b"ping");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deadline_ends_a_call_over_the_network() {
    for kind in KINDS {
        let (a, b) = pair(kind).await;
        let req = NodeCallRequest::new(
            CallClass::Control,
            "wait",
            Vec::new(),
            Duration::from_millis(200),
        );
        // The handler never answers, so only the deadline can end the call. It may pass before
        // the handler runs; what the handler sees is proven over streams in memory.
        let err = finish(a.call(&b, req), 16).await.expect_err("deadline");
        assert_eq!(err.status, 408, "{kind:?}: {err}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropping_the_answer_cancels_the_handler() {
    for kind in KINDS {
        let (a, b) = pair(kind).await;
        let mut response = guard(a.call(&b, request(CallClass::Bulk, "first_then_wait", b"")))
            .await
            .expect("call starts");
        let first = guard(response.chunks.recv())
            .await
            .expect("chunk")
            .expect("data");
        assert_eq!(first.len(), 10);
        drop(response);
        guard(b.handler.cancel_seen.notified()).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answer_that_ends_early_stops_the_body_producer() {
    for kind in KINDS {
        let (a, b) = pair(kind).await;
        let (sender, body) = body_channel(2);
        let producer = tokio::spawn(async move {
            // 640 MiB can never be accepted by a receiver that has stopped reading.
            for i in 0..10_000usize {
                if sender.send(pattern(i, CALL_CHUNK_BYTES)).await.is_err() {
                    return true;
                }
            }
            false
        });
        let req = request(CallClass::Bulk, "reject", b"").with_body_stream(body);
        let err = finish(a.call(&b, req), 16).await.expect_err("rejected");
        assert_eq!(err.status, 429, "{kind:?}: {err}");
        assert!(!err.may_have_executed);
        assert!(
            guard(producer).await.expect("producer"),
            "{kind:?}: producer was never stopped"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stream_cut_by_a_dying_peer_is_an_error_not_a_short_answer() {
    for kind in [Kind::Quic, Kind::Tcp] {
        let (a, b) = pair(kind).await;
        let mut response = guard(a.call(&b, request(CallClass::Bulk, "first_then_wait", b"")))
            .await
            .expect("call starts");
        assert_eq!(
            guard(response.chunks.recv()).await.expect("chunk"),
            Some(vec![7; 10])
        );
        b.shutdown().await;
        let err = guard(response.chunks.recv()).await.expect_err("cut");
        assert_eq!(err.error_type, "node_disconnected_exception", "{kind:?}");
        assert!(err.may_have_executed);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_never_repeats_a_call_that_may_have_executed() {
    let certs = generate_loopback_certificates().expect("certs");
    let a = start(
        Kind::Adaptive,
        config("node-a", "test", ""),
        node_tls(&certs),
    )
    .await;
    let b = start(
        Kind::Adaptive,
        config("node-b", "test", ""),
        node_tls(&certs),
    )
    .await;
    a.know(&b);
    let Transport::Adaptive(b_transport) = &b.transport else {
        unreachable!("started as adaptive")
    };
    let b_quic = Arc::clone(b_transport.quic().expect("quic"));

    let call = tokio::spawn({
        let net = a.net();
        let peer = b.id.clone();
        async move {
            net.node_call(peer, request(CallClass::Bulk, "wait", b""))
                .await
        }
    });
    guard(b.handler.started.notified()).await;
    // QUIC dies while the handler runs; TCP of the same peer stays up.
    b_quic.shutdown().await;
    let result = guard(call).await.expect("join");
    let err = match result {
        Ok(response) => guard(response.collect(16)).await.expect_err("cut"),
        Err(err) => err,
    };
    assert!(err.may_have_executed, "{err}");
    assert_eq!(
        b.handler.invoked.load(Ordering::SeqCst),
        1,
        "the handler must have run exactly once"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_errors_cross_the_wire() {
    for kind in KINDS {
        let (a, b) = pair(kind).await;
        let err = finish(a.call(&b, request(CallClass::Control, "fail", b"")), 16)
            .await
            .expect_err("handler error");
        assert_eq!(err.status, 409, "{kind:?}");
        assert_eq!(err.error_type, "version_conflict_engine_exception");
        assert_eq!(err.reason, "boom");
        assert!(err.may_have_executed);

        let err = finish(a.call(&b, request(CallClass::Bulk, "nope", b"")), 16)
            .await
            .expect_err("unknown method");
        assert_eq!(err.status, 400, "{kind:?}");
        assert_eq!(err.error_type, "illegal_argument_exception");
        assert!(err.reason.contains("nope"));
        assert!(!err.may_have_executed);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn peers_of_another_cluster_are_refused() {
    for kind in KINDS {
        let certs = generate_loopback_certificates().expect("certs");
        let a = start(kind, config("node-a", "red", ""), node_tls(&certs)).await;
        let b = start(kind, config("node-b", "blue", ""), node_tls(&certs)).await;
        a.know(&b);
        b.know(&a);

        let err = finish(a.call(&b, request(CallClass::Control, "echo", b"x")), 16)
            .await
            .expect_err("other cluster name");
        assert!(
            err.reason.contains("blue") && err.reason.contains("red"),
            "{kind:?}: {err}"
        );
        assert!(!err.may_have_executed);
        assert_eq!(b.handler.invoked.load(Ordering::SeqCst), 0);
        assert!(
            guard(a.net().peer_capabilities(b.id.clone()))
                .await
                .is_err()
        );
    }

    for kind in KINDS {
        let certs = generate_loopback_certificates().expect("certs");
        let a = start(kind, config("node-a", "red", "uuid-1"), node_tls(&certs)).await;
        let b = start(kind, config("node-b", "red", "uuid-2"), node_tls(&certs)).await;
        let fresh = start(kind, config("node-c", "red", ""), node_tls(&certs)).await;
        a.know(&b);
        a.know(&fresh);
        let err = finish(a.call(&b, request(CallClass::Control, "echo", b"x")), 16)
            .await
            .expect_err("other cluster uuid");
        assert!(
            err.reason.contains("uuid-1") && err.reason.contains("uuid-2"),
            "{kind:?}: {err}"
        );
        assert_eq!(b.handler.invoked.load(Ordering::SeqCst), 0);

        // A node that has no uuid yet is accepted, and the uuid can be learned later.
        let ok = finish(
            a.call(&fresh, request(CallClass::Control, "echo", b"x")),
            16,
        )
        .await
        .expect("node without uuid");
        assert_eq!(ok, b"x");
        fresh.set_cluster_uuid("uuid-9");
        assert!(
            finish(
                a.call(&fresh, request(CallClass::Control, "echo", b"x")),
                16
            )
            .await
            .is_err(),
            "{kind:?}: a known, different uuid is refused"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unreachable_peers_are_reported_as_unreachable() {
    for kind in KINDS {
        let certs = generate_loopback_certificates().expect("certs");
        // Only the dead address needs the short connect timeout; a longer wait
        // makes the result more certain, not less.
        let a = start(
            kind,
            config("node-a", "test", "").with_connect_timeout(Duration::from_millis(500)),
            node_tls(&certs),
        )
        .await;
        // An address nobody listens on: bind and release a TCP port, use it for both protocols.
        let dead = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("bind")
            .local_addr()
            .expect("addr");
        let ghost = NodeId::new("ghost").expect("node id");
        a.register(ghost.clone(), dead, dead);
        let err = finish(
            a.net()
                .node_call(ghost, request(CallClass::Control, "echo", b"x")),
            16,
        )
        .await
        .expect_err("unreachable");
        assert!(err.is_unreachable(), "{kind:?}: {err}");
        assert!(!err.may_have_executed);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn peer_table_replaces_addresses_and_removes_peers() {
    for kind in [Kind::Quic, Kind::Tcp] {
        let certs = generate_loopback_certificates().expect("certs");
        let a = start(kind, config("node-a", "test", ""), node_tls(&certs)).await;
        let first = start(kind, config("node-b", "test", ""), node_tls(&certs)).await;
        a.know(&first);
        first.know(&a);
        let echoed = finish(a.call(&first, request(CallClass::Bulk, "echo", b"1")), 16)
            .await
            .expect("first address");
        assert_eq!(echoed, b"1");

        // The node comes back on other ports; the table is told the new address.
        let second = start(kind, config("node-b", "test", ""), node_tls(&certs)).await;
        second.know(&a);
        a.register(second.id.clone(), second.control_addr(), second.data_addr());
        let echoed = finish(a.call(&second, request(CallClass::Bulk, "echo", b"2")), 16)
            .await
            .expect("replaced address");
        assert_eq!(echoed, b"2");
        assert_eq!(second.handler.invoked.load(Ordering::SeqCst), 1, "{kind:?}");
        assert_eq!(first.handler.invoked.load(Ordering::SeqCst), 1, "{kind:?}");

        a.remove(&second.id);
        let err = finish(a.call(&second, request(CallClass::Bulk, "echo", b"3")), 16)
            .await
            .expect_err("removed");
        assert!(err.is_unreachable(), "{kind:?}: {err}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn self_signed_mode_accepts_any_peer_and_does_not_authenticate() {
    for kind in KINDS {
        let a = start(
            kind,
            config("node-a", "test", ""),
            QuicTlsConfig::self_signed_accept_any_peer("localhost").expect("self-signed"),
        )
        .await;
        let b = start(
            kind,
            config("node-b", "test", ""),
            QuicTlsConfig::self_signed_accept_any_peer("localhost").expect("self-signed"),
        )
        .await;
        a.know(&b);
        let echoed = finish(a.call(&b, request(CallClass::Bulk, "echo", b"hi")), 16)
            .await
            .expect("call between self-signed nodes");
        assert_eq!(echoed, b"hi");
        let peer = b
            .handler
            .last_peer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("peer");
        assert!(!peer.authenticated);
    }

    // The mode is a choice of the caller; certificate files that do not parse are an error.
    assert!(QuicTlsConfig::from_pem(b"", b"", b"", "localhost").is_err());
}

struct TestCa {
    params: CertificateParams,
    key: KeyPair,
    pem: String,
}

fn make_ca() -> TestCa {
    let key = KeyPair::generate().expect("ca key");
    let mut params = CertificateParams::new(Vec::new()).expect("ca params");
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, "node call test ca");
    params.distinguished_name = dn;
    let cert = params.self_signed(&key).expect("ca");
    TestCa {
        params,
        key,
        pem: cert.pem(),
    }
}

fn mtls_tls(ca: &TestCa, name: &str) -> QuicTlsConfig {
    let key = KeyPair::generate().expect("leaf key");
    let mut params = CertificateParams::new(vec!["localhost".to_owned(), "127.0.0.1".to_owned()])
        .expect("leaf params");
    params.is_ca = IsCa::NoCa;
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ServerAuth,
        ExtendedKeyUsagePurpose::ClientAuth,
    ];
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, format!("{name}.quorix.local"));
    params.distinguished_name = dn;
    let issuer = Issuer::new(ca.params.clone(), &ca.key);
    let cert = params.signed_by(&key, &issuer).expect("leaf");
    QuicTlsConfig::from_pem_mtls(
        cert.pem().as_bytes(),
        key.serialize_pem().as_bytes(),
        ca.pem.as_bytes(),
        "localhost",
        TransportDnAllowlist::from_patterns(["CN=node-*.quorix.local"]).expect("allowlist"),
    )
    .expect("mtls config")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mutual_tls_peers_are_reported_as_authenticated() {
    for kind in [Kind::Quic, Kind::Tcp] {
        let ca = make_ca();
        let a = start(kind, config("node-a", "test", ""), mtls_tls(&ca, "node-a")).await;
        let b = start(kind, config("node-b", "test", ""), mtls_tls(&ca, "node-b")).await;
        a.know(&b);
        let echoed = finish(a.call(&b, request(CallClass::Control, "echo", b"hi")), 16)
            .await
            .expect("mTLS call");
        assert_eq!(echoed, b"hi");
        let peer = b
            .handler
            .last_peer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .expect("peer");
        assert!(peer.authenticated, "{kind:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_id_stays_with_the_certificate_that_first_used_it() {
    for kind in [Kind::Quic, Kind::Tcp] {
        let ca = make_ca();
        let a = start(kind, config("node-a", "test", ""), mtls_tls(&ca, "node-a")).await;
        let b = start(kind, config("node-b", "test", ""), mtls_tls(&ca, "node-b")).await;
        // Another node with a valid certificate that names itself like the first one.
        let imposter = start(kind, config("node-a", "test", ""), mtls_tls(&ca, "node-x")).await;
        a.know(&b);
        imposter.know(&b);
        finish(a.call(&b, request(CallClass::Control, "echo", b"hi")), 16)
            .await
            .expect("the first node");
        let err = finish(
            imposter.call(&b, request(CallClass::Control, "echo", b"hi")),
            16,
        )
        .await
        .expect_err("the imposter");
        assert_eq!(err.status, 403, "{kind:?}");
        assert!(!err.may_have_executed);
        finish(
            a.call(&b, request(CallClass::Control, "echo", b"again")),
            16,
        )
        .await
        .expect("the first node keeps its id");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drop_data_connections_unless_keeps_matching_live_peer_and_drops_mismatch() {
    let ca = make_ca();
    let a = start(
        Kind::Quic,
        config("node-a", "test", ""),
        mtls_tls(&ca, "node-a"),
    )
    .await;
    let b = start(
        Kind::Quic,
        config("node-b", "test", ""),
        mtls_tls(&ca, "node-b"),
    )
    .await;
    a.know(&b);
    let Transport::Quic(qt) = &a.transport else {
        panic!("expected quic transport");
    };
    let echoed = finish(a.call(&b, request(CallClass::Bulk, "echo", b"keep")), 16)
        .await
        .expect("prime bulk connection");
    assert_eq!(echoed, b"keep");
    let before = b.handler.invoked.load(Ordering::Relaxed);
    qt.drop_data_connections_unless(&b.id, "echo", Duration::from_secs(5), |bytes| {
        bytes.is_empty()
    })
    .await;
    assert_eq!(b.handler.invoked.load(Ordering::Relaxed), before + 1);
    let echoed = finish(
        a.call(&b, request(CallClass::Bulk, "echo", b"still-open")),
        16,
    )
    .await
    .expect("bulk call after keep");
    assert_eq!(echoed, b"still-open");

    let active_before = qt.plane_stats(Plane::Bulk).active_connections;
    qt.drop_data_connections_unless(&b.id, "echo", Duration::from_secs(5), |_| false)
        .await;
    assert!(
        qt.plane_stats(Plane::Bulk).active_connections < active_before,
        "mismatching probe must close the pooled bulk connection"
    );
    let echoed = finish(
        a.call(&b, request(CallClass::Bulk, "echo", b"reconnected")),
        16,
    )
    .await
    .expect("bulk call reconnects after drop");
    assert_eq!(echoed, b"reconnected");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drop_connections_unless_keeps_matching_live_peer_and_drops_mismatch() {
    let ca = make_ca();
    let a = start(
        Kind::Quic,
        config("node-a", "test", ""),
        mtls_tls(&ca, "node-a"),
    )
    .await;
    let b = start(
        Kind::Quic,
        config("node-b", "test", ""),
        mtls_tls(&ca, "node-b"),
    )
    .await;
    a.know(&b);
    let Transport::Quic(qt) = &a.transport else {
        panic!("expected quic transport");
    };
    let control_echo = finish(a.call(&b, request(CallClass::Control, "echo", b"ctl")), 16)
        .await
        .expect("prime control connection");
    assert_eq!(control_echo, b"ctl");
    let bulk_echo = finish(a.call(&b, request(CallClass::Bulk, "echo", b"blk")), 16)
        .await
        .expect("prime bulk connection");
    assert_eq!(bulk_echo, b"blk");

    let control_before = qt.plane_stats(Plane::Control).active_connections;
    let bulk_before = qt.plane_stats(Plane::Bulk).active_connections;
    let invoked_before = b.handler.invoked.load(Ordering::Relaxed);
    qt.drop_connections_unless(&b.id, "echo", Duration::from_secs(5), |bytes| {
        bytes.is_empty()
    })
    .await;
    assert_eq!(
        b.handler.invoked.load(Ordering::Relaxed),
        invoked_before + 2
    );
    assert_eq!(
        qt.plane_stats(Plane::Control).active_connections,
        control_before
    );
    assert_eq!(qt.plane_stats(Plane::Bulk).active_connections, bulk_before);

    let probe_calls = std::sync::atomic::AtomicUsize::new(0);
    qt.drop_connections_unless(&b.id, "echo", Duration::from_secs(5), |_| {
        if probe_calls.fetch_add(1, Ordering::AcqRel) == 1 {
            assert!(
                qt.plane_stats(Plane::Control).active_connections < control_before,
                "control connection must be closed before bulk is dropped"
            );
        }
        false
    })
    .await;
    assert!(
        qt.plane_stats(Plane::Control).active_connections < control_before,
        "mismatching probe must close the pooled control connection"
    );
    assert!(
        qt.plane_stats(Plane::Bulk).active_connections < bulk_before,
        "mismatching probe must close the pooled bulk connection"
    );

    let control_re = finish(a.call(&b, request(CallClass::Control, "echo", b"ctl2")), 16)
        .await
        .expect("control call reconnects after drop");
    assert_eq!(control_re, b"ctl2");
    let bulk_re = finish(a.call(&b, request(CallClass::Bulk, "echo", b"blk2")), 16)
        .await
        .expect("bulk call reconnects after drop");
    assert_eq!(bulk_re, b"blk2");
}
