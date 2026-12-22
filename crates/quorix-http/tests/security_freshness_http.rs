//! End-to-end HTTP test: coordinator fail-closed `last_leader_contact_ms`
//! enforcement on `GET /_search` returning `200 OK` when fresh and `503 security_exception`
//! once `SimClock` advances past `security.max_staleness_ms`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::{TokioExecutor, TokioIo};
use quorix_common::{
    ApplyOutcome, BoxFuture, BreakerLimits, ClusterState, ClusterStateDelta, IndexUuid,
    LocalWalMetadataStore, MetadataStore, QuorixClock, QuorixResult, SimClock,
};
use quorix_http::{
    CoreHttpHandler, FullBytesBody, HttpServerConfig, NodeHandshakeInfo,
    QUORIX_SECURITY_EPOCH_HEADER, QuorixHttpServer, SingleNodeEngine,
};
use quorix_security::{CoordinatorFreshnessGuard, SecurityFreshnessConfig};
use serde_json::Value;
use tokio::net::TcpStream;

struct SimMetadataStore {
    inner: LocalWalMetadataStore,
    last_leader_contact_ms: AtomicU64,
}

impl SimMetadataStore {
    fn new(initial_contact_ms: u64) -> Self {
        Self {
            inner: LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([9u8; 16]), "coord-http"),
            last_leader_contact_ms: AtomicU64::new(initial_contact_ms),
        }
    }

    fn set_last_leader_contact_ms(&self, ms: u64) {
        self.last_leader_contact_ms.store(ms, Ordering::Release);
    }

    fn advance_epoch_to(&self, target_epoch: u64) {
        self.inner
            .apply_delta_sync(ClusterStateDelta::AdvanceSecurityEpoch {
                new_epoch: Some(target_epoch),
            })
            .expect("advance security_epoch");
    }
}

impl MetadataStore for SimMetadataStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.inner.current_state()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        self.last_leader_contact_ms.load(Ordering::Acquire)
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.inner.wait_for_security_epoch(epoch, timeout)
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        self.inner.apply_delta(delta)
    }
}

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("response body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

async fn get_search(addr: SocketAddr) -> (StatusCode, hyper::HeaderMap, Value) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("http1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(Method::GET)
        .uri("/_search")
        .header("host", addr.to_string())
        .body(FullBytesBody::empty())
        .expect("build request");

    let resp = sender.send_request(req).await.expect("send request");
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = read_response_bytes(resp.into_body()).await;
    let json: Value = serde_json::from_slice(&bytes).expect("valid JSON response");
    (status, headers, json)
}

#[tokio::test]
async fn search_fails_closed_with_503_security_exception_when_coordinator_is_stale() {
    let _ = TokioExecutor::new();
    let clock = Arc::new(SimClock::new(20_000));
    let metadata = Arc::new(SimMetadataStore::new(20_000));
    metadata.advance_epoch_to(7);

    let guard = Arc::new(CoordinatorFreshnessGuard::new(
        Arc::clone(&metadata) as Arc<dyn MetadataStore>,
        Arc::clone(&clock) as Arc<dyn QuorixClock>,
        SecurityFreshnessConfig::default().with_max_staleness_ms(5_000),
    ));

    let engine = SingleNodeEngine::new().expect("engine");
    engine.set_security_freshness_guard(Some(Arc::clone(&guard)));
    assert!(engine.security_freshness_guard().is_some());

    let limit = 256 * 1024 * 1024;
    let breakers = quorix_common::CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    );
    let cfg = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
    let server = QuorixHttpServer::bind(cfg, breakers)
        .await
        .expect("bind")
        .with_security_freshness_guard(Arc::clone(&guard));
    let addr = server.local_addr();
    let handle = server.start(Arc::new(CoreHttpHandler::new(
        engine,
        NodeHandshakeInfo::default(),
    )));

    // Fresh coordinator -> 200 OK stamped with x-quorix-security-epoch: 7.
    let (status, headers, _body) = get_search(addr).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers
            .get(QUORIX_SECURITY_EPOCH_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("7")
    );

    // Advance SimClock past security.max_staleness_ms -> immediate 503 security_exception.
    clock.advance_ms(5_001);
    let (status, _headers, body) = get_search(addr).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["status"], 503);
    assert_eq!(body["error"]["type"], "security_exception");
    assert_eq!(body["error"]["root_cause"][0]["type"], "security_exception");

    // Leader contact resumes -> coordinator recovers cleanly.
    metadata.set_last_leader_contact_ms(25_001);
    let (status, headers, _body) = get_search(addr).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers
            .get(QUORIX_SECURITY_EPOCH_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some("7")
    );

    handle.shutdown_and_wait().await.expect("shutdown");
}
