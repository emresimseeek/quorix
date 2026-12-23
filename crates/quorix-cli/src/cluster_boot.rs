//! Live multi-node HA cluster boot harness.
//!
//! Boots a real 3-node Quorix cluster with mTLS QUIC transports (`quorix-transport`), real
//! OpenRaft metadata quorum election (`quorix-raft`), and one [`SingleNodeEngine`] per data node.
//! Lightweight `cluster_manager`-only tiebreaker nodes participate in OpenRaft voting while
//! holding zero data shards and redirecting HTTP traffic to healthy data nodes.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterState, ClusterStateDelta, IndexUuid, MetadataStore, NodeId,
    QuorixError, QuorixResult, ThreadPoolRegistry, calculate_partitioned_shard_id,
    calculate_shard_id,
};
use quorix_http::{
    EngineMetadataStore, FullBytesBody, HeaderValue, HttpHandler, HttpRequestContext,
    HttpServerConfig, LOCATION, NodeHandshakeInfo, QuorixHttpServer, RefreshPolicy, Response,
    ServerHandle, SingleNodeEngine, StatusCode, SyncMetadataStore, UnifiedHttpHandler,
    WriteOptions,
};
use quorix_raft::{
    ClusterBootstrapConfig, LocalClusterRouter, OpenRaftMetadataStore, QuorixRaftNode,
    bootstrap_cluster_node,
};
use quorix_storage::SimStorageIo;
use quorix_transport::{
    BulkWalBatch, BulkWalOp, BulkWalOpKind, ControlRpcRequest, ControlRpcResponse,
    FLAG_IS_RESPONSE, QuicConfig, QuicServerHandler, QuicTransport, QuorixNetwork, RpcOpcode,
    TransportFrame, decode_message, encode_message,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::config::{NodeConfig, TransportTlsConfig};

/// Type alias for the cluster metadata layer.
pub type QuorixConfig = NodeConfig;

/// Concrete storage backend used by the live multi-node boot harness.
pub type ClusterStorage = SimStorageIo;

/// Concrete OpenRaft metadata store handle.
pub type ClusterRaftStore = Arc<OpenRaftMetadataStore<ClusterStorage>>;

const RPC_REFRESH: &str = "quorix.refresh";
const DEFAULT_BOOT_TIMEOUT: Duration = Duration::from_secs(10);

// Embedded long-lived test-only mTLS certificates (CN=quorix-node.quorix.local with both
// serverAuth and clientAuth EKUs, SANs localhost/quorix/127.0.0.1). Copied into each test temp
// directory so `transport.tls.*` file reload paths exercise real PEM files.
const TEST_TLS_CERT_PEM: &str = include_str!("../testdata/tls/tls.crt");
const TEST_TLS_KEY_PEM: &str = include_str!("../testdata/tls/tls.key");
const TEST_TLS_CA_PEM: &str = include_str!("../testdata/tls/ca.crt");

/// HTTP response returned by [`http_request`].
#[derive(Debug, Clone)]
pub struct HttpReply {
    /// HTTP status code.
    pub status: u16,
    /// Response body as UTF-8 text.
    pub body: String,
}

impl HttpReply {
    /// Parses the response body as JSON.
    pub fn json(&self) -> QuorixResult<serde_json::Value> {
        serde_json::from_str(&self.body).map_err(|err| QuorixError::Parsing {
            reason: format!("invalid JSON response: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })
    }
}

/// Minimal plain-HTTP client used by cluster harness tests.
pub async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
) -> QuorixResult<HttpReply> {
    let mut stream = tokio::net::TcpStream::connect(addr)
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP connect to {addr} failed: {err}"),
            caused_by: None,
        })?;
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(request.as_bytes())
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP write failed: {err}"),
            caused_by: None,
        })?;
    stream.flush().await.ok();
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("HTTP read failed: {err}"),
            caused_by: None,
        })?;
    let text = String::from_utf8_lossy(&raw);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return Err(QuorixError::Parsing {
            reason: "HTTP response missing header terminator".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok(HttpReply {
        status,
        body: body.to_owned(),
    })
}

fn transport_node_id(node_id: u64) -> NodeId {
    NodeId::new(format!("quorix-node-{node_id}")).expect("static transport node id")
}

/// Shared in-process registry connecting live cluster nodes.
struct ClusterShared {
    stores: RwLock<BTreeMap<u64, ClusterRaftStore>>,
    nodes: RwLock<BTreeMap<u64, Arc<NodeInner>>>,
    alive: RwLock<BTreeSet<u64>>,
    runtime: tokio::runtime::Handle,
    next_request_id: AtomicU64,
}

impl ClusterShared {
    fn new(runtime: tokio::runtime::Handle) -> Arc<Self> {
        Arc::new(Self {
            stores: RwLock::new(BTreeMap::new()),
            nodes: RwLock::new(BTreeMap::new()),
            alive: RwLock::new(BTreeSet::new()),
            runtime,
            next_request_id: AtomicU64::new(1),
        })
    }

    fn next_rpc_id(&self) -> u64 {
        self.next_request_id.fetch_add(1, Ordering::Relaxed)
    }

    fn register_store(&self, node_id: u64, store: ClusterRaftStore) {
        self.stores
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(node_id, store);
    }

    fn store(&self, node_id: u64) -> Option<ClusterRaftStore> {
        self.stores
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&node_id)
            .cloned()
    }

    fn register_node(&self, node_id: u64, inner: Arc<NodeInner>) {
        self.nodes
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(node_id, inner);
        self.alive
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(node_id);
    }

    fn mark_dead(&self, node_id: u64) {
        self.alive
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&node_id);
    }

    fn is_alive(&self, node_id: u64) -> bool {
        self.alive
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&node_id)
    }

    fn alive_data_peers(&self, exclude: u64) -> Vec<u64> {
        let alive = self.alive.read().unwrap_or_else(|p| p.into_inner());
        let nodes = self.nodes.read().unwrap_or_else(|p| p.into_inner());
        nodes
            .iter()
            .filter(|(id, inner)| {
                **id != exclude && alive.contains(id) && inner.engine.get().is_some()
            })
            .map(|(id, _)| *id)
            .collect()
    }

    fn healthy_data_http_addr(&self) -> Option<SocketAddr> {
        let alive = self.alive.read().unwrap_or_else(|p| p.into_inner());
        let nodes = self.nodes.read().unwrap_or_else(|p| p.into_inner());
        nodes
            .iter()
            .filter(|(id, inner)| alive.contains(id) && inner.engine.get().is_some())
            .filter_map(|(_, inner)| inner.http_addr.get().copied())
            .next()
    }

    /// Blocks an async metadata commit from synchronous engine code.
    ///
    /// Multi-node tests and the CLI use multi-thread Tokio runtimes; when called from inside a
    /// runtime context the future is driven on a dedicated helper thread via the runtime handle.
    fn block_on<F, T>(&self, fut: F) -> QuorixResult<T>
    where
        F: Future<Output = QuorixResult<T>> + Send + 'static,
        T: Send + 'static,
    {
        let handle = self.runtime.clone();
        if tokio::runtime::Handle::try_current().is_ok() {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(handle.block_on(fut));
            });
            rx.recv().map_err(|_| QuorixError::Internal {
                reason: "cluster metadata helper thread dropped result".to_owned(),
                caused_by: None,
            })?
        } else {
            handle.block_on(fut)
        }
    }
}

/// Bookkeeping shared between a cluster node, its transport handler, and its HTTP handler.
struct NodeInner {
    node_id: u64,
    name: String,
    shared: Arc<ClusterShared>,
    transport: OnceLock<Arc<QuicTransport>>,
    raft: OnceLock<ClusterRaftStore>,
    engine: OnceLock<Arc<SingleNodeEngine>>,
    http_addr: OnceLock<SocketAddr>,
    alive: AtomicBool,
}

impl NodeInner {
    fn transport(&self) -> QuorixResult<Arc<QuicTransport>> {
        self.transport
            .get()
            .cloned()
            .ok_or_else(|| QuorixError::Internal {
                reason: format!("node {} transport not initialized", self.node_id),
                caused_by: None,
            })
    }
}

// ---------------------------------------------------------------------------------------------
// QUIC transport server handler (refresh RPC + Plane 2 replication)
// ---------------------------------------------------------------------------------------------

struct ClusterQuicHandler {
    inner: Arc<NodeInner>,
}

impl QuicServerHandler for ClusterQuicHandler {
    fn handle_control(
        &self,
        _peer: SocketAddr,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            let opcode = frame.header.opcode;
            let request: ControlRpcRequest = decode_message(&frame.payload)?;
            let response = dispatch_control_rpc(&inner, request);
            let payload = encode_message(&response)?;
            Ok(TransportFrame::new(opcode, payload).with_flags(FLAG_IS_RESPONSE))
        })
    }

    fn handle_bulk_wal(
        &self,
        _peer: SocketAddr,
        _mapping_version: u64,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            apply_replicated_batch(&inner, &batch)?;
            Ok(TransportFrame::new(RpcOpcode::BulkWal, Vec::new()).with_flags(FLAG_IS_RESPONSE))
        })
    }

    fn handle_search_stream(
        &self,
        _peer: SocketAddr,
        _req: quorix_transport::TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<quorix_transport::SearchHitBlock>>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    fn handle_segment_fetch(
        &self,
        _peer: SocketAddr,
        _req: quorix_transport::SegmentFetchRequest,
        _mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<quorix_transport::SegmentChunkBlock>>> {
        Box::pin(async move { Ok(Vec::new()) })
    }
}

fn dispatch_control_rpc(inner: &Arc<NodeInner>, request: ControlRpcRequest) -> ControlRpcResponse {
    let mut response = ControlRpcResponse {
        request_id: request.request_id,
        ok: false,
        payload: Vec::new(),
        error: None,
        security_epoch: request.security_epoch,
    };
    if request.rpc_method != RPC_REFRESH {
        response.error = Some(format!(
            "unsupported control RPC method [{}]",
            request.rpc_method
        ));
        return response;
    }
    match inner.engine.get() {
        Some(engine) => {
            let expr = String::from_utf8_lossy(&request.payload).into_owned();
            let result = engine
                .resolve_indices(Some(expr.as_str()), true, true)
                .and_then(|targets| {
                    for name in targets {
                        engine.refresh_index(&name)?;
                    }
                    Ok(())
                });
            match result {
                Ok(()) => {
                    response.ok = true;
                    response.payload = b"ok".to_vec();
                }
                Err(err) => response.error = Some(err.to_string()),
            }
        }
        None => response.error = Some("tiebreaker has no data shard engine".to_owned()),
    }
    response
}

fn apply_replicated_batch(inner: &Arc<NodeInner>, batch: &BulkWalBatch) -> QuorixResult<()> {
    let Some(engine) = inner.engine.get() else {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "tiebreaker node {} rejected replicated data batch for [{}]",
                inner.name, batch.index
            ),
        });
    };
    engine.hydrate_indices_from_metadata()?;
    engine.sync_all_metadata()?;
    for op in &batch.operations {
        let opts = WriteOptions {
            create_only: matches!(op.kind, BulkWalOpKind::Create),
            refresh: RefreshPolicy::None,
            routing: op.routing.clone(),
            ..WriteOptions::default()
        };
        match op.kind {
            BulkWalOpKind::Index | BulkWalOpKind::Create | BulkWalOpKind::Update => {
                engine.index_doc(&batch.index, Some(&op.doc_id), &op.source, &opts)?;
            }
            BulkWalOpKind::Delete => {
                let _ = engine.delete_doc(&batch.index, &op.doc_id, &opts)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Raft-backed synchronous metadata adapter for SingleNodeEngine
// ---------------------------------------------------------------------------------------------

struct RaftEngineMetadataStore {
    node_id: u64,
    store: ClusterRaftStore,
    shared: Arc<ClusterShared>,
}

async fn apply_delta_via_leader(
    node_id: u64,
    store: ClusterRaftStore,
    shared: Arc<ClusterShared>,
    delta: ClusterStateDelta,
) -> QuorixResult<ApplyOutcome> {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut last_reason = format!("node {node_id} has no known Raft leader yet");
    loop {
        let leader_id = store.raft().current_leader().await;
        let target_store = leader_id.and_then(|id| shared.store(id));
        if let Some(target) = target_store {
            match target.apply_delta(delta.clone()).await {
                Ok(outcome) => return Ok(outcome),
                Err(err) if is_leader_redirect(&err) => last_reason = err.to_string(),
                Err(err) => return Err(err),
            }
        } else {
            last_reason = format!("node {node_id} has no known Raft leader yet");
        }
        if Instant::now() >= deadline {
            return Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "timed out forwarding metadata delta to Raft leader from node {node_id}: {last_reason}"
                ),
            });
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn is_leader_redirect(err: &QuorixError) -> bool {
    matches!(err, QuorixError::ServiceUnavailable { reason } if reason.contains("not Raft leader") || reason.contains("client_write"))
}

impl MetadataStore for RaftEngineMetadataStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.store.current_state()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        self.store.last_leader_contact_ms()
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.store.wait_for_security_epoch(epoch, timeout)
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        let node_id = self.node_id;
        let store = Arc::clone(&self.store);
        let shared = Arc::clone(&self.shared);
        Box::pin(async move { apply_delta_via_leader(node_id, store, shared, delta).await })
    }
}

impl SyncMetadataStore for RaftEngineMetadataStore {
    fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        let node_id = self.node_id;
        let store = Arc::clone(&self.store);
        let shared = Arc::clone(&self.shared);
        let shared_for_fut = Arc::clone(&shared);
        shared.block_on(async move {
            apply_delta_via_leader(node_id, store, shared_for_fut, delta).await
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Cluster-aware HTTP handler (replica write forwarding + refresh fan-out)
// ---------------------------------------------------------------------------------------------

struct ClusterHttpHandler {
    inner_handler: UnifiedHttpHandler,
    node: Arc<NodeInner>,
}

impl HttpHandler for ClusterHttpHandler {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        let inner_handler = &self.inner_handler;
        let node = Arc::clone(&self.node);
        Box::pin(async move {
            let group = ctx.matched.route.operation_group;
            let index_param = ctx.matched.param("index").map(str::to_owned);
            let id_param = ctx.matched.param("id").map(str::to_owned);
            let routing = ctx.query.extra.get("routing").cloned();
            let body = ctx.effective_body.clone();
            let resp = inner_handler.handle(ctx).await;
            if !resp.status().is_success() {
                return resp;
            }
            match group {
                "index" | "create" => {
                    replicate_document_write(
                        &node,
                        index_param.as_deref(),
                        id_param.as_deref(),
                        routing.as_deref(),
                        &body,
                        resp.body().as_bytes(),
                        group == "create",
                    )
                    .await;
                }
                "delete" => {
                    if let (Some(index), Some(id)) = (index_param.as_deref(), id_param.as_deref()) {
                        replicate_delete(&node, index, id, routing.as_deref()).await;
                    }
                }
                "indices.refresh" => {
                    broadcast_refresh(&node, index_param.as_deref()).await;
                }
                _ => {}
            }
            resp
        })
    }
}

async fn replicate_document_write(
    node: &Arc<NodeInner>,
    index_param: Option<&str>,
    id_param: Option<&str>,
    routing: Option<&str>,
    body: &[u8],
    response_body: &[u8],
    create_only: bool,
) {
    let Ok(response_json) = serde_json::from_slice::<serde_json::Value>(response_body) else {
        return;
    };
    let index = response_json
        .get("_index")
        .and_then(serde_json::Value::as_str)
        .or(index_param);
    let id = response_json
        .get("_id")
        .and_then(serde_json::Value::as_str)
        .or(id_param);
    let (Some(index), Some(id)) = (index, id) else {
        return;
    };
    let seq_no = response_json
        .get("_seq_no")
        .and_then(serde_json::Value::as_i64)
        .and_then(|v| u64::try_from(v).ok())
        .unwrap_or(0);
    let primary_term = response_json
        .get("_primary_term")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1);
    let shard_id = node.compute_shard_id(index, id, routing).unwrap_or(0);
    let batch = BulkWalBatch {
        index: index.to_owned(),
        shard_id,
        primary_term,
        seq_no_start: seq_no,
        operations: vec![BulkWalOp {
            kind: if create_only {
                BulkWalOpKind::Create
            } else {
                BulkWalOpKind::Index
            },
            doc_id: id.to_owned(),
            routing: routing.map(str::to_owned),
            source: body.to_vec(),
            seq_no,
            primary_term,
        }],
    };
    fan_out_bulk_batch(node, &batch).await;
}

async fn replicate_delete(node: &Arc<NodeInner>, index: &str, id: &str, routing: Option<&str>) {
    let shard_id = node.compute_shard_id(index, id, routing).unwrap_or(0);
    let batch = BulkWalBatch {
        index: index.to_owned(),
        shard_id,
        primary_term: 1,
        seq_no_start: 0,
        operations: vec![BulkWalOp {
            kind: BulkWalOpKind::Delete,
            doc_id: id.to_owned(),
            routing: routing.map(str::to_owned),
            source: Vec::new(),
            seq_no: 0,
            primary_term: 1,
        }],
    };
    fan_out_bulk_batch(node, &batch).await;
}

async fn fan_out_bulk_batch(node: &Arc<NodeInner>, batch: &BulkWalBatch) {
    let Ok(transport) = node.transport() else {
        return;
    };
    for peer in node.shared.alive_data_peers(node.node_id) {
        let _ = transport
            .send_bulk_wal(transport_node_id(peer), batch.clone())
            .await;
    }
}

async fn broadcast_refresh(node: &Arc<NodeInner>, index_expr: Option<&str>) {
    let Ok(transport) = node.transport() else {
        return;
    };
    let expr = index_expr.unwrap_or("_all").to_owned();
    let request_id = node.shared.next_rpc_id();
    let request = ControlRpcRequest {
        request_id,
        rpc_method: RPC_REFRESH.to_owned(),
        payload: expr.into_bytes(),
        security_epoch: 0,
        remaining_timeout_ms: 5_000,
        trace: None,
    };
    let Ok(payload) = encode_message(&request) else {
        return;
    };
    for peer in node.shared.alive_data_peers(node.node_id) {
        let frame = TransportFrame::new(RpcOpcode::Control, payload.clone());
        let _ = transport.send_control(transport_node_id(peer), frame).await;
    }
}

/// Shard of a document; indices with `index.routing_partition_size` spread one routing value
/// over that many shards.
fn route_document(
    meta: &quorix_common::IndexMetadata,
    id: &str,
    routing: Option<&str>,
) -> QuorixResult<u32> {
    let shards = meta.settings.number_of_shards;
    let partition = ["index.routing_partition_size", "routing_partition_size"]
        .iter()
        .find_map(|key| meta.settings.extra.get(*key))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|p| *p > 1);
    let shard = match (routing, partition) {
        (Some(routing), Some(p)) => calculate_partitioned_shard_id(id, routing, p, shards, 1)?,
        _ => calculate_shard_id(routing.unwrap_or(id), shards, 1)?,
    };
    Ok(shard.as_u32())
}

impl NodeInner {
    fn compute_shard_id(&self, index: &str, id: &str, routing: Option<&str>) -> Option<u32> {
        let state = self.raft.get()?.current_state();
        let meta = state.index_by_name(index)?;
        route_document(meta, id, routing).ok()
    }
}

struct TiebreakerHttpHandler {
    handshake: NodeHandshakeInfo,
    node: Arc<NodeInner>,
}

impl HttpHandler for TiebreakerHttpHandler {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        let handshake = self.handshake.clone();
        let node = Arc::clone(&self.node);
        Box::pin(async move {
            if ctx.matched.route.operation_group == "info" {
                return handshake.to_response();
            }
            let Some(target) = node.shared.healthy_data_http_addr() else {
                return quorix_http::error_response(&QuorixError::ServiceUnavailable {
                    reason: "no healthy data node available to serve request".to_owned(),
                });
            };
            let path = match ctx.uri.path_and_query() {
                Some(pq) => pq.as_str(),
                None => ctx.uri.path(),
            };
            let location = format!("http://{target}{path}");
            let mut resp = Response::new(FullBytesBody::new(
                format!(
                    "{{\"error\":\"tiebreaker node redirects data requests to a data node\",\"location\":\"{location}\"}}"
                )
                .into_bytes(),
            ));
            *resp.status_mut() = StatusCode::TEMPORARY_REDIRECT;
            if let Ok(value) = HeaderValue::from_str(&location) {
                resp.headers_mut().insert(LOCATION, value);
            }
            resp
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Public node & harness API
// ---------------------------------------------------------------------------------------------

/// Live Quorix cluster node (data or `cluster_manager`-only tiebreaker).
pub struct QuorixClusterNode {
    /// Raft node identifier (`1..=N`).
    pub node_id: u64,
    /// Human-readable node name (`node.name`).
    pub name: String,
    /// `true` for a lightweight cluster_manager-only tiebreaker node.
    pub is_tiebreaker: bool,
    config: NodeConfig,
    inner: Arc<NodeInner>,
    http_addr: SocketAddr,
    http_handle: Mutex<Option<ServerHandle>>,
    raft_store: ClusterRaftStore,
}

impl QuorixClusterNode {
    /// Returns the node's effective configuration.
    #[must_use]
    pub fn config(&self) -> &NodeConfig {
        &self.config
    }

    /// Returns the bound HTTP socket address for this node.
    #[must_use]
    pub const fn http_addr(&self) -> SocketAddr {
        self.http_addr
    }

    /// Returns the QUIC transport bound to this node.
    pub fn transport(&self) -> QuorixResult<Arc<QuicTransport>> {
        self.inner.transport()
    }

    /// Returns the node's live OpenRaft metadata store.
    #[must_use]
    pub fn raft_store(&self) -> &ClusterRaftStore {
        &self.raft_store
    }

    /// Returns the local data engine (`None` for `cluster_manager`-only tiebreakers).
    #[must_use]
    pub fn engine(&self) -> Option<&Arc<SingleNodeEngine>> {
        self.inner.engine.get()
    }

    /// Returns `true` while the node is alive and serving.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.inner.alive.load(Ordering::Acquire)
    }

    /// Returns `true` when this node holds data shards (tiebreaker returns `false`).
    #[must_use]
    pub fn holds_data_shards(&self) -> bool {
        self.engine().is_some()
    }

    /// Returns the currently observed Raft leader ID from this node, if any.
    pub async fn current_leader(&self) -> Option<u64> {
        self.raft_store.raft().current_leader().await
    }

    /// Returns `true` when this node is currently the Raft leader.
    pub async fn is_leader(&self) -> bool {
        self.current_leader().await == Some(self.node_id)
    }

    /// Returns the current committed cluster state snapshot.
    #[must_use]
    pub fn cluster_state(&self) -> Arc<ClusterState> {
        self.raft_store.current_state()
    }

    /// Computes the Murmur3 shard ID for a document (or `_routing` value) of `index`.
    pub fn compute_shard_id(
        &self,
        index: &str,
        doc_id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<u32> {
        let state = self.raft_store.current_state();
        let meta = state
            .index_by_name(index)
            .ok_or_else(|| QuorixError::IndexNotFound {
                index: index.to_owned(),
                index_uuid: None,
            })?;
        route_document(meta, doc_id, routing)
    }

    /// Gracefully shuts down this node (HTTP listener, QUIC transport, and Raft core).
    ///
    /// Surviving nodes retain quorum when at least 2 of 3 nodes remain alive.
    pub async fn shutdown(&self) -> QuorixResult<()> {
        if !self.inner.alive.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        self.inner.shared.mark_dead(self.node_id);
        let http_handle = self
            .http_handle
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(handle) = http_handle {
            handle.shutdown_handle().shutdown();
            let _ = handle.shutdown_and_wait().await;
        }
        if let Some(transport) = self.inner.transport.get() {
            transport.shutdown().await;
        }
        let _ = self.raft_store.raft().shutdown().await;
        Ok(())
    }
}

/// Multi-node live HA cluster harness.
pub struct MultiNodeClusterHarness {
    nodes: Vec<QuorixClusterNode>,
    shared: Arc<ClusterShared>,
    cluster_uuid: IndexUuid,
}

impl MultiNodeClusterHarness {
    /// Boots a 3-node HA cluster: two `data`+`cluster_manager` nodes and one lightweight
    /// `cluster_manager`-only tiebreaker over real mTLS QUIC + OpenRaft quorum.
    pub async fn boot_ha_cluster(
        base_dir: impl AsRef<Path>,
        cluster_name: &str,
    ) -> QuorixResult<Self> {
        let base = base_dir.as_ref();
        let tls = write_test_tls_files(base)?;
        let mut configs = Vec::new();
        for (name, roles) in [
            ("node-1", vec!["cluster_manager", "data", "ingest"]),
            ("node-2", vec!["cluster_manager", "data", "ingest"]),
            ("node-3", vec!["cluster_manager"]),
        ] {
            let data_dir = base.join(name).join("data");
            std::fs::create_dir_all(&data_dir).map_err(|err| QuorixError::Io {
                reason: format!("failed to create {}: {err}", data_dir.display()),
                caused_by: None,
            })?;
            let cfg = NodeConfig {
                cluster_name: cluster_name.to_owned(),
                node_name: name.to_owned(),
                node_roles: roles.into_iter().map(str::to_owned).collect(),
                network_host: "127.0.0.1".to_owned(),
                http_port: 0,
                transport_port: 0,
                transport_control_port: 0,
                path_data: vec![data_dir],
                transport_tls: Some(tls.clone()),
                ..NodeConfig::default()
            };
            configs.push(cfg);
        }
        let initial: Vec<String> = configs.iter().map(|c| c.node_name.clone()).collect();
        for cfg in &mut configs {
            cfg.initial_cluster_manager_nodes = initial.clone();
            cfg.discovery_seed_hosts = initial.clone();
        }
        Self::boot(configs).await
    }

    /// Boots a live cluster from explicit node configurations (all nodes participate as initial
    /// Cluster Manager voters).
    pub async fn boot(configs: Vec<NodeConfig>) -> QuorixResult<Self> {
        if configs.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "cluster must contain at least one node".to_owned(),
            });
        }
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| QuorixError::Internal {
            reason: "MultiNodeClusterHarness::boot must run inside a Tokio runtime".to_owned(),
            caused_by: None,
        })?;
        let shared = ClusterShared::new(runtime);
        let cluster_name = configs[0].cluster_name.clone();
        let cluster_uuid = IndexUuid::from_bytes([0x21; 16]);

        // Phase 1: bind all QUIC transports over mTLS.
        struct PendingNode {
            node_id: u64,
            config: NodeConfig,
            inner: Arc<NodeInner>,
            transport: Arc<QuicTransport>,
            storage: Arc<SimStorageIo>,
            raft_dir: PathBuf,
        }
        let mut pending = Vec::new();
        for (idx, config) in configs.into_iter().enumerate() {
            let node_id = u64::try_from(idx + 1).map_err(|_| QuorixError::Internal {
                reason: "cluster node count overflow".to_owned(),
                caused_by: None,
            })?;
            let is_tiebreaker = config.is_tiebreaker();
            if config.node_roles.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("node [{}] must declare node.roles", config.node_name),
                });
            }
            if !config.is_cluster_manager() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "node [{}] must include the cluster_manager role for quorum voting",
                        config.node_name
                    ),
                });
            }
            if is_tiebreaker && config.node_roles.iter().any(|r| r == "ingest" || r == "ml") {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "tiebreaker node [{}] must only declare [cluster_manager]",
                        config.node_name
                    ),
                });
            }
            let inner = Arc::new(NodeInner {
                node_id,
                name: config.node_name.clone(),
                shared: Arc::clone(&shared),
                transport: OnceLock::new(),
                raft: OnceLock::new(),
                engine: OnceLock::new(),
                http_addr: OnceLock::new(),
                alive: AtomicBool::new(true),
            });
            let handler: Arc<dyn QuicServerHandler> = Arc::new(ClusterQuicHandler {
                inner: Arc::clone(&inner),
            });
            let tls = match config.transport_tls.as_ref() {
                Some(cfg) => cfg.quic_tls_config()?,
                None => quorix_transport::test_support::loopback_tls_config().map_err(|err| {
                    QuorixError::Internal {
                        reason: format!("failed to generate fallback loopback TLS config: {err}"),
                        caused_by: None,
                    }
                })?,
            };
            let quic_cfg = QuicConfig::new(transport_node_id(node_id))
                .with_bind_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
                .with_control_port(config.transport_control_port)
                .with_data_port(config.transport_port)
                .with_cluster_name(config.cluster_name.clone())
                .with_server_name(
                    config
                        .transport_tls
                        .as_ref()
                        .map_or("localhost", |t| t.server_name.as_str()),
                )
                .with_node_roles(config.node_roles.clone());
            let transport = QuicTransport::bind(quic_cfg, tls, handler).await?;
            let storage = Arc::new(SimStorageIo::new());
            let raft_dir = PathBuf::from(format!("/raft-node-{node_id}"));
            storage
                .create_dir_all(&raft_dir)
                .map_err(|err| QuorixError::Io {
                    reason: format!("failed to create raft dir for node {node_id}: {err}"),
                    caused_by: None,
                })?;
            inner.transport.set(Arc::clone(&transport)).ok();
            pending.push(PendingNode {
                node_id,
                config,
                inner,
                transport,
                storage,
                raft_dir,
            });
        }

        // Phase 2: register peer addresses on every QUIC transport.
        for node in &pending {
            for peer in &pending {
                if peer.node_id == node.node_id {
                    continue;
                }
                node.transport.register_peer(
                    transport_node_id(peer.node_id),
                    peer.transport.control_addr(),
                    peer.transport.data_addr(),
                );
            }
        }

        // Phase 3: open real OpenRaft stores + initialize the 3-node voter membership.
        let router: LocalClusterRouter<SimStorageIo> = LocalClusterRouter::new();
        let raft_config = Arc::new(Default::default());
        let mut opened = Vec::new();
        for node in pending {
            let store = Arc::new(
                OpenRaftMetadataStore::open(
                    Arc::clone(&node.storage),
                    node.raft_dir.clone(),
                    node.node_id,
                    cluster_uuid,
                    cluster_name.clone(),
                    Arc::clone(&raft_config),
                    router.factory(),
                )
                .await
                .map_err(|err| QuorixError::Io {
                    reason: format!(
                        "failed to open OpenRaft store for node {}: {err}",
                        node.node_id
                    ),
                    caused_by: None,
                })?,
            );
            router
                .register(
                    node.node_id,
                    store.raft().clone(),
                    store.leader_contact_handle(),
                )
                .await;
            node.inner.raft.set(Arc::clone(&store)).ok();
            shared.register_store(node.node_id, Arc::clone(&store));
            shared.register_node(node.node_id, Arc::clone(&node.inner));
            opened.push((node, store));
        }

        let mut membership = BTreeMap::new();
        for (node, _) in &opened {
            membership.insert(
                node.node_id,
                QuorixRaftNode::new(
                    node.node_id,
                    node.transport.data_addr().to_string(),
                    node.transport.control_addr().to_string(),
                ),
            );
        }
        let bootstrap_cfg = ClusterBootstrapConfig::new(
            opened
                .iter()
                .map(|(node, _)| node.config.node_name.clone())
                .collect(),
            opened
                .iter()
                .map(|(node, _)| node.config.node_name.clone())
                .collect(),
        );
        if let Some((first, first_store)) = opened.first() {
            let action = bootstrap_cluster_node(
                first_store,
                &first.storage,
                &first.raft_dir,
                &bootstrap_cfg,
                &first.config.node_name,
                membership,
            )
            .await?;
            if !matches!(
                action,
                quorix_raft::BootstrapAction::InitializedCluster { .. }
            ) {
                // Single-node or non-initiator ordering: initialize directly if needed.
                let mut membership2 = BTreeMap::new();
                for (node, _) in &opened {
                    membership2.insert(
                        node.node_id,
                        QuorixRaftNode::new(
                            node.node_id,
                            node.transport.data_addr().to_string(),
                            node.transport.control_addr().to_string(),
                        ),
                    );
                }
                if let Err(err) = first_store.raft().initialize(membership2).await {
                    return Err(QuorixError::ServiceUnavailable {
                        reason: format!("failed to initialize Raft quorum: {err}"),
                    });
                }
            }
        }

        // Phase 4: build engines for data nodes, HTTP servers for every node.
        let broker_breakers = build_cluster_breakers();
        let mut nodes = Vec::with_capacity(opened.len());
        for (node, store) in opened {
            let engine = if node.config.is_data() {
                let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2)?);
                let adapter = Arc::new(RaftEngineMetadataStore {
                    node_id: node.node_id,
                    store: Arc::clone(&store),
                    shared: Arc::clone(&shared),
                });
                let engine_store = EngineMetadataStore::from_sync(adapter);
                let engine = SingleNodeEngine::with_engine_store_and_persistence(
                    engine_store,
                    pools,
                    quorix_http::DEFAULT_INDEXING_BUFFER_BYTES,
                    None,
                )?;
                engine.set_breakers(broker_breakers.clone());
                engine.restore_snapshot_repositories()?;
                if node.config.security_enabled {
                    let logger = crate::logging::NodeLogger::new(&node.config.node_name);
                    crate::node::bootstrap_initial_admin(&engine, &logger)?;
                }
                node.inner.engine.set(Arc::clone(&engine)).ok();
                Some(engine)
            } else {
                None
            };

            let handshake = NodeHandshakeInfo::default()
                .with_cluster_name(cluster_name.clone())
                .with_node_name(node.config.node_name.clone())
                .with_cluster_uuid(cluster_uuid.to_hyphenated_string());
            let security_mode = if node.config.security_enabled {
                quorix_http::HttpSecurityMode::Enforced
            } else {
                quorix_http::HttpSecurityMode::Disabled
            };
            let http_cfg = HttpServerConfig::default()
                .with_bind_addr(SocketAddr::new(
                    IpAddr::V4(Ipv4Addr::LOCALHOST),
                    node.config.http_port,
                ))
                .with_max_content_length(node.config.http_max_content_length)
                .with_security_mode(security_mode)
                .with_handshake(handshake.clone());
            let mut server = QuorixHttpServer::bind(http_cfg, broker_breakers.clone())
                .await?
                .with_security_mode(security_mode);
            if let Some(engine) = engine.as_ref() {
                server = server.with_security_store(Arc::clone(engine.security_config_store()));
            } else {
                server = server
                    .with_security_store(Arc::new(quorix_security::SecurityConfigStore::new()));
            }
            server = crate::node::with_configured_http_tls(server, &node.config)?;
            let http_addr = server.local_addr();
            node.inner.http_addr.set(http_addr).ok();
            let handler: Arc<dyn HttpHandler> = if let Some(engine) = engine {
                Arc::new(ClusterHttpHandler {
                    inner_handler: UnifiedHttpHandler::new(engine, handshake),
                    node: Arc::clone(&node.inner),
                })
            } else {
                Arc::new(TiebreakerHttpHandler {
                    handshake,
                    node: Arc::clone(&node.inner),
                })
            };
            let handle = server.start(handler);
            nodes.push(QuorixClusterNode {
                node_id: node.node_id,
                name: node.config.node_name.clone(),
                is_tiebreaker: !node.config.is_data(),
                config: node.config,
                inner: node.inner,
                http_addr,
                http_handle: Mutex::new(Some(handle)),
                raft_store: store,
            });
        }

        let harness = Self {
            nodes,
            shared,
            cluster_uuid,
        };
        harness.wait_for_leader(DEFAULT_BOOT_TIMEOUT).await?;
        Ok(harness)
    }

    /// Returns all cluster nodes.
    #[must_use]
    pub fn nodes(&self) -> &[QuorixClusterNode] {
        &self.nodes
    }

    /// Returns the cluster UUID shared by all nodes.
    #[must_use]
    pub const fn cluster_uuid(&self) -> IndexUuid {
        self.cluster_uuid
    }

    /// Returns data nodes (nodes that hold shards).
    #[must_use]
    pub fn data_nodes(&self) -> Vec<&QuorixClusterNode> {
        self.nodes.iter().filter(|n| !n.is_tiebreaker).collect()
    }

    /// Returns lightweight `cluster_manager`-only tiebreaker nodes.
    #[must_use]
    pub fn tiebreaker_nodes(&self) -> Vec<&QuorixClusterNode> {
        self.nodes.iter().filter(|n| n.is_tiebreaker).collect()
    }

    /// Returns the node with `node_id`.
    #[must_use]
    pub fn node(&self, node_id: u64) -> Option<&QuorixClusterNode> {
        self.nodes.iter().find(|n| n.node_id == node_id)
    }

    /// Returns the alive node with `node_id`.
    #[must_use]
    pub fn alive_node(&self, node_id: u64) -> Option<&QuorixClusterNode> {
        self.nodes
            .iter()
            .find(|n| n.node_id == node_id && n.is_alive())
    }

    /// Returns the first healthy data node's HTTP address.
    #[must_use]
    pub fn healthy_data_http_addr(&self) -> Option<SocketAddr> {
        self.data_nodes()
            .into_iter()
            .find(|n| n.is_alive())
            .map(QuorixClusterNode::http_addr)
    }

    /// Returns the first alive node that hosts a data engine.
    pub fn healthy_data_node(&self) -> Option<&QuorixClusterNode> {
        self.data_nodes().into_iter().find(|n| n.is_alive())
    }

    /// Returns the current Raft leader ID observed by any alive node.
    pub async fn leader_id(&self) -> Option<u64> {
        for node in &self.nodes {
            if !node.is_alive() {
                continue;
            }
            if let Some(id) = node.current_leader().await {
                return Some(id);
            }
        }
        None
    }

    /// Waits until an OpenRaft leader is elected.
    pub async fn wait_for_leader(&self, timeout: Duration) -> QuorixResult<u64> {
        let deadline = Instant::now() + timeout;
        loop {
            for node in &self.nodes {
                if !node.is_alive() {
                    continue;
                }
                if node.is_leader().await {
                    return Ok(node.node_id);
                }
            }
            if Instant::now() >= deadline {
                return Err(QuorixError::Timeout {
                    reason: format!("timed out after {timeout:?} waiting for OpenRaft leader"),
                });
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Waits for all alive node state machines to reach at least `state_version`.
    pub async fn wait_for_state_version(
        &self,
        state_version: u64,
        timeout: Duration,
    ) -> QuorixResult<()> {
        let deadline = Instant::now() + timeout;
        loop {
            let all_caught_up = self
                .nodes
                .iter()
                .filter(|n| n.is_alive())
                .all(|n| n.cluster_state().state_version >= state_version);
            if all_caught_up {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(QuorixError::Timeout {
                    reason: format!(
                        "timed out after {timeout:?} waiting for state_version >= {state_version}"
                    ),
                });
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Waits until a surviving quorum observes a live leader after failure injection.
    pub async fn wait_for_leader_after_failover(&self, timeout: Duration) -> QuorixResult<u64> {
        let deadline = Instant::now() + timeout;
        loop {
            let alive: Vec<&QuorixClusterNode> =
                self.nodes.iter().filter(|n| n.is_alive()).collect();
            if alive.len() >= 2 {
                for node in &alive {
                    if let Some(id) = node.current_leader().await
                        && self.is_node_alive(id)
                    {
                        return Ok(id);
                    }
                }
            }
            if Instant::now() >= deadline {
                return Err(QuorixError::Timeout {
                    reason: format!(
                        "timed out after {timeout:?} waiting for quorum after failover"
                    ),
                });
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Shuts down the node with `node_id`, simulating a node crash.
    pub async fn kill_node(&self, node_id: u64) -> QuorixResult<()> {
        let node = self
            .node(node_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "cluster_node".to_owned(),
                resource_id: node_id.to_string(),
                reason: format!("no cluster node with id {node_id}"),
            })?;
        node.shutdown().await
    }

    /// Gracefully shuts down every node.
    pub async fn shutdown(self) -> QuorixResult<()> {
        for node in &self.nodes {
            let _ = node.shutdown().await;
        }
        Ok(())
    }

    /// Returns the number of nodes still alive.
    #[must_use]
    pub fn alive_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_alive()).count()
    }

    /// Returns whether a node id is registered alive in the shared cluster registry.
    #[must_use]
    pub fn is_node_alive(&self, node_id: u64) -> bool {
        self.shared.is_alive(node_id)
    }
}

fn build_cluster_breakers() -> quorix_common::CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    quorix_common::CircuitBreakerRegistry::with_batch_size(
        quorix_common::BreakerLimits {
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

fn write_test_tls_files(base_dir: &Path) -> QuorixResult<TransportTlsConfig> {
    let dir = base_dir.join("tls");
    std::fs::create_dir_all(&dir).map_err(|err| QuorixError::Io {
        reason: format!("failed to create TLS dir {}: {err}", dir.display()),
        caused_by: None,
    })?;
    let cert_path = dir.join("tls.crt");
    let key_path = dir.join("tls.key");
    let ca_path = dir.join("ca.crt");
    for (path, contents) in [
        (&cert_path, TEST_TLS_CERT_PEM),
        (&key_path, TEST_TLS_KEY_PEM),
        (&ca_path, TEST_TLS_CA_PEM),
    ] {
        std::fs::write(path, contents.as_bytes()).map_err(|err| QuorixError::Io {
            reason: format!("failed to write {}: {err}", path.display()),
            caused_by: None,
        })?;
    }
    Ok(TransportTlsConfig {
        cert_file: cert_path,
        key_file: key_path,
        ca_file: Some(ca_path),
        server_name: "localhost".to_owned(),
        nodes_dn: vec!["*".to_owned()],
        client_auth: true,
    })
}
