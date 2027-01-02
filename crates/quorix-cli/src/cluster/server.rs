//! Receives the calls of other nodes.

use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use quorix_common::{BoxFuture, ClusterStateDelta, QuorixError, QuorixResult};
use quorix_http::cluster_service::NodeHttpRequest;
use quorix_http::remote_search::PEER_HEADER;
use quorix_raft::{MAX_RPC_BYTES, RaftDeltaReply, RaftRpcKind};
use quorix_transport::{
    BulkWalBatch, NodeCallContext, NodeCallError, QuicServerHandler, SearchHitBlock,
    SegmentChunkBlock, SegmentFetchRequest, TransportFrame, TransportSearchRequest,
};

use super::core::ClusterCore;
use super::membership::{
    commit_delta_until, handle_join, handle_leave, not_leader, wait_for_placement_v1,
};
use super::replica_apply::wait_for_version;
use super::wire::{
    AppliedWaitReply, AppliedWaitRequest, DiscoverReply, DiscoverRequest, HttpAnswerHead,
    HttpCallHead, JoinRequest, LeaderRef, LeaveRequest, METHOD_APPLIED_WAIT, METHOD_DELTA,
    METHOD_DISCOVER, METHOD_HTTP, METHOD_JOIN, METHOD_LEAVE, METHOD_PING, METHOD_RAFT, PingReply,
    PingRequest, decode, encode, encode_http_answer, respond_bytes,
};

/// Largest request of a small control call.
const MAX_CONTROL_REQUEST: usize = 4 * 1024 * 1024;

/// Transport handler of a node. The core is attached once Raft is open.
#[derive(Default)]
pub struct NodeHandler {
    core: OnceLock<Arc<ClusterCore>>,
}

impl NodeHandler {
    /// Creates a handler that refuses calls until a core is attached.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Attaches the core; later calls are ignored.
    pub fn attach(&self, core: Arc<ClusterCore>) {
        let _ = self.core.set(core);
    }
}

fn unsupported() -> QuorixError {
    QuorixError::IllegalArgument {
        reason: "this transport request is not used between Quorix nodes".to_owned(),
    }
}

impl QuicServerHandler for NodeHandler {
    fn handle_control(
        &self,
        _peer: SocketAddr,
        _frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(std::future::ready(Err(unsupported())))
    }

    fn handle_bulk_wal(
        &self,
        _peer: SocketAddr,
        _mapping_version: u64,
        _batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(std::future::ready(Err(unsupported())))
    }

    fn handle_search_stream(
        &self,
        _peer: SocketAddr,
        _req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<Vec<SearchHitBlock>>> {
        Box::pin(std::future::ready(Err(unsupported())))
    }

    fn handle_segment_fetch(
        &self,
        _peer: SocketAddr,
        _req: SegmentFetchRequest,
        _mapping_version: u64,
    ) -> BoxFuture<'_, QuorixResult<Vec<SegmentChunkBlock>>> {
        Box::pin(std::future::ready(Err(unsupported())))
    }

    fn handle_node_call(&self, call: NodeCallContext) -> BoxFuture<'_, Result<(), NodeCallError>> {
        Box::pin(async move {
            let Some(core) = self.core.get() else {
                return Err(NodeCallError::new(
                    503,
                    "node_not_connected_exception",
                    "the node is still starting",
                    false,
                ));
            };
            dispatch(core, call).await
        })
    }
}

async fn dispatch(core: &Arc<ClusterCore>, call: NodeCallContext) -> Result<(), NodeCallError> {
    // With mutual TLS every peer proved its certificate; without it the transport is open by
    // design and the node id is only a claim.
    if core.settings.mutual_tls && !call.peer.authenticated {
        return Err(NodeCallError::new(
            403,
            "security_exception",
            "node calls need an authenticated peer",
            false,
        ));
    }
    // A verified certificate proves a peer of the cluster, not a member: only a node that the
    // state knows may change the state, forward requests or replicate. Raft and the calls that
    // let a node join or find the cluster come before the state knows it.
    if core.settings.mutual_tls
        && !matches!(
            call.method.as_str(),
            METHOD_RAFT | METHOD_DISCOVER | METHOD_JOIN | METHOD_LEAVE | METHOD_PING
        )
        && core.state().node(&call.peer.node_id).is_none()
    {
        return Err(NodeCallError::new(
            403,
            "security_exception",
            format!(
                "node [{}] is not a member of the cluster",
                call.peer.node_id
            ),
            false,
        ));
    }
    if let Some(gate) = core.gate.get() {
        gate.admit(&call.peer.node_id, &call.method).await?;
    }
    match call.method.as_str() {
        METHOD_RAFT => raft_message(core, call).await,
        METHOD_DISCOVER => discover(core, call).await,
        METHOD_JOIN => {
            let NodeCallContext {
                body,
                respond,
                peer,
                ..
            } = call;
            let request: JoinRequest = decode(&body.collect(MAX_CONTROL_REQUEST).await?)?;
            let reply = handle_join(core, request, &peer).await?;
            reply_json(&respond, &reply).await
        }
        METHOD_LEAVE => {
            let NodeCallContext { body, peer, .. } = call;
            let request: LeaveRequest = decode(&body.collect(MAX_CONTROL_REQUEST).await?)?;
            handle_leave(core, request, &peer).await
        }
        METHOD_PING => {
            // A node that said goodbye must not be taken for one that came back.
            if core.is_shutting_down() {
                return Err(NodeCallError::new(
                    503,
                    "node_not_connected_exception",
                    "the node is shutting down",
                    false,
                ));
            }
            let from_leader = core.leader_id().as_ref() == Some(&call.peer.node_id);
            let read = call.body.collect(MAX_CONTROL_REQUEST).await;
            let outcome = classify_ping_body(
                read.as_deref().map_err(|err| err.to_string()),
                from_leader,
                &core.logger,
                call.peer.node_id.as_str(),
            );
            match outcome {
                PingBodyOutcome::Replace(req) => {
                    core.replace_peer_open_reports(req.term, req.round, req.primary_open_reports);
                }
                PingBodyOutcome::ClearView => {
                    core.clear_peer_open_reports();
                }
                PingBodyOutcome::KeepView => {}
            }
            let reply = PingReply {
                node: core.describe(),
                cluster_uuid: core.cluster_uuid_text(),
                primary_open: Some(core.scan_local_open_report()),
                applied_state_version: Some(core.applied_state_version()),
                disk: core.cached_disk_sample(),
                shard_sizes: core.cached_shard_sizes(),
            };
            reply_json(&call.respond, &reply).await
        }
        METHOD_APPLIED_WAIT => applied_wait(core, call).await,
        METHOD_DELTA => apply_delta(core, call).await,
        METHOD_HTTP => run_http(core, call).await,
        other => match core.methods.find(other) {
            Some(handler) => handler.handle(call).await,
            None => Err(NodeCallError::unsupported_method(other)),
        },
    }
}

async fn reply_json<T: serde::Serialize>(
    respond: &quorix_transport::ResponseSender,
    value: &T,
) -> Result<(), NodeCallError> {
    let bytes = encode(value).map_err(|err| NodeCallError::from_quorix(&err, false))?;
    respond_bytes(respond, &bytes).await
}

async fn raft_message(core: &Arc<ClusterCore>, call: NodeCallContext) -> Result<(), NodeCallError> {
    let NodeCallContext {
        header,
        body,
        respond,
        ..
    } = call;
    let kind = header
        .first()
        .copied()
        .and_then(RaftRpcKind::from_code)
        .ok_or_else(|| {
            NodeCallError::new(
                400,
                "illegal_argument_exception",
                "unknown raft message kind",
                false,
            )
        })?;
    let body = body.collect(MAX_RPC_BYTES).await?;
    match core.rpc.handle(kind, &body).await {
        Ok(answer) => {
            if kind == RaftRpcKind::AppendEntries {
                core.heard_leader
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            respond_bytes(&respond, &answer).await
        }
        Err(err) if err.kind() == std::io::ErrorKind::InvalidData => Err(NodeCallError::new(
            400,
            "illegal_argument_exception",
            format!("unreadable raft message: {err}"),
            false,
        )),
        Err(err) => Err(NodeCallError::new(
            503,
            "service_unavailable_exception",
            format!("raft could not handle the message: {err}"),
            false,
        )),
    }
}

async fn discover(core: &Arc<ClusterCore>, call: NodeCallContext) -> Result<(), NodeCallError> {
    let NodeCallContext {
        body,
        respond,
        peer,
        ..
    } = call;
    let bytes = body.collect(MAX_CONTROL_REQUEST).await?;
    if !bytes.is_empty()
        && let Ok(request) = decode::<DiscoverRequest>(&bytes)
        && request.node.id == peer.node_id
        && request.node.raft_id == quorix_common::ClusterNode::raft_id_for(&request.node.id)
        && !request.node.control_addr.is_empty()
        && !request.node.data_addr.is_empty()
    {
        core.peers.register(&request.node).await;
        core.note_seeker(request.node);
    }
    let reply = DiscoverReply {
        node: core.describe(),
        cluster_uuid: core.cluster_uuid_text(),
        has_cluster: core.has_cluster(),
        leader: core.leader_node().map(|node| LeaderRef { node }),
    };
    reply_json(&respond, &reply).await
}

fn is_transient(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::NotLeader { .. }
            | QuorixError::ClusterManagerNotDiscovered { .. }
            | QuorixError::ServiceUnavailable { .. }
            | QuorixError::Timeout { .. }
            | QuorixError::Io { .. }
    )
}

async fn applied_wait(core: &Arc<ClusterCore>, call: NodeCallContext) -> Result<(), NodeCallError> {
    let req: AppliedWaitRequest = decode(&call.body.collect(MAX_CONTROL_REQUEST).await?)?;
    let wait = Duration::from_millis(req.timeout_ms);
    let local_deadline = tokio::time::Instant::now() + wait;
    let deadline = local_deadline.min(call.deadline);
    let wait_for = req.state_version.min(req.after_version.saturating_add(1));
    let _ = core.wait_local_applied(wait_for, deadline).await;
    let reply = AppliedWaitReply {
        applied_state_version: core.applied_state_version(),
    };
    reply_json(&call.respond, &reply).await
}

async fn apply_delta(core: &Arc<ClusterCore>, call: NodeCallContext) -> Result<(), NodeCallError> {
    let NodeCallContext {
        body,
        respond,
        peer,
        ..
    } = call;
    if let Err(fatal) = core.metrics().running_state {
        return Err(NodeCallError::new(
            503,
            "node_not_connected_exception",
            format!("raft state machine stopped: {fatal}"),
            false,
        ));
    }
    if !core.is_leader() {
        return Err(not_leader(core));
    }
    let delta: ClusterStateDelta = decode(&body.collect(MAX_CONTROL_REQUEST).await?)?;
    // Shared custom-state documents must be mutated on the leader itself by forwarding the HTTP
    // request, never sent as finished snapshots from another node (including deposed 1.0.8/1.1.0
    // leaders). Returning non-transient 409 prevents retry loops and avoids HTTP 500 mapping.
    if matches!(&delta, ClusterStateDelta::SetTransientClusterSetting { .. }) {
        let err = QuorixError::VersionConflict {
            index: "cluster_settings".to_owned(),
            index_uuid: None,
            shard: None,
            reason: format!(
                "refusing peer transient setting delta from [{}]",
                peer.node_id
            ),
        };
        return Err(NodeCallError::from_quorix(&err, false));
    }
    if let ClusterStateDelta::PutCustom { kind, id, .. }
    | ClusterStateDelta::DeleteCustom { kind, id } = &delta
        && quorix_common::is_leader_only_custom_kind(kind)
    {
        let err = QuorixError::VersionConflict {
            index: kind.clone(),
            index_uuid: None,
            shard: None,
            reason: format!(
                "refusing peer custom state delta [{kind}/{id}] from [{}]",
                peer.node_id
            ),
        };
        return Err(NodeCallError::from_quorix(&err, false));
    }
    let deadline = std::time::Instant::now() + core.settings.manager_timeout;
    if let Err(err) = wait_for_placement_v1(core, &delta, deadline).await {
        return Err(NodeCallError::from_quorix(&err, false));
    }
    let reply = match commit_delta_until(core, delta, deadline).await {
        Ok(outcome) => RaftDeltaReply::Ok(outcome),
        Err(err) if is_transient(&err) => {
            let executed = matches!(err, QuorixError::Timeout { .. });
            return Err(NodeCallError::from_quorix(&err, executed));
        }
        Err(err) => RaftDeltaReply::from_error(&err),
    };
    reply_json(&respond, &reply).await
}

async fn run_http(core: &Arc<ClusterCore>, call: NodeCallContext) -> Result<(), NodeCallError> {
    let NodeCallContext {
        header,
        body,
        respond,
        deadline,
        peer,
        cancel,
        ..
    } = call;
    let mut head: HttpCallHead = decode(&header)?;
    // Who asks is taken from the connection, not from what the sender wrote.
    head.headers
        .retain(|(name, _)| !name.eq_ignore_ascii_case(PEER_HEADER));
    head.headers
        .push((PEER_HEADER.to_owned(), peer.node_id.as_str().to_owned()));
    let Some(local) = core.local_http.get() else {
        return Err(NodeCallError::new(
            503,
            "node_not_connected_exception",
            "the HTTP server of the node is not ready",
            false,
        ));
    };
    if let Err(fatal) = core.metrics().running_state {
        return Err(NodeCallError::new(
            503,
            "node_not_connected_exception",
            format!("raft state machine stopped: {fatal}"),
            false,
        ));
    }
    let limit = usize::try_from(core.settings.max_request_body).unwrap_or(usize::MAX);
    let body = body.collect(limit).await?;
    // The sender chose this node by a state that may not have arrived here yet. Abort before
    // running locally if the caller disconnected while we waited so a cancelled write cannot
    // execute after a retry already answered.
    let cancelled = || NodeCallError::cancelled("the caller disconnected before the request ran");
    wait_until_ready(
        cancel.cancelled(),
        wait_for_version(core, head.state_version, deadline),
    )
    .await
    .map_err(|()| cancelled())?
    .map_err(|e| NodeCallError::from_quorix(&e, false))?;
    // Match OpenSearch for GET/HEAD: answer 503 immediately while an assigned primary is still
    // initializing, instead of waiting for shard open as writes and bulk requests do.
    if !matches!(head.method.as_str(), "GET" | "HEAD") {
        wait_until_ready(cancel.cancelled(), core.wait_primaries_applied(deadline))
            .await
            .map_err(|()| cancelled())?;
    }
    if cancel.is_cancelled() {
        return Err(cancelled());
    }
    let timeout = deadline
        .saturating_duration_since(tokio::time::Instant::now())
        .max(Duration::from_millis(1));
    let request = NodeHttpRequest {
        method: head.method,
        path: head.path,
        headers: head.headers,
        body: body.into(),
        timeout,
        node_identity: head.node_identity,
    };
    let answer = local.run(&request).await?;
    let head = HttpAnswerHead {
        status: answer.status,
        headers: answer.headers,
    };
    let bytes = encode_http_answer(&head, &answer.body)
        .map_err(|err| NodeCallError::from_quorix(&err, true))?;
    respond_bytes(&respond, &bytes).await
}

enum PingBodyOutcome {
    Replace(PingRequest),
    ClearView,
    KeepView,
}

fn classify_ping_body(
    read: Result<&[u8], String>,
    from_leader: bool,
    logger: &crate::NodeLogger,
    peer: &str,
) -> PingBodyOutcome {
    let bytes = match read {
        Ok(bytes) => bytes,
        Err(err) => {
            // Read failure (transport or size) is transient: keep the current view and log so
            // health cannot flash green while primaries are still closed; the next ping carries
            // the full view again.
            logger.warn(
                "cluster",
                "ping_body_read_failed",
                &[("peer", peer), ("error", &err)],
            );
            return PingBodyOutcome::KeepView;
        }
    };
    if bytes.is_empty() {
        // Older manager (1.1.2 / 1.2.0) sends no primary-open reports: clear the peer view so
        // everything counts as started instead of staying red.
        return if from_leader {
            PingBodyOutcome::ClearView
        } else {
            PingBodyOutcome::KeepView
        };
    }
    match serde_json::from_slice::<PingRequest>(bytes) {
        Ok(req) if from_leader && req.term > 0 => PingBodyOutcome::Replace(req),
        Ok(_) => PingBodyOutcome::KeepView,
        Err(err) => {
            // Parse failure means the manager speaks another format and every later ping would
            // fail the same way: clear the peer view so health falls back to pre-#183 behavior
            // instead of staying red forever.
            logger.warn(
                "cluster",
                "ping_body_invalid",
                &[("peer", peer), ("error", &err.to_string())],
            );
            if from_leader {
                PingBodyOutcome::ClearView
            } else {
                PingBodyOutcome::KeepView
            }
        }
    }
}

/// Runs `work` unless `cancelled` completes first.
async fn wait_until_ready<T>(
    cancelled: impl std::future::Future<Output = ()>,
    work: impl std::future::Future<Output = T>,
) -> Result<T, ()> {
    tokio::select! {
        biased;
        () = cancelled => Err(()),
        value = work => Ok(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn wait_until_ready_stops_when_caller_cancels() {
        let cancel = quorix_transport::CallCancel::new();
        cancel.cancel();
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ran_work = std::sync::Arc::clone(&ran);
        let result = wait_until_ready(cancel.cancelled(), async move {
            tokio::task::yield_now().await;
            ran_work.store(true, std::sync::atomic::Ordering::Release);
        })
        .await;
        assert!(result.is_err());
        assert!(!ran.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn ping_body_read_error_keeps_view_while_parse_error_and_empty_clear() {
        let logger = crate::NodeLogger::new("n1");
        assert!(matches!(
            classify_ping_body(Err("transport reset".to_owned()), true, &logger, "l1"),
            PingBodyOutcome::KeepView
        ));
        assert!(matches!(
            classify_ping_body(Ok(b"{bad-json"), true, &logger, "l1"),
            PingBodyOutcome::ClearView
        ));
        assert!(matches!(
            classify_ping_body(Ok(b""), true, &logger, "l1"),
            PingBodyOutcome::ClearView
        ));
        assert!(matches!(
            classify_ping_body(Ok(b"{bad-json"), false, &logger, "p1"),
            PingBodyOutcome::KeepView
        ));
        assert!(matches!(
            classify_ping_body(Ok(b""), false, &logger, "p1"),
            PingBodyOutcome::KeepView
        ));
        assert!(matches!(
            classify_ping_body(Ok(br#"{"term":2,"round":1}"#), true, &logger, "l1"),
            PingBodyOutcome::Replace(req) if req.term == 2 && req.round == 1
        ));
    }
}
