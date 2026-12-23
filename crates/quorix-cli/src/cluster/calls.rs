//! Calls to other nodes: one helper for small calls, the Raft transport and the delta forwarder.

use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterStateDelta, NodeId, QuorixError, QuorixResult,
};
use quorix_raft::{
    DeltaForwarder, MAX_RPC_BYTES, QuorixRaftNode, RaftDeltaReply, RaftRpcKind, RaftTransport,
};
use quorix_transport::{CallClass, NodeCallError, NodeCallRequest};
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::peers::PeerBook;
use super::wire::{
    MAX_CONTROL_ANSWER, METHOD_DELTA, METHOD_RAFT, SharedNetwork, call_error, decode, encode,
};

/// What one node call carries.
pub struct CallSpec<'a> {
    /// Plane of the call.
    pub class: CallClass,
    /// Method name.
    pub method: &'a str,
    /// Small header, may be empty.
    pub header: Vec<u8>,
    /// Body, may be empty.
    pub body: Vec<u8>,
    /// Longest time for the whole call.
    pub timeout: Duration,
}

/// Calls `peer` and reads the whole answer, at most `limit` bytes.
pub async fn call_collect(
    network: &SharedNetwork,
    peer: &NodeId,
    spec: CallSpec<'_>,
    limit: usize,
) -> Result<Vec<u8>, NodeCallError> {
    let CallSpec {
        class,
        method,
        header,
        body,
        timeout,
    } = spec;
    let mut request = NodeCallRequest::new(class, method, header, timeout);
    if !body.is_empty() {
        request = request.with_body_bytes(body);
    }
    network
        .node_call(peer.clone(), request)
        .await?
        .collect(limit)
        .await
}

/// A control call with JSON request and answer.
pub async fn call_json<Q: Serialize, A: DeserializeOwned>(
    network: &SharedNetwork,
    peer: &NodeId,
    method: &str,
    request: &Q,
    timeout: Duration,
) -> Result<A, NodeCallError> {
    let body = encode(request).map_err(|err| NodeCallError::from_quorix(&err, false))?;
    let answer = call_collect(
        network,
        peer,
        CallSpec {
            class: CallClass::Control,
            method,
            header: Vec::new(),
            body,
            timeout,
        },
        MAX_CONTROL_ANSWER,
    )
    .await?;
    decode(&answer)
}

fn io_error(err: &NodeCallError) -> io::Error {
    let kind = if err.is_unreachable() {
        io::ErrorKind::NotConnected
    } else if err.status == 408 {
        io::ErrorKind::TimedOut
    } else if err.status == 400 {
        io::ErrorKind::InvalidData
    } else {
        io::ErrorKind::Other
    };
    io::Error::new(kind, err.to_string())
}

/// Carries Raft messages over node calls.
pub struct NodeCallRaftTransport {
    network: SharedNetwork,
    peers: Arc<PeerBook>,
}

impl NodeCallRaftTransport {
    /// Creates the transport.
    #[must_use]
    pub fn new(network: SharedNetwork, peers: Arc<PeerBook>) -> Self {
        Self { network, peers }
    }
}

impl RaftTransport for NodeCallRaftTransport {
    fn send<'a>(
        &'a self,
        target: &'a QuorixRaftNode,
        kind: RaftRpcKind,
        body: Vec<u8>,
        deadline: Instant,
    ) -> BoxFuture<'a, io::Result<Vec<u8>>> {
        Box::pin(async move {
            let peer = self.peers.node_for_raft(target.node_id).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotConnected,
                    format!("raft member {} is not known yet", target.node_id),
                )
            })?;
            let timeout = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1));
            call_collect(
                &self.network,
                &peer,
                CallSpec {
                    class: CallClass::Control,
                    method: METHOD_RAFT,
                    header: vec![kind.code()],
                    body,
                    timeout,
                },
                MAX_RPC_BYTES,
            )
            .await
            .map_err(|err| io_error(&err))
        })
    }
}

/// Sends cluster state changes to the leader.
pub struct NodeCallDeltaForwarder {
    network: SharedNetwork,
    peers: Arc<PeerBook>,
}

impl NodeCallDeltaForwarder {
    /// Creates the forwarder.
    #[must_use]
    pub fn new(network: SharedNetwork, peers: Arc<PeerBook>) -> Self {
        Self { network, peers }
    }
}

impl DeltaForwarder for NodeCallDeltaForwarder {
    fn forward<'a>(
        &'a self,
        leader_raft_id: u64,
        _leader_control_addr: Option<&'a str>,
        delta: ClusterStateDelta,
        deadline: Instant,
    ) -> BoxFuture<'a, QuorixResult<ApplyOutcome>> {
        Box::pin(async move {
            let Some(leader) = self.peers.node_for_raft(leader_raft_id) else {
                return Err(QuorixError::NotLeader {
                    leader_raft_id: Some(leader_raft_id),
                    leader_control_addr: None,
                    reason: format!("leader {leader_raft_id} is not known to this node yet"),
                });
            };
            let timeout = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1));
            let body = encode(&delta)?;
            let answer = call_collect(
                &self.network,
                &leader,
                CallSpec {
                    class: CallClass::Control,
                    method: METHOD_DELTA,
                    header: Vec::new(),
                    body,
                    timeout,
                },
                MAX_CONTROL_ANSWER,
            )
            .await
            .map_err(|err| {
                if err.is_unreachable() {
                    // Nothing was sent, so any delta may be sent again.
                    QuorixError::NotLeader {
                        leader_raft_id: Some(leader_raft_id),
                        leader_control_addr: None,
                        reason: err.reason.clone(),
                    }
                } else if err.may_have_executed {
                    // The leader may have committed it; the caller decides by the delta.
                    QuorixError::Timeout {
                        reason: format!(
                            "outcome of the state change on [{leader}] is unknown: {err}"
                        ),
                    }
                } else {
                    call_error(&err)
                }
            })?;
            let reply: RaftDeltaReply = decode(&answer).map_err(|err| err.to_quorix())?;
            reply.into_result()
        })
    }
}
