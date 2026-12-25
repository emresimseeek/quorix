//! Requests that only the leader answers: joining, leaving, and committing state changes.

use std::sync::Arc;
use std::time::Duration;

use quorix_common::{
    ApplyOutcome, ClusterNode, ClusterStateDelta, MetadataStore, NodeId, QuorixError, QuorixResult,
};
use quorix_raft::QuorixRaftNode;
use quorix_transport::{CallPeer, NodeCallError};

use super::core::ClusterCore;
use super::takeover;
use super::wire::{JoinReply, JoinRequest, LeaveRequest};

/// Time a joining node gets to catch up with the log before it is promoted.
const JOIN_CATCHUP: Duration = Duration::from_secs(20);
/// Time a join request waits for another membership change to finish.
const MEMBERSHIP_QUEUE: Duration = Duration::from_secs(40);

fn refusal(status: u16, error_type: &str, reason: impl Into<String>) -> NodeCallError {
    NodeCallError::new(status, error_type, reason, false)
}

/// Error for a request that reached a node that does not lead.
#[must_use]
pub fn not_leader(core: &ClusterCore) -> NodeCallError {
    let leader = core
        .leader_node()
        .map_or_else(|| "none".to_owned(), |node| node.name);
    refusal(
        503,
        "cluster_manager_not_discovered_exception",
        format!(
            "node [{}] is not the cluster manager (leader: {leader})",
            core.settings.node_name
        ),
    )
}

/// Commits `delta` through this node, which must lead.
pub async fn commit_delta(
    core: &ClusterCore,
    delta: ClusterStateDelta,
) -> QuorixResult<ApplyOutcome> {
    match tokio::time::timeout(core.settings.manager_timeout, core.raft.apply_delta(delta)).await {
        Ok(result) => result,
        Err(_) => Err(QuorixError::Timeout {
            reason: "the cluster state change did not finish in time; its outcome is unknown"
                .to_owned(),
        }),
    }
}

fn validate_joining(node: &ClusterNode, peer: &CallPeer) -> Result<(), NodeCallError> {
    if node.id.as_str().is_empty() || node.raft_id != ClusterNode::raft_id_for(&node.id) {
        return Err(refusal(
            400,
            "illegal_argument_exception",
            format!(
                "node [{}] announces a raft id that does not belong to its id",
                node.id
            ),
        ));
    }
    if peer.node_id != node.id {
        return Err(refusal(
            400,
            "illegal_argument_exception",
            "a node can only join for itself",
        ));
    }
    if node.control_addr.is_empty() || node.data_addr.is_empty() {
        return Err(refusal(
            400,
            "illegal_argument_exception",
            format!("node [{}] announces no transport address", node.id),
        ));
    }
    Ok(())
}

fn join_refusal_reason(
    me: &NodeId,
    joining: &NodeId,
    untaken_metadata: bool,
) -> Option<&'static str> {
    if joining != me && untaken_metadata {
        Some("the founding node has not taken over its standalone metadata yet; retry joining")
    } else {
        None
    }
}

/// Adds a node to the cluster state and to the Raft group. Safe to repeat.
pub async fn handle_join(
    core: &Arc<ClusterCore>,
    request: JoinRequest,
    peer: &CallPeer,
) -> Result<JoinReply, NodeCallError> {
    if !core.is_leader() {
        return Err(not_leader(core));
    }
    let node = request.node;
    validate_joining(&node, peer)?;
    let _guard = tokio::time::timeout(MEMBERSHIP_QUEUE, core.membership_lock.lock())
        .await
        .map_err(|_| {
            refusal(
                503,
                "cluster_manager_not_discovered_exception",
                "another membership change is still running",
            )
        })?;
    if let Some(reason) = join_refusal_reason(
        &core.node_id,
        &node.id,
        takeover::has_untaken_metadata(&core.state_dir),
    ) {
        core.logger.warn(
            "cluster",
            "join_refused",
            &[("node", node.id.as_str()), ("reason", reason)],
        );
        return Err(refusal(
            503,
            "cluster_manager_not_discovered_exception",
            reason,
        ));
    }
    // The state learns the node first: a refusal (raft id of another node, unknown role text)
    // must come before the node becomes a member of the Raft group.
    let delta = ClusterStateDelta::NodeJoined { node: node.clone() };
    match commit_delta(core, delta).await {
        Ok(_) => {}
        Err(err @ QuorixError::IllegalArgument { .. }) => {
            core.logger.warn(
                "cluster",
                "join_refused",
                &[("node", node.id.as_str()), ("reason", &err.to_string())],
            );
            return Err(NodeCallError::from_quorix(&err, false));
        }
        Err(err) => return Err(NodeCallError::from_quorix(&err, true)),
    }

    core.peers.register(&node).await;
    let as_voter = node
        .roles
        .iter()
        .any(|r| r == "cluster_manager" || r == "master");
    let member = QuorixRaftNode::new(
        node.raft_id,
        node.data_addr.clone(),
        node.control_addr.clone(),
    );
    core.raft
        .handle_join_request(member, as_voter, JOIN_CATCHUP)
        .await
        .map_err(|err| NodeCallError::from_quorix(&err, false))?;
    core.logger.info(
        "cluster",
        "node_joined",
        &[
            ("node", node.name.as_str()),
            ("id", node.id.as_str()),
            ("voter", if as_voter { "true" } else { "false" }),
        ],
    );
    Ok(JoinReply {
        state_version: core.state().state_version,
    })
}

/// Marks a node that announces its leave as absent at once.
pub async fn handle_leave(
    core: &Arc<ClusterCore>,
    request: LeaveRequest,
    peer: &CallPeer,
) -> Result<(), NodeCallError> {
    if !core.is_leader() {
        return Err(not_leader(core));
    }
    if peer.node_id != request.node_id {
        return Err(refusal(
            400,
            "illegal_argument_exception",
            "a node can only leave for itself",
        ));
    }
    node_left(core, &request.node_id)
        .await
        .map_err(|err| NodeCallError::from_quorix(&err, true))
}

/// Commits `NodeLeft` for `node_id`; an unknown node is not an error.
pub async fn node_left(core: &ClusterCore, node_id: &NodeId) -> QuorixResult<()> {
    match commit_delta(
        core,
        ClusterStateDelta::NodeLeft {
            node_id: node_id.clone(),
        },
    )
    .await
    {
        Ok(_) | Err(QuorixError::IllegalArgument { .. }) => Ok(()),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_is_refused_for_other_nodes_while_standalone_metadata_is_untaken() {
        let me = NodeId::new("a").expect("id");
        let other = NodeId::new("b").expect("id");
        let reason = join_refusal_reason(&me, &other, true).expect("refused");
        assert!(reason.contains("standalone metadata"), "{reason}");
        assert_eq!(join_refusal_reason(&me, &me, true), None);
        assert_eq!(join_refusal_reason(&me, &other, false), None);
    }
}
