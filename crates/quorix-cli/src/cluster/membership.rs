//! Requests that only the leader answers: joining, leaving, and committing state changes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_common::{
    ApplyOutcome, ClusterNode, ClusterState, ClusterStateDelta, MetadataStore, NodeId, QuorixError,
    QuorixResult,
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
    commit_delta_until(core, delta, Instant::now() + core.settings.manager_timeout).await
}

/// Commits `delta` through this node before `deadline`.
pub(super) async fn commit_delta_until(
    core: &ClusterCore,
    delta: ClusterStateDelta,
    deadline: Instant,
) -> QuorixResult<ApplyOutcome> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(QuorixError::Timeout {
            reason: "the cluster state change did not finish in time; its outcome is unknown"
                .to_owned(),
        });
    }
    match tokio::time::timeout(remaining, core.raft.apply_delta(delta)).await {
        Ok(result) => result,
        Err(_) => Err(QuorixError::Timeout {
            reason: "the cluster state change did not finish in time; its outcome is unknown"
                .to_owned(),
        }),
    }
}

fn is_index_creation(delta: &ClusterStateDelta) -> bool {
    matches!(
        delta,
        ClusterStateDelta::CreateIndex { .. }
            | ClusterStateDelta::CreateSplitIndex { .. }
            | ClusterStateDelta::CreateDataStream { .. }
            | ClusterStateDelta::CreateSplitDataStream { .. }
            | ClusterStateDelta::CreateResizeTarget { .. }
    )
}

fn should_wait_for_placement_v1(state: &ClusterState) -> bool {
    if !state.indices.is_empty() {
        return false;
    }
    // If any known member (including an absent one) supports only placement version 0,
    // version 1 cannot be committed; let index creation proceed as before.
    if state
        .nodes
        .values()
        .any(|node| node.placement_version < quorix_common::PLACEMENT_VERSION)
    {
        return false;
    }
    // Also wait until every present node has restored its process_id after the 0 -> 1 switch
    // (which clears process_id); otherwise a CreateIndex committed in that window gets its
    // primary_term bumped 1 -> 2 when NodeJoined arrives before the shard is created.
    state.placement_version < quorix_common::PLACEMENT_VERSION
        || state
            .nodes
            .values()
            .any(|node| node.present && node.process_id.is_empty())
}

/// Waits until placement version 1 is committed before creating an index on a fresh cluster so
/// no index is placed at version 0 or hits the `0 -> 1` `process_id` clear. Upgrades that already
/// hold indices at version 0 are not blocked.
pub(super) async fn wait_for_placement_v1(
    core: &ClusterCore,
    delta: &ClusterStateDelta,
    deadline: Instant,
) -> QuorixResult<()> {
    if !is_index_creation(delta) || !should_wait_for_placement_v1(&core.state()) {
        return Ok(());
    }
    let _waiter = super::discovery::note_placement_v1_waiter();
    let mut versions = core.raft.subscribe();
    while should_wait_for_placement_v1(&core.state()) {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(QuorixError::ClusterManagerNotDiscovered {
                reason: "placement version 1 is not committed yet; index creation timed out"
                    .to_owned(),
            });
        }
        match tokio::time::timeout(remaining, versions.changed()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                return Err(QuorixError::ServiceUnavailable {
                    reason: "cluster state stream closed while waiting for placement version 1"
                        .to_owned(),
                });
            }
            Err(_) => {
                return Err(QuorixError::ClusterManagerNotDiscovered {
                    reason: "placement version 1 is not committed yet; index creation timed out"
                        .to_owned(),
                });
            }
        }
    }
    Ok(())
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

    #[test]
    fn placement_v1_wait_only_blocks_fresh_v0_clusters() {
        let empty_v0 = ClusterState::empty(quorix_common::IndexUuid::from_bytes([1; 16]), "c");
        assert_eq!(empty_v0.placement_version, 0);
        assert!(empty_v0.indices.is_empty());
        assert!(should_wait_for_placement_v1(&empty_v0));

        // An upgraded cluster that already holds an index at version 0 is not blocked.
        let with_index = empty_v0
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                uuid: quorix_common::IndexUuid::from_bytes([2; 16]),
                name: "existing".to_owned(),
                settings: quorix_common::IndexSettings::new(1, 0),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create")
            .next_state;
        assert!(!should_wait_for_placement_v1(&with_index));

        let mut empty_v1 = empty_v0;
        empty_v1.placement_version = quorix_common::PLACEMENT_VERSION;
        assert!(!should_wait_for_placement_v1(&empty_v1));

        // Present node with cleared process_id right after 0 -> 1 must still wait.
        let mut node = ClusterNode {
            id: NodeId::new("a").expect("id"),
            raft_id: ClusterNode::raft_id_for(&NodeId::new("a").expect("id")),
            name: "a".to_owned(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
            version: "1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: quorix_common::PLACEMENT_VERSION,
            process_id: String::new(),
        };
        let cleared = empty_v1
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node: node.clone() })
            .expect("join cleared")
            .next_state;
        assert!(should_wait_for_placement_v1(&cleared));

        node.process_id = "a-1".to_owned();
        let restored = cleared
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
            .expect("join restored")
            .next_state;
        assert!(!should_wait_for_placement_v1(&restored));

        // A cluster with any known member (present or absent) reporting only version 0 must not
        // wait because version 1 cannot be committed.
        let v0_base = ClusterState::empty(quorix_common::IndexUuid::from_bytes([3; 16]), "v0");
        let v0_node = ClusterNode {
            id: NodeId::new("old").expect("id"),
            raft_id: ClusterNode::raft_id_for(&NodeId::new("old").expect("id")),
            name: "old".to_owned(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
            version: "1.0.0".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: 0,
            process_id: String::new(),
        };
        let with_old_present = v0_base
            .apply_delta_pure(ClusterStateDelta::NodeJoined {
                node: v0_node.clone(),
            })
            .expect("join old")
            .next_state;
        assert!(!should_wait_for_placement_v1(&with_old_present));

        let with_old_absent = with_old_present
            .apply_delta_pure(ClusterStateDelta::NodeLeft {
                node_id: v0_node.id,
            })
            .expect("leave old")
            .next_state;
        assert!(!should_wait_for_placement_v1(&with_old_absent));
    }
}
