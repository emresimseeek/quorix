//! What the HTTP layer and the engine know about the node they run on and about other nodes.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::Bytes;
use quorix_common::{BoxFuture, ClusterNode, NodeId, QuorixError, QuorixResult};

/// An HTTP request that another node runs with its own handler.
#[derive(Debug, Clone)]
pub struct NodeHttpRequest {
    /// HTTP method.
    pub method: String,
    /// Path with the query string.
    pub path: String,
    /// Headers of the original request, credentials included.
    pub headers: Vec<(String, String)>,
    /// Request body.
    pub body: Bytes,
    /// Longest time to wait for the answer.
    pub timeout: Duration,
}

/// The answer to a [`NodeHttpRequest`].
#[derive(Debug, Clone)]
pub struct NodeHttpResponse {
    /// HTTP status.
    pub status: u16,
    /// Response headers.
    pub headers: Vec<(String, String)>,
    /// Response body.
    pub body: Bytes,
}

/// What the voting of the cluster looks like now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Coordination {
    /// Current term of the metadata group.
    pub term: u64,
    /// Nodes that vote.
    pub voters: Vec<NodeId>,
}

/// Header that marks a request as sent by a node of the cluster; its value is a secret of the
/// receiving process.
pub const NODE_CALL_HEADER: &str = "x-quorix-forwarded";

/// Access to the cluster this node belongs to.
///
/// Nodes and copies are read from the cluster state; this trait adds what the state does not
/// hold: who the node itself is, who leads, and how to reach the others.
pub trait ClusterService: Send + Sync {
    /// Id of this node.
    fn local_node_id(&self) -> NodeId;

    /// The elected cluster manager, `None` while there is none.
    fn cluster_manager(&self) -> Option<NodeId>;

    /// Term and voters of the metadata group, `None` for a node that runs alone.
    fn coordination(&self) -> Option<Coordination> {
        None
    }

    /// Whether other nodes can exist. `false` for a node that runs alone.
    fn is_clustered(&self) -> bool;

    /// Whether a request whose [`NODE_CALL_HEADER`] has the value `marker` was sent by a node
    /// of the cluster: it is answered with what this node holds and is not forwarded again.
    fn is_node_call(&self, _marker: Option<&str>) -> bool {
        false
    }

    /// Runs `request` on `node`, only with what that node holds: it is not forwarded again.
    fn node_http(
        &self,
        node: &NodeId,
        request: NodeHttpRequest,
    ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>>;
}

/// [`ClusterService`] of a node that runs alone.
#[derive(Debug, Clone)]
pub struct StandaloneCluster {
    node_id: NodeId,
}

impl StandaloneCluster {
    /// The node of an engine that was not connected to a cluster.
    pub(crate) fn unnamed() -> Self {
        let node_id = "quorix-node-1"
            .parse()
            .unwrap_or_else(|_| unreachable!("a constant name"));
        Self { node_id }
    }

    /// A node alone with the id `node_id`.
    #[must_use]
    pub fn new(node_id: NodeId) -> Self {
        Self { node_id }
    }
}

impl ClusterService for StandaloneCluster {
    fn local_node_id(&self) -> NodeId {
        self.node_id.clone()
    }

    fn cluster_manager(&self) -> Option<NodeId> {
        Some(self.node_id.clone())
    }

    fn is_clustered(&self) -> bool {
        false
    }

    fn node_http(
        &self,
        node: &NodeId,
        _request: NodeHttpRequest,
    ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
        let reason = format!("node [{node}] is not part of the cluster");
        Box::pin(std::future::ready(Err(QuorixError::IllegalArgument {
            reason,
        })))
    }
}

/// Description of a node with `id` that the cluster state does not know (engines in tests).
pub(crate) fn unknown_node(id: NodeId) -> Arc<ClusterNode> {
    Arc::new(ClusterNode {
        raft_id: ClusterNode::raft_id_for(&id),
        name: id.as_str().to_owned(),
        id,
        control_addr: "127.0.0.1:9301".to_owned(),
        data_addr: "127.0.0.1:9300".to_owned(),
        http_addr: "127.0.0.1:9200".to_owned(),
        roles: vec![
            "cluster_manager".to_owned(),
            "data".to_owned(),
            "ingest".to_owned(),
        ],
        version: env!("CARGO_PKG_VERSION").to_owned(),
        attributes: BTreeMap::new(),
        present: true,
    })
}
