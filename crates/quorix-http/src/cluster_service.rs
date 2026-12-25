//! What the HTTP layer and the engine know about the node they run on and about other nodes.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::Bytes;
use quorix_common::{BoxFuture, ClusterNode, IndexUuid, NodeId, QuorixError, QuorixResult};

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
    /// The request is a call of a background job of a node: the node that runs it trusts it as
    /// the node itself, acting for the user named in [`NODE_USER_HEADER`], if any. Only code of a
    /// job sets it, or copies it from a request that arrived with the identity of a node.
    pub node_identity: bool,
}

impl NodeHttpRequest {
    /// Whether `headers` are those of a request that arrived with the identity of a node: the
    /// server keeps [`NODE_IDENTITY_HEADER`] only after it checked the secret.
    #[must_use]
    pub fn identity_of(headers: &[(String, String)]) -> bool {
        headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case(NODE_IDENTITY_HEADER))
    }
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

/// Header that carries the secret of the receiving process: the request is a call of a background
/// job and acts as the node. The server removes it from every request that does not carry the
/// secret, and keeps it (with the value `1`) on the request that does.
pub const NODE_IDENTITY_HEADER: &str = "x-quorix-node-identity";

/// Header that names the user a job acts for (base64 of a JSON object); it counts only on a
/// request that carries [`NODE_IDENTITY_HEADER`].
pub const NODE_USER_HEADER: &str = "x-quorix-node-user";

/// Internal header marking a single-document write whose `_id` was generated before routing.
pub const GENERATED_ID_HEADER: &str = "x-quorix-generated-id";

/// Internal header listing comma-separated 0-based action indices inside a sub-bulk body whose
/// `_id` values were generated before routing.
pub const GENERATED_IDS_HEADER: &str = "x-quorix-generated-ids";

/// Internal header marking a write whose ingest pipelines already ran before routing.
pub const PIPELINE_DONE_HEADER: &str = "x-quorix-pipeline-done";

/// Internal header allowing cluster resize copy writes into a target marked in progress.
pub const RESIZE_COPY_HEADER: &str = "x-quorix-resize-copy";

/// Local shard data and lineage status reported by a node for `allocate_stale_primary` probes
/// and stale-copy cleanup confirmation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardHistoryInfo {
    /// `true` when the node has local shard files on disk (outside an active recovery) or an
    /// open in-memory copy.
    pub has_data: bool,
    /// `true` when the shard unit is currently open in the node's engine.
    pub is_open: bool,
    /// Lineage id recorded locally (`None` if no shard copy exists, `Some(0)` if unmarked, or
    /// `Some(id)`).
    pub history_id: Option<u64>,
}

/// Progress callback invoked during in-place shard conversion: `(stage, done_units, total_units)`.
pub type ConvertProgress = Arc<dyn Fn(&str, u32, u32) + Send + Sync>;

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

    /// Asks `node` to verify snapshot repository `repository` against `seed`.
    ///
    /// When `settings_json` is `Some`, the node builds a temporary repository store from those
    /// settings instead of looking up a registered repository.
    fn verify_repository_node(
        &self,
        node: &NodeId,
        _repository: &str,
        _seed: &str,
        _settings_json: Option<&str>,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        let reason = format!("node [{node}] does not support repository verification");
        Box::pin(std::future::ready(Err(QuorixError::IllegalArgument {
            reason,
        })))
    }

    /// Whether this node may act as the cluster manager right now: it has had contact to a quorum
    /// within the lease. A manager that was cut off must not run jobs the new one runs as well.
    fn holds_manager_lease(&self) -> bool {
        true
    }

    /// Converts a whole index into one allocation unit per logical shard in place.
    ///
    /// Resolves to `true` when every original copy converted cleanly and `false` when one or
    /// more copies had to be failed out to finish.
    fn convert_shards(
        &self,
        _index: &str,
        _on_progress: ConvertProgress,
    ) -> BoxFuture<'_, QuorixResult<bool>> {
        let reason =
            "in-place shard conversion is only supported on clustered nodes with placement version 2"
                .to_owned();
        Box::pin(std::future::ready(Err(QuorixError::IllegalArgument {
            reason,
        })))
    }

    /// Queries `node` for whether it holds local shard data, whether the unit is open, and its
    /// recorded lineage id.
    fn shard_history(
        &self,
        node: &NodeId,
        _index_uuid: IndexUuid,
        _index_name: &str,
        _shard: u32,
        _timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<ShardHistoryInfo>> {
        let reason = format!("node [{node}] does not support shard history probes");
        Box::pin(std::future::ready(Err(QuorixError::IllegalState {
            reason,
        })))
    }

    /// Blocking wrapper around [`Self::shard_history`] for follower threads that run outside
    /// async handlers.
    fn shard_history_blocking(
        &self,
        node: &NodeId,
        _index_uuid: IndexUuid,
        _index_name: &str,
        _shard: u32,
        _timeout: Duration,
    ) -> QuorixResult<ShardHistoryInfo> {
        Err(QuorixError::IllegalState {
            reason: format!("node [{node}] does not support shard history probes"),
        })
    }

    /// Runs a request of a background job and waits for the answer, at most `request.timeout`.
    /// Without `node` it enters through the front handler of this node, which sends it where the
    /// data is; with `node` that node answers it alone. Blocks the calling thread.
    fn job_http(
        &self,
        _node: Option<&NodeId>,
        _request: NodeHttpRequest,
    ) -> QuorixResult<NodeHttpResponse> {
        Err(QuorixError::IllegalArgument {
            reason: "this node is not part of a cluster".to_owned(),
        })
    }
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
        placement_version: 0,
        process_id: String::new(),
    })
}
