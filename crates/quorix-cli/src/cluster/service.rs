//! The `ClusterService` of a clustered node and the call that runs an HTTP request on a node.

use std::sync::Arc;

use quorix_common::{BoxFuture, NodeId, QuorixError, QuorixResult};
use quorix_http::cluster_service::{ClusterService, NodeHttpRequest, NodeHttpResponse};
use quorix_transport::{CallClass, NodeCallError};

use super::calls::{CallSpec, call_collect};
use super::core::ClusterCore;
use super::wire::{
    HttpCallHead, MAX_HTTP_ANSWER, METHOD_HTTP, call_error, decode_http_answer, encode,
};

/// Runs `request` on `node`: here through the loopback server, elsewhere through a node call.
///
/// The error keeps `may_have_executed`, so the caller knows whether a retry is safe.
pub async fn call_node_http(
    core: &ClusterCore,
    node: &NodeId,
    request: NodeHttpRequest,
) -> Result<NodeHttpResponse, NodeCallError> {
    if *node == core.node_id {
        let Some(local) = core.local_http.get() else {
            return Err(NodeCallError::new(
                503,
                "node_not_connected_exception",
                "the HTTP server of the node is not ready",
                false,
            ));
        };
        core.wait_primaries_applied(tokio::time::Instant::now() + request.timeout)
            .await;
        return local
            .run(&request)
            .await
            .map_err(|err| NodeCallError::from_quorix(&err, true));
    }
    let head = HttpCallHead {
        method: request.method.clone(),
        path: request.path.clone(),
        headers: request.headers.clone(),
        state_version: core.state().state_version,
        node_identity: request.node_identity,
    };
    let header = encode(&head).map_err(|err| NodeCallError::from_quorix(&err, false))?;
    let answer = call_collect(
        &core.network,
        node,
        CallSpec {
            class: CallClass::Bulk,
            method: METHOD_HTTP,
            header,
            body: request.body.to_vec(),
            timeout: request.timeout,
        },
        MAX_HTTP_ANSWER,
    )
    .await?;
    let (head, body) = decode_http_answer(answer)?;
    Ok(NodeHttpResponse {
        status: head.status,
        headers: head.headers,
        body: body.into(),
    })
}

/// Whether the headers carry the marker that this node's own loopback client adds to every
/// request that comes from another node.
pub fn is_node_call(core: &ClusterCore, marker: Option<&str>) -> bool {
    let Some(local) = core.local_http.get() else {
        return false;
    };
    marker.is_some_and(|v| same_secret(v, local.secret()))
}

/// Compares two secrets without stopping at the first difference.
fn same_secret(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |diff, (x, y)| diff | (x ^ y))
            == 0
}

/// `ClusterService` backed by the cluster core.
pub struct CoreClusterService {
    core: Arc<ClusterCore>,
    /// Runtime that runs the requests of background jobs, which wait on their own threads.
    runtime: Option<tokio::runtime::Handle>,
}

impl CoreClusterService {
    /// Wraps the core; call it on the runtime of the node.
    #[must_use]
    pub fn new(core: Arc<ClusterCore>) -> Self {
        Self {
            core,
            runtime: tokio::runtime::Handle::try_current().ok(),
        }
    }
}

impl ClusterService for CoreClusterService {
    fn local_node_id(&self) -> NodeId {
        self.core.node_id.clone()
    }

    fn cluster_manager(&self) -> Option<NodeId> {
        self.core.leader_id()
    }

    fn holds_manager_lease(&self) -> bool {
        let lease = std::time::Duration::from_millis(
            self.core.settings.raft_timing.election_timeout_max_ms,
        );
        super::write_gate::check_lease(&self.core, lease).is_ok()
    }

    fn coordination(&self) -> Option<quorix_http::cluster_service::Coordination> {
        let state = self.core.state();
        let mut voters: Vec<NodeId> = self
            .core
            .voters()
            .iter()
            .filter_map(|raft_id| state.node_by_raft_id(*raft_id).map(|node| node.id.clone()))
            .collect();
        if self.core.voters().contains(&self.core.raft_id) && !voters.contains(&self.core.node_id) {
            voters.push(self.core.node_id.clone());
        }
        voters.sort();
        Some(quorix_http::cluster_service::Coordination {
            term: self.core.metrics().current_term,
            voters,
        })
    }

    fn is_clustered(&self) -> bool {
        true
    }

    fn is_node_call(&self, marker: Option<&str>) -> bool {
        is_node_call(&self.core, marker)
    }

    fn node_http(
        &self,
        node: &NodeId,
        request: NodeHttpRequest,
    ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
        let node = node.clone();
        Box::pin(async move {
            call_node_http(&self.core, &node, request)
                .await
                .map_err(|err| call_error(&err))
        })
    }

    fn job_http(
        &self,
        node: Option<&NodeId>,
        request: NodeHttpRequest,
    ) -> QuorixResult<NodeHttpResponse> {
        let Some(runtime) = &self.runtime else {
            return Err(QuorixError::ServiceUnavailable {
                reason: "the node has no runtime for the request of a job".to_owned(),
            });
        };
        let call = async {
            match node {
                Some(node) => call_node_http(&self.core, node, request).await,
                None => {
                    let Some(local) = self.core.local_http.get() else {
                        return Err(NodeCallError::new(
                            503,
                            "node_not_connected_exception",
                            "the HTTP server of the node is not ready",
                            false,
                        ));
                    };
                    local
                        .run_routed(&request)
                        .await
                        .map_err(|err| NodeCallError::from_quorix(&err, true))
                }
            }
        };
        // Works from a thread of the blocking pool and from a plain thread.
        tokio::task::block_in_place(|| runtime.block_on(call)).map_err(|err| call_error(&err))
    }
}
