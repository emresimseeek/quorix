//! Asks other nodes for the values that only they hold (statistics, sizes of their copies).
//! All nodes are asked in parallel under one deadline; a node that does not answer becomes a
//! failure entry, it never blocks or fails the answer.

use std::sync::Arc;
use std::time::Duration;

use hyper::HeaderMap;
use hyper::body::Bytes;
use quorix_common::{ClusterNode, NodeId};
use tokio::task::JoinSet;

use crate::cluster_service::{ClusterService, NodeHttpRequest};
use crate::cluster_view::LOCAL_ONLY_HEADER;
use crate::json_out::{write_json_str, write_key};

/// Deadline for the answers of other nodes.
pub(crate) const FANOUT_TIMEOUT: Duration = Duration::from_secs(10);
/// Largest answer taken from another node.
const MAX_REPLY_BYTES: usize = 16 * 1024 * 1024;

/// What one node answered.
#[derive(Debug)]
pub(crate) struct NodeReply {
    pub node: Arc<ClusterNode>,
    /// The body of a `200` answer, or why there is none.
    pub body: Result<Bytes, String>,
}

/// Headers of the original request that a call to another node repeats: the credentials go
/// along, so the other node decides about the user again.
fn forwarded_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = headers
        .iter()
        .filter(|(name, _)| {
            !matches!(
                name.as_str(),
                "host" | "content-length" | "connection" | "transfer-encoding" | "accept-encoding"
            ) && name.as_str() != LOCAL_ONLY_HEADER
        })
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect();
    out.push((LOCAL_ONLY_HEADER.to_owned(), "true".to_owned()));
    out
}

/// Runs `GET path` on every node of `nodes` (never on this node) and returns the answers in the
/// order of `nodes`.
pub(crate) async fn get_from_nodes(
    cluster: &Arc<dyn ClusterService>,
    nodes: &[Arc<ClusterNode>],
    path: &str,
    headers: &HeaderMap,
    timeout: Duration,
) -> Vec<NodeReply> {
    let headers = forwarded_headers(headers);
    let mut calls: JoinSet<(usize, Result<Bytes, String>)> = JoinSet::new();
    for (slot, node) in nodes.iter().enumerate() {
        let cluster = Arc::clone(cluster);
        let id: NodeId = node.id.clone();
        let request = NodeHttpRequest {
            method: "GET".to_owned(),
            path: path.to_owned(),
            headers: headers.clone(),
            body: Bytes::new(),
            timeout,
        };
        calls.spawn(async move {
            let answer = tokio::time::timeout(timeout, cluster.node_http(&id, request)).await;
            let body = match answer {
                Err(_) => Err(format!("node [{id}] did not answer in time")),
                Ok(Err(err)) => Err(err.to_string()),
                Ok(Ok(reply)) if reply.status != 200 => {
                    Err(format!("node [{id}] answered with status {}", reply.status))
                }
                Ok(Ok(reply)) if reply.body.len() > MAX_REPLY_BYTES => {
                    Err(format!("node [{id}] answered with too much data"))
                }
                Ok(Ok(reply)) => Ok(reply.body),
            };
            (slot, body)
        });
    }
    let mut bodies: Vec<Option<Result<Bytes, String>>> = nodes.iter().map(|_| None).collect();
    while let Some(joined) = calls.join_next().await {
        if let Ok((slot, body)) = joined {
            bodies[slot] = Some(body);
        }
    }
    nodes
        .iter()
        .zip(bodies)
        .map(|(node, body)| NodeReply {
            node: Arc::clone(node),
            body: body.unwrap_or_else(|| Err("the call to the node was aborted".to_owned())),
        })
        .collect()
}

/// Writes the `_nodes` header of a node-level answer: how many nodes were asked, how many
/// answered and why the others did not.
pub(crate) fn write_nodes_header(out: &mut Vec<u8>, total: usize, failures: &[(NodeId, String)]) {
    out.extend_from_slice(b"\"_nodes\":{\"total\":");
    out.extend_from_slice(total.to_string().as_bytes());
    out.extend_from_slice(b",\"successful\":");
    out.extend_from_slice(total.saturating_sub(failures.len()).to_string().as_bytes());
    out.extend_from_slice(b",\"failed\":");
    out.extend_from_slice(failures.len().to_string().as_bytes());
    if !failures.is_empty() {
        out.extend_from_slice(b",\"failures\":[");
        for (i, (node, reason)) in failures.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"type\":\"failed_node_exception\",\"reason\":");
            write_json_str(out, &format!("Failed node [{node}]"));
            out.extend_from_slice(b",\"node_id\":");
            write_json_str(out, node.as_str());
            out.extend_from_slice(b",\"caused_by\":{");
            write_key(out, "type");
            write_json_str(out, "node_not_connected_exception");
            out.extend_from_slice(b",\"reason\":");
            write_json_str(out, reason);
            out.extend_from_slice(b"}}");
        }
        out.push(b']');
    }
    out.push(b'}');
}

#[cfg(test)]
mod tests {
    use quorix_common::{BoxFuture, QuorixError, QuorixResult};

    use super::*;
    use crate::cluster_service::NodeHttpResponse;
    use crate::cluster_view::tests::{data_roles, node};

    /// Answers `{"ok":true}` for the node `up` and fails for every other node.
    struct Fake {
        up: NodeId,
    }

    impl ClusterService for Fake {
        fn local_node_id(&self) -> NodeId {
            self.up.clone()
        }

        fn cluster_manager(&self) -> Option<NodeId> {
            Some(self.up.clone())
        }

        fn is_clustered(&self) -> bool {
            true
        }

        fn node_http(
            &self,
            node: &NodeId,
            request: NodeHttpRequest,
        ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
            let up = *node == self.up;
            let marked = request
                .headers
                .iter()
                .any(|(name, _)| name == LOCAL_ONLY_HEADER);
            Box::pin(async move {
                if up && marked {
                    Ok(NodeHttpResponse {
                        status: 200,
                        headers: Vec::new(),
                        body: Bytes::from_static(b"{\"ok\":true}"),
                    })
                } else {
                    Err(QuorixError::IllegalArgument {
                        reason: "node is down".to_owned(),
                    })
                }
            })
        }
    }

    #[tokio::test]
    async fn answers_keep_the_order_and_a_failed_node_does_not_fail_the_rest() {
        let up = Arc::new(node("up", "up", &data_roles(), 1));
        let down = Arc::new(node("down", "down", &data_roles(), 2));
        let cluster: Arc<dyn ClusterService> = Arc::new(Fake { up: up.id.clone() });
        let nodes = vec![Arc::clone(&down), Arc::clone(&up)];
        let replies = get_from_nodes(
            &cluster,
            &nodes,
            "/_nodes/_local/stats",
            &HeaderMap::new(),
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(replies.len(), 2);
        assert_eq!(replies[0].node.id, down.id);
        assert!(replies[0].body.is_err());
        assert_eq!(replies[1].body.as_ref().unwrap().as_ref(), b"{\"ok\":true}");
    }

    #[test]
    fn failures_are_listed_in_the_nodes_header() {
        let mut out = Vec::new();
        out.push(b'{');
        let failures = vec![(NodeId::new("down").unwrap(), "node is down".to_owned())];
        write_nodes_header(&mut out, 3, &failures);
        out.push(b'}');
        let json: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(json["_nodes"]["total"], 3);
        assert_eq!(json["_nodes"]["successful"], 2);
        assert_eq!(json["_nodes"]["failed"], 1);
        assert_eq!(json["_nodes"]["failures"][0]["node_id"], "down");
        assert_eq!(
            json["_nodes"]["failures"][0]["caused_by"]["reason"],
            "node is down"
        );
    }
}
