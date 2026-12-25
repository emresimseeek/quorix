//! Method names and messages of the calls between nodes.

use std::sync::Arc;

use quorix_common::{ClusterNode, NodeId, QuorixError, QuorixResult};
use quorix_transport::{CALL_CHUNK_BYTES, NodeCallError, ResponseSender};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// A Raft message; the header byte is the kind.
pub const METHOD_RAFT: &str = "cluster.raft";
/// Asks a node what it knows about its cluster.
pub const METHOD_DISCOVER: &str = "cluster.discover";
/// Asks the leader to add the calling node.
pub const METHOD_JOIN: &str = "cluster.join";
/// Tells the leader that the calling node leaves.
pub const METHOD_LEAVE: &str = "cluster.leave";
/// The leader checks a node.
pub const METHOD_PING: &str = "cluster.ping";
/// A cluster state change that the receiver applies as leader.
pub const METHOD_DELTA: &str = "cluster.delta";
/// An HTTP request that the receiver runs with its own handler.
pub const METHOD_HTTP: &str = "cluster.http";
/// Asks a node to verify a snapshot repository against a seed file.
pub const METHOD_REPO_VERIFY: &str = "cluster.repo_verify";
/// Asks a node whether it holds data for a shard, whether it is open, and its history id.
pub const METHOD_SHARD_HISTORY: &str = "cluster.shard_history";

/// Largest answer of a small control call.
pub const MAX_CONTROL_ANSWER: usize = 4 * 1024 * 1024;
/// Largest forwarded HTTP answer that a node holds in memory.
pub const MAX_HTTP_ANSWER: usize = 256 * 1024 * 1024;

/// What a node says about itself when it asks another for its view of the cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoverRequest {
    /// The asking node.
    pub node: ClusterNode,
}

/// The leader as a node knows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaderRef {
    /// Node description from the cluster state.
    pub node: ClusterNode,
}

/// Answer of [`METHOD_DISCOVER`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoverReply {
    /// The answering node as it describes itself.
    pub node: ClusterNode,
    /// Cluster uuid of the node (hyphenated); the one of its own state, also before it joined.
    pub cluster_uuid: String,
    /// `true` when the node belongs to a cluster (its Raft group has a membership).
    pub has_cluster: bool,
    /// The leader, when the node knows one.
    pub leader: Option<LeaderRef>,
}

/// Request of [`METHOD_JOIN`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JoinRequest {
    /// The node that wants to join, with its addresses and roles.
    pub node: ClusterNode,
}

/// Answer of [`METHOD_JOIN`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JoinReply {
    /// Version of the state that contains the node.
    pub state_version: u64,
}

/// Request of [`METHOD_LEAVE`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaveRequest {
    /// The node that leaves.
    pub node_id: NodeId,
}

/// Answer of [`METHOD_PING`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PingReply {
    /// The node as it describes itself now.
    pub node: ClusterNode,
    /// Cluster uuid the node knows.
    pub cluster_uuid: String,
}

/// Request of [`METHOD_REPO_VERIFY`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoVerifyRequest {
    /// Snapshot repository name.
    pub repository: String,
    /// Verification seed written by the coordinating node (or `"read-only"`).
    pub seed: String,
    /// Optional repository definition JSON when verifying an unsaved `PUT /_snapshot/{repo}`.
    #[serde(default)]
    pub settings_json: Option<String>,
}

/// Request of [`METHOD_SHARD_HISTORY`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardHistoryRequest {
    /// Target index uuid.
    pub index_uuid: quorix_common::IndexUuid,
    /// Target index name.
    pub index_name: String,
    /// Shard unit (`0` for an unsplit index).
    pub shard: u32,
}

/// Reply of [`METHOD_SHARD_HISTORY`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardHistoryReply {
    /// `true` when the node has local shard files (outside an active recovery) or an open copy.
    pub has_data: bool,
    /// `true` when the shard unit is open in memory.
    pub is_open: bool,
    /// Local lineage id (`None` if no shard copy exists, `Some(0)` if unmarked, or `Some(id)`).
    pub history_id: Option<u64>,
}

/// Head of a [`METHOD_HTTP`] call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpCallHead {
    /// HTTP method.
    pub method: String,
    /// Path with query string.
    pub path: String,
    /// Headers of the request.
    pub headers: Vec<(String, String)>,
    /// Version of the cluster state by which the sender chose the node.
    #[serde(default)]
    pub state_version: u64,
    /// The request is a call of a background job: the receiver runs it as the node itself.
    #[serde(default)]
    pub node_identity: bool,
}

/// Head of the answer to a [`METHOD_HTTP`] call; the body follows it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpAnswerHead {
    /// HTTP status.
    pub status: u16,
    /// Response headers.
    pub headers: Vec<(String, String)>,
}

/// Encodes a message as JSON.
pub fn encode<T: Serialize>(value: &T) -> QuorixResult<Vec<u8>> {
    serde_json::to_vec(value).map_err(|err| QuorixError::Internal {
        reason: format!("failed to encode a node message: {err}"),
        caused_by: None,
    })
}

/// Decodes a message that came from the network.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, NodeCallError> {
    serde_json::from_slice(bytes).map_err(|err| {
        NodeCallError::new(
            400,
            "illegal_argument_exception",
            format!("unreadable node message: {err}"),
            false,
        )
    })
}

/// Sends `bytes` to the caller in chunks the transport accepts.
pub async fn respond_bytes(respond: &ResponseSender, bytes: &[u8]) -> Result<(), NodeCallError> {
    for chunk in bytes.chunks(CALL_CHUNK_BYTES) {
        respond.send(chunk.to_vec()).await?;
    }
    Ok(())
}

/// Encodes an HTTP answer: 4 bytes head length, the head as JSON, then the body.
pub fn encode_http_answer(head: &HttpAnswerHead, body: &[u8]) -> QuorixResult<Vec<u8>> {
    let head = encode(head)?;
    let len = u32::try_from(head.len()).map_err(|_| QuorixError::Internal {
        reason: "forwarded HTTP answer head is too large".to_owned(),
        caused_by: None,
    })?;
    let mut out = Vec::with_capacity(4 + head.len() + body.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&head);
    out.extend_from_slice(body);
    Ok(out)
}

/// Decodes the answer of a [`METHOD_HTTP`] call.
pub fn decode_http_answer(mut bytes: Vec<u8>) -> Result<(HttpAnswerHead, Vec<u8>), NodeCallError> {
    let bad = || {
        NodeCallError::new(
            500,
            "node_disconnected_exception",
            "damaged HTTP answer",
            true,
        )
    };
    let len_bytes: [u8; 4] = bytes
        .get(..4)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(bad)?;
    let len = usize::try_from(u32::from_be_bytes(len_bytes)).map_err(|_| bad())?;
    let head_end = 4usize.checked_add(len).ok_or_else(bad)?;
    let head: HttpAnswerHead = decode(bytes.get(4..head_end).ok_or_else(bad)?)?;
    let body = bytes.split_off(head_end);
    Ok((head, body))
}

/// Converts a typed failure of a call into the error a caller of the metadata store expects.
///
/// A refusal of a node that does not lead is a [`QuorixError::NotLeader`]: nothing was
/// appended, so the caller may try again with any delta.
#[must_use]
pub fn call_error(err: &NodeCallError) -> QuorixError {
    match err.error_type.as_str() {
        "cluster_manager_not_discovered_exception" => QuorixError::NotLeader {
            leader_raft_id: None,
            leader_control_addr: None,
            reason: err.reason.clone(),
        },
        _ if err.is_unreachable() => QuorixError::ServiceUnavailable {
            reason: err.reason.clone(),
        },
        _ => err.to_quorix(),
    }
}

/// Shorthand for the shared transport handle type used across the cluster modules.
pub type SharedNetwork = Arc<dyn quorix_transport::QuorixNetwork>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_answers_round_trip_and_damaged_ones_are_refused() {
        let head = HttpAnswerHead {
            status: 201,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
        };
        let bytes = encode_http_answer(&head, b"{}").expect("encode");
        let (decoded, body) = decode_http_answer(bytes.clone()).expect("decode");
        assert_eq!(decoded.status, 201);
        assert_eq!(body, b"{}");
        assert!(decode_http_answer(bytes[..3].to_vec()).is_err());
        assert!(decode_http_answer(vec![0, 0, 0, 200, 1]).is_err());
    }

    #[test]
    fn not_leader_refusals_become_typed_errors() {
        let refusal = NodeCallError::new(
            503,
            "cluster_manager_not_discovered_exception",
            "no leader",
            false,
        );
        assert!(matches!(
            call_error(&refusal),
            QuorixError::NotLeader { .. }
        ));
        let gone = NodeCallError::unreachable("down");
        assert!(matches!(
            call_error(&gone),
            QuorixError::ServiceUnavailable { .. }
        ));
    }
}
