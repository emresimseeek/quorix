//! Task lists and cancellations that cover every node: each node answers for its own tasks and
//! the answers are put together.

use std::sync::Arc;

use quorix_common::NodeId;
use quorix_http::cluster_service::NodeHttpResponse;
use quorix_http::{FullBytesBody, HttpRequestContext, Response};
use serde_json::{Map, Value, json};
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::http_parts::node_request;
use super::{ForwardingHandler, READ_WAIT, call_node_http, is_present};

/// A node that did not answer, as an entry of `node_failures`.
fn failure_entry(node: &NodeId, reason: &str) -> Value {
    json!({
        "type": "failed_node_exception",
        "reason": format!("Failed node [{node}]"),
        "node_id": node.as_str(),
        "caused_by": {"type": "node_not_connected_exception", "reason": reason}
    })
}

/// Puts the answers of the nodes together: nodes and tasks of all answers, their failures, and
/// one entry for each node that did not answer. Answers that are not objects are skipped.
pub(super) fn merge_answers(answers: &[Value], unreachable: &[(NodeId, String)]) -> Value {
    let mut out = Map::new();
    for answer in answers {
        let Some(object) = answer.as_object() else {
            continue;
        };
        for (key, value) in object {
            match (out.get_mut(key), value) {
                (None, _) => {
                    out.insert(key.clone(), value.clone());
                }
                (Some(Value::Object(have)), Value::Object(more)) => {
                    for (name, entry) in more {
                        have.entry(name.clone()).or_insert_with(|| entry.clone());
                    }
                }
                (Some(Value::Array(have)), Value::Array(more)) => have.extend(more.iter().cloned()),
                _ => {}
            }
        }
    }
    if !unreachable.is_empty() {
        let entry = out
            .entry("node_failures".to_owned())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Value::Array(list) = entry {
            list.extend(unreachable.iter().map(|(n, r)| failure_entry(n, r)));
        }
    }
    Value::Object(out)
}

impl ForwardingHandler {
    /// `GET /_tasks` and `POST /_tasks/_cancel`: every node that is present is asked in parallel
    /// and the answers are merged.
    pub(super) async fn tasks_all(&self, ctx: HttpRequestContext) -> Response<FullBytesBody> {
        let others: Vec<NodeId> = {
            let state = self.core.state();
            state
                .nodes
                .keys()
                .filter(|n| *n != self.me() && is_present(&state, n))
                .cloned()
                .collect()
        };
        if others.is_empty() {
            return self.inner.handle(ctx).await;
        }
        let request = node_request(&ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut calls = JoinSet::new();
        for node in others {
            let core = Arc::clone(&self.core);
            let request = request.clone();
            calls.spawn(async move {
                let result = call_node_http(&core, &node, request).await;
                (node, result)
            });
        }
        let local = self.inner.handle(ctx).await;
        let mut answers: Vec<Value> = Vec::new();
        let mut unreachable: Vec<(NodeId, String)> = Vec::new();
        let (parts, body) = local.into_parts();
        let local_ok = parts.status.is_success();
        let local_bytes = body.into_bytes();
        if let Ok(value) = serde_json::from_slice::<Value>(&local_bytes) {
            answers.push(value);
        }
        while let Some(joined) = calls.join_next().await {
            let Ok((node, result)) = joined else {
                continue;
            };
            match result {
                Ok(NodeHttpResponse { status, body, .. }) if (200..300).contains(&status) => {
                    match serde_json::from_slice::<Value>(&body) {
                        Ok(value) => answers.push(value),
                        Err(_) => unreachable.push((node, "the answer could not be read".into())),
                    }
                }
                Ok(NodeHttpResponse { status, .. }) => {
                    unreachable.push((node, format!("the node answered with status {status}")));
                }
                Err(err) => unreachable.push((node, err.reason.clone())),
            }
        }
        // An answer of this node that is an error (a bad parameter) is the answer.
        if !local_ok {
            return Response::from_parts(parts, FullBytesBody::new(local_bytes));
        }
        unreachable.sort();
        let merged = merge_answers(&answers, &unreachable);
        let mut parts = parts;
        parts.headers.remove("content-length");
        Response::from_parts(
            parts,
            FullBytesBody::new(serde_json::to_vec(&merged).unwrap_or_default()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    #[test]
    fn nodes_of_all_answers_are_listed_and_a_silent_node_is_a_failure() {
        let a = json!({"nodes": {"n1": {"tasks": {"n1:1": {}}}}});
        let b = json!({"nodes": {"n2": {"tasks": {"n2:7": {}}}}});
        let merged = merge_answers(&[a, b], &[(node("n3"), "gone".to_owned())]);
        assert!(merged["nodes"]["n1"].is_object());
        assert!(merged["nodes"]["n2"].is_object());
        assert_eq!(merged["node_failures"][0]["node_id"], "n3");
    }

    #[test]
    fn flat_lists_are_joined() {
        let a = json!({"tasks": [{"id": 1}]});
        let b = json!({"tasks": [{"id": 2}]});
        let merged = merge_answers(&[a, b], &[]);
        assert_eq!(merged["tasks"].as_array().map(Vec::len), Some(2));
        assert!(merged.get("node_failures").is_none());
    }
}
