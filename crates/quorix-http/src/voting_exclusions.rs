//! Voting configuration exclusions: kept in the cluster state, so every node answers the same
//! and a change of the cluster manager does not lose them.

use quorix_common::{ClusterNode, ClusterState, QuorixError, QuorixResult};
use serde_json::{Value, json};

use crate::durable_state::KIND_VOTING_EXCLUSIONS;

/// Id of the one document in [`KIND_VOTING_EXCLUSIONS`].
pub(crate) const DOCUMENT_ID: &str = "all";
/// What a request leaves out when the node is not (or no longer) in the cluster.
const MISSING: &str = "_absent_";
/// `cluster.max_voting_config_exclusions` unless the cluster sets another value.
const DEFAULT_MAXIMUM: usize = 10;

/// An excluded node: id and name, one of them [`MISSING`] when the request knew only the other
/// and no node of the cluster matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Exclusion {
    pub node_id: String,
    pub node_name: String,
}

impl Exclusion {
    pub(crate) fn to_json(&self) -> Value {
        json!({"node_id": self.node_id, "node_name": self.node_name})
    }
}

/// The exclusions of `state`.
pub(crate) fn of_state(state: &ClusterState) -> Vec<Exclusion> {
    let Some(raw) = state.custom_value(KIND_VOTING_EXCLUSIONS, DOCUMENT_ID) else {
        return Vec::new();
    };
    let Ok(Value::Array(list)) = serde_json::from_str::<Value>(raw) else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|entry| {
            Some(Exclusion {
                node_id: entry.get("node_id")?.as_str()?.to_owned(),
                node_name: entry.get("node_name")?.as_str()?.to_owned(),
            })
        })
        .collect()
}

/// The stored document for `list`.
pub(crate) fn to_document(list: &[Exclusion]) -> String {
    Value::Array(list.iter().map(Exclusion::to_json).collect()).to_string()
}

fn is_manager(node: &ClusterNode) -> bool {
    node.roles.iter().any(|r| r == "cluster_manager")
}

/// The exclusions that a request adds: the nodes it names, minus those already excluded.
/// Exactly one of `ids` and `names` is non-empty.
pub(crate) fn resolve(
    state: &ClusterState,
    ids: &[String],
    names: &[String],
) -> QuorixResult<Vec<Exclusion>> {
    if ids.is_empty() == names.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "Please set node identifiers correctly. One and only one of [node_name], [node_names] and [node_ids] has to be set".to_owned(),
        });
    }
    let existing = of_state(state);
    let mut added: Vec<Exclusion> = Vec::new();
    let mut add = |entry: Exclusion| {
        if !existing.contains(&entry) && !added.contains(&entry) {
            added.push(entry);
        }
    };
    for id in ids {
        match state.nodes.values().find(|n| n.id.as_str() == id) {
            Some(node) if is_manager(node) => add(Exclusion {
                node_id: node.id.as_str().to_owned(),
                node_name: node.name.clone(),
            }),
            Some(_) => {}
            None => add(Exclusion {
                node_id: id.clone(),
                node_name: MISSING.to_owned(),
            }),
        }
    }
    for name in names {
        match state.nodes.values().find(|n| &n.name == name) {
            Some(node) if is_manager(node) => add(Exclusion {
                node_id: node.id.as_str().to_owned(),
                node_name: node.name.clone(),
            }),
            Some(_) => {}
            None => add(Exclusion {
                node_id: MISSING.to_owned(),
                node_name: name.clone(),
            }),
        }
    }
    let maximum = DEFAULT_MAXIMUM;
    if existing.len() + added.len() > maximum {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "add voting config exclusions request for [] would add [{}] exclusions to the existing [{}] which would exceed the maximum of [{maximum}] set by [cluster.max_voting_config_exclusions]",
                added.len(),
                existing.len()
            ),
        });
    }
    Ok(added)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_document_reads_back_as_written() {
        let list = vec![
            Exclusion {
                node_id: "n1".to_owned(),
                node_name: "a".to_owned(),
            },
            Exclusion {
                node_id: MISSING.to_owned(),
                node_name: "ghost".to_owned(),
            },
        ];
        let document = to_document(&list);
        let value: Value = serde_json::from_str(&document).expect("json");
        assert_eq!(value[1]["node_name"], "ghost");
        assert_eq!(value.as_array().map(Vec::len), Some(2));
    }

    #[test]
    fn one_kind_of_identifier_is_required() {
        let state = ClusterState::empty(quorix_common::IndexUuid::from_bytes([1; 16]), "test");
        assert!(resolve(&state, &[], &[]).is_err());
        assert!(resolve(&state, &["x".to_owned()], &["y".to_owned()]).is_err());
        let added = resolve(&state, &[], &["y".to_owned()]).expect("resolved");
        assert_eq!(added[0].node_id, MISSING);
    }
}
