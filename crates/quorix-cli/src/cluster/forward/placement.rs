//! Choosing nodes from the cluster state.

use std::collections::BTreeSet;

use quorix_common::{ClusterState, NodeId};
use quorix_index::{TargetOptions, resolve_targets};

/// Where the copies of one index are.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexCopies {
    /// Name of the index.
    pub name: String,
    /// Node of the primary.
    pub primary: Option<NodeId>,
    /// Nodes with every acknowledged operation.
    pub in_sync: Vec<NodeId>,
    /// Nodes that fetch a copy.
    pub recovering: Vec<NodeId>,
}

impl IndexCopies {
    /// An index that no node was assigned to yet (state of an index made before copies were
    /// placed): every node may serve it.
    #[must_use]
    pub fn is_unplaced(&self) -> bool {
        self.primary.is_none() && self.in_sync.is_empty() && self.recovering.is_empty()
    }
}

/// Copies of the indices that `expr` names; unknown names resolve to nothing.
#[must_use]
pub fn copies_of(state: &ClusterState, expr: Option<&str>) -> Vec<IndexCopies> {
    let opts = TargetOptions {
        ignore_unavailable: true,
        allow_no_indices: true,
    };
    let Ok(resolved) = resolve_targets(state, expr, opts) else {
        return Vec::new();
    };
    resolved
        .indices
        .iter()
        .filter_map(|name| state.index_by_name(name))
        .map(|meta| IndexCopies {
            name: meta.name.clone(),
            primary: meta.allocation.primary.clone(),
            in_sync: meta.allocation.in_sync.clone(),
            recovering: meta.allocation.recovering.clone(),
        })
        .collect()
}

/// `true` when `expr` reaches an index through a filtered alias.
#[must_use]
pub fn has_alias_filter(state: &ClusterState, expr: Option<&str>) -> bool {
    let opts = TargetOptions {
        ignore_unavailable: true,
        allow_no_indices: true,
    };
    resolve_targets(state, expr, opts).is_ok_and(|r| r.has_any_filter())
}

/// `true` when `node` is in sync for every index.
fn serves_all(node: &NodeId, indices: &[IndexCopies]) -> bool {
    indices
        .iter()
        .all(|index| index.is_unplaced() || index.in_sync.contains(node))
}

/// Node that answers a read of `indices`: `me` if it holds an in-sync copy of all of them, else
/// the first present node in `order` (starting at `rotate`) that does. `None` when no node
/// holds all of them.
#[must_use]
pub fn read_node(
    me: &NodeId,
    indices: &[IndexCopies],
    order: &[NodeId],
    rotate: usize,
    usable: impl Fn(&NodeId) -> bool,
    excluded: &[NodeId],
) -> Option<NodeId> {
    if !excluded.contains(me) && serves_all(me, indices) {
        return Some(me.clone());
    }
    let n = order.len();
    (0..n)
        .map(|offset| &order[(rotate + offset) % n])
        .find(|node| !excluded.contains(node) && usable(node) && serves_all(node, indices))
        .cloned()
}

/// Present nodes that hold any copy of any of `indices`.
#[must_use]
pub fn copy_holders(
    indices: &[IndexCopies],
    all_nodes: &[NodeId],
    usable: impl Fn(&NodeId) -> bool,
) -> BTreeSet<NodeId> {
    let mut out = BTreeSet::new();
    for index in indices {
        if index.is_unplaced() {
            out.extend(all_nodes.iter().filter(|n| usable(n)).cloned());
            continue;
        }
        for node in index.in_sync.iter().chain(&index.recovering) {
            if usable(node) {
                out.insert(node.clone());
            }
        }
        if let Some(primary) = &index.primary
            && usable(primary)
        {
            out.insert(primary.clone());
        }
    }
    out
}

/// Where a write to a name goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteTarget {
    /// Concrete index and the node of its primary.
    Primary {
        /// Concrete index.
        index: String,
        /// Node of the primary.
        node: NodeId,
    },
    /// The index exists but has no primary now.
    Unassigned {
        /// Concrete index.
        index: String,
    },
    /// Nothing of this name exists.
    Missing,
    /// An alias with several indices and no write index.
    Ambiguous,
}

/// Concrete index that a write to `name` reaches: the index itself, the write index of an
/// alias, or the newest backing index of a data stream.
#[must_use]
pub fn write_index(state: &ClusterState, name: &str) -> Option<Result<String, ()>> {
    if state.index_by_name(name).is_some() {
        return Some(Ok(name.to_owned()));
    }
    if let Some(stream) = state.data_stream(name) {
        return Some(stream.backing_indices.last().cloned().ok_or(()));
    }
    if let Some(bindings) = state.alias(name) {
        if let Some(index) = state.write_index_for_alias(name) {
            return Some(Ok(index.to_owned()));
        }
        if bindings.len() == 1 {
            return Some(bindings.keys().next().cloned().ok_or(()));
        }
        return Some(Err(()));
    }
    None
}

/// Resolves the node a write to `name` goes to.
#[must_use]
pub fn write_target(
    state: &ClusterState,
    name: &str,
    usable: impl Fn(&NodeId) -> bool,
) -> WriteTarget {
    let index = match write_index(state, name) {
        None => return WriteTarget::Missing,
        Some(Err(())) => return WriteTarget::Ambiguous,
        Some(Ok(index)) => index,
    };
    let Some(meta) = state.index_by_name(&index) else {
        return WriteTarget::Missing;
    };
    match &meta.allocation.primary {
        Some(node) if usable(node) => WriteTarget::Primary {
            index,
            node: node.clone(),
        },
        _ => WriteTarget::Unassigned { index },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    fn copies(name: &str, primary: &str, in_sync: &[&str]) -> IndexCopies {
        IndexCopies {
            name: name.to_owned(),
            primary: Some(n(primary)),
            in_sync: in_sync.iter().map(|s| n(s)).collect(),
            recovering: Vec::new(),
        }
    }

    #[test]
    fn a_read_stays_here_when_this_node_is_in_sync_for_all() {
        let indices = [
            copies("a", "n1", &["n1", "n2"]),
            copies("b", "n2", &["n2", "n1"]),
        ];
        let order = [n("n1"), n("n2"), n("n3")];
        assert_eq!(
            read_node(&n("n1"), &indices, &order, 0, |_| true, &[]),
            Some(n("n1"))
        );
    }

    #[test]
    fn a_read_moves_to_a_node_that_has_all_copies() {
        let indices = [
            copies("a", "n2", &["n2", "n3"]),
            copies("b", "n3", &["n3", "n2"]),
        ];
        let order = [n("n1"), n("n2"), n("n3")];
        assert_eq!(
            read_node(&n("n1"), &indices, &order, 0, |_| true, &[]),
            Some(n("n2"))
        );
        // The rotation spreads the load, the exclusion skips a node that just failed.
        assert_eq!(
            read_node(&n("n1"), &indices, &order, 2, |_| true, &[]),
            Some(n("n3"))
        );
        assert_eq!(
            read_node(&n("n1"), &indices, &order, 0, |_| true, &[n("n2")]),
            Some(n("n3"))
        );
        assert_eq!(
            read_node(&n("n1"), &indices, &order, 0, |x| *x != n("n2"), &[]),
            Some(n("n3"))
        );
    }

    #[test]
    fn no_node_with_all_copies_gives_none() {
        let indices = [copies("a", "n2", &["n2"]), copies("b", "n3", &["n3"])];
        let order = [n("n1"), n("n2"), n("n3")];
        assert_eq!(
            read_node(&n("n1"), &indices, &order, 0, |_| true, &[]),
            None
        );
    }

    #[test]
    fn unplaced_indices_are_served_everywhere() {
        let indices = [IndexCopies {
            name: "old".to_owned(),
            ..IndexCopies::default()
        }];
        assert_eq!(
            read_node(&n("n1"), &indices, &[], 0, |_| true, &[]),
            Some(n("n1"))
        );
    }

    #[test]
    fn copy_holders_are_the_present_nodes_with_a_copy() {
        let mut idx = copies("a", "n1", &["n1"]);
        idx.recovering = vec![n("n2"), n("n3")];
        let holders = copy_holders(&[idx], &[n("n1"), n("n2"), n("n3")], |x| *x != n("n3"));
        assert_eq!(holders, [n("n1"), n("n2")].into_iter().collect());
    }
}
