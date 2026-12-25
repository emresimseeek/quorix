//! Choosing nodes from the cluster state.

use std::collections::{BTreeMap, BTreeSet};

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

/// Plan for a broadcast shard maintenance action (`_refresh`, `_flush`, `_forcemerge`,
/// `_cache/clear`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BroadcastPlan {
    /// Present nodes that hold a started (or relocating) copy to execute.
    pub holders: BTreeSet<NodeId>,
    /// Started `(index, shard)` copies assigned to each node in `holders`, used to record
    /// shard failures if a node call fails without a `_shards` payload.
    pub expected_by_node: BTreeMap<NodeId, Vec<(String, u32)>>,
    /// Total configured copies across all resolved target indices (including unassigned and
    /// recovering copies).
    pub configured_total: u64,
}

/// Builds a [`BroadcastPlan`] from `state` for `expr`, skipping recovering and unassigned copies
/// and matching OpenSearch's broadcast actions (`primary_only` selects only started primaries).
#[must_use]
pub fn broadcast_plan_for_state(
    state: &ClusterState,
    expr: Option<&str>,
    all_nodes: &[NodeId],
    primary_only: bool,
    usable: impl Fn(&NodeId) -> bool,
) -> BroadcastPlan {
    let opts = TargetOptions {
        ignore_unavailable: true,
        allow_no_indices: true,
    };
    let Ok(resolved) = resolve_targets(state, expr, opts) else {
        return BroadcastPlan::default();
    };
    let mut plan = BroadcastPlan::default();
    for name in &resolved.indices {
        let Some(meta) = state.index_by_name(name) else {
            continue;
        };
        let shards = meta.settings.number_of_shards;
        let copies_per_shard = if primary_only {
            1
        } else {
            1 + u64::from(meta.settings.number_of_replicas)
        };
        plan.configured_total = plan
            .configured_total
            .saturating_add(u64::from(shards) * copies_per_shard);
        let alloc = &meta.allocation;
        if alloc.primary.is_none() && alloc.in_sync.is_empty() && alloc.recovering.is_empty() {
            plan.holders
                .extend(all_nodes.iter().filter(|n| usable(n)).cloned());
            continue;
        }
        // Without an active primary, `in_sync` only names copies on absent nodes.
        let Some(primary) = &alloc.primary else {
            continue;
        };
        let is_successor = |node: &NodeId| alloc.moves.iter().any(|m| m.to == *node);
        let mut record = |node: &NodeId| {
            if is_successor(node) || !usable(node) {
                return;
            }
            plan.holders.insert(node.clone());
            let entry = plan.expected_by_node.entry(node.clone()).or_default();
            for shard in 0..shards {
                if !entry.iter().any(|(i, s)| i == name && *s == shard) {
                    entry.push((name.clone(), shard));
                }
            }
        };
        record(primary);
        if !primary_only {
            for node in &alloc.in_sync {
                if node != primary {
                    record(node);
                }
            }
        }
    }
    plan
}

/// Present nodes that hold a started (or relocating) copy of any of the indices that `expr`
/// resolves to. Recovering and unassigned copies are not asked.
#[must_use]
pub fn started_copy_holders_for_state(
    state: &ClusterState,
    expr: Option<&str>,
    all_nodes: &[NodeId],
    usable: impl Fn(&NodeId) -> bool,
) -> BTreeSet<NodeId> {
    broadcast_plan_for_state(state, expr, all_nodes, false, usable).holders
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

    #[test]
    fn broadcast_plan_skips_recovering_counts_unassigned_and_handles_multi_shard() {
        use quorix_common::{
            ClusterStateDelta, CopyMove, IndexAllocation, IndexMapping, IndexSettings, IndexUuid,
        };
        use std::sync::Arc;

        let whole_uuid = IndexUuid::from_bytes([20; 16]);
        let multi_uuid = IndexUuid::from_bytes([21; 16]);
        let unassigned_uuid = IndexUuid::from_bytes([22; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        for (name, uuid, shards, replicas) in [
            ("whole", whole_uuid, 1, 2),
            ("multi", multi_uuid, 2, 1),
            ("unassigned", unassigned_uuid, 1, 1),
        ] {
            state = state
                .apply_delta_pure(ClusterStateDelta::CreateIndex {
                    name: name.to_owned(),
                    uuid,
                    settings: IndexSettings::new(shards, replicas),
                    mapping: IndexMapping::default(),
                    shards: Vec::new(),
                })
                .unwrap()
                .next_state;
        }
        let all = vec![n("n1"), n("n2"), n("n3")];

        // Whole: primary n1 (started), replica n2 (recovering), slot 3 unassigned -> 3 configured.
        let mut whole_meta = (**state.index_by_uuid(&whole_uuid).unwrap()).clone();
        whole_meta.allocation = IndexAllocation {
            primary_term: 1,
            primary: Some(n("n1")),
            in_sync: vec![n("n1")],
            recovering: vec![n("n2")],
            ..IndexAllocation::default()
        };
        Arc::make_mut(&mut state.indices).insert(whole_uuid, Arc::new(whole_meta));

        // Multi: 2 shards, primary n1 (relocating to n3) + replica n2 (started); n3 is successor.
        let mut multi_meta = (**state.index_by_uuid(&multi_uuid).unwrap()).clone();
        multi_meta.allocation = IndexAllocation {
            primary_term: 1,
            primary: Some(n("n1")),
            in_sync: vec![n("n1"), n("n2"), n("n3")],
            recovering: Vec::new(),
            moves: vec![CopyMove {
                from: n("n1"),
                to: n("n3"),
            }],
            ..IndexAllocation::default()
        };
        Arc::make_mut(&mut state.indices).insert(multi_uuid, Arc::new(multi_meta));

        // Unassigned: primary absent (down node still listed in in_sync).
        let mut un_meta = (**state.index_by_uuid(&unassigned_uuid).unwrap()).clone();
        un_meta.allocation = IndexAllocation {
            primary_term: 1,
            primary: None,
            in_sync: vec![n("n3")],
            recovering: Vec::new(),
            ..IndexAllocation::default()
        };
        Arc::make_mut(&mut state.indices).insert(unassigned_uuid, Arc::new(un_meta));

        let whole_plan = broadcast_plan_for_state(&state, Some("whole"), &all, false, |_| true);
        assert_eq!(whole_plan.holders, [n("n1")].into_iter().collect());
        assert_eq!(whole_plan.configured_total, 3);
        assert_eq!(
            whole_plan.expected_by_node.get(&n("n1")),
            Some(&vec![("whole".to_owned(), 0)])
        );
        assert!(!whole_plan.expected_by_node.contains_key(&n("n2")));

        let multi_plan = broadcast_plan_for_state(&state, Some("multi"), &all, false, |_| true);
        assert_eq!(multi_plan.holders, [n("n1"), n("n2")].into_iter().collect());
        assert_eq!(multi_plan.configured_total, 4);
        assert_eq!(
            multi_plan.expected_by_node.get(&n("n1")),
            Some(&vec![("multi".to_owned(), 0), ("multi".to_owned(), 1)])
        );
        assert_eq!(
            multi_plan.expected_by_node.get(&n("n2")),
            Some(&vec![("multi".to_owned(), 0), ("multi".to_owned(), 1)])
        );
        assert!(!multi_plan.expected_by_node.contains_key(&n("n3")));

        let primary_only = broadcast_plan_for_state(&state, Some("multi"), &all, true, |_| true);
        assert_eq!(primary_only.holders, [n("n1")].into_iter().collect());
        assert_eq!(primary_only.configured_total, 2);

        let unassigned_plan =
            broadcast_plan_for_state(&state, Some("unassigned"), &all, false, |_| true);
        assert!(unassigned_plan.holders.is_empty());
        assert_eq!(unassigned_plan.configured_total, 2);
        assert!(
            started_copy_holders_for_state(&state, Some("unassigned"), &all, |_| true).is_empty()
        );
    }

    #[test]
    fn broadcast_plan_unplaced_index_falls_back_to_usable_nodes() {
        use quorix_common::{ClusterStateDelta, IndexMapping, IndexSettings, IndexUuid};

        let uuid = IndexUuid::from_bytes([30; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                name: "legacy".to_owned(),
                uuid,
                settings: IndexSettings::new(1, 1),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
            })
            .unwrap()
            .next_state;
        let all = vec![n("n1"), n("n2"), n("n3")];
        let plan =
            broadcast_plan_for_state(&state, Some("legacy"), &all, false, |id| *id != n("n3"));
        assert_eq!(plan.holders, [n("n1"), n("n2")].into_iter().collect());
        assert_eq!(plan.configured_total, 2);
        assert!(plan.expected_by_node.is_empty());
    }
}
