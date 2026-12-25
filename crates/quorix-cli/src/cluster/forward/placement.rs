//! Choosing nodes from the cluster state.

use std::collections::BTreeSet;

use quorix_common::{
    ClusterState, IndexMetadata, IndexUuid, NodeId, QuorixError, QuorixResult, SecurityContext,
};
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

/// Whether `name` is an existing index, alias, or data stream in `state`.
#[must_use]
pub fn target_exists(state: &ClusterState, name: &str) -> bool {
    state.index_by_name(name).is_some()
        || state.alias(name).is_some()
        || state.data_stream(name).is_some()
}

/// Names under which roles may refer to `index`: its own name, aliases, and data stream.
#[must_use]
pub fn access_names(state: &ClusterState, index: &str) -> Vec<String> {
    let mut names = vec![index.to_owned()];
    names.extend(
        state
            .aliases
            .iter()
            .filter(|(_, bindings)| bindings.contains_key(index))
            .map(|(alias, _)| alias.clone()),
    );
    names.extend(
        state
            .data_streams
            .iter()
            .filter(|(_, stream)| stream.backing_indices.iter().any(|b| b == index))
            .map(|(name, _)| name.clone()),
    );
    names[1..].sort_unstable();
    names
}

fn expression_access_targets(state: &ClusterState, expression: &str) -> Vec<Vec<String>> {
    let mut local_parts: Vec<&str> = Vec::new();
    let mut targets: Vec<Vec<String>> = Vec::new();
    for part in expression
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        let bare = part.strip_prefix('-').unwrap_or(part);
        if !bare.starts_with('<') && bare.contains(':') {
            if !part.starts_with('-') {
                targets.push(vec![part.to_owned()]);
            }
        } else {
            local_parts.push(part);
        }
    }
    if !local_parts.is_empty() {
        let local = local_parts.join(",");
        let opts = TargetOptions {
            ignore_unavailable: true,
            allow_no_indices: true,
        };
        if let Ok(resolved) = resolve_targets(state, Some(&local), opts) {
            targets.extend(
                resolved
                    .indices
                    .iter()
                    .map(|index| access_names(state, index)),
            );
        }
        for part in local_parts {
            if !part.contains('*')
                && !part.starts_with('-')
                && !matches!(part, "_all" | "_none")
                && !target_exists(state, part)
            {
                targets.push(vec![part.to_owned()]);
            }
        }
    }
    targets
}

/// Checks write permissions for one document or bulk item, matching `access::check_bulk_item`.
pub fn check_bulk_item_rights(
    state: &ClusterState,
    sec: &SecurityContext,
    index: &str,
    op: &str,
) -> QuorixResult<()> {
    if sec.access.is_none() {
        return Ok(());
    }
    let action = match op {
        "index" | "create" => "indices:data/write/index",
        "delete" => "indices:data/write/delete",
        "update" => "indices:data/write/update",
        _ => return Ok(()),
    };
    let targets = expression_access_targets(state, index);
    for names in &targets {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        sec.check_index("indices:data/write/bulk[s]", &refs)?;
        sec.check_index(action, &refs)?;
    }
    if !target_exists(state, index) {
        sec.check_index("indices:admin/create", &[index])?;
    }
    if op == "update" {
        for names in &targets {
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            if !sec.for_index(&refs).hides_nothing() {
                return Err(QuorixError::Forbidden {
                    reason: "Update is not supported when FLS or DLS or Fieldmasking is activated"
                        .to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Checks shard-level read permission for one `_mget` item before routing checks leak errors.
pub fn check_mget_item_rights(
    state: &ClusterState,
    sec: &SecurityContext,
    index: &str,
) -> QuorixResult<()> {
    if sec.access.is_none() {
        return Ok(());
    }
    for names in &expression_access_targets(state, index) {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        sec.check_index("indices:data/read/mget[shard]", &refs)?;
    }
    Ok(())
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

/// Concrete index that a write to `name` reaches, without allocating.
#[must_use]
pub fn write_index_ref<'a>(state: &'a ClusterState, name: &'a str) -> Option<Result<&'a str, ()>> {
    if state.index_by_name(name).is_some() {
        return Some(Ok(name));
    }
    if let Some(stream) = state.data_stream(name) {
        return Some(stream.backing_indices.last().map(String::as_str).ok_or(()));
    }
    if let Some(bindings) = state.alias(name) {
        if let Some(index) = state.write_index_for_alias(name) {
            return Some(Ok(index));
        }
        if bindings.len() == 1 {
            return Some(bindings.keys().next().map(String::as_str).ok_or(()));
        }
        return Some(Err(()));
    }
    None
}

/// `true` when `name` resolves to a split index, without allocating.
#[must_use]
pub fn is_split_target(state: &ClusterState, name: &str) -> bool {
    write_index_ref(state, name)
        .and_then(Result::ok)
        .and_then(|concrete| state.index_by_name(concrete))
        .is_some_and(|meta| meta.is_split())
}

/// Concrete index that a write to `name` reaches: the index itself, the write index of an
/// alias, or the newest backing index of a data stream.
#[must_use]
pub fn write_index(state: &ClusterState, name: &str) -> Option<Result<String, ()>> {
    write_index_ref(state, name).map(|res| res.map(str::to_owned))
}

/// Copies of one physical allocation unit of `meta`.
#[must_use]
pub fn unit_copies_of(meta: &IndexMetadata, unit: u32) -> IndexCopies {
    match meta.unit_allocation(unit) {
        Some(alloc) => IndexCopies {
            name: meta.name.clone(),
            primary: alloc.primary.clone(),
            in_sync: alloc.in_sync.clone(),
            recovering: alloc.recovering.clone(),
        },
        None => IndexCopies {
            name: meta.name.clone(),
            ..IndexCopies::default()
        },
    }
}

/// Expands split indices in `copies` into one [`IndexCopies`] entry per allocation unit so
/// [`read_node`] requires a single node to hold an in-sync copy of every unit.
#[must_use]
pub fn copies_for_all_units(state: &ClusterState, copies: &[IndexCopies]) -> Vec<IndexCopies> {
    let mut out = Vec::with_capacity(copies.len());
    for entry in copies {
        if let Some(meta) = state.index_by_name(&entry.name)
            && meta.is_split()
        {
            for (unit, _) in meta.unit_allocations() {
                out.push(unit_copies_of(meta, unit));
            }
        } else {
            out.push(entry.clone());
        }
    }
    out
}

/// Node that answers a read of one specific unit of `meta`: `me` if in sync for that unit, else
/// the first present node in `order` (starting at `rotate`) that holds an in-sync copy of it.
#[must_use]
pub fn read_node_for_unit(
    me: &NodeId,
    state: &ClusterState,
    meta: &IndexMetadata,
    unit: u32,
    rotate: usize,
    usable: impl Fn(&NodeId) -> bool,
    excluded: &[NodeId],
) -> Option<NodeId> {
    let copies = unit_copies_of(meta, unit);
    read_node(
        me,
        std::slice::from_ref(&copies),
        &state.data_order,
        rotate,
        usable,
        excluded,
    )
}

/// Present nodes that hold any copy of any unit of the indices that `expr` resolves to.
#[must_use]
pub fn copy_holders_for_state(
    state: &ClusterState,
    expr: Option<&str>,
    all_nodes: &[NodeId],
    usable: impl Fn(&NodeId) -> bool,
) -> BTreeSet<NodeId> {
    let opts = TargetOptions {
        ignore_unavailable: true,
        allow_no_indices: true,
    };
    let Ok(resolved) = resolve_targets(state, expr, opts) else {
        return BTreeSet::new();
    };
    let mut out = BTreeSet::new();
    for name in &resolved.indices {
        let Some(meta) = state.index_by_name(name) else {
            continue;
        };
        for (_, alloc) in meta.unit_allocations() {
            if alloc.primary.is_none() && alloc.in_sync.is_empty() && alloc.recovering.is_empty() {
                out.extend(all_nodes.iter().filter(|n| usable(n)).cloned());
                continue;
            }
            for node in alloc.in_sync.iter().chain(&alloc.recovering) {
                if usable(node) {
                    out.insert(node.clone());
                }
            }
            if let Some(primary) = &alloc.primary
                && usable(primary)
            {
                out.insert(primary.clone());
            }
        }
    }
    out
}

/// Where a write to a specific unit goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnitWriteTarget {
    /// Concrete index, uuid, physical unit, and the node of that unit's primary.
    Primary {
        /// Concrete index.
        index: String,
        /// Index uuid.
        uuid: IndexUuid,
        /// Physical allocation unit.
        unit: u32,
        /// Node of the primary of `unit`.
        node: NodeId,
    },
    /// The index exists, but `unit` has no active primary now.
    Unassigned {
        /// Concrete index.
        index: String,
        /// Physical allocation unit.
        unit: u32,
    },
    /// Nothing of this name exists.
    Missing,
    /// An alias with several indices and no write index.
    Ambiguous,
}

/// Resolves the node a write to `unit` of `name` goes to.
#[must_use]
pub fn write_target_unit(
    state: &ClusterState,
    name: &str,
    unit: u32,
    usable: impl Fn(&NodeId) -> bool,
) -> UnitWriteTarget {
    let index = match write_index(state, name) {
        None => return UnitWriteTarget::Missing,
        Some(Err(())) => return UnitWriteTarget::Ambiguous,
        Some(Ok(index)) => index,
    };
    let Some(meta) = state.index_by_name(&index) else {
        return UnitWriteTarget::Missing;
    };
    match meta
        .unit_allocation(unit)
        .and_then(|alloc| alloc.primary.as_ref())
    {
        Some(node) if usable(node) => UnitWriteTarget::Primary {
            index,
            uuid: meta.uuid,
            unit,
            node: node.clone(),
        },
        _ => UnitWriteTarget::Unassigned { index, unit },
    }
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
    fn split_index_routes_writes_reads_and_fanout_per_unit() {
        use quorix_common::{ClusterStateDelta, IndexAllocation, IndexMapping, IndexSettings};
        use std::sync::Arc;

        let uuid = IndexUuid::from_bytes([7; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                name: "events".to_owned(),
                uuid,
                settings: IndexSettings::new(2, 0),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
            })
            .unwrap()
            .next_state;
        state.data_order = vec![n("n1"), n("n2"), n("n3")];
        let mut meta = (*state.index_by_uuid(&uuid).unwrap()).clone();
        meta.allocation = IndexAllocation {
            primary_term: 1,
            primary: Some(n("n1")),
            in_sync: vec![n("n1")],
            recovering: Vec::new(),
            ..IndexAllocation::default()
        };
        meta.shard_allocations = vec![IndexAllocation {
            primary_term: 1,
            primary: Some(n("n2")),
            in_sync: vec![n("n2")],
            recovering: Vec::new(),
            ..IndexAllocation::default()
        }];
        Arc::make_mut(&mut state.indices).insert(uuid, Arc::new(meta.clone()));

        assert_eq!(
            write_target_unit(&state, "events", 0, |_| true),
            UnitWriteTarget::Primary {
                index: "events".to_owned(),
                uuid,
                unit: 0,
                node: n("n1"),
            }
        );
        assert_eq!(
            write_target_unit(&state, "events", 1, |_| true),
            UnitWriteTarget::Primary {
                index: "events".to_owned(),
                uuid,
                unit: 1,
                node: n("n2"),
            }
        );
        assert_eq!(
            read_node_for_unit(&n("n1"), &state, &meta, 1, 0, |_| true, &[]),
            Some(n("n2"))
        );
        assert_eq!(
            copy_holders_for_state(&state, Some("events"), &[n("n1"), n("n2"), n("n3")], |_| {
                true
            }),
            [n("n1"), n("n2")].into_iter().collect()
        );
        assert_eq!(
            write_target_unit(&state, "events", 1, |node| *node != n("n2")),
            UnitWriteTarget::Unassigned {
                index: "events".to_owned(),
                unit: 1,
            }
        );
    }

    #[test]
    fn write_index_ref_and_is_split_target_match_owned_lookup() {
        use quorix_common::{
            AliasDefinition, ClusterStateDelta, IndexAllocation, IndexMapping, IndexSettings,
        };
        use std::sync::Arc;

        let whole_id = IndexUuid::from_bytes([10; 16]);
        let split_id = IndexUuid::from_bytes([11; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        for (name, uuid, shards) in [("whole", whole_id, 1), ("split", split_id, 2)] {
            state = state
                .apply_delta_pure(ClusterStateDelta::CreateIndex {
                    name: name.to_owned(),
                    uuid,
                    settings: IndexSettings::new(shards, 0),
                    mapping: IndexMapping::default(),
                    shards: Vec::new(),
                })
                .unwrap()
                .next_state;
        }
        let mut split_meta = (*state.index_by_uuid(&split_id).unwrap()).clone();
        split_meta.shard_allocations = vec![IndexAllocation::default()];
        Arc::make_mut(&mut state.indices).insert(split_id, Arc::new(split_meta));
        let mut bindings = std::collections::BTreeMap::new();
        bindings.insert(
            "split".to_owned(),
            AliasDefinition {
                is_write_index: Some(true),
                ..AliasDefinition::default()
            },
        );
        Arc::make_mut(&mut state.aliases).insert("split_alias".to_owned(), Arc::new(bindings));

        assert_eq!(write_index_ref(&state, "whole"), Some(Ok("whole")));
        assert_eq!(write_index_ref(&state, "split_alias"), Some(Ok("split")));
        assert_eq!(write_index_ref(&state, "missing"), None);
        assert!(!is_split_target(&state, "whole"));
        assert!(is_split_target(&state, "split"));
        assert!(is_split_target(&state, "split_alias"));
        assert!(!is_split_target(&state, "missing"));
    }

    #[test]
    fn bulk_and_mget_rights_check_target_alias_create_and_rules() {
        use quorix_common::{
            AccessPolicy, AliasDefinition, ClusterStateDelta, IndexMapping, IndexRules,
            IndexSettings, Principal, Tenant,
        };
        use std::sync::Arc;

        #[derive(Debug)]
        struct TestPolicy {
            allowed: Vec<(&'static str, &'static str)>,
            rules: bool,
        }

        impl AccessPolicy for TestPolicy {
            fn allows_cluster(&self, _action: &str) -> bool {
                true
            }

            fn allows_index(&self, action: &str, names: &[&str]) -> bool {
                self.allowed
                    .iter()
                    .any(|(a, n)| *a == action && names.contains(n))
            }

            fn index_rules(&self, _names: &[&str]) -> IndexRules {
                if self.rules {
                    IndexRules::deny_all()
                } else {
                    IndexRules {
                        dls: quorix_common::DlsFilter::Unrestricted,
                        fls: quorix_common::FlsPolicy::Unrestricted,
                        masking: Vec::new(),
                    }
                }
            }

            fn has_rules(&self) -> bool {
                self.rules
            }
        }

        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        for (name, byte) in [("src", 20), ("secret", 21)] {
            state = state
                .apply_delta_pure(ClusterStateDelta::CreateIndex {
                    name: name.to_owned(),
                    uuid: IndexUuid::from_bytes([byte; 16]),
                    settings: IndexSettings::new(2, 0),
                    mapping: IndexMapping::default(),
                    shards: Vec::new(),
                })
                .unwrap()
                .next_state;
        }
        let mut bindings = std::collections::BTreeMap::new();
        bindings.insert("src".to_owned(), AliasDefinition::default());
        Arc::make_mut(&mut state.aliases).insert("src_alias".to_owned(), Arc::new(bindings));

        let writer = SecurityContext::new(Principal::anonymous(), Tenant::Global, 1).with_access(
            Arc::new(TestPolicy {
                allowed: vec![
                    ("indices:data/write/bulk[s]", "src_alias"),
                    ("indices:data/write/index", "src_alias"),
                    ("indices:admin/create", "new_idx"),
                    ("indices:data/read/mget[shard]", "src"),
                ],
                rules: false,
            }),
        );
        assert!(check_bulk_item_rights(&state, &writer, "src", "index").is_ok());
        assert!(matches!(
            check_bulk_item_rights(&state, &writer, "secret", "index"),
            Err(QuorixError::Forbidden { .. })
        ));
        assert!(matches!(
            check_bulk_item_rights(&state, &writer, "new_idx", "index"),
            Err(QuorixError::Forbidden { .. })
        ));
        assert!(check_mget_item_rights(&state, &writer, "src").is_ok());
        assert!(matches!(
            check_mget_item_rights(&state, &writer, "secret"),
            Err(QuorixError::Forbidden { .. })
        ));

        let ruled = SecurityContext::new(Principal::anonymous(), Tenant::Global, 1).with_access(
            Arc::new(TestPolicy {
                allowed: vec![
                    ("indices:data/write/bulk[s]", "src"),
                    ("indices:data/write/update", "src"),
                ],
                rules: true,
            }),
        );
        assert!(matches!(
            check_bulk_item_rights(&state, &ruled, "src", "update"),
            Err(QuorixError::Forbidden { .. })
        ));
    }
}
