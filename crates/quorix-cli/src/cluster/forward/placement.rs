//! Choosing nodes from the cluster state.

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::{
    ClusterState, IndexMetadata, IndexUuid, NodeId, QuorixError, QuorixResult, SecurityContext,
};
pub use quorix_http::{
    SearchPreference, only_nodes_error, parse_preference_checked, preference_hash, resolve_node_ids,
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

/// Copies of one physical allocation unit participating in a search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitTarget {
    /// Concrete index name.
    pub index: String,
    /// Physical shard unit (`0` for whole indices).
    pub shard: u32,
    /// `true` when the index uses per-shard allocation units.
    pub split: bool,
    /// Primary node of the unit.
    pub primary: Option<NodeId>,
    /// Nodes holding an in-sync copy of the unit.
    pub in_sync: Vec<NodeId>,
    /// `true` when the unit has no placement yet (older cluster state).
    pub unplaced: bool,
}

impl UnitTarget {
    pub(super) fn serves_in_sync(&self, node: &NodeId) -> bool {
        self.unplaced || self.in_sync.contains(node)
    }
}

/// Units assigned to one node for a read step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitPart {
    /// Node that answers for these units.
    pub node: NodeId,
    /// Concrete indices in request order (deduplicated).
    pub indices: Vec<String>,
    /// Selected units per split index (empty for whole indices).
    pub units: BTreeMap<String, Vec<u32>>,
    /// Per-index alias/routing filters scoped to `indices`.
    pub filters: BTreeMap<String, Vec<String>>,
}

/// Returns the subset of `index_filters` belonging to `indices` (omitting empty entries).
#[must_use]
pub fn filters_for_indices(
    indices: &[String],
    index_filters: &BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, Vec<String>> {
    index_filters
        .iter()
        .filter(|(name, list)| !list.is_empty() && indices.contains(*name))
        .map(|(name, list)| (name.clone(), list.clone()))
        .collect()
}

/// Outcome of choosing one node for a read under a [`SearchPreference`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadChoice {
    /// One node can answer every target.
    One(NodeId),
    /// Targets span multiple nodes; fan out per index/unit.
    Spread,
    /// No eligible copy satisfies the preference (HTTP status, error type, reason).
    Failed(u16, &'static str, String),
}

/// Builds a selector predicate backed by `state`'s node list, `me`, and `manager`.
pub fn selector_predicate<'a>(
    state: &'a ClusterState,
    me: &'a NodeId,
    manager: Option<&'a NodeId>,
) -> impl Fn(&NodeId, &[String]) -> bool + 'a {
    move |node, selectors| {
        resolve_node_ids(
            state.nodes.values().map(std::sync::Arc::as_ref),
            Some(me),
            manager,
            selectors,
        )
        .contains(node)
    }
}

/// Chooses one node for `targets` under `preference`, honoring `local_fresh` for `me` so a
/// node without a lease never forwards `_only_local` or serves a stale `_only_local` read.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn pick_read_node(
    state: &ClusterState,
    me: &NodeId,
    manager: Option<&NodeId>,
    targets: &[UnitTarget],
    rotate: usize,
    preference: &SearchPreference,
    local_fresh: bool,
    usable_peer: impl Fn(&NodeId) -> bool,
    excluded: &[NodeId],
) -> ReadChoice {
    if matches!(preference, SearchPreference::OnlyLocal) {
        if !local_fresh {
            return ReadChoice::Failed(
                503,
                "no_shard_available_action_exception",
                "no local shard available: node has not caught up or its raft lease has expired"
                    .to_owned(),
            );
        }
        if excluded.contains(me) {
            return ReadChoice::Failed(
                503,
                "no_shard_available_action_exception",
                "no node holds an in-sync copy".to_owned(),
            );
        }
        if targets.is_empty() {
            return ReadChoice::One(me.clone());
        }
        let empty = BTreeMap::new();
        let (parts, missing) = assign_unit_parts(
            targets,
            &empty,
            me,
            &state.data_order,
            rotate,
            preference,
            |n| n == me && local_fresh && !excluded.contains(n),
            |_, _| false,
        );
        return if parts.is_empty() {
            ReadChoice::Failed(
                503,
                "no_shard_available_action_exception",
                "no node holds an in-sync copy".to_owned(),
            )
        } else if missing.is_empty() && parts.len() == 1 {
            ReadChoice::One(parts[0].node.clone())
        } else {
            ReadChoice::Spread
        };
    }
    if targets.is_empty() {
        return ReadChoice::One(me.clone());
    }
    if matches!(preference, SearchPreference::SearchReplica) {
        return ReadChoice::Failed(
            503,
            "no_shard_available_action_exception",
            "no node holds an in-sync copy".to_owned(),
        );
    }
    let usable = |n: &NodeId| {
        if excluded.contains(n) {
            return false;
        }
        if n == me { local_fresh } else { usable_peer(n) }
    };
    if matches!(preference, SearchPreference::Default) {
        let copies: Vec<IndexCopies> = targets
            .iter()
            .map(|t| IndexCopies {
                name: t.index.clone(),
                primary: t.primary.clone(),
                in_sync: t.in_sync.clone(),
                recovering: if t.unplaced {
                    Vec::new()
                } else if t.in_sync.is_empty() && t.primary.is_none() {
                    // Preserve `is_unplaced() == false` for placed units with no copies.
                    vec![me.clone()]
                } else {
                    Vec::new()
                },
            })
            .collect();
        return match read_node(me, &copies, &state.data_order, rotate, usable, excluded) {
            Some(node) => ReadChoice::One(node),
            None => ReadChoice::Spread,
        };
    }
    let empty = BTreeMap::new();
    let (parts, missing) = assign_unit_parts(
        targets,
        &empty,
        me,
        &state.data_order,
        rotate,
        preference,
        usable,
        selector_predicate(state, me, manager),
    );
    if let SearchPreference::OnlyNodes(selectors) = preference
        && !missing.is_empty()
    {
        return ReadChoice::Failed(
            400,
            "illegal_argument_exception",
            only_nodes_error(selectors, &missing[0].0, missing[0].1),
        );
    }
    if parts.is_empty() {
        return ReadChoice::Failed(
            503,
            "no_shard_available_action_exception",
            "no node holds an in-sync copy".to_owned(),
        );
    }
    if missing.is_empty() && parts.len() == 1 {
        ReadChoice::One(parts[0].node.clone())
    } else {
        ReadChoice::Spread
    }
}

fn build_unit_targets(
    state: &ClusterState,
    names: &[String],
    selected_shards: &BTreeMap<String, BTreeSet<u32>>,
) -> (Vec<UnitTarget>, bool) {
    let mut targets = Vec::with_capacity(names.len());
    let mut any_split = false;
    for name in names {
        let Some(meta) = state.index_by_name(name) else {
            continue;
        };
        if meta.is_split() {
            any_split = true;
            let selected = selected_shards.get(name);
            for (unit, alloc) in meta.unit_allocations() {
                if selected.is_some_and(|set| !set.contains(&unit)) {
                    continue;
                }
                let unplaced = alloc.primary.is_none()
                    && alloc.in_sync.is_empty()
                    && alloc.recovering.is_empty();
                targets.push(UnitTarget {
                    index: meta.name.clone(),
                    shard: unit,
                    split: true,
                    primary: alloc.primary.clone(),
                    in_sync: alloc.in_sync.clone(),
                    unplaced,
                });
            }
        } else {
            let alloc = &meta.allocation;
            let unplaced =
                alloc.primary.is_none() && alloc.in_sync.is_empty() && alloc.recovering.is_empty();
            targets.push(UnitTarget {
                index: meta.name.clone(),
                shard: 0,
                split: false,
                primary: alloc.primary.clone(),
                in_sync: alloc.in_sync.clone(),
                unplaced,
            });
        }
    }
    (targets, any_split)
}

/// Builds per-unit search targets for `names`, honoring shard restrictions in `selected_shards`.
/// Returns `(targets, any_split)`.
#[must_use]
pub fn unit_targets_for(
    state: &ClusterState,
    names: &[String],
    selected_shards: &BTreeMap<String, BTreeSet<u32>>,
) -> (Vec<UnitTarget>, bool) {
    build_unit_targets(state, names, selected_shards)
}

/// Returns `true` when any index resolved by `copies` is split into per-shard units.
#[must_use]
pub fn any_split(state: &ClusterState, copies: &[IndexCopies]) -> bool {
    copies.iter().any(|c| {
        state
            .index_by_name(&c.name)
            .is_some_and(|meta| meta.is_split())
    })
}

/// Assigns every unit in `targets` to at most one in-sync node matching `preference`, using as
/// few nodes as greedy set cover finds (`me` first unless `Randomize` or `Custom`).
///
/// Returns `(parts, missing_units)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn assign_unit_parts<F, M>(
    targets: &[UnitTarget],
    index_filters: &BTreeMap<String, Vec<String>>,
    me: &NodeId,
    order: &[NodeId],
    rotate: usize,
    preference: &SearchPreference,
    usable: F,
    matches_node: M,
) -> (Vec<UnitPart>, Vec<(String, u32)>)
where
    F: Fn(&NodeId) -> bool,
    M: Fn(&NodeId, &[String]) -> bool,
{
    let mut base_candidates: Vec<NodeId> = Vec::with_capacity(order.len() + 1);
    let len = order.len();
    match preference {
        SearchPreference::OnlyLocal => base_candidates.push(me.clone()),
        _ => {
            base_candidates.push(me.clone());
            for offset in 0..len {
                let node = &order[(rotate + offset) % len];
                if node != me && !base_candidates.contains(node) {
                    base_candidates.push(node.clone());
                }
            }
        }
    }
    if !matches!(preference, SearchPreference::OnlyLocal) {
        for target in targets {
            for node in &target.in_sync {
                if !base_candidates.contains(node) {
                    base_candidates.push(node.clone());
                }
            }
        }
    }
    let allowed_candidates: Vec<NodeId> = match preference {
        SearchPreference::OnlyLocal => base_candidates
            .into_iter()
            .filter(|n| n == me && usable(n))
            .collect(),
        SearchPreference::OnlyNodes(selectors) => base_candidates
            .into_iter()
            .filter(|n| usable(n) && matches_node(n, selectors))
            .collect(),
        _ => base_candidates.into_iter().filter(|n| usable(n)).collect(),
    };

    if let SearchPreference::Custom(text) = preference {
        let mut by_node: BTreeMap<NodeId, Vec<&UnitTarget>> = BTreeMap::new();
        let mut missing = Vec::new();
        for target in targets {
            let mut choices: Vec<&NodeId> = allowed_candidates
                .iter()
                .filter(|n| target.serves_in_sync(n))
                .collect();
            if choices.is_empty() {
                missing.push((target.index.clone(), target.shard));
                continue;
            }
            choices.sort_by_key(|node| {
                let hash = preference_hash(text, &target.index, target.shard, node);
                (hash, node.as_str())
            });
            by_node.entry(choices[0].clone()).or_default().push(target);
        }
        let parts = by_node
            .into_iter()
            .map(|(node, picked)| build_unit_part(node, &picked, index_filters))
            .collect();
        return (parts, missing);
    }

    let mut remaining: Vec<&UnitTarget> = targets.iter().collect();
    let mut grouped: BTreeMap<NodeId, Vec<&UnitTarget>> = BTreeMap::new();
    let mut node_order: Vec<NodeId> = Vec::new();

    let primary_ok = |node: &NodeId, target: &UnitTarget| {
        target.serves_in_sync(node) && (target.unplaced || target.primary.as_ref() == Some(node))
    };
    let replica_ok = |node: &NodeId, target: &UnitTarget| {
        target.serves_in_sync(node)
            && !target.unplaced
            && target.primary.is_some()
            && target.primary.as_ref() != Some(node)
    };
    let replica_first_any_ok = |node: &NodeId, target: &UnitTarget| {
        target.serves_in_sync(node) && (target.unplaced || target.primary.is_some())
    };
    let any_ok = |node: &NodeId, target: &UnitTarget| target.serves_in_sync(node);

    let mut run_pass = |candidates: &[&NodeId], filter: &dyn Fn(&NodeId, &UnitTarget) -> bool| {
        while !remaining.is_empty() {
            let mut best: Option<(usize, &NodeId)> = None;
            for &node in candidates {
                let count = remaining.iter().filter(|t| filter(node, t)).count();
                if count > best.map_or(0, |(n, _)| n) {
                    best = Some((count, node));
                }
            }
            let Some((_, node)) = best else {
                break;
            };
            let (take, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut remaining)
                .into_iter()
                .partition(|t| filter(node, t));
            if !grouped.contains_key(node) {
                node_order.push(node.clone());
            }
            grouped.entry(node.clone()).or_default().extend(take);
            remaining = keep;
        }
    };

    match preference {
        SearchPreference::PreferNodes(selectors) => {
            let preferred: Vec<&NodeId> = allowed_candidates
                .iter()
                .filter(|n| matches_node(n, selectors))
                .collect();
            let all: Vec<&NodeId> = allowed_candidates.iter().collect();
            run_pass(&preferred, &any_ok);
            run_pass(&all, &any_ok);
        }
        SearchPreference::Primary => {
            let all: Vec<&NodeId> = allowed_candidates.iter().collect();
            run_pass(&all, &primary_ok);
        }
        SearchPreference::PrimaryFirst => {
            let all: Vec<&NodeId> = allowed_candidates.iter().collect();
            run_pass(&all, &primary_ok);
            run_pass(&all, &any_ok);
        }
        SearchPreference::Replica => {
            let all: Vec<&NodeId> = allowed_candidates.iter().collect();
            run_pass(&all, &replica_ok);
        }
        SearchPreference::ReplicaFirst => {
            let all: Vec<&NodeId> = allowed_candidates.iter().collect();
            run_pass(&all, &replica_ok);
            run_pass(&all, &replica_first_any_ok);
        }
        SearchPreference::SearchReplica => {
            // No search-only replicas are allocated yet; every target stays missing (503).
        }
        SearchPreference::Default
        | SearchPreference::Local
        | SearchPreference::OnlyLocal
        | SearchPreference::OnlyNodes(_) => {
            let all: Vec<&NodeId> = allowed_candidates.iter().collect();
            run_pass(&all, &any_ok);
        }
        SearchPreference::Custom(_) => unreachable!(),
    }

    let parts = node_order
        .into_iter()
        .filter_map(|node| {
            grouped
                .remove(&node)
                .map(|picked| build_unit_part(node, &picked, index_filters))
        })
        .collect();
    let missing = remaining
        .into_iter()
        .map(|t| (t.index.clone(), t.shard))
        .collect();
    (parts, missing)
}

fn build_unit_part(
    node: NodeId,
    picked: &[&UnitTarget],
    index_filters: &BTreeMap<String, Vec<String>>,
) -> UnitPart {
    let mut indices = Vec::new();
    let mut units: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for target in picked {
        if !indices.contains(&target.index) {
            indices.push(target.index.clone());
        }
        if target.split {
            let list = units.entry(target.index.clone()).or_default();
            if !list.contains(&target.shard) {
                list.push(target.shard);
            }
        }
    }
    for list in units.values_mut() {
        list.sort_unstable();
    }
    let filters = filters_for_indices(&indices, index_filters);
    UnitPart {
        node,
        indices,
        units,
        filters,
    }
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
        let copies_per_shard = if primary_only {
            1
        } else {
            1 + u64::from(meta.settings.number_of_replicas)
        };
        let is_split = meta.is_split();
        let whole_shards = meta.settings.number_of_shards;
        for (unit, alloc) in meta.unit_allocations() {
            let shard_count = if is_split { 1 } else { u64::from(whole_shards) };
            plan.configured_total = plan
                .configured_total
                .saturating_add(shard_count * copies_per_shard);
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
                if alloc.converting.contains(node) || is_successor(node) || !usable(node) {
                    return;
                }
                plan.holders.insert(node.clone());
                let entry = plan.expected_by_node.entry(node.clone()).or_default();
                if is_split {
                    if !entry.iter().any(|(i, s)| i == name && *s == unit) {
                        entry.push((name.clone(), unit));
                    }
                } else {
                    for shard in 0..whole_shards {
                        if !entry.iter().any(|(i, s)| i == name && *s == shard) {
                            entry.push((name.clone(), shard));
                        }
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
    }
    plan
}

/// Present nodes that hold a started (or relocating) copy of any unit of the indices that `expr`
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

/// Builds a [`BroadcastPlan`] including recovering copies for per-shard report fan-outs
/// (`_stats`, `_segments`, `_recovery`, `_upgrade`).
#[must_use]
pub fn report_plan_for_state(
    state: &ClusterState,
    expr: Option<&str>,
    all_nodes: &[NodeId],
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
        let is_split = meta.is_split();
        let whole_shards = meta.settings.number_of_shards;
        let copies_per_shard = 1 + u64::from(meta.settings.number_of_replicas);
        for (unit, alloc) in meta.unit_allocations() {
            let shard_count = if is_split { 1 } else { u64::from(whole_shards) };
            plan.configured_total = plan
                .configured_total
                .saturating_add(shard_count * copies_per_shard);
            if alloc.primary.is_none() && alloc.in_sync.is_empty() && alloc.recovering.is_empty() {
                plan.holders
                    .extend(all_nodes.iter().filter(|n| usable(n)).cloned());
                continue;
            }
            let mut record = |node: &NodeId| {
                if !usable(node) {
                    return;
                }
                plan.holders.insert(node.clone());
                let entry = plan.expected_by_node.entry(node.clone()).or_default();
                if is_split {
                    if !entry.iter().any(|(i, s)| i == name && *s == unit) {
                        entry.push((name.clone(), unit));
                    }
                } else {
                    for shard in 0..whole_shards {
                        if !entry.iter().any(|(i, s)| i == name && *s == shard) {
                            entry.push((name.clone(), shard));
                        }
                    }
                }
            };
            if let Some(primary) = &alloc.primary {
                record(primary);
            }
            for node in alloc.in_sync.iter().chain(&alloc.recovering) {
                record(node);
            }
        }
    }
    plan
}

/// Present nodes that hold any copy of any unit of the indices that `expr` resolves to.
#[cfg(test)]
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
                primary_terms: Vec::new(),
            })
            .unwrap()
            .next_state;
        state.data_order = Arc::new(vec![n("n1"), n("n2"), n("n3")]);
        let mut meta = (**state.index_by_uuid(&uuid).unwrap()).clone();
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
        let unit1_copies = unit_copies_of(&meta, 1);
        let unit1_target = UnitTarget {
            index: "events".to_owned(),
            shard: 1,
            split: true,
            primary: unit1_copies.primary,
            in_sync: unit1_copies.in_sync,
            unplaced: false,
        };
        assert_eq!(
            pick_read_node(
                &state,
                &n("n1"),
                None,
                std::slice::from_ref(&unit1_target),
                0,
                &SearchPreference::Default,
                true,
                |_| true,
                &[],
            ),
            ReadChoice::One(n("n2"))
        );
        assert!(matches!(
            pick_read_node(
                &state,
                &n("n2"),
                None,
                std::slice::from_ref(&unit1_target),
                0,
                &SearchPreference::OnlyLocal,
                false,
                |_| true,
                &[],
            ),
            ReadChoice::Failed(503, "no_shard_available_action_exception", _)
        ));
        assert!(matches!(
            pick_read_node(
                &state,
                &n("n2"),
                None,
                std::slice::from_ref(&unit1_target),
                0,
                &SearchPreference::SearchReplica,
                true,
                |_| true,
                &[],
            ),
            ReadChoice::Failed(503, "no_shard_available_action_exception", _)
        ));
        assert!(matches!(
            pick_read_node(
                &state,
                &n("n2"),
                None,
                std::slice::from_ref(&unit1_target),
                0,
                &SearchPreference::OnlyNodes(vec!["missing".to_owned()]),
                true,
                |_| true,
                &[],
            ),
            ReadChoice::Failed(400, "illegal_argument_exception", ref msg)
                if msg == "no data nodes with criteria [missing] found for shard: [events][1]"
        ));
        let no_primary = UnitTarget {
            primary: None,
            ..unit1_target
        };
        assert!(matches!(
            pick_read_node(
                &state,
                &n("n1"),
                None,
                std::slice::from_ref(&no_primary),
                0,
                &SearchPreference::Replica,
                true,
                |_| true,
                &[],
            ),
            ReadChoice::Failed(503, "no_shard_available_action_exception", _)
        ));
        assert!(matches!(
            pick_read_node(
                &state,
                &n("n1"),
                None,
                std::slice::from_ref(&no_primary),
                0,
                &SearchPreference::ReplicaFirst,
                true,
                |_| true,
                &[],
            ),
            ReadChoice::Failed(503, "no_shard_available_action_exception", _)
        ));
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
                    primary_terms: Vec::new(),
                })
                .unwrap()
                .next_state;
        }
        let mut split_meta = (**state.index_by_uuid(&split_id).unwrap()).clone();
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
                    primary_terms: Vec::new(),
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

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn cluster_node(id: &str, zone: &str) -> quorix_common::ClusterNode {
        quorix_common::ClusterNode {
            id: n(id),
            raft_id: 1,
            name: id.to_owned(),
            control_addr: "127.0.0.1:1".to_owned(),
            data_addr: "127.0.0.1:2".to_owned(),
            http_addr: "127.0.0.1:3".to_owned(),
            roles: vec!["data".to_owned()],
            version: "1.0.0".to_owned(),
            attributes: BTreeMap::from([("zone".to_owned(), zone.to_owned())]),
            present: true,
            placement_version: 2,
            process_id: String::new(),
        }
    }

    #[test]
    fn random_placements_assign_each_unit_exactly_once_or_missing() {
        let all_nodes = [n("n1"), n("n2"), n("n3"), n("n4"), n("n5")];
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for round in 0..50_usize {
            let num_indices = 1 + (xorshift64(&mut seed) as usize % 4);
            let mut targets = Vec::new();
            let mut expected = BTreeSet::new();
            for i in 0..num_indices {
                let index = format!("idx-{i}");
                let split = (xorshift64(&mut seed) & 1) == 0;
                let units = if split {
                    1 + (xorshift64(&mut seed) as u32 % 6)
                } else {
                    1
                };
                for shard in 0..units {
                    let mut in_sync = Vec::new();
                    for node in &all_nodes {
                        if xorshift64(&mut seed).is_multiple_of(3) {
                            in_sync.push(node.clone());
                        }
                    }
                    let primary = in_sync.first().cloned();
                    targets.push(UnitTarget {
                        index: index.clone(),
                        shard,
                        split,
                        primary,
                        in_sync,
                        unplaced: false,
                    });
                    expected.insert((index.clone(), shard));
                }
            }
            let usable_mask = xorshift64(&mut seed) | 1;
            let usable = |node: &NodeId| {
                let idx = all_nodes.iter().position(|x| x == node).unwrap_or(0);
                ((usable_mask >> idx) & 1) == 1
            };
            let me = &all_nodes[round % all_nodes.len()];
            let empty_filters = BTreeMap::new();
            let (parts, missing) = assign_unit_parts(
                &targets,
                &empty_filters,
                me,
                &all_nodes,
                round,
                &SearchPreference::Default,
                usable,
                |_, _| false,
            );
            let mut seen = BTreeSet::new();
            for part in &parts {
                assert!(usable(&part.node));
                for name in &part.indices {
                    match part.units.get(name) {
                        Some(list) => {
                            for &shard in list {
                                let target = targets
                                    .iter()
                                    .find(|t| t.index == *name && t.shard == shard)
                                    .expect("target exists");
                                assert!(target.in_sync.contains(&part.node));
                                assert!(seen.insert((name.clone(), shard)), "duplicate unit");
                            }
                        }
                        None => {
                            let target = targets
                                .iter()
                                .find(|t| t.index == *name && t.shard == 0)
                                .expect("whole target exists");
                            assert!(target.in_sync.contains(&part.node));
                            assert!(seen.insert((name.clone(), 0)), "duplicate index");
                        }
                    }
                }
            }
            for miss in &missing {
                let target = targets
                    .iter()
                    .find(|t| t.index == miss.0 && t.shard == miss.1)
                    .expect("missing target exists");
                assert!(!target.in_sync.iter().any(usable));
                assert!(seen.insert(miss.clone()), "missing also assigned");
            }
            assert_eq!(seen, expected, "round {round}");
        }
    }

    #[test]
    fn preferences_and_custom_string_pick_expected_copies() {
        let nodes = BTreeMap::from([
            (n("n1"), cluster_node("n1", "a")),
            (n("n2"), cluster_node("n2", "b")),
            (n("n3"), cluster_node("n3", "b")),
        ]);
        let order = [n("n1"), n("n2"), n("n3")];
        let targets = [
            UnitTarget {
                index: "logs".to_owned(),
                shard: 0,
                split: true,
                primary: Some(n("n1")),
                in_sync: vec![n("n1"), n("n2"), n("n3")],
                unplaced: false,
            },
            UnitTarget {
                index: "logs".to_owned(),
                shard: 1,
                split: true,
                primary: Some(n("n2")),
                in_sync: vec![n("n2"), n("n3")],
                unplaced: false,
            },
        ];
        let match_fn = |id: &NodeId, sel: &[String]| {
            resolve_node_ids(nodes.values(), Some(&n("n1")), Some(&n("n1")), sel).contains(id)
        };

        let (shards, inner) = parse_preference_checked(Some("_shards:0,2|_local")).unwrap();
        assert_eq!(shards, Some(BTreeSet::from([0, 2])));
        assert_eq!(inner, SearchPreference::Local);

        let empty_filters = BTreeMap::new();
        let (parts, missing) = assign_unit_parts(
            &targets,
            &empty_filters,
            &n("n1"),
            &order,
            0,
            &SearchPreference::OnlyLocal,
            |_| true,
            match_fn,
        );
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].node, n("n1"));
        assert_eq!(missing, vec![("logs".to_owned(), 1)]);

        let (parts, missing) = assign_unit_parts(
            &targets,
            &empty_filters,
            &n("n1"),
            &order,
            0,
            &SearchPreference::OnlyNodes(vec!["zone:b".to_owned()]),
            |_| true,
            match_fn,
        );
        assert!(missing.is_empty());
        assert_eq!(parts.len(), 1);
        assert!(parts[0].node == n("n2") || parts[0].node == n("n3"));

        let (_, custom) = parse_preference_checked(Some("session-42")).unwrap();
        let (first, _) = assign_unit_parts(
            &targets,
            &empty_filters,
            &n("n1"),
            &order,
            0,
            &custom,
            |_| true,
            match_fn,
        );
        let (second, _) = assign_unit_parts(
            &targets,
            &empty_filters,
            &n("n3"),
            &order,
            2,
            &custom,
            |_| true,
            match_fn,
        );
        assert_eq!(first, second);
    }

    #[test]
    fn broadcast_plan_skips_recovering_counts_unassigned_and_handles_split_indices() {
        use quorix_common::{
            ClusterStateDelta, CopyMove, IndexAllocation, IndexMapping, IndexSettings,
        };
        use std::sync::Arc;

        let whole_uuid = IndexUuid::from_bytes([20; 16]);
        let split_uuid = IndexUuid::from_bytes([21; 16]);
        let unassigned_uuid = IndexUuid::from_bytes([22; 16]);
        let multi_uuid = IndexUuid::from_bytes([23; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        for (name, uuid, shards, replicas) in [
            ("whole", whole_uuid, 1, 2),
            ("split", split_uuid, 2, 1),
            ("unassigned", unassigned_uuid, 1, 1),
            ("multi", multi_uuid, 2, 1),
        ] {
            state = state
                .apply_delta_pure(ClusterStateDelta::CreateIndex {
                    name: name.to_owned(),
                    uuid,
                    settings: IndexSettings::new(shards, replicas),
                    mapping: IndexMapping::default(),
                    shards: Vec::new(),
                    primary_terms: Vec::new(),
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

        // Split: shard 0 primary n1 (relocating to n3) + replica n2 (started);
        // shard 1 primary n2 (converting) + replica n3 (recovering).
        let mut split_meta = (**state.index_by_uuid(&split_uuid).unwrap()).clone();
        split_meta.allocation = IndexAllocation {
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
        split_meta.shard_allocations = vec![IndexAllocation {
            primary_term: 1,
            primary: Some(n("n2")),
            in_sync: vec![n("n2")],
            recovering: vec![n("n3")],
            converting: vec![n("n2")],
            ..IndexAllocation::default()
        }];
        Arc::make_mut(&mut state.indices).insert(split_uuid, Arc::new(split_meta));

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

        let split_plan = broadcast_plan_for_state(&state, Some("split"), &all, false, |_| true);
        assert_eq!(split_plan.holders, [n("n1"), n("n2")].into_iter().collect());
        assert_eq!(split_plan.configured_total, 4);
        assert_eq!(
            split_plan.expected_by_node.get(&n("n1")),
            Some(&vec![("split".to_owned(), 0)])
        );
        assert_eq!(
            split_plan.expected_by_node.get(&n("n2")),
            Some(&vec![("split".to_owned(), 0)])
        );
        assert!(!split_plan.expected_by_node.contains_key(&n("n3")));

        let primary_only = broadcast_plan_for_state(&state, Some("split"), &all, true, |_| true);
        assert_eq!(primary_only.holders, [n("n1")].into_iter().collect());
        assert_eq!(primary_only.configured_total, 2);

        let unassigned_plan =
            broadcast_plan_for_state(&state, Some("unassigned"), &all, false, |_| true);
        assert!(unassigned_plan.holders.is_empty());
        assert_eq!(unassigned_plan.configured_total, 2);
        assert!(
            started_copy_holders_for_state(&state, Some("unassigned"), &all, |_| true).is_empty()
        );

        // Multi: 2 shards without shard_allocations, primary n1 (relocating to n3) + replica n2.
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
        let multi_primary = broadcast_plan_for_state(&state, Some("multi"), &all, true, |_| true);
        assert_eq!(multi_primary.holders, [n("n1")].into_iter().collect());
        assert_eq!(multi_primary.configured_total, 2);
    }

    #[test]
    fn broadcast_plan_unplaced_index_falls_back_to_usable_nodes() {
        use quorix_common::{ClusterStateDelta, IndexMapping, IndexSettings};

        let uuid = IndexUuid::from_bytes([30; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                name: "legacy".to_owned(),
                uuid,
                settings: IndexSettings::new(1, 1),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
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

    #[test]
    fn report_plan_includes_recovering_copies_and_split_units() {
        use quorix_common::{
            ClusterStateDelta, IndexAllocation, IndexMapping, IndexSettings, IndexUuid,
        };
        use std::sync::Arc;

        let uuid = IndexUuid::from_bytes([30; 16]);
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test")
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                name: "r".to_owned(),
                uuid,
                settings: IndexSettings::new(2, 1),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .unwrap()
            .next_state;
        let mut meta = (**state.index_by_uuid(&uuid).unwrap()).clone();
        meta.allocation = IndexAllocation {
            primary_term: 1,
            primary: Some(n("n1")),
            in_sync: vec![n("n1")],
            recovering: vec![n("n2")],
            ..IndexAllocation::default()
        };
        meta.shard_allocations = vec![IndexAllocation {
            primary_term: 1,
            primary: Some(n("n2")),
            in_sync: vec![n("n2")],
            recovering: vec![n("n3")],
            ..IndexAllocation::default()
        }];
        Arc::make_mut(&mut state.indices).insert(uuid, Arc::new(meta));
        let all = vec![n("n1"), n("n2"), n("n3")];
        let plan = report_plan_for_state(&state, Some("r"), &all, |_| true);
        assert_eq!(plan.configured_total, 4);
        assert_eq!(
            plan.holders,
            [n("n1"), n("n2"), n("n3")].into_iter().collect()
        );
        assert_eq!(
            plan.expected_by_node.get(&n("n2")),
            Some(&vec![("r".to_owned(), 0), ("r".to_owned(), 1)])
        );
        assert_eq!(
            plan.expected_by_node.get(&n("n3")),
            Some(&vec![("r".to_owned(), 1)])
        );
    }
}
