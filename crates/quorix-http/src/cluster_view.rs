//! The cluster as the cluster state describes it: nodes, copies of every index, the elected
//! manager. Every reporting endpoint reads this view instead of fixed values.

use std::sync::Arc;

use quorix_common::{
    ClusterNode, ClusterState, IndexAllocation, IndexUuid, NodeId, PrimaryTerm, ShardId,
    ShardRouting, ShardState, wildcard_match,
};

use crate::engine::SingleNodeEngine;

/// One index with the places of its copies.
#[derive(Debug, Clone)]
pub(crate) struct IndexView {
    pub name: String,
    pub uuid: IndexUuid,
    pub number_of_shards: u32,
    pub number_of_replicas: u32,
    /// Every copy of every shard, primary first inside a shard.
    pub routing: Vec<ShardRouting>,
    /// Allocation of unit 0 (or the whole index).
    pub allocation: IndexAllocation,
    /// Allocations of units `1..n` for a split index; empty for a whole index.
    pub shard_allocations: Vec<IndexAllocation>,
    /// Shards this node could not open.
    pub failed: std::collections::BTreeSet<u32>,
}

impl IndexView {
    /// Returns `true` when each logical shard has its own allocation unit.
    pub(crate) fn is_split(&self) -> bool {
        !self.shard_allocations.is_empty()
    }

    /// Allocation of `unit` (always unit 0 for a whole index).
    pub(crate) fn unit_allocation(&self, shard: u32) -> &IndexAllocation {
        if !self.is_split() || shard == 0 {
            &self.allocation
        } else {
            self.shard_allocations
                .get(shard as usize - 1)
                .unwrap_or(&self.allocation)
        }
    }

    /// Iterates every `(unit, allocation)` in ascending unit order.
    pub(crate) fn unit_allocations(&self) -> impl Iterator<Item = (u32, &IndexAllocation)> {
        std::iter::once((0, &self.allocation)).chain(
            self.shard_allocations
                .iter()
                .enumerate()
                .map(|(i, alloc)| (i as u32 + 1, alloc)),
        )
    }

    /// Nodes that hold a started or initializing copy.
    pub(crate) fn copy_nodes(&self) -> Vec<NodeId> {
        let mut nodes: Vec<NodeId> = Vec::new();
        for routing in &self.routing {
            if let Some(node) = &routing.node_id
                && !nodes.contains(node)
            {
                nodes.push(node.clone());
            }
        }
        nodes
    }
}

/// Nodes, copies and the manager at one state version.
#[derive(Debug, Clone)]
pub(crate) struct ClusterView {
    pub state: Arc<ClusterState>,
    pub local: Arc<ClusterNode>,
    pub manager: Option<NodeId>,
    nodes: Vec<Arc<ClusterNode>>,
    indices: Vec<IndexView>,
}

impl ClusterView {
    /// Reads the current state of `engine`.
    pub(crate) fn of(engine: &SingleNodeEngine) -> Self {
        let local = engine.local_node();
        let cluster = engine.cluster();
        // `primary_open_reports()` already refreshes this node's own report via its registered
        // hook, avoiding a second scan of local shards per view.
        let reports = cluster.primary_open_reports();
        let mut view = Self::from_parts_with_reports(
            engine.metadata_store().current_state(),
            local,
            cluster.cluster_manager(),
            Some(&engine.placement()),
            &reports,
        );
        for index in &mut view.indices {
            index.failed = engine
                .failed_shards_of(index.uuid)
                .into_iter()
                .map(|(unit, _)| unit)
                .collect();
        }
        view
    }

    /// Builds the view of `state` as seen from `local`.
    ///
    /// A state that knows no node at all belongs to an engine that was never registered in a
    /// cluster: it is one node that holds the primary of every index.
    #[cfg(test)]
    pub(crate) fn from_parts(
        state: Arc<ClusterState>,
        local: Arc<ClusterNode>,
        manager: Option<NodeId>,
    ) -> Self {
        Self::from_parts_placed(state, local, manager, None)
    }

    /// Like [`Self::from_parts`]; primaries that `placement` leaves unallocated stay unassigned.
    pub(crate) fn from_parts_placed(
        state: Arc<ClusterState>,
        local: Arc<ClusterNode>,
        manager: Option<NodeId>,
        placement: Option<&crate::allocation::Placement>,
    ) -> Self {
        let empty = std::collections::BTreeMap::new();
        Self::from_parts_with_reports(state, local, manager, placement, &empty)
    }

    /// Like [`Self::from_parts_placed`], marking primaries `Initializing` when their node
    /// restarted without reporting yet or listed the unit as unopened.
    pub(crate) fn from_parts_with_reports(
        state: Arc<ClusterState>,
        local: Arc<ClusterNode>,
        manager: Option<NodeId>,
        placement: Option<&crate::allocation::Placement>,
        reports: &std::collections::BTreeMap<NodeId, crate::cluster_service::PrimaryOpenReport>,
    ) -> Self {
        let unregistered = state.nodes.is_empty();
        let lone_data_node = state.nodes.values().filter(|node| node.is_data()).count() <= 1;
        let mut nodes: Vec<Arc<ClusterNode>> = state
            .nodes
            .values()
            .filter(|node| node.present)
            .cloned()
            .collect();
        if !nodes.iter().any(|node| node.id == local.id) {
            nodes.push(Arc::clone(&local));
        }
        nodes.sort_by(|a, b| (&a.name, &a.id).cmp(&(&b.name, &b.id)));

        let mut indices = Vec::with_capacity(state.indices_by_name.len());
        for (name, uuid) in state.indices_by_name.iter() {
            let Some(meta) = state.index_by_uuid(uuid) else {
                continue;
            };
            let (routing, allocation, shard_allocations) = if unregistered {
                let allocation = IndexAllocation {
                    primary_term: 1,
                    primary: Some(local.id.clone()),
                    in_sync: vec![local.id.clone()],
                    recovering: Vec::new(),
                    ..IndexAllocation::default()
                };
                (
                    implied_routing(
                        meta.uuid,
                        meta.settings.number_of_shards,
                        meta.settings.number_of_replicas,
                        &local.id,
                        &|shard| placement.is_none_or(|p| p.primary_active(meta.uuid, shard)),
                    ),
                    allocation,
                    Vec::new(),
                )
            } else {
                let mut routing = meta.shards.to_vec();
                if let Some(placement) = placement.filter(|_| lone_data_node) {
                    for copy in routing.iter_mut().filter(|copy| copy.primary) {
                        if !placement.primary_active(meta.uuid, copy.shard_id.as_u32()) {
                            copy.node_id = None;
                            copy.state = ShardState::Unassigned;
                            copy.primary_term = PrimaryTerm::UNASSIGNED;
                        }
                    }
                }
                if !reports.is_empty() {
                    for copy in routing
                        .iter_mut()
                        .filter(|copy| copy.primary && copy.state == ShardState::Started)
                    {
                        if let Some(node_id) = &copy.node_id
                            && primary_is_initializing(
                                state.node(node_id).map(Arc::as_ref),
                                reports.get(node_id),
                                meta.uuid,
                                copy.shard_id.as_u32(),
                            )
                        {
                            copy.state = ShardState::Initializing;
                        }
                    }
                }
                (
                    routing,
                    meta.allocation.clone(),
                    meta.shard_allocations.clone(),
                )
            };
            indices.push(IndexView {
                name: name.clone(),
                uuid: meta.uuid,
                number_of_shards: meta.settings.number_of_shards,
                number_of_replicas: meta.settings.number_of_replicas,
                routing,
                allocation,
                shard_allocations,
                failed: std::collections::BTreeSet::new(),
            });
        }
        indices.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            state,
            local,
            manager,
            nodes,
            indices,
        }
    }

    /// Uuid of the cluster. A node that joined learns it from the state after it has started,
    /// so the text it was started with (`started_with`) can be an old one.
    pub(crate) fn cluster_uuid(&self, started_with: &str) -> String {
        if self.state.nodes.is_empty() || self.state.cluster_uuid.is_nil() {
            started_with.to_owned()
        } else {
            self.state.cluster_uuid.to_hyphenated_string()
        }
    }

    /// Nodes that are connected, ordered by name.
    pub(crate) fn nodes(&self) -> &[Arc<ClusterNode>] {
        &self.nodes
    }

    /// Number of connected nodes that hold data.
    /// Whether this node reports on the copy of `index`: it holds one, or it is the only data
    /// node and answers for every index.
    pub(crate) fn holds_copy(&self, index: &str) -> bool {
        self.data_node_count() < 2
            || self.index(index).is_none_or(|known| {
                known
                    .routing
                    .iter()
                    .any(|routing| routing.node_id.as_ref() == Some(&self.local.id))
            })
    }

    /// Shard numbers of `index` whose copy on this node is started (or relocating). Returns
    /// `None` on a lone data node so every local unit runs.
    pub(crate) fn started_shards_on_local(
        &self,
        index: &str,
        primary_only: bool,
    ) -> Option<Vec<u32>> {
        if self.data_node_count() < 2 {
            return None;
        }
        let Some(known) = self.index(index) else {
            return Some(Vec::new());
        };
        let mut shards: Vec<u32> = known
            .routing
            .iter()
            .filter(|r| {
                r.node_id.as_ref() == Some(&self.local.id)
                    && matches!(r.state, ShardState::Started | ShardState::Relocating)
                    && (!primary_only || r.primary)
            })
            .map(|r| r.shard_id.as_u32())
            .collect();
        shards.sort_unstable();
        shards.dedup();
        Some(shards)
    }

    /// Total configured copies contributed by this node for broadcast maintenance actions: on a
    /// lone data node every configured copy of `names` counts; in a cluster each shard's
    /// configured copies are counted once by the node holding its primary.
    pub(crate) fn local_primary_total_copies(&self, names: &[String], primary_only: bool) -> u64 {
        let mut total = 0u64;
        let single = self.data_node_count() < 2;
        for name in names {
            let Some(index) = self.index(name) else {
                continue;
            };
            let per_shard = if primary_only {
                1
            } else {
                1 + u64::from(index.number_of_replicas)
            };
            if single {
                total = total.saturating_add(u64::from(index.number_of_shards) * per_shard);
                continue;
            }
            for shard in 0..index.number_of_shards {
                if index.unit_allocation(shard).primary.as_ref() == Some(&self.local.id) {
                    total = total.saturating_add(per_shard);
                }
            }
        }
        total
    }

    /// Drops the indices this node holds no copy of, for a report or a maintenance request
    /// that every holder of a copy gets: the others answer for those.
    pub(crate) fn retain_held(&self, indices: &mut Vec<String>) {
        indices.retain(|index| self.holds_copy(index));
    }

    /// Shard copy counts contributed by this node when fanning out `_shards` across nodes:
    /// on a lone data node every shard of `names` counts; in a cluster each shard is counted
    /// only by the node holding its primary copy so split indices are never double-counted or
    /// omitted.
    pub(crate) fn local_primary_counts(&self, names: &[String]) -> crate::cluster_health::Counts {
        if self.data_node_count() < 2 {
            return self.health(Some(names)).counts;
        }
        let mut counts = crate::cluster_health::Counts::default();
        for name in names {
            let Some(index) = self.index(name) else {
                continue;
            };
            for shard in 0..index.number_of_shards {
                if index.unit_allocation(shard).primary.as_ref() != Some(&self.local.id) {
                    continue;
                }
                for routing in index
                    .routing
                    .iter()
                    .filter(|r| r.shard_id.as_u32() == shard)
                {
                    let active =
                        matches!(routing.state, ShardState::Started | ShardState::Relocating);
                    match routing.state {
                        ShardState::Started => {}
                        ShardState::Relocating => counts.relocating += 1,
                        ShardState::Initializing => counts.initializing += 1,
                        ShardState::Unassigned => counts.unassigned += 1,
                    }
                    if active {
                        counts.active += 1;
                    }
                    if routing.primary && active {
                        counts.active_primary += 1;
                    }
                }
            }
        }
        counts
    }

    pub(crate) fn data_node_count(&self) -> usize {
        self.nodes.iter().filter(|node| node.is_data()).count()
    }

    /// Looks up a connected node.
    pub(crate) fn node(&self, id: &NodeId) -> Option<&Arc<ClusterNode>> {
        self.nodes.iter().find(|node| &node.id == id)
    }

    /// The elected manager when it is a connected node.
    pub(crate) fn manager_node(&self) -> Option<&Arc<ClusterNode>> {
        self.manager.as_ref().and_then(|id| self.node(id))
    }

    /// All indices ordered by name.
    pub(crate) fn indices(&self) -> &[IndexView] {
        &self.indices
    }

    /// The indices called `names`, or all of them for `None`. Unknown names are skipped.
    pub(crate) fn select<'a>(&'a self, names: Option<&[String]>) -> Vec<&'a IndexView> {
        match names {
            None => self.indices.iter().collect(),
            Some(names) => self
                .indices
                .iter()
                .filter(|index| names.iter().any(|name| name == &index.name))
                .collect(),
        }
    }

    /// Looks up one index by name.
    pub(crate) fn index(&self, name: &str) -> Option<&IndexView> {
        self.indices.iter().find(|index| index.name == name)
    }

    /// Nodes selected by an OpenSearch node filter (`_local`, `_all`, ids, names, addresses with
    /// wildcards, `role:true`, `attribute:value`, comma separated). An empty filter selects all.
    pub(crate) fn resolve_nodes(&self, filter: Option<&str>) -> Vec<Arc<ClusterNode>> {
        let tokens: Vec<&str> = filter
            .map(|raw| {
                raw.split(',')
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if tokens.is_empty() {
            return self.nodes.clone();
        }
        let mut chosen: Vec<NodeId> = Vec::new();
        let add = |chosen: &mut Vec<NodeId>, id: &NodeId| {
            if !chosen.contains(id) {
                chosen.push(id.clone());
            }
        };
        for token in tokens {
            if token == "_local" {
                add(&mut chosen, &self.local.id);
            } else if token == "_master" || token == "_cluster_manager" {
                if let Some(manager) = self.manager_node() {
                    add(&mut chosen, &manager.id);
                }
            } else if let Some(node) = self.nodes.iter().find(|node| node.id.as_str() == token) {
                add(&mut chosen, &node.id);
            } else {
                for node in &self.nodes {
                    if token == "_all"
                        || wildcard_match(token, &node.name)
                        || wildcard_match(token, host_of(&node.data_addr))
                    {
                        add(&mut chosen, &node.id);
                    }
                }
                if let Some((name, value)) = token.split_once(':') {
                    self.apply_role_or_attribute(&mut chosen, name, value);
                }
            }
        }
        self.nodes
            .iter()
            .filter(|node| chosen.contains(&node.id))
            .cloned()
            .collect()
    }

    fn apply_role_or_attribute(&self, chosen: &mut Vec<NodeId>, name: &str, value: &str) {
        let enable = value != "false";
        let role = match name {
            "master" | "cluster_manager" => Some("cluster_manager"),
            "data" | "ingest" => Some(name),
            _ => None,
        };
        let has_role = |node: &ClusterNode, role: &str| match role {
            "data" => node.is_data(),
            other => node.roles.iter().any(|r| r == other),
        };
        if name == "coordinating_only" {
            self.toggle(chosen, enable, |node| node.roles.is_empty());
        } else if let Some(role) = role {
            self.toggle(chosen, enable, |node| has_role(node, role));
        } else {
            self.toggle(chosen, enable, |node| {
                node.roles.iter().any(|r| r == name)
                    && !matches!(
                        name,
                        "data" | "ingest" | "cluster_manager" | "remote_cluster_client"
                    )
            });
            for node in &self.nodes {
                if node
                    .attributes
                    .iter()
                    .any(|(key, val)| wildcard_match(name, key) && wildcard_match(value, val))
                    && !chosen.contains(&node.id)
                {
                    chosen.push(node.id.clone());
                }
            }
        }
    }

    fn toggle(
        &self,
        chosen: &mut Vec<NodeId>,
        enable: bool,
        matches: impl Fn(&ClusterNode) -> bool,
    ) {
        for node in &self.nodes {
            if !matches(node) {
                continue;
            }
            if enable {
                if !chosen.contains(&node.id) {
                    chosen.push(node.id.clone());
                }
            } else {
                chosen.retain(|id| id != &node.id);
            }
        }
    }
}

fn primary_is_initializing(
    node: Option<&ClusterNode>,
    report: Option<&crate::cluster_service::PrimaryOpenReport>,
    uuid: IndexUuid,
    unit: u32,
) -> bool {
    let Some(node) = node else {
        return false;
    };
    let Some(report) = report else {
        return false;
    };
    let Some(unopened) = report.unopened.as_ref() else {
        return false;
    };
    if node.process_id.is_empty() {
        return false;
    }
    if report.process_id != node.process_id {
        return true;
    }
    // When `report.truncated` is true, only units that fit in `unopened` are reported as
    // Initializing; unlisted (including newly created) indices stay Started so index creation is
    // never delayed or returned with `shards_acknowledged: false`.
    unopened
        .get(&uuid)
        .is_some_and(|units| units.binary_search(&unit).is_ok())
}

fn implied_routing(
    uuid: IndexUuid,
    shards: u32,
    replicas: u32,
    local: &NodeId,
    primary_placed: &dyn Fn(u32) -> bool,
) -> Vec<ShardRouting> {
    let mut routing = Vec::with_capacity(shards as usize * (replicas as usize + 1));
    for shard in 0..shards {
        let placed = primary_placed(shard);
        routing.push(ShardRouting {
            index_uuid: uuid,
            shard_id: ShardId::new(shard),
            primary: true,
            node_id: placed.then(|| local.clone()),
            state: if placed {
                ShardState::Started
            } else {
                ShardState::Unassigned
            },
            primary_term: if placed {
                PrimaryTerm::INITIAL
            } else {
                PrimaryTerm::UNASSIGNED
            },
        });
        for _ in 0..replicas {
            routing.push(ShardRouting {
                index_uuid: uuid,
                shard_id: ShardId::new(shard),
                primary: false,
                node_id: None,
                state: ShardState::Unassigned,
                primary_term: PrimaryTerm::UNASSIGNED,
            });
        }
    }
    routing
}

/// Host part of a `host:port` address.
pub(crate) fn host_of(addr: &str) -> &str {
    let host = addr.rsplit_once(':').map_or(addr, |(host, _)| host);
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host.is_empty() { "127.0.0.1" } else { host }
}

/// One letter per built-in role, sorted, `-` for a node without roles.
pub(crate) fn role_letters(node: &ClusterNode) -> String {
    let mut letters: Vec<char> = node
        .roles
        .iter()
        .filter_map(|role| match role.as_str() {
            "data" => Some('d'),
            "ingest" => Some('i'),
            "cluster_manager" => Some('m'),
            "remote_cluster_client" => Some('r'),
            "warm" => Some('w'),
            "search" => Some('s'),
            _ => None,
        })
        .collect();
    if letters.is_empty() {
        return "-".to_owned();
    }
    letters.sort_unstable();
    letters.into_iter().collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;

    use quorix_common::{ClusterStateDelta, IndexMapping, IndexSettings};

    use super::*;

    pub(crate) fn node(id: &str, name: &str, roles: &[&str], port: u16) -> ClusterNode {
        let id = NodeId::new(id).unwrap();
        ClusterNode {
            raft_id: ClusterNode::raft_id_for(&id),
            id,
            name: name.to_owned(),
            control_addr: format!("10.0.0.{port}:9301"),
            data_addr: format!("10.0.0.{port}:9300"),
            http_addr: format!("10.0.0.{port}:9200"),
            roles: roles.iter().map(|r| (*r).to_owned()).collect(),
            version: "3.10.1".to_owned(),
            attributes: BTreeMap::from([("zone".to_owned(), format!("z{port}"))]),
            present: true,
            placement_version: 0,
            process_id: String::new(),
        }
    }

    pub(crate) fn join(state: &ClusterState, node: ClusterNode) -> Arc<ClusterState> {
        Arc::new(
            state
                .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
                .unwrap()
                .next_state,
        )
    }

    pub(crate) fn create(state: &ClusterState, name: &str, replicas: u32) -> Arc<ClusterState> {
        let delta = ClusterStateDelta::CreateIndex {
            name: name.to_owned(),
            uuid: IndexUuid::from_bytes([name.len() as u8; 16]),
            settings: IndexSettings::new(2, replicas),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        };
        Arc::new(state.apply_delta_pure(delta).unwrap().next_state)
    }

    pub(crate) fn data_roles() -> [&'static str; 3] {
        ["cluster_manager", "data", "ingest"]
    }

    #[test]
    fn simple_match_handles_wildcards() {
        assert!(wildcard_match("node-*", "node-1"));
        assert!(wildcard_match("*-1", "node-1"));
        assert!(wildcard_match("n*e*1", "node-1"));
        assert!(!wildcard_match("node-2", "node-1"));
        assert!(wildcard_match("*", ""));
        assert!(!wildcard_match("a*b", "ab-c"));
    }

    #[test]
    fn primary_open_reports_drive_initializing_state_and_keep_old_nodes_started() {
        let mut n1 = node("n1", "n1", &data_roles(), 1);
        n1.process_id = "p1".to_owned();
        let base = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let state = join(&base, n1.clone());
        let state = create(&state, "logs", 0);
        let uuid = state.index_by_name("logs").expect("logs").uuid;
        let mk_view = |reports: &std::collections::BTreeMap<
            NodeId,
            crate::cluster_service::PrimaryOpenReport,
        >| {
            ClusterView::from_parts_with_reports(
                Arc::clone(&state),
                Arc::new(n1.clone()),
                Some(n1.id.clone()),
                None,
                reports,
            )
        };
        let mut reports = std::collections::BTreeMap::new();

        // Empty list: all primaries started and green.
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "p1".to_owned(),
                seq: 1,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        );
        let v = mk_view(&reports);
        assert_eq!(v.health(None).status, crate::cluster_health::Status::Green);

        // Listed unit: that primary is Initializing (red), sibling shard stays Started.
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "p1".to_owned(),
                seq: 2,
                unopened: Some(std::collections::BTreeMap::from([(uuid, vec![0])])),
                truncated: false,
            },
        );
        let v = mk_view(&reports);
        assert_eq!(v.health(None).status, crate::cluster_health::Status::Red);
        assert_eq!(v.health(None).counts.initializing, 1);

        // Older binary sending `None`: behaves as today (Started / green).
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "p1".to_owned(),
                seq: 3,
                unopened: None,
                truncated: false,
            },
        );
        assert_eq!(
            mk_view(&reports).health(None).status,
            crate::cluster_health::Status::Green
        );

        // Truncated list: packed units stay Initializing, unlisted/new indices stay Started so
        // creating new indices is never delayed or answered `shards_acknowledged: false`.
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "p1".to_owned(),
                seq: 4,
                unopened: Some(std::collections::BTreeMap::from([(uuid, vec![1])])),
                truncated: true,
            },
        );
        assert_eq!(mk_view(&reports).health(None).counts.initializing, 1);
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "p1".to_owned(),
                seq: 5,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: true,
            },
        );
        assert_eq!(
            mk_view(&reports).health(None).status,
            crate::cluster_health::Status::Green
        );

        // Mismatched process_id (node restarted, no report for new process yet): Initializing.
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "old-p0".to_owned(),
                seq: 9,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        );
        assert_eq!(mk_view(&reports).health(None).counts.initializing, 2);

        // Manager change with healthy reports stays green.
        reports.insert(
            n1.id.clone(),
            crate::cluster_service::PrimaryOpenReport {
                process_id: "p1".to_owned(),
                seq: 10,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        );
        let mut n2 = node("n2", "n2", &data_roles(), 1);
        n2.process_id = "p2".to_owned();
        let state_with_n2 = join(&state, n2.clone());
        let other_mgr = ClusterView::from_parts_with_reports(
            state_with_n2,
            Arc::new(n1.clone()),
            Some(n2.id),
            None,
            &reports,
        );
        assert_eq!(
            other_mgr.health(None).status,
            crate::cluster_health::Status::Green
        );
    }

    #[test]
    fn roles_become_sorted_letters() {
        let n = node("a", "a", &["cluster_manager", "data", "ingest"], 1);
        assert_eq!(role_letters(&n), "dim");
        let n = node("a", "a", &[], 1);
        assert_eq!(role_letters(&n), "-");
    }

    #[test]
    fn unregistered_engine_is_one_node_holding_all_primaries() {
        let state = create_unregistered("logs", 1);
        let local = Arc::new(node("n1", "n1", &data_roles(), 1));
        let view = ClusterView::from_parts(state, Arc::clone(&local), Some(local.id.clone()));
        assert_eq!(view.nodes().len(), 1);
        let index = view.index("logs").unwrap();
        assert_eq!(index.routing.len(), 4);
        assert_eq!(
            index
                .routing
                .iter()
                .filter(|r| r.primary && r.state == ShardState::Started)
                .count(),
            2
        );
        assert_eq!(
            index
                .routing
                .iter()
                .filter(|r| r.state == ShardState::Unassigned)
                .count(),
            2
        );
    }

    fn create_unregistered(name: &str, replicas: u32) -> Arc<ClusterState> {
        create(
            &ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test"),
            name,
            replicas,
        )
    }

    #[test]
    fn node_filters_follow_opensearch() {
        let mut state = Arc::new(ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test"));
        for (i, name) in ["alpha", "beta", "gamma"].iter().enumerate() {
            let roles: &[&str] = if i == 2 {
                &["data"]
            } else {
                &["cluster_manager", "data"]
            };
            state = join(
                &state,
                node(&format!("id-{name}"), name, roles, 1 + i as u16),
            );
        }
        let local = Arc::clone(state.node(&NodeId::new("id-beta").unwrap()).unwrap());
        let view = ClusterView::from_parts(state, local, Some(NodeId::new("id-alpha").unwrap()));
        let names = |filter: &str| -> Vec<String> {
            view.resolve_nodes(Some(filter))
                .iter()
                .map(|n| n.name.clone())
                .collect()
        };
        assert_eq!(names("_local"), ["beta"]);
        assert_eq!(names("_cluster_manager"), ["alpha"]);
        assert_eq!(names("_master"), ["alpha"]);
        assert_eq!(names("_all").len(), 3);
        assert_eq!(names("id-gamma"), ["gamma"]);
        assert_eq!(names("al*,gam*"), ["alpha", "gamma"]);
        assert_eq!(names("10.0.0.2"), ["beta"]);
        assert_eq!(names("cluster_manager:true"), ["alpha", "beta"]);
        assert_eq!(names("_all,master:false"), ["gamma"]);
        assert_eq!(names("zone:z3"), ["gamma"]);
        assert!(names("nobody").is_empty());
        assert_eq!(view.resolve_nodes(None).len(), 3);
    }
}
