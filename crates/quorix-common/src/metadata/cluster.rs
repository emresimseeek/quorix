//! Cluster membership and index copy placement.
//!
//! Every function here is a pure function of the previous state and the delta, so all replicas
//! of the state compute the same result. Nothing iterates a hash map in an order that can change
//! a result: indices are visited in UUID order and ties are broken by position in
//! `data_order`, then by node id.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::state::{
    ApplyOutcome, ClusterState, ClusterStateDelta, IndexMapping, IndexMetadata, IndexSettings,
    ShardRouting, ShardState, StateTransition, sort_shards_canonically,
};
use crate::CoarseMap;
use crate::error::{QuorixError, QuorixResult};
use crate::ids::{IndexUuid, NodeId, PrimaryTerm, ShardId};

/// Upper bound of known nodes in one cluster state.
pub const MAX_CLUSTER_NODES: usize = 4_096;
const MAX_TEXT_LEN: usize = 1_024;
const MAX_ROLES: usize = 32;
const MAX_ATTRIBUTES: usize = 64;

/// One node that is or was part of the cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterNode {
    /// Stable node identifier (random, stored by the node).
    pub id: NodeId,
    /// Identifier of the node inside Raft (hash of `id`, never `1..n`).
    pub raft_id: u64,
    /// Human-readable node name.
    pub name: String,
    /// `host:port` of the control plane (Raft, pings).
    pub control_addr: String,
    /// `host:port` of the bulk plane (replication, recovery).
    pub data_addr: String,
    /// `host:port` of the HTTP server.
    pub http_addr: String,
    /// Node roles (`data`, `cluster_manager`, `ingest`, ...).
    pub roles: Vec<String>,
    /// Software version of the node.
    pub version: String,
    /// Free-form node attributes.
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
    /// `false` while the node is known but not connected.
    pub present: bool,
}

impl ClusterNode {
    /// Raft identifier of a node: the xxh3-64 hash of its id (never `0`).
    #[must_use]
    pub fn raft_id_for(id: &NodeId) -> u64 {
        match xxhash_rust::xxh3::xxh3_64(id.as_str().as_bytes()) {
            0 => 1,
            hash => hash,
        }
    }

    /// Returns `true` when the node holds index copies (`data` or `data_*` role).
    #[must_use]
    pub fn is_data(&self) -> bool {
        self.roles
            .iter()
            .any(|role| role == "data" || role.starts_with("data_"))
    }

    fn validate(&self) -> QuorixResult<()> {
        let bad = |reason: String| Err(QuorixError::IllegalArgument { reason });
        if self.raft_id == 0 {
            return bad(format!("node [{}] has raft_id 0", self.id));
        }
        for (label, text) in [
            ("name", &self.name),
            ("control_addr", &self.control_addr),
            ("data_addr", &self.data_addr),
            ("http_addr", &self.http_addr),
            ("version", &self.version),
        ] {
            if text.len() > MAX_TEXT_LEN {
                return bad(format!("node [{}] {label} is too long", self.id));
            }
        }
        if self.id.as_str().len() > MAX_TEXT_LEN {
            return bad("node id is too long".to_owned());
        }
        if self.roles.len() > MAX_ROLES || self.roles.iter().any(|r| r.len() > MAX_TEXT_LEN) {
            return bad(format!("node [{}] has too many or too long roles", self.id));
        }
        if self.attributes.len() > MAX_ATTRIBUTES
            || self
                .attributes
                .iter()
                .any(|(k, v)| k.len() > MAX_TEXT_LEN || v.len() > MAX_TEXT_LEN)
        {
            return bad(format!(
                "node [{}] has too many or too long attributes",
                self.id
            ));
        }
        Ok(())
    }
}

/// Where the copies of one index live. Part of [`IndexMetadata`].
///
/// `in_sync` contains the primary when there is one. When the last in-sync node leaves,
/// `primary` becomes `None` and `in_sync` keeps that node (red index); only a node in this list
/// may become primary again.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexAllocation {
    /// Raises by one whenever a node becomes primary.
    pub primary_term: u64,
    /// Node holding the primary copy.
    pub primary: Option<NodeId>,
    /// Nodes whose copy has every acknowledged operation.
    pub in_sync: Vec<NodeId>,
    /// Wanted nodes that are fetching their copy from the primary.
    pub recovering: Vec<NodeId>,
}

impl IndexAllocation {
    /// Returns `true` when `node` holds an in-sync copy.
    #[must_use]
    pub fn is_in_sync(&self, node: &NodeId) -> bool {
        self.in_sync.contains(node)
    }

    /// Iterates in-sync copies, then recovering ones.
    pub fn copies(&self) -> impl Iterator<Item = &NodeId> {
        self.in_sync.iter().chain(self.recovering.iter())
    }
}

/// Primary counts and node facts used while placing copies.
pub(crate) struct Placement<'a> {
    nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
    order: &'a [NodeId],
    load: BTreeMap<NodeId, usize>,
}

impl<'a> Placement<'a> {
    pub(crate) fn new(
        nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &'a [NodeId],
        indices: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> Self {
        // With fewer than two candidates the load never decides anything.
        let mut load: BTreeMap<NodeId, usize> = BTreeMap::new();
        if order.len() > 1 {
            for meta in indices.values() {
                if let Some(primary) = &meta.allocation.primary {
                    *load.entry(primary.clone()).or_insert(0) += 1;
                }
            }
        }
        Self { nodes, order, load }
    }

    fn present(&self, node: &NodeId) -> bool {
        self.nodes.get(node).is_some_and(|n| n.present)
    }

    fn rank(&self, node: &NodeId) -> usize {
        self.order
            .iter()
            .position(|n| n == node)
            .unwrap_or(usize::MAX)
    }

    /// Present candidate with the fewest primaries; ties by order, then id.
    fn pick<'n>(&self, candidates: impl Iterator<Item = &'n NodeId>) -> Option<NodeId> {
        candidates
            .filter(|n| self.present(n))
            .min_by_key(|n| {
                (
                    self.load.get(*n).copied().unwrap_or(0),
                    self.rank(n),
                    (*n).clone(),
                )
            })
            .cloned()
    }

    fn move_primary(&mut self, from: Option<&NodeId>, to: Option<&NodeId>) {
        if from == to {
            return;
        }
        if let Some(from) = from
            && let Some(count) = self.load.get_mut(from)
        {
            *count = count.saturating_sub(1);
        }
        if let Some(to) = to {
            *self.load.entry(to.clone()).or_insert(0) += 1;
        }
    }

    /// Computes the allocation an index should have after any change.
    pub(crate) fn reconcile(&mut self, cur: &IndexAllocation, replicas: u32) -> IndexAllocation {
        let want_n = (replicas as usize).saturating_add(1);
        let fresh = cur.in_sync.is_empty();
        let wanted: Vec<NodeId> = if fresh {
            self.order
                .iter()
                .filter(|n| self.present(n))
                .take(want_n)
                .cloned()
                .collect()
        } else {
            self.order.iter().take(want_n).cloned().collect()
        };

        let mut term = cur.primary_term;
        let mut primary = cur.primary.clone();
        let mut in_sync = cur.in_sync.clone();

        if primary.is_none() {
            let pick = if fresh {
                self.pick(wanted.iter())
            } else {
                self.pick(in_sync.iter())
            };
            if let Some(pick) = pick {
                term = term.saturating_add(1);
                if fresh {
                    in_sync = vec![pick.clone()];
                }
                self.move_primary(None, Some(&pick));
                primary = Some(pick);
            }
        }

        // Once every wanted node is in sync, copies that are no longer wanted go away and a
        // primary outside the wanted set hands over to a wanted node.
        if !wanted.is_empty() && wanted.iter().all(|n| in_sync.contains(n)) {
            if let Some(current) = primary.clone()
                && !wanted.contains(&current)
                && let Some(next) = self.pick(wanted.iter())
            {
                term = term.saturating_add(1);
                self.move_primary(Some(&current), Some(&next));
                primary = Some(next);
            }
            in_sync.retain(|n| wanted.contains(n));
        }

        let recovering = wanted
            .iter()
            .filter(|n| self.present(n) && !in_sync.contains(n))
            .cloned()
            .collect();
        IndexAllocation {
            primary_term: term,
            primary,
            in_sync,
            recovering,
        }
    }

    /// Applies the departure of `node` (already marked absent) to one allocation.
    pub(crate) fn node_left(&mut self, cur: &IndexAllocation, node: &NodeId) -> IndexAllocation {
        let mut next = cur.clone();
        next.recovering.retain(|n| n != node);
        if !next.in_sync.contains(node) {
            return next;
        }
        let survivors: Vec<NodeId> = next
            .in_sync
            .iter()
            .filter(|n| *n != node && self.present(n))
            .cloned()
            .collect();
        if survivors.is_empty() {
            if next.primary.as_ref() == Some(node) {
                self.move_primary(Some(node), None);
                next.primary = None;
            }
            return next;
        }
        next.in_sync.retain(|n| n != node);
        if next.primary.as_ref() == Some(node)
            && let Some(pick) = self.pick(survivors.iter())
        {
            self.move_primary(Some(node), Some(&pick));
            next.primary = Some(pick);
            next.primary_term = next.primary_term.saturating_add(1);
        }
        next
    }
}

/// Builds the routing entries of an index from its allocation.
pub(crate) fn derive_shards(
    uuid: IndexUuid,
    settings: &IndexSettings,
    alloc: &IndexAllocation,
) -> Vec<ShardRouting> {
    let replicas = settings.number_of_replicas as usize;
    let term = PrimaryTerm::new(alloc.primary_term);
    // Without a primary the in-sync copies are on absent nodes and nothing can recover from them.
    let mut sources: Vec<(&NodeId, ShardState)> = match &alloc.primary {
        None => Vec::new(),
        Some(primary) => alloc
            .in_sync
            .iter()
            .filter(|n| *n != primary)
            .map(|n| (n, ShardState::Started))
            .chain(
                alloc
                    .recovering
                    .iter()
                    .map(|n| (n, ShardState::Initializing)),
            )
            .collect(),
    };
    sources.truncate(replicas);

    let per_shard = replicas.saturating_add(1);
    let mut shards =
        Vec::with_capacity((settings.number_of_shards as usize).saturating_mul(per_shard));
    for shard_idx in 0..settings.number_of_shards {
        let shard_id = ShardId::new(shard_idx);
        shards.push(match &alloc.primary {
            Some(node) => ShardRouting {
                index_uuid: uuid,
                shard_id,
                primary: true,
                node_id: Some(node.clone()),
                state: ShardState::Started,
                primary_term: term,
            },
            None => unassigned(uuid, shard_id, true),
        });
        for slot in 0..replicas {
            shards.push(match sources.get(slot) {
                Some((node, state)) => ShardRouting {
                    index_uuid: uuid,
                    shard_id,
                    primary: false,
                    node_id: Some((*node).clone()),
                    state: *state,
                    primary_term: term,
                },
                None => unassigned(uuid, shard_id, false),
            });
        }
    }
    sort_shards_canonically(&mut shards);
    shards
}

fn unassigned(index_uuid: IndexUuid, shard_id: ShardId, primary: bool) -> ShardRouting {
    ShardRouting {
        index_uuid,
        shard_id,
        primary,
        node_id: None,
        state: ShardState::Unassigned,
        primary_term: PrimaryTerm::UNASSIGNED,
    }
}

fn with_allocation(meta: &IndexMetadata, allocation: IndexAllocation) -> Arc<IndexMetadata> {
    let shards = derive_shards(meta.uuid, &meta.settings, &allocation);
    Arc::new(IndexMetadata {
        uuid: meta.uuid,
        name: meta.name.clone(),
        settings: meta.settings.clone(),
        mapping: meta.mapping.clone(),
        shards: Arc::from(shards.as_slice()),
        allocation,
    })
}

impl ClusterState {
    /// Looks up a known node.
    #[must_use]
    pub fn node(&self, id: &NodeId) -> Option<&Arc<ClusterNode>> {
        self.nodes.get(id)
    }

    /// Looks up a known node by its Raft identifier.
    #[must_use]
    pub fn node_by_raft_id(&self, raft_id: u64) -> Option<&Arc<ClusterNode>> {
        self.nodes.values().find(|n| n.raft_id == raft_id)
    }

    /// Computes the allocation of an index that is created now.
    pub(crate) fn allocate_new(&self, settings: &IndexSettings) -> IndexAllocation {
        if self.data_order.is_empty() {
            return IndexAllocation::default();
        }
        Placement::new(&self.nodes, &self.data_order, &self.indices)
            .reconcile(&IndexAllocation::default(), settings.number_of_replicas)
    }

    /// Indices sorted by UUID, the only order in which placement may visit them.
    fn indices_in_order(&self) -> Vec<&Arc<IndexMetadata>> {
        let mut all: Vec<&Arc<IndexMetadata>> = self.indices.values().collect();
        all.sort_by_key(|m| m.uuid);
        all
    }

    /// Re-places every index; returns the new index map when anything changed.
    fn reconcile_all(
        &self,
        nodes: &BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &[NodeId],
    ) -> Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> {
        let mut placement = Placement::new(nodes, order, &self.indices);
        let mut next: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for meta in self.indices_in_order() {
            let alloc = placement.reconcile(&meta.allocation, meta.settings.number_of_replicas);
            if alloc != meta.allocation {
                next.get_or_insert_with(|| (*self.indices).clone())
                    .insert(meta.uuid, with_allocation(meta, alloc));
            }
        }
        next
    }

    fn membership_transition(
        &self,
        nodes: BTreeMap<NodeId, Arc<ClusterNode>>,
        order: Vec<NodeId>,
        indices: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>>,
        delta: ClusterStateDelta,
    ) -> QuorixResult<StateTransition> {
        if indices.is_none() && *self.nodes == nodes && *self.data_order == order {
            return Ok(self.unchanged_transition(delta));
        }
        let version = self.next_state_version()?;
        let next_state = ClusterState {
            state_version: version,
            nodes: Arc::new(nodes),
            data_order: Arc::new(order),
            indices: indices.map_or_else(|| Arc::clone(&self.indices), Arc::new),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state, delta))
    }

    pub(crate) fn changed_transition(
        &self,
        next_state: ClusterState,
        canonical_delta: ClusterStateDelta,
    ) -> StateTransition {
        let outcome = ApplyOutcome {
            state_version: next_state.state_version,
            mapping_version: None,
            security_epoch: next_state.security_epoch,
            rejected_groups: Vec::new(),
        };
        StateTransition {
            next_state,
            canonical_delta,
            outcome,
            mutated: true,
        }
    }

    pub(crate) fn unchanged_transition(&self, delta: ClusterStateDelta) -> StateTransition {
        StateTransition {
            next_state: self.clone(),
            canonical_delta: delta,
            outcome: ApplyOutcome {
                state_version: self.state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: false,
        }
    }

    pub(super) fn apply_node_joined(&self, mut node: ClusterNode) -> QuorixResult<StateTransition> {
        node.validate()?;
        node.present = true;
        if let Some(known) = self.nodes.get(&node.id) {
            if known.raft_id != node.raft_id {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("node [{}] cannot change its raft_id", node.id),
                });
            }
        } else if self.nodes.len() >= MAX_CLUSTER_NODES {
            return Err(QuorixError::IllegalArgument {
                reason: format!("cluster already knows {MAX_CLUSTER_NODES} nodes"),
            });
        }
        if let Some(other) = self
            .nodes
            .values()
            .find(|n| n.raft_id == node.raft_id && n.id != node.id)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "raft_id {} of node [{}] is already used by node [{}]",
                    node.raft_id, node.id, other.id
                ),
            });
        }

        let mut nodes = (*self.nodes).clone();
        let mut order = (*self.data_order).clone();
        if node.is_data() && !order.contains(&node.id) {
            order.push(node.id.clone());
        }
        nodes.insert(node.id.clone(), Arc::new(node.clone()));
        let indices = self.reconcile_all(&nodes, &order);
        self.membership_transition(
            nodes,
            order,
            indices,
            ClusterStateDelta::NodeJoined { node },
        )
    }

    pub(super) fn apply_node_left(&self, node_id: NodeId) -> QuorixResult<StateTransition> {
        let Some(known) = self.nodes.get(&node_id) else {
            return Err(unknown_node(&node_id));
        };
        let delta = ClusterStateDelta::NodeLeft {
            node_id: node_id.clone(),
        };
        if !known.present {
            return Ok(self.unchanged_transition(delta));
        }
        let mut nodes = (*self.nodes).clone();
        let mut gone = (**known).clone();
        gone.present = false;
        nodes.insert(node_id.clone(), Arc::new(gone));

        let mut placement = Placement::new(&nodes, &self.data_order, &self.indices);
        let mut next: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for meta in self.indices_in_order() {
            let alloc = placement.node_left(&meta.allocation, &node_id);
            if alloc != meta.allocation {
                next.get_or_insert_with(|| (*self.indices).clone())
                    .insert(meta.uuid, with_allocation(meta, alloc));
            }
        }
        self.membership_transition(nodes, (*self.data_order).clone(), next, delta)
    }

    pub(super) fn apply_node_released(&self, node_id: NodeId) -> QuorixResult<StateTransition> {
        let delta = ClusterStateDelta::NodeReleased {
            node_id: node_id.clone(),
        };
        let Some(known) = self.nodes.get(&node_id) else {
            // Already released (the same delta sent again).
            return Ok(self.unchanged_transition(delta));
        };
        if known.present {
            return Err(QuorixError::IllegalArgument {
                reason: format!("node [{node_id}] is present and cannot be released"),
            });
        }
        let order: Vec<NodeId> = self
            .data_order
            .iter()
            .filter(|n| **n != node_id)
            .cloned()
            .collect();
        let mut nodes = (*self.nodes).clone();
        nodes.remove(&node_id);

        // Drop the node from every index; an index with no other in-sync copy blocks the release.
        let mut placement = Placement::new(&self.nodes, &self.data_order, &self.indices);
        let mut stripped: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for meta in self.indices_in_order() {
            let alloc = placement.node_left(&meta.allocation, &node_id);
            if alloc.in_sync.contains(&node_id) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "node [{node_id}] holds the only in-sync copy of index [{}]",
                        meta.name
                    ),
                });
            }
            if alloc != meta.allocation {
                stripped
                    .get_or_insert_with(|| (*self.indices).clone())
                    .insert(meta.uuid, with_allocation(meta, alloc));
            }
        }
        let base = ClusterState {
            indices: stripped.map_or_else(|| Arc::clone(&self.indices), Arc::new),
            ..self.clone()
        };
        let indices = match base.reconcile_all(&nodes, &order) {
            Some(replaced) => Some(replaced),
            None if Arc::ptr_eq(&base.indices, &self.indices) => None,
            None => Some((*base.indices).clone()),
        };
        self.membership_transition(nodes, order, indices, delta)
    }

    pub(super) fn apply_copy_event(
        &self,
        index_uuid: IndexUuid,
        node_id: NodeId,
        primary_term: u64,
        started: bool,
    ) -> QuorixResult<StateTransition> {
        let delta = if started {
            ClusterStateDelta::CopyStarted {
                index_uuid,
                node_id: node_id.clone(),
                primary_term,
            }
        } else {
            ClusterStateDelta::CopyFailed {
                index_uuid,
                node_id: node_id.clone(),
                primary_term,
            }
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(QuorixError::IndexNotFound {
                index: index_uuid.to_string(),
                index_uuid: Some(index_uuid.to_string()),
            });
        };
        let conflict = |reason: String| QuorixError::VersionConflict {
            index: meta.name.clone(),
            index_uuid: Some(index_uuid.to_string()),
            shard: None,
            reason,
        };
        let alloc = &meta.allocation;
        if primary_term != alloc.primary_term {
            return Err(conflict(format!(
                "primary term {primary_term} of node [{node_id}] is not the current term {}",
                alloc.primary_term
            )));
        }

        let mut next = alloc.clone();
        if started {
            if alloc.in_sync.contains(&node_id) {
                return Ok(self.unchanged_transition(delta));
            }
            if alloc.primary.is_none() {
                return Err(conflict("index has no primary".to_owned()));
            }
            if !alloc.recovering.contains(&node_id) {
                return Err(conflict(format!("node [{node_id}] is not recovering")));
            }
            next.recovering.retain(|n| *n != node_id);
            next.in_sync.push(node_id);
        } else {
            if alloc.primary.as_ref() == Some(&node_id) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("the primary of index [{}] cannot be failed", meta.name),
                });
            }
            if !alloc.in_sync.contains(&node_id) {
                return Ok(self.unchanged_transition(delta));
            }
            if alloc.in_sync.len() == 1 {
                return Err(conflict(
                    "the last in-sync copy cannot be failed".to_owned(),
                ));
            }
            next.in_sync.retain(|n| *n != node_id);
        }

        let mut placement = Placement::new(&self.nodes, &self.data_order, &self.indices);
        let next = placement.reconcile(&next, meta.settings.number_of_replicas);
        let mut indices = (*self.indices).clone();
        indices.insert(index_uuid, with_allocation(meta, next));
        let version = self.next_state_version()?;
        let next_state = ClusterState {
            state_version: version,
            indices: Arc::new(indices),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state, delta))
    }

    /// Builds the metadata of a new index with the allocation computed from this state.
    pub(crate) fn new_index_metadata(
        &self,
        uuid: IndexUuid,
        name: String,
        settings: IndexSettings,
        mapping: IndexMapping,
    ) -> Arc<IndexMetadata> {
        let allocation = self.allocate_new(&settings);
        let shards = derive_shards(uuid, &settings, &allocation);
        Arc::new(IndexMetadata {
            uuid,
            name,
            settings,
            mapping,
            shards: Arc::from(shards.as_slice()),
            allocation,
        })
    }

    /// Re-places one index after its replica count changed.
    pub(crate) fn replan_replicas(
        &self,
        meta: &IndexMetadata,
        settings: IndexSettings,
    ) -> (IndexAllocation, Vec<ShardRouting>) {
        let allocation = if self.data_order.is_empty() {
            meta.allocation.clone()
        } else {
            Placement::new(&self.nodes, &self.data_order, &self.indices)
                .reconcile(&meta.allocation, settings.number_of_replicas)
        };
        let shards = derive_shards(meta.uuid, &settings, &allocation);
        (allocation, shards)
    }
}

fn unknown_node(node_id: &NodeId) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "node".to_owned(),
        resource_id: node_id.to_string(),
        reason: format!("no such node [{node_id}]"),
    }
}
