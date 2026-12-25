//! Cluster membership and index copy placement.
//!
//! Every function here is a pure function of the previous state and the delta, so all replicas
//! of the state compute the same result. Nothing iterates a hash map in an order that can change
//! a result: indices are visited in UUID order and ties are broken by position in
//! `data_order`, then by node id.

#![deny(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::allocation_rules::{
    ALLOW_REBALANCE, AUTO_EXPAND, AllocationSettings, AllowRebalance, CLUSTER_ENABLE,
    CLUSTER_PER_NODE, CLUSTER_PRIMARIES_PER_NODE, CLUSTER_REBALANCE_ENABLE, CONCURRENT_REBALANCE,
    Enable, FilterSet, INDEX_ENABLE, INDEX_PER_NODE, INDEX_PRIMARIES_PER_NODE,
    INDEX_REBALANCE_ENABLE, NodeFacts, RebalanceEnable, auto_expand_replicas, int_setting, lookup,
    parse_allow_rebalance, parse_enable, parse_rebalance_enable,
};
use super::legacy_placement::LegacyPlacement;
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
    /// Highest placement version the node knows, `0` for a node of 1.0.0.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub placement_version: u32,
    /// Random id of the running process, new at every start; empty for a node of 1.0.0.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub process_id: String,
}

/// The placement version this build knows: copies are spread over the nodes and a move is
/// finished by the primary.
pub const PLACEMENT_VERSION: u32 = 1;

pub(super) fn is_zero(value: &u32) -> bool {
    *value == 0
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
///
/// `wanted` holds the decision of the planner: the nodes that are meant to hold the copies. A
/// node that is away keeps its place in it until it is released, so an index moves only for a
/// reason. A copy that is moved has a node in `wanted` that is not yet in sync, and a node in
/// `in_sync` that is not in `wanted`; the old copy goes away once the new one is in sync.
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
    /// Nodes that are meant to hold a copy. Empty while the state has no placement version
    /// (then the first nodes of the join order hold them, as in 1.0.0).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wanted: Vec<NodeId>,
    /// Copies that are being moved. The old copy stays in sync until the primary has found the
    /// new one complete and committed `MoveFinished`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub moves: Vec<CopyMove>,
    /// Which listing of a recovering copy this is: the version of the state that listed it. A
    /// `CopyStarted` names it, so a late one of an earlier recovery is refused.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub recovery_ids: BTreeMap<NodeId, u64>,
    /// The node each copy was fetched from, for the recovery reports.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub copied_from: BTreeMap<NodeId, NodeId>,
}

/// One copy of an index on its way from a node to another.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyMove {
    /// Node that holds the copy that goes away.
    pub from: NodeId,
    /// Node that gets the copy.
    pub to: NodeId,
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

    /// Returns `true` while a copy moves.
    #[must_use]
    pub fn is_moving(&self) -> bool {
        !self.moves.is_empty()
    }

    /// The copies that are being moved, as `(old node, new node)`.
    #[must_use]
    pub fn moves(&self) -> Vec<(&NodeId, &NodeId)> {
        self.moves.iter().map(|m| (&m.from, &m.to)).collect()
    }

    /// Gives the place of `old` to `new`. A copy that is in sync on `old` is moved: it stays
    /// until the move is finished. Giving a place back ends the move.
    pub(super) fn redirect(&mut self, old: &NodeId, new: &NodeId) {
        let Some(place) = self.wanted.iter().position(|n| n == old) else {
            return;
        };
        self.wanted[place] = new.clone();
        if let Some(at) = self.moves.iter().position(|m| m.to == *old) {
            if self.moves[at].from == *new {
                self.moves.remove(at);
            } else {
                self.moves[at].to = new.clone();
            }
        } else if self.in_sync.contains(old) {
            self.moves.push(CopyMove {
                from: old.clone(),
                to: new.clone(),
            });
        }
    }

    /// Drops moves that have nothing left to move.
    fn prune_moves(&mut self) {
        let Self {
            wanted,
            moves,
            in_sync,
            ..
        } = self;
        moves.retain(|m| {
            wanted.contains(&m.to) && in_sync.contains(&m.from) && !wanted.contains(&m.from)
        });
    }
}

/// What the planner needs to know about one index.
pub(crate) struct Subject {
    pub(crate) shards: u32,
    /// Replicas the index wants, after `auto_expand_replicas`.
    pub(crate) replicas: u32,
    /// Replicas of the stored metadata, for a state without `wanted`.
    stored_replicas: u32,
    filters: FilterSet,
    enable: Enable,
    rebalance: RebalanceEnable,
    index_total: i64,
    index_primaries: i64,
}

/// The settings of the cluster that the planner reads.
struct Rules {
    /// Rules apply only when there are at least two data nodes; a lone node is judged by the
    /// ledger of the HTTP layer, which knows single shards.
    strict: bool,
    filters: FilterSet,
    enable: Enable,
    rebalance: RebalanceEnable,
    allow: AllowRebalance,
    concurrent: i64,
    total: i64,
    primaries: i64,
}

impl Rules {
    fn read(settings: &AllocationSettings, strict: bool) -> Self {
        Self {
            strict,
            filters: FilterSet::of_cluster(settings),
            enable: settings
                .get(CLUSTER_ENABLE)
                .map_or(Enable::All, parse_enable),
            rebalance: settings
                .get(CLUSTER_REBALANCE_ENABLE)
                .map_or(RebalanceEnable::All, parse_rebalance_enable),
            allow: settings
                .get(ALLOW_REBALANCE)
                .map_or(AllowRebalance::IndicesAllActive, parse_allow_rebalance),
            concurrent: settings
                .get(CONCURRENT_REBALANCE)
                .and_then(|t| t.trim().parse::<i64>().ok())
                .unwrap_or(2),
            total: settings.int(CLUSTER_PER_NODE),
            primaries: settings.int(CLUSTER_PRIMARIES_PER_NODE),
        }
    }
}

/// An index with the allocation the planner is working on.
pub(crate) struct Work {
    meta: Arc<IndexMetadata>,
    subject: Subject,
    alloc: IndexAllocation,
}

/// Most copies that one run of the planner starts to move.
const MAX_MOVES_PER_RUN: usize = 1_024;

/// Counts of copies and primaries per node, and the rules of the cluster, used while placing.
pub(crate) struct Placement<'a> {
    nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
    order: &'a [NodeId],
    rank: BTreeMap<&'a NodeId, usize>,
    rules: Rules,
    facts: BTreeMap<NodeId, NodeFacts>,
    primaries: BTreeMap<NodeId, i64>,
    copies: BTreeMap<NodeId, i64>,
    shards: BTreeMap<NodeId, i64>,
    primary_shards: BTreeMap<NodeId, i64>,
}

fn count(map: &BTreeMap<NodeId, i64>, node: &NodeId) -> i64 {
    map.get(node).copied().unwrap_or(0)
}

fn bump(map: &mut BTreeMap<NodeId, i64>, node: &NodeId, by: i64) {
    // The key is only copied for a new node: this runs for every copy of every index.
    match map.get_mut(node) {
        Some(count) => *count += by,
        None => {
            map.insert(node.clone(), by);
        }
    }
}

impl<'a> Placement<'a> {
    pub(crate) fn new(
        settings: &AllocationSettings,
        nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &'a [NodeId],
        indices: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> Self {
        let strict = nodes.values().filter(|n| n.is_data()).count() >= 2;
        let mut placement = Self {
            nodes,
            order,
            rank: order.iter().enumerate().map(|(i, n)| (n, i)).collect(),
            rules: Rules::read(settings, strict),
            facts: nodes
                .iter()
                .filter(|(_, n)| n.is_data())
                .map(|(id, n)| (id.clone(), NodeFacts::of(n)))
                .collect(),
            primaries: BTreeMap::new(),
            copies: BTreeMap::new(),
            shards: BTreeMap::new(),
            primary_shards: BTreeMap::new(),
        };
        for meta in indices.values() {
            let wanted =
                placement.counted_wanted(&meta.allocation, meta.settings.number_of_replicas);
            placement.account(
                meta.settings.number_of_shards,
                &wanted,
                meta.allocation.primary.as_ref(),
                1,
            );
        }
        placement
    }

    fn present(&self, node: &NodeId) -> bool {
        self.nodes.get(node).is_some_and(|n| n.present)
    }

    fn present_data(&self, node: &NodeId) -> bool {
        self.nodes
            .get(node)
            .is_some_and(|n| n.present && n.is_data())
    }

    fn rank(&self, node: &NodeId) -> usize {
        self.rank.get(node).copied().unwrap_or(usize::MAX)
    }

    /// The nodes of an allocation that are counted as holding a copy.
    fn counted_wanted<'w>(
        &self,
        alloc: &'w IndexAllocation,
        stored_replicas: u32,
    ) -> Cow<'w, [NodeId]>
    where
        'a: 'w,
    {
        if !alloc.wanted.is_empty() {
            return Cow::Borrowed(&alloc.wanted);
        }
        if alloc.in_sync.is_empty() {
            return Cow::Borrowed(&[]);
        }
        let order: &'a [NodeId] = self.order;
        let first = (stored_replicas as usize)
            .saturating_add(1)
            .min(order.len());
        Cow::Borrowed(&order[..first])
    }

    fn account(&mut self, shards: u32, wanted: &[NodeId], primary: Option<&NodeId>, sign: i64) {
        let shards = i64::from(shards) * sign;
        for node in wanted {
            bump(&mut self.copies, node, sign);
            bump(&mut self.shards, node, shards);
        }
        if let Some(primary) = primary {
            bump(&mut self.primaries, primary, sign);
            bump(&mut self.primary_shards, primary, shards);
        }
    }

    /// What the planner needs to know about an index with these settings.
    pub(crate) fn subject(
        &self,
        shards: u32,
        configured_replicas: u32,
        stored_replicas: u32,
        extra: &BTreeMap<String, String>,
    ) -> Subject {
        let filters = FilterSet::of_index(extra);
        let replicas = if lookup(extra, AUTO_EXPAND).is_some() {
            let matching = self
                .facts
                .values()
                .filter(|f| filters.allows(f) && self.rules.filters.allows(f))
                .count();
            auto_expand_replicas(extra, matching).unwrap_or(configured_replicas)
        } else {
            configured_replicas
        };
        let text = |key: &str| lookup(extra, key).map(String::as_str);
        Subject {
            shards,
            replicas,
            stored_replicas,
            filters,
            enable: text(INDEX_ENABLE).map_or(self.rules.enable, parse_enable),
            rebalance: text(INDEX_REBALANCE_ENABLE)
                .map_or(self.rules.rebalance, parse_rebalance_enable),
            index_total: int_setting(text(INDEX_PER_NODE)),
            index_primaries: int_setting(text(INDEX_PRIMARIES_PER_NODE)),
        }
    }

    pub(crate) fn subject_of(&self, meta: &IndexMetadata) -> Subject {
        self.subject(
            meta.settings.number_of_shards,
            meta.settings.number_of_replicas,
            meta.settings.number_of_replicas,
            &meta.settings.extra,
        )
    }

    /// Whether the node may hold a copy of the index: present, a data node and, with two data
    /// nodes or more, allowed by the filters and the limits.
    fn passes(&self, s: &Subject, node: &NodeId, primary: bool) -> bool {
        if !self.present_data(node) {
            return false;
        }
        if !self.rules.strict {
            return true;
        }
        let Some(facts) = self.facts.get(node) else {
            return false;
        };
        if !s.filters.allows(facts) || !self.rules.filters.allows(facts) {
            return false;
        }
        let shards = i64::from(s.shards);
        if s.index_total > 0 && shards > s.index_total {
            return false;
        }
        if primary && s.index_primaries > 0 && shards > s.index_primaries {
            return false;
        }
        if self.rules.total > 0 && count(&self.shards, node) + shards > self.rules.total {
            return false;
        }
        if primary
            && self.rules.primaries > 0
            && count(&self.primary_shards, node) + shards > self.rules.primaries
        {
            return false;
        }
        true
    }

    /// Whether the filters still let a copy stay on the node.
    fn can_remain(&self, s: &Subject, node: &NodeId) -> bool {
        !self.rules.strict
            || self
                .facts
                .get(node)
                .is_none_or(|f| s.filters.allows(f) && self.rules.filters.allows(f))
    }

    /// Whether the `enable` settings let a new copy start: `primary` for the copy that holds the
    /// primary, `new_index` for an index that never had one.
    fn allocation_enabled(&self, s: &Subject, primary: bool, new_index: bool) -> bool {
        if !self.rules.strict {
            return true;
        }
        match s.enable {
            Enable::All => true,
            Enable::None => false,
            Enable::Primaries => primary,
            Enable::NewPrimaries => primary && new_index,
        }
    }

    /// The best candidate by `key`, among those `ok` accepts.
    fn pick_by<'n, K: Ord>(
        &self,
        candidates: impl Iterator<Item = &'n NodeId>,
        ok: impl Fn(&NodeId) -> bool,
        key: impl Fn(&NodeId) -> K,
    ) -> Option<NodeId> {
        candidates
            .filter(|n| ok(n))
            .min_by_key(|n| (key(n), self.rank(n), (*n).clone()))
            .cloned()
    }

    /// Present candidate with the fewest primaries; ties by order, then id.
    fn pick<'n>(&self, candidates: impl Iterator<Item = &'n NodeId>) -> Option<NodeId> {
        self.pick_by(
            candidates,
            |n| self.present(n),
            |n| count(&self.primaries, n),
        )
    }

    /// Allowed node that holds the fewest copies and is not in `wanted`.
    fn least_loaded(&self, s: &Subject, wanted: &[NodeId], primary: bool) -> Option<NodeId> {
        self.pick_by(
            self.order.iter().filter(|n| !wanted.contains(n)),
            |n| self.passes(s, n, primary),
            |n| count(&self.copies, n),
        )
    }

    /// Drops the places that are not needed: places without a copy first, then the replicas on
    /// the fullest nodes; the primary stays.
    fn shrink(&self, wanted: &mut Vec<NodeId>, want_n: usize, cur: &IndexAllocation) {
        while wanted.len() > want_n {
            let victim = wanted
                .iter()
                .enumerate()
                .min_by_key(|(_, n)| {
                    (
                        u8::from(cur.in_sync.contains(*n)),
                        u8::from(cur.primary.as_ref() == Some(*n)),
                        std::cmp::Reverse(count(&self.copies, n)),
                        std::cmp::Reverse(self.rank(n)),
                    )
                })
                .map(|(i, _)| i);
            match victim {
                Some(i) => {
                    wanted.remove(i);
                }
                None => break,
            }
        }
    }

    /// Adds the least loaded allowed nodes until `want_n` places are chosen.
    fn fill(&self, s: &Subject, wanted: &mut Vec<NodeId>, want_n: usize) {
        while wanted.len() < want_n {
            match self.least_loaded(s, wanted, false) {
                Some(node) => wanted.push(node),
                None => break,
            }
        }
    }

    /// Moves a place off a node that the filters do not allow any more.
    fn evacuate(&self, s: &Subject, alloc: &mut IndexAllocation) {
        if !self.rules.strict {
            return;
        }
        for i in 0..alloc.wanted.len() {
            let node = alloc.wanted[i].clone();
            if !self.present(&node) || self.can_remain(s, &node) {
                continue;
            }
            let holds_primary = alloc.primary.as_ref() == Some(&node);
            if !self.allocation_enabled(s, holds_primary, false) {
                continue;
            }
            if let Some(target) = self.least_loaded(s, &alloc.wanted, holds_primary) {
                alloc.redirect(&node, &target);
            }
        }
    }

    /// The allocation an index should have after any change. The counts must not include the
    /// index itself.
    fn plan(&self, s: &Subject, cur: &IndexAllocation) -> IndexAllocation {
        let want_n = (s.replicas as usize).saturating_add(1);
        let fresh = cur.in_sync.is_empty();
        let mut wanted = if fresh {
            Vec::new()
        } else {
            self.counted_wanted(cur, s.stored_replicas).into_owned()
        };
        self.shrink(&mut wanted, want_n, cur);
        self.fill(s, &mut wanted, want_n);
        let mut next = cur.clone();
        next.wanted = wanted;
        if !fresh {
            self.evacuate(s, &mut next);
        }

        if next.primary.is_none() {
            let pick = if fresh {
                if self.allocation_enabled(s, true, true) {
                    self.pick_by(
                        next.wanted.iter(),
                        |n| self.passes(s, n, true),
                        |n| count(&self.primaries, n),
                    )
                } else {
                    None
                }
            } else if self.allocation_enabled(s, true, false) {
                self.pick(next.in_sync.iter())
            } else {
                None
            };
            if let Some(pick) = pick {
                next.primary_term = next.primary_term.saturating_add(1);
                if fresh {
                    next.in_sync = vec![pick.clone()];
                }
                next.primary = Some(pick);
            }
        }

        // The primary never changes here: a primary that is not wanted any more is moved, and
        // only `MoveFinished` hands over.
        if let Some(primary) = next.primary.clone()
            && !next.wanted.contains(&primary)
            && !next.moves.iter().any(|m| m.from == primary)
        {
            let free = |n: &&NodeId| !next.moves.iter().any(|m| m.to == **n);
            let to = next
                .wanted
                .iter()
                .filter(free)
                .find(|n| !next.in_sync.contains(n))
                .or_else(|| next.wanted.iter().find(free))
                .cloned();
            match to {
                Some(to) => next.moves.push(CopyMove { from: primary, to }),
                None => next.wanted.push(primary),
            }
        }
        next.prune_moves();

        // Copies that are neither wanted nor moving go once every wanted node is in sync.
        if !next.wanted.is_empty() && next.wanted.iter().all(|n| next.in_sync.contains(n)) {
            let IndexAllocation {
                wanted,
                moves,
                in_sync,
                primary,
                ..
            } = &mut next;
            in_sync.retain(|n| {
                wanted.contains(n)
                    || primary.as_ref() == Some(n)
                    || moves.iter().any(|m| m.from == *n)
            });
        }

        let new_copies = self.allocation_enabled(s, false, false);
        let recovering = next
            .wanted
            .iter()
            .filter(|n| {
                self.present(n)
                    && !next.in_sync.contains(n)
                    && (new_copies || cur.recovering.contains(n))
            })
            .cloned()
            .collect();
        next.recovering = recovering;
        next
    }

    /// Computes the allocation an index should have after any change, and keeps the counts.
    /// `accounted` is the allocation the counts were made with.
    pub(crate) fn reconcile(
        &mut self,
        s: &Subject,
        accounted: &IndexAllocation,
        cur: &IndexAllocation,
    ) -> IndexAllocation {
        let old = self.counted_wanted(accounted, s.stored_replicas);
        self.account(s.shards, &old, accounted.primary.as_ref(), -1);
        let next = self.plan(s, cur);
        self.account(s.shards, &next.wanted, next.primary.as_ref(), 1);
        next
    }

    /// Applies the departure of `node` (already marked absent) to one allocation. A node that is
    /// away keeps its place in `wanted`, except as the target of a move: the move is cancelled.
    pub(crate) fn node_left(
        &mut self,
        s: &Subject,
        cur: &IndexAllocation,
        node: &NodeId,
    ) -> IndexAllocation {
        let old = self.counted_wanted(cur, s.stored_replicas);
        self.account(s.shards, &old, cur.primary.as_ref(), -1);
        let next = self.node_left_inner(cur, node);
        let new = self.counted_wanted(&next, s.stored_replicas);
        self.account(s.shards, &new, next.primary.as_ref(), 1);
        next
    }

    fn node_left_inner(&self, cur: &IndexAllocation, node: &NodeId) -> IndexAllocation {
        let mut next = cur.clone();
        next.recovering.retain(|n| n != node);
        // The target of a move gives its place back to the source.
        if let Some(from) = next
            .moves
            .iter()
            .find(|m| m.to == *node)
            .map(|m| m.from.clone())
        {
            next.redirect(node, &from);
        }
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
                next.primary = None;
            }
            return next;
        }
        next.in_sync.retain(|n| n != node);
        if next.primary.as_ref() == Some(node)
            && let Some(pick) = self.pick(survivors.iter())
        {
            next.primary = Some(pick);
            next.primary_term = next.primary_term.saturating_add(1);
        }
        next.prune_moves();
        next
    }

    /// Whether an index is settled: every wanted node holds an in-sync copy and nothing else.
    fn stable(&self, w: &Work) -> bool {
        let a = &w.alloc;
        let want_n = (w.subject.replicas as usize).saturating_add(1);
        a.primary.is_some()
            && a.wanted.len() == want_n
            && a.in_sync.len() == want_n
            && a.recovering.is_empty()
            && a.moves.is_empty()
            && a.wanted
                .iter()
                .all(|n| a.in_sync.contains(n) && self.present_data(n))
    }

    /// Whether planning the index would give the allocation it has: it is stable, on nodes it
    /// may stay on.
    fn settled(&self, w: &Work) -> bool {
        self.stable(w)
            && w.alloc
                .primary
                .as_ref()
                .is_some_and(|primary| w.alloc.wanted.contains(primary))
            && w.alloc
                .wanted
                .iter()
                .all(|n| self.can_remain(&w.subject, n))
    }

    /// `allow_rebalance`: whether the copies are active enough to move some of them.
    fn rebalance_allowed(&self, work: &[Work]) -> bool {
        let blocked = |w: &Work| {
            let a = &w.alloc;
            if a.primary.is_none() {
                return true;
            }
            if self.rules.allow == AllowRebalance::IndicesPrimariesActive {
                return false;
            }
            let want_n = (w.subject.replicas as usize).saturating_add(1);
            let pending = a.wanted.iter().filter(|n| !a.in_sync.contains(n)).count();
            let moving = a.moves.len().min(pending);
            a.wanted.len() < want_n || pending > moving
        };
        match self.rules.allow {
            AllowRebalance::Always => true,
            _ => !work.iter().any(blocked),
        }
    }

    /// An index whose copy on `src` may move to `dst`; copies of replicas go first.
    fn find_move(
        &self,
        work: &[Work],
        held: &BTreeMap<&NodeId, Vec<usize>>,
        moved: &[bool],
        src: &NodeId,
        dst: &NodeId,
    ) -> Option<usize> {
        let list = held.get(src)?;
        for primary_pass in [false, true] {
            for &i in list {
                let w = &work[i];
                let holds_primary = w.alloc.primary.as_ref() == Some(src);
                if moved[i]
                    || holds_primary != primary_pass
                    || w.alloc.wanted.contains(dst)
                    || !w.subject.rebalance.allows(holds_primary)
                    || !self.allocation_enabled(&w.subject, holds_primary, false)
                    || !self.passes(&w.subject, dst, holds_primary)
                {
                    continue;
                }
                return Some(i);
            }
        }
        None
    }

    /// Moves copies from the fullest to the emptiest node until the difference is below two,
    /// as far as the settings allow. An index moves at most once per run.
    pub(crate) fn rebalance(&mut self, work: &mut [Work]) {
        let limit = usize::try_from(self.rules.concurrent).unwrap_or(usize::MAX);
        let mut moving = work.iter().filter(|w| w.alloc.is_moving()).count();
        if moving >= limit || !self.rebalance_allowed(work) {
            return;
        }
        let order: &'a [NodeId] = self.order;
        let nodes: Vec<&'a NodeId> = order.iter().filter(|n| self.present_data(n)).collect();
        if nodes.len() < 2 {
            return;
        }
        let mut held: BTreeMap<&NodeId, Vec<usize>> =
            nodes.iter().map(|n| (*n, Vec::new())).collect();
        for (i, w) in work.iter().enumerate() {
            if self.stable(w) {
                for node in &w.alloc.wanted {
                    if let Some(list) = held.get_mut(node) {
                        list.push(i);
                    }
                }
            }
        }
        let mut moved = vec![false; work.len()];
        let mut started = 0usize;
        while moving < limit && started < MAX_MOVES_PER_RUN {
            let mut sources: Vec<(i64, usize, &NodeId)> = nodes
                .iter()
                .map(|n| (count(&self.copies, n), self.rank(n), *n))
                .collect();
            let mut targets = sources.clone();
            sources.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
            targets.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut found: Option<(usize, NodeId, NodeId)> = None;
            'search: for (heavy, _, src) in &sources {
                for (light, _, dst) in &targets {
                    if heavy - light < 2 {
                        break;
                    }
                    if let Some(i) = self.find_move(work, &held, &moved, src, dst) {
                        found = Some((i, (*src).clone(), (*dst).clone()));
                        break 'search;
                    }
                }
            }
            let Some((i, src, dst)) = found else {
                break;
            };
            let shards = work[i].subject.shards;
            let before = work[i].alloc.clone();
            self.account(shards, &before.wanted, before.primary.as_ref(), -1);
            let mut changed = before;
            changed.redirect(&src, &dst);
            let next = self.plan(&work[i].subject, &changed);
            self.account(shards, &next.wanted, next.primary.as_ref(), 1);
            work[i].alloc = next;
            moved[i] = true;
            moving += 1;
            started += 1;
        }
    }

    /// Moves the copy of an index from one node to another (the reroute command).
    pub(crate) fn move_copy(
        &mut self,
        s: &Subject,
        cur: &IndexAllocation,
        from: &NodeId,
        to: &NodeId,
    ) -> Result<IndexAllocation, String> {
        let mut named = cur.clone();
        if named.wanted.is_empty() {
            named.wanted = self.counted_wanted(cur, s.stored_replicas).into_owned();
        }
        let cur = &named;
        if !cur.wanted.contains(from) || !cur.in_sync.contains(from) {
            return Err(format!("no in-sync copy of the index is on node [{from}]"));
        }
        if cur.wanted.contains(to) {
            return Err(format!("node [{to}] already holds a copy of the index"));
        }
        if cur.is_moving() || !cur.recovering.is_empty() {
            return Err("a copy of the index is already moving".to_owned());
        }
        let holds_primary = cur.primary.as_ref() == Some(from);
        let old = self.counted_wanted(cur, s.stored_replicas);
        self.account(s.shards, &old, cur.primary.as_ref(), -1);
        let verdict = if !self.present_data(to) {
            Err(format!("node [{to}] is not a data node that is present"))
        } else if !self.allocation_enabled(s, holds_primary, false) {
            Err("allocation is not enabled for this copy".to_owned())
        } else if !self.passes(s, to, holds_primary) {
            let refusal = self
                .facts
                .get(to)
                .and_then(|f| {
                    s.filters
                        .refusal(f)
                        .or_else(|| self.rules.filters.refusal(f))
                })
                .unwrap_or_else(|| "a shard limit of the node is reached".to_owned());
            Err(format!("node [{to}] cannot hold the copy: {refusal}"))
        } else {
            let mut changed = cur.clone();
            changed.redirect(from, to);
            Ok(self.plan(s, &changed))
        };
        let result = verdict.inspect(|next| {
            self.account(s.shards, &next.wanted, next.primary.as_ref(), 1);
        });
        if result.is_err() {
            self.account(s.shards, &old, cur.primary.as_ref(), 1);
        }
        result
    }

    /// Cancels the move of a copy that `node` takes part in, as target or as source.
    pub(crate) fn cancel_move(
        &mut self,
        s: &Subject,
        cur: &IndexAllocation,
        node: &NodeId,
    ) -> Result<IndexAllocation, String> {
        let moves = cur.moves();
        let Some((from, to)) = moves
            .iter()
            .find(|(from, to)| *from == node || *to == node)
            .map(|(from, to)| ((*from).clone(), (*to).clone()))
        else {
            return Err(format!("no copy of the index is moving on node [{node}]"));
        };
        let old = self.counted_wanted(cur, s.stored_replicas);
        self.account(s.shards, &old, cur.primary.as_ref(), -1);
        let mut changed = cur.clone();
        changed.redirect(&to, &from);
        let next = self.plan(s, &changed);
        self.account(s.shards, &next.wanted, next.primary.as_ref(), 1);
        Ok(next)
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
    // A copy that is being moved keeps serving, and shows as relocating, until the move is
    // finished. Its successor is not listed as a copy of its own.
    let relocating = |node: &NodeId| alloc.moves.iter().any(|m| m.from == *node);
    let successor = |node: &NodeId| alloc.moves.iter().any(|m| m.to == *node);
    let primary_state = |node: &NodeId| {
        if relocating(node) {
            ShardState::Relocating
        } else {
            ShardState::Started
        }
    };
    // Without a primary the in-sync copies are on absent nodes and nothing can recover from them.
    let mut sources: Vec<(&NodeId, ShardState)> = match &alloc.primary {
        None => Vec::new(),
        Some(primary) => alloc
            .in_sync
            .iter()
            .filter(|n| *n != primary && !successor(n))
            .map(|n| (n, primary_state(n)))
            .chain(
                alloc
                    .recovering
                    .iter()
                    .filter(|n| !successor(n))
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
                state: primary_state(node),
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

fn with_plan(
    meta: &IndexMetadata,
    replicas: u32,
    allocation: IndexAllocation,
) -> Arc<IndexMetadata> {
    let mut settings = meta.settings.clone();
    settings.number_of_replicas = replicas;
    let shards = derive_shards(meta.uuid, &settings, &allocation);
    Arc::new(IndexMetadata {
        uuid: meta.uuid,
        name: meta.name.clone(),
        settings,
        mapping: meta.mapping.clone(),
        shards: Arc::from(shards.as_slice()),
        allocation,
    })
}

fn index_not_found(index_uuid: IndexUuid) -> QuorixError {
    QuorixError::IndexNotFound {
        index: index_uuid.to_string(),
        index_uuid: Some(index_uuid.to_string()),
    }
}

/// The planner a state asks for. Without a placement version it is the one of 1.0.0.
enum Planner<'a> {
    Legacy(LegacyPlacement<'a>),
    Spread(Box<Placement<'a>>),
}

impl Planner<'_> {
    /// The replicas and the allocation of `meta` after a change that made `cur` of its
    /// allocation.
    fn reconcile(&mut self, meta: &IndexMetadata, cur: &IndexAllocation) -> (u32, IndexAllocation) {
        match self {
            Self::Legacy(placement) => {
                let replicas = meta.settings.number_of_replicas;
                (replicas, placement.reconcile(cur, replicas))
            }
            Self::Spread(placement) => {
                let subject = placement.subject_of(meta);
                let next = placement.reconcile(&subject, &meta.allocation, cur);
                (subject.replicas, next)
            }
        }
    }

    fn node_left(&mut self, meta: &IndexMetadata, node: &NodeId) -> IndexAllocation {
        match self {
            Self::Legacy(placement) => placement.node_left(&meta.allocation, node),
            Self::Spread(placement) => {
                let subject = placement.subject_of(meta);
                placement.node_left(&subject, &meta.allocation, node)
            }
        }
    }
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

    /// The planner for `nodes` and `order`, counting the copies of `indices`.
    pub(crate) fn placement<'a>(
        &self,
        nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &'a [NodeId],
        indices: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> Placement<'a> {
        Placement::new(&AllocationSettings::from_state(self), nodes, order, indices)
    }

    fn planner<'a>(
        &self,
        nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &'a [NodeId],
        indices: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> Planner<'a> {
        if self.placement_version == 0 {
            Planner::Legacy(LegacyPlacement::new(nodes, order, indices))
        } else {
            Planner::Spread(Box::new(self.placement(nodes, order, indices)))
        }
    }

    /// Builds the metadata of a new index with the allocation computed from this state.
    pub(crate) fn new_index_metadata(
        &self,
        uuid: IndexUuid,
        name: String,
        mut settings: IndexSettings,
        mapping: IndexMapping,
    ) -> Arc<IndexMetadata> {
        let none = IndexAllocation::default();
        let allocation = match self.planner(&self.nodes, &self.data_order, &self.indices) {
            Planner::Legacy(_) if self.data_order.is_empty() => none,
            Planner::Legacy(mut placement) => {
                placement.reconcile(&none, settings.number_of_replicas)
            }
            Planner::Spread(mut placement) => {
                let subject = placement.subject(
                    settings.number_of_shards,
                    settings.number_of_replicas,
                    settings.number_of_replicas,
                    &settings.extra,
                );
                settings.number_of_replicas = subject.replicas;
                placement.reconcile(&subject, &none, &none)
            }
        };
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

    /// Indices sorted by UUID, the only order in which placement may visit them.
    fn indices_in_order(&self) -> Vec<&Arc<IndexMetadata>> {
        let mut all: Vec<&Arc<IndexMetadata>> = self.indices.values().collect();
        all.sort_by_key(|m| m.uuid);
        all
    }

    /// Plans every index of `base` for `nodes` and `order`, then moves copies to even out the
    /// load; returns the new index map when anything changed.
    fn plan_all(
        &self,
        nodes: &BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &[NodeId],
        base: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> {
        if base.is_empty() {
            return None;
        }
        let mut placement = self.placement(nodes, order, base);
        let mut metas: Vec<&Arc<IndexMetadata>> = base.values().collect();
        metas.sort_by_key(|m| m.uuid);
        let mut work: Vec<Work> = metas
            .into_iter()
            .map(|meta| Work {
                meta: Arc::clone(meta),
                subject: placement.subject_of(meta),
                alloc: meta.allocation.clone(),
            })
            .collect();
        for w in &mut work {
            // Most indices are where they belong; planning them again would give the same.
            if placement.settled(w) {
                continue;
            }
            let next = placement.reconcile(&w.subject, &w.meta.allocation, &w.meta.allocation);
            w.alloc = next;
        }
        placement.rebalance(&mut work);
        let mut next: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for w in work {
            if w.alloc != w.meta.allocation
                || w.subject.replicas != w.meta.settings.number_of_replicas
            {
                next.get_or_insert_with(|| base.clone())
                    .insert(w.meta.uuid, with_plan(&w.meta, w.subject.replicas, w.alloc));
            }
        }
        next
    }

    /// Re-places every index; returns the new index map when anything changed.
    fn reconcile_all(
        &self,
        nodes: &BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &[NodeId],
    ) -> Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> {
        if self.placement_version > 0 {
            return self.plan_all(nodes, order, &self.indices);
        }
        let mut planner = self.planner(nodes, order, &self.indices);
        let mut next: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for meta in self.indices_in_order() {
            let (replicas, alloc) = planner.reconcile(meta, &meta.allocation);
            if alloc != meta.allocation {
                next.get_or_insert_with(|| (*self.indices).clone())
                    .insert(meta.uuid, with_plan(meta, replicas, alloc));
            }
        }
        next
    }

    /// This state with every index placed again, for a change that can alter the answer of the
    /// planner (settings, a new or removed index, a moved copy). 1.0.0 did no such pass.
    pub(crate) fn replanned(mut self) -> Self {
        if self.placement_version == 0 {
            return self;
        }
        let nodes = Arc::clone(&self.nodes);
        let order = Arc::clone(&self.data_order);
        if let Some(indices) = self.reconcile_all(&nodes, &order) {
            self.indices = Arc::new(indices);
        }
        self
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
        // A node of 1.0.0 drops the placement version of a node and counts no change when
        // nothing else differs; the version of the state must be the same on both.
        let quiet = self.placement_version == 0
            && indices.is_none()
            && *self.data_order == order
            && same_but_placement(&self.nodes, &nodes);
        let version = if quiet {
            self.state_version
        } else {
            self.next_state_version()?
        };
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

        if node.placement_version < self.placement_version {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "node [{}] runs a version without placement version [{}], which this cluster uses; a cluster cannot go back to it",
                    node.name, self.placement_version
                ),
            });
        }

        // Writes of the former life of a restarted primary must not pass for those of the
        // new one, so its indices get a new term.
        let restarted = self.placement_version > 0
            && self.nodes.get(&node.id).is_some_and(|known| {
                node.process_id.is_empty() || known.process_id != node.process_id
            });

        let mut nodes = (*self.nodes).clone();
        let mut order = (*self.data_order).clone();
        if node.is_data() && !order.contains(&node.id) {
            order.push(node.id.clone());
        }
        nodes.insert(node.id.clone(), Arc::new(node.clone()));
        let mut indices = self.reconcile_all(&nodes, &order);
        if restarted {
            self.raise_terms_of(&node.id, &mut indices);
        }
        self.membership_transition(
            nodes,
            order,
            indices,
            ClusterStateDelta::NodeJoined { node },
        )
    }

    /// Raises the term of every index whose primary is on `node`, where the planner has not
    /// already done so.
    fn raise_terms_of(
        &self,
        node: &NodeId,
        planned: &mut Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>>,
    ) {
        for meta in self.indices_in_order() {
            if meta.allocation.primary.as_ref() != Some(node) {
                continue;
            }
            let indices = planned.get_or_insert_with(|| (*self.indices).clone());
            let Some(now) = indices.get(&meta.uuid) else {
                continue;
            };
            if now.allocation.primary_term != meta.allocation.primary_term {
                continue;
            }
            let mut allocation = now.allocation.clone();
            allocation.primary_term = allocation.primary_term.saturating_add(1);
            let raised = with_plan(now, now.settings.number_of_replicas, allocation);
            indices.insert(meta.uuid, raised);
        }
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

        let mut planner = self.planner(&nodes, &self.data_order, &self.indices);
        let mut next: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for meta in self.indices_in_order() {
            let alloc = planner.node_left(meta, &node_id);
            if alloc != meta.allocation {
                next.get_or_insert_with(|| (*self.indices).clone()).insert(
                    meta.uuid,
                    with_plan(meta, meta.settings.number_of_replicas, alloc),
                );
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
        let mut planner = self.planner(&self.nodes, &self.data_order, &self.indices);
        let mut stripped: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for meta in self.indices_in_order() {
            let mut alloc = planner.node_left(meta, &node_id);
            if alloc.in_sync.contains(&node_id) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "node [{node_id}] holds the only in-sync copy of index [{}]",
                        meta.name
                    ),
                });
            }
            alloc.wanted.retain(|n| *n != node_id);
            alloc.moves.retain(|m| m.from != node_id && m.to != node_id);
            if alloc != meta.allocation {
                stripped
                    .get_or_insert_with(|| (*self.indices).clone())
                    .insert(
                        meta.uuid,
                        with_plan(meta, meta.settings.number_of_replicas, alloc),
                    );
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

    /// The state with the allocation of one index replaced and every index planned again.
    fn index_transition(
        &self,
        meta: &IndexMetadata,
        replicas: u32,
        allocation: IndexAllocation,
        delta: ClusterStateDelta,
    ) -> QuorixResult<StateTransition> {
        let mut indices = (*self.indices).clone();
        indices.insert(meta.uuid, with_plan(meta, replicas, allocation));
        let version = self.next_state_version()?;
        let next_state = ClusterState {
            state_version: version,
            indices: Arc::new(indices),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state.replanned(), delta))
    }

    pub(super) fn apply_copy_event(
        &self,
        index_uuid: IndexUuid,
        node_id: NodeId,
        primary_term: u64,
        started: bool,
        recovery_id: Option<u64>,
    ) -> QuorixResult<StateTransition> {
        let delta = if started {
            ClusterStateDelta::CopyStarted {
                index_uuid,
                node_id: node_id.clone(),
                primary_term,
                recovery_id,
            }
        } else {
            ClusterStateDelta::CopyFailed {
                index_uuid,
                node_id: node_id.clone(),
                primary_term,
            }
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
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
            if self.placement_version > 0
                && alloc.recovery_ids.get(&node_id).copied() != recovery_id
            {
                return Err(conflict(format!(
                    "the recovery of node [{node_id}] that reports is not the current one"
                )));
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

        let mut planner = self.planner(&self.nodes, &self.data_order, &self.indices);
        let (replicas, next) = planner.reconcile(meta, &next);
        self.index_transition(meta, replicas, next, delta)
    }

    /// Moves the copy of an index from one node to another (reroute `move`).
    pub(super) fn apply_move_copy(
        &self,
        index_uuid: IndexUuid,
        from_node: NodeId,
        to_node: NodeId,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        let delta = ClusterStateDelta::MoveCopy {
            index_uuid,
            from_node: from_node.clone(),
            to_node: to_node.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
        let subject = placement.subject_of(meta);
        let next = placement
            .move_copy(&subject, &meta.allocation, &from_node, &to_node)
            .map_err(|reason| QuorixError::IllegalArgument {
                reason: format!("cannot move the copy of index [{}]: {reason}", meta.name),
            })?;
        self.index_transition(meta, subject.replicas, next, delta)
    }

    /// Cancels a move that involves `node_id` (reroute `cancel`).
    pub(super) fn apply_cancel_move(
        &self,
        index_uuid: IndexUuid,
        node_id: NodeId,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        let delta = ClusterStateDelta::CancelMove {
            index_uuid,
            node_id: node_id.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
        let subject = placement.subject_of(meta);
        let next = placement
            .cancel_move(&subject, &meta.allocation, &node_id)
            .map_err(|reason| QuorixError::IllegalArgument {
                reason: format!("cannot cancel the move of index [{}]: {reason}", meta.name),
            })?;
        self.index_transition(meta, subject.replicas, next, delta)
    }

    /// Deltas that 1.0.0 does not know change nothing until every node knows them.
    fn require_placement(&self) -> QuorixResult<()> {
        if self.placement_version == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "not every node of the cluster knows this change yet".to_owned(),
            });
        }
        Ok(())
    }

    /// The index for a change its primary of term `primary_term` asks for.
    fn index_of_term(
        &self,
        index_uuid: IndexUuid,
        primary_term: u64,
    ) -> QuorixResult<&Arc<IndexMetadata>> {
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        if meta.allocation.primary.is_none() || meta.allocation.primary_term != primary_term {
            return Err(conflicting(
                meta,
                format!(
                    "primary term {primary_term} is not the current term {}",
                    meta.allocation.primary_term
                ),
            ));
        }
        Ok(meta)
    }

    /// Ends a move: the source goes away, and when it is the primary the target takes over
    /// with a new term. Only the primary proposes it, after it found the target complete with
    /// no write in flight.
    pub(super) fn apply_move_finished(
        &self,
        index_uuid: IndexUuid,
        primary_term: u64,
        source: NodeId,
        target: NodeId,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        let delta = ClusterStateDelta::MoveFinished {
            index_uuid,
            primary_term,
            source: source.clone(),
            target: target.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let alloc = &meta.allocation;
        let listed = alloc
            .moves
            .iter()
            .position(|m| m.from == source && m.to == target);
        if listed.is_none() {
            let result_present = source != target
                && !alloc.in_sync.contains(&source)
                && alloc.in_sync.contains(&target)
                && !alloc.wanted.contains(&source)
                && alloc.wanted.contains(&target);
            let replica_done = result_present
                && alloc.primary.is_some()
                && alloc.primary.as_ref() != Some(&source)
                && alloc.primary_term == primary_term;
            let primary_done = result_present
                && primary_term < u64::MAX
                && alloc.primary.as_ref() == Some(&target)
                && alloc.primary_term == primary_term + 1;
            if replica_done || primary_done {
                return Ok(self.unchanged_transition(delta));
            }
        }
        let meta = self.index_of_term(index_uuid, primary_term)?;
        let mut next = meta.allocation.clone();
        let Some(listed) = listed.filter(|_| next.in_sync.contains(&target)) else {
            return Err(conflicting(
                meta,
                format!("no finished copy moves from node [{source}] to node [{target}]"),
            ));
        };
        next.moves.remove(listed);
        next.in_sync.retain(|n| *n != source);
        if next.primary.as_ref() == Some(&source) {
            next.primary = Some(target.clone());
            next.primary_term = next.primary_term.saturating_add(1);
        }
        let mut planner = self.planner(&self.nodes, &self.data_order, &self.indices);
        let (replicas, next) = planner.reconcile(meta, &next);
        self.index_transition(meta, replicas, next, delta)
    }

    /// Lists every recovering copy of the index anew, so that a `CopyStarted` of a recovery
    /// that began before is refused.
    pub(super) fn apply_renew_recoveries(
        &self,
        index_uuid: IndexUuid,
        primary_term: u64,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        let delta = ClusterStateDelta::RenewRecoveries {
            index_uuid,
            primary_term,
        };
        let meta = self.index_of_term(index_uuid, primary_term)?;
        if meta.allocation.recovering.is_empty() {
            return Ok(self.unchanged_transition(delta));
        }
        let mut next = meta.allocation.clone();
        next.recovery_ids.clear();
        let mut indices = (*self.indices).clone();
        indices.insert(
            meta.uuid,
            with_plan(meta, meta.settings.number_of_replicas, next),
        );
        let version = self.next_state_version()?;
        let next_state = ClusterState {
            state_version: version,
            indices: Arc::new(indices),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state, delta))
    }

    /// Switches the cluster to `version`. `nodes` are the ones the leader found to know it; a
    /// node that joined in between refuses the change. What the state says about the version
    /// of each node is not looked at: a replica that read a snapshot of a 1.0.0 leader does
    /// not have it.
    pub(super) fn apply_set_placement_version(
        &self,
        version: u32,
        nodes: Vec<NodeId>,
    ) -> QuorixResult<StateTransition> {
        let delta = ClusterStateDelta::SetPlacementVersion {
            version,
            nodes: nodes.clone(),
        };
        if version <= self.placement_version {
            return Ok(self.unchanged_transition(delta));
        }
        if version > PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!("placement version [{version}] is not known to this node"),
            });
        }
        if let Some(other) = self.nodes.keys().find(|id| !nodes.contains(id)) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("node [{other}] is not known to support the placement version"),
            });
        }
        // Replicas may hold different versions and process ids of a node (see above); from
        // here on they agree. Every node announces its id again.
        let mut all = (*self.nodes).clone();
        for node in all.values_mut() {
            let node = Arc::make_mut(node);
            node.placement_version = version;
            node.process_id.clear();
        }
        let next_state = ClusterState {
            state_version: self.next_state_version()?,
            placement_version: version,
            nodes: Arc::new(all),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state.replanned(), delta))
    }

    /// Gives every copy that is recovering and has no id the id of this state.
    pub(crate) fn stamp_recoveries(&mut self) {
        if self.placement_version == 0 {
            return;
        }
        let version = self.state_version;
        let stale: Vec<IndexUuid> = self
            .indices
            .values()
            .filter(|meta| {
                let a = &meta.allocation;
                a.recovery_ids.len() != a.recovering.len()
                    || !a.recovering.iter().all(|n| a.recovery_ids.contains_key(n))
                    || !a
                        .recovering
                        .iter()
                        .all(|n| a.copied_from.get(n) == a.primary.as_ref())
                    || !a.copied_from.keys().all(|n| a.copies().any(|c| c == n))
            })
            .map(|meta| meta.uuid)
            .collect();
        if stale.is_empty() {
            return;
        }
        let indices = Arc::make_mut(&mut self.indices);
        for uuid in stale {
            let Some(meta) = indices.get_mut(&uuid) else {
                continue;
            };
            let meta = Arc::make_mut(meta);
            let a = &mut meta.allocation;
            a.recovery_ids.retain(|node, _| a.recovering.contains(node));
            for node in &a.recovering {
                a.recovery_ids.entry(node.clone()).or_insert(version);
            }
            let kept: Vec<NodeId> = a.copies().cloned().collect();
            a.copied_from.retain(|node, _| kept.contains(node));
            for node in &a.recovering {
                match &a.primary {
                    Some(primary) => a.copied_from.insert(node.clone(), primary.clone()),
                    None => a.copied_from.remove(node),
                };
            }
        }
    }

    /// Re-places one index after its settings changed. The settings come back with the replica
    /// count that `auto_expand_replicas` asks for.
    pub(crate) fn replan_index(
        &self,
        meta: &IndexMetadata,
        mut settings: IndexSettings,
    ) -> (IndexSettings, IndexAllocation, Vec<ShardRouting>) {
        let allocation = if self.data_order.is_empty() {
            meta.allocation.clone()
        } else if self.placement_version == 0 {
            // 1.0.0 placed an index again only when its replica count changed.
            if settings.number_of_replicas == meta.settings.number_of_replicas {
                meta.allocation.clone()
            } else {
                LegacyPlacement::new(&self.nodes, &self.data_order, &self.indices)
                    .reconcile(&meta.allocation, settings.number_of_replicas)
            }
        } else {
            let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
            let subject = placement.subject(
                settings.number_of_shards,
                settings.number_of_replicas,
                meta.settings.number_of_replicas,
                &settings.extra,
            );
            settings.number_of_replicas = subject.replicas;
            placement.reconcile(&subject, &meta.allocation, &meta.allocation)
        };
        let shards = derive_shards(meta.uuid, &settings, &allocation);
        (settings, allocation, shards)
    }
}

fn conflicting(meta: &IndexMetadata, reason: String) -> QuorixError {
    QuorixError::VersionConflict {
        index: meta.name.clone(),
        index_uuid: Some(meta.uuid.to_string()),
        shard: None,
        reason,
    }
}

/// `true` when the two node tables differ at most in the placement versions of the nodes.
fn same_but_placement(
    a: &BTreeMap<NodeId, Arc<ClusterNode>>,
    b: &BTreeMap<NodeId, Arc<ClusterNode>>,
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|((id_a, x), (id_b, y))| {
            id_a == id_b
                && ClusterNode {
                    placement_version: 0,
                    process_id: String::new(),
                    ..(**x).clone()
                } == ClusterNode {
                    placement_version: 0,
                    process_id: String::new(),
                    ..(**y).clone()
                }
        })
}

fn unknown_node(node_id: &NodeId) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "node".to_owned(),
        resource_id: node_id.to_string(),
        reason: format!("no such node [{node_id}]"),
    }
}
