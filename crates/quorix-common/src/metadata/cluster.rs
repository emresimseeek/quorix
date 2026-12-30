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
    ALLOW_REBALANCE, AUTO_EXPAND, AllocationSettings, AllowRebalance, BALANCE_INDEX,
    BALANCE_PREFER_PRIMARY, BALANCE_SHARD, BALANCE_THRESHOLD, CLUSTER_ENABLE, CLUSTER_PER_NODE,
    CLUSTER_PRIMARIES_PER_NODE, CLUSTER_REBALANCE_ENABLE, CONCURRENT_REBALANCE,
    DISK_ENABLE_FOR_SINGLE_DATA_NODE, DISK_THRESHOLD_ENABLED, DiskUsageLevel, Enable, FilterSet,
    INDEX_ENABLE, INDEX_PER_NODE, INDEX_PRIMARIES_PER_NODE, INDEX_REBALANCE_ENABLE, NodeFacts,
    RebalanceEnable, auto_expand_replicas, disk_usage_map, int_setting, lookup,
    parse_allow_rebalance, parse_enable, parse_rebalance_enable,
};
use super::legacy_placement::LegacyPlacement;
use super::state::{
    ApplyOutcome, ClusterState, ClusterStateDelta, IndexMapping, IndexMetadata, IndexSettings,
    ShardRouting, ShardState, StateTransition, sort_shards_canonically,
};
use crate::CoarseMap;
use crate::error::{QuorixError, QuorixResult};
use crate::ids::{IndexUuid, NodeId, PrimaryTerm, ShardId, ShardKey};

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

/// The placement version reported by default: copies are spread over the nodes and a move is
/// finished by the primary.
pub const PLACEMENT_VERSION: u32 = 1;

/// The highest placement version that enables per-shard allocation units (1.0.6).
/// Nodes report it only when [`SPLIT_INDICES_ENABLED`] is on.
pub const SHARD_PLACEMENT_VERSION: u32 = 2;

/// Placement version for preserved primary terms on restore/takeover and `RaisePrimaryTerm`
/// healing (1.0.6). Kept separate from [`SHARD_PLACEMENT_VERSION`] so older nodes never see
/// version-3 deltas or fields.
pub const PRIMARY_TERM_PLACEMENT_VERSION: u32 = 3;

/// Placement version for manual shard allocation (`AllocateReplica` / `AllocatePrimary`),
/// shard lineage history (`history_id` / `empty_primary`), `RenewRecoveries` clearing
/// `empty_primary`, and earlier data stream rollover replay (1.0.7+). Kept separate from
/// [`PRIMARY_TERM_PLACEMENT_VERSION`] so 1.0.6 nodes never see version-4 deltas or fields.
pub const HISTORY_PLACEMENT_VERSION: u32 = 4;

/// Placement version for tracked resize ownership deltas (`CreateResizeTarget`, `FinishResize`,
/// `RemoveResizeTarget`) used by `_shrink`, `_split`, and `_clone` (1.1.3+). Raised only at the
/// first resize once every Raft member reports it, so upgrading alone keeps rollback to 1.1.2 open.
pub const RESIZE_OWNER_PLACEMENT_VERSION: u32 = 5;

/// Placement version for OpenSearch-style per-index weighted shard balancing and dynamic
/// `cluster.routing.allocation.balance.*` settings (#200). Raised automatically once every known
/// node reports it so rolling upgrades never diverge while applying the same log.
pub const INDEX_BALANCE_PLACEMENT_VERSION: u32 = 6;

/// Placement version for explicit primary handoff (`StepAsidePrimary`) and `RaiseHistoryFloor`
/// (#197). Shares version 6 with [`INDEX_BALANCE_PLACEMENT_VERSION`] in the same release.
pub const STEP_ASIDE_PLACEMENT_VERSION: u32 = INDEX_BALANCE_PLACEMENT_VERSION;

/// Highest placement version known to this binary. Multiple features shipping in the same release
/// may share this version number so clusters switch once when every member supports them.
pub const LATEST_PLACEMENT_VERSION: u32 = INDEX_BALANCE_PLACEMENT_VERSION;

/// Node attribute key advertised by nodes that store ML connector credentials encrypted and
/// reject legacy plaintext credential records without bumping the cluster placement version.
pub const ML_ENCRYPTED_CREDENTIALS_ATTR: &str = "ml_encrypted_credentials";

/// Returns whether `node` reports support for encrypted ML connector credentials.
#[must_use]
pub fn node_supports_encrypted_ml_credentials(node: &ClusterNode) -> bool {
    node.attributes
        .get(ML_ENCRYPTED_CREDENTIALS_ATTR)
        .is_some_and(|v| v == "true")
}

/// Node attribute key advertised by nodes supporting 1.0.8 persisted definitions that 1.0.7
/// cannot parse (such as `rerank.by_field` and `normalization.technique: "rrf"`).
pub const COMPAT_108_ATTR: &str = "compat_108";

/// Returns whether `node` reports support for 1.0.8-only persisted definitions.
#[must_use]
pub fn node_supports_108_features(node: &ClusterNode) -> bool {
    node.attributes
        .get(COMPAT_108_ATTR)
        .is_some_and(|v| v == "true")
}

/// Node attribute key advertised by nodes that can read 1.1.0 segment formats (such as
/// `QIDIDX02` format version 4 with the inline `doc_id -> entry_idx` table).
pub const COMPAT_110_ATTR: &str = "compat_110";

/// Returns whether `node` reports support for 1.1.0 segment formats.
#[must_use]
pub fn node_supports_110_features(node: &ClusterNode) -> bool {
    node.attributes
        .get(COMPAT_110_ATTR)
        .is_some_and(|v| v == "true")
}

/// Node attribute key advertised by nodes supporting semantic field `model_selection`,
/// `skip_existing_embedding: true`, and `fixed_char_length` chunking (1.2.2+).
pub const COMPAT_SEMANTIC_OPTIONS_ATTR: &str = "compat_semantic_options";

/// Returns whether `node` reports support for the newer semantic field options.
#[must_use]
pub fn node_supports_semantic_options(node: &ClusterNode) -> bool {
    node.attributes
        .get(COMPAT_SEMANTIC_OPTIONS_ATTR)
        .is_some_and(|v| v == "true")
}

/// `ClusterState::custom` kind holding active [`ResizeOwner`] records keyed by target UUID.
pub const RESIZE_OWNER_CUSTOM_KIND: &str = "resize_owner";

/// Ownership record stored in `ClusterState::custom` under `resize_owner/{target_uuid}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResizeOwner {
    /// UUID of the target index created by `_shrink`, `_split`, or `_clone`.
    pub target_uuid: IndexUuid,
    /// UUID of the source index being copied.
    pub source_uuid: IndexUuid,
    /// Node running the copy operation.
    pub owner_node_id: NodeId,
    /// Ephemeral process identifier of `owner_node_id` (changes on every restart).
    pub owner_process_id: String,
    /// Unix timestamp in milliseconds when the target was created.
    pub started_at_ms: i64,
}

/// Switch enabling split-index placement version reporting and per-shard engines for new indices.
pub const SPLIT_INDICES_ENABLED: bool = true;

/// Placement version a node reports for the given split-indices switch.
#[must_use]
pub const fn reported_placement_version(split_indices: bool) -> u32 {
    if split_indices {
        LATEST_PLACEMENT_VERSION
    } else {
        PLACEMENT_VERSION
    }
}

/// Decides whether a newly created index uses per-shard physical units for the given switch.
///
/// Called by the node proposing a state delta, never inside `apply`: `apply` obeys the delta
/// variant so log replay stays a pure function of the log.
#[must_use]
pub const fn should_split_new_index_with(
    split_enabled: bool,
    number_of_shards: u32,
    clustered: bool,
    placement_version: u32,
) -> bool {
    split_enabled
        && number_of_shards > 1
        && (!clustered || placement_version >= SHARD_PLACEMENT_VERSION)
}

/// Calls [`should_split_new_index_with`] with [`SPLIT_INDICES_ENABLED`].
#[must_use]
pub const fn should_split_new_index(
    number_of_shards: u32,
    clustered: bool,
    placement_version: u32,
) -> bool {
    should_split_new_index_with(
        SPLIT_INDICES_ENABLED,
        number_of_shards,
        clustered,
        placement_version,
    )
}

pub(super) fn is_zero(value: &u32) -> bool {
    *value == 0
}

pub(super) fn is_zero_u64(value: &u64) -> bool {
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
    /// In-sync nodes whose local copy has not finished splitting into shard directories after
    /// `ConvertLayout`. Empty outside an active conversion so unconverted and settled indices
    /// omit it on the wire and on disk.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub converting: Vec<NodeId>,
    /// Monotonic lineage identifier bumped by `allocate_stale_primary` and
    /// `allocate_empty_primary`. `0` marks the initial lineage created with the index.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub history_id: u64,
    /// `true` after `allocate_empty_primary` until the new primary finishes promotion, so a
    /// target that restarts before creating its empty copy still starts empty rather than
    /// opening older files.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub empty_primary: bool,
    /// Monotone lower bound on the confirmed sequence number of this shard's current history.
    /// Raised via `RaiseHistoryFloor` as soon as a candidate hears of a higher global checkpoint.
    /// A primary may activate only when its own contiguous local checkpoint is `>= history_floor`.
    /// Cleared only by `allocate_stale_primary` with `accept_data_loss: true` (new `history_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_floor: Option<i64>,
    /// Node that last reported `history_floor` (asked during promotion and protected from
    /// deletion/overwrite while the shard has not reached the floor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_floor_holder: Option<NodeId>,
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

    /// Returns `true` when `node` holds an in-sync copy whose shard files are ready.
    #[must_use]
    pub fn is_ready_in_sync(&self, node: &NodeId) -> bool {
        self.in_sync.contains(node) && !self.converting.contains(node)
    }

    /// Returns `true` while any copy is still converting its local shard files.
    #[must_use]
    pub fn is_converting(&self) -> bool {
        !self.converting.is_empty()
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
        if old == new {
            return;
        }
        // Never list the same node twice for one unit (e.g. cancelling a stale move).
        if self.wanted.contains(new) {
            self.wanted.remove(place);
            self.moves.retain(|m| m.to != *old);
            return;
        }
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

/// What the planner needs to know about one allocation unit.
pub(crate) struct Subject {
    uuid: IndexUuid,
    split: bool,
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

/// Default of `cluster.routing.allocation.balance.shard` (OpenSearch 3.10.1).
const DEFAULT_BALANCE_SHARD: f64 = 0.45;
/// Default of `cluster.routing.allocation.balance.index` (OpenSearch 3.10.1).
const DEFAULT_BALANCE_INDEX: f64 = 0.55;
/// Default of `cluster.routing.allocation.balance.threshold` (OpenSearch 3.10.1).
const DEFAULT_BALANCE_THRESHOLD: f64 = 1.0;
/// Tolerance for IEEE-754 rounding around exact boundary values such as `theta0 + theta1 == 1.0`.
const WEIGHT_EPS: f64 = 1e-9;

/// Finite float wrapper implementing [`Ord`] via [`f64::total_cmp`].
#[derive(Debug, Clone, Copy)]
struct OrdF64(f64);

impl PartialEq for OrdF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == std::cmp::Ordering::Equal
    }
}

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The settings of the cluster that the planner reads.
struct Rules {
    /// Rules apply only when there are at least two data nodes; a lone node is judged by the
    /// ledger of the HTTP layer, which knows single shards.
    strict: bool,
    /// Enabled at [`INDEX_BALANCE_PLACEMENT_VERSION`] so pre-switch logs and rolling upgrades
    /// keep exact 1.2.1 placement decisions.
    weighted_balance: bool,
    filters: FilterSet,
    enable: Enable,
    rebalance: RebalanceEnable,
    allow: AllowRebalance,
    concurrent: i64,
    total: i64,
    primaries: i64,
    /// Normalized weight for total copies per node (`balance.shard / (balance.shard + balance.index)`).
    theta0: f64,
    /// Normalized weight for per-index copies per node (`balance.index / (balance.shard + balance.index)`).
    theta1: f64,
    /// Minimum weight difference required to trigger a rebalance move (`balance.threshold`).
    threshold: f64,
    /// Whether to prioritize spreading primary copies evenly (`balance.prefer_primary`).
    prefer_primary: bool,
    /// Whether disk watermark allocation/relocation decisions are active (`disk.threshold_enabled`).
    disk_enabled: bool,
    /// Whether disk watermark allocation decisions apply on a single data node.
    disk_enable_single: bool,
}

impl Rules {
    fn read(settings: &AllocationSettings, strict: bool, weighted_balance: bool) -> Self {
        let raw_shard = settings
            .float(BALANCE_SHARD)
            .unwrap_or(DEFAULT_BALANCE_SHARD);
        let raw_index = settings
            .float(BALANCE_INDEX)
            .unwrap_or(DEFAULT_BALANCE_INDEX);
        let sum = raw_shard + raw_index;
        let (theta0, theta1) = if sum > 0.0 && sum.is_finite() {
            (raw_shard / sum, raw_index / sum)
        } else {
            (DEFAULT_BALANCE_SHARD, DEFAULT_BALANCE_INDEX)
        };
        let threshold = settings
            .float(BALANCE_THRESHOLD)
            .unwrap_or(DEFAULT_BALANCE_THRESHOLD);
        let prefer_primary = settings.bool(BALANCE_PREFER_PRIMARY).unwrap_or(false);
        let disk_enabled = settings.bool(DISK_THRESHOLD_ENABLED).unwrap_or(true);
        let disk_enable_single = settings
            .bool(DISK_ENABLE_FOR_SINGLE_DATA_NODE)
            .unwrap_or(false);
        Self {
            strict,
            weighted_balance,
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
            theta0,
            theta1,
            threshold,
            prefer_primary,
            disk_enabled,
            disk_enable_single,
        }
    }

    /// Whether disk watermark allocation and relocation decisions apply to this cluster.
    fn disk_active(&self) -> bool {
        self.weighted_balance && self.disk_enabled && (self.strict || self.disk_enable_single)
    }

    /// Minimum weight difference that guarantees a strictly improving, non-oscillating move.
    fn move_threshold(&self) -> f64 {
        self.threshold.max(1.0) + WEIGHT_EPS
    }
}

/// An allocation unit with the allocation the planner is working on.
pub(crate) struct Work {
    key: ShardKey,
    meta: Arc<IndexMetadata>,
    subject: Subject,
    alloc: IndexAllocation,
}

/// Step counts recorded during one `replanned()` pass in tests.
#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlanSteps {
    pub(crate) units_accounted: usize,
    pub(crate) units_visited: usize,
    pub(crate) units_reconciled: usize,
    pub(crate) rebalance_checks: usize,
}

#[cfg(test)]
type StepReport = PlanSteps;
#[cfg(not(test))]
type StepReport = ();

/// Most copies that one run of the planner starts to move.
const MAX_MOVES_PER_RUN: usize = 1_024;

/// Counts of units and primaries per node, and the rules of the cluster, used while placing.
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
    /// Per-index shard counts on each node, maintained only for split indices.
    index_shards: BTreeMap<IndexUuid, BTreeMap<NodeId, i64>>,
    index_primary_shards: BTreeMap<IndexUuid, BTreeMap<NodeId, i64>>,
    /// Per-index copy counts on each node, maintained only for split indices.
    index_copies: BTreeMap<IndexUuid, BTreeMap<NodeId, i64>>,
    /// Committed disk watermark levels per node (empty before v6 or when disabled).
    disk_levels: BTreeMap<NodeId, DiskUsageLevel>,
    #[cfg(test)]
    steps: PlanSteps,
}

fn count(map: &BTreeMap<NodeId, i64>, node: &NodeId) -> i64 {
    map.get(node).copied().unwrap_or(0)
}

fn count_index(
    map: &BTreeMap<IndexUuid, BTreeMap<NodeId, i64>>,
    uuid: IndexUuid,
    node: &NodeId,
) -> i64 {
    map.get(&uuid)
        .and_then(|inner| inner.get(node))
        .copied()
        .unwrap_or(0)
}

fn bump(map: &mut BTreeMap<NodeId, i64>, node: &NodeId, by: i64) {
    // The key is only copied for a new node: this runs for every copy of every unit.
    match map.get_mut(node) {
        Some(count) => *count += by,
        None => {
            map.insert(node.clone(), by);
        }
    }
}

fn bump_index(
    map: &mut BTreeMap<IndexUuid, BTreeMap<NodeId, i64>>,
    uuid: IndexUuid,
    node: &NodeId,
    by: i64,
) {
    if let Some(inner) = map.get_mut(&uuid) {
        bump(inner, node, by);
    } else {
        let mut inner = BTreeMap::new();
        inner.insert(node.clone(), by);
        map.insert(uuid, inner);
    }
}

impl<'a> Placement<'a> {
    pub(crate) fn new_with_disk(
        settings: &AllocationSettings,
        nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &'a [NodeId],
        indices: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
        placement_version: u32,
        disk_levels: BTreeMap<NodeId, DiskUsageLevel>,
    ) -> Self {
        let strict = nodes.values().filter(|n| n.is_data()).count() >= 2;
        let weighted_balance = placement_version >= INDEX_BALANCE_PLACEMENT_VERSION;
        let mut placement = Self {
            nodes,
            order,
            rank: order.iter().enumerate().map(|(i, n)| (n, i)).collect(),
            rules: Rules::read(settings, strict, weighted_balance),
            facts: nodes
                .iter()
                .filter(|(_, n)| n.is_data())
                .map(|(id, n)| (id.clone(), NodeFacts::of(n)))
                .collect(),
            primaries: BTreeMap::new(),
            copies: BTreeMap::new(),
            shards: BTreeMap::new(),
            primary_shards: BTreeMap::new(),
            index_shards: BTreeMap::new(),
            index_primary_shards: BTreeMap::new(),
            index_copies: BTreeMap::new(),
            disk_levels,
            #[cfg(test)]
            steps: PlanSteps::default(),
        };
        for meta in indices.values() {
            let split = meta.is_split();
            for (unit, alloc) in meta.unit_allocations() {
                let wanted = placement.counted_wanted(alloc, meta.settings.number_of_replicas);
                placement.account_raw(
                    meta.uuid,
                    split,
                    meta.unit_shards(unit),
                    &wanted,
                    alloc.primary.as_ref(),
                    &alloc.moves,
                    1,
                );
                #[cfg(test)]
                {
                    placement.steps.units_accounted += 1;
                }
            }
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

    #[allow(clippy::too_many_arguments)]
    fn account_raw(
        &mut self,
        uuid: IndexUuid,
        split: bool,
        shards: u32,
        wanted: &[NodeId],
        primary: Option<&NodeId>,
        moves: &[CopyMove],
        sign: i64,
    ) {
        let shards = i64::from(shards) * sign;
        for node in wanted {
            bump(&mut self.copies, node, sign);
            bump(&mut self.shards, node, shards);
            if split {
                bump_index(&mut self.index_copies, uuid, node, sign);
                bump_index(&mut self.index_shards, uuid, node, shards);
            }
        }
        if let Some(primary) = primary {
            bump(&mut self.primaries, primary, sign);
            bump(&mut self.primary_shards, primary, shards);
            if split {
                bump_index(&mut self.index_primary_shards, uuid, primary, shards);
            }
            // Reserve the target of a running primary move against primary (and shard) limits
            // so concurrent moves cannot exceed `total_primary_shards_per_node` or
            // `total_shards_per_node` (gated on v6 for deterministic pre-v6 replay).
            if self.rules.weighted_balance
                && let Some(target) = moves.iter().find(|m| m.from == *primary).map(|m| &m.to)
            {
                if !wanted.contains(target) {
                    bump(&mut self.shards, target, shards);
                    if split {
                        bump_index(&mut self.index_shards, uuid, target, shards);
                    }
                }
                bump(&mut self.primary_shards, target, shards);
                if split {
                    bump_index(&mut self.index_primary_shards, uuid, target, shards);
                }
            }
        }
    }

    fn account(
        &mut self,
        s: &Subject,
        wanted: &[NodeId],
        primary: Option<&NodeId>,
        moves: &[CopyMove],
        sign: i64,
    ) {
        self.account_raw(s.uuid, s.split, s.shards, wanted, primary, moves, sign);
    }

    /// What the planner needs to know about an allocation unit with these settings.
    pub(crate) fn subject(
        &self,
        uuid: IndexUuid,
        split: bool,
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
            uuid,
            split,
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

    pub(crate) fn subject_of_unit(&self, meta: &IndexMetadata, unit: u32) -> Subject {
        self.subject(
            meta.uuid,
            meta.is_split(),
            meta.unit_shards(unit),
            meta.settings.number_of_replicas,
            meta.settings.number_of_replicas,
            &meta.settings.extra,
        )
    }

    /// Committed disk watermark level for `node`; unknown usage counts as [`DiskUsageLevel::Normal`].
    fn disk_level(&self, node: &NodeId) -> DiskUsageLevel {
        if !self.rules.disk_active() {
            return DiskUsageLevel::Normal;
        }
        self.disk_levels
            .get(node)
            .copied()
            .unwrap_or(DiskUsageLevel::Normal)
    }

    /// Whether the node may hold a copy of the index: present, a data node, allowed by disk
    /// watermarks, and, with two data nodes or more, allowed by the filters and the limits.
    fn passes(&self, s: &Subject, node: &NodeId, primary: bool) -> bool {
        self.passes_with(s, node, primary, false)
    }

    /// Same as [`Self::passes`], allowing OpenSearch's `skipLowThresholdChecks` for a freshly
    /// created empty primary (allowed above `low`, still refused above `high`).
    fn passes_with(&self, s: &Subject, node: &NodeId, primary: bool, skip_low_disk: bool) -> bool {
        if !self.present_data(node) {
            return false;
        }
        match self.disk_level(node) {
            DiskUsageLevel::High | DiskUsageLevel::FloodStage => return false,
            DiskUsageLevel::Low if !skip_low_disk => return false,
            DiskUsageLevel::Normal | DiskUsageLevel::Low => {}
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
        let idx_total = if s.split {
            count_index(&self.index_shards, s.uuid, node)
        } else {
            0
        };
        if s.index_total > 0 && idx_total + shards > s.index_total {
            return false;
        }
        let idx_primaries = if s.split {
            count_index(&self.index_primary_shards, s.uuid, node)
        } else {
            0
        };
        if primary && s.index_primaries > 0 && idx_primaries + shards > s.index_primaries {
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

    /// Copies of index `s` held by `node` (always `0` when the index is not split and `node` is
    /// not counted for the current unit).
    fn index_copy_count(&self, s: &Subject, node: &NodeId) -> i64 {
        if s.split {
            count_index(&self.index_copies, s.uuid, node)
        } else {
            0
        }
    }

    /// Primary copies of index `s` held by `node` (for split indices; `0` for whole indices).
    fn index_primary_count(&self, s: &Subject, node: &NodeId) -> i64 {
        if s.split {
            count_index(&self.index_primary_shards, s.uuid, node)
        } else {
            0
        }
    }

    /// Relative balance weight of `node` for placing a copy of `s`.
    /// Equivalent to OpenSearch's `theta0 * (node_copies - avg_copies) + theta1 * (node_index_copies - avg_index_copies)`
    /// because the averages are constant across all candidates for the same index.
    fn weight_key(&self, s: &Subject, node: &NodeId) -> OrdF64 {
        let total = count(&self.copies, node) as f64;
        let idx = self.index_copy_count(s, node) as f64;
        OrdF64(self.rules.theta0 * total + self.rules.theta1 * idx)
    }

    /// Difference `weight(src, s) - weight(dst, s)` with averages canceled algebraically.
    fn weight_diff(&self, src_total: i64, dst_total: i64, src_idx: i64, dst_idx: i64) -> f64 {
        self.rules.theta0 * ((src_total - dst_total) as f64)
            + self.rules.theta1 * ((src_idx - dst_idx) as f64)
    }

    /// Relative primary balance weight of `node` for `s` when `prefer_primary` is enabled.
    fn primary_weight_key(&self, s: &Subject, node: &NodeId) -> OrdF64 {
        let total = count(&self.primaries, node) as f64;
        let idx = self.index_primary_count(s, node) as f64;
        OrdF64(self.rules.theta0 * total + self.rules.theta1 * idx)
    }

    /// Present candidate with the fewest primaries; ties by order, then id.
    fn pick<'n>(&self, candidates: impl Iterator<Item = &'n NodeId>) -> Option<NodeId> {
        self.pick_by(
            candidates,
            |n| self.present(n),
            |n| count(&self.primaries, n),
        )
    }

    /// Present candidate for a new primary copy: at placement version 6 spreads primaries of the
    /// same index first, then total primaries (or weighted primaries when `prefer_primary` is
    /// enabled); before version 6 picks by total primaries only (1.2.1 behavior).
    fn pick_fresh_primary<'n>(
        &self,
        s: &Subject,
        candidates: impl Iterator<Item = &'n NodeId>,
        skip_low_disk: bool,
    ) -> Option<NodeId> {
        if !self.rules.weighted_balance {
            return self.pick_by(
                candidates,
                |n| self.passes(s, n, true),
                |n| count(&self.primaries, n),
            );
        }
        if self.rules.prefer_primary {
            self.pick_by(
                candidates,
                |n| self.passes_with(s, n, true, skip_low_disk),
                |n| (self.primary_weight_key(s, n), self.weight_key(s, n)),
            )
        } else {
            self.pick_by(
                candidates,
                |n| self.passes_with(s, n, true, skip_low_disk),
                |n| (self.index_primary_count(s, n), count(&self.primaries, n)),
            )
        }
    }

    /// Allowed node with the lowest balance weight (or fewest total copies before version 6) that
    /// is not in `wanted`.
    fn least_loaded(&self, s: &Subject, wanted: &[NodeId], primary: bool) -> Option<NodeId> {
        self.least_loaded_with(s, wanted, primary, false)
    }

    fn least_loaded_with(
        &self,
        s: &Subject,
        wanted: &[NodeId],
        primary: bool,
        skip_low_disk: bool,
    ) -> Option<NodeId> {
        if !self.rules.weighted_balance {
            return self.pick_by(
                self.order.iter().filter(|n| !wanted.contains(n)),
                |n| self.passes_with(s, n, primary, skip_low_disk),
                |n| count(&self.copies, n),
            );
        }
        if primary && self.rules.prefer_primary {
            self.pick_by(
                self.order.iter().filter(|n| !wanted.contains(n)),
                |n| self.passes_with(s, n, primary, skip_low_disk),
                |n| (self.primary_weight_key(s, n), self.weight_key(s, n)),
            )
        } else {
            self.pick_by(
                self.order.iter().filter(|n| !wanted.contains(n)),
                |n| self.passes_with(s, n, primary, skip_low_disk),
                |n| self.weight_key(s, n),
            )
        }
    }

    /// Drops the places that are not needed: places without a copy first, then the replicas on
    /// the heaviest nodes (or fullest by total copies before version 6); the primary stays.
    fn shrink(&self, s: &Subject, wanted: &mut Vec<NodeId>, want_n: usize, cur: &IndexAllocation) {
        while wanted.len() > want_n {
            let victim = if self.rules.weighted_balance {
                wanted
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, n)| {
                        (
                            u8::from(cur.in_sync.contains(*n)),
                            u8::from(cur.primary.as_ref() == Some(*n)),
                            std::cmp::Reverse(self.weight_key(s, n)),
                            std::cmp::Reverse(self.rank(n)),
                        )
                    })
                    .map(|(i, _)| i)
            } else {
                wanted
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
                    .map(|(i, _)| i)
            };
            match victim {
                Some(i) => {
                    wanted.remove(i);
                }
                None => break,
            }
        }
    }

    /// Adds the least loaded allowed nodes until `want_n` places are chosen.
    /// For a freshly created empty primary (`fresh_empty_primary`), OpenSearch's
    /// `skipLowThresholdChecks` permits placing that primary above the low watermark (still
    /// refusing high/flood-stage).
    fn fill_with(
        &self,
        s: &Subject,
        wanted: &mut Vec<NodeId>,
        want_n: usize,
        fresh_empty_primary: bool,
    ) {
        while wanted.len() < want_n {
            let allow_low_fallback = fresh_empty_primary && wanted.is_empty();
            // Prefer nodes below the low watermark; only place a fresh empty primary on a Low node
            // when no Normal node is eligible (OpenSearch's `skipLowThresholdChecks`).
            let node = self
                .least_loaded_with(s, wanted, allow_low_fallback, false)
                .or_else(|| {
                    allow_low_fallback
                        .then(|| self.least_loaded_with(s, wanted, true, true))
                        .flatten()
                });
            match node {
                Some(node) => wanted.push(node),
                None => break,
            }
        }
    }

    fn fill(&self, s: &Subject, wanted: &mut Vec<NodeId>, want_n: usize) {
        self.fill_with(s, wanted, want_n, false);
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
        // Keep unit placement frozen while copies split their files on disk so no move or
        // recovery starts from an unconverted copy.
        if cur.is_converting() {
            return cur.clone();
        }
        let want_n = (s.replicas as usize).saturating_add(1);
        let fresh = cur.in_sync.is_empty();
        let mut wanted = if fresh {
            Vec::new()
        } else {
            self.counted_wanted(cur, s.stored_replicas).into_owned()
        };
        self.shrink(s, &mut wanted, want_n, cur);
        self.fill_with(s, &mut wanted, want_n, fresh && cur.primary.is_none());
        let mut next = cur.clone();
        next.wanted = wanted;
        if !fresh {
            self.evacuate(s, &mut next);
        }

        if next.primary.is_none() {
            let pick = if fresh {
                if self.allocation_enabled(s, true, true) {
                    self.pick_fresh_primary(s, next.wanted.iter(), true)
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
        let new_primaries = self.allocation_enabled(s, true, false);
        let recovering =
            next.wanted
                .iter()
                .filter(|n| {
                    // With `allocation.enable=primaries`, a primary's relocation target must still
                    // recover or the move slot stays occupied forever (gated on v6).
                    let primary_move_target = self.rules.weighted_balance
                        && next.primary.as_ref().is_some_and(|p| {
                            next.moves.iter().any(|m| m.from == *p && m.to == **n)
                        });
                    self.present(n)
                        && !next.in_sync.contains(n)
                        && (new_copies
                            || (primary_move_target && new_primaries)
                            || cur.recovering.contains(n))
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
        #[cfg(test)]
        {
            self.steps.units_reconciled += 1;
        }
        let old = self.counted_wanted(accounted, s.stored_replicas);
        self.account(s, &old, accounted.primary.as_ref(), &accounted.moves, -1);
        let next = self.plan(s, cur);
        self.account(s, &next.wanted, next.primary.as_ref(), &next.moves, 1);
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
        self.account(s, &old, cur.primary.as_ref(), &cur.moves, -1);
        let next = self.node_left_inner(cur, node);
        let new = self.counted_wanted(&next, s.stored_replicas);
        self.account(s, &new, next.primary.as_ref(), &next.moves, 1);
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
        next.converting.retain(|n| n != node);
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
            && a.converting.is_empty()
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

    /// Whether moving a copy of `w` from `src` to `dst` is permitted by settings and filters.
    fn can_move_unit(&self, w: &Work, src: &NodeId, dst: &NodeId) -> bool {
        let holds_primary = w.alloc.primary.as_ref() == Some(src);
        !w.alloc.wanted.contains(dst)
            && w.subject.rebalance.allows(holds_primary)
            && self.allocation_enabled(&w.subject, holds_primary, false)
            && self.passes(&w.subject, dst, holds_primary)
    }

    /// Number of copies of `w`'s index that `node` holds (`1` if whole and present, `0` otherwise;
    /// full per-index copy count when split).
    fn unit_index_copies(&self, w: &Work, node: &NodeId) -> i64 {
        if w.subject.split {
            count_index(&self.index_copies, w.subject.uuid, node)
        } else {
            i64::from(w.alloc.wanted.contains(node))
        }
    }

    /// Primary copy difference `(src_primaries - dst_primaries, src_idx_primaries - dst_idx_primaries)`
    /// as a weighted difference for `prefer_primary`.
    fn primary_weight_diff(&self, w: &Work, src: &NodeId, dst: &NodeId) -> f64 {
        let p_src = count(&self.primaries, src);
        let p_dst = count(&self.primaries, dst);
        let ip_src = if w.subject.split {
            count_index(&self.index_primary_shards, w.subject.uuid, src)
        } else {
            1
        };
        let ip_dst = if w.subject.split {
            count_index(&self.index_primary_shards, w.subject.uuid, dst)
        } else {
            0
        };
        self.weight_diff(p_src, p_dst, ip_src, ip_dst)
    }

    /// Maximum `(max_node_copies - min_node_copies)` across present data nodes for any split index
    /// (returns `0` when there are no split indices).
    fn max_split_index_spread(&self, nodes: &[&'a NodeId]) -> i64 {
        let mut best = 0i64;
        for per_node in self.index_copies.values() {
            let mut low = i64::MAX;
            let mut high = i64::MIN;
            for n in nodes {
                let c = count(per_node, n);
                low = low.min(c);
                high = high.max(c);
            }
            if high > low {
                best = best.max(high - low);
            }
        }
        best
    }

    /// Best eligible unit move from `src` to `dst` above `min_diff`.
    /// Prefers higher weight difference, then replicas before primaries.
    #[allow(clippy::too_many_arguments)]
    fn best_move_between(
        &mut self,
        work: &[Work],
        held: &BTreeMap<&NodeId, Vec<usize>>,
        moved: &[bool],
        src: &NodeId,
        dst: &NodeId,
        src_total: i64,
        dst_total: i64,
        min_diff: f64,
        stop_at_idx_diff: i64,
    ) -> Option<(usize, f64)> {
        let list = held.get(src)?;
        let mut best: Option<(usize, bool, f64)> = None;
        for primary_pass in [false, true] {
            for &i in list {
                #[cfg(test)]
                {
                    self.steps.rebalance_checks += 1;
                }
                let w = &work[i];
                let holds_primary = w.alloc.primary.as_ref() == Some(src);
                if moved[i] || holds_primary != primary_pass || !self.can_move_unit(w, src, dst) {
                    continue;
                }
                let src_idx = self.unit_index_copies(w, src);
                let dst_idx = self.unit_index_copies(w, dst);
                let idx_diff = src_idx - dst_idx;
                let diff = self.weight_diff(src_total, dst_total, src_idx, dst_idx);
                if diff <= min_diff {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, best_primary, best_diff)) => {
                        diff > best_diff + WEIGHT_EPS
                            || ((diff - best_diff).abs() <= WEIGHT_EPS
                                && !holds_primary
                                && best_primary)
                    }
                };
                if better {
                    best = Some((i, holds_primary, diff));
                    if !primary_pass && idx_diff >= stop_at_idx_diff {
                        return Some((i, diff));
                    }
                }
            }
            if let Some((i, _, diff)) = best {
                return Some((i, diff));
            }
        }
        None
    }

    /// Best move of a copy belonging to a split index whose copy spread across `nodes` is at least
    /// `2`, so per-index imbalances are fixed even when total copies per node are equal.
    fn find_split_index_move(
        &mut self,
        work: &[Work],
        held_by_index: &BTreeMap<IndexUuid, Vec<usize>>,
        moved: &[bool],
        nodes: &[&'a NodeId],
        min_diff: f64,
    ) -> Option<(usize, NodeId, NodeId, f64)> {
        let mut best: Option<(usize, NodeId, NodeId, bool, f64)> = None;
        for (uuid, per_node) in &self.index_copies {
            let mut per_node_counts: Vec<(i64, usize, &NodeId)> = nodes
                .iter()
                .map(|n| (count(per_node, n), self.rank(n), *n))
                .collect();
            let low = per_node_counts.iter().map(|x| x.0).min().unwrap_or(0);
            let high = per_node_counts.iter().map(|x| x.0).max().unwrap_or(0);
            if high - low < 2 {
                continue;
            }
            let Some(unit_indices) = held_by_index.get(uuid) else {
                continue;
            };
            per_node_counts.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
            for &(src_idx, _, src) in &per_node_counts {
                if src_idx - low < 2 {
                    break;
                }
                let src_total = count(&self.copies, src);
                for &(dst_idx, _, dst) in per_node_counts.iter().rev() {
                    if src_idx - dst_idx < 2 {
                        break;
                    }
                    let dst_total = count(&self.copies, dst);
                    let diff = self.weight_diff(src_total, dst_total, src_idx, dst_idx);
                    if diff <= min_diff {
                        continue;
                    }
                    let already_better = best
                        .as_ref()
                        .is_some_and(|(_, _, _, _, d)| diff <= *d + WEIGHT_EPS);
                    if already_better {
                        continue;
                    }
                    for primary_pass in [false, true] {
                        let mut picked = false;
                        for &i in unit_indices {
                            let w = &work[i];
                            if moved[i] || !w.alloc.wanted.contains(src) {
                                continue;
                            }
                            let holds_primary = w.alloc.primary.as_ref() == Some(src);
                            if holds_primary != primary_pass {
                                continue;
                            }
                            #[cfg(test)]
                            {
                                self.steps.rebalance_checks += 1;
                            }
                            if !self.can_move_unit(w, src, dst) {
                                continue;
                            }
                            best = Some((i, src.clone(), dst.clone(), holds_primary, diff));
                            picked = true;
                            break;
                        }
                        if picked {
                            break;
                        }
                    }
                }
            }
        }
        best.map(|(i, src, dst, _, diff)| (i, src, dst, diff))
    }

    /// When `balance.prefer_primary` is enabled, finds a primary copy whose move strictly improves
    /// primary balance without violating the total/index balance threshold in the wrong direction.
    fn find_prefer_primary_move(
        &mut self,
        work: &[Work],
        held: &BTreeMap<&NodeId, Vec<usize>>,
        moved: &[bool],
        nodes: &[&'a NodeId],
        min_diff: f64,
    ) -> Option<(usize, NodeId, NodeId)> {
        let mut sources: Vec<(i64, usize, &NodeId)> = nodes
            .iter()
            .map(|n| (count(&self.primaries, n), self.rank(n), *n))
            .collect();
        let mut targets = sources.clone();
        sources.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        targets.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut best: Option<(usize, NodeId, NodeId, f64)> = None;
        for (p_heavy, _, src) in &sources {
            for (p_light, _, dst) in &targets {
                if p_heavy <= p_light {
                    break;
                }
                let Some(list) = held.get(src) else {
                    continue;
                };
                let src_total = count(&self.copies, src);
                let dst_total = count(&self.copies, dst);
                for &i in list {
                    let w = &work[i];
                    if moved[i] || w.alloc.primary.as_ref() != Some(src) {
                        continue;
                    }
                    #[cfg(test)]
                    {
                        self.steps.rebalance_checks += 1;
                    }
                    if !self.can_move_unit(w, src, dst) {
                        continue;
                    }
                    let src_idx = self.unit_index_copies(w, src);
                    let dst_idx = self.unit_index_copies(w, dst);
                    let copy_diff = self.weight_diff(src_total, dst_total, src_idx, dst_idx);
                    // Only allow a primary-balancing move if the regular pass cannot immediately
                    // undo it in the opposite direction (`2.0 - copy_diff <= min_diff`).
                    if copy_diff < 2.0 - min_diff {
                        continue;
                    }
                    let p_diff = self.primary_weight_diff(w, src, dst);
                    if p_diff <= min_diff {
                        continue;
                    }
                    if best
                        .as_ref()
                        .is_none_or(|(_, _, _, d)| p_diff > *d + WEIGHT_EPS)
                    {
                        best = Some((i, (*src).clone(), (*dst).clone(), p_diff));
                    }
                }
            }
        }
        best.map(|(i, src, dst, _)| (i, src, dst))
    }

    /// Pre-v6 move selection: first eligible unit whose copy on `src` may move to `dst`;
    /// copies of replicas go first (exact 1.2.1 behavior).
    fn find_move_legacy(
        &mut self,
        work: &[Work],
        held: &BTreeMap<&NodeId, Vec<usize>>,
        moved: &[bool],
        src: &NodeId,
        dst: &NodeId,
    ) -> Option<usize> {
        let list = held.get(src)?;
        for primary_pass in [false, true] {
            for &i in list {
                #[cfg(test)]
                {
                    self.steps.rebalance_checks += 1;
                }
                let w = &work[i];
                let holds_primary = w.alloc.primary.as_ref() == Some(src);
                if moved[i] || holds_primary != primary_pass || !self.can_move_unit(w, src, dst) {
                    continue;
                }
                return Some(i);
            }
        }
        None
    }

    /// Pre-v6 rebalance: moves copies from fullest to emptiest node until total difference < 2.
    fn rebalance_legacy(
        &mut self,
        work: &mut [Work],
        nodes: &[&'a NodeId],
        held: &BTreeMap<&NodeId, Vec<usize>>,
        mut moving: usize,
        limit: usize,
    ) {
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
                    if let Some(i) = self.find_move_legacy(work, held, &moved, src, dst) {
                        found = Some((i, (*src).clone(), (*dst).clone()));
                        break 'search;
                    }
                }
            }
            let Some((i, src, dst)) = found else {
                break;
            };
            let before = work[i].alloc.clone();
            self.account(
                &work[i].subject,
                &before.wanted,
                before.primary.as_ref(),
                &before.moves,
                -1,
            );
            let mut changed = before;
            changed.redirect(&src, &dst);
            let next = self.plan(&work[i].subject, &changed);
            self.account(
                &work[i].subject,
                &next.wanted,
                next.primary.as_ref(),
                &next.moves,
                1,
            );
            work[i].alloc = next;
            moved[i] = true;
            moving += 1;
            started += 1;
        }
    }

    /// Moves copies to lower the weighted total + per-index imbalance until no move exceeds the
    /// configured threshold, as far as `cluster_concurrent_rebalance` and the other settings allow.
    /// A unit moves at most once per run.
    ///
    /// High-watermark evacuations are intentionally NOT run here because `Placement` has no
    /// ephemeral shard sizes; the leader plans them with per-shard sizes and commits `MoveCopy`.
    pub(crate) fn rebalance(&mut self, work: &mut [Work]) {
        let limit = usize::try_from(self.rules.concurrent).unwrap_or(usize::MAX);
        let mut moving = work.iter().filter(|w| w.alloc.is_moving()).count();
        if moving >= limit {
            return;
        }
        let order: &'a [NodeId] = self.order;
        let nodes: Vec<&'a NodeId> = order.iter().filter(|n| self.present_data(n)).collect();
        if nodes.len() < 2 {
            return;
        }
        let mut held: BTreeMap<&NodeId, Vec<usize>> =
            nodes.iter().map(|n| (*n, Vec::new())).collect();
        let mut held_by_index: BTreeMap<IndexUuid, Vec<usize>> = BTreeMap::new();
        for (i, w) in work.iter().enumerate() {
            if self.stable(w) {
                if self.rules.weighted_balance && w.subject.split {
                    held_by_index.entry(w.subject.uuid).or_default().push(i);
                }
                for node in &w.alloc.wanted {
                    if let Some(list) = held.get_mut(node) {
                        list.push(i);
                    }
                }
            }
        }
        if !self.rules.weighted_balance {
            if !self.rebalance_allowed(work) {
                return;
            }
            self.rebalance_legacy(work, &nodes, &held, moving, limit);
            return;
        }
        let min_diff = self.rules.move_threshold();
        let mut moved = vec![false; work.len()];
        let mut started = 0usize;

        if !self.rebalance_allowed(work) {
            return;
        }

        while moving < limit && started < MAX_MOVES_PER_RUN {
            let mut sources: Vec<(i64, usize, &NodeId)> = nodes
                .iter()
                .map(|n| (count(&self.copies, n), self.rank(n), *n))
                .collect();
            let mut targets = sources.clone();
            sources.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
            targets.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            let max_total = sources[0].0;
            let min_total = targets[0].0;
            let max_idx_spread = self.max_split_index_spread(&nodes).max(1);
            let mut found: Option<(usize, NodeId, NodeId, f64)> = None;

            if self.weight_diff(max_total, min_total, max_idx_spread, 0) > min_diff {
                // First look at split indices whose copy count differs by >= 2 across nodes;
                // this catches per-index imbalances even when total node counts are equal.
                if self.rules.theta1 > 0.0 && max_idx_spread >= 2 {
                    found =
                        self.find_split_index_move(work, &held_by_index, &moved, &nodes, min_diff);
                }
                // Then look at total-heavy -> total-light pairs that can still beat the best move
                // (or threshold). For whole indices, `idx_diff` is always `1`.
                let mut best_floor = found.as_ref().map_or(min_diff, |x| x.3 + WEIGHT_EPS);
                'search: for &(heavy, _, src) in &sources {
                    if self.weight_diff(heavy, min_total, max_idx_spread, 0) <= best_floor {
                        break;
                    }
                    for &(light, _, dst) in &targets {
                        if heavy - light <= 0 {
                            break;
                        }
                        if self.weight_diff(heavy, light, max_idx_spread, 0) <= best_floor {
                            break;
                        }
                        if let Some((i, diff)) = self.best_move_between(
                            work,
                            &held,
                            &moved,
                            src,
                            dst,
                            heavy,
                            light,
                            best_floor,
                            max_idx_spread,
                        ) {
                            found = Some((i, src.clone(), dst.clone(), diff));
                            best_floor = diff + WEIGHT_EPS;
                            // A heaviest-to-lightest replica move with maximum index spread cannot
                            // be beaten by any other pair.
                            if heavy == max_total
                                && light == min_total
                                && diff + WEIGHT_EPS
                                    >= self.weight_diff(max_total, min_total, max_idx_spread, 0)
                            {
                                break 'search;
                            }
                        }
                    }
                }
            }

            let chosen = match found {
                Some((i, src, dst, _)) => Some((i, src, dst)),
                None if self.rules.prefer_primary => {
                    self.find_prefer_primary_move(work, &held, &moved, &nodes, min_diff)
                }
                None => None,
            };
            let Some((i, src, dst)) = chosen else {
                break;
            };
            let before = work[i].alloc.clone();
            self.account(
                &work[i].subject,
                &before.wanted,
                before.primary.as_ref(),
                &before.moves,
                -1,
            );
            let mut changed = before;
            changed.redirect(&src, &dst);
            let next = self.plan(&work[i].subject, &changed);
            self.account(
                &work[i].subject,
                &next.wanted,
                next.primary.as_ref(),
                &next.moves,
                1,
            );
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
        self.account(s, &old, cur.primary.as_ref(), &cur.moves, -1);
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
            self.account(s, &next.wanted, next.primary.as_ref(), &next.moves, 1);
        });
        if result.is_err() {
            self.account(s, &old, cur.primary.as_ref(), &cur.moves, 1);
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
        self.account(s, &old, cur.primary.as_ref(), &cur.moves, -1);
        let mut changed = cur.clone();
        changed.redirect(&to, &from);
        let next = self.plan(s, &changed);
        self.account(s, &next.wanted, next.primary.as_ref(), &next.moves, 1);
        Ok(next)
    }

    /// Checks whether allocation deciders permit placing a replica of `s` on `to`.
    /// Returns `(decider, explanation)` on refusal.
    fn replica_refusal(&self, s: &Subject, to: &NodeId) -> Option<(&'static str, String)> {
        if !self.allocation_enabled(s, false, false) {
            return Some((
                "enable",
                "allocation is not enabled for this copy".to_owned(),
            ));
        }
        if !self.rules.strict {
            return None;
        }
        let facts = self.facts.get(to)?;
        if let Some(reason) = s
            .filters
            .refusal(facts)
            .or_else(|| self.rules.filters.refusal(facts))
        {
            return Some(("filter", reason));
        }
        let shards = i64::from(s.shards);
        let idx_total = if s.split {
            count_index(&self.index_shards, s.uuid, to)
        } else {
            0
        };
        if s.index_total > 0 && idx_total + shards > s.index_total {
            return Some((
                "shards_limit",
                format!(
                    "too many shards for this index on the node, limit [{}]",
                    s.index_total
                ),
            ));
        }
        if self.rules.total > 0 && count(&self.shards, to) + shards > self.rules.total {
            return Some((
                "shards_limit",
                format!("too many shards on the node, limit [{}]", self.rules.total),
            ));
        }
        None
    }

    /// Allocates one unassigned replica slot of `cur` onto `to` (reroute `allocate_replica`).
    pub(crate) fn allocate_replica(
        &mut self,
        s: &Subject,
        cur: &IndexAllocation,
        index_name: &str,
        shard: u32,
        to: &NodeId,
    ) -> Result<IndexAllocation, String> {
        let Some(node) = self.nodes.get(to) else {
            return Err(format!("failed to resolve [{to}], no matching nodes"));
        };
        if !node.is_data() {
            return Err(format!(
                "[allocate_replica] allocation can only be done on data nodes, not [{to}]"
            ));
        }
        if !node.present {
            return Err(format!(
                "[allocate_replica] could not find [{to}] among the routing nodes"
            ));
        }
        if cur.primary.is_none() {
            return Err(format!(
                "[allocate_replica] trying to allocate a replica shard [{index_name}][{shard}], while corresponding primary shard is still unassigned"
            ));
        }
        if assigned_replica_count(cur) >= s.replicas as usize {
            return Err(format!(
                "[allocate_replica] all copies of [{index_name}][{shard}] are already assigned. Use the move allocation command instead"
            ));
        }
        if cur.is_converting() {
            return Err(format!(
                "[allocate_replica] shard [{index_name}][{shard}] is converting its shard layout"
            ));
        }
        let already_on_node = cur.primary.as_ref() == Some(to)
            || cur.in_sync.contains(to)
            || cur.recovering.contains(to)
            || cur.moves.iter().any(|m| m.to == *to);
        if already_on_node {
            return Err(format!(
                "[allocate_replica] allocation of [{index_name}][{shard}] on node [{to}] is not allowed, reason: NO(the shard cannot be allocated to the same node on which a copy of the shard already exists)"
            ));
        }
        let old = self.counted_wanted(cur, s.stored_replicas);
        self.account(s, &old, cur.primary.as_ref(), &cur.moves, -1);
        let refusal = self.replica_refusal(s, to);
        self.account(s, &old, cur.primary.as_ref(), &cur.moves, 1);
        if let Some((_, reason)) = refusal {
            return Err(format!(
                "[allocate_replica] allocation of [{index_name}][{shard}] on node [{to}] is not allowed, reason: NO({reason})"
            ));
        }
        let mut next = cur.clone();
        if next.wanted.is_empty() {
            next.wanted = self.counted_wanted(cur, s.stored_replicas).into_owned();
        }
        if let Some(primary) = &next.primary
            && !next.wanted.contains(primary)
        {
            next.wanted.push(primary.clone());
        }
        let want_n = (s.replicas as usize).saturating_add(1);
        if !next.wanted.contains(to) {
            if next.wanted.len() >= want_n
                && let Some(pos) = next.wanted.iter().position(|n| {
                    next.primary.as_ref() != Some(n)
                        && !next.in_sync.contains(n)
                        && !next.recovering.contains(n)
                        && !next.moves.iter().any(|m| m.to == *n)
                })
            {
                next.wanted[pos] = to.clone();
            } else {
                next.wanted.push(to.clone());
            }
        }
        next.recovering.push(to.clone());
        Ok(next)
    }

    /// Force-allocates an unassigned primary of `cur` onto `to` (reroute `allocate_stale_primary`
    /// or `allocate_empty_primary`), bumping `primary_term` and `history_id` and replacing the
    /// in-sync set. Allocation deciders are ignored except that `to` must be a present data node.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_primary(
        &mut self,
        s: &Subject,
        cur: &IndexAllocation,
        index_name: &str,
        shard: u32,
        to: &NodeId,
        empty: bool,
        accept_data_loss: bool,
        defer_replicas: bool,
        next_history_id: u64,
    ) -> Result<IndexAllocation, String> {
        let cmd = if empty {
            "allocate_empty_primary"
        } else {
            "allocate_stale_primary"
        };
        let Some(node) = self.nodes.get(to) else {
            return Err(format!("failed to resolve [{to}], no matching nodes"));
        };
        if !node.is_data() {
            return Err(format!(
                "[{cmd}] allocation can only be done on data nodes, not [{to}]"
            ));
        }
        if !node.present {
            return Err(format!(
                "[{cmd}] could not find [{to}] among the routing nodes"
            ));
        }
        // Allow `allocate_stale_primary` with `accept_data_loss: true` to replace a candidate
        // primary stuck below `history_floor` (which keeps `cur.primary` set so it can pull
        // from a returning `history_floor_holder`).
        if cur.primary.is_some() && (empty || !accept_data_loss || cur.history_floor.is_none()) {
            return Err(format!(
                "[{cmd}] primary [{index_name}][{shard}] is already assigned"
            ));
        }
        if !accept_data_loss {
            let label = if empty {
                "an empty primary"
            } else {
                "a stale primary"
            };
            return Err(format!(
                "[{cmd}] allocating {label} for [{index_name}][{shard}] can result in data loss. Please confirm by setting the accept_data_loss parameter to true"
            ));
        }
        if !empty && cur.in_sync.is_empty() {
            return Err(format!(
                "[{cmd}] trying to allocate an existing primary shard [{index_name}][{shard}], while no such shard has ever been active"
            ));
        }
        let old = self.counted_wanted(cur, s.stored_replicas);
        self.account(s, &old, cur.primary.as_ref(), &cur.moves, -1);
        let mut wanted = vec![to.clone()];
        let mut recovering = Vec::new();
        if !defer_replicas && self.allocation_enabled(s, false, false) {
            let want_n = (s.replicas as usize).saturating_add(1);
            self.fill(s, &mut wanted, want_n);
            recovering = wanted
                .iter()
                .filter(|n| self.present(n) && *n != to)
                .cloned()
                .collect();
        }
        let next = IndexAllocation {
            primary_term: cur.primary_term.saturating_add(1),
            primary: Some(to.clone()),
            in_sync: vec![to.clone()],
            recovering,
            wanted,
            moves: Vec::new(),
            recovery_ids: BTreeMap::new(),
            copied_from: BTreeMap::new(),
            converting: Vec::new(),
            history_id: next_history_id,
            empty_primary: empty,
            history_floor: None,
            history_floor_holder: None,
        };
        self.account(s, &next.wanted, next.primary.as_ref(), &next.moves, 1);
        Ok(next)
    }
}

/// Counts assigned replica slots (started, relocating, or initializing), matching
/// [`push_unit_shards`].
fn assigned_replica_count(alloc: &IndexAllocation) -> usize {
    let Some(primary) = &alloc.primary else {
        return 0;
    };
    let successor = |node: &NodeId| alloc.moves.iter().any(|m| m.to == *node);
    let in_sync_replicas = alloc
        .in_sync
        .iter()
        .filter(|n| *n != primary && !successor(n))
        .count();
    let recovering_replicas = alloc.recovering.iter().filter(|n| !successor(n)).count();
    in_sync_replicas + recovering_replicas
}

/// Builds the routing entries of an index from the allocation of each unit.
///
/// When `rest` is empty the index is whole and every logical shard uses `unit0`.
pub(crate) fn derive_shards_units(
    uuid: IndexUuid,
    settings: &IndexSettings,
    unit0: &IndexAllocation,
    rest: &[IndexAllocation],
) -> Vec<ShardRouting> {
    let replicas = settings.number_of_replicas as usize;
    let per_shard = replicas.saturating_add(1);
    let mut shards =
        Vec::with_capacity((settings.number_of_shards as usize).saturating_mul(per_shard));
    for shard_idx in 0..settings.number_of_shards {
        let shard_id = ShardId::new(shard_idx);
        let alloc = if rest.is_empty() || shard_idx == 0 {
            Some(unit0)
        } else {
            rest.get((shard_idx - 1) as usize)
        };
        match alloc {
            Some(alloc) => push_unit_shards(&mut shards, uuid, shard_id, replicas, alloc),
            None => {
                shards.push(unassigned(uuid, shard_id, true));
                for _ in 0..replicas {
                    shards.push(unassigned(uuid, shard_id, false));
                }
            }
        }
    }
    sort_shards_canonically(&mut shards);
    shards
}

fn push_unit_shards(
    shards: &mut Vec<ShardRouting>,
    uuid: IndexUuid,
    shard_id: ShardId,
    replicas: usize,
    alloc: &IndexAllocation,
) {
    let term = PrimaryTerm::new(alloc.primary_term);
    // A copy that is being moved keeps serving, and shows as relocating, until the move is
    // finished. Its successor is not listed as a copy of its own.
    let relocating = |node: &NodeId| alloc.moves.iter().any(|m| m.from == *node);
    let successor = |node: &NodeId| alloc.moves.iter().any(|m| m.to == *node);
    let primary_state = |node: &NodeId| {
        if alloc.converting.contains(node) {
            ShardState::Initializing
        } else if relocating(node) {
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

fn with_unit_plans(
    meta: &IndexMetadata,
    replicas: u32,
    all: Vec<IndexAllocation>,
) -> Arc<IndexMetadata> {
    let mut iter = all.into_iter();
    let allocation = iter.next().unwrap_or_default();
    let shard_allocations: Vec<IndexAllocation> = iter.collect();
    let mut settings = meta.settings.clone();
    settings.number_of_replicas = replicas;
    let shards = derive_shards_units(meta.uuid, &settings, &allocation, &shard_allocations);
    Arc::new(IndexMetadata {
        uuid: meta.uuid,
        name: meta.name.clone(),
        settings,
        mapping: meta.mapping.clone(),
        shards: Arc::from(shards.as_slice()),
        allocation,
        shard_allocations,
    })
}

fn index_not_found(index_uuid: IndexUuid) -> QuorixError {
    QuorixError::IndexNotFound {
        index: index_uuid.to_string(),
        index_uuid: Some(index_uuid.to_string()),
    }
}

fn shard_not_found() -> QuorixError {
    QuorixError::Typed {
        status: 404,
        error_type: "shard_not_found_exception".to_owned(),
        reason: "no such shard".to_owned(),
        caused_by: None,
    }
}

/// The planner a state asks for. Without a placement version it is the one of 1.0.0.
enum Planner<'a> {
    Legacy(LegacyPlacement<'a>),
    Spread(Box<Placement<'a>>),
}

impl Planner<'_> {
    /// The replicas and the allocation of `unit` of `meta` after a change that made `cur` of its
    /// allocation.
    fn reconcile_unit(
        &mut self,
        meta: &IndexMetadata,
        unit: u32,
        cur: &IndexAllocation,
    ) -> (u32, IndexAllocation) {
        match self {
            Self::Legacy(placement) => {
                let replicas = meta.settings.number_of_replicas;
                (replicas, placement.reconcile(cur, replicas))
            }
            Self::Spread(placement) => {
                let subject = placement.subject_of_unit(meta, unit);
                let old = meta.unit_allocation(unit).unwrap_or(cur);
                let next = placement.reconcile(&subject, old, cur);
                (subject.replicas, next)
            }
        }
    }

    fn node_left_unit(
        &mut self,
        meta: &IndexMetadata,
        unit: u32,
        node: &NodeId,
    ) -> IndexAllocation {
        let Some(cur) = meta.unit_allocation(unit) else {
            return IndexAllocation::default();
        };
        match self {
            Self::Legacy(placement) => placement.node_left(cur, node),
            Self::Spread(placement) => {
                let subject = placement.subject_of_unit(meta, unit);
                placement.node_left(&subject, cur, node)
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
        let levels = if self.placement_version >= INDEX_BALANCE_PLACEMENT_VERSION {
            disk_usage_map(self)
                .into_iter()
                .map(|(id, usage)| (id, usage.level))
                .collect()
        } else {
            BTreeMap::new()
        };
        Placement::new_with_disk(
            &AllocationSettings::from_state(self),
            nodes,
            order,
            indices,
            self.placement_version,
            levels,
        )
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

    /// Whether this state describes a cluster rather than a single standalone node.
    #[must_use]
    pub fn is_clustered_state(&self) -> bool {
        self.nodes.len() > 1 || self.placement_version > 0
    }

    pub(super) fn validate_primary_terms(
        &self,
        name: &str,
        settings: &IndexSettings,
        force_split: bool,
        primary_terms: &[u64],
    ) -> QuorixResult<()> {
        if primary_terms.is_empty() {
            return Ok(());
        }
        if self.is_clustered_state() && self.placement_version < PRIMARY_TERM_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "initial primary terms for [{name}] require placement version [{PRIMARY_TERM_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let unit_count = if force_split && settings.number_of_shards > 1 {
            settings.number_of_shards as usize
        } else {
            1
        };
        if primary_terms.len() != unit_count {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "initial primary terms for [{name}] has length {}, expected {unit_count}",
                    primary_terms.len()
                ),
            });
        }
        Ok(())
    }

    /// Builds the metadata of a new index, optionally forcing per-shard layout (e.g. when
    /// restoring a split-index snapshot) and seeding per-unit primary terms before allocation.
    pub(crate) fn new_index_metadata_with_layout(
        &self,
        uuid: IndexUuid,
        name: String,
        mut settings: IndexSettings,
        mapping: IndexMapping,
        force_split: bool,
        initial_primary_terms: &[u64],
    ) -> Arc<IndexMetadata> {
        let unit_count = if force_split && settings.number_of_shards > 1 {
            settings.number_of_shards
        } else {
            1
        };
        let extra_len = (unit_count - 1) as usize;
        let seed_for = |unit: usize| IndexAllocation {
            primary_term: initial_primary_terms.get(unit).copied().unwrap_or(0),
            ..IndexAllocation::default()
        };
        let (allocation, shard_allocations) =
            match self.planner(&self.nodes, &self.data_order, &self.indices) {
                Planner::Legacy(_) if self.data_order.is_empty() => {
                    let alloc = seed_for(0);
                    let extra = (1..unit_count as usize).map(seed_for).collect();
                    (alloc, extra)
                }
                Planner::Legacy(mut placement) => {
                    let alloc = placement.reconcile(&seed_for(0), settings.number_of_replicas);
                    let mut extra = Vec::with_capacity(extra_len);
                    for unit in 1..unit_count as usize {
                        extra.push(
                            placement.reconcile(&seed_for(unit), settings.number_of_replicas),
                        );
                    }
                    (alloc, extra)
                }
                Planner::Spread(mut placement) => {
                    let is_split = placement.rules.weighted_balance && unit_count > 1;
                    let unit_shards = if is_split {
                        1
                    } else {
                        settings.number_of_shards
                    };
                    let subject = placement.subject(
                        uuid,
                        is_split,
                        unit_shards,
                        settings.number_of_replicas,
                        settings.number_of_replicas,
                        &settings.extra,
                    );
                    settings.number_of_replicas = subject.replicas;
                    let empty = IndexAllocation::default();
                    let alloc = placement.reconcile(&subject, &empty, &seed_for(0));
                    let mut extra = Vec::with_capacity(extra_len);
                    for unit in 1..unit_count as usize {
                        extra.push(placement.reconcile(&subject, &empty, &seed_for(unit)));
                    }
                    (alloc, extra)
                }
            };
        let shards = derive_shards_units(uuid, &settings, &allocation, &shard_allocations);
        Arc::new(IndexMetadata {
            uuid,
            name,
            settings,
            mapping,
            shards: Arc::from(shards.as_slice()),
            allocation,
            shard_allocations,
        })
    }

    /// Indices sorted by UUID, the only order in which placement may visit them.
    fn indices_in_order(&self) -> Vec<&Arc<IndexMetadata>> {
        let mut all: Vec<&Arc<IndexMetadata>> = self.indices.values().collect();
        all.sort_by_key(|m| m.uuid);
        all
    }

    /// Plans every allocation unit of `base` for `nodes` and `order`, then moves copies to even
    /// out the unit load; returns the new index map when anything changed.
    fn plan_all(
        &self,
        nodes: &BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &[NodeId],
        base: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> {
        self.plan_all_inner(nodes, order, base).0
    }

    fn plan_all_inner(
        &self,
        nodes: &BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &[NodeId],
        base: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> (Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>>, StepReport) {
        if base.is_empty() {
            return (None, StepReport::default());
        }
        let mut placement = self.placement(nodes, order, base);
        let mut metas: Vec<&Arc<IndexMetadata>> = base.values().collect();
        metas.sort_by_key(|m| m.uuid);
        let mut work: Vec<Work> = Vec::with_capacity(metas.len());
        for meta in metas {
            for (unit, alloc) in meta.unit_allocations() {
                work.push(Work {
                    key: ShardKey::new(meta.uuid, unit),
                    meta: Arc::clone(meta),
                    subject: placement.subject_of_unit(meta, unit),
                    alloc: alloc.clone(),
                });
            }
        }
        for w in &mut work {
            #[cfg(test)]
            {
                placement.steps.units_visited += 1;
            }
            // Most units are where they belong; planning them again would give the same.
            if placement.settled(w) {
                continue;
            }
            let Some(old) = w.meta.unit_allocation(w.key.shard) else {
                continue;
            };
            let next = placement.reconcile(&w.subject, old, old);
            w.alloc = next;
        }
        placement.rebalance(&mut work);
        let mut next: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        let mut start = 0usize;
        while start < work.len() {
            let uuid = work[start].key.uuid;
            let mut end = start + 1;
            while end < work.len() && work[end].key.uuid == uuid {
                end += 1;
            }
            let slice = &work[start..end];
            let meta = &slice[0].meta;
            let replicas = slice[0].subject.replicas;
            let changed = replicas != meta.settings.number_of_replicas
                || slice.iter().any(|w| {
                    meta.unit_allocation(w.key.shard)
                        .is_none_or(|old| w.alloc != *old)
                });
            if changed {
                let all: Vec<IndexAllocation> = slice.iter().map(|w| w.alloc.clone()).collect();
                next.get_or_insert_with(|| base.clone())
                    .insert(uuid, with_unit_plans(meta, replicas, all));
            }
            start = end;
        }
        #[cfg(test)]
        let steps = placement.steps;
        #[cfg(not(test))]
        let steps = ();
        (next, steps)
    }

    /// Re-places every unit; returns the new index map when anything changed.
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
            let mut changed = false;
            let mut replicas = meta.settings.number_of_replicas;
            let mut all = Vec::with_capacity(meta.unit_count() as usize);
            for (unit, old_alloc) in meta.unit_allocations() {
                let (next_replicas, alloc) = planner.reconcile_unit(meta, unit, old_alloc);
                replicas = next_replicas;
                if alloc != *old_alloc {
                    changed = true;
                }
                all.push(alloc);
            }
            if changed {
                next.get_or_insert_with(|| (*self.indices).clone())
                    .insert(meta.uuid, with_unit_plans(meta, replicas, all));
            }
        }
        next
    }

    /// This state with every unit placed again, for a change that can alter the answer of the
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

    #[cfg(test)]
    pub(crate) fn replanned_counted(mut self) -> (Self, PlanSteps) {
        if self.placement_version == 0 {
            return (self, PlanSteps::default());
        }
        let nodes = Arc::clone(&self.nodes);
        let order = Arc::clone(&self.data_order);
        let (indices, steps) = self.plan_all_inner(&nodes, &order, &self.indices);
        if let Some(indices) = indices {
            self.indices = Arc::new(indices);
        }
        (self, steps)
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

    /// Raises the term of every unit whose primary is on `node`, where the planner has not
    /// already done so.
    fn raise_terms_of(
        &self,
        node: &NodeId,
        planned: &mut Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>>,
    ) {
        for meta in self.indices_in_order() {
            let has_primary = meta
                .unit_allocations()
                .any(|(_, alloc)| alloc.primary.as_ref() == Some(node));
            if !has_primary {
                continue;
            }
            let indices = planned.get_or_insert_with(|| (*self.indices).clone());
            let Some(now) = indices.get(&meta.uuid) else {
                continue;
            };
            let mut all = now.clone_unit_allocations();
            let mut changed = false;
            for (unit, old_alloc) in meta.unit_allocations() {
                if old_alloc.primary.as_ref() != Some(node) {
                    continue;
                }
                let Some(cur) = all.get_mut(unit as usize) else {
                    continue;
                };
                if cur.primary_term != old_alloc.primary_term {
                    continue;
                }
                cur.primary_term = cur.primary_term.saturating_add(1);
                changed = true;
            }
            if changed {
                let raised = with_unit_plans(now, now.settings.number_of_replicas, all);
                indices.insert(meta.uuid, raised);
            }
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
            let mut changed = false;
            let mut all = Vec::with_capacity(meta.unit_count() as usize);
            for (unit, old_alloc) in meta.unit_allocations() {
                let alloc = planner.node_left_unit(meta, unit, &node_id);
                if alloc != *old_alloc {
                    changed = true;
                }
                all.push(alloc);
            }
            if changed {
                next.get_or_insert_with(|| (*self.indices).clone()).insert(
                    meta.uuid,
                    with_unit_plans(meta, meta.settings.number_of_replicas, all),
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

        // Drop the node from every unit; a unit with no other in-sync copy blocks the release.
        let mut planner = self.planner(&self.nodes, &self.data_order, &self.indices);
        let mut stripped: Option<CoarseMap<IndexUuid, Arc<IndexMetadata>>> = None;
        for meta in self.indices_in_order() {
            let mut changed = false;
            let mut all = Vec::with_capacity(meta.unit_count() as usize);
            for (unit, old_alloc) in meta.unit_allocations() {
                let mut alloc = planner.node_left_unit(meta, unit, &node_id);
                if alloc.in_sync.contains(&node_id) {
                    let which = if meta.is_split() {
                        format!("shard [{unit}] of index [{}]", meta.name)
                    } else {
                        format!("index [{}]", meta.name)
                    };
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("node [{node_id}] holds the only in-sync copy of {which}"),
                    });
                }
                alloc.wanted.retain(|n| *n != node_id);
                alloc.moves.retain(|m| m.from != node_id && m.to != node_id);
                if alloc != *old_alloc {
                    changed = true;
                }
                all.push(alloc);
            }
            if changed {
                stripped
                    .get_or_insert_with(|| (*self.indices).clone())
                    .insert(
                        meta.uuid,
                        with_unit_plans(meta, meta.settings.number_of_replicas, all),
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

    /// The state with the allocation of one unit replaced and every unit planned again.
    fn index_unit_transition(
        &self,
        meta: &IndexMetadata,
        unit: u32,
        replicas: u32,
        allocation: IndexAllocation,
        delta: ClusterStateDelta,
    ) -> QuorixResult<StateTransition> {
        let mut all = meta.clone_unit_allocations();
        let Some(slot) = all.get_mut(unit as usize) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{unit}] does not exist in index [{}]", meta.name),
            });
        };
        *slot = allocation;
        let mut indices = (*self.indices).clone();
        indices.insert(meta.uuid, with_unit_plans(meta, replicas, all));
        let version = self.next_state_version()?;
        let next_state = ClusterState {
            state_version: version,
            indices: Arc::new(indices),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state.replanned(), delta))
    }

    fn require_shard_placement(&self, shard: u32) -> QuorixResult<()> {
        if shard > 0 && self.placement_version < SHARD_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "shard-level copy changes require placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        Ok(())
    }

    pub(super) fn apply_copy_event(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        node_id: NodeId,
        primary_term: u64,
        started: bool,
        recovery_id: Option<u64>,
    ) -> QuorixResult<StateTransition> {
        self.require_shard_placement(shard)?;
        let delta = if started {
            ClusterStateDelta::CopyStarted {
                index_uuid,
                shard,
                node_id: node_id.clone(),
                primary_term,
                recovery_id,
            }
        } else {
            ClusterStateDelta::CopyFailed {
                index_uuid,
                shard,
                node_id: node_id.clone(),
                primary_term,
            }
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        let conflict = |reason: String| conflicting_unit(meta, shard, reason);
        if primary_term != alloc.primary_term {
            return Err(conflict(format!(
                "primary term {primary_term} of node [{node_id}] is not the current term {}",
                alloc.primary_term
            )));
        }

        let mut next = alloc.clone();
        if started {
            if alloc.is_converting() {
                return Err(conflict("index is converting its shard layout".to_owned()));
            }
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
            if alloc.is_converting()
                && !alloc
                    .in_sync
                    .iter()
                    .any(|n| *n != node_id && !alloc.converting.contains(n))
            {
                return Err(conflict(
                    "cannot fail a copy while no other ready copy exists during conversion"
                        .to_owned(),
                ));
            }
            next.in_sync.retain(|n| *n != node_id);
            next.converting.retain(|n| *n != node_id);
        }

        let mut planner = self.planner(&self.nodes, &self.data_order, &self.indices);
        let (replicas, next) = planner.reconcile_unit(meta, shard, &next);
        self.index_unit_transition(meta, shard, replicas, next, delta)
    }

    /// Moves primary ownership from `node_id` to an explicit in-sync `successor` in one atomic
    /// transition (raising `primary_term` by 1 and moving `node_id` to `recovering`).
    ///
    /// Kept separate from `CopyFailed` so older nodes never interpret a primary `CopyFailed`
    /// differently during log replay. Requires [`STEP_ASIDE_PLACEMENT_VERSION`].
    pub(super) fn apply_step_aside_primary(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        node_id: NodeId,
        successor: NodeId,
        primary_term: u64,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < STEP_ASIDE_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "stepping aside requires placement version [{STEP_ASIDE_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let delta = ClusterStateDelta::StepAsidePrimary {
            index_uuid,
            shard,
            node_id: node_id.clone(),
            successor: successor.clone(),
            primary_term,
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        let conflict = |reason: String| conflicting_unit(meta, shard, reason);
        if primary_term != alloc.primary_term {
            return Err(conflict(format!(
                "primary term {primary_term} of node [{node_id}] is not the current term {}",
                alloc.primary_term
            )));
        }
        if alloc.primary.as_ref() != Some(&node_id) {
            return Err(conflict(format!(
                "node [{node_id}] is not the primary of shard [{shard}]"
            )));
        }
        if successor == node_id {
            return Err(QuorixError::IllegalArgument {
                reason: format!("node [{node_id}] cannot step aside to itself"),
            });
        }
        if alloc.in_sync.len() <= 1 {
            return Err(conflict(
                "the last in-sync copy cannot step aside".to_owned(),
            ));
        }
        if !alloc.in_sync.contains(&successor) {
            return Err(conflict(format!(
                "successor [{successor}] is not in sync on shard [{shard}]"
            )));
        }
        if alloc.converting.contains(&successor) {
            return Err(conflict(format!(
                "successor [{successor}] is converting on shard [{shard}]"
            )));
        }

        let mut next = alloc.clone();
        next.in_sync.retain(|n| *n != node_id);
        next.converting.retain(|n| *n != node_id);
        next.primary = Some(successor);
        next.primary_term = alloc.primary_term.saturating_add(1);

        let mut planner = self.planner(&self.nodes, &self.data_order, &self.indices);
        let (replicas, next) = planner.reconcile_unit(meta, shard, &next);
        self.index_unit_transition(meta, shard, replicas, next, delta)
    }

    /// Raises the monotone `history_floor` lower bound for a shard unit (idempotent max).
    ///
    /// Never cleared on activation; cleared only by `allocate_stale_primary` with
    /// `accept_data_loss: true` (new `history_id`). Requires [`LATEST_PLACEMENT_VERSION`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_raise_history_floor(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        primary_term: u64,
        floor: i64,
        holder: NodeId,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < LATEST_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "raising history floor requires placement version [{LATEST_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let delta = ClusterStateDelta::RaiseHistoryFloor {
            index_uuid,
            shard,
            primary_term,
            floor,
            holder: holder.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        if primary_term != alloc.primary_term {
            return Err(conflicting_unit(
                meta,
                shard,
                format!(
                    "primary term {primary_term} is not the current term {}",
                    alloc.primary_term
                ),
            ));
        }
        if alloc.history_floor.is_some_and(|cur| cur >= floor) {
            return Ok(self.unchanged_transition(delta));
        }
        let mut next = alloc.clone();
        next.history_floor = Some(floor);
        next.history_floor_holder = Some(holder);
        let replicas = meta.settings.number_of_replicas;
        self.index_unit_transition_raw(meta, shard, replicas, next, delta)
    }

    /// Moves the copy of one unit of an index from one node to another (reroute `move`).
    pub(super) fn apply_move_copy(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        from_node: NodeId,
        to_node: NodeId,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        self.require_shard_placement(shard)?;
        let delta = ClusterStateDelta::MoveCopy {
            index_uuid,
            shard,
            from_node: from_node.clone(),
            to_node: to_node.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        if alloc.is_converting() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("index [{}] is converting its shard layout", meta.name),
            });
        }
        let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
        let subject = placement.subject_of_unit(meta, shard);
        let next = placement
            .move_copy(&subject, alloc, &from_node, &to_node)
            .map_err(|reason| QuorixError::IllegalArgument {
                reason: format!("cannot move the copy of index [{}]: {reason}", meta.name),
            })?;
        self.index_unit_transition(meta, shard, subject.replicas, next, delta)
    }

    /// Cancels a move on `shard` that involves `node_id` (reroute `cancel`).
    pub(super) fn apply_cancel_move(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        node_id: NodeId,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        self.require_shard_placement(shard)?;
        let delta = ClusterStateDelta::CancelMove {
            index_uuid,
            shard,
            node_id: node_id.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        if alloc.is_converting() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("index [{}] is converting its shard layout", meta.name),
            });
        }
        let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
        let subject = placement.subject_of_unit(meta, shard);
        let next = placement
            .cancel_move(&subject, alloc, &node_id)
            .map_err(|reason| QuorixError::IllegalArgument {
                reason: format!("cannot cancel the move of index [{}]: {reason}", meta.name),
            })?;
        self.index_unit_transition(meta, shard, subject.replicas, next, delta)
    }

    /// Allocates an unassigned replica slot of `shard` onto `node_id` (reroute
    /// `allocate_replica`). Checks allocation deciders and requires placement version 3.
    pub(super) fn apply_allocate_replica(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        node_id: NodeId,
    ) -> QuorixResult<StateTransition> {
        let delta = ClusterStateDelta::AllocateReplica {
            index_uuid,
            shard,
            node_id: node_id.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(shard_not_found());
        };
        let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
        let subject = placement.subject_of_unit(meta, shard);
        let next = placement
            .allocate_replica(&subject, alloc, &meta.name, shard, &node_id)
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        self.require_history_placement("manual shard allocation")?;
        self.index_unit_transition_raw(meta, shard, subject.replicas, next, delta)
    }

    /// Force-allocates an unassigned primary of `shard` onto `node_id` (reroute
    /// `allocate_stale_primary` / `allocate_empty_primary`) with a new primary term and history.
    /// Requires placement version 3 and `accept_data_loss: true`.
    pub(super) fn apply_allocate_primary(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        node_id: NodeId,
        empty: bool,
        accept_data_loss: bool,
        defer_replicas: bool,
    ) -> QuorixResult<StateTransition> {
        let delta = ClusterStateDelta::AllocatePrimary {
            index_uuid,
            shard,
            node_id: node_id.clone(),
            empty,
            accept_data_loss,
            defer_replicas,
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(shard_not_found());
        };
        let next_version = self.next_state_version()?;
        let next_history = alloc.history_id.saturating_add(1).max(next_version);
        let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
        let subject = placement.subject_of_unit(meta, shard);
        let next = placement
            .allocate_primary(
                &subject,
                alloc,
                &meta.name,
                shard,
                &node_id,
                empty,
                accept_data_loss,
                defer_replicas,
                next_history,
            )
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        self.require_history_placement("manual primary allocation")?;
        self.index_unit_transition_raw(meta, shard, subject.replicas, next, delta)
    }

    /// Replaces one unit's allocation without invoking `replanned()`, preserving explicit manual
    /// placements from immediate evacuation or rebalancing.
    fn index_unit_transition_raw(
        &self,
        meta: &IndexMetadata,
        unit: u32,
        replicas: u32,
        allocation: IndexAllocation,
        delta: ClusterStateDelta,
    ) -> QuorixResult<StateTransition> {
        let mut all = meta.clone_unit_allocations();
        let Some(slot) = all.get_mut(unit as usize) else {
            return Err(shard_not_found());
        };
        *slot = allocation;
        let mut indices = (*self.indices).clone();
        indices.insert(meta.uuid, with_unit_plans(meta, replicas, all));
        let version = self.next_state_version()?;
        let next_state = ClusterState {
            state_version: version,
            indices: Arc::new(indices),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state, delta))
    }

    /// Applies several reroute commands atomically in one cluster state transition.
    pub(super) fn apply_reroute_batch(
        &self,
        commands: Vec<ClusterStateDelta>,
    ) -> QuorixResult<StateTransition> {
        self.require_history_placement("batched reroute")?;
        let delta = ClusterStateDelta::RerouteBatch {
            commands: commands.clone(),
        };
        if commands.is_empty() {
            return Ok(self.unchanged_transition(delta));
        }
        let mut next = self.clone();
        for cmd in commands {
            if !matches!(
                cmd,
                ClusterStateDelta::MoveCopy { .. }
                    | ClusterStateDelta::CancelMove { .. }
                    | ClusterStateDelta::AllocateReplica { .. }
                    | ClusterStateDelta::AllocatePrimary { .. }
            ) {
                return Err(QuorixError::IllegalArgument {
                    reason: "reroute batch may only contain move, cancel, or allocate commands"
                        .to_owned(),
                });
            }
            next = next.apply_delta_pure(cmd)?.next_state;
        }
        next.state_version = self.next_state_version()?;
        Ok(self.changed_transition(next, delta))
    }

    fn require_history_placement(&self, what: &str) -> QuorixResult<()> {
        if self.placement_version < HISTORY_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "{what} requires placement version [{HISTORY_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        Ok(())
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

    /// The index and unit allocation for a change its primary of term `primary_term` asks for.
    fn unit_of_term(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        primary_term: u64,
    ) -> QuorixResult<(&Arc<IndexMetadata>, &IndexAllocation)> {
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        if alloc.primary.is_none() || alloc.primary_term != primary_term {
            return Err(conflicting_unit(
                meta,
                shard,
                format!(
                    "primary term {primary_term} is not the current term {}",
                    alloc.primary_term
                ),
            ));
        }
        Ok((meta, alloc))
    }

    /// Ends a move: the source goes away, and when it is the primary the target takes over
    /// with a new term. Only the primary proposes it, after it found the target complete with
    /// no write in flight.
    pub(super) fn apply_move_finished(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        primary_term: u64,
        source: NodeId,
        target: NodeId,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        self.require_shard_placement(shard)?;
        let delta = ClusterStateDelta::MoveFinished {
            index_uuid,
            shard,
            primary_term,
            source: source.clone(),
            target: target.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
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
        let (meta, alloc) = self.unit_of_term(index_uuid, shard, primary_term)?;
        let mut next = alloc.clone();
        let Some(listed) = listed.filter(|_| next.in_sync.contains(&target)) else {
            return Err(conflicting_unit(
                meta,
                shard,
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
        let (replicas, next) = planner.reconcile_unit(meta, shard, &next);
        self.index_unit_transition(meta, shard, replicas, next, delta)
    }

    /// Lists every recovering copy of a unit anew, so that a `CopyStarted` of a recovery
    /// that began before is refused.
    pub(super) fn apply_renew_recoveries(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        primary_term: u64,
    ) -> QuorixResult<StateTransition> {
        self.require_placement()?;
        self.require_shard_placement(shard)?;
        let delta = ClusterStateDelta::RenewRecoveries {
            index_uuid,
            shard,
            primary_term,
        };
        let (meta, alloc) = self.unit_of_term(index_uuid, shard, primary_term)?;
        let clear_empty =
            self.placement_version >= HISTORY_PLACEMENT_VERSION && alloc.empty_primary;
        if alloc.recovering.is_empty() && !clear_empty {
            return Ok(self.unchanged_transition(delta));
        }
        let mut all = meta.clone_unit_allocations();
        let Some(slot) = all.get_mut(shard as usize) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        slot.recovery_ids.clear();
        if clear_empty {
            slot.empty_primary = false;
        }
        let mut indices = (*self.indices).clone();
        indices.insert(
            meta.uuid,
            with_unit_plans(meta, meta.settings.number_of_replicas, all),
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
    /// node that joined in between refuses the change. From version 0 to 1, the stored node
    /// versions are ignored because a replica that read a 1.0.0 snapshot lacks them; for higher
    /// switches, every known node in the state must already report at least `version`.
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
        if version > LATEST_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!("placement version [{version}] is not known to this node"),
            });
        }
        if self.placement_version == 0 && version > PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "switch to placement version [{PLACEMENT_VERSION}] before [{version}]"
                ),
            });
        }
        if let Some(other) = self.nodes.keys().find(|id| !nodes.contains(id)) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("node [{other}] is not known to support the placement version"),
            });
        }
        if self.placement_version > 0
            && let Some(old) = self
                .nodes
                .values()
                .find(|node| node.placement_version < version)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "node [{}] reports placement version [{}], below [{version}]",
                    old.name, old.placement_version
                ),
            });
        }
        let mut all = (*self.nodes).clone();
        for node in all.values_mut() {
            let node = Arc::make_mut(node);
            if self.placement_version == 0 {
                // Replicas may hold different versions and process ids until version 1; from
                // here on they agree, so avoid a needless term bump on later switches.
                node.placement_version = version;
                node.process_id.clear();
            } else {
                node.placement_version = node.placement_version.max(version);
            }
        }
        let next_state = ClusterState {
            state_version: self.next_state_version()?,
            placement_version: version,
            nodes: Arc::new(all),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state.replanned(), delta))
    }

    /// Converts a whole index into one allocation unit per logical shard in place, keeping the
    /// same copies, primary, and primary term on every unit and marking every in-sync node as
    /// converting until its local files are ready.
    ///
    /// Does not read `SPLIT_INDICES_ENABLED`: the proposing node decides, and the state checks
    /// only that placement version 2 is committed.
    pub(super) fn apply_convert_layout(
        &self,
        index_uuid: IndexUuid,
        primary_term: u64,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < SHARD_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "converting an index layout requires placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let delta = ClusterStateDelta::ConvertLayout {
            index_uuid,
            primary_term,
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        if meta.is_split() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("index [{}] is already split into shards", meta.name),
            });
        }
        if meta.settings.number_of_shards <= 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index [{}] has only [{}] shard; nothing to convert",
                    meta.name, meta.settings.number_of_shards
                ),
            });
        }
        if meta
            .settings
            .extra
            .get("index.state")
            .is_some_and(|v| v == "close")
        {
            return Err(QuorixError::IndexClosed {
                index: meta.name.clone(),
                index_uuid: meta.uuid.to_hyphenated_string(),
            });
        }
        let alloc = &meta.allocation;
        if alloc.is_moving() || !alloc.recovering.is_empty() || alloc.is_converting() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index [{}] cannot be converted while a copy is moving, recovering, or converting",
                    meta.name
                ),
            });
        }
        if alloc.primary.is_none() || alloc.primary_term != primary_term {
            return Err(conflicting_unit(
                meta,
                0,
                format!(
                    "primary term {primary_term} is not the current term {}",
                    alloc.primary_term
                ),
            ));
        }
        let mut unit_alloc = alloc.clone();
        unit_alloc.moves.clear();
        unit_alloc.recovering.clear();
        unit_alloc.recovery_ids.clear();
        unit_alloc.converting = unit_alloc.in_sync.clone();
        let all = vec![unit_alloc; meta.settings.number_of_shards as usize];
        let mut indices = (*self.indices).clone();
        indices.insert(
            meta.uuid,
            with_unit_plans(meta, meta.settings.number_of_replicas, all),
        );
        let next_state = ClusterState {
            state_version: self.next_state_version()?,
            indices: Arc::new(indices),
            ..self.clone()
        };
        // Skip `replanned()` so every unit stays on the same nodes while files are converted.
        Ok(self.changed_transition(next_state, delta))
    }

    /// Marks `node_id`'s local shard files ready after `ConvertLayout`. Repeat-safe: returns
    /// unchanged when `node_id` is no longer listed as converting on any unit.
    pub(super) fn apply_conversion_ready(
        &self,
        index_uuid: IndexUuid,
        node_id: NodeId,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < SHARD_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "conversion ready requires placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let delta = ClusterStateDelta::ConversionReady {
            index_uuid,
            node_id: node_id.clone(),
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        if !meta.is_split() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("index [{}] is not split into shards", meta.name),
            });
        }
        let any_converting = meta.unit_allocations().any(|(_, alloc)| {
            alloc.in_sync.contains(&node_id) && alloc.converting.contains(&node_id)
        });
        if !any_converting {
            return Ok(self.unchanged_transition(delta));
        }
        // Refuse partial completion when `node_id` was removed from another unit (for example,
        // `CopyFailed` succeeded on unit 0 only while unit 1 is still converting).
        if let Some((missing_unit, _)) = meta.unit_allocations().find(|(_, alloc)| {
            !alloc.in_sync.contains(&node_id) || !alloc.converting.contains(&node_id)
        }) {
            return Err(conflicting_unit(
                meta,
                missing_unit,
                format!(
                    "node [{node_id}] is no longer converting in sync on shard [{missing_unit}]"
                ),
            ));
        }
        let mut all = meta.clone_unit_allocations();
        let mut any_left = false;
        for alloc in &mut all {
            if alloc.in_sync.contains(&node_id) {
                alloc.converting.retain(|n| *n != node_id);
            }
            if !alloc.converting.is_empty() {
                any_left = true;
            }
        }
        let mut indices = (*self.indices).clone();
        indices.insert(
            meta.uuid,
            with_unit_plans(meta, meta.settings.number_of_replicas, all),
        );
        let next_state = ClusterState {
            state_version: self.next_state_version()?,
            indices: Arc::new(indices),
            ..self.clone()
        };
        let next_state = if any_left {
            next_state
        } else {
            next_state.replanned()
        };
        Ok(self.changed_transition(next_state, delta))
    }

    /// Raises the primary term of `shard` to at least `primary_term` when `node_id` is its
    /// current primary. Repeat-safe when the state already holds that term or higher.
    pub(super) fn apply_raise_primary_term(
        &self,
        index_uuid: IndexUuid,
        shard: u32,
        node_id: NodeId,
        primary_term: u64,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < PRIMARY_TERM_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "raising primary term requires placement version [{PRIMARY_TERM_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let delta = ClusterStateDelta::RaisePrimaryTerm {
            index_uuid,
            shard,
            node_id: node_id.clone(),
            primary_term,
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        let Some(alloc) = meta.unit_allocation(shard) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("shard [{shard}] does not exist in index [{}]", meta.name),
            });
        };
        if alloc.primary.as_ref() != Some(&node_id) {
            return Err(conflicting_unit(
                meta,
                shard,
                format!("node [{node_id}] is not the primary of shard [{shard}]"),
            ));
        }
        if primary_term <= alloc.primary_term {
            return Ok(self.unchanged_transition(delta));
        }
        let mut next = alloc.clone();
        next.primary_term = primary_term;
        self.index_unit_transition(meta, shard, meta.settings.number_of_replicas, next, delta)
    }

    /// Rolls a converting index back to a whole index when no copy has finished converting yet.
    /// Repeat-safe once the index is already whole at the same primary term.
    pub(super) fn apply_rollback_convert_layout(
        &self,
        index_uuid: IndexUuid,
        primary_term: u64,
    ) -> QuorixResult<StateTransition> {
        if self.placement_version < SHARD_PLACEMENT_VERSION {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "rolling back an index conversion requires placement version [{SHARD_PLACEMENT_VERSION}], cluster runs [{}]",
                    self.placement_version
                ),
            });
        }
        let delta = ClusterStateDelta::RollbackConvertLayout {
            index_uuid,
            primary_term,
        };
        let Some(meta) = self.indices.get(&index_uuid) else {
            return Err(index_not_found(index_uuid));
        };
        if !meta.is_split() {
            if !meta.allocation.is_converting() && meta.allocation.primary_term == primary_term {
                return Ok(self.unchanged_transition(delta));
            }
            return Err(QuorixError::IllegalArgument {
                reason: format!("index [{}] is not converting its shard layout", meta.name),
            });
        }
        let base_in_sync = &meta.allocation.in_sync;
        let base_primary = &meta.allocation.primary;
        for (unit, alloc) in meta.unit_allocations() {
            if alloc.primary_term != primary_term {
                return Err(conflicting_unit(
                    meta,
                    unit,
                    format!(
                        "primary term {primary_term} is not the current term {}",
                        alloc.primary_term
                    ),
                ));
            }
            if alloc.primary != *base_primary || alloc.in_sync != *base_in_sync {
                return Err(conflicting_unit(
                    meta,
                    unit,
                    "unit placement changed during conversion; cannot roll back".to_owned(),
                ));
            }
            if alloc.is_moving() || !alloc.recovering.is_empty() {
                return Err(conflicting_unit(
                    meta,
                    unit,
                    "unit is moving or recovering; cannot roll back conversion".to_owned(),
                ));
            }
            let all_converting = alloc.converting.len() == alloc.in_sync.len()
                && alloc.in_sync.iter().all(|n| alloc.converting.contains(n));
            if !all_converting {
                return Err(conflicting_unit(
                    meta,
                    unit,
                    "at least one copy has already converted; cannot roll back".to_owned(),
                ));
            }
        }
        let mut whole_alloc = meta.allocation.clone();
        whole_alloc.converting.clear();
        whole_alloc.moves.clear();
        whole_alloc.recovering.clear();
        whole_alloc.recovery_ids.clear();
        let mut indices = (*self.indices).clone();
        indices.insert(
            meta.uuid,
            with_unit_plans(meta, meta.settings.number_of_replicas, vec![whole_alloc]),
        );
        let next_state = ClusterState {
            state_version: self.next_state_version()?,
            indices: Arc::new(indices),
            ..self.clone()
        };
        Ok(self.changed_transition(next_state, delta))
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
                meta.unit_allocations()
                    .any(|(_, alloc)| unit_needs_stamp(alloc))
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
            if unit_needs_stamp(&meta.allocation) {
                stamp_allocation(&mut meta.allocation, version);
            }
            for alloc in &mut meta.shard_allocations {
                if unit_needs_stamp(alloc) {
                    stamp_allocation(alloc, version);
                }
            }
        }
    }

    /// Re-places all units of one index after its settings changed. The settings come back with
    /// the replica count that `auto_expand_replicas` asks for.
    pub(crate) fn replan_index(
        &self,
        meta: &IndexMetadata,
        mut settings: IndexSettings,
    ) -> (
        IndexSettings,
        IndexAllocation,
        Vec<IndexAllocation>,
        Vec<ShardRouting>,
    ) {
        let (unit0, rest) = if self.data_order.is_empty() {
            (meta.allocation.clone(), meta.shard_allocations.clone())
        } else if self.placement_version == 0 {
            // 1.0.0 placed an index again only when its replica count changed.
            if settings.number_of_replicas == meta.settings.number_of_replicas {
                (meta.allocation.clone(), meta.shard_allocations.clone())
            } else {
                let unit0 = LegacyPlacement::new(&self.nodes, &self.data_order, &self.indices)
                    .reconcile(&meta.allocation, settings.number_of_replicas);
                (unit0, meta.shard_allocations.clone())
            }
        } else {
            let mut placement = self.placement(&self.nodes, &self.data_order, &self.indices);
            let orig_replicas = settings.number_of_replicas;
            let mut planned_replicas = orig_replicas;
            let mut all = Vec::with_capacity(meta.unit_count() as usize);
            for (unit, alloc) in meta.unit_allocations() {
                let subject = placement.subject(
                    meta.uuid,
                    meta.is_split(),
                    meta.unit_shards(unit),
                    orig_replicas,
                    meta.settings.number_of_replicas,
                    &settings.extra,
                );
                planned_replicas = subject.replicas;
                all.push(placement.reconcile(&subject, alloc, alloc));
            }
            settings.number_of_replicas = planned_replicas;
            let mut iter = all.into_iter();
            let unit0 = iter.next().unwrap_or_default();
            let rest = iter.collect();
            (unit0, rest)
        };
        let shards = derive_shards_units(meta.uuid, &settings, &unit0, &rest);
        (settings, unit0, rest, shards)
    }
}

fn unit_needs_stamp(a: &IndexAllocation) -> bool {
    a.recovery_ids.len() != a.recovering.len()
        || !a.recovering.iter().all(|n| a.recovery_ids.contains_key(n))
        || !a
            .recovering
            .iter()
            .all(|n| a.copied_from.get(n) == a.primary.as_ref())
        || !a.copied_from.keys().all(|n| a.copies().any(|c| c == n))
}

fn stamp_allocation(a: &mut IndexAllocation, version: u64) {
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

fn conflicting_unit(meta: &IndexMetadata, shard: u32, reason: String) -> QuorixError {
    QuorixError::VersionConflict {
        index: meta.name.clone(),
        index_uuid: Some(meta.uuid.to_string()),
        shard: meta.is_split().then(|| ShardId::new(shard)),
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

/// Reusable placement session that builds [`Placement`] once per planning round and keeps live
/// copy/primary/move accounting updated as moves are accepted.
pub struct MovePlanner<'a> {
    state: &'a ClusterState,
    placement: Placement<'a>,
    overrides: BTreeMap<(IndexUuid, u32), IndexAllocation>,
    build_count: usize,
}

impl<'a> MovePlanner<'a> {
    /// Builds a [`MovePlanner`] from `state` (`Placement` is constructed exactly once).
    #[must_use]
    pub fn new(state: &'a ClusterState) -> Self {
        let placement = state.placement(&state.nodes, &state.data_order, &state.indices);
        Self {
            state,
            placement,
            overrides: BTreeMap::new(),
            build_count: 1,
        }
    }

    /// Number of times [`Placement`] was constructed for this planner (`1`).
    #[must_use]
    pub const fn build_count(&self) -> usize {
        self.build_count
    }

    /// Checks whether moving `(index_uuid, shard)` from `from_node` to `to_node` is allowed and,
    /// when `apply` is `true`, accounts the accepted move immediately so subsequent checks in the
    /// same round see updated shard/primary/move counts without rebuilding `Placement`.
    pub fn check_and_maybe_apply(
        &mut self,
        index_uuid: IndexUuid,
        shard: u32,
        from_node: &NodeId,
        to_node: &NodeId,
        apply: bool,
    ) -> bool {
        let Some(meta) = self.state.indices.get(&index_uuid) else {
            return false;
        };
        let key = (index_uuid, shard);
        let alloc = match self.overrides.get(&key) {
            Some(a) => a,
            None => match meta.unit_allocation(shard) {
                Some(a) => a,
                None => return false,
            },
        };
        if alloc.is_converting() || alloc.is_moving() || !alloc.wanted.contains(from_node) {
            return false;
        }
        let subject = self.placement.subject_of_unit(meta, shard);
        match self
            .placement
            .move_copy(&subject, alloc, from_node, to_node)
        {
            Ok(next) => {
                if apply {
                    self.overrides.insert(key, next);
                } else {
                    // Revert accounting when performing a pure dry-run check.
                    self.placement.account(
                        &subject,
                        &next.wanted,
                        next.primary.as_ref(),
                        &next.moves,
                        -1,
                    );
                    let old = self
                        .placement
                        .counted_wanted(alloc, subject.stored_replicas)
                        .into_owned();
                    self.placement
                        .account(&subject, &old, alloc.primary.as_ref(), &alloc.moves, 1);
                }
                true
            }
            Err(_) => false,
        }
    }
}

/// Checks whether moving a copy of `(index_uuid, shard)` from `from_node` to `to_node` is
/// permitted by the current placement rules, filters, limits, and disk watermarks.
#[must_use]
pub fn can_move_unit_copy(
    state: &ClusterState,
    index_uuid: IndexUuid,
    shard: u32,
    from_node: &NodeId,
    to_node: &NodeId,
) -> bool {
    let mut planner = MovePlanner::new(state);
    planner.check_and_maybe_apply(index_uuid, shard, from_node, to_node, false)
}

fn unknown_node(node_id: &NodeId) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "node".to_owned(),
        resource_id: node_id.to_string(),
        reason: format!("no such node [{node_id}]"),
    }
}
