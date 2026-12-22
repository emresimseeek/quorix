//! Cluster-wide `UpgradeClusterVersion` barrier and versioned feature-gate helpers.
//!
//! The barrier tracks every registered cluster node (voters, learners, data, ingest, and ML
//! roles) together with the binary cluster version each node runs. A target cluster version is
//! only activated once **all** registered nodes report `node_version >= target_version`; any
//! stale node blocks the upgrade with a structured diagnostic. After activation, nodes whose
//! `node_version` is below `active_cluster_version` are rejected during the `Hello` handshake.
//!
//! State-machine branching must key strictly on the `cluster_version` recorded on each log entry,
//! never on the binary version that happens to be executing the replay; see
//! [`ClusterVersionedFeatureGate`].

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::RwLock;

use quorix_common::{NodeId, QuorixError, QuorixResult};

/// Initial cluster version before any upgrade barrier has advanced.
pub const INITIAL_CLUSTER_VERSION: u32 = 1;

/// Cluster version 2 introduced by the first upgrade barrier transition.
pub const CLUSTER_VERSION_V2: u32 = 2;

/// Default feature bits introduced by a given binary cluster version.
#[must_use]
pub const fn default_feature_bits_for_version(node_version: u32) -> u64 {
    if node_version >= CLUSTER_VERSION_V2 {
        crate::negotiation::features::V2
    } else {
        crate::negotiation::DEFAULT_FEATURE_BITS
    }
}

/// Role of a node participating in an upgrade barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NodeRole {
    /// Raft voting member.
    Voter,
    /// Non-voting Raft learner.
    Learner,
    /// Data node serving shards.
    Data,
    /// Dedicated ingest node.
    Ingest,
    /// ML inference/training node.
    Ml,
}

impl NodeRole {
    /// All supported node roles.
    pub const ALL: [Self; 5] = [
        Self::Voter,
        Self::Learner,
        Self::Data,
        Self::Ingest,
        Self::Ml,
    ];

    /// Returns the lowercase role identifier carried in `Hello` messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Voter => "voter",
            Self::Learner => "learner",
            Self::Data => "data",
            Self::Ingest => "ingest",
            Self::Ml => "ml",
        }
    }
}

impl fmt::Display for NodeRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NodeRole {
    type Err = QuorixError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "voter" => Ok(Self::Voter),
            "learner" => Ok(Self::Learner),
            "data" => Ok(Self::Data),
            "ingest" => Ok(Self::Ingest),
            "ml" | "ml_node" => Ok(Self::Ml),
            other => Err(QuorixError::IllegalArgument {
                reason: format!("unknown node role [{other}]"),
            }),
        }
    }
}

/// Upgrade activation mode for [`ClusterUpgradeBarrier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UpgradeMode {
    /// Advance `active_cluster_version` as soon as every registered node reports a higher version.
    Automatic,
    /// Require an explicit [`ClusterUpgradeBarrier::try_upgrade_to`] call.
    #[default]
    Manual,
}

impl UpgradeMode {
    /// Returns the lowercase mode identifier (`"automatic"` or `"manual"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Automatic => "automatic",
            Self::Manual => "manual",
        }
    }
}

impl fmt::Display for UpgradeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for UpgradeMode {
    type Err = QuorixError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" | "automatic" => Ok(Self::Automatic),
            "manual" => Ok(Self::Manual),
            other => Err(QuorixError::IllegalArgument {
                reason: format!("unknown upgrade mode [{other}]"),
            }),
        }
    }
}

/// Version and capability record for one registered cluster node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredNodeVersion {
    /// Binary cluster version currently running on the node.
    pub node_version: u32,
    /// Minimum supported wire protocol version.
    pub min_wire_ver: u16,
    /// Maximum supported wire protocol version.
    pub max_wire_ver: u16,
    /// Advertised feature bitmask.
    pub feature_bits: u64,
    /// Node role in the cluster.
    pub role: NodeRole,
}

impl RegisteredNodeVersion {
    /// Creates a node record with baseline wire/feature defaults for `node_version`.
    #[must_use]
    pub const fn new(node_version: u32, role: NodeRole) -> Self {
        Self {
            node_version,
            min_wire_ver: crate::negotiation::MIN_WIRE_VERSION,
            max_wire_ver: crate::negotiation::MAX_WIRE_VERSION,
            feature_bits: default_feature_bits_for_version(node_version),
            role,
        }
    }

    /// Overrides the wire protocol version range.
    #[must_use]
    pub const fn with_wire_range(mut self, min_wire_ver: u16, max_wire_ver: u16) -> Self {
        self.min_wire_ver = min_wire_ver;
        self.max_wire_ver = max_wire_ver;
        self
    }

    /// Overrides the advertised feature bitmask.
    #[must_use]
    pub const fn with_feature_bits(mut self, feature_bits: u64) -> Self {
        self.feature_bits = feature_bits;
        self
    }
}

/// Structured description of a node blocking an upgrade.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockingNode {
    /// Identifier of the blocking node.
    pub node_id: NodeId,
    /// Binary cluster version currently reported by the node.
    pub node_version: u32,
    /// Role of the blocking node.
    pub role: NodeRole,
}

impl fmt::Display for BlockingNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (node_version={}, role={})",
            self.node_id, self.node_version, self.role
        )
    }
}

/// Result of evaluating whether an upgrade to a target version is currently allowed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpgradeEvaluation {
    /// Currently active cluster version.
    pub current_version: u32,
    /// Requested target cluster version.
    pub target_version: u32,
    /// Whether every registered node satisfies `node_version >= target_version`.
    pub allowed: bool,
    /// Nodes still below `target_version`, sorted by node identifier.
    pub blocking_nodes: Vec<BlockingNode>,
    /// Feature bits that would be active after the upgrade (intersection across all nodes).
    pub prospective_feature_bits: u64,
    /// Human-readable diagnostic listing blocking nodes and their versions.
    pub diagnostic: String,
}

impl UpgradeEvaluation {
    /// Returns `Ok(())` when the upgrade is allowed, or a version-mismatch error with diagnostics.
    pub fn into_result(&self) -> QuorixResult<()> {
        if self.allowed {
            Ok(())
        } else {
            Err(QuorixError::IllegalArgument {
                reason: self.diagnostic.clone(),
            })
        }
    }
}

/// Outcome of a successful atomic cluster-version upgrade.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpgradeOutcome {
    /// Previously active cluster version.
    pub previous_version: u32,
    /// Newly active cluster version.
    pub active_cluster_version: u32,
    /// Feature bits activated by this transition.
    pub active_feature_bits: u64,
    /// Number of registered nodes that satisfied the target version.
    pub upgraded_node_count: usize,
}

#[derive(Debug, Clone)]
struct BarrierState {
    active_cluster_version: u32,
    active_feature_bits: u64,
    mode: UpgradeMode,
    nodes: BTreeMap<NodeId, RegisteredNodeVersion>,
}

impl BarrierState {
    fn evaluate(&self, target_version: u32) -> UpgradeEvaluation {
        let blocking_nodes: Vec<BlockingNode> = self
            .nodes
            .iter()
            .filter(|(_, node)| node.node_version < target_version)
            .map(|(node_id, node)| BlockingNode {
                node_id: node_id.clone(),
                node_version: node.node_version,
                role: node.role,
            })
            .collect();

        let allowed = if target_version < self.active_cluster_version {
            false
        } else if target_version == self.active_cluster_version {
            true
        } else {
            blocking_nodes.is_empty()
        };

        let prospective_feature_bits = if self.nodes.is_empty() {
            self.active_feature_bits
        } else {
            self.nodes
                .values()
                .fold(u64::MAX, |acc, node| acc & node.feature_bits)
        };

        let diagnostic = if allowed {
            format!(
                "upgrade from cluster version {} to {} allowed across {} registered node(s)",
                self.active_cluster_version,
                target_version,
                self.nodes.len()
            )
        } else if target_version < self.active_cluster_version {
            format!(
                "upgrade to cluster version {target_version} refused: cannot downgrade active cluster version {}",
                self.active_cluster_version
            )
        } else {
            let blockers = blocking_nodes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "upgrade to cluster version {target_version} refused: {} blocking node(s) below version {target_version}: {blockers}",
                blocking_nodes.len()
            )
        };

        UpgradeEvaluation {
            current_version: self.active_cluster_version,
            target_version,
            allowed,
            blocking_nodes,
            prospective_feature_bits,
            diagnostic,
        }
    }

    fn recompute_feature_bits(&mut self) {
        if !self.nodes.is_empty() {
            self.active_feature_bits = self
                .nodes
                .values()
                .fold(u64::MAX, |acc, node| acc & node.feature_bits);
        }
    }

    fn try_auto_upgrade(&mut self) {
        if self.mode != UpgradeMode::Automatic || self.nodes.is_empty() {
            return;
        }
        let Some(min_version) = self.nodes.values().map(|node| node.node_version).min() else {
            return;
        };
        if min_version > self.active_cluster_version {
            self.active_cluster_version = min_version;
            self.recompute_feature_bits();
        }
    }
}

/// Cluster-wide upgrade barrier gating `active_cluster_version` on all registered nodes.
#[derive(Debug)]
pub struct ClusterUpgradeBarrier {
    state: RwLock<BarrierState>,
}

impl Default for ClusterUpgradeBarrier {
    fn default() -> Self {
        Self::new(INITIAL_CLUSTER_VERSION)
    }
}

impl ClusterUpgradeBarrier {
    /// Creates a barrier starting at `initial_cluster_version` in [`UpgradeMode::Manual`].
    #[must_use]
    pub fn new(initial_cluster_version: u32) -> Self {
        let initial_cluster_version = initial_cluster_version.max(1);
        Self {
            state: RwLock::new(BarrierState {
                active_cluster_version: initial_cluster_version,
                active_feature_bits: 0,
                mode: UpgradeMode::Manual,
                nodes: BTreeMap::new(),
            }),
        }
    }

    /// Sets the initial active feature bitmask (builder style).
    #[must_use]
    pub fn with_feature_bits(self, feature_bits: u64) -> Self {
        {
            let mut state = self
                .state
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.active_feature_bits = feature_bits;
        }
        self
    }

    /// Sets the upgrade mode (builder style).
    #[must_use]
    pub fn with_mode(self, mode: UpgradeMode) -> Self {
        {
            let mut state = self
                .state
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.mode = mode;
        }
        self
    }

    fn read_state(&self) -> std::sync::RwLockReadGuard<'_, BarrierState> {
        self.state
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write_state(&self) -> std::sync::RwLockWriteGuard<'_, BarrierState> {
        self.state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Returns the currently active cluster version.
    #[must_use]
    pub fn active_cluster_version(&self) -> u32 {
        self.read_state().active_cluster_version
    }

    /// Returns the currently active feature bitmask.
    #[must_use]
    pub fn active_feature_bits(&self) -> u64 {
        self.read_state().active_feature_bits
    }

    /// Returns `true` when the active feature bitmask includes `feature_bit`.
    #[must_use]
    pub fn feature_enabled(&self, feature_bit: u64) -> bool {
        self.active_feature_bits() & feature_bit != 0
    }

    /// Returns the configured upgrade mode.
    #[must_use]
    pub fn mode(&self) -> UpgradeMode {
        self.read_state().mode
    }

    /// Switches the upgrade mode at runtime.
    pub fn set_mode(&self, mode: UpgradeMode) {
        self.write_state().mode = mode;
    }

    /// Registers or replaces a node's version record.
    pub fn register_node(&self, node_id: NodeId, version: RegisteredNodeVersion) {
        let mut state = self.write_state();
        state.nodes.insert(node_id, version);
        state.recompute_feature_bits();
        state.try_auto_upgrade();
    }

    /// Registers a node with default wire/feature values for `node_version`.
    pub fn register_node_version(&self, node_id: NodeId, node_version: u32, role: NodeRole) {
        self.register_node(node_id, RegisteredNodeVersion::new(node_version, role));
    }

    /// Removes a node from the barrier registry.
    pub fn unregister_node(&self, node_id: &NodeId) -> Option<RegisteredNodeVersion> {
        let mut state = self.write_state();
        let removed = state.nodes.remove(node_id);
        state.recompute_feature_bits();
        state.try_auto_upgrade();
        removed
    }

    /// Updates a registered node's binary cluster version.
    pub fn update_node_version(&self, node_id: &NodeId, node_version: u32) -> QuorixResult<()> {
        let mut state = self.write_state();
        let Some(node) = state.nodes.get_mut(node_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "node".to_owned(),
                resource_id: node_id.as_str().to_owned(),
                reason: format!("node {node_id} is not registered in the upgrade barrier"),
            });
        };
        node.node_version = node_version;
        node.feature_bits |= default_feature_bits_for_version(node_version);
        state.recompute_feature_bits();
        state.try_auto_upgrade();
        Ok(())
    }

    /// Replaces a registered node's full version/capability record.
    pub fn update_node(
        &self,
        node_id: &NodeId,
        version: RegisteredNodeVersion,
    ) -> QuorixResult<()> {
        let mut state = self.write_state();
        if !state.nodes.contains_key(node_id) {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "node".to_owned(),
                resource_id: node_id.as_str().to_owned(),
                reason: format!("node {node_id} is not registered in the upgrade barrier"),
            });
        }
        state.nodes.insert(node_id.clone(), version);
        state.recompute_feature_bits();
        state.try_auto_upgrade();
        Ok(())
    }

    /// Returns all registered nodes sorted by identifier.
    #[must_use]
    pub fn registered_nodes(&self) -> Vec<(NodeId, RegisteredNodeVersion)> {
        self.read_state()
            .nodes
            .iter()
            .map(|(node_id, version)| (node_id.clone(), version.clone()))
            .collect()
    }

    /// Returns the registered record for `node_id`, if present.
    #[must_use]
    pub fn node_version(&self, node_id: &NodeId) -> Option<RegisteredNodeVersion> {
        self.read_state().nodes.get(node_id).cloned()
    }

    /// Evaluates whether every registered node (all roles) satisfies `target_version`.
    #[must_use]
    pub fn evaluate_upgrade(&self, target_version: u32) -> UpgradeEvaluation {
        self.read_state().evaluate(target_version)
    }

    /// Returns only the nodes blocking an upgrade to `target_version`.
    #[must_use]
    pub fn blocking_nodes(&self, target_version: u32) -> Vec<BlockingNode> {
        self.evaluate_upgrade(target_version).blocking_nodes
    }

    /// Atomically validates and activates `target_version` across the whole cluster.
    ///
    /// Returns a structured error listing every blocking node id and its current version when
    /// any registered node (voter, learner, data, ingest, or ML) is below `target_version`.
    pub fn try_upgrade_to(&self, target_version: u32) -> QuorixResult<UpgradeOutcome> {
        let mut state = self.write_state();
        let evaluation = state.evaluate(target_version);
        if target_version < state.active_cluster_version {
            return Err(QuorixError::IllegalArgument {
                reason: evaluation.diagnostic,
            });
        }
        if !evaluation.allowed {
            return Err(QuorixError::IllegalArgument {
                reason: evaluation.diagnostic,
            });
        }
        let previous_version = state.active_cluster_version;
        if target_version > previous_version {
            state.active_cluster_version = target_version;
            state.active_feature_bits = evaluation.prospective_feature_bits;
        }
        Ok(UpgradeOutcome {
            previous_version,
            active_cluster_version: state.active_cluster_version,
            active_feature_bits: state.active_feature_bits,
            upgraded_node_count: state.nodes.len(),
        })
    }

    /// Alias for [`Self::try_upgrade_to`].
    pub fn upgrade_to(&self, target_version: u32) -> QuorixResult<UpgradeOutcome> {
        self.try_upgrade_to(target_version)
    }

    /// Rejects any node whose `node_version` is below the active cluster version.
    pub fn validate_node_join(&self, node_version: u32) -> QuorixResult<()> {
        let active = self.active_cluster_version();
        if node_version < active {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "version mismatch: stale node join rejected: node_version {node_version} < active_cluster_version {active} (required minimum node_version {active})"
                ),
            });
        }
        Ok(())
    }
}

/// Versioned feature selector that branches strictly on a log entry's recorded `cluster_version`.
///
/// A binary supporting version 2 must replay entries tagged with `cluster_version = 1` using the
/// version-1 state-machine branch, and only entries tagged with `cluster_version = 2` using the
/// version-2 branch. Branching on the binary's own version would produce non-deterministic
/// state machines across rolling restarts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterVersionedFeatureGate {
    binary_version: u32,
}

impl ClusterVersionedFeatureGate {
    /// Creates a feature gate for a binary supporting up to `binary_version`.
    #[must_use]
    pub const fn new(binary_version: u32) -> Self {
        Self { binary_version }
    }

    /// Returns the binary cluster version executing this gate.
    #[must_use]
    pub const fn binary_version(&self) -> u32 {
        self.binary_version
    }

    /// Returns `true` when `recorded_cluster_version` enables features introduced in `required`.
    #[must_use]
    pub const fn is_enabled(&self, recorded_cluster_version: u32, required: u32) -> bool {
        self.binary_version >= required && recorded_cluster_version >= required
    }

    /// Returns `true` when a recorded entry belongs to cluster version 2 semantics.
    #[must_use]
    pub const fn is_v2(&self, recorded_cluster_version: u32) -> bool {
        self.is_enabled(recorded_cluster_version, CLUSTER_VERSION_V2)
    }

    /// Selects the state-machine branch strictly from `recorded_cluster_version`.
    ///
    /// The binary version is only used to ensure the requested branch is implemented; it never
    /// overrides the version recorded on the log entry.
    pub fn branch<T>(
        &self,
        recorded_cluster_version: u32,
        on_v1: impl FnOnce() -> T,
        on_v2: impl FnOnce() -> T,
    ) -> T {
        if self.is_v2(recorded_cluster_version) {
            on_v2()
        } else {
            on_v1()
        }
    }
}
