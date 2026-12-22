//! Balanced shard allocator with anti-affinity, rack/zone awareness, attribute filtering,
//! disk watermark deciders, reroute execution, and allocation explanation.
//!
//! Strictly 100% safe Rust.

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::{NodeId, QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};

use crate::failover::ShardAllocationState;
use crate::pinning_lease::{
    DEFAULT_FLOOD_WATERMARK, DEFAULT_HIGH_WATERMARK, DEFAULT_LOW_WATERMARK,
};

/// Node metadata and disk telemetry consumed by [`BalancedShardAllocator`] and
/// [`WatermarkMonitor`](crate::watermark_monitor::WatermarkMonitor).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeAllocationInfo {
    /// Unique node identifier.
    pub node_id: NodeId,
    /// Human-readable node name (matched by `_name` filter).
    pub name: String,
    /// Custom node attributes (e.g. `zone`, `rack`, `temp`).
    pub attributes: BTreeMap<String, String>,
    /// Current disk usage ratio in `[0.0, 1.0]`.
    pub disk_usage_ratio: f64,
    /// Total disk capacity in bytes.
    pub total_disk_bytes: u64,
    /// Free disk space in bytes.
    pub free_disk_bytes: u64,
    /// Whether this node holds the `data` role and may host shards.
    pub is_data_node: bool,
}

impl NodeAllocationInfo {
    /// Returns the attribute value for special keys (`_name`, `_id`) or custom attributes.
    #[must_use]
    pub fn attribute(&self, key: &str) -> Option<&str> {
        match key {
            "_name" => Some(self.name.as_str()),
            "_id" => Some(self.node_id.as_str()),
            other => self.attributes.get(other).map(String::as_str),
        }
    }
}

/// Active or planned placement of a single shard copy on a node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardPlacement {
    /// Index name owning this shard.
    pub index: String,
    /// Zero-based shard number.
    pub shard_id: u32,
    /// `true` for the primary copy, `false` for replicas.
    pub primary: bool,
    /// Node currently hosting (or assigned to host) this shard copy.
    pub node_id: NodeId,
    /// Current allocation lifecycle state.
    pub state: ShardAllocationState,
}

/// Node attribute filter and awareness configuration for shard allocation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationFilter {
    /// Allow nodes matching at least one value across the specified keys (OR semantics).
    pub include: BTreeMap<String, Vec<String>>,
    /// Forbid nodes matching any value for any specified key (NOR semantics).
    pub exclude: BTreeMap<String, Vec<String>>,
    /// Require nodes to match at least one value for every specified key (AND semantics).
    pub require: BTreeMap<String, Vec<String>>,
    /// Awareness attributes (e.g. `["zone", "rack"]`) used to spread shard copies.
    pub awareness_attributes: Vec<String>,
}

impl AllocationFilter {
    /// Evaluates `include`, `exclude`, and `require` rules against `node`.
    ///
    /// Returns `Ok(())` when the node is eligible, or `Err(reason)` explaining the rejection.
    pub fn matches_node(&self, node: &NodeAllocationInfo) -> Result<(), String> {
        if !self.include.is_empty() {
            let mut matched = false;
            for (key, allowed) in &self.include {
                if let Some(val) = node.attribute(key)
                    && allowed.iter().any(|a| a == val)
                {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return Err(format!(
                    "node [{}] does not match any allocation include filter",
                    node.name
                ));
            }
        }

        for (key, required) in &self.require {
            let matches_key = node
                .attribute(key)
                .is_some_and(|val| required.iter().any(|r| r == val));
            if !matches_key {
                return Err(format!(
                    "node [{}] does not match allocation require filter [{key}={required:?}]",
                    node.name
                ));
            }
        }

        for (key, forbidden) in &self.exclude {
            if let Some(val) = node.attribute(key)
                && forbidden.iter().any(|f| f == val)
            {
                return Err(format!(
                    "node [{}] is excluded by allocation exclude filter [{key}={val}]",
                    node.name
                ));
            }
        }

        Ok(())
    }
}

/// Weights and watermark thresholds governing [`BalancedShardAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AllocationBalanceConfig {
    /// Weight applied to total cluster shard count delta (default `0.45`).
    pub theta_shard: f64,
    /// Weight applied to per-index shard count delta (default `0.55`).
    pub theta_index: f64,
    /// Low disk watermark ratio blocking new shard allocations (default `0.85`).
    pub low_watermark: f64,
    /// High disk watermark ratio triggering shard relocation away from the node (default `0.90`).
    pub high_watermark: f64,
    /// Flood-stage disk watermark ratio triggering `read_only_allow_delete` (default `0.95`).
    pub flood_stage_watermark: f64,
}

impl Default for AllocationBalanceConfig {
    fn default() -> Self {
        Self {
            theta_shard: 0.45,
            theta_index: 0.55,
            low_watermark: DEFAULT_LOW_WATERMARK,
            high_watermark: DEFAULT_HIGH_WATERMARK,
            flood_stage_watermark: DEFAULT_FLOOD_WATERMARK,
        }
    }
}

/// Decision returned by an individual allocation decider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum DeciderDecision {
    Yes,
    No,
    Throttle,
}

impl DeciderDecision {
    /// Lowercase OpenSearch wire string (`"yes"`, `"no"`, `"throttled"`).
    #[must_use]
    pub const fn as_explain_str(self) -> &'static str {
        match self {
            Self::Yes => "yes",
            Self::No => "no",
            Self::Throttle => "throttled",
        }
    }
}

/// Individual decider verdict included in [`NodeAllocationDecision`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeciderResult {
    pub decider: String,
    pub decision: DeciderDecision,
    pub explanation: String,
}

/// Per-node allocation decision returned by [`BalancedShardAllocator::explain_allocation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeAllocationDecision {
    pub node_id: String,
    pub node_name: String,
    pub node_decision: DeciderDecision,
    pub weight_ranking: Option<i32>,
    pub balance_weight: Option<f64>,
    pub deciders: Vec<DeciderResult>,
}

/// OpenSearch 3.10.1-compatible response for `GET|POST /_cluster/allocation/explain`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllocationExplanation {
    pub index: String,
    pub shard: u32,
    pub primary: bool,
    pub current_state: String,
    pub unassigned_info: Option<String>,
    pub can_allocate: String,
    pub allocate_explanation: String,
    pub node_allocation_decisions: Vec<NodeAllocationDecision>,
}

/// Command variants supported by `POST /_cluster/reroute`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RerouteCommand {
    /// Move a shard copy from `from_node` to `to_node`.
    Move {
        index: String,
        shard: u32,
        from_node: String,
        to_node: String,
    },
    /// Cancel an existing shard allocation on `node`.
    Cancel {
        index: String,
        shard: u32,
        node: String,
        allow_primary: bool,
    },
    /// Allocate an unassigned replica shard on `node`.
    AllocateReplica {
        index: String,
        shard: u32,
        node: String,
    },
    /// Force-allocate a stale primary shard on `node`.
    AllocateStalePrimary {
        index: String,
        shard: u32,
        node: String,
        accept_data_loss: bool,
    },
    /// Force-allocate an empty primary shard on `node`.
    AllocateEmptyPrimary {
        index: String,
        shard: u32,
        node: String,
        accept_data_loss: bool,
    },
}

/// Request payload for [`BalancedShardAllocator::reroute`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerouteRequest {
    pub commands: Vec<RerouteCommand>,
    pub dry_run: bool,
    pub retry_failed: bool,
    pub explain: bool,
}

/// Result returned by [`BalancedShardAllocator::reroute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerouteResponse {
    pub acknowledged: bool,
    pub dry_run: bool,
    pub placements: Vec<ShardPlacement>,
    pub explanations: Vec<AllocationExplanation>,
}

/// Balanced shard allocator enforcing anti-affinity, rack/zone awareness, attribute filtering,
/// and disk watermark deciders.
#[derive(Debug, Clone)]
pub struct BalancedShardAllocator {
    config: AllocationBalanceConfig,
}

impl Default for BalancedShardAllocator {
    fn default() -> Self {
        Self::new(AllocationBalanceConfig::default())
    }
}

impl BalancedShardAllocator {
    /// Creates a new allocator using `config`.
    #[must_use]
    pub const fn new(config: AllocationBalanceConfig) -> Self {
        Self { config }
    }

    /// Returns the allocator configuration.
    #[must_use]
    pub const fn config(&self) -> &AllocationBalanceConfig {
        &self.config
    }

    /// Computes OpenSearch-style balance weight:
    /// `theta_shard * (node_shards - avg_shards) + theta_index * (index_shards - avg_index_shards)`.
    ///
    /// Lower values represent less-loaded nodes and are preferred for new allocations.
    #[must_use]
    pub fn compute_balance_weight(
        &self,
        node_shards: usize,
        avg_shards: f64,
        index_shards: usize,
        avg_index_shards: f64,
    ) -> f64 {
        self.config.theta_shard * (node_shards as f64 - avg_shards)
            + self.config.theta_index * (index_shards as f64 - avg_index_shards)
    }

    /// Selects the best eligible target node for `(index, shard_id, primary)`.
    #[must_use]
    pub fn select_target_node(
        &self,
        index: &str,
        shard_id: u32,
        primary: bool,
        nodes: &[NodeAllocationInfo],
        placements: &[ShardPlacement],
        filter: &AllocationFilter,
    ) -> Option<NodeId> {
        let data_nodes: Vec<&NodeAllocationInfo> =
            nodes.iter().filter(|n| n.is_data_node).collect();
        if data_nodes.is_empty() {
            return None;
        }

        let (avg_shards, avg_index_shards, total_counts, index_counts) =
            shard_distribution(index, &data_nodes, placements);

        let mut eligible: Vec<(&NodeAllocationInfo, f64, bool)> = Vec::new();
        for node in &data_nodes {
            let deciders =
                self.evaluate_node_deciders(index, shard_id, node, nodes, placements, filter);
            if deciders.iter().any(|d| d.decision != DeciderDecision::Yes) {
                continue;
            }
            let awareness_conflict =
                has_awareness_conflict(index, shard_id, node, nodes, placements, filter);
            let n_total = *total_counts.get(&node.node_id).unwrap_or(&0);
            let n_index = *index_counts.get(&node.node_id).unwrap_or(&0);
            let weight =
                self.compute_balance_weight(n_total, avg_shards, n_index, avg_index_shards);
            eligible.push((node, weight, awareness_conflict));
        }

        let _ = primary;
        if eligible.is_empty() {
            return None;
        }

        // Prefer nodes with no awareness attribute conflict when at least one exists.
        let has_awareness_clean = eligible.iter().any(|(_, _, conflict)| !*conflict);
        eligible.retain(|(_, _, conflict)| !has_awareness_clean || !*conflict);

        eligible.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| a.0.disk_usage_ratio.total_cmp(&b.0.disk_usage_ratio))
                .then_with(|| a.0.node_id.as_str().cmp(b.0.node_id.as_str()))
        });

        Some(eligible[0].0.node_id.clone())
    }

    /// Produces an OpenSearch 3.10.1-compatible allocation explanation for `(index, shard_id)`.
    #[must_use]
    pub fn explain_allocation(
        &self,
        index: &str,
        shard_id: u32,
        primary: bool,
        nodes: &[NodeAllocationInfo],
        placements: &[ShardPlacement],
        filter: &AllocationFilter,
    ) -> AllocationExplanation {
        let existing = placements
            .iter()
            .find(|p| p.index == index && p.shard_id == shard_id && p.primary == primary);

        let current_state = match existing {
            Some(p) => format!("{:?}", p.state).to_lowercase(),
            None => "unassigned".to_owned(),
        };

        let data_nodes: Vec<&NodeAllocationInfo> =
            nodes.iter().filter(|n| n.is_data_node).collect();
        let (avg_shards, avg_index_shards, total_counts, index_counts) =
            shard_distribution(index, &data_nodes, placements);

        let mut ranked_weights: Vec<(NodeId, f64)> = Vec::new();
        let mut decisions: Vec<NodeAllocationDecision> = Vec::with_capacity(nodes.len());
        let mut any_yes = false;
        let mut any_throttle = false;

        for node in nodes {
            let mut deciders =
                self.evaluate_node_deciders(index, shard_id, node, nodes, placements, filter);

            if !filter.awareness_attributes.is_empty() {
                if has_awareness_conflict(index, shard_id, node, nodes, placements, filter) {
                    deciders.push(DeciderResult {
                        decider: "awareness".to_owned(),
                        decision: DeciderDecision::No,
                        explanation: format!(
                            "node [{}] shares an awareness attribute value with another copy of [{index}][{shard_id}]",
                            node.name
                        ),
                    });
                } else {
                    deciders.push(DeciderResult {
                        decider: "awareness".to_owned(),
                        decision: DeciderDecision::Yes,
                        explanation: "node satisfies rack/zone awareness attributes".to_owned(),
                    });
                }
            }

            let node_decision = if deciders.iter().any(|d| d.decision == DeciderDecision::No) {
                DeciderDecision::No
            } else if deciders
                .iter()
                .any(|d| d.decision == DeciderDecision::Throttle)
            {
                any_throttle = true;
                DeciderDecision::Throttle
            } else {
                any_yes = true;
                DeciderDecision::Yes
            };

            let balance_weight = if node.is_data_node {
                let n_total = *total_counts.get(&node.node_id).unwrap_or(&0);
                let n_index = *index_counts.get(&node.node_id).unwrap_or(&0);
                let w = self.compute_balance_weight(n_total, avg_shards, n_index, avg_index_shards);
                ranked_weights.push((node.node_id.clone(), w));
                Some(w)
            } else {
                None
            };

            decisions.push(NodeAllocationDecision {
                node_id: node.node_id.as_str().to_owned(),
                node_name: node.name.clone(),
                node_decision,
                weight_ranking: None,
                balance_weight,
                deciders,
            });
        }

        ranked_weights.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| a.0.as_str().cmp(b.0.as_str()))
        });
        for d in &mut decisions {
            if let Some(pos) = ranked_weights
                .iter()
                .position(|(id, _)| id.as_str() == d.node_id)
            {
                d.weight_ranking = Some(pos as i32);
            }
        }

        let (can_allocate, allocate_explanation) = if any_yes {
            (
                "yes".to_owned(),
                "can allocate the shard to at least one eligible node".to_owned(),
            )
        } else if any_throttle {
            (
                "throttled".to_owned(),
                "allocation is throttled on all otherwise eligible nodes".to_owned(),
            )
        } else {
            (
                "no".to_owned(),
                "no eligible node can allocate this shard".to_owned(),
            )
        };

        let unassigned_info = if existing.is_none() {
            Some("INDEX_CREATED".to_owned())
        } else {
            None
        };

        AllocationExplanation {
            index: index.to_owned(),
            shard: shard_id,
            primary,
            current_state,
            unassigned_info,
            can_allocate,
            allocate_explanation,
            node_allocation_decisions: decisions,
        }
    }

    /// Evaluates and optionally applies `POST /_cluster/reroute` commands.
    ///
    /// When `request.dry_run` is `true`, all validations run against a working clone and the
    /// returned `placements` reflect the simulated post-reroute cluster layout.
    pub fn reroute(
        &self,
        request: &RerouteRequest,
        nodes: &[NodeAllocationInfo],
        placements: &[ShardPlacement],
        filter: &AllocationFilter,
    ) -> QuorixResult<RerouteResponse> {
        let mut next = placements.to_vec();
        let mut explanations = Vec::new();

        for cmd in &request.commands {
            match cmd {
                RerouteCommand::Move {
                    index,
                    shard,
                    from_node,
                    to_node,
                } => {
                    let from = resolve_node(nodes, from_node)?;
                    let to = resolve_node(nodes, to_node)?;
                    let Some(pos) = next.iter().position(|p| {
                        p.index == *index && p.shard_id == *shard && p.node_id == from.node_id
                    }) else {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "move failed: shard [{index}][{shard}] is not allocated on node [{from_node}]"
                            ),
                        });
                    };

                    if request.explain {
                        explanations.push(self.explain_allocation(
                            index,
                            *shard,
                            next[pos].primary,
                            nodes,
                            &next,
                            filter,
                        ));
                    }

                    let deciders =
                        self.evaluate_node_deciders(index, *shard, to, nodes, &next, filter);
                    if let Some(rej) = deciders.iter().find(|d| d.decision != DeciderDecision::Yes)
                    {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "move failed: cannot allocate [{index}][{shard}] to [{to_node}]: {}",
                                rej.explanation
                            ),
                        });
                    }
                    next[pos].node_id = to.node_id.clone();
                }
                RerouteCommand::Cancel {
                    index,
                    shard,
                    node,
                    allow_primary,
                } => {
                    let target = resolve_node(nodes, node)?;
                    let Some(pos) = next.iter().position(|p| {
                        p.index == *index && p.shard_id == *shard && p.node_id == target.node_id
                    }) else {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "cancel failed: shard [{index}][{shard}] is not allocated on node [{node}]"
                            ),
                        });
                    };
                    if next[pos].primary && !*allow_primary {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "cancel failed: refusing to cancel primary [{index}][{shard}] without allow_primary=true"
                            ),
                        });
                    }
                    next.remove(pos);
                }
                RerouteCommand::AllocateReplica { index, shard, node } => {
                    let target = resolve_node(nodes, node)?;
                    if request.explain {
                        explanations.push(
                            self.explain_allocation(index, *shard, false, nodes, &next, filter),
                        );
                    }
                    let deciders =
                        self.evaluate_node_deciders(index, *shard, target, nodes, &next, filter);
                    if let Some(rej) = deciders.iter().find(|d| d.decision != DeciderDecision::Yes)
                    {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "allocate_replica failed for [{index}][{shard}] on [{node}]: {}",
                                rej.explanation
                            ),
                        });
                    }
                    next.push(ShardPlacement {
                        index: index.clone(),
                        shard_id: *shard,
                        primary: false,
                        node_id: target.node_id.clone(),
                        state: ShardAllocationState::Started,
                    });
                }
                RerouteCommand::AllocateStalePrimary {
                    index,
                    shard,
                    node,
                    accept_data_loss,
                }
                | RerouteCommand::AllocateEmptyPrimary {
                    index,
                    shard,
                    node,
                    accept_data_loss,
                } => {
                    if !*accept_data_loss {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "allocating stale/empty primary [{index}][{shard}] requires accept_data_loss=true"
                            ),
                        });
                    }
                    let target = resolve_node(nodes, node)?;
                    if !target.is_data_node {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("node [{node}] is not a data node"),
                        });
                    }
                    if next.iter().any(|p| {
                        p.index == *index && p.shard_id == *shard && p.node_id == target.node_id
                    }) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "node [{node}] already hosts a copy of [{index}][{shard}]"
                            ),
                        });
                    }
                    next.retain(|p| !(p.index == *index && p.shard_id == *shard && p.primary));
                    next.push(ShardPlacement {
                        index: index.clone(),
                        shard_id: *shard,
                        primary: true,
                        node_id: target.node_id.clone(),
                        state: ShardAllocationState::Started,
                    });
                }
            }
        }

        Ok(RerouteResponse {
            acknowledged: true,
            dry_run: request.dry_run,
            placements: next,
            explanations,
        })
    }

    fn evaluate_node_deciders(
        &self,
        index: &str,
        shard_id: u32,
        node: &NodeAllocationInfo,
        _nodes: &[NodeAllocationInfo],
        placements: &[ShardPlacement],
        filter: &AllocationFilter,
    ) -> Vec<DeciderResult> {
        let mut deciders = Vec::with_capacity(4);

        // 1. Data node role check.
        if !node.is_data_node {
            deciders.push(DeciderResult {
                decider: "node_role".to_owned(),
                decision: DeciderDecision::No,
                explanation: format!("node [{}] is not a data node", node.name),
            });
        } else {
            deciders.push(DeciderResult {
                decider: "node_role".to_owned(),
                decision: DeciderDecision::Yes,
                explanation: "node has the data role".to_owned(),
            });
        }

        // 2. Primary/replica anti-affinity (`same_shard`).
        if placements
            .iter()
            .any(|p| p.index == index && p.shard_id == shard_id && p.node_id == node.node_id)
        {
            deciders.push(DeciderResult {
                decider: "same_shard".to_owned(),
                decision: DeciderDecision::No,
                explanation: format!(
                    "a copy of this shard is already allocated to this node [{}]",
                    node.name
                ),
            });
        } else {
            deciders.push(DeciderResult {
                decider: "same_shard".to_owned(),
                decision: DeciderDecision::Yes,
                explanation: "the shard does not already have a copy on this node".to_owned(),
            });
        }

        // 3. Attribute include/exclude/require filter.
        match filter.matches_node(node) {
            Ok(()) => deciders.push(DeciderResult {
                decider: "filter".to_owned(),
                decision: DeciderDecision::Yes,
                explanation: "node matches allocation filters".to_owned(),
            }),
            Err(reason) => deciders.push(DeciderResult {
                decider: "filter".to_owned(),
                decision: DeciderDecision::No,
                explanation: reason,
            }),
        }

        // 4. Disk watermark threshold decider.
        let ratio = node.disk_usage_ratio;
        let pct = ratio * 100.0;
        if ratio >= self.config.flood_stage_watermark {
            deciders.push(DeciderResult {
                decider: "disk_threshold".to_owned(),
                decision: DeciderDecision::No,
                explanation: format!(
                    "the node is above the flood stage watermark of [{:.1}%], using [{pct:.1}%] disk",
                    self.config.flood_stage_watermark * 100.0
                ),
            });
        } else if ratio >= self.config.high_watermark {
            deciders.push(DeciderResult {
                decider: "disk_threshold".to_owned(),
                decision: DeciderDecision::No,
                explanation: format!(
                    "the node is above the high watermark cluster setting of [{:.1}%], using [{pct:.1}%] disk",
                    self.config.high_watermark * 100.0
                ),
            });
        } else if ratio >= self.config.low_watermark {
            deciders.push(DeciderResult {
                decider: "disk_threshold".to_owned(),
                decision: DeciderDecision::No,
                explanation: format!(
                    "the node is above the low watermark cluster setting of [{:.1}%], using [{pct:.1}%] disk",
                    self.config.low_watermark * 100.0
                ),
            });
        } else {
            deciders.push(DeciderResult {
                decider: "disk_threshold".to_owned(),
                decision: DeciderDecision::Yes,
                explanation: format!(
                    "disk usage [{pct:.1}%] is below the low watermark of [{:.1}%]",
                    self.config.low_watermark * 100.0
                ),
            });
        }

        deciders
    }
}

fn resolve_node<'a>(
    nodes: &'a [NodeAllocationInfo],
    id_or_name: &str,
) -> QuorixResult<&'a NodeAllocationInfo> {
    nodes
        .iter()
        .find(|n| n.node_id.as_str() == id_or_name || n.name == id_or_name)
        .ok_or_else(|| QuorixError::ResourceNotFound {
            resource_type: "node".to_owned(),
            resource_id: id_or_name.to_owned(),
            reason: format!("no such node [{id_or_name}]"),
        })
}

fn shard_distribution(
    index: &str,
    data_nodes: &[&NodeAllocationInfo],
    placements: &[ShardPlacement],
) -> (f64, f64, BTreeMap<NodeId, usize>, BTreeMap<NodeId, usize>) {
    let mut total_counts: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut index_counts: BTreeMap<NodeId, usize> = BTreeMap::new();
    for node in data_nodes {
        total_counts.insert(node.node_id.clone(), 0);
        index_counts.insert(node.node_id.clone(), 0);
    }

    let mut total_shards = 0usize;
    let mut index_shards = 0usize;
    for p in placements {
        if let Some(c) = total_counts.get_mut(&p.node_id) {
            *c += 1;
            total_shards += 1;
        }
        if p.index == index
            && let Some(c) = index_counts.get_mut(&p.node_id)
        {
            *c += 1;
            index_shards += 1;
        }
    }

    let node_count = data_nodes.len().max(1) as f64;
    (
        total_shards as f64 / node_count,
        index_shards as f64 / node_count,
        total_counts,
        index_counts,
    )
}

fn has_awareness_conflict(
    index: &str,
    shard_id: u32,
    candidate: &NodeAllocationInfo,
    nodes: &[NodeAllocationInfo],
    placements: &[ShardPlacement],
    filter: &AllocationFilter,
) -> bool {
    if filter.awareness_attributes.is_empty() {
        return false;
    }

    for attr in &filter.awareness_attributes {
        let Some(candidate_val) = candidate.attributes.get(attr) else {
            continue;
        };
        let mut used_vals: BTreeSet<&str> = BTreeSet::new();
        for p in placements
            .iter()
            .filter(|p| p.index == index && p.shard_id == shard_id)
        {
            if let Some(host) = nodes.iter().find(|n| n.node_id == p.node_id)
                && let Some(val) = host.attributes.get(attr)
            {
                used_vals.insert(val.as_str());
            }
        }
        if used_vals.contains(candidate_val.as_str()) {
            return true;
        }
    }
    false
}
