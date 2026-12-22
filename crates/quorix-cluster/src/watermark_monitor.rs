//! Periodic disk watermark monitor implementing 85% Low, 90% High, 95% Flood Stage,
//! and 90% auto-release semantics, integrating with [`SegmentPinningLeaseManager`],
//! [`DistributedPitManager`], and [`DistributedScrollManager`].
//!
//! Strictly 100% safe Rust.

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::{NodeId, QuorixResult, SecurityContext};
use serde::{Deserialize, Serialize};

use crate::allocator::NodeAllocationInfo;
use crate::distributed_tasks::{DistributedPitManager, DistributedScrollManager};
use crate::pinning_lease::{
    DEFAULT_FLOOD_WATERMARK, DEFAULT_HIGH_WATERMARK, DEFAULT_LOW_WATERMARK,
    SegmentPinningLeaseManager,
};

/// Default disk usage ratio below which an auto-applied flood-stage block is released (`90%`).
pub const DEFAULT_FLOOD_STAGE_RELEASE_WATERMARK: f64 = 0.90;

/// Threshold configuration for [`WatermarkMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WatermarkMonitorConfig {
    /// Low watermark ratio (default `0.85`). Disables new allocations on the node.
    pub low: f64,
    /// High watermark ratio (default `0.90`). Relocates shards and evicts stalled leases/PIT/Scroll.
    pub high: f64,
    /// Flood-stage watermark ratio (default `0.95`). Applies `index.blocks.read_only_allow_delete`.
    pub flood_stage: f64,
    /// Flood-stage release ratio (default `0.90`). Auto-clears flood-stage block when all hosting nodes drop below.
    pub flood_stage_release: f64,
}

impl Default for WatermarkMonitorConfig {
    fn default() -> Self {
        Self {
            low: DEFAULT_LOW_WATERMARK,
            high: DEFAULT_HIGH_WATERMARK,
            flood_stage: DEFAULT_FLOOD_WATERMARK,
            flood_stage_release: DEFAULT_FLOOD_STAGE_RELEASE_WATERMARK,
        }
    }
}

/// Severity classification of a node's disk utilization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkLevel {
    Normal,
    Low,
    High,
    FloodStage,
}

/// Index hosting snapshot supplied to [`WatermarkMonitor::evaluate_cluster_watermarks`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexShardHosting {
    /// Name of the index.
    pub index_name: String,
    /// Nodes hosting at least one shard (primary or replica) of this index.
    pub node_ids: Vec<NodeId>,
    /// Whether this index currently carries an auto-applied flood-stage `read_only_allow_delete` block.
    pub flood_stage_blocked: bool,
}

/// Concrete remediation action emitted by [`WatermarkMonitor::evaluate_cluster_watermarks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum WatermarkAction {
    /// Block new shard allocations on `node_id` (Low watermark `>= 85%`).
    DisableNewAllocations {
        node_id: NodeId,
        disk_usage_ratio: f64,
    },
    /// Relocate shards off `node_id` to lower-usage nodes (High watermark `>= 90%`).
    RelocateShardsFromNode {
        node_id: NodeId,
        disk_usage_ratio: f64,
    },
    /// Evict stalled/pressure segment pinning leases on `node_id` (High watermark `>= 90%`).
    EvictStalledPinningLeases {
        node_id: NodeId,
        disk_usage_ratio: f64,
    },
    /// Evict stalled/expired PIT and Scroll contexts on `node_id` (High watermark `>= 90%`).
    EvictStalledPitScroll {
        node_id: NodeId,
        disk_usage_ratio: f64,
    },
    /// Apply `index.blocks.read_only_allow_delete: true` on `index_name` (Flood Stage `>= 95%`).
    SetReadOnlyAllowDelete {
        index_name: String,
        node_id: NodeId,
        disk_usage_ratio: f64,
    },
    /// Clear the auto-applied flood-stage `read_only_allow_delete` block on `index_name` (`< 90%`).
    ClearReadOnlyAllowDelete { index_name: String },
}

/// Output of evaluating cluster-wide disk watermarks across nodes and indices.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WatermarkActionPlan {
    /// Classified watermark level per node ID.
    pub node_levels: BTreeMap<NodeId, WatermarkLevel>,
    /// Ordered list of remediation actions to apply.
    pub actions: Vec<WatermarkAction>,
}

/// Summary of evictions performed by [`WatermarkMonitor::apply_high_watermark_evictions`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatermarkEvictionReport {
    /// Number of segment pinning leases evicted.
    pub evicted_leases: usize,
    /// Number of expired PIT contexts reaped.
    pub reaped_pits: usize,
    /// Number of expired scroll contexts reaped.
    pub reaped_scrolls: usize,
}

/// Evaluates cluster disk watermarks and coordinates high-watermark lease/PIT/Scroll eviction
/// plus flood-stage `read_only_allow_delete` auto-apply and auto-release.
#[derive(Debug, Clone)]
pub struct WatermarkMonitor {
    config: WatermarkMonitorConfig,
}

impl Default for WatermarkMonitor {
    fn default() -> Self {
        Self::new(WatermarkMonitorConfig::default())
    }
}

impl WatermarkMonitor {
    /// Creates a new monitor with `config`.
    #[must_use]
    pub const fn new(config: WatermarkMonitorConfig) -> Self {
        Self { config }
    }

    /// Returns the active threshold configuration.
    #[must_use]
    pub const fn config(&self) -> &WatermarkMonitorConfig {
        &self.config
    }

    /// Classifies a node's disk usage ratio into [`WatermarkLevel`].
    #[must_use]
    pub fn classify(&self, disk_usage_ratio: f64) -> WatermarkLevel {
        if disk_usage_ratio >= self.config.flood_stage {
            WatermarkLevel::FloodStage
        } else if disk_usage_ratio >= self.config.high {
            WatermarkLevel::High
        } else if disk_usage_ratio >= self.config.low {
            WatermarkLevel::Low
        } else {
            WatermarkLevel::Normal
        }
    }

    /// Evaluates disk usage across all `nodes` and `indices`, returning a [`WatermarkActionPlan`].
    #[must_use]
    pub fn evaluate_cluster_watermarks(
        &self,
        nodes: &[NodeAllocationInfo],
        indices: &[IndexShardHosting],
    ) -> WatermarkActionPlan {
        let mut node_levels = BTreeMap::new();
        let mut node_ratios: BTreeMap<&NodeId, f64> = BTreeMap::new();
        let mut actions = Vec::new();
        let mut flood_nodes: BTreeMap<&NodeId, f64> = BTreeMap::new();

        for node in nodes {
            let level = self.classify(node.disk_usage_ratio);
            node_levels.insert(node.node_id.clone(), level);
            node_ratios.insert(&node.node_id, node.disk_usage_ratio);

            match level {
                WatermarkLevel::Normal => {}
                WatermarkLevel::Low => {
                    actions.push(WatermarkAction::DisableNewAllocations {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                }
                WatermarkLevel::High => {
                    actions.push(WatermarkAction::DisableNewAllocations {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                    actions.push(WatermarkAction::RelocateShardsFromNode {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                    actions.push(WatermarkAction::EvictStalledPinningLeases {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                    actions.push(WatermarkAction::EvictStalledPitScroll {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                }
                WatermarkLevel::FloodStage => {
                    actions.push(WatermarkAction::DisableNewAllocations {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                    actions.push(WatermarkAction::RelocateShardsFromNode {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                    actions.push(WatermarkAction::EvictStalledPinningLeases {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                    actions.push(WatermarkAction::EvictStalledPitScroll {
                        node_id: node.node_id.clone(),
                        disk_usage_ratio: node.disk_usage_ratio,
                    });
                    flood_nodes.insert(&node.node_id, node.disk_usage_ratio);
                }
            }
        }

        let mut already_blocked_this_pass = BTreeSet::new();
        for idx in indices {
            if let Some((node_id, ratio)) = idx
                .node_ids
                .iter()
                .filter_map(|id| flood_nodes.get(id).map(|r| (id, *r)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
            {
                if !idx.flood_stage_blocked && already_blocked_this_pass.insert(&idx.index_name) {
                    actions.push(WatermarkAction::SetReadOnlyAllowDelete {
                        index_name: idx.index_name.clone(),
                        node_id: node_id.clone(),
                        disk_usage_ratio: ratio,
                    });
                }
            } else if idx.flood_stage_blocked {
                let all_below_release = idx.node_ids.iter().all(|id| {
                    node_ratios
                        .get(id)
                        .is_none_or(|ratio| *ratio < self.config.flood_stage_release)
                });
                if all_below_release {
                    actions.push(WatermarkAction::ClearReadOnlyAllowDelete {
                        index_name: idx.index_name.clone(),
                    });
                }
            }
        }

        WatermarkActionPlan {
            node_levels,
            actions,
        }
    }

    /// Executes local high/flood-watermark reclamation against segment pinning leases,
    /// [`DistributedPitManager`], and [`DistributedScrollManager`].
    pub async fn apply_high_watermark_evictions(
        &self,
        disk_usage_ratio: f64,
        now_ms: u64,
        lease_manager: &SegmentPinningLeaseManager,
        pit_manager: Option<&DistributedPitManager>,
        scroll_manager: Option<&DistributedScrollManager>,
        security: &SecurityContext,
    ) -> QuorixResult<WatermarkEvictionReport> {
        let evicted = lease_manager.evaluate_watermarks_and_reclaim(disk_usage_ratio, now_ms);
        let mut reaped_pits = 0usize;
        let mut reaped_scrolls = 0usize;

        if disk_usage_ratio >= self.config.high {
            if let Some(pit) = pit_manager {
                reaped_pits = pit.reap_expired(security).await?;
            }
            if let Some(scroll) = scroll_manager {
                reaped_scrolls = scroll.reap_expired();
            }
        }

        Ok(WatermarkEvictionReport {
            evicted_leases: evicted.len(),
            reaped_pits,
            reaped_scrolls,
        })
    }
}
