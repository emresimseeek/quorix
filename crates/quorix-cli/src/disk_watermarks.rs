//! What the disk watermarks block, and the disk check of a node that runs without a cluster.
//!
//! The elected leader of a cluster and a node on its own decide with the same functions; they
//! differ in where the disk readings come from and how a change is written.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use quorix_common::metadata::allocation_rules::AllocationSettings;
use quorix_common::{
    CLUSTER_CREATE_INDEX_BLOCK, ClusterState, ClusterStateDelta, DISK_THRESHOLD_ENABLED,
    DISK_USAGE_CUSTOM_KIND, DISK_WATERMARK_FLOOD_STAGE, DISK_WATERMARK_HIGH, DISK_WATERMARK_LOW,
    DiskUsageLevel, DiskWatermarkValue, DiskWatermarks, IndexMetadata, IndexSettingsUpdate,
    IndexUuid, NodeDiskUsage, NodeId, VolumeDiskSpace, cluster_create_index_block, disk_usage_map,
    transient_create_index_block,
};
use quorix_http::{EngineMetadataStore, SingleNodeEngine};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::cluster::core::DiskProbeHook;
use crate::cluster::leader::index_flood_block_action;
use crate::cluster::settings::DEFAULT_DISK_CHECK_INTERVAL;
use crate::config::DiskWatermarks as ConfiguredWatermarks;
use crate::logging::NodeLogger;

const FLOOD_BLOCK: &str = "index.blocks.read_only_allow_delete";

/// The blocks a round of the disk check changes.
#[derive(Default)]
pub(crate) struct Blocks {
    /// New value of the flood-stage block per index; `None` removes it.
    pub indices: Vec<(IndexUuid, Option<String>)>,
    /// New value of the transient `cluster.blocks.create_index`, when it changes.
    pub create_index: Option<Option<&'static str>>,
}

/// The watermarks in force, `None` while the check is turned off. A setting of the cluster wins
/// over the one in the configuration of the node.
pub(crate) fn watermarks(
    state: &ClusterState,
    node: &ConfiguredWatermarks,
) -> Option<DiskWatermarks> {
    let settings = AllocationSettings::from_state(state)
        .or_default(DISK_WATERMARK_LOW, &node.low)
        .or_default(DISK_WATERMARK_HIGH, &node.high)
        .or_default(DISK_WATERMARK_FLOOD_STAGE, &node.flood_stage);
    settings
        .bool(DISK_THRESHOLD_ENABLED)
        .unwrap_or(true)
        .then(|| DiskWatermarks::from_settings(&settings))
}

fn flood_blocked(meta: &IndexMetadata) -> bool {
    meta.settings
        .extra
        .get(FLOOD_BLOCK)
        .is_some_and(|v| v == "true")
}

/// What turning the check off takes back, once.
pub(crate) fn released(state: &ClusterState) -> Blocks {
    Blocks {
        indices: state
            .indices
            .values()
            .filter(|meta| flood_blocked(meta))
            .map(|meta| (meta.uuid, None))
            .collect(),
        create_index: transient_create_index_block(state).then_some(None),
    }
}

/// The changes the levels of the nodes call for. `hosting` names the nodes that hold an index.
pub(crate) fn planned(
    state: &ClusterState,
    known_levels: &HashMap<NodeId, DiskUsageLevel>,
    hosting: impl Fn(&IndexMetadata) -> HashSet<NodeId>,
) -> Blocks {
    // The flood stage applies on a single data node too, and is released once every hosting
    // node is known to be below high.
    let indices = state
        .indices
        .values()
        .filter_map(|meta| {
            index_flood_block_action(&hosting(meta), state, known_levels, flood_blocked(meta))
                .map(|value| (meta.uuid, value))
        })
        .collect();

    // `handleClusterCreateIndexBlocks`: index creation is blocked while every present data node
    // is at or above high. Only the transient key is removed, so a setting a user made stays.
    let present_data: Vec<&NodeId> = state
        .nodes
        .iter()
        .filter(|(_, n)| n.present && n.is_data())
        .map(|(id, _)| id)
        .collect();
    let mut create_index = None;
    if !present_data.is_empty() && present_data.iter().all(|id| known_levels.contains_key(*id)) {
        let all_high = present_data
            .iter()
            .all(|id| known_levels[*id] >= DiskUsageLevel::High);
        let (blocked, auto_release) = cluster_create_index_block(state);
        if all_high && !blocked {
            create_index = Some(Some("true"));
        } else if !all_high && auto_release && transient_create_index_block(state) {
            create_index = Some(None);
        }
    }
    Blocks {
        indices,
        create_index,
    }
}

/// The settings update that writes one flood-stage block.
pub(crate) fn block_update(value: Option<String>) -> IndexSettingsUpdate {
    IndexSettingsUpdate {
        extra: BTreeMap::from([(FLOOD_BLOCK.to_owned(), value)]),
        ..Default::default()
    }
}

/// The delta that writes the create-index block.
pub(crate) fn create_index_delta(value: Option<&str>) -> ClusterStateDelta {
    ClusterStateDelta::SetTransientClusterSetting {
        key: CLUSTER_CREATE_INDEX_BLOCK.to_owned(),
        value: value.map(str::to_owned),
    }
}

fn format_watermark_limit(value: DiskWatermarkValue) -> String {
    match value {
        DiskWatermarkValue::Percent(pct) => format!("{pct:.1}%"),
        DiskWatermarkValue::Bytes(bytes) => format!("{bytes}b"),
    }
}

fn format_used_share(vol: VolumeDiskSpace) -> String {
    if vol.total_bytes == 0 {
        return "unknown".to_owned();
    }
    let used = vol.total_bytes.saturating_sub(vol.available_bytes);
    let pct = (used as f64 / vol.total_bytes as f64) * 100.0;
    format!("{pct:.1}%")
}

fn stage_name(level: DiskUsageLevel) -> &'static str {
    match level {
        DiskUsageLevel::Normal => "normal",
        DiskUsageLevel::Low => "low",
        DiskUsageLevel::High => "high",
        DiskUsageLevel::FloodStage => "flood_stage",
    }
}

fn stage_limit(level: DiskUsageLevel, watermarks: DiskWatermarks) -> DiskWatermarkValue {
    match level {
        DiskUsageLevel::FloodStage => watermarks.flood_stage,
        DiskUsageLevel::High => watermarks.high,
        DiskUsageLevel::Low | DiskUsageLevel::Normal => watermarks.low,
    }
}

/// Logs one warning when a node transitions between disk watermark stages.
pub(crate) fn log_node_stage_transition(
    logger: &NodeLogger,
    component: &str,
    node: &str,
    from: Option<DiskUsageLevel>,
    to: DiskUsageLevel,
    deciding: VolumeDiskSpace,
    watermarks: DiskWatermarks,
) {
    let used = format_used_share(deciding);
    let limit_val = if to == DiskUsageLevel::Normal {
        from.map_or(watermarks.low, |prev| stage_limit(prev, watermarks))
    } else {
        stage_limit(to, watermarks)
    };
    let limit = format_watermark_limit(limit_val);
    logger.warn(
        component,
        "disk_watermark_stage_changed",
        &[
            ("node", node),
            ("from", from.map_or("unknown", stage_name)),
            ("to", stage_name(to)),
            ("used", &used),
            ("limit", &limit),
        ],
    );
}

/// Logs one warning when an index enters or leaves the flood-stage write block.
pub(crate) fn log_flood_block_transition(
    logger: &NodeLogger,
    component: &str,
    index: &str,
    blocked: bool,
    deciding: Option<VolumeDiskSpace>,
    watermarks: Option<DiskWatermarks>,
) {
    let event = if blocked {
        "flood_stage_block_applied"
    } else {
        "flood_stage_block_released"
    };
    let used = deciding.map_or_else(|| "unknown".to_owned(), format_used_share);
    let limit = watermarks.map_or_else(
        || "disabled".to_owned(),
        |wm| format_watermark_limit(if blocked { wm.flood_stage } else { wm.high }),
    );
    logger.warn(
        component,
        event,
        &[("index", index), ("used", &used), ("limit", &limit)],
    );
}

/// The disk check of a node without a cluster, which has no leader that would do it.
pub(crate) struct Standalone {
    engine: Arc<SingleNodeEngine>,
    store: Arc<EngineMetadataStore>,
    node_id: NodeId,
    path_data: Vec<PathBuf>,
    configured: ConfiguredWatermarks,
    probe: Mutex<Option<DiskProbeHook>>,
    was_enabled: AtomicBool,
    /// One round at a time.
    round: tokio::sync::Mutex<()>,
    logger: NodeLogger,
}

impl Standalone {
    pub(crate) fn new(
        engine: Arc<SingleNodeEngine>,
        store: Arc<EngineMetadataStore>,
        node_id: NodeId,
        path_data: Vec<PathBuf>,
        configured: ConfiguredWatermarks,
        logger: NodeLogger,
    ) -> Arc<Self> {
        Arc::new(Self {
            engine,
            store,
            node_id,
            path_data,
            configured,
            probe: Mutex::new(None),
            was_enabled: AtomicBool::new(true),
            round: tokio::sync::Mutex::new(()),
            logger,
        })
    }

    pub(crate) fn set_probe(&self, hook: DiskProbeHook) {
        *self.probe.lock().unwrap_or_else(PoisonError::into_inner) = Some(hook);
    }

    /// Checks at once and then every interval until `shutdown`.
    pub(crate) fn spawn(self: &Arc<Self>, mut shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
        let monitor = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(DEFAULT_DISK_CHECK_INTERVAL);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    biased;
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            break;
                        }
                    }
                    _ = ticker.tick() => monitor.check().await,
                }
            }
        })
    }

    /// One round: reads the volumes and writes the blocks that follow from them.
    pub(crate) async fn check(self: &Arc<Self>) {
        let _round = self.round.lock().await;
        let monitor = Arc::clone(self);
        if let Err(err) = tokio::task::spawn_blocking(move || monitor.check_blocking()).await {
            self.logger.warn(
                "quorix-cli",
                "disk_check_join_error",
                &[("error", &err.to_string())],
            );
        }
    }

    fn volumes(&self) -> Option<Vec<VolumeDiskSpace>> {
        let hook = self
            .probe
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(hook) = hook {
            return hook();
        }
        quorix_storage::sample_volume_disk_spaces(&self.path_data).map(|volumes| {
            volumes
                .into_iter()
                .map(|s| VolumeDiskSpace {
                    device_id: s.device_id,
                    total_bytes: s.total_bytes,
                    available_bytes: s.available_bytes,
                })
                .collect()
        })
    }

    fn check_blocking(&self) {
        let state = self.store.current_state();
        let Some(watermarks) = watermarks(&state, &self.configured) else {
            if self.was_enabled.swap(false, Ordering::Relaxed) {
                self.write(&state, released(&state), None, None);
            }
            return;
        };
        self.was_enabled.store(true, Ordering::Relaxed);
        let Some((level, deciding)) = self
            .volumes()
            .and_then(|volumes| watermarks.classify_volumes(&volumes))
        else {
            return;
        };
        let previous = disk_usage_map(&state).get(&self.node_id).map(|u| u.level);
        if previous != Some(level) {
            let record = NodeDiskUsage {
                total_bytes: deciding.total_bytes,
                available_bytes: deciding.available_bytes,
                level,
            };
            if let Ok(value) = serde_json::to_string(&record) {
                self.apply(
                    "disk_usage_commit_failed",
                    ClusterStateDelta::PutCustom {
                        kind: DISK_USAGE_CUSTOM_KIND.to_owned(),
                        id: self.node_id.as_str().to_owned(),
                        value,
                    },
                );
                if previous.is_some() || level != DiskUsageLevel::Normal {
                    log_node_stage_transition(
                        &self.logger,
                        "quorix-cli",
                        self.node_id.as_str(),
                        previous,
                        level,
                        deciding,
                        watermarks,
                    );
                }
            }
        }
        let state = self.store.current_state();
        let levels = HashMap::from([(self.node_id.clone(), level)]);
        // Every index of a node on its own is on that node.
        let blocks = planned(&state, &levels, |_| HashSet::from([self.node_id.clone()]));
        self.write(&state, blocks, Some(deciding), Some(watermarks));
    }

    fn write(
        &self,
        state: &ClusterState,
        blocks: Blocks,
        deciding: Option<VolumeDiskSpace>,
        watermarks: Option<DiskWatermarks>,
    ) {
        for (uuid, value) in blocks.indices {
            let Some(meta) = state.indices.values().find(|meta| meta.uuid == uuid) else {
                continue;
            };
            let blocked = value.is_some();
            match self.engine.update_settings(&meta.name, block_update(value)) {
                Ok(_) => log_flood_block_transition(
                    &self.logger,
                    "quorix-cli",
                    &meta.name,
                    blocked,
                    deciding,
                    watermarks,
                ),
                Err(err) => self.logger.warn(
                    "quorix-cli",
                    "flood_block_update_failed",
                    &[("index", &meta.name), ("error", &err.to_string())],
                ),
            }
        }
        if let Some(value) = blocks.create_index
            && let Err(err) = self.engine.set_create_index_block(value)
        {
            self.logger.warn(
                "quorix-cli",
                "create_index_block_failed",
                &[("error", &err.to_string())],
            );
        }
    }

    fn apply(&self, event: &str, delta: ClusterStateDelta) {
        if let Err(err) = self.store.apply_delta_sync(delta) {
            self.logger
                .warn("quorix-cli", event, &[("error", &err.to_string())]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::IndexUuid;

    #[test]
    fn flood_block_log_formats_index_used_share_and_limit() {
        let vol = VolumeDiskSpace {
            device_id: 1,
            total_bytes: 1000,
            available_bytes: 40,
        };
        let wm = DiskWatermarks::default();
        assert_eq!(format_used_share(vol), "96.0%");
        assert_eq!(format_watermark_limit(wm.flood_stage), "95.0%");
        assert_eq!(format_watermark_limit(wm.high), "90.0%");
        assert_eq!(stage_name(DiskUsageLevel::FloodStage), "flood_stage");
        let state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        assert!(released(&state).indices.is_empty());
    }
}
