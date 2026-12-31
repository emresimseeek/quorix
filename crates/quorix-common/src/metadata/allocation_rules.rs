//! Allocation rules of OpenSearch that do not depend on where copies are: the `enable`
//! switches, the `require`, `include` and `exclude` node filters, the per node limits and
//! `auto_expand_replicas`.
//!
//! The planner of the cluster state and the ledger of a lone node use the same functions, so
//! both read a setting the same way.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use super::cluster::ClusterNode;
use super::state::ClusterState;
use super::templates::wildcard_match;

/// `cluster.routing.allocation.enable`.
pub const CLUSTER_ENABLE: &str = "cluster.routing.allocation.enable";
/// `index.routing.allocation.enable`.
pub const INDEX_ENABLE: &str = "index.routing.allocation.enable";
/// `cluster.routing.allocation.total_shards_per_node`.
pub const CLUSTER_PER_NODE: &str = "cluster.routing.allocation.total_shards_per_node";
/// `cluster.routing.allocation.total_primary_shards_per_node`.
pub const CLUSTER_PRIMARIES_PER_NODE: &str =
    "cluster.routing.allocation.total_primary_shards_per_node";
/// `index.routing.allocation.total_shards_per_node`.
pub const INDEX_PER_NODE: &str = "index.routing.allocation.total_shards_per_node";
/// `index.routing.allocation.total_primary_shards_per_node`.
pub const INDEX_PRIMARIES_PER_NODE: &str = "index.routing.allocation.total_primary_shards_per_node";
/// `index.auto_expand_replicas`.
pub const AUTO_EXPAND: &str = "index.auto_expand_replicas";
/// `cluster.routing.rebalance.enable`.
pub const CLUSTER_REBALANCE_ENABLE: &str = "cluster.routing.rebalance.enable";
/// `index.routing.rebalance.enable`.
pub const INDEX_REBALANCE_ENABLE: &str = "index.routing.rebalance.enable";
/// `cluster.routing.allocation.allow_rebalance`.
pub const ALLOW_REBALANCE: &str = "cluster.routing.allocation.allow_rebalance";
/// `cluster.routing.allocation.cluster_concurrent_rebalance`.
pub const CONCURRENT_REBALANCE: &str = "cluster.routing.allocation.cluster_concurrent_rebalance";
/// `cluster.routing.allocation.balance.shard`.
pub const BALANCE_SHARD: &str = "cluster.routing.allocation.balance.shard";
/// `cluster.routing.allocation.balance.index`.
pub const BALANCE_INDEX: &str = "cluster.routing.allocation.balance.index";
/// `cluster.routing.allocation.balance.threshold`.
pub const BALANCE_THRESHOLD: &str = "cluster.routing.allocation.balance.threshold";
/// `cluster.routing.allocation.balance.prefer_primary`.
pub const BALANCE_PREFER_PRIMARY: &str = "cluster.routing.allocation.balance.prefer_primary";
/// `cluster.routing.allocation.disk.threshold_enabled`.
pub const DISK_THRESHOLD_ENABLED: &str = "cluster.routing.allocation.disk.threshold_enabled";
/// `cluster.routing.allocation.disk.include_relocations`.
pub const DISK_INCLUDE_RELOCATIONS: &str = "cluster.routing.allocation.disk.include_relocations";
/// `cluster.routing.allocation.disk.reroute_interval`.
pub const DISK_REROUTE_INTERVAL: &str = "cluster.routing.allocation.disk.reroute_interval";
/// `cluster.routing.allocation.disk.watermark.enable_for_single_data_node`.
pub const DISK_ENABLE_FOR_SINGLE_DATA_NODE: &str =
    "cluster.routing.allocation.disk.watermark.enable_for_single_data_node";
/// `cluster.routing.allocation.disk.watermark.low`.
pub const DISK_WATERMARK_LOW: &str = "cluster.routing.allocation.disk.watermark.low";
/// `cluster.routing.allocation.disk.watermark.high`.
pub const DISK_WATERMARK_HIGH: &str = "cluster.routing.allocation.disk.watermark.high";
/// `cluster.routing.allocation.disk.watermark.flood_stage`.
pub const DISK_WATERMARK_FLOOD_STAGE: &str =
    "cluster.routing.allocation.disk.watermark.flood_stage";
/// `cluster.blocks.create_index`.
pub const CLUSTER_CREATE_INDEX_BLOCK: &str = "cluster.blocks.create_index";
/// `cluster.blocks.create_index.auto_release`.
pub const CLUSTER_CREATE_INDEX_AUTO_RELEASE: &str = "cluster.blocks.create_index.auto_release";
/// `ClusterState::custom` kind holding per-node committed [`NodeDiskUsage`] records.
pub const DISK_USAGE_CUSTOM_KIND: &str = "disk_usage";
/// Default value of `cluster.routing.allocation.disk.watermark.low`.
pub const DEFAULT_DISK_WATERMARK_LOW: &str = "85%";
/// Default value of `cluster.routing.allocation.disk.watermark.high`.
pub const DEFAULT_DISK_WATERMARK_HIGH: &str = "90%";
/// Default value of `cluster.routing.allocation.disk.watermark.flood_stage`.
pub const DEFAULT_DISK_WATERMARK_FLOOD_STAGE: &str = "95%";

/// Parsed disk watermark value: either used percentage `[0.0, 100.0]` or free bytes.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum DiskWatermarkValue {
    /// Percentage of total volume bytes used (e.g. `"85%"` or ratio `"0.85"` -> `85.0`).
    Percent(f64),
    /// Minimum free bytes remaining on the volume (e.g. `"50gb"`).
    Bytes(u64),
}

impl DiskWatermarkValue {
    /// Parses an OpenSearch disk watermark string (`"85%"`, `"0.85"`, `"50gb"`, `"100mb"`, ...).
    pub fn parse(key: &str, raw: &str) -> Result<Self, String> {
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() {
            return Err(format!("invalid value [{raw}] for [{key}]"));
        }
        if let Some(pct) = s.strip_suffix('%') {
            let v = pct
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("invalid percentage [{raw}] for [{key}]"))?;
            if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                return Err(format!(
                    "disk watermark percentage [{raw}] for [{key}] must be in [0%, 100%]"
                ));
            }
            return Ok(Self::Percent(v));
        }
        for (suffix, mult) in [
            ("pb", 1024u64.pow(5)),
            ("tb", 1024u64.pow(4)),
            ("gb", 1024u64.pow(3)),
            ("mb", 1024u64.pow(2)),
            ("kb", 1024u64),
            ("p", 1024u64.pow(5)),
            ("t", 1024u64.pow(4)),
            ("g", 1024u64.pow(3)),
            ("m", 1024u64.pow(2)),
            ("k", 1024u64),
            ("b", 1u64),
        ] {
            if let Some(num) = s.strip_suffix(suffix) {
                let n = num
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| format!("invalid byte size [{raw}] for [{key}]"))?;
                let bytes = n
                    .checked_mul(mult)
                    .ok_or_else(|| format!("byte size [{raw}] for [{key}] overflows u64"))?;
                return Ok(Self::Bytes(bytes));
            }
        }
        // Bare number: treat `[0.0, 1.0]` with decimal point as ratio; integer >= 2 as bytes.
        if s.contains('.') {
            let v = s
                .parse::<f64>()
                .map_err(|_| format!("invalid ratio [{raw}] for [{key}]"))?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!(
                    "disk watermark ratio [{raw}] for [{key}] must be in [0.0, 1.0]"
                ));
            }
            return Ok(Self::Percent(v * 100.0));
        }
        let n = s
            .parse::<u64>()
            .map_err(|_| format!("invalid disk watermark [{raw}] for [{key}]"))?;
        Ok(Self::Bytes(n))
    }

    /// Returns `true` when this watermark is expressed as a used percentage.
    #[must_use]
    pub const fn is_percent(self) -> bool {
        matches!(self, Self::Percent(_))
    }

    /// Returns `true` when `(total_bytes, available_bytes)` meets or exceeds this watermark.
    #[must_use]
    pub fn breached(self, total_bytes: u64, available_bytes: u64) -> bool {
        if total_bytes == 0 {
            return false;
        }
        match self {
            Self::Percent(pct) => {
                let used = total_bytes.saturating_sub(available_bytes);
                let used_pct = (used as f64 / total_bytes as f64) * 100.0;
                used_pct >= pct
            }
            Self::Bytes(min_free) => available_bytes <= min_free,
        }
    }
}

/// Validated trio of disk watermarks (`low`, `high`, `flood_stage`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DiskWatermarks {
    /// Low watermark (default `85%`).
    pub low: DiskWatermarkValue,
    /// High watermark (default `90%`).
    pub high: DiskWatermarkValue,
    /// Flood-stage watermark (default `95%`).
    pub flood_stage: DiskWatermarkValue,
}

impl Default for DiskWatermarks {
    fn default() -> Self {
        Self {
            low: DiskWatermarkValue::Percent(85.0),
            high: DiskWatermarkValue::Percent(90.0),
            flood_stage: DiskWatermarkValue::Percent(95.0),
        }
    }
}

/// Space reading for one distinct filesystem volume (`st_dev`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VolumeDiskSpace {
    /// Filesystem device id (`st_dev` on Unix, `0` when unknown).
    pub device_id: u64,
    /// Total bytes on the volume.
    pub total_bytes: u64,
    /// Free bytes available to non-root callers on the volume.
    pub available_bytes: u64,
}

/// Rounding step used when reporting per-shard store sizes to the leader (1 KiB).
pub const SHARD_SIZE_ROUNDING_BYTES: u64 = 1024;

/// Rounds a shard byte count upward to [`SHARD_SIZE_ROUNDING_BYTES`] so capacity checks never
/// underestimate a copy.
#[must_use]
pub const fn round_shard_size_up(bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    let step = SHARD_SIZE_ROUNDING_BYTES;
    bytes.saturating_add(step - 1) / step * step
}

impl DiskWatermarks {
    /// Parses and validates all three watermarks together (forbids mixing percent/ratio and bytes).
    pub fn parse(low: &str, high: &str, flood_stage: &str) -> Result<Self, String> {
        let low = DiskWatermarkValue::parse(DISK_WATERMARK_LOW, low)?;
        let high = DiskWatermarkValue::parse(DISK_WATERMARK_HIGH, high)?;
        let flood_stage = DiskWatermarkValue::parse(DISK_WATERMARK_FLOOD_STAGE, flood_stage)?;
        match (low, high, flood_stage) {
            (
                DiskWatermarkValue::Percent(l),
                DiskWatermarkValue::Percent(h),
                DiskWatermarkValue::Percent(f),
            ) => {
                if l > h {
                    return Err(format!(
                        "low disk watermark [{l}%] must not exceed high disk watermark [{h}%]"
                    ));
                }
                if h > f {
                    return Err(format!(
                        "high disk watermark [{h}%] must not exceed flood-stage disk watermark [{f}%]"
                    ));
                }
            }
            (
                DiskWatermarkValue::Bytes(l),
                DiskWatermarkValue::Bytes(h),
                DiskWatermarkValue::Bytes(f),
            ) => {
                if l < h {
                    return Err(format!(
                        "low disk watermark [{l}] must not be less than high disk watermark [{h}]"
                    ));
                }
                if h < f {
                    return Err(format!(
                        "high disk watermark [{h}] must not be less than flood-stage disk watermark [{f}]"
                    ));
                }
            }
            _ => {
                return Err(
                    "disk watermarks must not mix percentage/ratio and byte-size values".to_owned(),
                );
            }
        }
        Ok(Self {
            low,
            high,
            flood_stage,
        })
    }

    /// Reads disk watermarks from cluster allocation settings, falling back to defaults when unset
    /// or invalid.
    #[must_use]
    pub fn from_settings(settings: &AllocationSettings) -> Self {
        let low = settings
            .get(DISK_WATERMARK_LOW)
            .unwrap_or(DEFAULT_DISK_WATERMARK_LOW);
        let high = settings
            .get(DISK_WATERMARK_HIGH)
            .unwrap_or(DEFAULT_DISK_WATERMARK_HIGH);
        let flood = settings
            .get(DISK_WATERMARK_FLOOD_STAGE)
            .unwrap_or(DEFAULT_DISK_WATERMARK_FLOOD_STAGE);
        Self::parse(low, high, flood).unwrap_or_default()
    }

    /// Classifies `(total_bytes, available_bytes)` with no hysteresis.
    #[must_use]
    pub fn classify(self, total_bytes: u64, available_bytes: u64) -> DiskUsageLevel {
        if self.flood_stage.breached(total_bytes, available_bytes) {
            DiskUsageLevel::FloodStage
        } else if self.high.breached(total_bytes, available_bytes) {
            DiskUsageLevel::High
        } else if self.low.breached(total_bytes, available_bytes) {
            DiskUsageLevel::Low
        } else {
            DiskUsageLevel::Normal
        }
    }

    /// Evaluates every volume individually (percent, ratio, or byte watermarks) and returns the
    /// worst level together with the deciding volume. Returns `None` if `volumes` is empty.
    #[must_use]
    pub fn classify_volumes(
        self,
        volumes: &[VolumeDiskSpace],
    ) -> Option<(DiskUsageLevel, VolumeDiskSpace)> {
        let mut worst: Option<(DiskUsageLevel, VolumeDiskSpace)> = None;
        for &vol in volumes {
            if vol.total_bytes == 0 {
                continue;
            }
            let level = self.classify(vol.total_bytes, vol.available_bytes);
            let replace = match worst {
                None => true,
                Some((prev_level, prev_vol)) => {
                    level > prev_level
                        || (level == prev_level
                            && (vol.available_bytes < prev_vol.available_bytes
                                || (vol.available_bytes == prev_vol.available_bytes
                                    && vol.device_id < prev_vol.device_id)))
                }
            };
            if replace {
                worst = Some((level, vol));
            }
        }
        worst
    }

    /// Returns `true` when every volume stays strictly below `limit` after subtracting
    /// `add_bytes` from its available space. Returns `false` if `volumes` is empty.
    #[must_use]
    pub fn fits_additional(
        self,
        volumes: &[VolumeDiskSpace],
        add_bytes: u64,
        limit: DiskUsageLevel,
    ) -> bool {
        if volumes.is_empty() {
            return false;
        }
        volumes.iter().all(|vol| {
            vol.total_bytes > 0
                && self.classify(
                    vol.total_bytes,
                    vol.available_bytes.saturating_sub(add_bytes),
                ) < limit
        })
    }
}

/// Watermark level of one node's fullest data volume.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DiskUsageLevel {
    /// Below low watermark (or unknown usage).
    #[default]
    Normal,
    /// At or above low watermark, below high watermark.
    Low,
    /// At or above high watermark, below flood stage.
    High,
    /// At or above flood stage.
    FloodStage,
}

/// Committed per-node disk usage record stored under `ClusterState::custom["disk_usage"][node_id]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NodeDiskUsage {
    /// Total bytes on the node's fullest data volume.
    pub total_bytes: u64,
    /// Free bytes available to non-root callers on that volume.
    pub available_bytes: u64,
    /// Watermark level when this record was committed.
    pub level: DiskUsageLevel,
}

/// Reads all committed [`NodeDiskUsage`] records from `ClusterState::custom["disk_usage"]`.
#[must_use]
pub fn disk_usage_map(state: &ClusterState) -> BTreeMap<crate::ids::NodeId, NodeDiskUsage> {
    let mut out = BTreeMap::new();
    let prefix = format!("{DISK_USAGE_CUSTOM_KIND}/");
    for (key, raw) in state.custom.iter() {
        let Some(id_str) = key.strip_prefix(&prefix) else {
            continue;
        };
        let Ok(node_id) = crate::ids::NodeId::new(id_str) else {
            continue;
        };
        if let Ok(usage) = serde_json::from_str::<NodeDiskUsage>(raw) {
            out.insert(node_id, usage);
        }
    }
    out
}

/// Returns `true` when the transient cluster settings map explicitly sets
/// `cluster.blocks.create_index` to `true`.
#[must_use]
pub fn transient_create_index_block(state: &ClusterState) -> bool {
    let transient: BTreeMap<String, String> = state
        .custom_value("cluster_settings", "transient")
        .and_then(|raw| serde_json::from_str(raw).ok())
        .unwrap_or_default();
    transient
        .get(CLUSTER_CREATE_INDEX_BLOCK)
        .map(|raw| joined(raw))
        .is_some_and(|text| text.trim().eq_ignore_ascii_case("true"))
}

/// Reads `(cluster.blocks.create_index, cluster.blocks.create_index.auto_release)` from state,
/// with transient settings overriding persistent ones.
#[must_use]
pub fn cluster_create_index_block(state: &ClusterState) -> (bool, bool) {
    let parse_map = |id: &str| -> BTreeMap<String, String> {
        state
            .custom_value("cluster_settings", id)
            .and_then(|raw| serde_json::from_str(raw).ok())
            .unwrap_or_default()
    };
    let persistent = parse_map("persistent");
    let transient = parse_map("transient");
    let get_bool = |key: &str, default: bool| {
        transient
            .get(key)
            .or_else(|| persistent.get(key))
            .map(|raw| joined(raw))
            .and_then(|text| match text.trim().to_ascii_lowercase().as_str() {
                "true" => Some(true),
                "false" => Some(false),
                _ => None,
            })
            .unwrap_or(default)
    };
    (
        get_bool(CLUSTER_CREATE_INDEX_BLOCK, false),
        get_bool(CLUSTER_CREATE_INDEX_AUTO_RELEASE, true),
    )
}

/// Validates shard-limit pairs per scope and merged (transient over persistent) disk watermarks
/// inside the state machine so concurrent updates cannot leave invalid combinations.
pub(crate) fn validate_cluster_settings_maps(
    persistent: &BTreeMap<String, String>,
    transient: &BTreeMap<String, String>,
    wm_touched: bool,
) -> Result<(), String> {
    // Validate `max_shards_per_cluster >= max_shards_per_node` pairs within each scope.
    for scope in [persistent, transient] {
        for (cluster_key, node_key) in [
            (
                "cluster.max_shards_per_cluster",
                "cluster.max_shards_per_node",
            ),
            (
                "cluster.max_remote_shards_per_cluster",
                "cluster.max_remote_shards_per_node",
            ),
        ] {
            if !scope.contains_key(cluster_key) && !scope.contains_key(node_key) {
                continue;
            }
            let (Some(raw_c), Some(raw_n)) = (scope.get(cluster_key), scope.get(node_key)) else {
                continue;
            };
            let per_cluster = int_setting(Some(&joined(raw_c)));
            let per_node = int_setting(Some(&joined(raw_n)));
            if per_cluster != -1 && per_cluster < per_node && per_node >= 0 {
                return Err(format!(
                    "MaxShardPerCluster {per_cluster} should be greater than or equal to \
                     MaxShardPerNode {per_node}"
                ));
            }
        }
    }
    if wm_touched {
        let pick = |key: &str, default: &str| {
            transient
                .get(key)
                .or_else(|| persistent.get(key))
                .map(|raw| joined(raw))
                .unwrap_or_else(|| default.to_owned())
        };
        let low = pick(DISK_WATERMARK_LOW, DEFAULT_DISK_WATERMARK_LOW);
        let high = pick(DISK_WATERMARK_HIGH, DEFAULT_DISK_WATERMARK_HIGH);
        let flood = pick(
            DISK_WATERMARK_FLOOD_STAGE,
            DEFAULT_DISK_WATERMARK_FLOOD_STAGE,
        );
        DiskWatermarks::parse(&low, &high, &flood)?;
    }
    Ok(())
}

/// Value of `cluster.routing.allocation.enable` and its index counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enable {
    /// Everything may be allocated.
    All,
    /// Only primaries.
    Primaries,
    /// Only primaries of new indices.
    NewPrimaries,
    /// Nothing.
    None,
}

/// Reads an `enable` value; an unknown text counts as `all`.
#[must_use]
pub fn parse_enable(text: &str) -> Enable {
    match text.trim().to_ascii_lowercase().as_str() {
        "none" => Enable::None,
        "primaries" => Enable::Primaries,
        "new_primaries" => Enable::NewPrimaries,
        _ => Enable::All,
    }
}

/// Value of `cluster.routing.rebalance.enable` and its index counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebalanceEnable {
    /// Every copy may move.
    All,
    /// Only copies that hold the primary.
    Primaries,
    /// Only copies that hold replicas.
    Replicas,
    /// Nothing moves.
    None,
}

/// Reads a rebalance `enable` value; an unknown text counts as `all`.
#[must_use]
pub fn parse_rebalance_enable(text: &str) -> RebalanceEnable {
    match text.trim().to_ascii_lowercase().as_str() {
        "none" => RebalanceEnable::None,
        "primaries" => RebalanceEnable::Primaries,
        "replicas" => RebalanceEnable::Replicas,
        _ => RebalanceEnable::All,
    }
}

impl RebalanceEnable {
    /// Whether a copy that holds the primary (`primary`) or a replica may move.
    #[must_use]
    pub fn allows(self, primary: bool) -> bool {
        match self {
            Self::All => true,
            Self::Primaries => primary,
            Self::Replicas => !primary,
            Self::None => false,
        }
    }
}

/// Value of `cluster.routing.allocation.allow_rebalance`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowRebalance {
    /// Always.
    Always,
    /// When every primary is active.
    IndicesPrimariesActive,
    /// When every copy is active.
    IndicesAllActive,
}

/// Reads `allow_rebalance`; an unknown text counts as the default.
#[must_use]
pub fn parse_allow_rebalance(text: &str) -> AllowRebalance {
    match text.trim().to_ascii_lowercase().as_str() {
        "always" => AllowRebalance::Always,
        "indices_primaries_active" | "indicesprimariesactive" => {
            AllowRebalance::IndicesPrimariesActive
        }
        _ => AllowRebalance::IndicesAllActive,
    }
}

/// A setting of the index: created with the `index.` prefix, updated without it.
#[must_use]
pub fn lookup<'a>(extra: &'a BTreeMap<String, String>, key: &str) -> Option<&'a String> {
    extra
        .get(key)
        .or_else(|| extra.get(key.strip_prefix("index.").unwrap_or(key)))
}

/// `attribute -> values` of one family of filters; the `_tier` filters belong to other deciders.
pub type Filters = BTreeMap<String, Vec<String>>;

/// Reads the filters whose key starts with `prefix`.
pub fn read_filters(prefix: &str, entries: impl Iterator<Item = (String, String)>) -> Filters {
    let mut out = Filters::new();
    for (key, value) in entries {
        let Some(attribute) = key.strip_prefix(prefix) else {
            continue;
        };
        if attribute.starts_with("_tier") {
            continue;
        }
        let values: Vec<String> = value
            .split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_owned)
            .collect();
        if !values.is_empty() {
            out.insert(attribute.to_owned(), values);
        }
    }
    out
}

/// The host part of an `host:port` address.
#[must_use]
pub fn host_of(addr: &str) -> &str {
    let host = addr.rsplit_once(':').map_or(addr, |(host, _)| host);
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host.is_empty() { "127.0.0.1" } else { host }
}

/// What the filters can see of a node.
#[derive(Debug, Clone)]
pub struct NodeFacts {
    /// Node id.
    pub id: String,
    /// Node name.
    pub name: String,
    /// Host of the node.
    pub host: String,
    /// Address of the node.
    pub ip: String,
    /// Attributes of the node.
    pub attributes: BTreeMap<String, String>,
}

impl NodeFacts {
    /// The facts of a cluster node.
    #[must_use]
    pub fn of(node: &ClusterNode) -> Self {
        let host = host_of(&node.http_addr).to_owned();
        Self {
            id: node.id.as_str().to_owned(),
            name: node.name.clone(),
            ip: host.clone(),
            host,
            attributes: node.attributes.clone(),
        }
    }
}

/// `DiscoveryNodeFilters#match`: `and` for the `require` filters, otherwise a match of any value
/// of any attribute is enough.
#[must_use]
pub fn node_matches(filters: &Filters, and: bool, node: &NodeFacts) -> bool {
    for (attribute, values) in filters {
        let text_matches = |candidates: &[&str]| -> Vec<bool> {
            values
                .iter()
                .map(|v| candidates.iter().any(|c| wildcard_match(v, c)))
                .collect()
        };
        let verdicts: Vec<bool> = match attribute.as_str() {
            "_ip" | "_host_ip" | "_publish_ip" => {
                let any = text_matches(&[&node.ip]).into_iter().any(|m| m);
                if and {
                    if any {
                        continue;
                    }
                    return false;
                }
                if any {
                    return true;
                }
                continue;
            }
            "_host" => text_matches(&[&node.host]),
            "_id" => values.iter().map(|v| *v == node.id).collect(),
            "_name" | "name" => text_matches(&[&node.name]),
            other => {
                let Some(actual) = node.attributes.get(other) else {
                    if and {
                        return false;
                    }
                    continue;
                };
                text_matches(&[actual])
            }
        };
        if and {
            if verdicts.iter().any(|m| !m) {
                return false;
            }
        } else if verdicts.iter().any(|m| *m) {
            return true;
        }
    }
    and
}

/// `attribute:"v1 OR v2",...` as `DiscoveryNodeFilters` prints its filters.
#[must_use]
pub fn filters_text(filters: &Filters, and: bool) -> String {
    let joiner = if and { " AND " } else { " OR " };
    filters
        .iter()
        .map(|(attribute, values)| format!("{attribute}:\"{}\"", values.join(joiner)))
        .collect::<Vec<_>>()
        .join(",")
}

/// A cluster setting as the text it reads: a list is joined with commas.
fn joined(raw: &str) -> String {
    use serde_json::Value;
    let text = |value: &Value| match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => items.iter().map(text).collect::<Vec<_>>().join(","),
        Ok(value) => text(&value),
        Err(_) => raw.to_owned(),
    }
}

/// The routing settings of the cluster (`cluster.routing.*`), `transient` over `persistent`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AllocationSettings {
    values: BTreeMap<String, String>,
}

const ROUTING_PREFIX: &str = "cluster.routing.";

impl AllocationSettings {
    /// Reads the routing settings out of the stored settings maps.
    #[must_use]
    pub fn from_maps(
        persistent: &BTreeMap<String, String>,
        transient: &BTreeMap<String, String>,
    ) -> Self {
        let mut values = BTreeMap::new();
        for map in [persistent, transient] {
            for (key, raw) in map {
                if key.starts_with(ROUTING_PREFIX) {
                    values.insert(key.clone(), joined(raw));
                }
            }
        }
        Self { values }
    }

    /// Takes `value` for `key` when no setting of the cluster names it.
    #[must_use]
    pub fn or_default(mut self, key: &str, value: &str) -> Self {
        self.values
            .entry(key.to_owned())
            .or_insert_with(|| value.to_owned());
        self
    }

    /// Reads the routing settings out of the settings documents of the cluster state.
    #[must_use]
    pub fn from_state(state: &ClusterState) -> Self {
        let parse = |id: &str| -> BTreeMap<String, String> {
            state
                .custom_value("cluster_settings", id)
                .and_then(|raw| serde_json::from_str(raw).ok())
                .unwrap_or_default()
        };
        Self::from_maps(&parse("persistent"), &parse("transient"))
    }

    /// The value of a key, as text.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    /// The integer of a key, `-1` when it is missing or not a number.
    #[must_use]
    pub fn int(&self, key: &str) -> i64 {
        int_setting(self.get(key))
    }

    /// The non-negative finite float of a key, `None` when missing or invalid.
    #[must_use]
    pub fn float(&self, key: &str) -> Option<f64> {
        let value = self.get(key)?.trim().parse::<f64>().ok()?;
        (value.is_finite() && value >= 0.0).then_some(value)
    }

    /// The boolean of a key, `None` when missing or invalid.
    #[must_use]
    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.get(key)?.trim().to_ascii_lowercase().as_str() {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    }

    fn entries(&self, prefix: &str) -> impl Iterator<Item = (String, String)> + '_ {
        let prefix = prefix.to_owned();
        self.values
            .iter()
            .filter(move |(key, _)| key.starts_with(&prefix))
            .map(|(key, value)| (key.clone(), value.clone()))
    }
}

/// An integer setting, `-1` when it is missing or not a number.
#[must_use]
pub fn int_setting(text: Option<&str>) -> i64 {
    text.and_then(|t| t.trim().parse::<i64>().ok())
        .unwrap_or(-1)
}

/// The `require`, `include` and `exclude` filters of one scope.
#[derive(Debug, Clone, Default)]
pub struct FilterSet {
    scope: &'static str,
    require: Filters,
    include: Filters,
    exclude: Filters,
}

impl FilterSet {
    /// The filters of the cluster.
    #[must_use]
    pub fn of_cluster(settings: &AllocationSettings) -> Self {
        let read = |family: &str| {
            let key = format!("cluster.routing.allocation.{family}.");
            read_filters(&key, settings.entries(&key))
        };
        Self {
            scope: "cluster",
            require: read("require"),
            include: read("include"),
            exclude: read("exclude"),
        }
    }

    /// The filters of one index, from its settings.
    #[must_use]
    pub fn of_index(extra: &BTreeMap<String, String>) -> Self {
        let read = |family: &str| {
            let prefix = format!("index.routing.allocation.{family}.");
            let bare = format!("routing.allocation.{family}.");
            let mut found = BTreeMap::new();
            for (key, value) in extra {
                if key.starts_with(&prefix) {
                    found.insert(key.clone(), value.clone());
                } else if key.starts_with(&bare) {
                    found.insert(format!("index.{key}"), value.clone());
                }
            }
            read_filters(&prefix, found.into_iter())
        };
        Self {
            scope: "index",
            require: read("require"),
            include: read("include"),
            exclude: read("exclude"),
        }
    }

    /// Whether no filter is set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.require.is_empty() && self.include.is_empty() && self.exclude.is_empty()
    }

    /// Why the filters refuse `node`, in the words of the filter decider.
    #[must_use]
    pub fn refusal(&self, node: &NodeFacts) -> Option<String> {
        let scope = self.scope;
        for (and, family, filters) in [
            (true, "require", &self.require),
            (false, "include", &self.include),
            (false, "exclude", &self.exclude),
        ] {
            if filters.is_empty() {
                continue;
            }
            let matched = node_matches(filters, and, node);
            let text = filters_text(filters, and);
            let key = format!("{scope}.routing.allocation.{family}");
            if family == "exclude" {
                if matched {
                    return Some(format!(
                        "node matches {scope} setting [{key}] filters [{text}]"
                    ));
                }
            } else if !matched {
                // The decider words the include filter of the cluster without "match".
                let verb = if scope == "cluster" && family == "include" {
                    "node does not"
                } else {
                    "node does not match"
                };
                return Some(format!("{verb} {scope} setting [{key}] filters [{text}]"));
            }
        }
        None
    }

    /// Whether the filters let `node` hold a copy.
    #[must_use]
    pub fn allows(&self, node: &NodeFacts) -> bool {
        self.refusal(node).is_none()
    }
}

/// Why the allocation filters refuse `node`: the filters of the index first, then the ones of the
/// cluster.
#[must_use]
pub fn filter_refusal(
    index_extra: &BTreeMap<String, String>,
    cluster: &AllocationSettings,
    node: &NodeFacts,
) -> Option<String> {
    FilterSet::of_index(index_extra)
        .refusal(node)
        .or_else(|| FilterSet::of_cluster(cluster).refusal(node))
}

/// The number of replicas `index.auto_expand_replicas` asks for when `matching` data nodes may
/// hold a copy; `None` when the setting is off or leaves the count alone.
#[must_use]
pub fn auto_expand_replicas(extra: &BTreeMap<String, String>, matching: usize) -> Option<u32> {
    let raw = lookup(extra, AUTO_EXPAND)?.trim();
    let (min, max) = raw.split_once('-')?;
    let min: i64 = min.trim().parse().ok()?;
    let max: i64 = if max.trim() == "all" {
        i64::from(i32::MAX)
    } else {
        max.trim().parse().ok()?
    };
    let matching = i64::try_from(matching).unwrap_or(i64::MAX);
    let ceiling = max.min(matching - 1);
    let mut replicas = matching - 1;
    if replicas < min {
        replicas = min;
    } else if replicas > ceiling {
        replicas = ceiling;
    }
    if replicas >= min && replicas <= ceiling {
        u32::try_from(replicas).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node() -> NodeFacts {
        NodeFacts {
            id: "id-1".to_owned(),
            name: "node-a".to_owned(),
            host: "10.0.0.1".to_owned(),
            ip: "10.0.0.1".to_owned(),
            attributes: BTreeMap::from([("rack".to_owned(), "r1".to_owned())]),
        }
    }

    fn filters(items: &[(&str, &str)]) -> Filters {
        read_filters(
            "p.",
            items
                .iter()
                .map(|(k, v)| (format!("p.{k}"), (*v).to_owned())),
        )
    }

    #[test]
    fn require_needs_every_value_and_attribute() {
        let me = node();
        assert!(node_matches(&filters(&[("_name", "node-*")]), true, &me));
        assert!(!node_matches(&filters(&[("_name", "other")]), true, &me));
        assert!(!node_matches(&filters(&[("rack", "r2")]), true, &me));
        assert!(!node_matches(&filters(&[("zone", "z1")]), true, &me));
        assert!(!node_matches(
            &filters(&[("_name", "node-a,node-b")]),
            true,
            &me
        ));
    }

    #[test]
    fn include_and_exclude_need_one_value() {
        let me = node();
        assert!(node_matches(&filters(&[("_name", "x,node-a")]), false, &me));
        assert!(!node_matches(&filters(&[("rack", "r2")]), false, &me));
        assert!(node_matches(&filters(&[("_ip", "10.0.*")]), false, &me));
        assert!(!node_matches(&filters(&[("_id", "id-2")]), false, &me));
    }

    #[test]
    fn a_refusing_filter_is_worded_like_the_filter_decider() {
        let me = node();
        let extra = |k: &str, v: &str| BTreeMap::from([(k.to_owned(), v.to_owned())]);
        let cluster = AllocationSettings::default();
        assert_eq!(
            filter_refusal(
                &extra("index.routing.allocation.require._name", "other"),
                &cluster,
                &me
            )
            .as_deref(),
            Some(
                "node does not match index setting [index.routing.allocation.require] filters [_name:\"other\"]"
            )
        );
        // An update keeps the key without the prefix; it counts the same.
        assert_eq!(
            filter_refusal(
                &extra("routing.allocation.exclude._name", "node-a,x"),
                &cluster,
                &me
            )
            .as_deref(),
            Some(
                "node matches index setting [index.routing.allocation.exclude] filters [_name:\"node-a OR x\"]"
            )
        );
        assert!(
            filter_refusal(
                &extra("index.routing.allocation.require._name", "node-a"),
                &cluster,
                &me
            )
            .is_none()
        );
        let from_cluster = AllocationSettings::from_maps(
            &BTreeMap::from([(
                "cluster.routing.allocation.exclude._name".to_owned(),
                "[\"node-a\",\"b\"]".to_owned(),
            )]),
            &BTreeMap::new(),
        );
        assert!(filter_refusal(&BTreeMap::new(), &from_cluster, &me).is_some());
    }

    #[test]
    fn a_setting_is_found_with_and_without_the_prefix() {
        let extra = BTreeMap::from([("routing.allocation.enable".to_owned(), "none".to_owned())]);
        assert_eq!(
            lookup(&extra, INDEX_ENABLE).map(String::as_str),
            Some("none")
        );
        let extra = BTreeMap::from([(INDEX_ENABLE.to_owned(), "all".to_owned())]);
        assert_eq!(
            lookup(&extra, INDEX_ENABLE).map(String::as_str),
            Some("all")
        );
    }

    #[test]
    fn transient_settings_win_over_persistent_ones() {
        let persistent = BTreeMap::from([(CLUSTER_ENABLE.to_owned(), "none".to_owned())]);
        let transient = BTreeMap::from([(CLUSTER_ENABLE.to_owned(), "primaries".to_owned())]);
        let settings = AllocationSettings::from_maps(&persistent, &transient);
        assert_eq!(settings.get(CLUSTER_ENABLE), Some("primaries"));
        assert_eq!(settings.int(CONCURRENT_REBALANCE), -1);
    }

    #[test]
    fn auto_expand_follows_the_matching_data_nodes() {
        let extra = |v: &str| BTreeMap::from([(AUTO_EXPAND.to_owned(), v.to_owned())]);
        assert_eq!(auto_expand_replicas(&extra("0-1"), 1), Some(0));
        assert_eq!(auto_expand_replicas(&extra("0-all"), 1), Some(0));
        assert_eq!(auto_expand_replicas(&extra("1-all"), 1), None);
        assert_eq!(auto_expand_replicas(&extra("1-all"), 2), Some(1));
        assert_eq!(auto_expand_replicas(&extra("0-all"), 4), Some(3));
        assert_eq!(auto_expand_replicas(&extra("0-2"), 4), Some(2));
        assert_eq!(auto_expand_replicas(&extra("false"), 1), None);
        assert_eq!(auto_expand_replicas(&BTreeMap::new(), 1), None);
        assert_eq!(auto_expand_replicas(&extra("0-all"), 0), None);
    }

    #[test]
    fn disk_watermark_parsing_and_validation_table() {
        // Valid defaults, percentages, ratios, and byte suffixes.
        let def = DiskWatermarks::parse("85%", "90%", "95%").expect("defaults");
        assert_eq!(def.classify(100, 16), DiskUsageLevel::Normal); // 84%
        assert_eq!(def.classify(100, 15), DiskUsageLevel::Low); // 85%
        assert_eq!(def.classify(100, 10), DiskUsageLevel::High); // 90%
        assert_eq!(def.classify(100, 5), DiskUsageLevel::FloodStage); // 95%

        let ratios = DiskWatermarks::parse("0.80", "0.90", "0.95").expect("ratios");
        assert_eq!(ratios.low, DiskWatermarkValue::Percent(80.0));
        assert_eq!(ratios.classify(100, 20), DiskUsageLevel::Low);

        let bytes = DiskWatermarks::parse("50gb", "20gb", "5gb").expect("bytes");
        let g = 1024u64.pow(3);
        assert_eq!(bytes.classify(200 * g, 51 * g), DiskUsageLevel::Normal);
        assert_eq!(bytes.classify(200 * g, 50 * g), DiskUsageLevel::Low);
        assert_eq!(bytes.classify(200 * g, 20 * g), DiskUsageLevel::High);
        assert_eq!(bytes.classify(200 * g, 5 * g), DiskUsageLevel::FloodStage);

        // Invalid combinations must be rejected.
        for (low, high, flood) in [
            ("85%", "20gb", "95%"),  // mixed percent and bytes
            ("0.85", "10gb", "5gb"), // mixed ratio and bytes
            ("92%", "90%", "95%"),   // low > high
            ("85%", "96%", "95%"),   // high > flood
            ("10gb", "20gb", "5gb"), // bytes low < high
            ("50gb", "5gb", "10gb"), // bytes high < flood
            ("101%", "90%", "95%"),  // out of range
            ("1.5", "0.9", "0.95"),  // ratio out of range
            ("", "90%", "95%"),      // empty
            ("abc", "90%", "95%"),   // garbage
        ] {
            assert!(
                DiskWatermarks::parse(low, high, flood).is_err(),
                "expected ({low}, {high}, {flood}) to fail"
            );
        }
    }

    #[test]
    fn classify_volumes_uses_worst_level_not_percent_and_preserves_transient_keys() {
        let g = 1024u64.pow(3);
        let bytes_wm = DiskWatermarks::parse("50gb", "30gb", "15gb").expect("bytes wm");
        // Volume 1: 1 TB with 40 GB free (96% used -> Low by bytes).
        // Volume 2: 100 GB with 20 GB free (80% used -> High by bytes).
        let v1 = VolumeDiskSpace {
            device_id: 1,
            total_bytes: 1000 * g,
            available_bytes: 40 * g,
        };
        let v2 = VolumeDiskSpace {
            device_id: 2,
            total_bytes: 100 * g,
            available_bytes: 20 * g,
        };
        let (level, deciding) = bytes_wm.classify_volumes(&[v1, v2]).expect("classified");
        assert_eq!(level, DiskUsageLevel::High);
        assert_eq!(deciding, v2);
        assert!(bytes_wm.classify_volumes(&[]).is_none());

        // Point 3: SetTransientClusterSetting updates only the named key without clobbering others.
        let mut base = ClusterState::empty(crate::ids::IndexUuid::from_bytes([7; 16]), "t");
        base.placement_version = crate::metadata::cluster::INDEX_BALANCE_PLACEMENT_VERSION;
        let after_other = base
            .apply_delta_pure(
                crate::metadata::ClusterStateDelta::SetTransientClusterSetting {
                    key: "cluster.routing.allocation.balance.shard".to_owned(),
                    value: Some("\"0.40\"".to_owned()),
                },
            )
            .expect("set balance")
            .next_state;
        let after_block = after_other
            .apply_delta_pure(
                crate::metadata::ClusterStateDelta::SetTransientClusterSetting {
                    key: CLUSTER_CREATE_INDEX_BLOCK.to_owned(),
                    value: Some("\"true\"".to_owned()),
                },
            )
            .expect("set block")
            .next_state;
        let after_clear = after_block
            .apply_delta_pure(
                crate::metadata::ClusterStateDelta::SetTransientClusterSetting {
                    key: CLUSTER_CREATE_INDEX_BLOCK.to_owned(),
                    value: None,
                },
            )
            .expect("clear block")
            .next_state;
        let transient: BTreeMap<String, String> = after_clear
            .custom_value("cluster_settings", "transient")
            .and_then(|raw| serde_json::from_str(raw).ok())
            .unwrap_or_default();
        assert_eq!(
            transient
                .get("cluster.routing.allocation.balance.shard")
                .map(String::as_str),
            Some("\"0.40\"")
        );
        assert!(!transient.contains_key(CLUSTER_CREATE_INDEX_BLOCK));
        assert!(!cluster_create_index_block(&after_clear).0);
    }
}
