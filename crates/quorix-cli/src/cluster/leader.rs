//! Work that only the leader does: failure detection, release of absent nodes, and the
//! removal of released nodes from the Raft group.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use quorix_common::{ClusterNode, ClusterStateDelta, NodeId, QuorixError};
use quorix_transport::CallClass;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

use super::calls::{CallSpec, call_collect};
use super::core::ClusterCore;
use super::membership::commit_delta;
use super::wire::{MAX_CONTROL_ANSWER, METHOD_PING, PingReply, decode, encode_ping_request};

/// How often leadership is looked at.
const LEADERSHIP_POLL: Duration = Duration::from_millis(200);

/// Starts the supervisor; it runs the leader tasks while this node leads and stops them when
/// it does not.
pub fn spawn(core: Arc<ClusterCore>, mut shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut running: Option<JoinHandle<()>> = None;
        loop {
            let leading = core.is_leader() && !core.is_shutting_down();
            if !leading && core.leader_raft_id().is_some() {
                // A running cluster has a leader already: its transient settings stay.
                core.drop_transient.store(false, Ordering::Relaxed);
            }
            if leading && running.as_ref().is_none_or(JoinHandle::is_finished) {
                core.logger.info("cluster", "leader_tasks_started", &[]);
                running = Some(tokio::spawn(follower_checks(Arc::clone(&core))));
            } else if !leading && let Some(task) = running.take() {
                task.abort();
                core.logger.info("cluster", "leader_tasks_stopped", &[]);
            }
            // After the leader tasks started: the commit can wait for a quorum.
            if leading && core.drop_transient.swap(false, Ordering::Relaxed) {
                drop_transient_settings(&core).await;
            }
            tokio::select! {
                () = tokio::time::sleep(LEADERSHIP_POLL) => {}
                _ = shutdown.changed() => break,
            }
            if *shutdown.borrow() {
                break;
            }
        }
        if let Some(task) = running {
            task.abort();
        }
    })
}

/// Removes the transient cluster settings that the stored state still holds after a restart of
/// the whole cluster.
async fn drop_transient_settings(core: &ClusterCore) {
    let delta = ClusterStateDelta::DeleteCustom {
        kind: quorix_http::KIND_CLUSTER_SETTINGS.to_owned(),
        id: quorix_http::CLUSTER_SETTINGS_TRANSIENT_ID.to_owned(),
    };
    if let Err(err) = commit_delta(core, delta).await {
        // The next look at leadership tries again.
        core.drop_transient.store(true, Ordering::Relaxed);
        core.logger.warn(
            "cluster",
            "transient_settings_not_dropped",
            &[("error", &err.to_string())],
        );
    }
}

/// What the leader knows about the health of one node.
#[derive(Debug, Default)]
struct Health {
    failures: u32,
    absent_since: Option<Instant>,
    /// Signature of `(index_uuid, in_sync)` when `NodeReleased` last returned `IllegalArgument`.
    /// Cleared automatically when an index is deleted or any copy set changes.
    release_blocked_sig: Option<u64>,
}

fn release_blocker_sig(state: &quorix_common::ClusterState) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut entries: Vec<(quorix_common::IndexUuid, u32, Vec<&NodeId>)> = state
        .indices
        .values()
        .flat_map(|meta| {
            meta.unit_allocations().map(move |(unit, alloc)| {
                let mut copies: Vec<&NodeId> = alloc.in_sync.iter().collect();
                copies.sort();
                (meta.uuid, unit, copies)
            })
        })
        .collect();
    entries.sort_by_key(|(uuid, unit, _)| (*uuid, *unit));
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (uuid, unit, copies) in entries {
        uuid.hash(&mut hasher);
        unit.hash(&mut hasher);
        copies.hash(&mut hasher);
    }
    hasher.finish()
}

/// Result of one ping.
enum PingResult {
    Alive(
        Box<ClusterNode>,
        Option<quorix_http::cluster_service::PrimaryOpenReport>,
        Option<u64>,
        Option<super::wire::DiskSample>,
        Option<Vec<super::wire::ShardSizeEntry>>,
    ),
    Failed {
        unreachable: bool,
        reason: String,
    },
}

async fn ping(core: &ClusterCore, node: &ClusterNode, body: Vec<u8>) -> PingResult {
    let timeout = core.settings.follower_check.timeout;
    let answer = call_collect(
        &core.network,
        &node.id,
        CallSpec {
            class: CallClass::Control,
            method: METHOD_PING,
            header: Vec::new(),
            body,
            timeout,
        },
        MAX_CONTROL_ANSWER,
    )
    .await;
    match answer.and_then(|bytes| decode::<PingReply>(&bytes)) {
        Ok(reply) if reply.node.id == node.id => PingResult::Alive(
            Box::new(reply.node),
            reply.primary_open,
            reply.applied_state_version,
            reply.disk,
            reply.shard_sizes,
        ),
        Ok(reply) => PingResult::Failed {
            unreachable: true,
            reason: format!("address answers as node [{}]", reply.node.id),
        },
        Err(err) => PingResult::Failed {
            unreachable: err.is_unreachable(),
            reason: err.to_string(),
        },
    }
}

/// Ephemeral per-node shard sizes held only in the leader's memory.
pub type ShardSizeMap = HashMap<NodeId, HashMap<(quorix_common::IndexUuid, u32), u64>>;

/// Cached disk sample together with the leader clock timestamp (ms) when it was received.
pub type TimedDiskSample = (super::wire::DiskSample, u64);

/// Filters `disk_samples` to fresh, non-empty samples whose total age (`reported age + time held`)
/// is at most `3 * disk_check_interval`.
#[must_use]
pub fn fresh_disk_samples(
    disk_samples: &HashMap<NodeId, TimedDiskSample>,
    now_ms: u64,
    disk_check_interval: Duration,
) -> HashMap<NodeId, Vec<quorix_common::VolumeDiskSpace>> {
    let max_age_ms = u64::try_from(disk_check_interval.as_millis())
        .unwrap_or(u64::MAX)
        .saturating_mul(3);
    disk_samples
        .iter()
        .filter_map(|(id, (sample, received_at_ms))| {
            let total_age = sample
                .age_ms
                .saturating_add(now_ms.saturating_sub(*received_at_ms));
            (!sample.volumes.is_empty() && total_age <= max_age_ms)
                .then(|| (id.clone(), sample.volumes.clone()))
        })
        .collect()
}

/// One leader-planned high-watermark evacuation move to commit via `ClusterStateDelta::MoveCopy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedMove {
    /// Target index uuid.
    pub index_uuid: quorix_common::IndexUuid,
    /// Shard unit (`0` for a whole index).
    pub shard: u32,
    /// Source node at or above the high watermark.
    pub from_node: NodeId,
    /// Destination node that stays strictly below the low watermark after receiving the copy.
    pub to_node: NodeId,
}

/// Decides whether the flood-stage `index.blocks.read_only_allow_delete` block should be set,
/// cleared, or left unchanged for one index.
///
/// Unknown-node rule (single source of truth):
/// - Nodes with a fresh report: `FloodStage` triggers blocking; all `< High` permits release.
/// - Unknown present nodes (never reported, stale, or failed probe): allowed for allocation in
///   `Placement`, excluded as evacuation targets in `plan_high_watermark_moves`, and block
///   flood-stage auto-release while present in the cluster.
/// - Departed nodes (`!node.present` or absent from `state.nodes`): ignored for flood-stage
///   auto-release so a node that left the cluster cannot pin an index read-only forever.
#[must_use]
pub fn index_flood_block_action(
    hosting: &HashSet<NodeId>,
    state: &quorix_common::ClusterState,
    known_levels: &HashMap<NodeId, quorix_common::DiskUsageLevel>,
    currently_blocked: bool,
) -> Option<Option<String>> {
    use quorix_common::DiskUsageLevel;

    let present_hosting: Vec<&NodeId> = hosting
        .iter()
        .filter(|id| state.nodes.get(*id).is_some_and(|n| n.present))
        .collect();
    let any_flood = present_hosting
        .iter()
        .any(|id| known_levels.get(*id) == Some(&DiskUsageLevel::FloodStage));
    if any_flood && !currently_blocked {
        return Some(Some("true".to_owned()));
    }
    if !any_flood && currently_blocked {
        let all_present_known_below_high = present_hosting.iter().all(|id| {
            known_levels
                .get(*id)
                .is_some_and(|l| *l < DiskUsageLevel::High)
        });
        if all_present_known_below_high {
            return Some(None);
        }
    }
    None
}

/// Plans size-aware high-watermark evacuations using the leader's ephemeral disk samples and
/// per-shard store sizes. Builds `Placement` once per round via [`quorix_common::MovePlanner`].
///
/// - Copies with unknown size are never moved for watermark reasons.
/// - Incoming relocations count against the target when `include_relocations` is `true` (and an
///   incoming relocation of unknown size conservatively blocks adding more moves to that target).
/// - A target is chosen only if every one of its volumes stays strictly below `Low` (and thus
///   below `High`) after adding incoming relocations and the candidate copy, so large copies
///   cannot bounce back and forth across nodes.
#[must_use]
pub fn plan_high_watermark_moves(
    state: &quorix_common::ClusterState,
    fresh_disks: &HashMap<NodeId, Vec<quorix_common::VolumeDiskSpace>>,
    shard_sizes: &ShardSizeMap,
    watermarks: &quorix_common::DiskWatermarks,
    include_relocations: bool,
) -> Vec<PlannedMove> {
    plan_high_watermark_moves_counted(
        state,
        fresh_disks,
        shard_sizes,
        watermarks,
        include_relocations,
    )
    .0
}

/// Same as [`plan_high_watermark_moves`], also returning how many times `Placement` was built
/// during the round (at most `1`).
#[must_use]
pub fn plan_high_watermark_moves_counted(
    state: &quorix_common::ClusterState,
    fresh_disks: &HashMap<NodeId, Vec<quorix_common::VolumeDiskSpace>>,
    shard_sizes: &ShardSizeMap,
    watermarks: &quorix_common::DiskWatermarks,
    include_relocations: bool,
) -> (Vec<PlannedMove>, usize) {
    use quorix_common::metadata::allocation_rules::AllocationSettings;
    use quorix_common::{DiskUsageLevel, MovePlanner};

    let alloc_settings = AllocationSettings::from_state(state);
    let concurrent_key = "cluster.routing.allocation.cluster_concurrent_rebalance";
    let max_concurrent = if alloc_settings.get(concurrent_key).is_none() {
        2usize
    } else {
        let raw = alloc_settings.int(concurrent_key);
        if raw < 0 { usize::MAX } else { raw as usize }
    };
    let mut in_flight = 0usize;
    let mut incoming_bytes: HashMap<NodeId, u64> = HashMap::new();
    let mut unknown_incoming: HashSet<NodeId> = HashSet::new();
    let mut moving_units: HashSet<(quorix_common::IndexUuid, u32)> = HashSet::new();
    for meta in state.indices.values() {
        for (unit, alloc) in meta.unit_allocations() {
            if alloc.is_moving() {
                in_flight += 1;
                moving_units.insert((meta.uuid, unit));
                if include_relocations {
                    for (src, dst) in alloc.moves() {
                        match shard_sizes
                            .get(src)
                            .and_then(|m| m.get(&(meta.uuid, unit)))
                            .copied()
                        {
                            Some(bytes) => {
                                let entry = incoming_bytes.entry(dst.clone()).or_insert(0);
                                *entry = entry.saturating_add(bytes);
                            }
                            None => {
                                unknown_incoming.insert(dst.clone());
                            }
                        }
                    }
                }
            }
        }
    }
    if in_flight >= max_concurrent {
        return (Vec::new(), 0);
    }

    let present_data: Vec<NodeId> = state
        .nodes
        .iter()
        .filter(|(_, n)| n.present && n.is_data())
        .map(|(id, _)| id.clone())
        .collect();
    if present_data.len() < 2 {
        return (Vec::new(), 0);
    }

    let mut sources: Vec<(quorix_common::DiskUsageLevel, u64, NodeId)> = present_data
        .iter()
        .filter_map(|id| {
            let vols = fresh_disks.get(id)?;
            let (level, worst_vol) = watermarks.classify_volumes(vols)?;
            (level >= DiskUsageLevel::High).then(|| (level, worst_vol.available_bytes, id.clone()))
        })
        .collect();
    if sources.is_empty() {
        return (Vec::new(), 0);
    }
    sources.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let mut target_ids: Vec<NodeId> = present_data
        .iter()
        .filter(|id| {
            !unknown_incoming.contains(*id)
                && fresh_disks
                    .get(*id)
                    .and_then(|vols| watermarks.classify_volumes(vols))
                    .is_some_and(|(level, _)| level == DiskUsageLevel::Normal)
        })
        .cloned()
        .collect();
    if target_ids.is_empty() {
        return (Vec::new(), 0);
    }

    let mut planner = MovePlanner::new(state);
    let mut planned = Vec::new();
    let mut remaining = max_concurrent - in_flight;
    for (_, _, src) in sources {
        if remaining == 0 {
            break;
        }
        let Some(src_sizes) = shard_sizes.get(&src) else {
            continue;
        };
        // Collect stable copies on `src` with a known size; replicas before primaries.
        let mut candidates: Vec<(bool, u64, quorix_common::IndexUuid, u32)> = Vec::new();
        for meta in state.indices.values() {
            for (unit, alloc) in meta.unit_allocations() {
                if alloc.is_converting()
                    || alloc.is_moving()
                    || moving_units.contains(&(meta.uuid, unit))
                    || !alloc.wanted.contains(&src)
                {
                    continue;
                }
                let Some(&bytes) = src_sizes.get(&(meta.uuid, unit)) else {
                    continue;
                };
                let is_primary = alloc.primary.as_ref() == Some(&src);
                candidates.push((is_primary, bytes, meta.uuid, unit));
            }
        }
        candidates.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.cmp(&b.1))
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
        });

        for (_, copy_bytes, index_uuid, shard) in candidates {
            if remaining == 0 {
                break;
            }
            // Prefer the target with the most projected headroom (tie-broken by node id).
            target_ids.sort_by(|a, b| {
                let head = |id: &NodeId| {
                    let vols = &fresh_disks[id];
                    let inc = incoming_bytes.get(id).copied().unwrap_or(0);
                    vols.iter()
                        .map(|v| v.available_bytes.saturating_sub(inc))
                        .min()
                        .unwrap_or(0)
                };
                head(b).cmp(&head(a)).then(a.cmp(b))
            });
            let Some(dst) = target_ids.iter().find(|dst| {
                if **dst == src {
                    return false;
                }
                let vols = &fresh_disks[*dst];
                let inc = incoming_bytes.get(*dst).copied().unwrap_or(0);
                let total_add = inc.saturating_add(copy_bytes);
                watermarks.fits_additional(vols, total_add, DiskUsageLevel::Low)
                    && planner.check_and_maybe_apply(index_uuid, shard, &src, dst, true)
            }) else {
                continue;
            };
            let dst = dst.clone();
            let entry = incoming_bytes.entry(dst.clone()).or_insert(0);
            *entry = entry.saturating_add(copy_bytes);
            moving_units.insert((index_uuid, shard));
            planned.push(PlannedMove {
                index_uuid,
                shard,
                from_node: src.clone(),
                to_node: dst,
            });
            remaining -= 1;
        }
    }
    (planned, planner.build_count())
}

async fn follower_checks(core: Arc<ClusterCore>) {
    let config = core.settings.follower_check;
    let mut health: HashMap<NodeId, Health> = HashMap::new();
    let mut disk_samples: HashMap<NodeId, TimedDiskSample> = HashMap::new();
    let mut shard_sizes: ShardSizeMap = HashMap::new();
    let mut last_disk_check = Instant::now();
    let mut disk_was_enabled = true;
    let mut round: u64 = 0;
    let mut ticker = tokio::time::interval(config.interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        if !core.is_leader() {
            return;
        }
        round = round.wrapping_add(1);
        let term = core.metrics().current_term;
        let state = core.state();
        let others: Vec<Arc<ClusterNode>> = state
            .nodes
            .values()
            .filter(|node| node.id != core.node_id)
            .cloned()
            .collect();
        let listed: HashSet<&NodeId> = others.iter().map(|node| &node.id).collect();
        health.retain(|id, _| listed.contains(id));
        disk_samples.retain(|id, _| listed.contains(id) || *id == core.node_id);
        shard_sizes.retain(|id, _| listed.contains(id) || *id == core.node_id);
        core.retain_open_reports(&listed);

        // On failover a new manager starts with the peer view it held as a follower (so healthy
        // indices stay green), then replaces or drops entries as its own pings are answered.
        core.scan_local_open_report();
        let ping_body = encode_ping_request(
            term,
            round,
            core.primary_open_reports(),
            quorix_http::cluster_service::MAX_PING_OPEN_REPORTS_BYTES,
        );

        // Pings run side by side; a slow node must not delay the others.
        let mut pings = JoinSet::new();
        for node in &others {
            let core = Arc::clone(&core);
            let node = Arc::clone(node);
            let body = ping_body.clone();
            pings.spawn(async move {
                let result = ping(&core, &node, body).await;
                (node, result)
            });
        }
        while let Some(joined) = pings.join_next().await {
            let Ok((node, result)) = joined else { continue };
            let entry = health.entry(node.id.clone()).or_default();
            let _ = handle_result(
                &core,
                &node,
                result,
                entry,
                &mut disk_samples,
                &mut shard_sizes,
            )
            .await;
            if !core.is_leader() {
                return;
            }
        }
        let now_ms = core.clock_now_ms();
        if let Some(local_sample) = core.cached_disk_sample() {
            disk_samples.insert(core.node_id.clone(), (local_sample, now_ms));
        } else {
            disk_samples.remove(&core.node_id);
        }
        if let Some(local_sizes) = core.cached_shard_sizes() {
            shard_sizes.insert(
                core.node_id.clone(),
                local_sizes
                    .into_iter()
                    .map(|e| ((e.index_uuid, e.shard), e.bytes))
                    .collect(),
            );
        }
        if last_disk_check.elapsed() >= core.settings.disk_check_interval {
            last_disk_check = Instant::now();
            check_disk_watermarks_with_edge(
                &core,
                &disk_samples,
                &shard_sizes,
                &mut disk_was_enabled,
            )
            .await;
        }
    }
}

/// Evaluates node disk watermarks every `disk_check_interval` (default 30 s, not limited by
/// `reroute_interval`): commits level changes to `custom["disk_usage"]`, applies/releases the
/// single `index.blocks.read_only_allow_delete` flood block, manages the transient
/// `cluster.blocks.create_index` block atomically without overruling persistent user settings,
/// and commits leader-chosen size-aware `MoveCopy` evacuations for high-watermark nodes.
pub async fn check_disk_watermarks(
    core: &Arc<ClusterCore>,
    disk_samples: &HashMap<NodeId, TimedDiskSample>,
    shard_sizes: &ShardSizeMap,
) {
    let mut was_enabled = true;
    check_disk_watermarks_with_edge(core, disk_samples, shard_sizes, &mut was_enabled).await;
}

/// Same as [`check_disk_watermarks`], tracking `was_enabled` across rounds so turning
/// `threshold_enabled` to `false` clears existing monitor-managed blocks only once (leaving any
/// manual block set afterwards untouched).
pub async fn check_disk_watermarks_with_edge(
    core: &Arc<ClusterCore>,
    disk_samples: &HashMap<NodeId, TimedDiskSample>,
    shard_sizes: &ShardSizeMap,
    was_enabled: &mut bool,
) {
    use quorix_common::metadata::allocation_rules::AllocationSettings;
    use quorix_common::{
        CLUSTER_CREATE_INDEX_BLOCK, DISK_INCLUDE_RELOCATIONS, DISK_THRESHOLD_ENABLED,
        DISK_USAGE_CUSTOM_KIND, DiskUsageLevel, DiskWatermarks, INDEX_BALANCE_PLACEMENT_VERSION,
        NodeDiskUsage, cluster_create_index_block, disk_usage_map, transient_create_index_block,
    };
    use std::collections::BTreeMap;

    let mut state = core.state();
    if state.placement_version < INDEX_BALANCE_PLACEMENT_VERSION {
        return;
    }
    let alloc_settings = AllocationSettings::from_state(&state);
    if !alloc_settings.bool(DISK_THRESHOLD_ENABLED).unwrap_or(true) {
        if *was_enabled {
            // Transition edge `true -> false`: release existing blocks once, then rest so any
            // manual block set afterwards remains untouched.
            for meta in state.indices.values() {
                let currently_blocked = meta
                    .settings
                    .extra
                    .get("index.blocks.read_only_allow_delete")
                    .is_some_and(|v| v == "true");
                if currently_blocked {
                    let mut extra = BTreeMap::new();
                    extra.insert("index.blocks.read_only_allow_delete".to_owned(), None);
                    let delta = ClusterStateDelta::UpdateSettings {
                        index_uuid: meta.uuid,
                        update: quorix_common::IndexSettingsUpdate {
                            extra,
                            ..Default::default()
                        },
                    };
                    if let Err(err) = commit_delta(core, delta).await {
                        core.logger.warn(
                            "cluster",
                            "flood_block_update_failed",
                            &[
                                ("index_uuid", &meta.uuid.to_string()),
                                ("error", &err.to_string()),
                            ],
                        );
                    }
                }
            }
            if transient_create_index_block(&state) {
                set_transient_create_index_block(core, None).await;
            }
            *was_enabled = false;
        }
        return;
    }
    *was_enabled = true;
    let watermarks = DiskWatermarks::from_settings(&alloc_settings);
    let fresh = fresh_disk_samples(
        disk_samples,
        core.clock_now_ms(),
        core.settings.disk_check_interval,
    );
    let committed = disk_usage_map(&state);
    let mut known_levels: HashMap<NodeId, DiskUsageLevel> = HashMap::new();
    let mut state_changed = false;

    for (node_id, node) in state.nodes.iter() {
        if !node.present || !node.is_data() {
            continue;
        }
        let Some(volumes) = fresh.get(node_id) else {
            continue;
        };
        let Some((level, deciding)) = watermarks.classify_volumes(volumes) else {
            continue;
        };
        known_levels.insert(node_id.clone(), level);
        if committed.get(node_id).map(|u| u.level) != Some(level) {
            let record = NodeDiskUsage {
                total_bytes: deciding.total_bytes,
                available_bytes: deciding.available_bytes,
                level,
            };
            if let Ok(value) = serde_json::to_string(&record) {
                let delta = ClusterStateDelta::PutCustom {
                    kind: DISK_USAGE_CUSTOM_KIND.to_owned(),
                    id: node_id.as_str().to_owned(),
                    value,
                };
                match commit_delta(core, delta).await {
                    Ok(_) => state_changed = true,
                    Err(err) => core.logger.warn(
                        "cluster",
                        "disk_usage_commit_failed",
                        &[("node", node.name.as_str()), ("error", &err.to_string())],
                    ),
                }
            }
        }
    }
    if state_changed {
        state = core.state();
    }

    // Flood stage (`index.blocks.read_only_allow_delete`) applies even on a single data node,
    // and auto-releases when every hosting node has a known fresh disk report below high.
    let mut index_updates: Vec<(quorix_common::IndexUuid, Option<String>)> = Vec::new();
    for meta in state.indices.values() {
        let mut hosting: HashSet<NodeId> = HashSet::new();
        for (_, alloc) in meta.unit_allocations() {
            hosting.extend(alloc.wanted.iter().cloned());
            hosting.extend(alloc.in_sync.iter().cloned());
        }
        let currently_blocked = meta
            .settings
            .extra
            .get("index.blocks.read_only_allow_delete")
            .is_some_and(|v| v == "true");
        if let Some(next_value) =
            index_flood_block_action(&hosting, &state, &known_levels, currently_blocked)
        {
            index_updates.push((meta.uuid, next_value));
        }
    }
    for (uuid, value) in index_updates {
        let mut extra = BTreeMap::new();
        extra.insert("index.blocks.read_only_allow_delete".to_owned(), value);
        let delta = ClusterStateDelta::UpdateSettings {
            index_uuid: uuid,
            update: quorix_common::IndexSettingsUpdate {
                extra,
                ..Default::default()
            },
        };
        if let Err(err) = commit_delta(core, delta).await {
            core.logger.warn(
                "cluster",
                "flood_block_update_failed",
                &[
                    ("index_uuid", &uuid.to_string()),
                    ("error", &err.to_string()),
                ],
            );
        }
    }

    // `handleClusterCreateIndexBlocks`: block index creation via transient setting when every
    // present data node is at or above high; remove only the transient key on release so a
    // persistent user setting is never overruled.
    let present_data: Vec<NodeId> = state
        .nodes
        .iter()
        .filter(|(_, n)| n.present && n.is_data())
        .map(|(id, _)| id.clone())
        .collect();
    if !present_data.is_empty() && present_data.iter().all(|id| known_levels.contains_key(id)) {
        let all_high = present_data
            .iter()
            .all(|id| known_levels[id] >= DiskUsageLevel::High);
        let (blocked, auto_release) = cluster_create_index_block(&state);
        if all_high && !blocked {
            set_transient_create_index_block(core, Some("true")).await;
        } else if !all_high && auto_release && transient_create_index_block(&state) {
            set_transient_create_index_block(core, None).await;
        }
    }

    // Plan size-aware high-watermark evacuations using the leader's ephemeral shard sizes and
    // commit only the chosen `MoveCopy` decisions.
    let include_relocations = alloc_settings
        .bool(DISK_INCLUDE_RELOCATIONS)
        .unwrap_or(true);
    let moves = plan_high_watermark_moves(
        &state,
        &fresh,
        shard_sizes,
        &watermarks,
        include_relocations,
    );
    for mv in moves {
        let delta = ClusterStateDelta::MoveCopy {
            index_uuid: mv.index_uuid,
            shard: mv.shard,
            from_node: mv.from_node.clone(),
            to_node: mv.to_node.clone(),
        };
        if let Err(err) = commit_delta(core, delta).await {
            core.logger.warn(
                "cluster",
                "disk_evacuation_move_failed",
                &[
                    ("index_uuid", &mv.index_uuid.to_string()),
                    ("from", mv.from_node.as_str()),
                    ("to", mv.to_node.as_str()),
                    ("error", &err.to_string()),
                ],
            );
        }
    }
    let _ = CLUSTER_CREATE_INDEX_BLOCK;
}

async fn set_transient_create_index_block(core: &Arc<ClusterCore>, value: Option<&str>) {
    use quorix_common::CLUSTER_CREATE_INDEX_BLOCK;

    let delta = ClusterStateDelta::SetTransientClusterSetting {
        key: CLUSTER_CREATE_INDEX_BLOCK.to_owned(),
        value: value.map(|v| serde_json::Value::String(v.to_owned()).to_string()),
    };
    if let Err(err) = commit_delta(core, delta).await {
        core.logger.warn(
            "cluster",
            "create_index_block_update_failed",
            &[("error", &err.to_string())],
        );
    }
}

async fn handle_result(
    core: &Arc<ClusterCore>,
    node: &Arc<ClusterNode>,
    result: PingResult,
    health: &mut Health,
    disk_samples: &mut HashMap<NodeId, TimedDiskSample>,
    shard_sizes: &mut ShardSizeMap,
) -> bool {
    let retry_count = core.settings.follower_check.retry_count;
    // A node that was put back to a version without the placement version of the cluster
    // would compute other allocations; it is treated like a node that does not answer.
    let needed = core.state().placement_version;
    let result = match result {
        PingResult::Alive(described, _, _, _, _) if described.placement_version < needed => {
            PingResult::Failed {
                unreachable: true,
                reason: format!("it runs a version without placement version [{needed}]"),
            }
        }
        other => other,
    };
    match result {
        PingResult::Alive(described, primary_open, applied_state_version, disk, sizes) => {
            if let Some(sample) = disk {
                disk_samples.insert(node.id.clone(), (sample, core.clock_now_ms()));
            } else {
                disk_samples.remove(&node.id);
            }
            if let Some(entries) = sizes {
                shard_sizes.insert(
                    node.id.clone(),
                    entries
                        .into_iter()
                        .map(|e| ((e.index_uuid, e.shard), e.bytes))
                        .collect(),
                );
            } else {
                shard_sizes.remove(&node.id);
            }
            if let Some(version) = applied_state_version {
                core.record_member_applied(&described.id, &described.process_id, version);
            }
            match primary_open {
                Some(report) if report.unopened.is_some() => {
                    core.merge_open_report(node.id.clone(), report);
                }
                _ => {
                    // Older binary (1.1.2 / 1.2.0) sends no report: drop any previous entry so
                    // its primaries do not remain INITIALIZING forever.
                    core.drop_open_report(&node.id);
                }
            }
            health.failures = 0;
            health.absent_since = None;
            health.release_blocked_sig = None;
            if !node.present {
                core.logger.info(
                    "cluster",
                    "node_answers_again",
                    &[("node", node.name.as_str())],
                );
                let delta = ClusterStateDelta::NodeJoined { node: *described };
                match commit_delta(core, delta).await {
                    Ok(_) => return true,
                    Err(err) => log_failure(core, "node_rejoin_failed", node, &err),
                }
            } else if described.placement_version > node.placement_version {
                // A snapshot of a 1.0.0 node drops the version of a node, and the node itself
                // sees nothing to announce; the leader learns it from the answer to its ping.
                let delta = ClusterStateDelta::NodeJoined { node: *described };
                if let Err(err) = commit_delta(core, delta).await {
                    log_failure(core, "node_version_failed", node, &err);
                }
            }
        }
        PingResult::Failed {
            unreachable,
            reason,
        } => {
            disk_samples.remove(&node.id);
            shard_sizes.remove(&node.id);
            if node.present {
                // A refused connection says the same as the last of several timeouts.
                health.failures = if unreachable {
                    retry_count
                } else {
                    health.failures.saturating_add(1)
                };
                if health.failures >= retry_count {
                    core.logger.warn(
                        "cluster",
                        "node_left",
                        &[("node", node.name.as_str()), ("reason", &reason)],
                    );
                    match commit_delta(
                        core,
                        ClusterStateDelta::NodeLeft {
                            node_id: node.id.clone(),
                        },
                    )
                    .await
                    {
                        Ok(_) => {
                            health.absent_since = Some(Instant::now());
                            return true;
                        }
                        Err(err) => log_failure(core, "node_left_failed", node, &err),
                    }
                }
            } else {
                let since = *health.absent_since.get_or_insert_with(Instant::now);
                let state = core.state();
                let blocked_same = health
                    .release_blocked_sig
                    .is_some_and(|sig| sig == release_blocker_sig(&state));
                if since.elapsed() >= core.settings.node_left_delay && !blocked_same {
                    release(core, node, health).await;
                }
            }
        }
    }
    false
}

fn log_failure(core: &ClusterCore, event: &str, node: &ClusterNode, err: &QuorixError) {
    core.logger.warn(
        "cluster",
        event,
        &[("node", node.name.as_str()), ("error", &err.to_string())],
    );
}

/// Forgets an absent node so that its copies are placed elsewhere, then removes it from the
/// Raft group when the group keeps a majority of reachable voters.
async fn release(core: &Arc<ClusterCore>, node: &Arc<ClusterNode>, health: &mut Health) {
    // Capture the signature from the state the decision rests on; reading it after the refusal
    // would miss an index deletion or copy-set change committed in between.
    let sig_before = release_blocker_sig(&core.state());
    let delta = ClusterStateDelta::NodeReleased {
        node_id: node.id.clone(),
    };
    match commit_delta(core, delta).await {
        Ok(_) => {
            core.logger
                .info("cluster", "node_released", &[("node", node.name.as_str())]);
            remove_from_raft(core, node).await;
            core.peers.forget(&node.id);
        }
        Err(err @ QuorixError::IllegalArgument { .. }) => {
            // The node holds the only in-sync copy of an index; re-check once indices or copy
            // sets change instead of blocking release permanently.
            health.release_blocked_sig = Some(sig_before);
            core.release_blocked_count.fetch_add(1, Ordering::Release);
            log_failure(core, "node_release_blocked", node, &err);
        }
        Err(err) => log_failure(core, "node_release_failed", node, &err),
    }
}

/// `true` when removing `removed` leaves a majority of the remaining voters reachable.
#[must_use]
pub fn removal_keeps_majority(
    voters: &std::collections::BTreeSet<u64>,
    removed: u64,
    reachable: &HashSet<u64>,
) -> bool {
    if !voters.contains(&removed) {
        return true;
    }
    let remaining: Vec<&u64> = voters.iter().filter(|id| **id != removed).collect();
    if remaining.is_empty() {
        return false;
    }
    let up = remaining
        .iter()
        .filter(|id| reachable.contains(*id))
        .count();
    up > remaining.len() / 2
}

async fn remove_from_raft(core: &Arc<ClusterCore>, node: &ClusterNode) {
    let _guard = core.membership_lock.lock().await;
    let voters = core.voters();
    let state = core.state();
    let mut reachable: HashSet<u64> = state
        .nodes
        .values()
        .filter(|n| n.present)
        .map(|n| n.raft_id)
        .collect();
    reachable.insert(core.raft_id);
    if !removal_keeps_majority(&voters, node.raft_id, &reachable) {
        core.logger.warn(
            "cluster",
            "raft_removal_skipped",
            &[
                ("node", node.name.as_str()),
                ("reason", "too few reachable voters would remain"),
            ],
        );
        return;
    }
    if let Err(err) = core.raft.handle_remove_request(node.raft_id).await {
        log_failure(core, "raft_removal_failed", node, &err);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn removal_needs_a_reachable_majority_of_the_remaining_voters() {
        let voters: BTreeSet<u64> = [1, 2, 3].into_iter().collect();
        let up = |ids: &[u64]| ids.iter().copied().collect::<HashSet<u64>>();
        // 3 voters, one absent: both others are up, removal is fine.
        assert!(removal_keeps_majority(&voters, 3, &up(&[1, 2])));
        // The other voter is down as well: the remaining two would not have a majority.
        assert!(!removal_keeps_majority(&voters, 3, &up(&[1])));
        // A learner (not a voter) can always go.
        assert!(removal_keeps_majority(&voters, 9, &up(&[1])));
        // The last voter never goes.
        let single: BTreeSet<u64> = [1].into_iter().collect();
        assert!(!removal_keeps_majority(&single, 1, &up(&[1])));
    }

    #[test]
    fn release_blocker_sig_changes_when_blocking_index_is_deleted() {
        use quorix_common::{
            ClusterState, IndexAllocation, IndexMapping, IndexSettings, IndexUuid,
        };
        let state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let uuid = IndexUuid::from_bytes([2; 16]);
        let node_c = NodeId::new("c").expect("node id");
        let with_idx = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                uuid,
                name: "only_c".to_owned(),
                settings: IndexSettings::new(2, 0),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create")
            .next_state;
        let sig_before = release_blocker_sig(&with_idx);
        // Updating a secondary unit's in-sync set must change the signature.
        let mut with_unit1 = with_idx.clone();
        let meta = Arc::make_mut(
            Arc::make_mut(&mut with_unit1.indices)
                .get_mut(&uuid)
                .expect("meta"),
        );
        meta.shard_allocations.push(IndexAllocation {
            in_sync: [node_c].into_iter().collect(),
            ..IndexAllocation::default()
        });
        assert_ne!(
            sig_before,
            release_blocker_sig(&with_unit1),
            "secondary unit copy-set change must invalidate release blocker signature"
        );
        let after_del = with_idx
            .apply_delta_pure(ClusterStateDelta::DeleteIndex { index_uuid: uuid })
            .expect("delete")
            .next_state;
        let sig_after = release_blocker_sig(&after_del);
        assert_ne!(
            sig_before, sig_after,
            "deleting index must clear release_blocked"
        );
    }
}
