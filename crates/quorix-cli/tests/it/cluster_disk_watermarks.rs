//! End-to-end cluster and unit tests for disk watermarks (#219) using synthetic disk probes,
//! shard-size maps, and an injected monotonic clock so results never depend on the host disk or
//! wall-clock sleeps.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::cluster::leader::{
    ShardSizeMap, TimedDiskSample, check_disk_watermarks, check_disk_watermarks_with_edge,
    fresh_disk_samples, index_flood_block_action, plan_high_watermark_moves,
    plan_high_watermark_moves_counted,
};
use quorix_cli::cluster::wire::{DiskSample, ShardSizeEntry};
use quorix_common::{
    ClusterNode, ClusterState, ClusterStateDelta, DiskUsageLevel, DiskWatermarks,
    INDEX_BALANCE_PLACEMENT_VERSION, IndexMapping, IndexSettings, IndexUuid, NodeId,
    VolumeDiskSpace,
};

use crate::cluster_support::{Cluster, wait_for};

const VOL_TOTAL: u64 = 100u64 << 30;

fn vol(device_id: u64, total: u64, used_pct: u64) -> VolumeDiskSpace {
    let avail = total.saturating_mul(100 - used_pct) / 100;
    VolumeDiskSpace {
        device_id,
        total_bytes: total,
        available_bytes: avail,
    }
}

fn sample(used_pct: u64) -> DiskSample {
    DiskSample {
        volumes: vec![vol(1, VOL_TOTAL, used_pct)],
        age_ms: 0,
    }
}

fn leader_of(cluster: &Cluster) -> &'static str {
    ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            let core = cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader")
}

fn samples_for(cluster: &Cluster, pcts: [u64; 3], now_ms: u64) -> HashMap<NodeId, TimedDiskSample> {
    let mut map = HashMap::new();
    for (name, pct) in ["a", "b", "c"].into_iter().zip(pcts) {
        let id = cluster
            .node(name)
            .cluster_core()
            .expect("core")
            .node_id
            .clone();
        map.insert(id, (sample(pct), now_ms));
    }
    map
}

fn sizes_for_index(state: &ClusterState, index_name: &str, bytes: u64) -> ShardSizeMap {
    let mut map: ShardSizeMap = HashMap::new();
    let Some(meta) = state.index_by_name(index_name) else {
        return map;
    };
    for (unit, alloc) in meta.unit_allocations() {
        for node in &alloc.wanted {
            map.entry(node.clone())
                .or_default()
                .insert((meta.uuid, unit), bytes);
        }
    }
    map
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disk_watermark_lifecycle_low_high_flood_and_auto_release() {
    let cluster = Cluster::start("disk-wm").await;
    let leader = leader_of(&cluster);
    let core = Arc::clone(cluster.node(leader).cluster_core().expect("core"));
    let now = core.clock_now_ms();

    // Baseline index with 1 replica on two nodes.
    cluster.create("a", "events", 1).await;
    cluster.wait_in_sync("events", 2).await;

    // 1. Low on `c` (86%): a new index with r=2 refuses replica on `c`.
    let sizes = sizes_for_index(&core.state(), "events", 1 << 20);
    check_disk_watermarks(&core, &samples_for(&cluster, [10, 10, 86], now), &sizes).await;
    cluster.create("a", "low_idx", 2).await;
    let id_c = cluster.node("c").cluster_core().expect("c").node_id.clone();
    let low_state = core.state();
    let low_alloc = &low_state
        .index_by_name("low_idx")
        .expect("low_idx")
        .allocation;
    assert_eq!(
        low_alloc.wanted.len(),
        2,
        "replica must not land on low node c"
    );
    assert!(!low_alloc.wanted.contains(&id_c));

    // 2. High on `a` (91%) with known shard size: copy on `a` relocates to `c` (Normal).
    let id_a = cluster.node("a").cluster_core().expect("a").node_id.clone();
    let sizes = sizes_for_index(&core.state(), "events", 1 << 20);
    check_disk_watermarks(&core, &samples_for(&cluster, [91, 10, 10], now), &sizes).await;
    let high_state = core.state();
    let events_alloc = &high_state
        .index_by_name("events")
        .expect("events")
        .allocation;
    assert!(
        events_alloc.moves.iter().any(|m| m.from == id_a) || !events_alloc.wanted.contains(&id_a),
        "high node a must evacuate copy: {events_alloc:?}"
    );
    wait_for("events leaves high node a", || async {
        let s = core.state();
        let a = &s.index_by_name("events").expect("events").allocation;
        a.moves.is_empty() && !a.in_sync.contains(&id_a)
    })
    .await;

    // 3. Flood on `b` (96%): write fails with 429 cluster_block_exception, DELETE still works.
    let sizes = sizes_for_index(&core.state(), "events", 1 << 20);
    check_disk_watermarks(&core, &samples_for(&cluster, [10, 96, 10], now), &sizes).await;
    wait_for("flood block applied to events", || async {
        core.state().index_by_name("events").is_some_and(|m| {
            m.settings
                .extra
                .get("index.blocks.read_only_allow_delete")
                .is_some_and(|v| v == "true")
        })
    })
    .await;
    let write_res = cluster
        .http("a", "POST", "/events/_doc/1", r#"{"k":"v"}"#)
        .await;
    assert_eq!(
        write_res.status, 429,
        "expected 429 on flood: {}",
        write_res.body
    );
    assert!(
        write_res.body.contains("cluster_block_exception")
            && write_res
                .body
                .contains("disk usage exceeded flood-stage watermark"),
        "unexpected flood error body: {}",
        write_res.body
    );

    // 4. Missing disk report for one hosting node keeps flood block in place.
    let mut missing = samples_for(&cluster, [10, 50, 10], now);
    missing.remove(&cluster.node("b").cluster_core().expect("b").node_id);
    check_disk_watermarks(&core, &missing, &sizes).await;
    assert!(
        core.state()
            .index_by_name("events")
            .expect("events")
            .settings
            .extra
            .get("index.blocks.read_only_allow_delete")
            .is_some_and(|v| v == "true"),
        "missing disk report must block auto-release"
    );

    // 5. All hosting nodes drop below High (80%): flood block auto-releases and writes succeed.
    check_disk_watermarks(&core, &samples_for(&cluster, [10, 80, 10], now), &sizes).await;
    wait_for("flood block cleared on events", || async {
        core.state().index_by_name("events").is_some_and(|m| {
            !m.settings
                .extra
                .contains_key("index.blocks.read_only_allow_delete")
        })
    })
    .await;
    let ok_write = cluster
        .http("a", "POST", "/events/_doc/2", r#"{"k":"v2"}"#)
        .await;
    assert!(
        ok_write.status == 200 || ok_write.status == 201,
        "write must succeed after release: {} {}",
        ok_write.status,
        ok_write.body
    );

    // DELETE works even under flood stage.
    check_disk_watermarks(&core, &samples_for(&cluster, [10, 96, 10], now), &sizes).await;
    let del_res = cluster.http("a", "DELETE", "/events", "").await;
    assert_eq!(
        del_res.status, 200,
        "DELETE must succeed under flood: {}",
        del_res.body
    );

    // 6. All nodes at High -> cluster.blocks.create_index blocks new index; freed -> auto-released.
    let empty_sizes = ShardSizeMap::new();
    check_disk_watermarks(
        &core,
        &samples_for(&cluster, [91, 91, 91], now),
        &empty_sizes,
    )
    .await;
    let blocked_create = cluster.http("a", "PUT", "/new_idx", "{}").await;
    assert_eq!(
        blocked_create.status, 403,
        "expected 403 when all nodes at high: {}",
        blocked_create.body
    );
    check_disk_watermarks(
        &core,
        &samples_for(&cluster, [50, 91, 91], now),
        &empty_sizes,
    )
    .await;
    let ok_create = cluster.http("a", "PUT", "/new_idx", "{}").await;
    assert_eq!(
        ok_create.status, 200,
        "create_index block must auto-release: {}",
        ok_create.body
    );

    // Point 1: turning threshold_enabled=false releases existing monitor blocks and rests.
    check_disk_watermarks(
        &core,
        &samples_for(&cluster, [96, 96, 96], now),
        &empty_sizes,
    )
    .await;
    assert!(
        core.state()
            .index_by_name("new_idx")
            .expect("new_idx")
            .settings
            .extra
            .get("index.blocks.read_only_allow_delete")
            .is_some_and(|v| v == "true")
    );
    assert_eq!(
        cluster
            .http("a", "PUT", "/blocked_while_on", "{}")
            .await
            .status,
        403
    );
    let disable = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"transient":{"cluster.routing.allocation.disk.threshold_enabled":false}}"#,
        )
        .await;
    assert_eq!(disable.status, 200, "{}", disable.body);
    let mut was_enabled = true;
    check_disk_watermarks_with_edge(
        &core,
        &samples_for(&cluster, [96, 96, 96], now),
        &empty_sizes,
        &mut was_enabled,
    )
    .await;
    assert!(!was_enabled);
    assert!(
        !core
            .state()
            .index_by_name("new_idx")
            .expect("new_idx")
            .settings
            .extra
            .contains_key("index.blocks.read_only_allow_delete"),
        "disabling threshold_enabled must release flood block"
    );
    let ok_after_off = cluster.http("a", "PUT", "/after_disable", "{}").await;
    assert_eq!(
        ok_after_off.status, 200,
        "disabling threshold_enabled must release transient create_index block: {}",
        ok_after_off.body
    );
    // Point 2: a manual block set AFTER threshold_enabled=false must stay on subsequent rounds.
    let manual = cluster
        .http(
            "a",
            "PUT",
            "/new_idx/_settings",
            r#"{"index.blocks.read_only_allow_delete":true}"#,
        )
        .await;
    assert_eq!(manual.status, 200, "{}", manual.body);
    check_disk_watermarks_with_edge(
        &core,
        &samples_for(&cluster, [10, 10, 10], now),
        &empty_sizes,
        &mut was_enabled,
    )
    .await;
    assert!(
        core.state()
            .index_by_name("new_idx")
            .expect("new_idx")
            .settings
            .extra
            .get("index.blocks.read_only_allow_delete")
            .is_some_and(|v| v == "true"),
        "manual block set after disabling threshold_enabled must stay"
    );

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn persistent_create_index_block_not_overruled_and_merged_watermarks_validated() {
    let cluster = Cluster::start("disk-wm-settings").await;
    let leader = leader_of(&cluster);
    let core = Arc::clone(cluster.node(leader).cluster_core().expect("core"));
    let now = core.clock_now_ms();

    // Point 2: persistent cluster.blocks.create_index=true must NEVER be overruled by transient false.
    let res = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"persistent":{"cluster.blocks.create_index":true}}"#,
        )
        .await;
    assert_eq!(res.status, 200, "{}", res.body);
    check_disk_watermarks(
        &core,
        &samples_for(&cluster, [10, 10, 10], now),
        &ShardSizeMap::new(),
    )
    .await;
    let blocked = cluster.http("a", "PUT", "/must_fail", "{}").await;
    assert_eq!(
        blocked.status, 403,
        "persistent create_index block must stay active: {}",
        blocked.body
    );

    // Point 7: merged validation across persistent + transient, including null reset to default.
    let p_low = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"persistent":{"cluster.routing.allocation.disk.watermark.low":"80%"}}"#,
        )
        .await;
    assert_eq!(p_low.status, 200, "{}", p_low.body);
    let bad_cross = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"transient":{"cluster.routing.allocation.disk.watermark.high":"70%"}}"#,
        )
        .await;
    assert_eq!(
        bad_cross.status, 400,
        "cross-scope low>high must return 400: {}",
        bad_cross.body
    );
    let bad_mix = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"transient":{"cluster.routing.allocation.disk.watermark.high":"20gb"}}"#,
        )
        .await;
    assert_eq!(
        bad_mix.status, 400,
        "cross-scope percent+bytes mix must return 400: {}",
        bad_mix.body
    );
    // Set persistent low=92%, high=93%, then reset high=null -> default 90% leaves low(92%)>high(90%).
    let set_pair = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"persistent":{"cluster.routing.allocation.disk.watermark.high":"93%","cluster.routing.allocation.disk.watermark.low":"92%"}}"#,
        )
        .await;
    assert_eq!(set_pair.status, 200, "{}", set_pair.body);
    let bad_null = cluster
        .http(
            "a",
            "PUT",
            "/_cluster/settings",
            r#"{"persistent":{"cluster.routing.allocation.disk.watermark.high":null}}"#,
        )
        .await;
    assert_eq!(
        bad_null.status, 400,
        "null falling back to invalid default must return 400: {}",
        bad_null.body
    );

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_node_flood_stage_blocks_writes_regardless_of_single_node_setting() {
    let cluster = Cluster::start_with("disk-wm-single", &["data", "cluster_manager"], false).await;
    let leader = leader_of(&cluster);
    let core = Arc::clone(cluster.node(leader).cluster_core().expect("core"));
    let now = core.clock_now_ms();
    cluster.create("a", "solo", 0).await;
    cluster.wait_in_sync("solo", 1).await;
    check_disk_watermarks(
        &core,
        &samples_for(&cluster, [96, 96, 96], now),
        &ShardSizeMap::new(),
    )
    .await;
    assert!(
        core.state()
            .index_by_name("solo")
            .expect("solo")
            .settings
            .extra
            .get("index.blocks.read_only_allow_delete")
            .is_some_and(|v| v == "true"),
        "flood block must apply even when enable_for_single_data_node=false"
    );
    check_disk_watermarks(
        &core,
        &samples_for(&cluster, [80, 80, 80], now),
        &ShardSizeMap::new(),
    )
    .await;
    assert!(
        !core
            .state()
            .index_by_name("solo")
            .expect("solo")
            .settings
            .extra
            .contains_key("index.blocks.read_only_allow_delete"),
        "flood block must clear when all hosting nodes drop below high"
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ping_uses_cached_disk_stale_sample_is_unknown_and_stats_never_copy_other_node() {
    let cluster = Cluster::start("disk-wm-stale-live").await;
    let leader = leader_of(&cluster);
    let core_a = Arc::clone(cluster.node("a").cluster_core().expect("a"));
    let core_b = Arc::clone(cluster.node("b").cluster_core().expect("b"));
    let leader_core = Arc::clone(cluster.node(leader).cluster_core().expect("leader"));

    // Point 4 & 6: ping cache read never calls probe or shard-sizes hook; advancing clock > 3 *
    // disk_check_interval makes sample stale (unknown).
    let size_calls = Arc::new(AtomicU64::new(0));
    let size_calls_hook = Arc::clone(&size_calls);
    core_a.set_shard_sizes_probe(Arc::new(move || {
        size_calls_hook.fetch_add(1, Ordering::Relaxed);
        Vec::new()
    }));
    let clock_ms = Arc::new(AtomicU64::new(1000));
    let clock_for_a = Arc::clone(&clock_ms);
    core_a.set_clock_hook(Arc::new(move || clock_for_a.load(Ordering::Relaxed)));
    core_a.refresh_disk_now().await;
    assert_eq!(size_calls.load(Ordering::Relaxed), 1);
    assert!(core_a.cached_shard_sizes().is_some());
    assert!(core_a.cached_shard_sizes().is_some());
    assert_eq!(
        size_calls.load(Ordering::Relaxed),
        1,
        "cached_shard_sizes must not call shard-size hook on ping path"
    );
    let cached = core_a.cached_disk_sample().expect("cached");
    assert_eq!(cached.age_ms, 0);
    let interval = core_a.settings.disk_check_interval;
    let mut map = HashMap::new();
    map.insert(core_a.node_id.clone(), (cached, 1000));
    assert!(
        fresh_disk_samples(&map, 1000 + interval.as_millis() as u64 * 3, interval)
            .contains_key(&core_a.node_id)
    );
    clock_ms.store(
        1000 + interval.as_millis() as u64 * 3 + 1,
        Ordering::Relaxed,
    );
    assert!(
        core_a.cached_disk_volumes().is_none(),
        "stale sample must be unknown"
    );
    assert!(
        !fresh_disk_samples(&map, clock_ms.load(Ordering::Relaxed), interval)
            .contains_key(&core_a.node_id),
        "leader must treat stale disk sample as unknown"
    );

    // Point 8: refresh node `b` with a cached volume; leave node `a` stale (unknown).
    // `_nodes/stats/fs` and `_cat/allocation` must show `b`'s live volume and leave `a` unknown
    // (never `b`'s numbers).
    core_b.refresh_disk_now().await;
    let stats_res = cluster.http("b", "GET", "/_nodes/stats/fs", "").await;
    assert_eq!(stats_res.status, 200, "{}", stats_res.body);
    let stats_json: serde_json::Value = serde_json::from_str(&stats_res.body).expect("json");
    let nodes_obj = stats_json["nodes"].as_object().expect("nodes");
    assert_eq!(
        nodes_obj[core_b.node_id.as_str()]["fs"]["total"]["total_in_bytes"].as_u64(),
        Some(VOL_TOTAL)
    );
    assert!(
        nodes_obj[core_a.node_id.as_str()]["fs"]
            .get("total")
            .is_none(),
        "stale node a must not fabricate or copy another node's fs.total: {}",
        stats_res.body
    );
    let alloc_res = cluster
        .http("b", "GET", "/_cat/allocation?format=json&bytes=b", "")
        .await;
    assert_eq!(alloc_res.status, 200, "{}", alloc_res.body);
    let rows: Vec<serde_json::Value> = serde_json::from_str(&alloc_res.body).expect("json");
    let row_a = rows.iter().find(|r| r["node"] == "a").expect("row a");
    let row_b = rows.iter().find(|r| r["node"] == "b").expect("row b");
    assert_eq!(
        row_b["disk.total"].as_str(),
        Some(&VOL_TOTAL.to_string() as &str)
    );
    assert!(
        row_a["disk.total"].is_null() || row_a["disk.total"].as_str() == Some(""),
        "unknown node a must have empty/null disk.total in _cat/allocation: {row_a}"
    );
    let _ = (
        leader_core,
        Duration::from_secs(0),
        ShardSizeEntry {
            index_uuid: IndexUuid::from_bytes([0; 16]),
            shard: 0,
            bytes: 0,
        },
    );
    cluster.shutdown().await;
}

fn synthetic_state(node_names: &[&str], shards: &[(u8, u32, usize)]) -> ClusterState {
    let mut state = ClusterState::empty(IndexUuid::from_bytes([9; 16]), "sim");
    state.placement_version = INDEX_BALANCE_PLACEMENT_VERSION;
    for (i, name) in node_names.iter().enumerate() {
        let node = ClusterNode {
            id: NodeId::new(*name).expect("id"),
            raft_id: (i as u64) + 1,
            name: (*name).to_owned(),
            control_addr: format!("127.0.0.1:{}", 9300 + i),
            data_addr: format!("127.0.0.1:{}", 9400 + i),
            http_addr: format!("127.0.0.1:{}", 9200 + i),
            roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
            version: "3.10.1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: INDEX_BALANCE_PLACEMENT_VERSION,
            process_id: format!("{name}-1"),
        };
        state = state
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
            .expect("join")
            .next_state;
    }
    for &(id_byte, replicas, _) in shards {
        let uuid = IndexUuid::from_bytes([id_byte; 16]);
        state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                uuid,
                name: format!("i{id_byte}"),
                settings: IndexSettings::new(1, replicas),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create")
            .next_state;
        // Mark initial copies in sync so the simulation starts from a healthy cluster.
        let (wanted, term, rec_ids): (Vec<NodeId>, u64, _) = {
            let alloc = &state.indices[&uuid].allocation;
            (
                alloc.wanted.clone(),
                alloc.primary_term,
                alloc.recovery_ids.clone(),
            )
        };
        for node_id in wanted {
            state = state
                .apply_delta_pure(ClusterStateDelta::CopyStarted {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: node_id.clone(),
                    primary_term: term,
                    recovery_id: rec_ids.get(&node_id).copied(),
                })
                .expect("initial copy started")
                .next_state;
        }
    }
    state
}

fn complete_move(
    mut state: ClusterState,
    index_uuid: IndexUuid,
    shard: u32,
    source: NodeId,
    target: NodeId,
) -> ClusterState {
    let alloc = state.indices[&index_uuid]
        .unit_allocation(shard)
        .expect("alloc");
    let term = alloc.primary_term;
    let recovery_id = alloc.recovery_ids.get(&target).copied();
    if !alloc.in_sync.contains(&target) {
        state = state
            .apply_delta_pure(ClusterStateDelta::CopyStarted {
                index_uuid,
                shard,
                node_id: target.clone(),
                primary_term: term,
                recovery_id,
            })
            .expect("copy started")
            .next_state;
    }
    state
        .apply_delta_pure(ClusterStateDelta::MoveFinished {
            index_uuid,
            shard,
            primary_term: term,
            source,
            target,
        })
        .expect("move finished")
        .next_state
}

#[test]
fn random_volumes_and_sizes_evacuation_terminates_without_ping_pong() {
    let wm = DiskWatermarks::parse("85%", "90%", "95%").expect("wm");
    // Deterministic LCG so the property test is reproducible with zero external crates.
    let mut seed: u64 = 0x05EE_DCAF_E219;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    for trial in 0..40 {
        let n_nodes = 2 + (next_u64() as usize % 5); // 2..=6 nodes
        let names: Vec<String> = (0..n_nodes).map(|i| format!("n{i}")).collect();
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let n_indices = 1 + (next_u64() as usize % 6);
        let shard_specs: Vec<(u8, u32, usize)> = (0..n_indices)
            .map(|i| {
                (
                    (i + 1) as u8,
                    (next_u64() as usize % n_nodes.min(2)) as u32,
                    i,
                )
            })
            .collect();
        let mut state = synthetic_state(&name_refs, &shard_specs);

        // Assign each node 1..=2 volumes (100 GiB each) with random free bytes.
        let total = 100u64 << 30;
        let mut disks: HashMap<NodeId, Vec<VolumeDiskSpace>> = HashMap::new();
        for name in &names {
            let id = NodeId::new(name.as_str()).expect("id");
            let used_pct = 5 + (next_u64() % 93); // 5%..=97%
            let mut vols = vec![vol(1, total, used_pct)];
            if next_u64() % 3 == 0 {
                let used_pct2 = 10 + (next_u64() % 85);
                vols.push(vol(2, total, used_pct2));
            }
            disks.insert(id, vols);
        }

        // Assign random shard sizes; leave ~20% unknown to assert they never move for watermarks.
        let mut copy_bytes: HashMap<(IndexUuid, u32), Option<u64>> = HashMap::new();
        for &(id_byte, _, _) in &shard_specs {
            let uuid = IndexUuid::from_bytes([id_byte; 16]);
            let size = if next_u64() % 5 == 0 {
                None
            } else {
                Some((1 + (next_u64() % 40)) << 30) // 1..=40 GiB (can exceed target headroom!)
            };
            copy_bytes.insert((uuid, 0), size);
        }

        let build_sizes = |st: &ClusterState| -> ShardSizeMap {
            let mut map: ShardSizeMap = HashMap::new();
            for meta in st.indices.values() {
                let Some(Some(b)) = copy_bytes.get(&(meta.uuid, 0)).copied() else {
                    continue;
                };
                for (unit, alloc) in meta.unit_allocations() {
                    for node in &alloc.wanted {
                        map.entry(node.clone())
                            .or_default()
                            .insert((meta.uuid, unit), b);
                    }
                }
            }
            map
        };

        let mut steps = 0usize;
        let max_steps = 64usize;
        loop {
            let sizes = build_sizes(&state);
            let moves = plan_high_watermark_moves(&state, &disks, &sizes, &wm, true);
            if moves.is_empty() {
                break;
            }
            steps += 1;
            assert!(
                steps <= max_steps,
                "trial {trial}: high-watermark moves did not terminate (ping-pong)"
            );
            for mv in moves {
                let sz = copy_bytes
                    .get(&(mv.index_uuid, mv.shard))
                    .copied()
                    .flatten()
                    .expect("unknown-size copy must never be moved for watermarks");
                let dst_vols = &disks[&mv.to_node];
                assert!(
                    wm.fits_additional(dst_vols, sz, DiskUsageLevel::Low),
                    "trial {trial}: planned move violates target < Low check"
                );
                // Apply move and complete it immediately, updating volume free bytes.
                let next_state = state
                    .apply_delta_pure(ClusterStateDelta::MoveCopy {
                        index_uuid: mv.index_uuid,
                        shard: mv.shard,
                        from_node: mv.from_node.clone(),
                        to_node: mv.to_node.clone(),
                    })
                    .expect("move copy legal")
                    .next_state;
                state = complete_move(
                    next_state,
                    mv.index_uuid,
                    mv.shard,
                    mv.from_node.clone(),
                    mv.to_node.clone(),
                );
                for v in disks.get_mut(&mv.from_node).expect("src") {
                    v.available_bytes = v.available_bytes.saturating_add(sz).min(v.total_bytes);
                }
                for v in disks.get_mut(&mv.to_node).expect("dst") {
                    v.available_bytes = v.available_bytes.saturating_sub(sz);
                }
            }
        }
    }
}

#[test]
fn include_relocations_and_unknown_sizes_prevent_target_overfill() {
    let wm = DiskWatermarks::parse("85%", "90%", "95%").expect("wm");
    let mut state = synthetic_state(&["a", "b", "c"], &[(1, 0, 0), (2, 0, 1)]);
    // Keep the balance rebalancer quiet while moving both settled copies onto `a` (and verify
    // high-watermark evacuations still run when rebalance.enable is "none").
    state = state
        .apply_delta_pure(ClusterStateDelta::SetTransientClusterSetting {
            key: "cluster.routing.rebalance.enable".to_owned(),
            value: Some("\"none\"".to_owned()),
        })
        .expect("disable rebalance")
        .next_state;
    let a = NodeId::new("a").expect("a");
    let b = NodeId::new("b").expect("b");
    let c = NodeId::new("c").expect("c");
    let idx1 = IndexUuid::from_bytes([1; 16]);
    let idx2 = IndexUuid::from_bytes([2; 16]);

    // Put both indices on `a` by moving whichever landed elsewhere onto `a` first.
    for uuid in [idx1, idx2] {
        let cur = state.indices[&uuid].allocation.primary.clone().expect("p");
        if cur != a {
            state = state
                .apply_delta_pure(ClusterStateDelta::MoveCopy {
                    index_uuid: uuid,
                    shard: 0,
                    from_node: cur.clone(),
                    to_node: a.clone(),
                })
                .expect("move")
                .next_state;
            state = complete_move(state, uuid, 0, cur, a.clone());
        }
    }
    let total = 100u64 << 30;
    // `a` is High (92%), `b` is Normal (75% -> 10 GiB headroom to 85% Low), `c` is High (92%).
    let mut disks = HashMap::new();
    disks.insert(a.clone(), vec![vol(1, total, 92)]);
    disks.insert(b.clone(), vec![vol(1, total, 75)]);
    disks.insert(c.clone(), vec![vol(1, total, 92)]);

    // Unknown sizes -> zero moves.
    let no_sizes = ShardSizeMap::new();
    assert!(plan_high_watermark_moves(&state, &disks, &no_sizes, &wm, true).is_empty());

    // Two 6 GiB copies: first fits on `b` (75%+6%=81% < 85%), second would push `b` to 87% (>= 85%).
    let mut sizes = ShardSizeMap::new();
    let mut a_sizes = HashMap::new();
    a_sizes.insert((idx1, 0), 6u64 << 30);
    a_sizes.insert((idx2, 0), 6u64 << 30);
    sizes.insert(a.clone(), a_sizes);
    let moves = plan_high_watermark_moves(&state, &disks, &sizes, &wm, true);
    assert_eq!(
        moves.len(),
        1,
        "only one 6 GiB copy fits in 10 GiB headroom"
    );
    assert_eq!(moves[0].to_node, b);

    // Move idx1 in flight to `b`; with include_relocations=true, idx2 must NOT be moved to `b`.
    let in_flight = state
        .apply_delta_pure(ClusterStateDelta::MoveCopy {
            index_uuid: moves[0].index_uuid,
            shard: 0,
            from_node: a.clone(),
            to_node: b.clone(),
        })
        .expect("start move")
        .next_state;
    assert!(
        plan_high_watermark_moves(&in_flight, &disks, &sizes, &wm, true).is_empty(),
        "incoming relocation must consume target headroom"
    );
    // If the incoming relocation's size is unknown, target `b` is conservatively blocked.
    let mut only_idx2 = ShardSizeMap::new();
    let other = if moves[0].index_uuid == idx1 {
        idx2
    } else {
        idx1
    };
    only_idx2
        .entry(a)
        .or_default()
        .insert((other, 0), 1u64 << 30);
    assert!(
        plan_high_watermark_moves(&in_flight, &disks, &only_idx2, &wm, true).is_empty(),
        "unknown-size incoming relocation must block adding moves to target"
    );
}

#[test]
fn unknown_nodes_and_departed_node_flood_block_rules() {
    let wm = DiskWatermarks::parse("85%", "90%", "95%").expect("wm");
    let mut state = synthetic_state(&["a", "b", "c"], &[(1, 0, 0)]);
    let a = NodeId::new("a").expect("a");
    let b = NodeId::new("b").expect("b");
    let c = NodeId::new("c").expect("c");
    let idx = IndexUuid::from_bytes([1; 16]);
    let cur = state.indices[&idx].allocation.primary.clone().expect("p");
    if cur != a {
        state = state
            .apply_delta_pure(ClusterStateDelta::SetTransientClusterSetting {
                key: "cluster.routing.rebalance.enable".to_owned(),
                value: Some("\"none\"".to_owned()),
            })
            .expect("disable rebalance")
            .next_state;
        state = state
            .apply_delta_pure(ClusterStateDelta::MoveCopy {
                index_uuid: idx,
                shard: 0,
                from_node: cur.clone(),
                to_node: a.clone(),
            })
            .expect("move")
            .next_state;
        state = complete_move(state, idx, 0, cur, a.clone());
    }
    let total = 100u64 << 30;
    let mut sizes = ShardSizeMap::new();
    sizes
        .entry(a.clone())
        .or_default()
        .insert((idx, 0), 1u64 << 30);

    // Never reported (`b`, `c` missing from `fresh_disks`): not an evacuation target.
    let mut only_a_high = HashMap::new();
    only_a_high.insert(a.clone(), vec![vol(1, total, 92)]);
    assert!(
        plan_high_watermark_moves(&state, &only_a_high, &sizes, &wm, true).is_empty(),
        "never-reported node must not be an evacuation target"
    );
    // Reported then failing (stale sample dropped from `fresh_disk_samples`): not a target, and
    // blocks flood-stage release while present.
    let mut known_levels = HashMap::new();
    known_levels.insert(a.clone(), DiskUsageLevel::Normal);
    let hosting: HashSet<NodeId> = [a.clone(), b.clone()].into_iter().collect();
    assert_eq!(
        index_flood_block_action(&hosting, &state, &known_levels, true),
        None,
        "unknown present node b must keep flood block in place"
    );
    // Once `b` leaves the cluster (`!node.present`), the flood block clears when `a` is below high.
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeLeft { node_id: b })
        .expect("node left")
        .next_state;
    assert_eq!(
        index_flood_block_action(&hosting, &state, &known_levels, true),
        Some(None),
        "departed node must not pin an index in flood-stage block forever"
    );
    let _ = c;
}

#[test]
fn ten_thousand_shards_builds_placement_once_per_round() {
    let wm = DiskWatermarks::parse("85%", "90%", "95%").expect("wm");
    let mut state = synthetic_state(&["a", "b", "c"], &[(199, 0, 0)]);
    let template = (*state.indices[&IndexUuid::from_bytes([199; 16])]).clone();
    let a = NodeId::new("a").expect("a");
    let b = NodeId::new("b").expect("b");
    let c = NodeId::new("c").expect("c");
    // Build 10,000 shard units (10 split indices x 1,000 shards each) directly into `state.indices`.
    let mut indices = (*state.indices).clone();
    indices.remove(&template.uuid);
    let mut a_sizes = HashMap::new();
    let mk_alloc = |owner: &NodeId| quorix_common::IndexAllocation {
        primary_term: 1,
        primary: Some(owner.clone()),
        in_sync: vec![owner.clone()],
        recovering: Vec::new(),
        wanted: vec![owner.clone()],
        moves: Vec::new(),
        recovery_ids: Default::default(),
        copied_from: Default::default(),
        converting: Vec::new(),
        history_id: 0,
        empty_primary: false,
        history_floor: None,
        history_floor_holder: None,
    };
    for idx_i in 0u8..10 {
        let uuid = IndexUuid::from_bytes([200 + idx_i; 16]);
        let mut meta = template.clone();
        meta.uuid = uuid;
        meta.name = format!("big-{idx_i}");
        meta.settings.number_of_shards = 1000;
        meta.settings.number_of_replicas = 0;
        meta.allocation = mk_alloc(&a);
        meta.shard_allocations = (1u32..1000)
            .map(|u| {
                let owner = match u % 3 {
                    0 => &a,
                    1 => &b,
                    _ => &c,
                };
                mk_alloc(owner)
            })
            .collect();
        for u in (0u32..1000).filter(|u| *u % 3 == 0) {
            a_sizes.insert((uuid, u), 1u64 << 20);
        }
        indices.insert(uuid, Arc::new(meta));
    }
    state.indices = Arc::new(indices);
    let mut sizes = ShardSizeMap::new();
    sizes.insert(a.clone(), a_sizes);
    let total = 100u64 << 30;
    let mut disks = HashMap::new();
    disks.insert(a, vec![vol(1, total, 92)]);
    disks.insert(b, vec![vol(1, total, 20)]);
    disks.insert(c, vec![vol(1, total, 20)]);

    let (moves, builds) = plan_high_watermark_moves_counted(&state, &disks, &sizes, &wm, true);
    assert_eq!(builds, 1, "Placement must be built exactly once per round");
    assert_eq!(moves.len(), 2, "default cluster_concurrent_rebalance is 2");
}
