//! Integration tests:
//! - `BalancedShardAllocator` (anti-affinity, rack/zone awareness, include/exclude/require filters,
//!   balanced placement, `reroute` with `dry_run`, and `explain_allocation`).
//! - `WatermarkMonitor` (`86%` Low, `91%` High + lease/PIT/Scroll eviction, `96%` Flood Stage,
//!   and drop back to `88%` auto-releasing flood-stage block).
//! - `DanglingIndicesManager` (list, import, delete, `accept_data_loss` validation, `404` unknown).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_cluster::{
    AllocationFilter, BalancedShardAllocator, DanglingIndexInfo, DanglingIndicesManager,
    DeciderDecision, DiskWatermarkConfig, DistributedPitManager, DistributedScrollManager,
    IndexShardHosting, NodeAllocationInfo, PitPinBackend, RerouteCommand, RerouteRequest,
    SegmentPinningLeaseManager, ShardAllocationState, ShardPinHandle, ShardPlacement,
    WatermarkAction, WatermarkLevel, WatermarkMonitor,
};
use quorix_common::{BoxFuture, NodeId, QuorixClock, QuorixResult, SecurityContext, ShardId};

struct ManualClock(AtomicU64);

impl ManualClock {
    fn new(now_ms: u64) -> Self {
        Self(AtomicU64::new(now_ms))
    }

    fn advance(&self, delta_ms: u64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl QuorixClock for ManualClock {
    fn now_unix_ms(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }

    fn now_unix_nanos(&self) -> u128 {
        u128::from(self.now_unix_ms()) * 1_000_000
    }

    fn monotonic_nanos(&self) -> u64 {
        self.now_unix_ms() * 1_000_000
    }
}

fn nid(id: &str) -> NodeId {
    NodeId::new(id).expect("valid node id")
}

struct NoopPinBackend;

impl PitPinBackend for NoopPinBackend {
    fn pin_shard<'a>(
        &'a self,
        _pit_id: &'a str,
        node_id: &'a NodeId,
        index: &'a str,
        shard_id: ShardId,
        _security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardPinHandle>> {
        Box::pin(async move {
            Ok(ShardPinHandle {
                node_id: node_id.clone(),
                index: index.to_owned(),
                shard_id,
                reader_generation: 1,
            })
        })
    }

    fn release_pin<'a>(
        &'a self,
        _pit_id: &'a str,
        _handle: &'a ShardPinHandle,
        _security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

fn node(id: &str, zone: &str, disk_usage_ratio: f64, is_data_node: bool) -> NodeAllocationInfo {
    let mut attributes = BTreeMap::new();
    attributes.insert("zone".to_owned(), zone.to_owned());
    let total = 1000u64;
    let free = ((1.0 - disk_usage_ratio) * total as f64).round() as u64;
    NodeAllocationInfo {
        node_id: nid(id),
        name: id.to_owned(),
        attributes,
        disk_usage_ratio,
        total_disk_bytes: total,
        free_disk_bytes: free,
        is_data_node,
    }
}

#[test]
fn allocator_enforces_anti_affinity_awareness_filters_balance_and_explain() {
    let allocator = BalancedShardAllocator::default();
    let nodes = vec![
        node("n1", "az-1", 0.30, true),
        node("n2", "az-1", 0.25, true),
        node("n3", "az-2", 0.40, true),
        node("n4", "az-3", 0.87, true), // Above 85% Low watermark.
        node("master", "az-1", 0.10, false),
    ];
    let placements = vec![ShardPlacement {
        index: "logs".to_owned(),
        shard_id: 0,
        primary: true,
        node_id: nid("n1"),
        state: ShardAllocationState::Started,
    }];

    // With zone awareness, replica of shard 0 avoids n1 (same shard) AND n2 (same zone az-1)
    // AND n4 (disk >= 85%) AND master (not data node) -> must pick n3 (az-2).
    let filter = AllocationFilter {
        awareness_attributes: vec!["zone".to_owned()],
        ..AllocationFilter::default()
    };
    let target = allocator.select_target_node("logs", 0, false, &nodes, &placements, &filter);
    assert_eq!(target, Some(nid("n3")));

    // Include/exclude filter by _name and custom attribute.
    let mut filter_inc = AllocationFilter::default();
    filter_inc
        .include
        .insert("_name".to_owned(), vec!["n2".to_owned(), "n3".to_owned()]);
    filter_inc
        .exclude
        .insert("zone".to_owned(), vec!["az-2".to_owned()]);
    let filtered_target =
        allocator.select_target_node("logs", 0, false, &nodes, &placements, &filter_inc);
    assert_eq!(filtered_target, Some(nid("n2")));

    // Explain allocation includes OpenSearch-compatible deciders for every node.
    let explanation = allocator.explain_allocation("logs", 0, false, &nodes, &placements, &filter);
    assert_eq!(explanation.index, "logs");
    assert_eq!(explanation.shard, 0);
    assert!(!explanation.primary);
    assert_eq!(explanation.current_state, "unassigned");
    assert_eq!(explanation.can_allocate, "yes");
    assert_eq!(explanation.node_allocation_decisions.len(), nodes.len());

    let n1_dec = explanation
        .node_allocation_decisions
        .iter()
        .find(|d| d.node_name == "n1")
        .unwrap();
    assert_eq!(n1_dec.node_decision, DeciderDecision::No);
    assert!(
        n1_dec
            .deciders
            .iter()
            .any(|d| d.decider == "same_shard" && d.decision == DeciderDecision::No)
    );

    let n4_dec = explanation
        .node_allocation_decisions
        .iter()
        .find(|d| d.node_name == "n4")
        .unwrap();
    assert_eq!(n4_dec.node_decision, DeciderDecision::No);
    assert!(
        n4_dec
            .deciders
            .iter()
            .any(|d| d.decider == "disk_threshold" && d.decision == DeciderDecision::No)
    );

    let n3_dec = explanation
        .node_allocation_decisions
        .iter()
        .find(|d| d.node_name == "n3")
        .unwrap();
    assert_eq!(n3_dec.node_decision, DeciderDecision::Yes);

    // Reroute move (dry_run=true) validates and returns simulated layout.
    let reroute = allocator
        .reroute(
            &RerouteRequest {
                commands: vec![RerouteCommand::Move {
                    index: "logs".to_owned(),
                    shard: 0,
                    from_node: "n1".to_owned(),
                    to_node: "n3".to_owned(),
                }],
                dry_run: true,
                retry_failed: false,
                explain: true,
            },
            &nodes,
            &placements,
            &AllocationFilter::default(),
        )
        .expect("reroute move succeeds");
    assert!(reroute.acknowledged);
    assert!(reroute.dry_run);
    assert_eq!(reroute.placements[0].node_id, nid("n3"));
    assert_eq!(reroute.explanations.len(), 1);
}

#[test]
fn allocator_balances_by_weight_formula() {
    let allocator = BalancedShardAllocator::default();
    let w_low = allocator.compute_balance_weight(1, 2.0, 0, 1.0);
    let w_high = allocator.compute_balance_weight(4, 2.0, 3, 1.0);
    assert!(w_low < w_high);
}

#[tokio::test]
async fn watermark_monitor_low_high_flood_and_auto_release() {
    let monitor = WatermarkMonitor::default();

    // 1. 86% (Low) -> DisableNewAllocations only.
    let plan_low = monitor.evaluate_cluster_watermarks(
        &[node("n1", "az-1", 0.86, true)],
        &[IndexShardHosting {
            index_name: "idx".to_owned(),
            node_ids: vec![nid("n1")],
            flood_stage_blocked: false,
        }],
    );
    assert_eq!(plan_low.node_levels[&nid("n1")], WatermarkLevel::Low);
    assert!(plan_low.actions.iter().any(|a| matches!(
        a,
        WatermarkAction::DisableNewAllocations { node_id, .. } if node_id == &nid("n1")
    )));
    assert!(!plan_low.actions.iter().any(|a| matches!(
        a,
        WatermarkAction::RelocateShardsFromNode { .. }
            | WatermarkAction::SetReadOnlyAllowDelete { .. }
    )));

    // 2. 91% (High) -> Relocate + Evict stalled pinning leases + Evict stalled PIT/Scroll.
    let plan_high = monitor.evaluate_cluster_watermarks(
        &[node("n1", "az-1", 0.91, true)],
        &[IndexShardHosting {
            index_name: "idx".to_owned(),
            node_ids: vec![nid("n1")],
            flood_stage_blocked: false,
        }],
    );
    assert_eq!(plan_high.node_levels[&nid("n1")], WatermarkLevel::High);
    assert!(
        plan_high
            .actions
            .iter()
            .any(|a| matches!(a, WatermarkAction::RelocateShardsFromNode { .. }))
    );
    assert!(
        plan_high
            .actions
            .iter()
            .any(|a| matches!(a, WatermarkAction::EvictStalledPinningLeases { .. }))
    );
    assert!(
        plan_high
            .actions
            .iter()
            .any(|a| matches!(a, WatermarkAction::EvictStalledPitScroll { .. }))
    );

    // Verify real eviction integration with lease manager, PIT manager, and Scroll manager.
    let clock = Arc::new(ManualClock::new(1_000));
    let sec = SecurityContext::unrestricted();
    let leases = SegmentPinningLeaseManager::new(100, DiskWatermarkConfig::default());
    let _lease_id = leases.acquire_lease(nid("replica-1"), 1, vec!["seg1.qseg".to_owned()], 1_000);
    let pit = DistributedPitManager::new(
        nid("n1"),
        Arc::clone(&clock) as Arc<dyn QuorixClock>,
        Arc::new(NoopPinBackend),
    );
    let _pit_rec = pit
        .create_pit(&[(nid("n1"), "idx".to_owned(), ShardId::new(0))], 100, &sec)
        .await
        .expect("create pit");
    let scroll =
        DistributedScrollManager::new(nid("n1"), Arc::clone(&clock) as Arc<dyn QuorixClock>);
    let _scroll_ctx = scroll
        .create_scroll("idx", None, &[(nid("n1"), ShardId::new(0))], 100, &sec)
        .expect("create scroll");

    clock.advance(500);
    let report = monitor
        .apply_high_watermark_evictions(0.91, 1_500, &leases, Some(&pit), Some(&scroll), &sec)
        .await
        .expect("eviction succeeds");
    assert_eq!(report.evicted_leases, 1);
    assert_eq!(report.reaped_pits, 1);
    assert_eq!(report.reaped_scrolls, 1);

    // 3. 96% (Flood Stage) -> SetReadOnlyAllowDelete.
    let plan_flood = monitor.evaluate_cluster_watermarks(
        &[node("n1", "az-1", 0.96, true)],
        &[IndexShardHosting {
            index_name: "idx".to_owned(),
            node_ids: vec![nid("n1")],
            flood_stage_blocked: false,
        }],
    );
    assert_eq!(
        plan_flood.node_levels[&nid("n1")],
        WatermarkLevel::FloodStage
    );
    assert!(plan_flood.actions.iter().any(|a| matches!(
        a,
        WatermarkAction::SetReadOnlyAllowDelete { index_name, .. } if index_name == "idx"
    )));

    // 4. Drop back to 88% (< 90%) -> ClearReadOnlyAllowDelete auto-releases block.
    let plan_release = monitor.evaluate_cluster_watermarks(
        &[node("n1", "az-1", 0.88, true)],
        &[IndexShardHosting {
            index_name: "idx".to_owned(),
            node_ids: vec![nid("n1")],
            flood_stage_blocked: true,
        }],
    );
    assert!(plan_release.actions.iter().any(|a| matches!(
        a,
        WatermarkAction::ClearReadOnlyAllowDelete { index_name } if index_name == "idx"
    )));
}

#[test]
fn dangling_indices_registry_list_import_delete_and_validation() {
    let mgr = DanglingIndicesManager::new();
    mgr.register_dangling(DanglingIndexInfo {
        index_name: "orphaned-logs".to_owned(),
        index_uuid: "uuid-1".to_owned(),
        creation_date_millis: 1_700_000_000_000,
        node_ids: vec!["n1".to_owned()],
    });
    mgr.register_dangling(DanglingIndexInfo {
        index_name: "orphaned-metrics".to_owned(),
        index_uuid: "uuid-2".to_owned(),
        creation_date_millis: 1_700_000_000_100,
        node_ids: vec!["n2".to_owned()],
    });

    assert_eq!(mgr.list_dangling().len(), 2);

    // accept_data_loss=false -> 400 illegal_argument_exception.
    let err_import = mgr.import_dangling("uuid-1", false).unwrap_err();
    assert_eq!(err_import.status_code(), 400);
    let err_delete = mgr.delete_dangling("uuid-2", false).unwrap_err();
    assert_eq!(err_delete.status_code(), 400);

    // Unknown UUID -> 404.
    let err_missing = mgr.import_dangling("missing", true).unwrap_err();
    assert_eq!(err_missing.status_code(), 404);

    // Import with accept_data_loss=true succeeds and removes from dangling list.
    let imported = mgr.import_dangling("uuid-1", true).expect("import ok");
    assert_eq!(imported.index_name, "orphaned-logs");
    assert!(!mgr.is_dangling("uuid-1"));

    // Delete with accept_data_loss=true succeeds and removes from dangling list.
    let deleted = mgr.delete_dangling("uuid-2", true).expect("delete ok");
    assert_eq!(deleted.index_name, "orphaned-metrics");
    assert!(mgr.list_dangling().is_empty());
}
