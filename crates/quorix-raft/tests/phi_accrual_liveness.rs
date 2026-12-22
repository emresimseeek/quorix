//! Integration and unit tests for Hayashibara Phi-Accrual node liveness detection.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use openraft::Config;
use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::IndexUuid;
use quorix_raft::{
    ClusterLivenessTracker, DEFAULT_DELAYED_TIMEOUT_MS, LivenessConfig, LocalClusterRouter,
    MonotonicLivenessTracker, NodeFailureAction, NodeLivenessState, NodeRoleSet,
    OpenRaftMetadataStore, PhiAccrualConfig, PhiAccrualDetector, QuorixRaftNode,
    neg_log10_normal_upper_tail,
};
use quorix_storage::SimStorageIo;

fn test_raft_config(cluster_name: &str) -> Arc<Config> {
    Arc::new(
        Config {
            cluster_name: cluster_name.to_owned(),
            heartbeat_interval: 50,
            // No test here waits for an election, so a busy machine must not start one: the node that
            // initializes the cluster is elected at once and stays the leader.
            election_timeout_min: 30_000,
            election_timeout_max: 60_000,
            ..Default::default()
        }
        .validate()
        .expect("valid raft config"),
    )
}

fn uuid_from_u64(v: u64) -> IndexUuid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&v.to_le_bytes());
    IndexUuid::from_bytes(bytes)
}

type ClusterNode = (
    Arc<OpenRaftMetadataStore<SimStorageIo>>,
    Arc<SimStorageIo>,
    PathBuf,
);

async fn boot_three_node_cluster(
    cluster_uuid: IndexUuid,
    cluster_name: &str,
) -> (LocalClusterRouter<SimStorageIo>, Vec<ClusterNode>, usize) {
    let router = LocalClusterRouter::new();
    let config = test_raft_config(cluster_name);
    let mut nodes = Vec::new();
    let mut membership = BTreeMap::new();

    for id in 1u64..=3 {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from(format!("/raft-liveness-node-{id}"));
        storage.create_dir_all(&dir).expect("create_dir_all");

        let store = Arc::new(
            OpenRaftMetadataStore::open(
                Arc::clone(&storage),
                dir.clone(),
                id,
                cluster_uuid,
                cluster_name,
                Arc::clone(&config),
                router.factory(),
            )
            .await
            .expect("open OpenRaftMetadataStore"),
        );
        router
            .register(id, store.raft().clone(), store.leader_contact_handle())
            .await;
        membership.insert(
            id,
            QuorixRaftNode::new(
                id,
                format!("127.0.0.1:{}", 9600 + id),
                format!("127.0.0.1:{}", 9700 + id),
            ),
        );
        nodes.push((store, storage, dir));
    }

    nodes[0]
        .0
        .raft()
        .initialize(membership)
        .await
        .expect("initialize 3-node cluster");

    let leader_idx = wait_for_leader(&nodes, Duration::from_secs(5)).await;
    (router, nodes, leader_idx)
}

async fn wait_for_leader(nodes: &[ClusterNode], timeout: Duration) -> usize {
    let deadline = Instant::now() + timeout;
    loop {
        for (idx, (store, _, _)) in nodes.iter().enumerate() {
            let m = store.raft().metrics().borrow_watched().clone();
            if m.state == openraft::ServerState::Leader
                && m.current_leader == Some(store.node_id())
                && m.last_applied.is_some()
            {
                return idx;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for leader election"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[test]
fn crashed_data_node_triggers_primary_failover_and_delayed_reallocation() {
    let cfg = LivenessConfig {
        phi: PhiAccrualConfig {
            phi_threshold: 8.0,
            heartbeat_interval_ms: 1_000,
            max_sample_size: 200,
            min_std_dev_ms: 100,
            acceptable_heartbeat_pause_ms: 0,
        },
        suspect_phi_factor: 0.5,
        delayed_timeout_ms: DEFAULT_DELAYED_TIMEOUT_MS,
    };
    let mut tracker = ClusterLivenessTracker::new(cfg);
    tracker.register_node(10, NodeRoleSet::data_only(), 0);

    // Feed steady 1000ms heartbeats.
    for tick in 1u64..=30 {
        let now_ms = tick * 1_000;
        let actions = tracker.record_heartbeat(10, now_ms);
        assert!(actions.is_empty());
        assert!(tracker.evaluate_at(now_ms).is_empty());
        assert_eq!(tracker.node_state(10), Some(NodeLivenessState::Healthy));
    }

    // Halt heartbeats after t = 30_000ms.
    let phi_before_crash = tracker.node_phi(10, 31_000).expect("phi");
    assert!(
        phi_before_crash < 8.0,
        "expected phi < 8.0 at nominal interval, got {phi_before_crash}"
    );

    let detected_at = 32_500;
    let phi_after_crash = tracker.node_phi(10, detected_at).expect("phi");
    assert!(
        phi_after_crash >= 8.0,
        "expected phi >= 8.0 after 2.5s silence, got {phi_after_crash}"
    );

    let actions = tracker.evaluate_at(detected_at);
    assert_eq!(
        actions,
        vec![
            NodeFailureAction::TriggerPrimaryFailover { failed_node_id: 10 },
            NodeFailureAction::ScheduleDelayedReplicaReallocation {
                failed_node_id: 10,
                delayed_timeout_ms: DEFAULT_DELAYED_TIMEOUT_MS,
            },
        ]
    );
    assert_eq!(
        tracker.node_state(10),
        Some(NodeLivenessState::Unreachable {
            detected_at_ms: detected_at,
            delayed_allocation_deadline_ms: Some(detected_at + DEFAULT_DELAYED_TIMEOUT_MS),
        })
    );

    // Re-evaluating before deadline emits no duplicate actions.
    assert!(
        tracker
            .evaluate_at(detected_at + DEFAULT_DELAYED_TIMEOUT_MS - 1)
            .is_empty()
    );

    // Reaching deadline executes delayed replica reallocation once.
    let exec_actions = tracker.evaluate_at(detected_at + DEFAULT_DELAYED_TIMEOUT_MS);
    assert_eq!(
        exec_actions,
        vec![NodeFailureAction::ExecuteDelayedReplicaReallocation { failed_node_id: 10 }]
    );
    assert!(
        tracker
            .evaluate_at(detected_at + DEFAULT_DELAYED_TIMEOUT_MS + 5_000)
            .is_empty()
    );
}

#[test]
fn transient_gc_and_network_jitter_causes_zero_false_evictions() {
    let cfg = LivenessConfig {
        phi: PhiAccrualConfig {
            phi_threshold: 8.0,
            heartbeat_interval_ms: 1_000,
            max_sample_size: 200,
            min_std_dev_ms: 100,
            acceptable_heartbeat_pause_ms: 0,
        },
        ..LivenessConfig::default()
    };
    let mut tracker = ClusterLivenessTracker::new(cfg);
    tracker.register_node(42, NodeRoleSet::data_and_ingest(), 0);

    // Seed steady baseline so std_dev is tightly clamped at min_std_dev_ms (100ms).
    let mut now_ms = 0u64;
    for _ in 0..20 {
        now_ms += 1_000;
        assert!(tracker.record_heartbeat(42, now_ms).is_empty());
        assert!(tracker.evaluate_at(now_ms).is_empty());
    }

    // Inject repeated 100ms–150ms transient jitter spikes across 500 heartbeat intervals.
    for i in 0u64..500 {
        let jitter_ms = match i % 5 {
            0 => 100,
            1 => 125,
            2 => 150,
            3 => 110,
            _ => 0,
        };
        let next_heartbeat_ms = now_ms + 1_000 + jitter_ms;

        // Evaluate right before the delayed heartbeat actually lands.
        let phi = tracker.node_phi(42, next_heartbeat_ms).expect("phi");
        assert!(
            phi < cfg.phi.phi_threshold,
            "false positive at interval {i} (delay={}ms): phi={phi} >= {}",
            1_000 + jitter_ms,
            cfg.phi.phi_threshold
        );
        let actions = tracker.evaluate_at(next_heartbeat_ms);
        assert!(
            actions.is_empty(),
            "unexpected eviction action at interval {i}: {actions:?}"
        );

        now_ms = next_heartbeat_ms;
        assert!(tracker.record_heartbeat(42, now_ms).is_empty());
        assert_eq!(tracker.node_state(42), Some(NodeLivenessState::Healthy));
    }
}

#[test]
fn delayed_recovery_cancels_pending_reallocation_and_restores_healthy() {
    let cfg = LivenessConfig {
        phi: PhiAccrualConfig {
            phi_threshold: 8.0,
            heartbeat_interval_ms: 1_000,
            max_sample_size: 200,
            min_std_dev_ms: 100,
            acceptable_heartbeat_pause_ms: 0,
        },
        delayed_timeout_ms: 60_000,
        ..LivenessConfig::default()
    };
    let mut tracker = ClusterLivenessTracker::new(cfg);
    tracker.register_node(7, NodeRoleSet::data_only(), 0);

    for tick in 1u64..=10 {
        tracker.record_heartbeat(7, tick * 1_000);
    }

    // Node disappears and crosses threshold at t = 12_000ms.
    let fail_actions = tracker.evaluate_at(12_000);
    assert_eq!(fail_actions.len(), 2);
    assert!(matches!(
        fail_actions[0],
        NodeFailureAction::TriggerPrimaryFailover { failed_node_id: 7 }
    ));
    assert!(matches!(
        fail_actions[1],
        NodeFailureAction::ScheduleDelayedReplicaReallocation {
            failed_node_id: 7,
            delayed_timeout_ms: 60_000,
        }
    ));

    // Node comes back 15s later, well before the 60s delayed deadline (72_000ms).
    let recovery_actions = tracker.record_heartbeat(7, 27_000);
    assert_eq!(
        recovery_actions,
        vec![NodeFailureAction::CancelDelayedReallocation {
            recovered_node_id: 7
        }]
    );
    assert_eq!(tracker.node_state(7), Some(NodeLivenessState::Healthy));

    // Keep heartbeating past the original deadline and confirm no ExecuteDelayedReplicaReallocation fires.
    let mut ts = 27_000u64;
    while ts < 72_000 {
        ts += 1_000;
        assert!(tracker.record_heartbeat(7, ts).is_empty());
        let actions = tracker.evaluate_at(ts);
        assert!(
            !actions.iter().any(|a| matches!(
                a,
                NodeFailureAction::ExecuteDelayedReplicaReallocation { .. }
            )),
            "delayed reallocation should have been cancelled: {actions:?}"
        );
        assert!(actions.is_empty());
    }
    assert_eq!(tracker.node_state(7), Some(NodeLivenessState::Healthy));
}

#[test]
fn combined_voter_and_data_node_never_triggers_voter_eviction() {
    let cfg = LivenessConfig {
        phi: PhiAccrualConfig::default(),
        delayed_timeout_ms: 30_000,
        ..LivenessConfig::default()
    };
    let mut tracker = ClusterLivenessTracker::new(cfg);
    tracker.register_node(
        1,
        NodeRoleSet {
            is_cluster_manager_voter: true,
            is_data: true,
            is_ingest: false,
            is_ml: false,
        },
        0,
    );

    for tick in 1u64..=10 {
        tracker.record_heartbeat(1, tick * 1_000);
    }

    let actions = tracker.evaluate_at(15_000);
    assert_eq!(actions.len(), 3);
    assert!(matches!(
        actions[0],
        NodeFailureAction::VoterUnreachableObserved {
            voter_node_id: 1,
            detected_at_ms: 15_000,
            ..
        }
    ));
    assert_eq!(
        actions[1],
        NodeFailureAction::TriggerPrimaryFailover { failed_node_id: 1 }
    );
    assert_eq!(
        actions[2],
        NodeFailureAction::ScheduleDelayedReplicaReallocation {
            failed_node_id: 1,
            delayed_timeout_ms: 30_000,
        }
    );
    assert_eq!(tracker.voter_unreachable_count(), 1);
}

#[tokio::test]
async fn isolated_cluster_manager_voter_in_live_raft_cluster_is_never_evicted() {
    let (router, nodes, leader_idx) =
        boot_three_node_cluster(uuid_from_u64(0x9085), "voter-safety").await;
    let leader_id = nodes[leader_idx].0.node_id();
    let isolated_voter_id = if leader_id == 3 { 2 } else { 3 };

    let mut tracker = ClusterLivenessTracker::new(LivenessConfig {
        phi: PhiAccrualConfig {
            phi_threshold: 8.0,
            heartbeat_interval_ms: 1_000,
            max_sample_size: 200,
            min_std_dev_ms: 100,
            acceptable_heartbeat_pause_ms: 0,
        },
        ..LivenessConfig::default()
    });

    for id in 1u64..=3 {
        tracker.register_node(id, NodeRoleSet::voter_only(), 0);
    }

    // Record healthy baseline heartbeats for all 3 voters.
    let mut now_ms = 0u64;
    for _ in 0..10 {
        now_ms += 1_000;
        for id in 1u64..=3 {
            tracker.record_heartbeat(id, now_ms);
        }
        assert!(tracker.evaluate_at(now_ms).is_empty());
    }

    // Isolate the non-leader Cluster Manager voter in the live OpenRaft cluster.
    router.unregister(isolated_voter_id).await;

    // Keep voters != isolated_voter_id heartbeating while isolated voter stays silent for
    // 10x the failure detection duration (~20s+).
    let mut observed_voter_events = Vec::new();
    for step in 1u64..=25 {
        now_ms += 1_000;
        for id in 1u64..=3 {
            if id != isolated_voter_id {
                tracker.record_heartbeat(id, now_ms);
            }
        }
        let actions = tracker.evaluate_at(now_ms);
        for action in actions {
            match action {
                NodeFailureAction::VoterUnreachableObserved { voter_node_id, .. } => {
                    assert_eq!(voter_node_id, isolated_voter_id);
                    observed_voter_events.push(action);
                }
                other => panic!(
                    "unexpected non-observational action for voter-only node at step {step}: {other:?}"
                ),
            }
        }
    }

    assert_eq!(
        observed_voter_events.len(),
        1,
        "expected exactly one VoterUnreachableObserved event"
    );
    assert_eq!(tracker.voter_unreachable_count(), 1);
    assert!(matches!(
        tracker.node_state(isolated_voter_id),
        Some(NodeLivenessState::Unreachable {
            delayed_allocation_deadline_ms: None,
            ..
        })
    ));

    // Allow a few live Raft ticks and verify the Raft voter membership is still {1, 2, 3}.
    tokio::time::sleep(Duration::from_millis(250)).await;
    let voters: BTreeSet<u64> = nodes[leader_idx]
        .0
        .raft()
        .metrics()
        .borrow_watched()
        .membership_config
        .membership()
        .voter_ids()
        .collect();
    assert_eq!(voters, BTreeSet::from([1, 2, 3]));
}

#[test]
fn phi_accrual_math_edge_cases_are_finite_and_monotonic() {
    // Zero heartbeats recorded.
    let mut detector = PhiAccrualDetector::new(PhiAccrualConfig {
        phi_threshold: 8.0,
        heartbeat_interval_ms: 1_000,
        max_sample_size: 200,
        min_std_dev_ms: 100,
        acceptable_heartbeat_pause_ms: 0,
    });
    assert_eq!(detector.sample_count(), 0);
    assert_eq!(detector.phi(0), 0.0);
    assert_eq!(detector.phi(1_000_000), 0.0);

    // Single heartbeat (0 inter-arrival samples -> bootstrapped distribution).
    detector.record_heartbeat(1_000);
    assert_eq!(detector.sample_count(), 0);
    let (boot_mean, boot_std) = detector.distribution();
    assert_eq!(boot_mean, 1_000.0);
    assert!(boot_std >= 100.0);
    assert!(detector.phi(1_000).is_finite());
    assert!(detector.phi(500).is_finite()); // clock skew behind last heartbeat

    // Duplicate / out-of-order heartbeat ignored.
    detector.record_heartbeat(1_000);
    detector.record_heartbeat(500);
    assert_eq!(detector.sample_count(), 0);
    assert_eq!(detector.last_heartbeat_ms(), Some(1_000));

    // Single inter-arrival sample (variance == 0 -> clamped to min_std_dev_ms).
    detector.record_heartbeat(2_000);
    assert_eq!(detector.sample_count(), 1);
    let (mean, std_dev) = detector.distribution();
    assert_eq!(mean, 1_000.0);
    assert_eq!(std_dev, 100.0);

    // Multiple identical intervals keep std_dev clamped at min_std_dev_ms.
    for i in 3u64..=20 {
        detector.record_heartbeat(i * 1_000);
    }
    let (mean, std_dev) = detector.distribution();
    assert_eq!(mean, 1_000.0);
    assert_eq!(std_dev, 100.0);

    // Extreme elapsed times remain strictly monotonic and finite (never NaN/inf).
    let checkpoints = [
        20_000u64,
        20_500,
        21_000,
        21_500,
        22_000,
        25_000,
        50_000,
        1_000_000,
        u64::MAX / 2,
    ];
    let mut prev_phi = -1.0_f64;
    for ts in checkpoints {
        let phi = detector.phi(ts);
        assert!(phi.is_finite(), "phi must be finite at ts={ts}, got {phi}");
        assert!(
            phi >= prev_phi,
            "phi must be monotonic at ts={ts}: {phi} < {prev_phi}"
        );
        prev_phi = phi;
    }

    // Check known standard normal tail points:
    // z = 0 => P(Z >= 0) = 0.5 => phi = log10(2) ≈ 0.30103
    let phi0 = neg_log10_normal_upper_tail(0.0);
    assert!(
        (phi0 - std::f64::consts::LOG10_2).abs() < 1e-4,
        "phi(0)={phi0}"
    );
    // NaN input safely yields 0.0.
    assert_eq!(neg_log10_normal_upper_tail(f64::NAN), 0.0);

    // Acceptable pause buffer shifts phi down as expected.
    let paused = PhiAccrualDetector::new(PhiAccrualConfig {
        acceptable_heartbeat_pause_ms: 500,
        ..PhiAccrualConfig::default()
    });
    let mut paused = paused;
    paused.record_heartbeat(0);
    paused.record_heartbeat(1_000);
    assert!(paused.phi(2_000) < detector.phi(21_000));
}

#[test]
fn monotonic_liveness_tracker_smoke_test() {
    let mut tracker = MonotonicLivenessTracker::new(LivenessConfig::default());
    tracker.register_node(1, NodeRoleSet::data_only());
    assert_eq!(tracker.node_state(1), Some(NodeLivenessState::Healthy));
    assert!(tracker.record_heartbeat(1).is_empty());
    assert!(tracker.evaluate().is_empty());
    let phi = tracker.node_phi(1).expect("phi");
    assert!(phi.is_finite() && phi < 8.0);
}
