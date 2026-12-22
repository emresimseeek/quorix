//! Tier-1 5-node scheduler failover DST conformance suite.
//!
//! Verifies 0 duplicate alerts, 0 duplicate ISM rollovers, 0 duplicate SM snapshots,
//! 0 permanently stalled jobs after heal, positive stale-epoch fencing coverage across 500
//! seeds, bit-identical seed reproducibility, negative self-test detection with disabled CAS
//! fencing, and a real 5-node `turmoil` UDP wire simulation under partition/drop/heal with
//! rolling restart (`Draining -> Owned`) and zombie fencing.

use std::time::Instant;

use quorix_conformance::{
    FencingMode, SchedulerDstConfig, SchedulerDstFaultKind, run_scheduler_dst_seed,
    run_scheduler_dst_seeds, run_scheduler_turmoil_wire,
};

#[test]
fn scheduler_dst_500_seeds_zero_duplicate_alerts_and_rollovers() {
    let config = SchedulerDstConfig::default();
    assert_eq!(config.num_nodes, 5);
    assert!((64..=256).contains(&config.num_buckets));
    assert_eq!(config.fencing_mode, FencingMode::Enabled);

    let started = Instant::now();
    let batch = run_scheduler_dst_seeds(0, 500, &config);
    let elapsed = started.elapsed();
    println!(
        "500-seed scheduler DST completed in {elapsed:?} \
         (alerts={}, rollovers={}, sm_snapshots={}, stale_epoch_fences={}, \
          slot_fences={}, zombie_probes={}, crash_failovers={}, graceful_drains={})",
        batch.total_alert_deliveries,
        batch.total_ism_rollovers,
        batch.total_sm_snapshots,
        batch.total_stale_epoch_fences_caught,
        batch.total_slot_fences_caught,
        batch.total_zombie_probe_attempts,
        batch.total_crash_failovers,
        batch.total_graceful_drains,
    );

    assert_eq!(batch.seed_count, 500);
    assert_eq!(batch.total_duplicate_alert_deliveries, 0);
    assert_eq!(batch.total_duplicate_ism_rollovers, 0);
    assert_eq!(batch.total_duplicate_sm_snapshots, 0);
    assert_eq!(batch.total_permanently_stalled_jobs, 0);
    assert_eq!(batch.clean_seeds, 500);
    assert!(batch.total_alert_deliveries >= 500);
    assert!(batch.total_ism_rollovers >= 500);
    assert!(batch.total_sm_snapshots >= 500);
    assert!(
        batch.total_stale_epoch_fences_caught > 0,
        "expected stale_epoch_fences_caught > 0 across 500 seeds"
    );
    assert!(batch.total_slot_fences_caught > 0);
    assert!(batch.total_zombie_probe_attempts > 0);
    assert!(batch.total_crash_failovers > 0);
    assert!(batch.total_graceful_drains > 0);
    assert!(
        elapsed.as_secs() < 15,
        "500-seed scheduler DST exceeded 15s debug budget: {elapsed:?}"
    );
}

#[test]
fn scheduler_dst_seed_reproducibility() {
    let config = SchedulerDstConfig::default();
    let seed = 20_260_412u64;
    let first = run_scheduler_dst_seed(seed, &config);
    let second = run_scheduler_dst_seed(seed, &config);

    assert_eq!(first, second);
    assert_eq!(first.state_digest, second.state_digest);
    assert_eq!(first.fault_trace_digest, second.fault_trace_digest);
    assert_eq!(first.fault_trace, second.fault_trace);
    assert_eq!(first.duplicate_alert_deliveries, 0);
    assert_eq!(first.duplicate_ism_rollovers, 0);
    assert_eq!(first.duplicate_sm_snapshots, 0);
    assert_eq!(first.permanently_stalled_jobs, 0);
    assert!(
        first
            .fault_trace
            .iter()
            .any(|event| event.kind == SchedulerDstFaultKind::RollingRestartStart)
    );
    assert!(
        first
            .fault_trace
            .iter()
            .any(|event| event.kind == SchedulerDstFaultKind::CrashFailover)
    );
    assert!(
        first
            .fault_trace
            .iter()
            .any(|event| event.kind == SchedulerDstFaultKind::GracefulDrainHandoff)
    );
    assert!(
        first
            .fault_trace
            .iter()
            .any(|event| event.kind == SchedulerDstFaultKind::ZombieStaleEpochAttempt)
    );
}

#[test]
fn scheduler_dst_negative_self_test_catches_disabled_cas_fencing() {
    let config = SchedulerDstConfig {
        fencing_mode: FencingMode::DisabledForNegativeTest,
        ..SchedulerDstConfig::default()
    };
    let report = run_scheduler_dst_seed(20_260_412, &config);
    println!(
        "negative self-test seed={} dup_alerts={} dup_rollovers={} dup_sm={} bypassed={}",
        report.seed,
        report.duplicate_alert_deliveries,
        report.duplicate_ism_rollovers,
        report.duplicate_sm_snapshots,
        report.fences_bypassed,
    );
    assert!(
        report.duplicate_alert_deliveries > 0,
        "disabled CAS fencing must produce duplicate alert deliveries"
    );
    assert!(
        report.duplicate_ism_rollovers > 0,
        "disabled CAS fencing must produce duplicate ISM rollovers"
    );
    assert!(
        report.duplicate_sm_snapshots > 0,
        "disabled CAS fencing must produce duplicate SM snapshots"
    );
    assert!(report.fences_bypassed > 0);
    assert!(report.stale_epoch_fences_caught == 0);
    assert!(report.slot_fences_caught == 0);

    // The same seed under mandatory fencing must be completely clean.
    let clean = run_scheduler_dst_seed(
        20_260_412,
        &SchedulerDstConfig {
            fencing_mode: FencingMode::Enabled,
            ..SchedulerDstConfig::default()
        },
    );
    assert_eq!(clean.duplicate_alert_deliveries, 0);
    assert_eq!(clean.duplicate_ism_rollovers, 0);
    assert_eq!(clean.duplicate_sm_snapshots, 0);
    assert_eq!(clean.permanently_stalled_jobs, 0);
}

#[test]
fn scheduler_dst_turmoil_5node_partition_and_rolling_restart() {
    // Deterministic DST seed proves rolling restarts produce graceful Draining -> Owned
    // handoffs plus crash failovers and stale-epoch zombie fencing.
    let dst = run_scheduler_dst_seed(20_260_412, &SchedulerDstConfig::default());
    assert_eq!(dst.duplicate_alert_deliveries, 0);
    assert_eq!(dst.duplicate_ism_rollovers, 0);
    assert_eq!(dst.duplicate_sm_snapshots, 0);
    assert_eq!(dst.permanently_stalled_jobs, 0);
    assert!(dst.graceful_drains > 0);
    assert!(dst.crash_failovers > 0);
    assert!(dst.stale_epoch_fences_caught > 0);

    // Real 5-node turmoil UDP network delivering webhook + rollover RPCs under symmetric
    // partition, one-way partition, link drops, heal, and rolling restart handoff.
    let seed = 0x5155_4F52_1735;
    let first = run_scheduler_turmoil_wire(seed);
    let second = run_scheduler_turmoil_wire(seed);
    assert_eq!(first, second);
    assert_eq!(first.wire_digest, second.wire_digest);
    println!(
        "turmoil 5-node scheduler wire seed={seed} steps={} sent={} received={} \
         requests={} responses={} webhook={} rollover={} dup_fenced={} stale_fenced={} dup_effects={} missing={} handoffs={}",
        first.steps,
        first.frames_sent,
        first.frames_received,
        first.requests_received,
        first.responses_received,
        first.unique_webhook_deliveries,
        first.unique_rollover_deliveries,
        first.duplicate_attempts_fenced,
        first.stale_epoch_fences,
        first.duplicate_effect_count,
        first.missing_deliveries,
        first.rolling_restart_handoffs,
    );
    assert_eq!(first.expected_webhook_deliveries, 10);
    assert_eq!(first.expected_rollover_deliveries, 10);
    assert_eq!(first.unique_webhook_deliveries, 10);
    assert_eq!(first.unique_rollover_deliveries, 10);
    assert_eq!(first.missing_deliveries, 0);
    assert_eq!(first.duplicate_effect_count, 0);
    assert!(first.frames_sent > 0);
    assert!(first.frames_sent_ok > 0);
    assert!(first.frames_received > 0);
    assert!(first.requests_received > 0);
    assert!(first.responses_received > 0);
    assert!(
        first.duplicate_attempts_fenced > 0,
        "expected duplicate wire attempts fenced under retries/partition"
    );
    assert!(
        first.stale_epoch_fences > 0,
        "expected zombie stale-epoch probes fenced during rolling restart"
    );
    assert!(
        first.rolling_restart_handoffs > 0,
        "expected rolling-restart Draining -> Owned epoch handoff observed at sinks"
    );
}
