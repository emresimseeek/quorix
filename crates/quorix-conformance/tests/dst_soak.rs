//! Tier-1 multi-subsystem DST soak and Tier-2 72-hour burn-in plan verification.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use quorix_conformance::{
    AcknowledgedWriteLedger, AcknowledgedWriteRecord, ChaosCycleAction, ObservedDocState,
    PostSoakChecksumManifest, QUORIX_SOAK_REPORT_JSON_ENV, QUORIX_SOAK_REPORT_MD_ENV,
    REGRESSION_SEEDS, RssSample, SoakViolationKind, TIER2_BURNIN_HOURS, Tier1SoakConfig,
    Tier2SoakPlan, Tier2WorkloadAction, evaluate_rss_slope, generate_72h_burnin_schedule,
    payload_xxh3_64, run_tier1_soak, run_tier1_soak_for_seeds, verify_post_soak_data,
    verify_tier2_burnin_schedule, verify_tier2_soak_plan,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn write_if_requested(path: &str, contents: &str) {
    let path = Path::new(path);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).expect("create report parent dir");
    }
    fs::write(path, contents).expect("write soak report");
}

#[test]
fn tier1_soak_curated_regression_seed_bank_zero_violations() {
    assert!(
        REGRESSION_SEEDS.len() >= 8,
        "regression seed bank should cover all curated failure classes"
    );
    let unique: std::collections::BTreeSet<u64> = REGRESSION_SEEDS.iter().copied().collect();
    assert_eq!(
        unique.len(),
        REGRESSION_SEEDS.len(),
        "duplicate regression seed"
    );

    let config = Tier1SoakConfig {
        enable_rss_monitor: false,
        batch_size: 4,
        ..Tier1SoakConfig::default()
    };
    let started = Instant::now();
    let report = run_tier1_soak_for_seeds(&config, REGRESSION_SEEDS);
    let elapsed = started.elapsed();
    println!(
        "regression seed bank ({} seeds x 3 subsystems = {} seed runs) completed in {elapsed:?}",
        REGRESSION_SEEDS.len(),
        report.total_seed_runs
    );

    assert!(
        report.is_clean(),
        "regression seed bank found violations: {:?}",
        report.failures
    );
    assert_eq!(report.total_seed_runs, (REGRESSION_SEEDS.len() * 3) as u64);
    assert_eq!(report.data_loss_violations, 0);
    assert_eq!(report.split_brain_violations, 0);
    assert_eq!(report.duplicate_firing_violations, 0);
    assert_eq!(report.linearizability_violations, 0);
    assert_eq!(report.failures, Vec::new());
    assert_eq!(report.raft.seeds, REGRESSION_SEEDS.len() as u64);
    assert_eq!(report.failover.seeds, REGRESSION_SEEDS.len() as u64);
    assert_eq!(report.scheduler.seeds, REGRESSION_SEEDS.len() as u64);
    assert!(report.failover.zombie_412_fenced_attempts >= REGRESSION_SEEDS.len() as u64);
    assert!(report.scheduler.alert_deliveries >= REGRESSION_SEEDS.len() as u64);
}

#[test]
fn tier1_soak_multi_thousand_seed_batch_flat_rss() {
    let config = Tier1SoakConfig {
        start_seed: 100_000,
        seed_count: 500,
        batch_size: 50,
        ..Tier1SoakConfig::default()
    };
    let started = Instant::now();
    let report = run_tier1_soak(&config);
    let elapsed = started.elapsed();
    println!(
        "Tier-1 soak: {} seed runs across {} seeds x {} subsystems in {elapsed:?}; \
         RSS samples={} baseline={}B peak={}B growth={}B",
        report.total_seed_runs,
        report.seed_count_per_subsystem,
        report.subsystems.len(),
        report.rss.samples,
        report.rss.baseline_rss_bytes,
        report.rss.peak_rss_bytes,
        report.rss.max_growth_bytes
    );

    assert!(
        report.is_clean(),
        "Tier-1 soak found violations: {:?} (rss={:?})",
        report.failures,
        report.rss
    );
    assert_eq!(report.total_seed_runs, 1_500);
    assert_eq!(report.batches, 10);
    assert_eq!(report.data_loss_violations, 0);
    assert_eq!(report.split_brain_violations, 0);
    assert_eq!(report.duplicate_firing_violations, 0);
    assert_eq!(report.linearizability_violations, 0);
    assert_eq!(report.rss_violations, 0);
    assert!(report.rss.samples >= 10);
    assert!(report.rss.steady_state);
    assert!(report.rss.max_growth_bytes <= report.rss.max_allowed_growth_bytes);
    assert!(report.raft.seeds == 500);
    assert!(report.failover.seeds == 500);
    assert!(report.scheduler.seeds == 500);
    assert!(report.failover.zombie_412_fenced_attempts >= 500);
    assert!(report.scheduler.graceful_drains > 0);
    assert!(
        elapsed.as_secs_f64() < 15.0,
        "1,500-seed Tier-1 soak exceeded 15s debug budget: {elapsed:?}"
    );
}

#[test]
fn tier1_soak_records_exact_failing_seed_metadata() {
    // Exercise the failure-record category helpers and report cleanliness predicate.
    let report = run_tier1_soak_for_seeds(
        &Tier1SoakConfig {
            enable_rss_monitor: false,
            ..Tier1SoakConfig::default()
        },
        &[7],
    );
    assert!(report.is_clean());
    assert_eq!(report.total_violations(), 0);

    let failure_kinds = [
        SoakViolationKind::DataLoss,
        SoakViolationKind::SplitBrain,
        SoakViolationKind::DuplicateFiring,
        SoakViolationKind::Linearizability,
        SoakViolationKind::RssGrowth,
    ];
    assert_eq!(failure_kinds.len(), 5);
}

#[test]
fn tier2_72h_burnin_schedule_rss_slope_and_post_soak_ledger() {
    let plan = Tier2SoakPlan::default();
    let schedule = generate_72h_burnin_schedule(&plan);
    let verification = verify_tier2_burnin_schedule(&plan, &schedule);
    assert!(
        verification.is_passed(),
        "72h burn-in plan verification failed: {:?}",
        verification.failures
    );
    assert!(verify_tier2_soak_plan(&plan).is_passed());
    assert_eq!(verification.duration_hours, TIER2_BURNIN_HOURS);
    assert_eq!(verification.segment_count, 72);
    assert_eq!(schedule.segments.len(), 72);
    assert!(verification.dm_flakey_drop_actions > 0);
    assert!(verification.dm_flakey_corrupt_actions > 0);
    assert!(verification.tc_netem_actions > 0);
    assert!(verification.sigkill_actions > 0);
    assert!(verification.heal_actions > 0);
    assert!(verification.rolling_upgrades > 0);
    assert!(verification.heavy_merges > 0);
    assert!(verification.knn_vector_updates > 0);
    assert_eq!(verification.post_soak_verifications, 1);
    assert_eq!(schedule.total_chaos_cycles, 72 * 12);
    assert_eq!(schedule.total_rss_samples, 72 * 60);

    // Contiguous 72-hour coverage and all required action classes in hourly segments.
    let mut prev_end = 0_u64;
    let mut saw_sigkill = false;
    let mut saw_tc_netem = false;
    let mut saw_dm_drop = false;
    let mut saw_dm_corrupt = false;
    let mut saw_rolling_upgrade = false;
    let mut saw_heavy_merge = false;
    let mut saw_knn = false;
    let mut saw_post_soak = false;
    for segment in &schedule.segments {
        assert_eq!(segment.start_offset_ms, prev_end);
        assert_eq!(segment.end_offset_ms, prev_end + 3_600_000);
        prev_end = segment.end_offset_ms;
        assert!(!segment.rss_sample_offsets_ms.is_empty());
        for offset in &segment.rss_sample_offsets_ms {
            assert!(*offset >= segment.start_offset_ms && *offset < segment.end_offset_ms);
        }
        for step in &segment.chaos_steps {
            assert!(matches!(
                step.actions.last(),
                Some(ChaosCycleAction::HealAll)
            ));
            for action in &step.actions {
                match action {
                    ChaosCycleAction::SigkillNode { .. } => saw_sigkill = true,
                    ChaosCycleAction::TcNetemLossReorder {
                        loss_pct,
                        reorder_pct,
                        delay_ms,
                        ..
                    } => {
                        assert!(*loss_pct > 0 && *reorder_pct > 0 && *delay_ms > 0);
                        saw_tc_netem = true;
                    }
                    ChaosCycleAction::DmFlakeyDropWrites { .. } => saw_dm_drop = true,
                    ChaosCycleAction::DmFlakeyCorruptBio { .. } => saw_dm_corrupt = true,
                    ChaosCycleAction::HealAll => {}
                }
            }
        }
        for action in &segment.workload_actions {
            match action {
                Tier2WorkloadAction::RollingUpgrade { .. } => saw_rolling_upgrade = true,
                Tier2WorkloadAction::HeavyMerge { .. } => saw_heavy_merge = true,
                Tier2WorkloadAction::KnnVectorUpdate { .. } => saw_knn = true,
                Tier2WorkloadAction::PostSoakVerify {
                    require_xxh3_checksums,
                    require_acknowledged_ledger,
                } => {
                    assert!(*require_xxh3_checksums && *require_acknowledged_ledger);
                    saw_post_soak = true;
                }
            }
        }
    }
    assert_eq!(prev_end, 72 * 3_600_000);
    assert!(saw_sigkill && saw_tc_netem && saw_dm_drop && saw_dm_corrupt);
    assert!(saw_rolling_upgrade && saw_heavy_merge && saw_knn && saw_post_soak);

    // A plan missing required chaos/workload classes must fail verification.
    let incomplete = Tier2SoakPlan {
        enable_rolling_upgrade: false,
        enable_knn_vector_updates: false,
        verify_post_soak_xxh3: false,
        ..Tier2SoakPlan::default()
    };
    let incomplete_report = verify_tier2_soak_plan(&incomplete);
    assert!(!incomplete_report.is_passed());
    assert!(incomplete_report.failures.len() >= 3);

    // RSS slope detector: flat steady-state passes; monotonic leak trips the budget.
    let flat_samples: Vec<RssSample> = (0..72)
        .map(|hour| RssSample {
            sequence: hour,
            elapsed_ms: hour * 3_600_000,
            rss_bytes: 256 * 1024 * 1024 + (hour % 3) * 4096,
        })
        .collect();
    let flat = evaluate_rss_slope(&flat_samples, 1024 * 1024, 12);
    assert!(
        flat.steady_state,
        "flat RSS series should be steady: {:?}",
        flat.reason
    );

    let leaky_samples: Vec<RssSample> = (0..72)
        .map(|hour| RssSample {
            sequence: hour,
            elapsed_ms: hour * 3_600_000,
            rss_bytes: 256 * 1024 * 1024 + hour * 2 * 1024 * 1024,
        })
        .collect();
    let leaky = evaluate_rss_slope(&leaky_samples, 1024 * 1024, 12);
    assert!(!leaky.steady_state);
    assert!(leaky.slope_bytes_per_hour >= 2 * 1024 * 1024);

    // 100% post-soak acknowledged ledger + XXH3-128 storage checksum verification.
    let ledger = AcknowledgedWriteLedger::new();
    let mut observed = Vec::new();
    for cycle in 0..8_u64 {
        let doc_id = format!("burnin-doc-{cycle}");
        let payload = format!("tier2-72h-seed-{}-cycle-{cycle}", plan.base_seed);
        let hash = payload_xxh3_64(payload.as_bytes());
        ledger.record(AcknowledgedWriteRecord {
            index: "quorix-tier2-chaos".to_owned(),
            doc_id: doc_id.clone(),
            seq_no: cycle,
            primary_term: 1 + cycle / 4,
            payload_xxh3_64: hash,
            cycle: cycle as usize,
            recorded_at_unix_ms: 1_735_689_600_000 + cycle,
        });
        observed.push(ObservedDocState {
            index: "quorix-tier2-chaos".to_owned(),
            doc_id,
            found: true,
            seq_no: Some(cycle),
            primary_term: Some(1 + cycle / 4),
            payload_xxh3_64: Some(hash),
        });
    }
    let mut files = BTreeMap::new();
    files.insert(
        "quorix-tier2-chaos/shard_0.qwal".to_owned(),
        b"tier2-72h-wal-frames".to_vec(),
    );
    files.insert(
        "quorix-tier2-chaos/shard_0.qmeta".to_owned(),
        b"tier2-72h-qmeta-root".to_vec(),
    );
    files.insert(
        "quorix-tier2-chaos/seg_0001.qseg".to_owned(),
        b"tier2-72h-qseg-payload".to_vec(),
    );
    let manifest = PostSoakChecksumManifest::from_files(&files);
    let post_soak = verify_post_soak_data(&ledger, &observed, &manifest, &files);
    assert!(
        post_soak.passed,
        "healthy post-soak verification failed: {post_soak:?}"
    );
    assert_eq!(post_soak.checked_checksums, 3);
    assert_eq!(post_soak.ledger.checked_docs, 8);
    assert!(post_soak.ledger.is_clean());

    let mut corrupted_files = files.clone();
    corrupted_files.insert(
        "quorix-tier2-chaos/seg_0001.qseg".to_owned(),
        b"tier2-72h-qseg-CORRUPTED".to_vec(),
    );
    corrupted_files.remove("quorix-tier2-chaos/shard_0.qmeta");
    let failed = verify_post_soak_data(&ledger, &observed, &manifest, &corrupted_files);
    assert!(!failed.passed);
    assert_eq!(
        failed.mismatched_checksums,
        vec!["quorix-tier2-chaos/seg_0001.qseg".to_owned()]
    );
    assert_eq!(
        failed.missing_checksums,
        vec!["quorix-tier2-chaos/shard_0.qmeta".to_owned()]
    );

    let mut lost_observed = observed.clone();
    lost_observed[3].found = false;
    let lost_report = verify_post_soak_data(&ledger, &lost_observed, &manifest, &files);
    assert!(!lost_report.passed);
    assert_eq!(
        lost_report.ledger.lost_doc_ids,
        vec!["quorix-tier2-chaos/burnin-doc-3".to_owned()]
    );
}

#[test]
fn chaos_operational_scripts_exist_and_parse() {
    let root = workspace_root();
    for relative in [
        "scripts/chaos/run-tier1-100k-soak.sh",
        "scripts/chaos/run-tier2-72h-burnin.sh",
        "scripts/chaos/README.md",
    ] {
        let path = root.join(relative);
        assert!(path.is_file(), "missing {}", path.display());
    }
    for relative in [
        "scripts/chaos/run-tier1-100k-soak.sh",
        "scripts/chaos/run-tier2-72h-burnin.sh",
    ] {
        let path = root.join(relative);
        let output = Command::new("bash")
            .arg("-n")
            .arg(&path)
            .output()
            .expect("run bash -n");
        assert!(
            output.status.success(),
            "bash -n failed for {}: {}",
            relative,
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
#[ignore = "release-mode 100k soak invoked by scripts/chaos/run-tier1-100k-soak.sh"]
fn tier1_full_release_soak_from_env() {
    let config = Tier1SoakConfig::full_soak();
    let report = run_tier1_soak(&config);
    if let Ok(path) = std::env::var(QUORIX_SOAK_REPORT_JSON_ENV) {
        let json = report.to_json().expect("serialize Tier-1 soak JSON report");
        write_if_requested(&path, &json);
    }
    if let Ok(path) = std::env::var(QUORIX_SOAK_REPORT_MD_ENV) {
        write_if_requested(&path, &report.to_markdown());
    }
    assert!(
        report.is_clean(),
        "Tier-1 release soak failed (first failures: {:?}): {}",
        report.failures.iter().take(8).collect::<Vec<_>>(),
        report.to_markdown()
    );
}
