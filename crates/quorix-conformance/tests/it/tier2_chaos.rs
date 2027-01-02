//! Tier-2 nightly kernel chaos verification tests.
//!
//! Exercises:
//! 1. 50 consecutive simulated `SIGKILL` + `tc netem` + `dm-flakey` cycles against a live
//!    ephemeral `QuorixNode` asserting 0 lost acknowledged writes and 0 silent checksum errors.
//! 2. Synthetic lost-write and silent-corruption fault injection asserting loud verification
//!    failure and full 4-artifact forensic bundle capture (`failure_summary.json`,
//!    `acknowledged_ledger.jsonl`, `replay_schedule.json`, `wal_qmeta_inventory.json`).
//! 3. Integrity verification of `.github/workflows/chaos-nightly.yml` (a trigger-policy check).

#![deny(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{
    AcknowledgedWriteLedger, AcknowledgedWriteRecord, ChaosConfig, DEFAULT_CHAOS_CYCLES,
    DEFAULT_CHAOS_SEED, ForensicBundleCollector, ObservedDocState, generate_chaos_schedule,
    payload_xxh3_64, run_local_chaos_simulation, verify_acknowledged_writes,
};
use serde_json::Value;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tier2_chaos_50_cycles_zero_data_loss_and_zero_checksum_errors() {
    let data_dir = TempDirGuard::new("quorix_tier2_chaos_data");
    let artifact_dir = TempDirGuard::new("quorix_tier2_chaos_artifacts");

    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![data_dir.path().to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("start ephemeral QuorixNode");

    let config = ChaosConfig {
        cycles: DEFAULT_CHAOS_CYCLES,
        base_seed: DEFAULT_CHAOS_SEED,
        endpoints: vec![format!("http://{}", node.local_addr())],
        minio_endpoint: None,
        artifact_dir: artifact_dir.path().to_path_buf(),
        request_timeout_ms: 3_600_000,
        enable_dm_flakey: true,
        enable_tc_netem: true,
        enable_sigkill: true,
    };

    let outcome = run_local_chaos_simulation(&config, &[data_dir.path().to_path_buf()])
        .await
        .expect("run 50-cycle tier-2 chaos simulation");

    assert_eq!(outcome.schedule.len(), DEFAULT_CHAOS_CYCLES);
    assert_eq!(outcome.ledger.len(), DEFAULT_CHAOS_CYCLES);
    assert_eq!(outcome.verification.checked_docs, DEFAULT_CHAOS_CYCLES);
    assert!(
        outcome.verification.lost_doc_ids.is_empty(),
        "unexpected lost writes: {:?}",
        outcome.verification.lost_doc_ids
    );
    assert!(
        outcome.verification.corrupted_doc_ids.is_empty(),
        "unexpected silent corruptions: {:?}",
        outcome.verification.corrupted_doc_ids
    );
    assert!(
        outcome.verification.monotonicity_violations.is_empty(),
        "unexpected monotonicity regressions: {:?}",
        outcome.verification.monotonicity_violations
    );
    assert!(
        outcome.verification.is_clean(),
        "violations detected: {:?}",
        outcome.verification.violations
    );
    assert!(outcome.artifacts.is_none());
}

#[test]
fn tier2_chaos_synthetic_fault_captures_full_forensic_artifacts() {
    let data_dir = TempDirGuard::new("quorix_tier2_forensic_data");
    let artifact_dir = TempDirGuard::new("quorix_tier2_forensic_out");

    // Seed synthetic storage files so wal_qmeta_inventory.json records real sizes and digests.
    let qwal_path = data_dir.path().join("shard_0.qwal");
    let qmeta_path = data_dir.path().join("shard_0.qmeta");
    let qseg_path = data_dir.path().join("seg_0001.qseg");
    fs::write(&qwal_path, b"synthetic-wal-frame-bytes-0123456789").expect("write qwal");
    fs::write(&qmeta_path, b"synthetic-qmeta-manifest-bytes").expect("write qmeta");
    fs::write(&qseg_path, b"synthetic-qseg-segment-payload").expect("write qseg");

    let ledger = AcknowledgedWriteLedger::new();
    let hash_ok = payload_xxh3_64(b"healthy-doc-payload");
    let hash_lost = payload_xxh3_64(b"lost-doc-payload");
    let hash_corrupt = payload_xxh3_64(b"corrupt-doc-payload");

    ledger.record(AcknowledgedWriteRecord {
        index: "chaos-idx".to_owned(),
        doc_id: "doc-ok".to_owned(),
        seq_no: 1,
        primary_term: 1,
        payload_xxh3_64: hash_ok,
        cycle: 0,
        recorded_at_unix_ms: 1_700_000_000_001,
    });
    ledger.record(AcknowledgedWriteRecord {
        index: "chaos-idx".to_owned(),
        doc_id: "doc-lost".to_owned(),
        seq_no: 2,
        primary_term: 1,
        payload_xxh3_64: hash_lost,
        cycle: 1,
        recorded_at_unix_ms: 1_700_000_000_002,
    });
    ledger.record(AcknowledgedWriteRecord {
        index: "chaos-idx".to_owned(),
        doc_id: "doc-corrupt".to_owned(),
        seq_no: 3,
        primary_term: 1,
        payload_xxh3_64: hash_corrupt,
        cycle: 2,
        recorded_at_unix_ms: 1_700_000_000_003,
    });

    let observed = vec![
        ObservedDocState {
            index: "chaos-idx".to_owned(),
            doc_id: "doc-ok".to_owned(),
            found: true,
            seq_no: Some(1),
            primary_term: Some(1),
            payload_xxh3_64: Some(hash_ok),
        },
        ObservedDocState {
            index: "chaos-idx".to_owned(),
            doc_id: "doc-lost".to_owned(),
            found: false,
            seq_no: None,
            primary_term: None,
            payload_xxh3_64: None,
        },
        ObservedDocState {
            index: "chaos-idx".to_owned(),
            doc_id: "doc-corrupt".to_owned(),
            found: true,
            seq_no: Some(3),
            primary_term: Some(1),
            payload_xxh3_64: Some(hash_corrupt ^ 0xDEAD_BEEF),
        },
    ];

    let report = verify_acknowledged_writes(&ledger, &observed);
    assert!(!report.is_clean(), "expected synthetic faults to fail");
    assert_eq!(report.lost_doc_ids, vec!["chaos-idx/doc-lost".to_owned()]);
    assert_eq!(
        report.corrupted_doc_ids,
        vec!["chaos-idx/doc-corrupt".to_owned()]
    );

    let config = ChaosConfig {
        cycles: 5,
        base_seed: 99,
        artifact_dir: artifact_dir.path().to_path_buf(),
        ..ChaosConfig::default()
    };
    let schedule = generate_chaos_schedule(config.base_seed, config.cycles);
    let collector = ForensicBundleCollector::new(
        artifact_dir.path(),
        vec![data_dir.path().to_path_buf()],
        true,
    );
    let paths = collector
        .collect_bundle(&config, Some(2), &schedule, &ledger, &report)
        .expect("write forensic bundle");

    for path in [
        &paths.failure_summary,
        &paths.acknowledged_ledger,
        &paths.replay_schedule,
        &paths.wal_qmeta_inventory,
    ] {
        let meta = fs::metadata(path).expect("artifact exists");
        assert!(
            meta.len() > 0,
            "artifact {} should be non-empty",
            path.display()
        );
    }

    let summary: Value =
        serde_json::from_slice(&fs::read(&paths.failure_summary).expect("read summary"))
            .expect("parse failure_summary.json");
    assert_eq!(summary["seed"], 99);
    assert_eq!(summary["failed_cycle"], 2);
    assert_eq!(summary["lost_doc_ids"][0], "chaos-idx/doc-lost");
    assert_eq!(summary["corrupted_doc_ids"][0], "chaos-idx/doc-corrupt");

    let ledger_text = fs::read_to_string(&paths.acknowledged_ledger).expect("read ledger");
    assert_eq!(ledger_text.lines().count(), 3);

    let replay: Value =
        serde_json::from_slice(&fs::read(&paths.replay_schedule).expect("read replay"))
            .expect("parse replay_schedule.json");
    assert_eq!(replay["seed"], 99);
    assert_eq!(replay["cycles"], 5);

    let inventory: Value =
        serde_json::from_slice(&fs::read(&paths.wal_qmeta_inventory).expect("read inventory"))
            .expect("parse wal_qmeta_inventory.json");
    assert_eq!(inventory["file_count"], 3);
    let files = inventory["files"].as_array().expect("files array");
    for entry in files {
        assert_eq!(
            entry["xxh3_128_hex"].as_str().expect("hex digest").len(),
            32
        );
    }
}

#[test]
fn tier2_chaos_workflow_integrity() {
    let root = workspace_root();
    let workflow_path = root.join(".github/workflows/chaos-nightly.yml");
    let workflow = fs::read_to_string(&workflow_path).expect("read chaos-nightly.yml");

    // Must use workflow_dispatch and NOT have active push/pull_request/schedule triggers.
    assert!(workflow.contains("workflow_dispatch:"));
    assert!(workflow.contains("actions/upload-artifact@"));
    for line in workflow.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            continue;
        }
        assert!(
            !trimmed.starts_with("push:"),
            "unexpected active push trigger in chaos-nightly.yml: {line}"
        );
        assert!(
            !trimmed.starts_with("pull_request:"),
            "unexpected active pull_request trigger in chaos-nightly.yml: {line}"
        );
        assert!(
            !trimmed.starts_with("schedule:"),
            "unexpected active schedule trigger in chaos-nightly.yml: {line}"
        );
    }
}
