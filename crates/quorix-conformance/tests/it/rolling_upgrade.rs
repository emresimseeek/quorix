//! rolling upgrade (`N -> N+1`) and disk-corruption quarantine recovery.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_conformance::{run_quarantine_recovery_verification, run_rolling_upgrade_verification};

struct TempDataDir(PathBuf);

impl TempDataDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path).expect("create temp data dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDataDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rolling_upgrade_n_to_n_plus_1_zero_downtime_and_barrier() {
    let temp = TempDataDir::new("quorix_rolling_upgrade");
    let report = run_rolling_upgrade_verification(temp.path()).await;
    assert!(
        report.is_passed(),
        "rolling upgrade report failed: {report:?}"
    );
}

#[tokio::test]
async fn disk_corruption_quarantine_and_replica_recovery() {
    let report = run_quarantine_recovery_verification().await;
    assert!(
        report.is_passed(),
        "quarantine recovery report failed: {report:?}"
    );
}
