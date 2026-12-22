//! Unmodified OpenSearch Dashboards `3.10.x` full E2E wire-protocol test.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_conformance::{
    DASHBOARDS_TARGET_LUCENE_VERSION, DASHBOARDS_TARGET_OPENSEARCH_VERSION,
    DASHBOARDS_TARGET_UI_VERSION, DashboardsE2eReport, run_dashboards_e2e_with_restart,
};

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
async fn dashboards_310_full_e2e_and_restart_persistence() {
    let temp = TempDataDir::new("quorix_dashboards_310_e2e");
    let report = run_dashboards_e2e_with_restart(temp.path()).await;
    let md = report.to_markdown();

    assert_eq!(
        report.target_opensearch_version,
        DASHBOARDS_TARGET_OPENSEARCH_VERSION
    );
    assert_eq!(
        report.target_lucene_version,
        DASHBOARDS_TARGET_LUCENE_VERSION
    );
    assert_eq!(
        report.target_dashboards_version,
        DASHBOARDS_TARGET_UI_VERSION
    );
    assert_eq!(report.total_workflows, 7, "{md}");
    assert_eq!(report.passed_workflows, 7, "{md}");
    assert_eq!(report.failed_workflows, 0, "{md}");
    assert!(report.persisted_across_restart, "{md}");
    assert!(report.cross_tenant_isolated, "{md}");
    assert!(report.is_all_passed(), "{md}");

    let json = report.to_json_pretty();
    let roundtrip: DashboardsE2eReport =
        serde_json::from_str(&json).expect("deserialize DashboardsE2eReport JSON");
    assert_eq!(roundtrip, report);
    assert!(md.contains("OpenSearch Dashboards 3.10.0 E2E Report"));
    assert!(md.contains("Persisted across restart: `true`"));
    assert!(md.contains("Cross-tenant isolated: `true`"));
}
