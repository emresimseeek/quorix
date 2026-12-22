//! Fluent Bit, Logstash, OpenSearch Data Prepper, and Grafana E2E conformance test.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_conformance::{
    SHIPPER_PIPELINES, SHIPPERS_TARGET_LUCENE_VERSION, SHIPPERS_TARGET_OPENSEARCH_VERSION,
    ShippersE2eReport, run_shippers_e2e_suite,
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
async fn shippers_and_grafana_4_pipelines_full_e2e() {
    let temp = TempDataDir::new("quorix_shippers_e2e");
    let report = run_shippers_e2e_suite(temp.path()).await;
    let md = report.to_markdown();

    assert_eq!(
        report.target_opensearch_version,
        SHIPPERS_TARGET_OPENSEARCH_VERSION
    );
    assert_eq!(report.target_lucene_version, SHIPPERS_TARGET_LUCENE_VERSION);
    assert_eq!(report.pipelines_total, SHIPPER_PIPELINES.len(), "{md}");
    assert_eq!(report.pipelines_passed, 4, "{md}");
    assert_eq!(report.total_events_emitted, 320, "{md}");
    assert_eq!(
        report.total_events_searchable, report.total_events_emitted,
        "{md}"
    );
    assert_eq!(report.dropped_events, 0, "{md}");
    assert_eq!(report.ingest_retries, 0, "{md}");
    assert_eq!(report.grafana_panels_passed, 5, "{md}");
    assert_eq!(report.failed_checks, 0, "{md}");
    assert!(report.is_all_passed(), "{md}");

    let json = report.to_json_pretty();
    let roundtrip: ShippersE2eReport =
        serde_json::from_str(&json).expect("deserialize ShippersE2eReport JSON");
    assert_eq!(roundtrip, report);
    assert!(md.contains("Shippers & Grafana E2E Report"));
}
