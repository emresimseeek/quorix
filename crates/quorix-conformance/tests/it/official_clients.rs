//! Official OpenSearch `3.10.1` client E2E compatibility test.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_conformance::{
    EXCEPTION_MATRIX_STATUS_CODES, JacksonStrictValidator, OFFICIAL_CLIENT_TARGET_LUCENE_VERSION,
    OFFICIAL_CLIENT_TARGET_OPENSEARCH_VERSION, OFFICIAL_CLIENTS, OfficialClientSuiteReport,
    run_official_clients_e2e_suite,
};
use serde_json::json;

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
async fn official_clients_5_sdks_full_e2e_and_exception_matrix() {
    let temp = TempDataDir::new("quorix_official_clients_e2e");
    let report = run_official_clients_e2e_suite(temp.path()).await;
    let md = report.to_markdown();

    assert_eq!(
        report.target_opensearch_version,
        OFFICIAL_CLIENT_TARGET_OPENSEARCH_VERSION
    );
    assert_eq!(
        report.target_lucene_version,
        OFFICIAL_CLIENT_TARGET_LUCENE_VERSION
    );
    assert_eq!(report.clients_total, OFFICIAL_CLIENTS.len(), "{md}");
    assert_eq!(report.clients_passed, 5, "{md}");
    assert_eq!(report.failed_checks, 0, "{md}");
    assert!(report.jackson_strict_ok, "{md}");
    assert!(report.jackson_objects_validated > 50, "{md}");
    assert!(report.exception_matrix_ok, "{md}");
    assert_eq!(
        report.exception_matrix.len(),
        OFFICIAL_CLIENTS.len() * EXCEPTION_MATRIX_STATUS_CODES.len(),
        "{md}"
    );
    assert!(report.is_all_passed(), "{md}");

    let json = report.to_json_pretty();
    let roundtrip: OfficialClientSuiteReport =
        serde_json::from_str(&json).expect("deserialize OfficialClientSuiteReport JSON");
    assert_eq!(roundtrip, report);
    assert!(md.contains("Official OpenSearch Clients E2E Report"));
}

#[test]
fn jackson_strict_validator_rejects_unknown_properties() {
    let mut validator = JacksonStrictValidator::new();
    let payload = json!({
        "name": "node-1",
        "cluster_name": "quorix",
        "cluster_uuid": "uuid-1",
        "tagline": "The OpenSearch Project",
        "unexpected_extra_field": true,
        "version": {
            "distribution": "opensearch",
            "number": "3.10.1",
            "lucene_version": "10.6.0",
            "build_snapshot": false
        }
    });
    validator.validate_root_info("root", &payload);
    assert!(!validator.is_ok());
    assert!(
        validator
            .violations
            .iter()
            .any(|v| v.contains("unexpected_extra_field")),
        "violations: {:?}",
        validator.violations
    );
}
