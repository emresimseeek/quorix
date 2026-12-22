//! End-to-end YAML conformance suite test against a live [`QuorixNode`].

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{ConformanceRunner, OFFICIAL_TOTAL_YAML_COUNT, SuiteFormat, TestStatus};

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

#[tokio::test]
async fn runs_bundled_core_yaml_suites_and_reports_results() {
    let temp = TempDataDir::new("quorix_conformance_e2e");
    let cfg = NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        ..NodeConfig::default()
    };

    let node = QuorixNode::start(cfg).await.expect("start QuorixNode");
    let addr = node.local_addr();
    let base_url = format!("http://{addr}");
    let runner = ConformanceRunner::new(&base_url);

    let suites_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("suites/core");
    let start = Instant::now();
    let report = runner
        .run_directory(&suites_dir)
        .await
        .expect("run bundled YAML suites");
    let elapsed = start.elapsed();

    // Verify both classic and story suites were executed.
    assert!(
        report
            .suites
            .iter()
            .any(|s| s.format == SuiteFormat::Classic),
        "expected classic suites"
    );
    assert!(
        report.suites.iter().any(|s| s.format == SuiteFormat::Story),
        "expected story suites"
    );
    assert!(
        report.is_green(),
        "conformance report had failures:\n{}",
        report.to_markdown()
    );
    assert_eq!(report.summary.failed, 0);
    assert_eq!(report.summary.skipped, 1, "expected 1 explicit skip test");
    assert_eq!(report.inventory.core_implemented, 85);
    assert_eq!(report.inventory.core_total, 85);
    assert_eq!(
        report.summary.official_total_yaml_files,
        OFFICIAL_TOTAL_YAML_COUNT
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "expected E2E conformance run < 10s, took {:?}",
        elapsed
    );

    // Verify JSON + Markdown reporting.
    let json = report.to_json_pretty().expect("serialize report JSON");
    assert!(json.contains("\"passed\""));
    let md = report.to_markdown();
    assert!(md.contains("Quorix Conformance Report"));
    assert!(md.contains("85 / 85"));

    // Verify deterministic failure reporting on a negative failing YAML case.
    let failing_yaml = r#"
---
"intentional mismatch":
  - do:
      info: {}
  - match:
      version.number: "99.99.99"
"#;
    let fail_res = runner
        .run_yaml_str("negative_failure.yml", failing_yaml)
        .await;
    assert_eq!(fail_res.failed, 1);
    assert_eq!(fail_res.cases[0].status, TestStatus::Failed);
    assert!(
        fail_res.cases[0]
            .message
            .as_deref()
            .is_some_and(|m| m.contains("version.number")),
        "expected failure message to cite version.number, got {:?}",
        fail_res.cases[0].message
    );

    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("graceful shutdown");
}
