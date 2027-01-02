//! End-to-end Core + Indices YAML conformance suite.
//!
//! Runs both `suites/core` and `suites/extended` against a live [`QuorixNode`] and enforces
//! `>= 85%` pass rate (and zero failures across bundled suites).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{ConformanceHttpClient, ConformanceRunner, SuiteFormat};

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
async fn runs_core_and_extended_yaml_suites_above_85_percent() {
    let temp = TempDataDir::new("quorix_p2_conformance");
    let cfg = NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };

    let node = QuorixNode::start(cfg).await.expect("start QuorixNode");
    let base_url = format!("http://{}", node.local_addr());
    let runner = ConformanceRunner::with_client(
        ConformanceHttpClient::new(&base_url).with_timeout(Duration::from_secs(3600)),
    );

    let p1_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("suites/core");
    let p2_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("suites/extended");

    let r1 = runner
        .run_directory(&p1_dir)
        .await
        .expect("run YAML suites");
    let r2 = runner
        .run_directory(&p2_dir)
        .await
        .expect("run YAML suites");

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("graceful shutdown");

    assert!(
        r1.is_green(),
        "conformance report had failures:\n{}",
        r1.to_markdown()
    );
    assert!(
        r2.suites.iter().any(|s| s.format == SuiteFormat::Classic),
        "expected classic suites"
    );
    assert!(
        r2.suites.iter().any(|s| s.format == SuiteFormat::Story),
        "expected story suites"
    );
    assert!(
        r2.is_green(),
        "conformance report had failures:\n{}",
        r2.to_markdown()
    );

    let total_passed = r1.summary.passed + r2.summary.passed;
    let total_failed = r1.summary.failed + r2.summary.failed;
    let executed = total_passed + total_failed;
    assert!(executed > 0, "expected executed YAML test cases");
    let pass_pct = (total_passed as f64 / executed as f64) * 100.0;
    assert!(
        pass_pct >= 85.0,
        "Core + Indices YAML pass rate {pass_pct:.2}% < 85.0%"
    );
    assert_eq!(total_failed, 0);
    assert_eq!(r2.inventory.core_implemented, 85);
    assert_eq!(r2.inventory.core_total, 85);
    assert!(
        r2.inventory.implemented_routes > 85,
        "expected inventory > 85 routes, got {}",
        r2.inventory.implemented_routes
    );
    println!(
        "core and extended YAML conformance: {total_passed}/{executed} passed ({pass_pct:.1}%), routes {}/{} ({:.1}%)",
        r2.inventory.implemented_routes,
        r2.inventory.total_routes,
        r2.inventory.overall_coverage_percent()
    );
}
