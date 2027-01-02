//! CI regression lock for all 329 `opensearch-api-specification` YAML stories and
//! the combined `743/743` parity scorecard.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{
    Combined743Scorecard, SPEC_STORIES_329_CATALOG, StoryExecutionMode, run_rest_api_spec_414,
    run_spec_stories_329,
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

async fn start_node(prefix: &str) -> (TempDataDir, QuorixNode, String) {
    let temp = TempDataDir::new(prefix);
    let cfg = NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg).await.expect("start QuorixNode");
    let base_url = format!("http://{}", node.local_addr());
    (temp, node, base_url)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn spec_stories_329_all_pass_100_percent() {
    assert_eq!(SPEC_STORIES_329_CATALOG.len(), 329);

    let (_temp, node, base_url) = start_node("quorix_story329_full").await;

    let report = run_spec_stories_329(&base_url)
        .await
        .expect("run 329 spec stories");

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("graceful shutdown");

    assert_eq!(report.mode, StoryExecutionMode::BundledCatalog329);
    assert_eq!(report.total_stories, 329);
    assert_eq!(
        report.passed_stories,
        329,
        "expected 329/329 passing stories:\n{}",
        report.to_markdown()
    );
    assert_eq!(report.failed_stories, 0);
    assert_eq!(report.skipped_stories, 0);
    assert_eq!(report.unapproved_exclusions, 0);
    assert!((report.pass_rate_pct - 100.0).abs() < f64::EPSILON);
    assert!(report.is_100_percent());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn combined_743_of_743_parity_scorecard() {
    let (_temp, node, base_url) = start_node("quorix_combined_743").await;

    let rest_report = run_rest_api_spec_414(&base_url)
        .await
        .expect("run rest-api-spec 414");
    let stories_report = run_spec_stories_329(&base_url)
        .await
        .expect("run spec stories 329");

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("graceful shutdown");

    let scorecard = Combined743Scorecard::from_reports(rest_report, stories_report);

    assert_eq!(scorecard.rest_api_spec_total, 414);
    assert_eq!(scorecard.rest_api_spec_passed, 414);
    assert_eq!(scorecard.spec_stories_total, 329);
    assert_eq!(scorecard.spec_stories_passed, 329);
    assert_eq!(scorecard.total, 743);
    assert_eq!(
        scorecard.passed,
        743,
        "expected 743/743 combined parity:\n{}",
        scorecard.to_markdown()
    );
    assert_eq!(scorecard.failed, 0);
    assert_eq!(scorecard.unapproved_exclusions, 0);
    assert!((scorecard.pass_rate_pct - 100.0).abs() < f64::EPSILON);
    assert!(scorecard.is_100_percent());

    let json = scorecard.to_json().expect("serialize combined scorecard");
    let decoded: Combined743Scorecard =
        serde_json::from_str(&json).expect("round-trip combined scorecard JSON");
    assert_eq!(decoded.total, 743);
    assert_eq!(decoded.passed, 743);
    assert_eq!(decoded.failed, 0);
    assert_eq!(decoded.unapproved_exclusions, 0);

    let md = scorecard.to_markdown();
    assert!(md.contains("Quorix OpenSearch 3.10.1 Parity Scorecard (743/743)"));
    assert!(
        md.contains("| **Combined Total** | **743** | **0** | **0** | **743** | **100.00%** |")
    );
}
