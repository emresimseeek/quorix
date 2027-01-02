//! Differential golden-diff tests.
//!
//! Offline-safe tests always run in `cargo xtask ci`:
//! - `self_differential_two_quorix_nodes`: runs `CoreGoldenSuite` side-by-side against two
//!   independent live `QuorixNode` instances, verifying 100% pass and `max_score_delta == 0.0`.
//! - `synthetic_mismatch_injection_fails_deterministically`: verifies score delta > 1e-5,
//!   `error.type` mismatch, HTTP status mismatch, and hit-order swap all fail deterministically
//!   with exact field-level unified diffs.
//!
//! Live Docker OpenSearch 3.10.1 test (`#[ignore]`):
//! - `live_docker_opensearch_3_10_1_differential_golden_suite`: connects to
//!   `QUORIX_DIFF_OPENSEARCH_URL` (default `http://127.0.0.1:19200`) and a live `QuorixNode`,
//!   asserting 100% pass and `max_score_delta < 1e-5`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{
    BM25_SCORE_TOLERANCE, CoreGoldenSuite, DEFAULT_EXTENDED_GOLDEN_INDEX, DEFAULT_GOLDEN_INDEX,
    DiffMaskConfig, DifferentialRunner, ExtendedGoldenSuite, HttpResponse, diff_http_responses,
    diff_json_responses,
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

async fn start_ephemeral_node(prefix: &str, node_name: &str) -> (QuorixNode, TempDataDir, String) {
    let temp = TempDataDir::new(prefix);
    let cfg = NodeConfig {
        node_name: node_name.to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg).await.expect("start QuorixNode");
    let url = format!("http://{}", node.local_addr());
    (node, temp, url)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn self_differential_two_quorix_nodes() {
    let (node_a, _dir_a, url_a) = start_ephemeral_node("quorix_diff_a", "quorix-diff-a").await;
    let (node_b, _dir_b, url_b) = start_ephemeral_node("quorix_diff_b", "quorix-diff-b").await;

    let scenario = CoreGoldenSuite::build(DEFAULT_GOLDEN_INDEX);
    let runner = DifferentialRunner::new(&url_a, &url_b);
    let report = runner.run(&scenario).await;

    let _ = node_a.shutdown_gracefully(Duration::from_secs(30)).await;
    let _ = node_b.shutdown_gracefully(Duration::from_secs(30)).await;

    assert!(
        report.is_green(),
        "self-differential suite failed:\n{}",
        report.to_summary_text()
    );
    assert_eq!(report.steps_failed, 0);
    assert!(
        !report.score_comparisons.is_empty(),
        "expected BM25 score comparisons to be recorded"
    );
    assert_eq!(
        report.max_score_delta, 0.0,
        "two identical Quorix nodes must have exact 0.0 BM25 delta"
    );
}

#[test]
fn synthetic_mismatch_injection_fails_deterministically() {
    let cfg = DiffMaskConfig::default();

    // (a) Synthetic BM25 score delta (2e-5 > 1e-5)
    let score_diff = diff_json_responses(
        "inject_bm25_delta",
        &json!({ "hits": { "max_score": 2.0, "hits": [{ "_id": "1", "_score": 2.0 }] } }),
        &json!({ "hits": { "max_score": 2.0, "hits": [{ "_id": "1", "_score": 2.00002 }] } }),
        &cfg,
    );
    assert!(!score_diff.mismatches.is_empty());
    assert_eq!(score_diff.mismatches[0].field_path, "$.hits.hits[0]._score");
    assert!(score_diff.max_score_delta > BM25_SCORE_TOLERANCE);
    assert!(score_diff.mismatches[0].unified_diff.contains("delta="));

    // (b) Synthetic error.type mismatch
    let err_diff = diff_json_responses(
        "inject_error_type",
        &json!({ "error": { "type": "parsing_exception", "reason": "bad" }, "status": 400 }),
        &json!({ "error": { "type": "illegal_argument_exception", "reason": "bad" }, "status": 400 }),
        &cfg,
    );
    assert_eq!(err_diff.mismatches.len(), 1);
    assert_eq!(err_diff.mismatches[0].field_path, "$.error.type");
    assert!(
        err_diff.mismatches[0]
            .unified_diff
            .contains("parsing_exception")
    );

    // (c) Synthetic HTTP status mismatch (200 vs 404)
    let status_diff = diff_http_responses(
        "inject_http_status",
        &HttpResponse {
            status: 200,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: br#"{"found":true}"#.to_vec(),
        },
        &HttpResponse {
            status: 404,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: br#"{"found":false}"#.to_vec(),
        },
        &cfg,
    );
    assert!(
        status_diff
            .mismatches
            .iter()
            .any(|m| m.field_path == "http.status")
    );

    // (d) Synthetic hit-order swap
    let order_diff = diff_json_responses(
        "inject_hit_order",
        &json!({
            "hits": {
                "hits": [
                    { "_id": "doc-1", "_score": 1.5, "_source": { "t": "a" } },
                    { "_id": "doc-2", "_score": 1.2, "_source": { "t": "b" } }
                ]
            }
        }),
        &json!({
            "hits": {
                "hits": [
                    { "_id": "doc-2", "_score": 1.5, "_source": { "t": "a" } },
                    { "_id": "doc-1", "_score": 1.2, "_source": { "t": "b" } }
                ]
            }
        }),
        &cfg,
    );
    assert!(
        order_diff
            .mismatches
            .iter()
            .any(|m| m.field_path == "$.hits.hits[0]._id")
    );
    assert!(
        order_diff
            .mismatches
            .iter()
            .any(|m| m.field_path == "$.hits.hits[1]._id")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires Docker opensearchproject/opensearch:3.10.1"]
async fn live_docker_opensearch_3_10_1_differential_golden_suite() {
    let os_url = std::env::var("QUORIX_DIFF_OPENSEARCH_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:19200".to_owned());

    let (node, _dir, qx_url) = start_ephemeral_node("quorix_diff_live", "quorix-diff-live").await;
    let scenario = CoreGoldenSuite::build(DEFAULT_GOLDEN_INDEX);
    let runner = DifferentialRunner::new(&os_url, &qx_url);
    let report = runner.run(&scenario).await;

    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;

    assert!(
        report.is_green(),
        "live OpenSearch 3.10.1 differential suite failed:\n{}",
        report.to_summary_text()
    );
    assert!(
        report.max_score_delta < BM25_SCORE_TOLERANCE,
        "BM25 max delta {} >= tolerance {}",
        report.max_score_delta,
        BM25_SCORE_TOLERANCE
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn self_differential_extended_two_quorix_nodes() {
    let (node_a, _dir_a, url_a) =
        start_ephemeral_node("quorix_p2_diff_a", "quorix-p2-diff-a").await;
    let (node_b, _dir_b, url_b) =
        start_ephemeral_node("quorix_p2_diff_b", "quorix-p2-diff-b").await;

    let scenario = ExtendedGoldenSuite::build(DEFAULT_EXTENDED_GOLDEN_INDEX);
    let runner = DifferentialRunner::new(&url_a, &url_b);
    let report = runner.run(&scenario).await;

    let _ = node_a.shutdown_gracefully(Duration::from_secs(30)).await;
    let _ = node_b.shutdown_gracefully(Duration::from_secs(30)).await;

    assert!(
        report.is_green(),
        "self-differential suite failed:\n{}",
        report.to_summary_text()
    );
    assert_eq!(report.steps_failed, 0);
    assert_eq!(report.max_score_delta, 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires Docker opensearchproject/opensearch:3.10.1"]
async fn live_docker_opensearch_3_10_1_extended_differential_golden_suite() {
    let os_url = std::env::var("QUORIX_DIFF_OPENSEARCH_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:19200".to_owned());

    let (node, _dir, qx_url) =
        start_ephemeral_node("quorix_p2_diff_live", "quorix-p2-diff-live").await;
    let scenario = ExtendedGoldenSuite::build(DEFAULT_EXTENDED_GOLDEN_INDEX);
    let runner = DifferentialRunner::new(&os_url, &qx_url);
    let report = runner.run(&scenario).await;

    let _ = node.shutdown_gracefully(Duration::from_secs(30)).await;

    assert!(
        report.is_green(),
        "live OpenSearch 3.10.1 differential suite failed:\n{}",
        report.to_summary_text()
    );
    assert!(
        report.max_score_delta < BM25_SCORE_TOLERANCE,
        "BM25 max delta {} >= tolerance {}",
        report.max_score_delta,
        BM25_SCORE_TOLERANCE
    );
}
