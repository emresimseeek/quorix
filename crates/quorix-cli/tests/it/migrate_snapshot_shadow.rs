//! End-to-end tests for `quorix migrate shadow-diff`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::{
    HttpClientConfig, MigrateHttpClient, NodeConfig, QuorixNode, ShadowDiffArgs, ShadowQuery,
    run_shadow_diff_with_clients,
};
use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_quorix");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-snapshot-shadow-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

async fn start_node(label: &str) -> (QuorixNode, TempDir, String, MigrateHttpClient) {
    let tmp = TempDir::new(label);
    let cfg = NodeConfig {
        cluster_name: format!("{label}-cluster"),
        node_name: format!("{label}-1"),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![tmp.path.clone()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg)
        .await
        .expect("start ephemeral QuorixNode");
    let url = format!("http://{}", node.local_addr());
    let client = MigrateHttpClient::new(HttpClientConfig::new(&url)).expect("http client");
    (node, tmp, url, client)
}

async fn must_put(client: &MigrateHttpClient, path: &str, body: &Value) {
    let (status, resp) = client.put_json(path, body).await.expect("PUT request");
    assert!(
        status.is_success(),
        "PUT {path} failed: HTTP {status}: {resp}"
    );
}

async fn must_post(client: &MigrateHttpClient, path: &str, body: &Value) {
    let (status, resp) = client.post_json(path, body).await.expect("POST request");
    assert!(
        status.is_success(),
        "POST {path} failed: HTTP {status}: {resp}"
    );
}

async fn must_bulk(client: &MigrateHttpClient, index: &str, docs: &[(String, Value)]) {
    let mut ndjson = String::new();
    for (id, source) in docs {
        ndjson.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":{}}}}}\n",
            serde_json::to_string(id).expect("id json")
        ));
        ndjson.push_str(&serde_json::to_string(source).expect("source json"));
        ndjson.push('\n');
    }
    let (status, resp) = client
        .post_ndjson("/_bulk", ndjson.as_bytes())
        .await
        .expect("bulk request");
    assert!(
        status.is_success(),
        "POST /_bulk failed: HTTP {status}: {resp}"
    );
    assert_eq!(resp["errors"], false, "bulk errors: {resp}");
}

async fn refresh(client: &MigrateHttpClient, index: &str) {
    must_post(client, &format!("/{index}/_refresh"), &json!({})).await;
}

async fn run_cli(args: Vec<String>) -> std::process::Output {
    tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args(&args)
            .output()
            .expect("run quorix binary")
    })
    .await
    .expect("join cli")
}

fn s(v: &str) -> String {
    v.to_owned()
}

async fn seed_products(client: &MigrateHttpClient) {
    must_put(
        client,
        "/products",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "category": { "type": "keyword" },
                    "rank": { "type": "integer" }
                }
            }
        }),
    )
    .await;
    let docs: Vec<(String, Value)> = (0..20u32)
        .map(|i| {
            (
                format!("doc-{i:02}"),
                json!({
                    "title": format!("{} product {i} quorix shadow", if i % 2 == 0 { "alpha" } else { "beta" }),
                    "category": if i % 3 == 0 { "books" } else { "games" },
                    "rank": i
                }),
            )
        })
        .collect();
    must_bulk(client, "products", &docs).await;
    refresh(client, "products").await;
}

fn shadow_queries_file(tmp: &TempDir) -> PathBuf {
    let path = tmp.path().join("queries.ndjson");
    let lines = [
        json!({
            "name": "all",
            "index": "products",
            "body": { "size": 10, "query": { "match_all": {} }, "sort": [{ "rank": "asc" }] }
        }),
        json!({
            "name": "alpha",
            "index": "products",
            "body": { "size": 10, "query": { "match": { "title": "alpha" } }, "sort": [{ "rank": "asc" }] }
        }),
        json!({
            "name": "books",
            "index": "products",
            "body": { "size": 10, "query": { "term": { "category": "books" } }, "sort": [{ "rank": "asc" }] }
        }),
        json!({
            "name": "range",
            "index": "products",
            "body": { "size": 10, "query": { "range": { "rank": { "gte": 5 } } }, "sort": [{ "rank": "asc" }] }
        }),
    ];
    let content = lines
        .iter()
        .map(|v| serde_json::to_string(v).expect("query line"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, content).expect("write queries file");
    path
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shadow_diff_reports_parity_and_detects_mutated_target() {
    let (source_node, _source_tmp, source_url, source_client) = start_node("shadow-source").await;
    let (target_node, _target_tmp, target_url, target_client) = start_node("shadow-target").await;
    seed_products(&source_client).await;
    seed_products(&target_client).await;
    let tmp = TempDir::new("shadow-queries");
    let queries_path = shadow_queries_file(&tmp);

    // 1. Identical corpora -> exact hit-count parity and Kendall tau = 1.0.
    let identical_out = run_cli(vec![
        s("migrate"),
        s("shadow-diff"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--queries"),
        queries_path.display().to_string(),
        s("--sample-rate"),
        s("1.0"),
        s("--concurrency"),
        s("4"),
        s("--seed"),
        s("11"),
        s("--json"),
    ])
    .await;
    assert_eq!(
        identical_out.status.code(),
        Some(0),
        "shadow-diff failed: stdout={} stderr={}",
        String::from_utf8_lossy(&identical_out.stdout),
        String::from_utf8_lossy(&identical_out.stderr)
    );
    let identical: Value =
        serde_json::from_slice(&identical_out.stdout).expect("parse shadow-diff json");
    assert_eq!(identical["passed"], true);
    assert_eq!(identical["executed_queries"], 4);
    assert_eq!(identical["exact_hit_count_matches"], 4);
    assert_eq!(identical["max_hit_delta"], 0);
    assert_eq!(identical["exact_top10_match_rate"], 1.0);
    assert_eq!(identical["kendall_tau"], 1.0);
    assert_eq!(identical["source_errors"], 0);
    assert_eq!(identical["target_errors"], 0);
    for cluster in ["source", "target"] {
        let latency = &identical["latency"][cluster];
        for key in ["p50", "p95", "p99", "max"] {
            assert!(
                latency[key].as_f64().is_some_and(|v| v >= 0.0),
                "missing latency {cluster}.{key}: {latency}"
            );
        }
        assert!(latency["max"].as_f64().unwrap() >= latency["p99"].as_f64().unwrap());
        assert!(latency["p99"].as_f64().unwrap() >= latency["p95"].as_f64().unwrap());
        assert!(latency["p95"].as_f64().unwrap() >= latency["p50"].as_f64().unwrap());
    }

    // 2. Mutate target corpus (delete a top-ranked doc) -> hit delta + Kendall tau < 1.0.
    let (del_status, del_resp) = target_client
        .delete_json("/products/_doc/doc-00", None)
        .await
        .expect("delete target doc");
    assert!(
        del_status.is_success(),
        "delete failed: HTTP {del_status}: {del_resp}"
    );
    refresh(&target_client, "products").await;

    let mutated_out = run_cli(vec![
        s("migrate"),
        s("shadow-diff"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--queries"),
        queries_path.display().to_string(),
        s("--sample-rate"),
        s("1.0"),
        s("--concurrency"),
        s("4"),
        s("--seed"),
        s("11"),
        s("--json"),
    ])
    .await;
    assert_eq!(
        mutated_out.status.code(),
        Some(2),
        "mutated target should fail shadow-diff: stdout={}",
        String::from_utf8_lossy(&mutated_out.stdout)
    );
    let mutated: Value =
        serde_json::from_slice(&mutated_out.stdout).expect("parse mutated shadow-diff json");
    assert_eq!(mutated["passed"], false);
    assert_eq!(mutated["all_matched"], false);
    assert!(
        mutated["hit_counts"]["hit_count_mismatches"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(mutated["max_hit_delta"].as_u64().unwrap() >= 1);
    assert!(mutated["kendall_tau"].as_f64().unwrap() < 1.0);
    assert!(mutated["exact_top10_match_rate"].as_f64().unwrap() < 1.0);
    assert!(mutated["mismatch_count"].as_u64().unwrap() > 0);
    assert!(!mutated["mismatches"].as_array().unwrap().is_empty());

    // 3. Invalid sample rate is rejected cleanly with exit code 2.
    let invalid_out = run_cli(vec![
        s("migrate"),
        s("shadow-diff"),
        s("--source"),
        source_url,
        s("--target"),
        target_url,
        s("--queries"),
        queries_path.display().to_string(),
        s("--sample-rate"),
        s("0.001"),
    ])
    .await;
    assert_eq!(invalid_out.status.code(), Some(2));

    source_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown shadow source node");
    target_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown shadow target node");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shadow_diff_replays_ten_thousand_queries_with_latency_and_kendall_reporting() {
    let (source_node, _source_tmp, source_url, source_client) = start_node("bulk-source").await;
    let (target_node, _target_tmp, target_url, target_client) = start_node("bulk-target").await;
    seed_products(&source_client).await;
    seed_products(&target_client).await;

    let templates = [
        json!({ "size": 5, "query": { "match_all": {} }, "sort": [{ "rank": "asc" }] }),
        json!({ "size": 5, "query": { "term": { "category": "books" } }, "sort": [{ "rank": "asc" }] }),
        json!({ "size": 5, "query": { "match": { "title": "alpha" } }, "sort": [{ "rank": "asc" }] }),
    ];
    let mut queries = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        queries.push(ShadowQuery {
            name: format!("q-{i}"),
            index: "products".to_owned(),
            path: Some("/products/_search".to_owned()),
            body: templates[i % templates.len()].clone(),
        });
    }
    let args = ShadowDiffArgs {
        source: source_url.clone(),
        target: target_url.clone(),
        queries_path: None,
        sample_rate: 1.0,
        concurrency: 32,
        limit: None,
        seed: 99,
        source_user: None,
        target_user: None,
        ca_cert: None,
        insecure: false,
        json: true,
    };
    let report = run_shadow_diff_with_clients(&source_client, &target_client, &queries, &args)
        .await
        .expect("10k shadow replay");
    assert_eq!(report.total_queries, 10_000);
    assert_eq!(report.sampled_queries, 10_000);
    assert_eq!(report.executed_queries, 10_000);
    assert_eq!(report.exact_hit_count_matches, 10_000);
    assert_eq!(report.max_hit_delta, 0);
    assert_eq!(report.source_errors, 0);
    assert_eq!(report.target_errors, 0);
    assert_eq!(report.exact_top10_match_rate, 1.0);
    assert!((report.kendall_tau - 1.0).abs() < 1e-12);
    assert!(report.passed);
    for latency in [&report.source_latency, &report.target_latency] {
        assert!(latency.p50 >= 0.0);
        assert!(latency.p95 >= latency.p50);
        assert!(latency.p99 >= latency.p95);
        assert!(latency.max >= latency.p99);
    }
    // Sampling with --limit remains deterministic and bounded.
    let limited_args = ShadowDiffArgs {
        sample_rate: 0.5,
        limit: Some(25),
        ..args
    };
    let limited =
        run_shadow_diff_with_clients(&source_client, &target_client, &queries, &limited_args)
            .await
            .expect("limited sampled shadow replay");
    assert_eq!(limited.executed_queries, 25);
    assert!(limited.sampled_queries <= 25);

    source_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown bulk source node");
    target_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown bulk target node");
}
