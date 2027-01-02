//! End-to-end tests for `quorix migrate reindex` + extended `migrate verify`
//! and `opensearch.yml` migration diagnostics.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::{
    ConfigDiagnosticKind, HttpClientConfig, MigrateHttpClient, NodeConfig, QuorixNode,
    diagnose_opensearch_config,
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
            "quorix-reindex-verify-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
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

async fn must_bulk(client: &MigrateHttpClient, ndjson: &str) {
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

async fn seed_source(client: &MigrateHttpClient) {
    // Composable index template.
    must_put(
        client,
        "/_index_template/orders-tpl",
        &json!({
            "index_patterns": ["orders-*"],
            "template": {
                "mappings": {
                    "properties": {
                        "title": { "type": "text" },
                        "rank": { "type": "integer" }
                    }
                }
            }
        }),
    )
    .await;

    // Regular index with mappings + settings.
    must_put(
        client,
        "/orders",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "title": { "type": "text" },
                    "status": { "type": "keyword" },
                    "price": { "type": "double" },
                    "rank": { "type": "integer" }
                }
            }
        }),
    )
    .await;
    must_put(
        client,
        "/logs-2026",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "message": { "type": "text" },
                    "level": { "type": "keyword" },
                    "seq": { "type": "integer" }
                }
            }
        }),
    )
    .await;
    // Dashboards saved-object index.
    must_put(
        client,
        "/.opensearch-dashboards",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": {
                "properties": {
                    "type": { "type": "keyword" },
                    "id": { "type": "keyword" },
                    "updated_at": { "type": "date" },
                    "title": { "type": "text" }
                }
            }
        }),
    )
    .await;

    // Alias.
    must_post(
        client,
        "/_aliases",
        &json!({
            "actions": [
                { "add": { "index": "orders", "alias": "orders_live" } }
            ]
        }),
    )
    .await;

    // Seed documents.
    let mut ndjson = String::new();
    for i in 0..12u32 {
        ndjson.push_str(&format!(
            "{{\"index\":{{\"_index\":\"orders\",\"_id\":\"doc-{i}\"}}}}\n\
             {{\"title\":\"order number {i} quorix migration\",\"status\":\"{}\",\"price\":{}.5,\"rank\":{i}}}\n",
            if i % 2 == 0 { "open" } else { "closed" },
            i + 1
        ));
    }
    for i in 0..5u32 {
        ndjson.push_str(&format!(
            "{{\"index\":{{\"_index\":\"logs-2026\",\"_id\":\"log-{i}\"}}}}\n\
             {{\"message\":\"log entry {i}\",\"level\":\"{}\",\"seq\":{i}}}\n",
            if i % 2 == 0 { "info" } else { "warn" }
        ));
    }
    for (i, saved_type) in ["dashboard", "visualization", "index-pattern"]
        .iter()
        .enumerate()
    {
        ndjson.push_str(&format!(
            "{{\"index\":{{\"_index\":\".opensearch-dashboards\",\"_id\":\"saved-{i}\"}}}}\n\
             {{\"type\":\"{saved_type}\",\"id\":\"saved-{i}\",\"updated_at\":\"2026-01-0{}T00:00:00Z\",\"title\":\"Saved object {i}\"}}\n",
            i + 1
        ));
    }
    must_bulk(client, &ndjson).await;

    for idx in ["orders", "logs-2026", ".opensearch-dashboards"] {
        must_post(client, &format!("/{idx}/_refresh"), &json!({})).await;
    }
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reindex_then_verify_parity_and_detect_injected_mismatches() {
    let (source_node, _source_tmp, source_url, source_client) = start_node("source").await;
    let (target_node, _target_tmp, target_url, target_client) = start_node("target").await;
    seed_source(&source_client).await;

    // 1. Dry-run must not mutate target.
    let dry_out = run_cli(vec![
        s("migrate"),
        s("reindex"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--include-dashboards"),
        s("--dry-run"),
        s("--json"),
    ])
    .await;
    assert_eq!(
        dry_out.status.code(),
        Some(0),
        "dry-run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&dry_out.stdout),
        String::from_utf8_lossy(&dry_out.stderr)
    );
    let dry_report: Value =
        serde_json::from_slice(&dry_out.stdout).expect("parse dry-run reindex json");
    assert_eq!(dry_report["dry_run"], true);
    assert_eq!(dry_report["docs_copied"], 0);
    assert!(
        !target_client
            .head_exists("/orders")
            .await
            .expect("head target orders"),
        "dry-run must not create target indices"
    );

    // 2. Reindex with 2 slices and small batches, including Dashboards saved objects.
    let reindex_out = run_cli(vec![
        s("migrate"),
        s("reindex"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--slices"),
        s("2"),
        s("--batch-size"),
        s("2"),
        s("--include-dashboards"),
        s("--json"),
    ])
    .await;
    assert_eq!(
        reindex_out.status.code(),
        Some(0),
        "reindex failed: stdout={} stderr={}",
        String::from_utf8_lossy(&reindex_out.stdout),
        String::from_utf8_lossy(&reindex_out.stderr)
    );
    let reindex_report: Value =
        serde_json::from_slice(&reindex_out.stdout).expect("parse reindex json");
    assert_eq!(reindex_report["dry_run"], false);
    assert_eq!(reindex_report["docs_copied"], 20);
    assert_eq!(reindex_report["failed"], 0);
    assert_eq!(reindex_report["slices_completed"], 6);
    assert_eq!(reindex_report["total_slices"], 6);
    assert_eq!(reindex_report["meta"]["failed"], 0);
    let progress_text = String::from_utf8_lossy(&reindex_out.stderr);
    assert!(
        progress_text.contains("docs_copied="),
        "expected live progress output on stderr, got: {progress_text}"
    );
    assert!(
        progress_text.contains("slices_completed="),
        "expected slices_completed in progress output, got: {progress_text}"
    );

    // Target metadata copied: template, alias, dashboards index.
    let (st, tpl) = target_client
        .get_json("/_index_template")
        .await
        .expect("get templates");
    assert!(st.is_success());
    assert!(
        tpl.to_string().contains("orders-tpl"),
        "index template missing on target: {tpl}"
    );
    let (st, alias) = target_client
        .get_json("/orders/_alias")
        .await
        .expect("get aliases");
    assert!(st.is_success());
    assert!(
        alias.to_string().contains("orders_live"),
        "alias missing on target: {alias}"
    );
    assert!(
        target_client
            .head_exists("/.opensearch-dashboards")
            .await
            .expect("head dashboards index"),
        "dashboards index should be created on target"
    );

    // 3. Verify passes with 100% parity (including dashboards + deep checks).
    let verify_out = run_cli(vec![
        s("migrate"),
        s("verify"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--include-dashboards"),
        s("--seed"),
        s("7"),
        s("--sample-size"),
        s("100"),
        s("--json"),
    ])
    .await;
    assert_eq!(
        verify_out.status.code(),
        Some(0),
        "verify failed: stdout={} stderr={}",
        String::from_utf8_lossy(&verify_out.stdout),
        String::from_utf8_lossy(&verify_out.stderr)
    );
    let verify_report: Value =
        serde_json::from_slice(&verify_out.stdout).expect("parse verify json");
    assert_eq!(verify_report["all_matched"], true);
    assert_eq!(verify_report["index_list"]["matched"], true);
    let mapping_checks = verify_report["mapping_checks"]
        .as_array()
        .expect("mapping_checks array");
    assert_eq!(mapping_checks.len(), 3);
    assert!(mapping_checks.iter().all(|m| m["matched"] == true));
    let doc_id_checks = verify_report["doc_id_checks"]
        .as_array()
        .expect("doc_id_checks array");
    assert_eq!(doc_id_checks.len(), 3);
    assert!(doc_id_checks.iter().all(|d| d["matched"] == true));
    let hash_checks = verify_report["source_hash_checks"]
        .as_array()
        .expect("source_hash_checks array");
    assert_eq!(hash_checks.len(), 3);
    assert!(hash_checks.iter().all(|h| h["matched"] == true));
    assert!(
        hash_checks
            .iter()
            .all(|h| h["sampled"].as_u64().unwrap_or(0) > 0)
    );
    let ranking_checks = verify_report["ranking_checks"]
        .as_array()
        .expect("ranking_checks array");
    assert_eq!(ranking_checks.len(), 3);
    assert!(ranking_checks.iter().all(|r| r["matched"] == true));

    // 4. Inject a missing document on target -> non-zero exit + exact doc diagnostic.
    let (del_status, del_resp) = target_client
        .delete_json("/orders/_doc/doc-3", None)
        .await
        .expect("delete target doc");
    assert!(
        del_status.is_success(),
        "delete doc failed: HTTP {del_status}: {del_resp}"
    );
    must_post(&target_client, "/orders/_refresh", &json!({})).await;

    let missing_out = run_cli(vec![
        s("migrate"),
        s("verify"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--include-dashboards"),
        s("--seed"),
        s("7"),
        s("--sample-size"),
        s("100"),
    ])
    .await;
    assert_eq!(
        missing_out.status.code(),
        Some(2),
        "verify should fail on missing document: stdout={}",
        String::from_utf8_lossy(&missing_out.stdout)
    );
    let missing_text = String::from_utf8_lossy(&missing_out.stdout);
    assert!(
        missing_text.contains("missing document [doc-3]"),
        "expected missing doc diagnostic naming doc-3 and index, got:\n{missing_text}"
    );
    assert!(
        missing_text.contains("orders"),
        "expected diagnostic to name index [orders], got:\n{missing_text}"
    );

    // Also assert structured JSON diagnostics carry the exact doc ID and index.
    let missing_json_out = run_cli(vec![
        s("migrate"),
        s("verify"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--include-dashboards"),
        s("--seed"),
        s("7"),
        s("--sample-size"),
        s("100"),
        s("--json"),
    ])
    .await;
    assert_eq!(missing_json_out.status.code(), Some(2));
    let missing_json: Value =
        serde_json::from_slice(&missing_json_out.stdout).expect("parse missing-doc json");
    let missing_doc_entry = missing_json["doc_id_checks"]
        .as_array()
        .expect("doc_id_checks")
        .iter()
        .find(|d| d["index"] == "orders")
        .expect("orders doc id check");
    assert_eq!(missing_doc_entry["matched"], false);
    assert!(
        missing_doc_entry["missing_in_target"]
            .as_array()
            .expect("missing array")
            .iter()
            .any(|id| id == "doc-3")
    );
    let hash_entry = missing_json["source_hash_checks"]
        .as_array()
        .expect("source_hash_checks")
        .iter()
        .find(|h| h["index"] == "orders")
        .expect("orders hash check");
    assert_eq!(hash_entry["matched"], false);
    assert!(
        hash_entry["mismatches"]
            .as_array()
            .expect("mismatches")
            .iter()
            .any(|m| m["doc_id"] == "doc-3"
                && m["detail"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("missing document [doc-3]"))
    );

    // Restore parity by re-running reindex (idempotent metadata + full doc copy).
    let restore_out = run_cli(vec![
        s("migrate"),
        s("reindex"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--slices"),
        s("2"),
        s("--batch-size"),
        s("2"),
        s("--include-dashboards"),
    ])
    .await;
    assert_eq!(
        restore_out.status.code(),
        Some(0),
        "restore reindex failed: stdout={}",
        String::from_utf8_lossy(&restore_out.stdout)
    );

    // 5. Inject field-type mapping drift -> non-zero exit + exact field-type diagnostic.
    must_put(
        &source_client,
        "/orders/_mapping",
        &json!({ "properties": { "drift_field": { "type": "keyword" } } }),
    )
    .await;
    must_put(
        &target_client,
        "/orders/_mapping",
        &json!({ "properties": { "drift_field": { "type": "text" } } }),
    )
    .await;

    let drift_out = run_cli(vec![
        s("migrate"),
        s("verify"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--include-dashboards"),
        s("--seed"),
        s("7"),
        s("--sample-size"),
        s("10"),
    ])
    .await;
    assert_eq!(
        drift_out.status.code(),
        Some(2),
        "verify should fail on field-type drift: stdout={}",
        String::from_utf8_lossy(&drift_out.stdout)
    );
    let drift_text = String::from_utf8_lossy(&drift_out.stdout);
    assert!(
        drift_text.contains(
            "field-type drift on [orders] field [drift_field]: source=keyword target=text"
        ),
        "expected exact field-type drift diagnostic, got:\n{drift_text}"
    );

    let drift_json_out = run_cli(vec![
        s("migrate"),
        s("verify"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--include-dashboards"),
        s("--seed"),
        s("7"),
        s("--sample-size"),
        s("10"),
        s("--json"),
    ])
    .await;
    assert_eq!(drift_json_out.status.code(), Some(2));
    let drift_json: Value =
        serde_json::from_slice(&drift_json_out.stdout).expect("parse drift json");
    assert_eq!(drift_json["all_matched"], false);
    let orders_mapping = drift_json["mapping_checks"]
        .as_array()
        .expect("mapping_checks")
        .iter()
        .find(|m| m["index"] == "orders")
        .expect("orders mapping check");
    assert_eq!(orders_mapping["matched"], false);
    assert!(
        orders_mapping["diffs"]
            .as_array()
            .expect("diffs")
            .iter()
            .any(|d| d["field"] == "drift_field"
                && d["source_type"] == "keyword"
                && d["target_type"] == "text"
                && d["detail"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("field-type drift on [orders] field [drift_field]"))
    );

    source_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown source node");
    target_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown target node");
}

#[test]
fn opensearch_config_diagnostics_classify_keys_and_cli_json() {
    let yaml = r#"
cluster.name: legacy-os
node.name: os-node-1
node.roles: [cluster_manager, data, ingest]
path.data:
  - /var/lib/opensearch
http.port: 9200
transport.port: 9300
plugins.security.disabled: true
plugins.security.ssl.http.enabled: true
indices.query.bool.max_clause_count: 4096
bootstrap.memory_lock: true
indices.breaker.total.limit: 70%
jvm.options: "-Xms2g"
plugins.custom.unknown_setting: true
"#;
    let report = diagnose_opensearch_config(yaml).expect("diagnose opensearch.yml");
    assert_eq!(report.entries.len(), 13);
    assert_eq!(report.supported, 6);
    assert_eq!(report.mapped, 3);
    assert_eq!(report.ignored_jvm_only, 3);
    assert_eq!(report.unsupported, 1);
    let kind_of = |key: &str| {
        report
            .entries
            .iter()
            .find(|e| e.key == key)
            .unwrap_or_else(|| panic!("missing diagnostic for key [{key}]"))
            .kind
    };
    assert_eq!(kind_of("cluster.name"), ConfigDiagnosticKind::Supported);
    assert_eq!(kind_of("node.name"), ConfigDiagnosticKind::Supported);
    assert_eq!(kind_of("node.roles"), ConfigDiagnosticKind::Supported);
    assert_eq!(kind_of("path.data"), ConfigDiagnosticKind::Supported);
    assert_eq!(kind_of("http.port"), ConfigDiagnosticKind::Supported);
    assert_eq!(kind_of("transport.port"), ConfigDiagnosticKind::Supported);
    assert_eq!(
        kind_of("plugins.security.disabled"),
        ConfigDiagnosticKind::Mapped
    );
    assert_eq!(
        kind_of("plugins.security.ssl.http.enabled"),
        ConfigDiagnosticKind::Mapped
    );
    assert_eq!(
        kind_of("indices.query.bool.max_clause_count"),
        ConfigDiagnosticKind::Mapped
    );
    assert_eq!(
        kind_of("bootstrap.memory_lock"),
        ConfigDiagnosticKind::IgnoredJvmOnly
    );
    assert_eq!(
        kind_of("indices.breaker.total.limit"),
        ConfigDiagnosticKind::IgnoredJvmOnly
    );
    assert_eq!(kind_of("jvm.options"), ConfigDiagnosticKind::IgnoredJvmOnly);
    assert_eq!(
        kind_of("plugins.custom.unknown_setting"),
        ConfigDiagnosticKind::Unsupported
    );

    // CLI `--config opensearch.yml --check-config --json` must classify without crashing.
    let tmp = TempDir::new("check-config");
    let cfg_path = tmp.path.join("opensearch.yml");
    std::fs::write(&cfg_path, yaml).expect("write opensearch.yml");
    let out = Command::new(BIN)
        .args([
            "--config",
            cfg_path.to_str().expect("utf8 path"),
            "--check-config",
            "--json",
        ])
        .output()
        .expect("run --check-config");
    assert_eq!(
        out.status.code(),
        Some(0),
        "check-config failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: Value = serde_json::from_slice(&out.stdout).expect("parse check-config json");
    assert_eq!(json["supported"], 6);
    assert_eq!(json["mapped"], 3);
    assert_eq!(json["ignored_jvm_only"], 3);
    assert_eq!(json["unsupported"], 1);
    assert!(
        json["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .any(|e| e["key"] == "bootstrap.memory_lock" && e["kind"] == "ignored_jvm_only")
    );
}

async fn reindex(source: &str, target: &str, more: &[&str]) -> (Option<i32>, Value) {
    let mut args = vec![
        s("migrate"),
        s("reindex"),
        s("--source"),
        s(source),
        s("--target"),
        s(target),
        s("--json"),
    ];
    args.extend(more.iter().map(|arg| s(arg)));
    let out = run_cli(args).await;
    let report = serde_json::from_slice(&out.stdout).unwrap_or_else(|err| {
        panic!("{err}: {}", String::from_utf8_lossy(&out.stderr));
    });
    (out.status.code(), report)
}

async fn source_of(client: &MigrateHttpClient, path: &str) -> Value {
    let (status, reply) = client.get_json(path).await.expect("GET");
    assert!(status.is_success(), "{path}: {status}: {reply}");
    reply["_source"].clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reindex_copies_routing_and_runs_no_pipeline_twice() {
    let (source_node, _source_tmp, source_url, source) = start_node("routed-source").await;
    let (target_node, _target_tmp, target_url, target) = start_node("routed-target").await;

    // A template with a final pipeline, which clone-meta brings to the target before the index.
    for client in [&source, &target] {
        must_put(
            client,
            "/_ingest/pipeline/tally",
            &json!({"processors": [{"append": {"field": "tally", "value": "x"}}]}),
        )
        .await;
    }
    must_put(
        &source,
        "/_index_template/piped",
        &json!({"index_patterns": ["piped*"],
                "template": {"settings": {"index.final_pipeline": "tally"}}}),
    )
    .await;
    must_put(
        &source,
        "/piped",
        &json!({"settings": {"number_of_shards": 3, "number_of_replicas": 0}}),
    )
    .await;
    let mut bulk = String::new();
    for i in 0..60 {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_index\":\"piped\",\"_id\":\"{i}\",\"routing\":\"r{}\"}}}}\n{{\"n\":{i}}}\n",
            i % 5
        ));
    }
    // One `_id` with two routings that lie on different shards: two documents.
    for routing in ["r0", "r2"] {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_index\":\"piped\",\"_id\":\"same\",\"routing\":\"{routing}\"}}}}\n{{\"at\":\"{routing}\"}}\n"
        ));
    }
    must_bulk(&source, &bulk).await;
    must_post(&source, "/piped/_refresh", &json!({})).await;
    let (_, count) = source.get_json("/piped/_count").await.expect("count");
    let count = count["count"].as_u64().expect("count");
    must_put(
        &source,
        "/piped/_settings",
        &json!({"index.blocks.write": true}),
    )
    .await;

    let (code, report) = reindex(
        &source_url,
        &target_url,
        &["--batch-size", "7", "--slices", "2"],
    )
    .await;
    assert_eq!(code, Some(0), "{report}");
    assert_eq!(report["docs_copied"], count, "{report}");
    for (id, routing) in [("7", "r2"), ("same", "r0"), ("same", "r2"), ("59", "r4")] {
        let path = format!("/piped/_doc/{id}?routing={routing}");
        assert_eq!(
            source_of(&target, &path).await,
            source_of(&source, &path).await,
            "{path}"
        );
    }
    let (_, settings) = target
        .get_json("/piped/_settings?flat_settings=true")
        .await
        .expect("settings");
    let settings = &settings["piped"]["settings"];
    assert_eq!(settings["index.final_pipeline"], "tally", "{settings}");
    assert_eq!(settings["index.blocks.write"], "true", "{settings}");
    assert!(
        settings.get("index.default_pipeline").is_none(),
        "{settings}"
    );

    source_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
    target_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_reindex_leaves_what_the_target_has_unless_told_to_overwrite() {
    let (source_node, _source_tmp, source_url, source) = start_node("again-source").await;
    let (target_node, _target_tmp, target_url, target) = start_node("again-target").await;
    must_bulk(
        &source,
        "{\"index\":{\"_index\":\"plain\",\"_id\":\"1\"}}\n{\"v\":\"old\"}\n\
         {\"index\":{\"_index\":\"plain\",\"_id\":\"2\"}}\n{\"v\":\"old\"}\n",
    )
    .await;
    must_post(&source, "/plain/_refresh", &json!({})).await;

    // A dual write has put a newer document there.
    must_put(&target, "/plain/_doc/1", &json!({"v": "new"})).await;
    let (code, report) = reindex(&source_url, &target_url, &[]).await;
    assert_eq!(code, Some(0), "{report}");
    assert_eq!(report["docs_copied"], 1, "{report}");
    assert_eq!(report["docs_present"], 1, "{report}");
    assert_eq!(source_of(&target, "/plain/_doc/1").await["v"], "new");

    let (code, report) = reindex(&source_url, &target_url, &["--overwrite"]).await;
    assert_eq!(code, Some(0), "{report}");
    assert_eq!(report["docs_copied"], 2, "{report}");
    assert_eq!(source_of(&target, "/plain/_doc/1").await["v"], "old");

    source_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
    target_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn verify_compares_every_document_by_id_and_routing() {
    let (source_node, _source_tmp, source_url, source) = start_node("verify-source").await;
    let (target_node, _target_tmp, target_url, target) = start_node("verify-target").await;
    must_put(
        &source,
        "/many",
        &json!({"settings": {"number_of_shards": 3, "number_of_replicas": 0}}),
    )
    .await;
    // More than two pages, on three shards, which no page of 1000 divides evenly.
    let mut bulk = String::new();
    for i in 0..2500 {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_index\":\"many\",\"_id\":\"{i}\"}}}}\n{{\"n\":{i}}}\n"
        ));
    }
    bulk.push_str(
        "{\"index\":{\"_index\":\"many\",\"_id\":\"routed\",\"routing\":\"r0\"}}\n{\"n\":-1}\n",
    );
    must_bulk(&source, &bulk).await;
    must_post(&source, "/many/_refresh", &json!({})).await;
    let (code, report) = reindex(&source_url, &target_url, &[]).await;
    assert_eq!(code, Some(0), "{report}");

    let verify = async || {
        let out = run_cli(vec![
            s("migrate"),
            s("verify"),
            s("--source"),
            source_url.clone(),
            s("--target"),
            target_url.clone(),
            s("--json"),
        ])
        .await;
        let report: Value = serde_json::from_slice(&out.stdout).expect("verify report");
        (out.status.code(), report)
    };
    let (code, report) = verify().await;
    assert_eq!(code, Some(0), "{report}");
    assert_eq!(report["source_hash_checks"][0]["sampled"], 2501, "{report}");

    for (method, path, body) in [
        ("delete", "/many/_doc/7", json!(null)),
        ("put", "/many/_doc/8", json!({"n": 80})),
        ("put", "/many/_doc/extra", json!({"n": 1})),
        ("delete", "/many/_doc/routed?routing=r0", json!(null)),
        ("put", "/many/_doc/routed?routing=r2", json!({"n": -1})),
    ] {
        let (status, reply) = if method == "put" {
            target.put_json(path, &body).await.expect("write")
        } else {
            target.delete_json(path, None).await.expect("delete")
        };
        assert!(status.is_success(), "{path}: {reply}");
    }
    must_post(&target, "/many/_refresh", &json!({})).await;
    let (code, report) = verify().await;
    assert_eq!(code, Some(2), "{report}");
    let ids = &report["doc_id_checks"][0];
    assert_eq!(
        ids["missing_in_target"],
        json!(["7", "routed (routing r0)"]),
        "{ids}"
    );
    assert_eq!(
        ids["extra_in_target"],
        json!(["extra", "routed (routing r2)"]),
        "{ids}"
    );
    let named = report["source_hash_checks"][0]["mismatches"].to_string();
    assert!(
        named.contains("source hash mismatch for document [8]"),
        "{named}"
    );

    source_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
    target_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_migration_brings_what_is_hidden_or_built_on_and_names_what_it_leaves() {
    let (source_node, _source_tmp, source_url, source) = start_node("parts-source").await;
    let (target_node, _target_tmp, target_url, target) = start_node("parts-target").await;
    for (path, body) in [
        (
            "/_ingest/pipeline/stamp",
            json!({"processors": [{"set": {"field": "a", "value": 1}}]}),
        ),
        (
            "/_component_template/part",
            json!({"template": {"mappings": {"properties": {"a": {"type": "integer"}}}}}),
        ),
        (
            "/_index_template/built",
            json!({"index_patterns": ["built-*"], "composed_of": ["part"]}),
        ),
        (
            "/_template/old",
            json!({"index_patterns": ["old-*"], "settings": {"number_of_replicas": 0}}),
        ),
        (
            "/_index_template/events",
            json!({"index_patterns": ["events*"], "data_stream": {}}),
        ),
        (
            "/hidden",
            json!({"settings": {"index.hidden": true, "number_of_replicas": 0},
                   "aliases": {"of-hidden": {}}}),
        ),
        (
            "/shut",
            json!({"settings": {"number_of_replicas": 0}, "aliases": {"of-shut": {}}}),
        ),
        (
            "/equal",
            json!({"settings": {"number_of_replicas": 0}, "aliases": {"of-equal": {}},
                   "mappings": {"properties": {"m": {"type": "integer"}}}}),
        ),
    ] {
        must_put(&source, path, &body).await;
    }
    must_put(&source, "/hidden/_doc/1", &json!({"x": 1})).await;
    let mut bulk = String::new();
    for i in 0..30 {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_index\":\"equal\",\"_id\":\"{i}\"}}}}\n{{\"m\":1}}\n"
        ));
    }
    must_bulk(&source, &bulk).await;
    must_post(
        &source,
        "/events/_doc",
        &json!({"@timestamp": "2027-01-01T00:00:00Z"}),
    )
    .await;
    for index in ["hidden", "equal", "events"] {
        must_post(&source, &format!("/{index}/_refresh"), &json!({})).await;
    }
    must_post(&source, "/shut/_close", &json!({})).await;

    // The stream and the closed index are left behind, and the run says so.
    let (code, report) = reindex(&source_url, &target_url, &[]).await;
    assert_eq!(code, Some(2), "{report}");
    let operations = report["meta"]["operations"].as_array().expect("operations");
    let left: Vec<(&str, &str)> = operations
        .iter()
        .filter(|op| op["action"] == "not_copied")
        .map(|op| {
            (
                op["kind"].as_str().expect("kind"),
                op["name"].as_str().expect("name"),
            )
        })
        .collect();
    assert_eq!(
        left,
        [("index", "shut"), ("data_stream", "events")],
        "{report}"
    );
    assert!(
        operations.iter().all(|op| op["action"] != "failed"),
        "{report}"
    );
    assert_eq!(report["failed"], 0, "{report}");
    for path in [
        "/_ingest/pipeline/stamp",
        "/_component_template/part",
        "/_index_template/built",
        "/_template/old",
        "/hidden/_doc/1",
        "/of-hidden/_count",
        "/of-equal/_count",
    ] {
        let (status, reply) = target.get_json(path).await.expect("GET");
        assert!(status.is_success(), "{path}: {status}: {reply}");
    }

    // The cutover gate names the same two.
    for (flags, named) in [
        (vec![], vec!["index [shut]", "data stream [events]"]),
        (vec!["--skip-data-streams"], vec!["index [shut]"]),
    ] {
        let mut args = vec![
            s("migrate"),
            s("verify"),
            s("--source"),
            source_url.clone(),
            s("--target"),
            target_url.clone(),
            s("--json"),
        ];
        args.extend(flags.iter().map(|flag| s(flag)));
        let out = run_cli(args).await;
        let report: Value = serde_json::from_slice(&out.stdout).expect("verify report");
        assert_eq!(out.status.code(), Some(2), "{report}");
        let left = report["not_migrated"].as_array().expect("not_migrated");
        assert_eq!(left.len(), named.len(), "{report}");
        for (line, name) in left.iter().zip(named) {
            assert!(line.as_str().expect("line").contains(name), "{report}");
        }
    }

    // Left on purpose, and the closed index not asked for: nothing is wrong, and verify agrees.
    let (code, report) = reindex(
        &source_url,
        &target_url,
        &["--skip-data-streams", "--indices", "equal,hidden"],
    )
    .await;
    assert_eq!(code, Some(0), "{report}");
    let out = run_cli(vec![
        s("migrate"),
        s("verify"),
        s("--source"),
        source_url.clone(),
        s("--target"),
        target_url.clone(),
        s("--indices"),
        s("equal,hidden"),
        s("--json"),
    ])
    .await;
    let report: Value = serde_json::from_slice(&out.stdout).expect("verify report");
    assert_eq!(out.status.code(), Some(0), "{report}");
    assert_eq!(
        report["source_hash_checks"]
            .as_array()
            .expect("checks")
            .len(),
        2,
        "{report}"
    );

    source_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
    target_node
        .shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}
