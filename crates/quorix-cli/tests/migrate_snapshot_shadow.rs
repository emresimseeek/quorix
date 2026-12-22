//! End-to-end tests for `quorix migrate snapshot-import` + `quorix migrate shadow-diff`.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::{
    HttpClientConfig, MigrateHttpClient, NodeConfig, QuorixNode, ShadowDiffArgs, ShadowQuery,
    run_shadow_diff_with_clients, run_snapshot_import_with_store,
};
use quorix_common::SimClock;
use quorix_http::{ContentEncoding, compress_response_body};
use quorix_storage::{PutCasMode, QuorixObjectStore, SimObjectStore};
use serde_json::{Value, json};
use xxhash_rust::xxh3::xxh3_64;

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

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local_addr").port()
}

async fn start_node(label: &str) -> (QuorixNode, TempDir, String, MigrateHttpClient) {
    let tmp = TempDir::new(label);
    let port = free_port();
    let cfg = NodeConfig {
        cluster_name: format!("{label}-cluster"),
        node_name: format!("{label}-1"),
        network_host: "127.0.0.1".to_owned(),
        http_port: port,
        path_data: vec![tmp.path.clone()],
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg)
        .await
        .expect("start ephemeral QuorixNode");
    let url = format!("http://127.0.0.1:{port}");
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

#[derive(Clone, Copy)]
enum BlobEncoding {
    Ndjson,
    JsonArrayGzip,
    Chunked,
}

struct SnapshotIndexFixture {
    name: &'static str,
    uuid: &'static str,
    settings: Value,
    mappings: Value,
    aliases: Value,
    docs: Vec<(String, Value)>,
    encoding: BlobEncoding,
}

fn multi_index_snapshot_fixture() -> Vec<SnapshotIndexFixture> {
    let orders_docs = (0..12u32)
        .map(|i| {
            (
                format!("order-{i}"),
                json!({
                    "title": format!("order number {i} quorix snapshot import"),
                    "status": if i % 2 == 0 { "open" } else { "closed" },
                    "price": f64::from(i) + 0.5,
                    "rank": i
                }),
            )
        })
        .collect();
    let logs_docs = (0..15u32)
        .map(|i| {
            (
                format!("log-{i}"),
                json!({
                    "message": format!("log entry {i} migration pipeline"),
                    "level": if i % 3 == 0 { "warn" } else { "info" },
                    "seq": i
                }),
            )
        })
        .collect();
    let dashboards_docs = (0..3u32)
        .map(|i| {
            let saved_type = ["dashboard", "visualization", "index-pattern"][i as usize];
            (
                format!("saved-{i}"),
                json!({
                    "type": saved_type,
                    "id": format!("saved-{i}"),
                    "updated_at": format!("2026-01-0{}T00:00:00Z", i + 1),
                    "title": format!("Saved object {i}")
                }),
            )
        })
        .collect();
    vec![
        SnapshotIndexFixture {
            name: "orders",
            uuid: "11111111-1111-1111-1111-111111111111",
            settings: json!({
                "index": {
                    "number_of_shards": "1",
                    "number_of_replicas": "0",
                    "uuid": "11111111-1111-1111-1111-111111111111",
                    "provided_name": "orders",
                    "creation_date": "1700000000000",
                    "version": { "created": "136397827" }
                }
            }),
            mappings: json!({
                "properties": {
                    "title": { "type": "text" },
                    "status": { "type": "keyword" },
                    "price": { "type": "double" },
                    "rank": { "type": "integer" }
                }
            }),
            aliases: json!({
                "orders_live": {}
            }),
            docs: orders_docs,
            encoding: BlobEncoding::Ndjson,
        },
        SnapshotIndexFixture {
            name: "logs-2026",
            uuid: "22222222-2222-2222-2222-222222222222",
            settings: json!({
                "index": {
                    "number_of_shards": "1",
                    "number_of_replicas": "0",
                    "provided_name": "logs-2026"
                }
            }),
            mappings: json!({
                "properties": {
                    "message": { "type": "text" },
                    "level": { "type": "keyword" },
                    "seq": { "type": "integer" }
                }
            }),
            aliases: json!({}),
            docs: logs_docs,
            encoding: BlobEncoding::JsonArrayGzip,
        },
        SnapshotIndexFixture {
            name: ".opensearch-dashboards",
            uuid: "33333333-3333-3333-3333-333333333333",
            settings: json!({
                "index": {
                    "number_of_shards": "1",
                    "number_of_replicas": "0",
                    "provided_name": ".opensearch-dashboards"
                }
            }),
            mappings: json!({
                "properties": {
                    "type": { "type": "keyword" },
                    "id": { "type": "keyword" },
                    "updated_at": { "type": "date" },
                    "title": { "type": "text" }
                }
            }),
            aliases: json!({}),
            docs: dashboards_docs,
            encoding: BlobEncoding::Chunked,
        },
    ]
}

fn encode_blob(docs: &[(String, Value)], encoding: BlobEncoding) -> Vec<u8> {
    match encoding {
        BlobEncoding::Ndjson => {
            let mut out = String::new();
            for (id, source) in docs {
                out.push_str(
                    &serde_json::to_string(&json!({ "_id": id, "_source": source }))
                        .expect("ndjson doc"),
                );
                out.push('\n');
            }
            out.into_bytes()
        }
        BlobEncoding::JsonArrayGzip => {
            let array: Vec<Value> = docs
                .iter()
                .map(|(id, source)| json!({ "_id": id, "_source": source }))
                .collect();
            let plain = serde_json::to_vec(&array).expect("json array");
            compress_response_body(ContentEncoding::Gzip, &plain).expect("gzip blob")
        }
        BlobEncoding::Chunked => {
            let mut plain = String::new();
            for (id, source) in docs {
                plain.push_str(
                    &serde_json::to_string(&json!({ "_id": id, "_source": source }))
                        .expect("chunked doc"),
                );
                plain.push('\n');
            }
            let bytes = plain.into_bytes();
            let mut out = Vec::new();
            for chunk in bytes.chunks(64) {
                out.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
                out.extend_from_slice(chunk);
                out.extend_from_slice(b"\r\n");
            }
            out.extend_from_slice(b"0\r\n\r\n");
            out
        }
    }
}

fn write_snapshot_repo(
    root: &Path,
    snapshot_name: &str,
    indices: &[SnapshotIndexFixture],
) -> PathBuf {
    let repo = root.join("repo");
    std::fs::create_dir_all(&repo).expect("create repo root");
    let snapshot_uuid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";
    std::fs::write(
        repo.join("index-1"),
        serde_json::to_vec_pretty(&json!({
            "index_version": 2,
            "snapshots": [{
                "name": snapshot_name,
                "uuid": snapshot_uuid,
                "state": 1
            }]
        }))
        .expect("index json"),
    )
    .expect("write index-1");

    let mut snapshot_indices = serde_json::Map::new();
    for fixture in indices {
        let blob_rel = match fixture.encoding {
            BlobEncoding::Ndjson => format!("indices/{}/0/source.ndjson", fixture.uuid),
            BlobEncoding::JsonArrayGzip => format!("indices/{}/0/source.json.gz", fixture.uuid),
            BlobEncoding::Chunked => format!("indices/{}/0/source.ndjson.chunked", fixture.uuid),
        };
        let blob_abs = repo.join(&blob_rel);
        std::fs::create_dir_all(blob_abs.parent().expect("blob parent")).expect("blob dir");
        let blob_bytes = encode_blob(&fixture.docs, fixture.encoding);
        let checksum = format!("{:016x}", xxh3_64(&blob_bytes));
        std::fs::write(&blob_abs, &blob_bytes).expect("write blob");

        let meta_dir = repo.join("indices").join(fixture.uuid);
        std::fs::create_dir_all(&meta_dir).expect("meta dir");
        let meta = json!({
            "index_name": fixture.name,
            "index_uuid": fixture.uuid,
            "settings": fixture.settings,
            "mappings": fixture.mappings,
            "aliases": fixture.aliases
        });
        std::fs::write(
            meta_dir.join(format!("meta-{}.dat", fixture.uuid)),
            serde_json::to_vec_pretty(&meta).expect("meta json"),
        )
        .expect("write meta");

        snapshot_indices.insert(
            fixture.name.to_owned(),
            json!({
                "uuid": fixture.uuid,
                "blobs": [{
                    "path": blob_rel,
                    "xxh3": checksum
                }]
            }),
        );
    }

    let snapshot_info = json!({
        "name": snapshot_name,
        "uuid": snapshot_uuid,
        "state": "SUCCESS",
        "indices": snapshot_indices
    });
    std::fs::write(
        repo.join(format!("snap-{snapshot_uuid}.dat")),
        serde_json::to_vec_pretty(&snapshot_info).expect("snapshot json"),
    )
    .expect("write snapshot info");
    repo
}

async fn seed_reference_cluster(client: &MigrateHttpClient, indices: &[SnapshotIndexFixture]) {
    for fixture in indices {
        let mut settings = fixture.settings.clone();
        if let Some(index_obj) = settings.get_mut("index").and_then(Value::as_object_mut) {
            index_obj.remove("uuid");
            index_obj.remove("provided_name");
            index_obj.remove("creation_date");
            index_obj.remove("version");
        }
        must_put(
            client,
            &format!("/{}", fixture.name),
            &json!({
                "settings": settings,
                "mappings": fixture.mappings
            }),
        )
        .await;
        if let Some(aliases) = fixture.aliases.as_object()
            && !aliases.is_empty()
        {
            let actions: Vec<Value> = aliases
                .keys()
                .map(|alias| json!({ "add": { "index": fixture.name, "alias": alias } }))
                .collect();
            must_post(client, "/_aliases", &json!({ "actions": actions })).await;
        }
        must_bulk(client, fixture.name, &fixture.docs).await;
        refresh(client, fixture.name).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_import_then_verify_matches_reference_cluster() {
    let indices = multi_index_snapshot_fixture();
    let tmp = TempDir::new("snapshot-import");
    let repo = write_snapshot_repo(tmp.path(), "snap-e2e", &indices);

    let (reference_node, _reference_tmp, reference_url, reference_client) =
        start_node("reference").await;
    seed_reference_cluster(&reference_client, &indices).await;

    let (target_node, _target_tmp, target_url, target_client) = start_node("target").await;

    // Dry-run must not create target indices.
    let dry_out = run_cli(vec![
        s("migrate"),
        s("snapshot-import"),
        s("--repo"),
        repo.display().to_string(),
        s("--snapshot"),
        s("snap-e2e"),
        s("--target"),
        target_url.clone(),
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
        serde_json::from_slice(&dry_out.stdout).expect("parse dry-run snapshot-import json");
    assert_eq!(dry_report["dry_run"], true);
    assert_eq!(dry_report["docs_imported"], 0);
    assert_eq!(dry_report["docs_planned"], 30);
    assert!(
        !target_client
            .head_exists("/orders")
            .await
            .expect("head target orders"),
        "dry-run must not create target indices"
    );

    // Real import with small batches exercises streaming bulk + XXH3 + all blob encodings.
    let import_out = run_cli(vec![
        s("migrate"),
        s("snapshot-import"),
        s("--repo"),
        repo.display().to_string(),
        s("--snapshot"),
        s("snap-e2e"),
        s("--target"),
        target_url.clone(),
        s("--batch-size"),
        s("4"),
        s("--json"),
    ])
    .await;
    assert_eq!(
        import_out.status.code(),
        Some(0),
        "snapshot-import failed: stdout={} stderr={}",
        String::from_utf8_lossy(&import_out.stdout),
        String::from_utf8_lossy(&import_out.stderr)
    );
    let import_report: Value =
        serde_json::from_slice(&import_out.stdout).expect("parse snapshot-import json");
    assert_eq!(import_report["dry_run"], false);
    assert_eq!(import_report["docs_imported"], 30);
    assert_eq!(import_report["docs_copied"], 30);
    assert_eq!(import_report["failed"], 0);
    assert_eq!(import_report["total_indices"], 3);
    let index_results = import_report["indices"].as_array().expect("indices array");
    assert_eq!(index_results.len(), 3);
    for result in index_results {
        assert_eq!(result["failed"], 0, "index failed: {result}");
        assert_eq!(result["source_xxh3"].as_str().unwrap().len(), 16);
        let checks = result["blob_checks"].as_array().expect("blob checks");
        assert!(!checks.is_empty());
        assert!(checks.iter().all(|c| c["matched"] == true));
    }
    let progress = String::from_utf8_lossy(&import_out.stderr);
    assert!(
        progress.contains("[snapshot-import]"),
        "expected progress telemetry on stderr, got: {progress}"
    );

    // Alias recreated on target.
    let (st, alias) = target_client
        .get_json("/orders/_alias")
        .await
        .expect("get target aliases");
    assert!(st.is_success());
    assert!(
        alias.to_string().contains("orders_live"),
        "alias missing on target: {alias}"
    );

    // `migrate verify` must report 100% parity against the reference live node.
    let verify_out = run_cli(vec![
        s("migrate"),
        s("verify"),
        s("--source"),
        reference_url.clone(),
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
    assert!(
        verify_report["source_hash_checks"]
            .as_array()
            .expect("source hash checks")
            .iter()
            .all(|c| c["matched"] == true)
    );
    assert!(
        verify_report["ranking_checks"]
            .as_array()
            .expect("ranking checks")
            .iter()
            .all(|c| c["matched"] == true)
    );

    // Corrupting a blob after the manifest checksum is recorded must fail XXH3 verification.
    let corrupt_tmp = TempDir::new("corrupt");
    let corrupted_repo = write_snapshot_repo(corrupt_tmp.path(), "snap-corrupt", &indices);
    let corrupt_blob =
        corrupted_repo.join("indices/11111111-1111-1111-1111-111111111111/0/source.ndjson");
    let mut bytes = std::fs::read(&corrupt_blob).expect("read corrupt blob");
    bytes.push(b' ');
    std::fs::write(&corrupt_blob, bytes).expect("write corrupt blob");
    let corrupt_out = run_cli(vec![
        s("migrate"),
        s("snapshot-import"),
        s("--repo"),
        corrupted_repo.display().to_string(),
        s("--snapshot"),
        s("snap-corrupt"),
        s("--target"),
        target_url.clone(),
        s("--dry-run"),
        s("--json"),
    ])
    .await;
    assert_eq!(
        corrupt_out.status.code(),
        Some(2),
        "corrupted blob should fail XXH3 integrity check"
    );
    let corrupt_report: Value =
        serde_json::from_slice(&corrupt_out.stdout).expect("parse corrupt report");
    assert!(corrupt_report["failed"].as_u64().unwrap_or(0) > 0);
    assert!(
        corrupt_report["errors"]
            .as_array()
            .expect("errors")
            .iter()
            .any(|e| e.as_str().unwrap_or("").contains("XXH3 integrity mismatch"))
    );

    reference_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown reference node");
    target_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown target node");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_import_reads_sim_object_store() {
    let indices = multi_index_snapshot_fixture();
    let tmp = TempDir::new("snapshot-sim");
    let repo = write_snapshot_repo(tmp.path(), "snap-sim", &indices);
    let store = Arc::new(SimObjectStore::with_seed(
        Arc::new(SimClock::new(1_700_000_000_000)),
        42,
    ));
    // Seed SimObjectStore with every file from the deterministic repo builder.
    let mut stack = vec![repo.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let rel = path
                .strip_prefix(&repo)
                .expect("strip repo prefix")
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = std::fs::read(&path).expect("read repo file");
            store
                .put_bytes(&rel, bytes, PutCasMode::Overwrite)
                .await
                .expect("seed sim store");
        }
    }

    let (target_node, _target_tmp, target_url, target_client) = start_node("sim-target").await;
    let args = quorix_cli::SnapshotImportArgs {
        repo: "sim://snapshot".to_owned(),
        snapshot: "snap-sim".to_owned(),
        target: target_url.clone(),
        user: None,
        ca_cert: None,
        insecure: false,
        indices: None,
        batch_size: 5,
        dry_run: false,
        json: true,
    };
    let report = run_snapshot_import_with_store(store, &target_client, &args)
        .await
        .expect("import from sim object store");
    assert_eq!(report.exit_code(), 0);
    assert_eq!(report.docs_imported, 30);
    assert_eq!(report.failed, 0);
    let (st, count) = target_client
        .get_json("/orders/_count")
        .await
        .expect("count orders");
    assert!(st.is_success());
    assert_eq!(count["count"], 12);

    target_node
        .shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown sim target node");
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
