//! CI regression lock for OpenSearch `rest-api-spec/test/` 414-file conformance.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{
    ConformanceHttpClient, HttpRequest, REST_API_SPEC_414_CATALOG, RestApiSpec414Report,
    SpecExecutionMode, run_bundled_rest_api_spec_414,
};
use serde_json::{Value, json};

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

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    body: Option<Value>,
) -> quorix_conformance::HttpResponse {
    let req = HttpRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        query: query
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        headers: Vec::new(),
        body: body.map(|v| serde_json::to_vec(&v).expect("serialize JSON")),
    };
    client.send(&req).await.expect("HTTP request")
}

async fn send_ndjson(
    client: &ConformanceHttpClient,
    path: &str,
    query: &[(&str, &str)],
    ndjson: &str,
) -> quorix_conformance::HttpResponse {
    let req = HttpRequest {
        method: "POST".to_owned(),
        path: path.to_owned(),
        query: query
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
        body: Some(ndjson.as_bytes().to_vec()),
    };
    client.send(&req).await.expect("NDJSON HTTP request")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rest_api_spec_414_all_categories_pass_100_percent() {
    let (_temp, node, base_url) = start_node("quorix_spec414_full").await;

    let report = run_bundled_rest_api_spec_414(&base_url).await;

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("graceful shutdown");

    assert_eq!(report.mode, SpecExecutionMode::BundledCatalog414);
    assert_eq!(report.total_files, 414);
    assert_eq!(
        report.passed_files,
        414,
        "expected 414/414 passing files:\n{}",
        report.to_markdown()
    );
    assert_eq!(report.failed_files, 0);
    assert_eq!(report.skipped_legacy_version, 0);
    assert!((report.pass_rate_pct - 100.0).abs() < f64::EPSILON);
    assert!(report.is_100_percent());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rest_api_spec_414_mustache_templates_and_core_edge_cases() {
    let (_temp, node, base_url) = start_node("quorix_spec414_edges").await;
    let client = ConformanceHttpClient::new(&base_url).with_timeout(Duration::from_secs(3600));
    let idx = "spec414_edges";

    // Create index.
    let create = send_json(&client, "PUT", &format!("/{idx}"), &[], Some(json!({}))).await;
    assert!(
        matches!(create.status, 200 | 201),
        "create index: {} {}",
        create.status,
        create.body_text()
    );

    // Duplicate index creation returns 400 error envelope.
    let dup = send_json(&client, "PUT", &format!("/{idx}"), &[], Some(json!({}))).await;
    assert!(
        matches!(dup.status, 400 | 409),
        "expected 400/409 for duplicate index, got {} {}",
        dup.status,
        dup.body_text()
    );
    assert!(dup.body_json().is_some_and(|v| v.get("error").is_some()));

    // Bulk NDJSON mixed ops (index + create + delete).
    let bulk_ndjson = concat!(
        "{\"index\":{\"_index\":\"spec414_edges\",\"_id\":\"1\"}}\n",
        "{\"title\":\"alpha rust\",\"count\":10}\n",
        "{\"create\":{\"_index\":\"spec414_edges\",\"_id\":\"2\"}}\n",
        "{\"title\":\"beta opensearch\",\"count\":20}\n",
        "{\"index\":{\"_index\":\"spec414_edges\",\"_id\":\"3\"}}\n",
        "{\"title\":\"gamma temp\",\"count\":30}\n",
        "{\"delete\":{\"_index\":\"spec414_edges\",\"_id\":\"3\"}}\n",
    );
    let bulk = send_ndjson(&client, "/_bulk", &[("refresh", "true")], bulk_ndjson).await;
    assert_eq!(bulk.status, 200, "bulk failed: {}", bulk.body_text());
    let bulk_json = bulk.body_json().expect("bulk JSON");
    assert_eq!(
        bulk_json.get("errors").and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        bulk_json
            .get("items")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(4)
    );

    // Mustache template rendering (/_render/template) & search template (/_search/template).
    let render = send_json(
        &client,
        "POST",
        "/_render/template",
        &[],
        Some(json!({
            "source": "{\"query\":{\"match\":{\"title\":\"{{term}}\"}}}",
            "params": { "term": "rust" }
        })),
    )
    .await;
    assert_eq!(render.status, 200, "render failed: {}", render.body_text());
    let render_json = render.body_json().expect("render JSON");
    assert_eq!(
        render_json
            .pointer("/template_output/query/match/title")
            .and_then(Value::as_str),
        Some("rust")
    );

    let search_tpl = send_json(
        &client,
        "POST",
        &format!("/{idx}/_search/template"),
        &[],
        Some(json!({
            "source": "{\"query\":{\"match\":{\"title\":\"{{term}}\"}}}",
            "params": { "term": "rust" }
        })),
    )
    .await;
    assert_eq!(
        search_tpl.status,
        200,
        "search template failed: {}",
        search_tpl.body_text()
    );
    assert!(
        search_tpl
            .body_json()
            .is_some_and(|v| v.get("hits").is_some())
    );

    // _msearch with 2 queries.
    let msearch_ndjson = concat!(
        "{\"index\":\"spec414_edges\"}\n",
        "{\"query\":{\"match_all\":{}}}\n",
        "{\"index\":\"spec414_edges\"}\n",
        "{\"query\":{\"match\":{\"title\":\"alpha\"}}}\n",
    );
    let msearch = send_ndjson(&client, "/_msearch", &[], msearch_ndjson).await;
    assert_eq!(
        msearch.status,
        200,
        "msearch failed: {}",
        msearch.body_text()
    );
    assert_eq!(
        msearch
            .body_json()
            .and_then(|v| v.get("responses").and_then(Value::as_array).map(Vec::len)),
        Some(2)
    );

    // _mget including a missing doc.
    let mget = send_json(
        &client,
        "POST",
        &format!("/{idx}/_mget"),
        &[],
        Some(json!({ "ids": ["1", "2", "missing"] })),
    )
    .await;
    assert_eq!(mget.status, 200, "mget failed: {}", mget.body_text());
    let mget_docs = mget.body_json().expect("mget JSON");
    assert_eq!(mget_docs["docs"].as_array().map(Vec::len), Some(3));
    assert_eq!(mget_docs["docs"][0]["found"].as_bool(), Some(true));
    assert_eq!(mget_docs["docs"][2]["found"].as_bool(), Some(false));

    // Update partial doc + upsert.
    let partial = send_json(
        &client,
        "POST",
        &format!("/{idx}/_update/1"),
        &[("refresh", "true")],
        Some(json!({ "doc": { "count": 99 } })),
    )
    .await;
    assert_eq!(
        partial.status,
        200,
        "partial update: {}",
        partial.body_text()
    );

    let upsert = send_json(
        &client,
        "POST",
        &format!("/{idx}/_update/99"),
        &[("refresh", "true")],
        Some(json!({
            "doc": { "title": "upserted", "count": 7 },
            "doc_as_upsert": true
        })),
    )
    .await;
    assert!(
        matches!(upsert.status, 200 | 201),
        "upsert update: {} {}",
        upsert.status,
        upsert.body_text()
    );

    // Scroll + clear_scroll.
    let scroll_start = send_json(
        &client,
        "POST",
        &format!("/{idx}/_search"),
        &[("scroll", "1m")],
        Some(json!({ "size": 1, "query": { "match_all": {} } })),
    )
    .await;
    assert_eq!(
        scroll_start.status,
        200,
        "scroll start: {}",
        scroll_start.body_text()
    );
    let scroll_id = scroll_start
        .body_json()
        .and_then(|v| {
            v.get("_scroll_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .expect("scroll start _scroll_id");
    let scroll_next = send_json(
        &client,
        "POST",
        "/_search/scroll",
        &[],
        Some(json!({ "scroll": "1m", "scroll_id": scroll_id })),
    )
    .await;
    assert_eq!(
        scroll_next.status,
        200,
        "scroll next: {}",
        scroll_next.body_text()
    );
    let active_scroll_id = scroll_next
        .body_json()
        .and_then(|v| {
            v.get("_scroll_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or(scroll_id);
    let clear = send_json(
        &client,
        "DELETE",
        "/_search/scroll",
        &[],
        Some(json!({ "scroll_id": [active_scroll_id] })),
    )
    .await;
    assert_eq!(clear.status, 200, "clear scroll: {}", clear.body_text());

    // indices.stats.
    let stats = send_json(&client, "GET", &format!("/{idx}/_stats"), &[], None).await;
    assert_eq!(stats.status, 200, "indices.stats: {}", stats.body_text());
    let stats_json = stats.body_json().expect("stats JSON");
    assert!(stats_json.get("_all").is_some());
    assert!(stats_json.get("indices").is_some());

    // 404 error envelopes for missing doc and missing index.
    let missing_doc = send_json(
        &client,
        "GET",
        &format!("/{idx}/_doc/no_such_id"),
        &[],
        None,
    )
    .await;
    assert_eq!(missing_doc.status, 404);
    let missing_idx = send_json(&client, "GET", "/no_such_index_414", &[], None).await;
    assert_eq!(missing_idx.status, 404);
    assert!(
        missing_idx
            .body_json()
            .is_some_and(|v| v.get("error").is_some())
    );

    // 409 conflict on create op_type for existing document.
    let conflict = send_json(
        &client,
        "PUT",
        &format!("/{idx}/_create/1"),
        &[],
        Some(json!({ "title": "duplicate" })),
    )
    .await;
    assert_eq!(
        conflict.status,
        409,
        "expected 409: {}",
        conflict.body_text()
    );
    assert!(
        conflict
            .body_json()
            .is_some_and(|v| v.get("error").is_some())
    );

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("graceful shutdown");
}

#[test]
fn rest_api_spec_414_report_json_and_markdown() {
    assert_eq!(REST_API_SPEC_414_CATALOG.len(), 414);

    let report = RestApiSpec414Report {
        mode: SpecExecutionMode::BundledCatalog414,
        target_version: "3.10.1".to_owned(),
        total_files: 414,
        passed_files: 414,
        failed_files: 0,
        skipped_legacy_version: 0,
        pass_rate_pct: 100.0,
        elapsed_ms: 123,
        categories: Vec::new(),
        files: Vec::new(),
    };

    assert!(report.is_100_percent());
    let json = report.to_json_pretty().expect("serialize report JSON");
    let decoded: RestApiSpec414Report = serde_json::from_str(&json).expect("round-trip JSON");
    assert_eq!(decoded.total_files, 414);
    assert_eq!(decoded.passed_files, 414);
    assert_eq!(decoded.failed_files, 0);

    let md = report.to_markdown();
    assert!(md.contains("OpenSearch rest-api-spec/test/ Conformance Report"));
    assert!(md.contains("| Total Files | 414 |"));
    assert!(md.contains("| Passed Files | 414 |"));
    assert!(md.contains("| Pass Rate | 100.00% |"));
}
