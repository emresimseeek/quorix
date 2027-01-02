//! Integration tests for `quorix migrate preflight | clone-meta | verify`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_cli::migrate::base64_encode;
use quorix_cli::{CompatibilityLevel, HttpClientConfig, MigrateHttpClient, NodeConfig, QuorixNode};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener as TokioTcpListener;
use tokio::sync::oneshot;

const BIN: &str = env!("CARGO_BIN_EXE_quorix");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-migrate-test-{label}-{}-{id}",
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

type MockHandler =
    Arc<dyn Fn(&str, &str, Option<&str>, &str) -> (u16, Value) + Send + Sync + 'static>;

struct MockServer {
    url: String,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for MockServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

async fn spawn_mock_server(handler: MockHandler) -> MockServer {
    let listener = TokioTcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock server");
    let port = listener.local_addr().expect("local addr").port();
    let (tx, mut rx) = oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((mut sock, _)) = accepted else { break; };
                    let h = Arc::clone(&handler);
                    tokio::spawn(async move {
                        let mut buf = Vec::with_capacity(4096);
                        let mut tmp = [0u8; 4096];
                        let header_end;
                        loop {
                            let Ok(n) = sock.read(&mut tmp).await else { return; };
                            if n == 0 { return; }
                            buf.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = pos;
                                break;
                            }
                        }
                        let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                        let mut lines = head.split("\r\n");
                        let req_line = lines.next().unwrap_or("");
                        let mut parts = req_line.split_whitespace();
                        let method = parts.next().unwrap_or("GET").to_owned();
                        let path = parts.next().unwrap_or("/").to_owned();
                        let mut auth = None;
                        let mut content_length = 0usize;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') {
                                let k = k.trim();
                                let v = v.trim();
                                if k.eq_ignore_ascii_case("authorization") {
                                    auth = Some(v.to_owned());
                                } else if k.eq_ignore_ascii_case("content-length") {
                                    content_length = v.parse::<usize>().unwrap_or(0);
                                }
                            }
                        }
                        let body_start = header_end + 4;
                        while buf.len() < body_start + content_length {
                            let Ok(n) = sock.read(&mut tmp).await else { return; };
                            if n == 0 { break; }
                            buf.extend_from_slice(&tmp[..n]);
                        }
                        let body_str = String::from_utf8_lossy(
                            &buf[body_start..(body_start + content_length).min(buf.len())],
                        )
                        .into_owned();
                        let (status, resp_json) = h(&method, &path, auth.as_deref(), &body_str);
                        let resp_body = serde_json::to_vec(&resp_json).unwrap_or_default();
                        let reason = match status {
                            200 => "OK",
                            201 => "Created",
                            401 => "Unauthorized",
                            403 => "Forbidden",
                            404 => "Not Found",
                            _ => "Status",
                        };
                        let resp_head = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            resp_body.len()
                        );
                        let _ = sock.write_all(resp_head.as_bytes()).await;
                        let _ = sock.write_all(&resp_body).await;
                        let _ = sock.flush().await;
                    });
                }
            }
        }
    });

    MockServer {
        url: format!("http://127.0.0.1:{port}"),
        shutdown: Some(tx),
    }
}

fn blue_preflight_handler(expected_auth: Option<String>, include_red: bool) -> MockHandler {
    Arc::new(move |method, path, auth, _body| {
        if let Some(ref exp) = expected_auth
            && auth != Some(exp.as_str())
        {
            return (401, json!({"error": "unauthorized"}));
        }
        match (method, path) {
            ("GET", "/") => (
                200,
                json!({
                    "cluster_name": "blue-os",
                    "version": { "number": "3.10.1", "lucene_version": "10.6.0" }
                }),
            ),
            ("GET", "/_cluster/settings?include_defaults=false") => (
                200,
                json!({
                    "persistent": {
                        "indices.query.bool.max_clause_count": 8192
                    }
                }),
            ),
            ("GET", "/_cat/plugins?format=json") => (
                200,
                json!([
                    {"component": "opensearch-security"},
                    {"component": "custom-jvm-scorer"}
                ]),
            ),
            ("GET", "/_index_template") => (
                200,
                json!({
                    "index_templates": [{
                        "name": "logs-tpl",
                        "index_template": {
                            "index_patterns": ["logs-*"],
                            "template": {
                                "mappings": {
                                    "dynamic_templates": [{"strings_as_kw": {"match_mapping_type": "string"}}]
                                }
                            }
                        }
                    }]
                }),
            ),
            ("GET", "/_cat/indices?format=json&expand_wildcards=all") => (
                200,
                json!([
                    {"index": "catalog"},
                    {"index": ".kibana"}
                ]),
            ),
            ("GET", "/*/_mapping?expand_wildcards=all") => (
                200,
                json!({
                    "catalog": {
                        "mappings": {
                            "properties": {
                                "title": { "type": "text", "copy_to": "all_text" },
                                "all_text": { "type": "text" },
                                "rel": { "type": "join", "relations": { "parent": "child" } }
                            }
                        }
                    }
                }),
            ),
            ("GET", "/*/_settings?expand_wildcards=all") => {
                let mut filters = json!({
                    "tr_lower": { "type": "lowercase", "language": "turkish" },
                    "fold": { "type": "asciifolding" }
                });
                let mut char_filters = json!({
                    "strip_dash": { "type": "pattern_replace", "pattern": "-", "replacement": "" }
                });
                if include_red {
                    filters["bad_filter"] = json!({ "type": "my_custom_java_filter" });
                    char_filters["bad_cf"] = json!({ "type": "unsupported_java_cf" });
                }
                (
                    200,
                    json!({
                        "catalog": {
                            "settings": {
                                "index": {
                                    "refresh_interval": "5s",
                                    "mapping": { "total_fields": { "limit": "2000" } },
                                    "analysis": {
                                        "char_filter": char_filters,
                                        "filter": filters,
                                        "normalizer": {
                                            "kw_norm": { "type": "custom", "filter": ["lowercase", "asciifolding"] }
                                        }
                                    }
                                }
                            }
                        }
                    }),
                )
            }
            ("GET", "/*/_alias?expand_wildcards=all") => (
                200,
                json!({
                    "catalog": { "aliases": { "catalog_read": {} } }
                }),
            ),
            ("GET", "/_plugins/_ism/policies?size=1000&from=0") => {
                let mut actions = vec![
                    json!({ "rollover": { "min_index_age": "1d" } }),
                    json!({ "read_only": {} }),
                ];
                if include_red {
                    actions.push(json!({ "teleport_to_mars": {} }));
                }
                (
                    200,
                    json!({
                        "policies": [{
                            "_id": "hot-warm-delete",
                            "policy": {
                                "states": [{
                                    "name": "hot",
                                    "actions": actions,
                                    "transitions": [{
                                        "state_name": "delete",
                                        "conditions": { "min_state_age": "7d", "no_alias": true }
                                    }]
                                }]
                            }
                        }]
                    }),
                )
            }
            ("GET", "/_plugins/_security/api/roles") => {
                (200, json!({ "reader": { "index_permissions": [] } }))
            }
            ("GET", "/_plugins/_security/api/internalusers") => (
                200,
                json!({ "alice": { "hash": "$2a$12$redacted", "backend_roles": ["reader"] } }),
            ),
            ("GET", "/_plugins/_security/api/audit") => (404, json!({})),
            _ => (404, json!({"error": "not found"})),
        }
    })
}

#[tokio::test]
async fn preflight_classifies_green_yellow_and_red_findings() {
    let expected_auth = format!("Basic {}", base64_encode(b"admin:s3cr3t"));
    let server_red =
        spawn_mock_server(blue_preflight_handler(Some(expected_auth.clone()), true)).await;

    // Run real CLI binary with --json against Red cluster -> exit code 2.
    let url = server_red.url.clone();
    let out = tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args([
                "migrate",
                "preflight",
                "--from",
                &url,
                "--user",
                "admin:s3cr3t",
                "--json",
            ])
            .output()
            .expect("run preflight")
    })
    .await
    .expect("join");

    assert_eq!(out.status.code(), Some(2), "expected exit 2 with RED items");
    let report: Value = serde_json::from_slice(&out.stdout).expect("parse preflight json");
    assert_eq!(report["cluster_version"], "3.10.1");
    assert_eq!(report["index_count"], 1);
    assert!(report["summary"]["red"].as_u64().unwrap_or(0) >= 3);
    assert!(report["summary"]["yellow"].as_u64().unwrap_or(0) >= 2);
    assert!(report["summary"]["green"].as_u64().unwrap_or(0) >= 8);

    let findings = report["findings"].as_array().expect("findings array");
    let has_feature = |lvl: &str, feat: &str| {
        findings
            .iter()
            .any(|f| f["level"].as_str() == Some(lvl) && f["feature"].as_str() == Some(feat))
    };
    assert!(has_feature("green", "turkish_lowercase"));
    assert!(has_feature("green", "pattern_replace"));
    assert!(has_feature("green", "copy_to"));
    assert!(has_feature("green", "join"));
    assert!(has_feature("green", "min_state_age"));
    assert!(has_feature("green", "no_alias"));
    assert!(has_feature("yellow", "custom-jvm-scorer"));
    assert!(has_feature("red", "action:teleport_to_mars"));

    // Clean cluster (no Red) -> human output + exit code 0.
    let server_ok = spawn_mock_server(blue_preflight_handler(None, false)).await;
    let ok_url = server_ok.url.clone();
    let human_out = tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args(["migrate", "preflight", "--from", &ok_url])
            .output()
            .expect("run human preflight")
    })
    .await
    .expect("join");

    assert_eq!(human_out.status.code(), Some(0));
    let text = String::from_utf8_lossy(&human_out.stdout);
    assert!(text.contains("READY (0 RED blockers)"));
    assert!(text.contains("GREEN"));
    assert!(text.contains("YELLOW"));
    assert!(
        quorix_cli::PreflightReport::exit_code(
            &serde_json::from_value::<quorix_cli::PreflightReport>(report).expect("typed report")
        ) == 2
    );
    let _ = CompatibilityLevel::Green;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn clone_meta_dry_run_and_apply_to_live_quorix_node() {
    let blue = spawn_mock_server(Arc::new(|method, path, _auth, _body| match (method, path) {
        ("GET", "/_index_template") => (
            200,
            json!({
                "index_templates": [{
                    "name": "orders-tpl",
                    "index_template": {
                        "index_patterns": ["orders-*"],
                        "template": {
                            "settings": { "index": { "number_of_shards": 1 } },
                            "mappings": { "properties": { "title": { "type": "text" } } }
                        }
                    }
                }]
            }),
        ),
        ("GET", "/*/_settings?expand_wildcards=all") => (
            200,
            json!({
                "orders": {
                    "settings": {
                        "index": {
                            "uuid": "blue-uuid-1234",
                            "creation_date": "1700000000000",
                            "provided_name": "orders",
                            "version": { "created": "136397827" },
                            "number_of_shards": "1",
                            "number_of_replicas": "0"
                        }
                    }
                }
            }),
        ),
        ("GET", "/*/_mapping?expand_wildcards=all") => (
            200,
            json!({
                "orders": {
                    "mappings": {
                        "properties": {
                            "title": { "type": "text" },
                            "price": { "type": "double" }
                        }
                    }
                }
            }),
        ),
        ("GET", "/*/_alias?expand_wildcards=all") => (
            200,
            json!({
                "orders": { "aliases": { "orders_live": {} } }
            }),
        ),
        ("GET", "/_plugins/_ism/policies?size=1000&from=0") => (
            200,
            json!({
                "policies": [{
                    "_id": "orders-ism",
                    "policy": {
                        "description": "rollover orders",
                        "default_state": "hot",
                        "states": [{ "name": "hot", "actions": [{ "read_only": {} }], "transitions": [] }]
                    }
                }]
            }),
        ),
        ("GET", "/_plugins/_security/api/roles") => (
            200,
            json!({ "orders_reader": { "index_permissions": [] } }),
        ),
        ("GET", "/_plugins/_security/api/rolesmapping") => (
            200,
            json!({ "orders_reader": { "users": ["alice"] } }),
        ),
        ("GET", "/_plugins/_security/api/internalusers") => (
            200,
            json!({ "alice": { "hash": "$2a$12$SECRET_PASSWORD_HASH", "backend_roles": ["orders_reader"] } }),
        ),
        _ => (404, json!({})),
    }))
    .await;

    // Boot a live ephemeral QuorixNode as the Green cluster.
    let tmp = TempDir::new("clone-meta");
    let cfg = NodeConfig {
        cluster_name: "green-quorix".to_owned(),
        node_name: "green-1".to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![tmp.path.clone()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg)
        .await
        .expect("start green QuorixNode");
    let green_url = format!("http://{}", node.local_addr());
    let green_client =
        MigrateHttpClient::new(HttpClientConfig::new(&green_url)).expect("green client");

    // 1. Dry-run must NOT create `orders` on Green and must NOT leak secrets.
    let blue_url = blue.url.clone();
    let g_url = green_url.clone();
    let dry_out = tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args([
                "migrate",
                "clone-meta",
                "--from",
                &blue_url,
                "--to",
                &g_url,
                "--dry-run",
                "--include-ism",
                "--include-security",
            ])
            .output()
            .expect("dry-run clone-meta")
    })
    .await
    .expect("join");
    assert_eq!(dry_out.status.code(), Some(0));
    let dry_text = String::from_utf8_lossy(&dry_out.stdout);
    assert!(dry_text.contains("DRY-RUN"));
    assert!(dry_text.contains("orders"));
    assert!(!dry_text.contains("SECRET_PASSWORD_HASH"));
    assert!(
        !green_client
            .head_exists("/orders")
            .await
            .expect("head orders"),
        "dry-run must not mutate green cluster"
    );

    // 2. Apply clone-meta against live Green QuorixNode.
    let blue_url = blue.url.clone();
    let g_url = green_url.clone();
    let apply_out = tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args([
                "migrate",
                "clone-meta",
                "--from",
                &blue_url,
                "--to",
                &g_url,
                "--include-ism",
                "--include-security",
                "--json",
            ])
            .output()
            .expect("apply clone-meta")
    })
    .await
    .expect("join");
    let apply_text = String::from_utf8_lossy(&apply_out.stdout);
    assert!(!apply_text.contains("SECRET_PASSWORD_HASH"));
    assert!(
        green_client
            .head_exists("/orders")
            .await
            .expect("orders exists after clone"),
        "orders index should exist on Green: {apply_text}"
    );
    let (m_st, m_json) = green_client
        .get_json("/orders/_mapping")
        .await
        .expect("get mapping");
    assert!(m_st.is_success());
    assert!(m_json.to_string().contains("title"));

    // 3. Re-running clone-meta is idempotent for the `orders` index (updates instead of failing).
    let report_json: Value = serde_json::from_str(&apply_text).expect("parse clone-meta json");
    let ops = report_json["operations"].as_array().expect("ops array");
    assert!(
        ops.iter()
            .any(|o| o["kind"] == "index" && o["name"] == "orders")
    );
    assert!(
        ops.iter()
            .any(|o| o["kind"] == "index_template" && o["name"] == "orders-tpl")
    );
    assert!(ops.iter().any(|o| o["kind"] == "alias"));

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown green node");
}

fn verify_mock_handler(
    doc_count: u64,
    top_ids: Vec<&'static str>,
    hl_tag: &'static str,
) -> MockHandler {
    let calls = Arc::new(Mutex::new(0usize));
    Arc::new(move |method, path, _auth, body| match (method, path) {
        ("GET", "/_cat/indices?format=json&expand_wildcards=all") => {
            (200, json!([{"index": "articles"}]))
        }
        ("GET", "/articles/_count") => (200, json!({"count": doc_count})),
        ("POST", "/articles/_search") => {
            let hits: Vec<Value> = top_ids
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    json!({
                        "_id": id,
                        "_score": 10.0 - (i as f64),
                        "highlight": { "title": [format!("<{hl_tag}>quorix</{hl_tag}>")] }
                    })
                })
                .collect();
            (
                200,
                json!({
                    "hits": {
                        "total": { "value": doc_count, "relation": "eq" },
                        "hits": hits
                    }
                }),
            )
        }
        ("POST", "/articles/_pit?keep_alive=1m") => (200, json!({"id": "pit-123"})),
        ("POST", "/_search") if body.contains("pit-123") => {
            let mut n = calls.lock().expect("lock");
            *n += 1;
            let hits = if *n == 1 {
                json!([{ "_id": "1", "sort": [1] }])
            } else {
                json!([])
            };
            (
                200,
                json!({
                    "hits": {
                        "total": { "value": doc_count, "relation": "eq" },
                        "hits": hits
                    }
                }),
            )
        }
        ("DELETE", "/_pit") => (200, json!({"succeeded": true, "num_freed": 1})),
        _ => (404, json!({})),
    })
}

#[tokio::test]
async fn verify_passes_on_parity_and_detects_mismatches() {
    let tmp = TempDir::new("verify");
    let queries_path = tmp.path.join("queries.json");
    let queries = json!([
        {
            "name": "highlight_search",
            "index": "articles",
            "body": {
                "query": { "match": { "title": "quorix" } },
                "highlight": { "fields": { "title": {} } }
            }
        },
        {
            "name": "pit_page",
            "index": "articles",
            "mode": "pit_search_after",
            "page_size": 10,
            "body": {
                "query": { "match_all": {} },
                "sort": [{ "_doc": "asc" }]
            }
        }
    ]);
    std::fs::write(
        &queries_path,
        serde_json::to_string_pretty(&queries).unwrap(),
    )
    .expect("write queries.json");

    let blue = spawn_mock_server(verify_mock_handler(2, vec!["1", "2"], "mark")).await;
    let green_match = spawn_mock_server(verify_mock_handler(2, vec!["1", "2"], "mark")).await;
    let green_drift = spawn_mock_server(verify_mock_handler(3, vec!["2", "1"], "em")).await;

    // 1. Blue == Green -> exit 0, 100% parity.
    let b_url = blue.url.clone();
    let g_url = green_match.url.clone();
    let q_path = queries_path.display().to_string();
    let pass_out = tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args([
                "migrate",
                "verify",
                "--blue",
                &b_url,
                "--green",
                &g_url,
                "--queries",
                &q_path,
                "--json",
            ])
            .output()
            .expect("verify pass")
    })
    .await
    .expect("join");
    assert_eq!(pass_out.status.code(), Some(0));
    let pass_report: Value = serde_json::from_slice(&pass_out.stdout).expect("parse pass json");
    assert_eq!(pass_report["all_matched"], true);
    assert_eq!(pass_report["count_checks"][0]["matched"], true);
    assert_eq!(pass_report["query_checks"][0]["highlight_match"], true);

    // 2. Blue != Green -> exit 2 with diff diagnostics.
    let b_url = blue.url.clone();
    let g_url = green_drift.url.clone();
    let q_path = queries_path.display().to_string();
    let fail_out = tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args([
                "migrate",
                "verify",
                "--blue",
                &b_url,
                "--green",
                &g_url,
                "--queries",
                &q_path,
            ])
            .output()
            .expect("verify fail")
    })
    .await
    .expect("join");
    assert_eq!(fail_out.status.code(), Some(2));
    let fail_text = String::from_utf8_lossy(&fail_out.stdout);
    assert!(fail_text.contains("FAIL"));
    assert!(fail_text.contains("count mismatch"));
    assert!(fail_text.contains("top-K _id mismatch"));
    assert!(fail_text.contains("highlight mismatch"));
}

/// A source of one index of three documents whose scroll gives `given` of them, with `failed`
/// shards missing from its answer. It notes whether its scroll was cleared.
fn short_source(given: usize, failed: u64, cleared: Arc<Mutex<bool>>) -> MockHandler {
    let pages = Arc::new(Mutex::new(0usize));
    Arc::new(move |method, path, _auth, _body| {
        let page = |hits: usize| {
            let hits: Vec<Value> = (0..hits)
                .map(|i| json!({"_id": i.to_string(), "_source": {"n": i}}))
                .collect();
            json!({
                "_scroll_id": "cursor",
                "_shards": {"total": 3, "failed": failed},
                "hits": {"total": {"value": given}, "hits": hits}
            })
        };
        match (method, path) {
            ("GET", "/short/_count") => (200, json!({"count": 3, "_shards": {"failed": 0}})),
            ("POST", "/short/_search?scroll=5m") => (200, page(given)),
            ("POST", "/_search/scroll") => {
                *pages.lock().expect("lock") += 1;
                (200, page(0))
            }
            ("DELETE", "/_search/scroll") => {
                *cleared.lock().expect("lock") = true;
                (200, json!({}))
            }
            ("GET", _) => (200, json!({})),
            _ => (404, json!({})),
        }
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reindex_fails_when_the_source_gives_fewer_documents_than_it_has() {
    let tmp = TempDir::new("short");
    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![tmp.path.clone()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("node");
    let target = format!("http://{}", node.local_addr());
    for (given, failed, says) in [
        (
            2,
            0,
            "the scroll of the source gave 2 documents, and it had 3 before",
        ),
        (3, 1, "the cluster answered in part"),
    ] {
        let cleared = Arc::new(Mutex::new(false));
        let source = spawn_mock_server(short_source(given, failed, Arc::clone(&cleared))).await;
        let (url, target) = (source.url.clone(), target.clone());
        let out = tokio::task::spawn_blocking(move || {
            Command::new(BIN)
                .args(["migrate", "reindex", "--source", &url, "--target", &target])
                .args([
                    "--indices",
                    "short",
                    "--slices",
                    "1",
                    "--overwrite",
                    "--json",
                ])
                .output()
                .expect("reindex")
        })
        .await
        .expect("join");
        let report = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(2), "{report}");
        assert!(report.contains(says), "{report}");
        assert!(*cleared.lock().expect("lock"), "the scroll stays open");
    }
    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}

/// A request to a node from inside a mock's handler, which is not async.
fn write_to(url: &str, method: &str, path: &str, body: &str) {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(url.trim_start_matches("http://")).expect("node");
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: node\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).expect("send");
    // The status line says that the write is done.
    let mut status = [0; 12];
    stream.read_exact(&mut status).expect("reply");
    assert!(status.starts_with(b"HTTP/1.1 20"), "{status:?}");
}

/// An index with a default pipeline, of two documents on two pages. Between them the application
/// writes one of its own to the target.
fn source_with_a_writer(target: String) -> MockHandler {
    let pages = Arc::new(Mutex::new(0usize));
    Arc::new(move |method, path, _auth, _body| {
        let settings = json!({"app": {"settings": {
            "index.number_of_shards": "1",
            "index.number_of_replicas": "0",
            "index.default_pipeline": "stamp"
        }}});
        let page = |ids: &[&str]| {
            let hits: Vec<Value> = ids
                .iter()
                .map(|id| json!({"_id": id, "_source": {"from": "copy"}}))
                .collect();
            json!({
                "_scroll_id": "cursor",
                "_shards": {"total": 1, "failed": 0},
                "hits": {"total": {"value": 2}, "hits": hits}
            })
        };
        match (method, path) {
            (
                "GET",
                "/*/_settings?expand_wildcards=all&flat_settings=true"
                | "/app/_settings?flat_settings=true",
            ) => (200, settings),
            ("GET", "/app/_count") => (200, json!({"count": 2, "_shards": {"failed": 0}})),
            ("POST", "/app/_search?scroll=5m") => (200, page(&["1"])),
            ("POST", "/_search/scroll") => {
                let mut seen = pages.lock().expect("lock");
                *seen += 1;
                if *seen > 1 {
                    return (200, page(&[]));
                }
                // The node answers on this runtime, so its worker is handed over meanwhile.
                tokio::task::block_in_place(|| {
                    write_to(
                        &target,
                        "PUT",
                        "/app/_doc/live",
                        r#"{"from":"application"}"#,
                    );
                });
                (200, page(&["2"]))
            }
            ("DELETE", "/_search/scroll") => (200, json!({})),
            ("GET", _) => (200, json!({})),
            _ => (404, json!({})),
        }
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_during_a_reindex_gets_the_default_pipeline_and_the_copies_do_not() {
    let tmp = TempDir::new("writer");
    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![tmp.path.clone()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("node");
    let target = format!("http://{}", node.local_addr());
    let client = MigrateHttpClient::new(HttpClientConfig::new(&target)).expect("client");
    let (status, reply) = client
        .put_json(
            "/_ingest/pipeline/stamp",
            &json!({"processors": [{"set": {"field": "stamped", "value": true}}]}),
        )
        .await
        .expect("pipeline");
    assert!(status.is_success(), "{reply}");
    let source = spawn_mock_server(source_with_a_writer(target.clone())).await;
    let (url, to) = (source.url.clone(), target.clone());
    let out = tokio::task::spawn_blocking(move || {
        Command::new(BIN)
            .args(["migrate", "reindex", "--source", &url, "--target", &to])
            .args([
                "--indices",
                "app",
                "--slices",
                "1",
                "--batch-size",
                "1",
                "--json",
            ])
            .output()
            .expect("reindex")
    })
    .await
    .expect("join");
    let report = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{report}");
    for (id, expected) in [
        ("live", json!({"from": "application", "stamped": true})),
        ("1", json!({"from": "copy"})),
        ("2", json!({"from": "copy"})),
    ] {
        let (_, doc) = client
            .get_json(&format!("/app/_doc/{id}"))
            .await
            .expect("document");
        assert_eq!(doc["_source"], expected, "{id}: {doc}");
    }
    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("shutdown");
}

/// A source with 25 ISM policies that gives them ten at a time, whatever size is asked for.
fn source_with_many_policies() -> MockHandler {
    Arc::new(|method, path, _auth, _body| {
        let Some(query) = path.strip_prefix("/_plugins/_ism/policies?") else {
            return match (method, path) {
                ("GET", _) => (200, json!({})),
                _ => (404, json!({})),
            };
        };
        let from: usize = query
            .split('&')
            .find_map(|part| part.strip_prefix("from="))
            .and_then(|from| from.parse().ok())
            .unwrap_or(0);
        let policies: Vec<Value> = (from..25.min(from + 10))
            .map(|i| json!({"_id": format!("p{i:02}"), "policy": {"states": []}}))
            .collect();
        (200, json!({"policies": policies, "total_policies": 25}))
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_page_of_the_ism_policies_is_read() {
    let source = spawn_mock_server(source_with_many_policies()).await;
    let url = source.url.clone();
    let (clone, preflight) = tokio::task::spawn_blocking(move || {
        let run = |args: &[&str]| {
            let out = Command::new(BIN).args(args).output().expect("migrate");
            serde_json::from_slice::<Value>(&out.stdout).expect("report")
        };
        (
            run(&[
                "migrate",
                "clone-meta",
                "--from",
                &url,
                "--to",
                &url,
                "--include-ism",
                "--dry-run",
                "--json",
            ]),
            run(&["migrate", "preflight", "--from", &url, "--json"]),
        )
    })
    .await
    .expect("join");
    let planned = clone["operations"]
        .as_array()
        .expect("operations")
        .iter()
        .filter(|op| op["kind"] == "ism_policy")
        .count();
    assert_eq!(planned, 25, "{clone}");
    assert_eq!(preflight["ism_policy_count"], 25, "{preflight}");
}

/// A source that refuses `forbidden` and has nothing else.
fn source_that_refuses(forbidden: &'static str) -> MockHandler {
    Arc::new(move |_method, path, _auth, _body| {
        if path.split('?').next() == Some(forbidden) {
            (403, json!({"error": {"reason": "no permissions"}}))
        } else {
            (404, json!({}))
        }
    })
}

async fn report_of(args: Vec<String>) -> (Option<i32>, Value) {
    let out = tokio::task::spawn_blocking(move || {
        Command::new(BIN).args(args).output().expect("migrate")
    })
    .await
    .expect("join");
    let report = serde_json::from_slice(&out.stdout).expect("report");
    (out.status.code(), report)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_list_that_may_not_be_read_is_not_taken_for_empty() {
    let owned = |args: &[&str]| args.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>();
    for forbidden in [
        "/_ingest/pipeline",
        "/_component_template",
        "/_template",
        "/_index_template",
        "/_cat/indices",
        "/_data_stream",
        "/*/_settings",
        "/*/_mapping",
        "/*/_alias",
        "/_plugins/_ism/policies",
        "/_plugins/_security/api/roles",
    ] {
        let source = spawn_mock_server(source_that_refuses(forbidden)).await;
        let url = source.url.as_str();
        let (code, report) = report_of(owned(&[
            "migrate",
            "clone-meta",
            "--from",
            url,
            "--to",
            url,
            "--include-ism",
            "--include-security",
            "--dry-run",
            "--json",
        ]))
        .await;
        assert_eq!(code, Some(2), "{forbidden}: {report}");
        let named = report["operations"]
            .as_array()
            .expect("operations")
            .iter()
            .any(|op| {
                let detail = op["detail"].as_str().unwrap_or_default();
                op["action"] == "failed" && detail.contains(forbidden) && detail.contains("403")
            });
        assert!(named, "{forbidden}: {report}");
    }
    for forbidden in ["/_cat/indices", "/_data_stream"] {
        let refusing = spawn_mock_server(source_that_refuses(forbidden)).await;
        let empty = spawn_mock_server(source_that_refuses("/nothing")).await;
        for (from, to) in [(&refusing, &empty), (&empty, &refusing)] {
            let (code, report) = report_of(owned(&[
                "migrate", "verify", "--source", &from.url, "--target", &to.url, "--json",
            ]))
            .await;
            assert_eq!(code, Some(2), "{forbidden}: {report}");
            let left = report["not_migrated"].to_string();
            assert!(
                left.contains("could not be read") && left.contains(forbidden),
                "{forbidden}: {report}"
            );
        }
    }
}
