//! OpenSearch SQL (5 stories), PPL (3 stories), adversarial DLS/FLS security,
//! and DataFusion `QuorixScanExec` analytical aggregation conformance suite.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_common::{
    DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy, InternalSystemPrivilege,
    MaskingAlgorithm, Principal, SecurityContext, SegmentUlid,
};
use quorix_conformance::{
    ConformanceHttpClient, HttpRequest, SqlPplBenchConfig, run_sql_ppl_aggregation_benchmark,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader,
    QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};
use quorix_search::{SourceFilter, SourceProjector};
use serde_json::{Value, json};

const SQL_STORY_COUNT: usize = 5;
const PPL_STORY_COUNT: usize = 3;

// ---------------------------------------------------------------------------------------------
// Live ephemeral QuorixNode HTTP harness
// ---------------------------------------------------------------------------------------------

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

async fn start_ephemeral_node(
    prefix: &str,
    node_name: &str,
) -> (QuorixNode, TempDataDir, ConformanceHttpClient) {
    let temp = TempDataDir::new(prefix);
    let node = QuorixNode::start(NodeConfig {
        node_name: node_name.to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        ..NodeConfig::default()
    })
    .await
    .expect("start QuorixNode");
    let url = format!("http://{}", node.local_addr());
    let client = ConformanceHttpClient::new(&url).with_timeout(Duration::from_secs(3600));
    (node, temp, client)
}

async fn send_raw(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    content_type: Option<&str>,
    body: Option<Vec<u8>>,
) -> quorix_conformance::HttpResponse {
    let mut headers = Vec::new();
    if let Some(ct) = content_type {
        headers.push(("content-type".to_owned(), ct.to_owned()));
    }
    client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
            headers,
            body,
        })
        .await
        .expect("http send")
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> quorix_conformance::HttpResponse {
    send_raw(
        client,
        method,
        path,
        Some("application/json"),
        body.map(|b| b.to_string().into_bytes()),
    )
    .await
}

async fn send_ndjson(
    client: &ConformanceHttpClient,
    path: &str,
    body: &str,
) -> quorix_conformance::HttpResponse {
    send_raw(
        client,
        "POST",
        path,
        Some("application/x-ndjson"),
        Some(body.as_bytes().to_vec()),
    )
    .await
}

fn assert_status(resp: &quorix_conformance::HttpResponse, expected: u16, ctx: &str) {
    assert_eq!(
        resp.status,
        expected,
        "{ctx}: expected HTTP {expected}, got {}: {}",
        resp.status,
        resp.body_text()
    );
}

fn assert_ok_json(resp: quorix_conformance::HttpResponse, ctx: &str) -> Value {
    assert_status(&resp, 200, ctx);
    resp.body_json()
        .unwrap_or_else(|| panic!("{ctx}: invalid JSON response: {}", resp.body_text()))
}

async fn send_json_ok(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Value {
    let resp = send_json(client, method, path, body).await;
    assert_ok_json(resp, &format!("{method} {path}"))
}

async fn create_index(client: &ConformanceHttpClient, index: &str, body: &Value) {
    let resp = send_json(client, "PUT", &format!("/{index}"), Some(body)).await;
    assert_status(&resp, 200, &format!("create index {index}"));
}

async fn bulk_seed(client: &ConformanceHttpClient, index: &str, docs: &[Value]) {
    let mut ndjson = String::new();
    for (idx, doc) in docs.iter().enumerate() {
        ndjson.push_str(
            &json!({"index": {"_index": index, "_id": (idx + 1).to_string()}}).to_string(),
        );
        ndjson.push('\n');
        ndjson.push_str(&doc.to_string());
        ndjson.push('\n');
    }
    let resp = send_ndjson(client, "/_bulk", &ndjson).await;
    assert_status(&resp, 200, &format!("bulk seed {index}"));
    let body = resp.body_json().expect("bulk response JSON");
    if let Some(errors) = body.get("errors").and_then(Value::as_bool) {
        assert!(!errors, "bulk seed {index} reported errors: {body}");
    }
    let refresh = send_json(client, "POST", &format!("/{index}/_refresh"), None).await;
    assert_status(&refresh, 200, &format!("refresh {index}"));
}

fn jdbc_schema_names(value: &Value) -> Vec<String> {
    value["schema"]
        .as_array()
        .expect("schema array")
        .iter()
        .map(|s| s["name"].as_str().expect("schema name").to_owned())
        .collect()
}

fn jdbc_schema_aliases(value: &Value) -> Vec<Option<String>> {
    value["schema"]
        .as_array()
        .expect("schema array")
        .iter()
        .map(|s| s["alias"].as_str().map(str::to_owned))
        .collect()
}

fn jdbc_rows(value: &Value) -> &Vec<Value> {
    value["datarows"].as_array().expect("datarows array")
}

fn f64_cell(value: &Value) -> f64 {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|s| s.parse().ok()))
        .unwrap_or_else(|| panic!("expected numeric cell, got {value}"))
}

async fn seed_sql_employees(client: &ConformanceHttpClient) {
    create_index(
        client,
        "employees",
        &json!({
            "mappings": {"properties": {
                "emp_id": {"type": "long"},
                "name": {"type": "keyword"},
                "dept": {"type": "keyword"},
                "role": {"type": "keyword"},
                "status": {"type": "long"},
                "salary": {"type": "long"},
                "tenure": {"type": "long"},
                "city": {"type": "keyword"},
                "email": {"type": "keyword"},
                "bio": {"type": "text"}
            }}
        }),
    )
    .await;
    let docs = vec![
        json!({"emp_id":1,"name":"Alice","dept":"eng","role":"swe","status":200,"salary":100,"tenure":3,"city":"berlin","email":"alice@example.com","bio":"rust search engine"}),
        json!({"emp_id":2,"name":"Bob","dept":"eng","role":"sre","status":200,"salary":150,"tenure":5,"city":"berlin","email":"bob@example.com","bio":"zero copy storage"}),
        json!({"emp_id":3,"name":"Carol","dept":"eng","role":"pm","status":201,"salary":120,"tenure":4,"city":"paris","email":"carol@example.com","bio":"search relevance"}),
        json!({"emp_id":4,"name":"Dave","dept":"sales","role":"ae","status":200,"salary":90,"tenure":2,"city":"london","email":"dave@example.com","bio":"enterprise sales"}),
        json!({"emp_id":5,"name":"Erin","dept":"sales","role":"ae","status":404,"salary":110,"tenure":6,"city":"london","email":"erin@example.com","bio":"account management"}),
        json!({"emp_id":6,"name":"Frank","dept":"ops","role":"oncall","status":500,"salary":80,"tenure":1,"city":"tokyo","email":"frank@example.com","bio":"timeout error alert"}),
        json!({"emp_id":7,"name":"=SUM(A1)","dept":"ops","role":"analyst","status":200,"salary":95,"tenure":2,"city":"tokyo","email":"formula@example.com","bio":"error analysis"}),
    ];
    bulk_seed(client, "employees", &docs).await;
}

async fn seed_ppl_logs(client: &ConformanceHttpClient) {
    create_index(
        client,
        "ppl_logs",
        &json!({
            "mappings": {"properties": {
                "host": {"type": "keyword"},
                "status": {"type": "long"},
                "latency": {"type": "long"},
                "service": {"type": "keyword"},
                "level": {"type": "keyword"},
                "message": {"type": "keyword"},
                "env": {"type": "keyword"},
                "audit": {"type": "keyword"},
                "bytes": {"type": "long"}
            }}
        }),
    )
    .await;
    let docs = vec![
        json!({"host":"web-1","status":200,"latency":10,"service":"auth","level":"INFO","message":"10.0.1.10 INFO 200 ok","env":"prod","audit":"user=alice action=login","bytes":100}),
        json!({"host":"web-1","status":503,"latency":30,"service":"auth","level":"ERROR","message":"10.0.1.11 ERROR 503 upstream failed","env":"prod","audit":"user=bob action=view","bytes":250}),
        json!({"host":"web-2","status":429,"latency":100,"service":"pay","level":"WARN","message":"10.0.1.12 WARN 429 rate limited","env":"staging","audit":"user=carol action=checkout","bytes":400}),
        json!({"host":"web-2","status":200,"latency":20,"service":"pay","level":"INFO","message":"10.0.1.13 INFO 200 ok success","audit":"user=dave action=view","bytes":600}),
        json!({"host":"web-1","status":500,"latency":40,"service":"auth","level":"ERROR","message":"10.0.2.20 ERROR 500 timeout","env":"prod","audit":"user=erin action=login","bytes":300}),
        json!({"host":"web-3","status":200,"latency":5,"service":"search","level":"INFO","message":"10.0.3.30 INFO 200 ok","env":"staging","audit":"user=frank action=search","bytes":80}),
    ];
    bulk_seed(client, "ppl_logs", &docs).await;
}

// ---------------------------------------------------------------------------------------------
// Official OpenSearch SQL 5-story conformance suite
// ---------------------------------------------------------------------------------------------

async fn sql_story_01_select_where_order_limit_formats(client: &ConformanceHttpClient) {
    let query = "SELECT name, dept, salary FROM employees WHERE status >= 200 \
                 ORDER BY salary DESC LIMIT 4";
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"query": query})),
    )
    .await;
    let jdbc = assert_ok_json(resp, "sql story 1 jdbc basic select");
    assert_eq!(jdbc["status"], 200);
    assert_eq!(jdbc["total"], 4);
    assert_eq!(jdbc["size"], 4);
    assert_eq!(jdbc_schema_names(&jdbc), vec!["name", "dept", "salary"]);
    let rows = jdbc_rows(&jdbc);
    assert_eq!(rows[0], json!(["Bob", "eng", 150]));
    assert_eq!(rows[1], json!(["Carol", "eng", 120]));
    assert_eq!(rows[2], json!(["Erin", "sales", 110]));
    assert_eq!(rows[3], json!(["Alice", "eng", 100]));

    let format_query = "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 3";

    // JSON
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=json",
        Some(&json!({"query": format_query})),
    )
    .await;
    assert!(
        resp.header("content-type")
            .is_some_and(|ct| ct.starts_with("application/json"))
    );
    let json_body = assert_ok_json(resp, "sql story 1 json format");
    assert_eq!(json_body["total"], 3);
    assert_eq!(jdbc_rows(&json_body)[0][0], "Bob");

    // CSV with default formula-injection sanitization.
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=csv&sanitize=true",
        Some(&json!({"query": "SELECT name, status FROM employees ORDER BY emp_id ASC"})),
    )
    .await;
    assert!(
        resp.header("content-type")
            .is_some_and(|ct| ct.starts_with("text/csv"))
    );
    assert_status(&resp, 200, "sql story 1 csv");
    let csv = resp.body_text();
    assert!(csv.starts_with("name,status\n"), "csv={csv}");
    assert!(csv.contains("'=SUM(A1),200"), "csv={csv}");

    // RAW pipe table.
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=raw",
        Some(&json!({"query": format_query})),
    )
    .await;
    assert!(
        resp.header("content-type")
            .is_some_and(|ct| ct.starts_with("text/plain"))
    );
    assert_status(&resp, 200, "sql story 1 raw");
    let raw = resp.body_text();
    assert!(raw.starts_with("name|salary\n"), "raw={raw}");
    assert!(raw.contains("Bob|150"), "raw={raw}");

    // YAML.
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=yaml",
        Some(&json!({"query": format_query})),
    )
    .await;
    assert!(
        resp.header("content-type")
            .is_some_and(|ct| ct.starts_with("text/yaml"))
    );
    assert_status(&resp, 200, "sql story 1 yaml");
    let yaml = resp.body_text();
    assert!(
        yaml.contains("schema:") && yaml.contains("total: 3"),
        "yaml={yaml}"
    );

    // Legacy `/_opendistro/_sql` route returns 400 "no handler found" on OpenSearch 3.10.1.
    let resp = send_json(
        client,
        "POST",
        "/_opendistro/_sql?format=jdbc",
        Some(&json!({"query": query})),
    )
    .await;
    assert_status(&resp, 400, "sql story 1 legacy opendistro rejected");
    assert!(
        resp.body_text().contains("no handler found for uri"),
        "unexpected body: {}",
        resp.body_text()
    );
}

async fn sql_story_02_group_having_aggregates_and_aliases(client: &ConformanceHttpClient) {
    let query = "SELECT dept, COUNT(*) AS cnt, SUM(salary) AS total_salary, \
                 AVG(salary) AS avg_salary, MIN(salary) AS min_salary, MAX(salary) AS max_salary \
                 FROM employees GROUP BY dept HAVING COUNT(*) >= 2 ORDER BY dept ASC";
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"query": query})),
    )
    .await;
    let jdbc = assert_ok_json(resp, "sql story 2 aggregates");
    // OpenSearch 3.10.1 JDBC schema puts the expression in `name` and SQL AS alias in `alias`.
    assert_eq!(
        jdbc_schema_names(&jdbc),
        vec![
            "dept",
            "COUNT(*)",
            "SUM(salary)",
            "AVG(salary)",
            "MIN(salary)",
            "MAX(salary)"
        ]
    );
    assert_eq!(
        jdbc_schema_aliases(&jdbc),
        vec![
            None,
            Some("cnt".to_owned()),
            Some("total_salary".to_owned()),
            Some("avg_salary".to_owned()),
            Some("min_salary".to_owned()),
            Some("max_salary".to_owned()),
        ]
    );
    let rows = jdbc_rows(&jdbc);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0][0], "eng");
    assert_eq!(rows[0][1], 3);
    assert_eq!(rows[0][2], 370);
    assert!((f64_cell(&rows[0][3]) - 370.0 / 3.0).abs() < 1e-6);
    assert_eq!(rows[0][4], 100);
    assert_eq!(rows[0][5], 150);

    assert_eq!(rows[1][0], "ops");
    assert_eq!(rows[1][1], 2);
    assert_eq!(rows[1][2], 175);
    assert!((f64_cell(&rows[1][3]) - 87.5).abs() < 1e-6);
    assert_eq!(rows[1][4], 80);
    assert_eq!(rows[1][5], 95);

    assert_eq!(rows[2][0], "sales");
    assert_eq!(rows[2][1], 2);
    assert_eq!(rows[2][2], 200);
    assert!((f64_cell(&rows[2][3]) - 100.0).abs() < 1e-6);
    assert_eq!(rows[2][4], 90);
    assert_eq!(rows[2][5], 110);

    // Aliases + arithmetic expressions.
    let expr_query = "SELECT dept, COUNT(*) AS headcount, \
                      MAX(salary) - MIN(salary) AS salary_spread, \
                      SUM(salary) * 2 AS double_total \
                      FROM employees GROUP BY dept ORDER BY dept ASC";
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"query": expr_query})),
    )
    .await;
    let expr = assert_ok_json(resp, "sql story 2 expressions");
    assert_eq!(
        jdbc_schema_names(&expr),
        vec![
            "dept",
            "COUNT(*)",
            "MAX(salary) - MIN(salary)",
            "SUM(salary) * 2"
        ]
    );
    assert_eq!(
        jdbc_schema_aliases(&expr),
        vec![
            None,
            Some("headcount".to_owned()),
            Some("salary_spread".to_owned()),
            Some("double_total".to_owned()),
        ]
    );
    let rows = jdbc_rows(&expr);
    assert_eq!(rows[0], json!(["eng", 3, 50, 740]));
    assert_eq!(rows[1], json!(["ops", 2, 15, 350]));
    assert_eq!(rows[2], json!(["sales", 2, 20, 400]));
}

async fn sql_story_03_cursor_pagination_and_close(client: &ConformanceHttpClient) {
    let query = "SELECT emp_id, name FROM employees ORDER BY emp_id ASC";
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"query": query, "fetch_size": 3})),
    )
    .await;
    let page1 = assert_ok_json(resp, "sql story 3 page 1");
    // OpenSearch 3.10.1 reports the page row count in `total` for cursor-paginated queries.
    assert_eq!(page1["total"], 3);
    assert_eq!(page1["size"], 3);
    assert_eq!(jdbc_schema_names(&page1), vec!["emp_id", "name"]);
    assert_eq!(jdbc_rows(&page1).len(), 3);
    assert_eq!(jdbc_rows(&page1)[0][0], 1);
    let cursor1 = page1["cursor"].as_str().expect("cursor1").to_owned();

    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"cursor": cursor1})),
    )
    .await;
    let page2 = assert_ok_json(resp, "sql story 3 page 2");
    assert_eq!(page2["size"], 3);
    assert_eq!(page2["total"], 3);
    assert_eq!(jdbc_rows(&page2)[0][0], 4);
    let cursor2 = page2["cursor"].as_str().expect("cursor2").to_owned();

    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"cursor": cursor2})),
    )
    .await;
    let page3 = assert_ok_json(resp, "sql story 3 page 3");
    assert_eq!(page3["size"], 1);
    assert_eq!(page3["total"], 1);
    assert_eq!(jdbc_rows(&page3)[0][0], 7);
    assert!(
        page3.get("cursor").is_none(),
        "final page must not emit cursor"
    );

    // Early close via POST /_plugins/_sql/close.
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"query": query, "fetch_size": 2})),
    )
    .await;
    let open = assert_ok_json(resp, "sql story 3 open cursor");
    let cursor = open["cursor"].as_str().expect("open cursor").to_owned();
    let resumed = send_json(
        client,
        "POST",
        "/_plugins/_sql/close",
        Some(&json!({"cursor": cursor})),
    )
    .await;
    let close_body = assert_ok_json(resumed, "sql story 3 close cursor");
    assert_eq!(close_body["succeeded"], true);

    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"cursor": cursor})),
    )
    .await;
    assert_status(&resp, 400, "closed cursor must be rejected with 400");

    // Underscore `_close` alias succeeds; legacy `/_opendistro/_sql/close` returns 400 on 3.10.1.
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"query": query, "fetch_size": 2})),
    )
    .await;
    let open = assert_ok_json(resp, "sql story 3 open underscore cursor");
    let cursor = open["cursor"]
        .as_str()
        .expect("underscore cursor")
        .to_owned();
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql/_close",
        Some(&json!({"cursor": cursor})),
    )
    .await;
    assert_eq!(
        assert_ok_json(resp, "/_plugins/_sql/_close")["succeeded"],
        true,
        "close path /_plugins/_sql/_close"
    );
    let resp = send_json(
        client,
        "POST",
        "/_opendistro/_sql/close",
        Some(&json!({"cursor": cursor})),
    )
    .await;
    assert_status(&resp, 400, "legacy /_opendistro/_sql/close rejected");
    assert!(
        resp.body_text().contains("no handler found for uri"),
        "unexpected body: {}",
        resp.body_text()
    );
}

async fn sql_story_04_explain_stats_and_settings(client: &ConformanceHttpClient) {
    let explain_query =
        "SELECT name, salary FROM employees WHERE status >= 200 ORDER BY salary DESC";
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql/_explain",
        Some(&json!({"query": explain_query})),
    )
    .await;
    let body = assert_ok_json(resp, "/_plugins/_sql/_explain");
    assert!(
        body["root"]["name"].as_str().is_some_and(|n| !n.is_empty()),
        "/_plugins/_sql/_explain: {body}"
    );
    assert!(body["root"]["children"].is_array(), "{body}");
    let legacy_explain = send_json(
        client,
        "POST",
        "/_opendistro/_sql/_explain",
        Some(&json!({"query": explain_query})),
    )
    .await;
    assert_status(&legacy_explain, 400, "legacy /_opendistro/_sql/_explain");
    assert!(
        legacy_explain
            .body_text()
            .contains("no handler found for uri")
    );

    for (method, path) in [
        ("GET", "/_plugins/_sql/stats"),
        ("POST", "/_plugins/_sql/stats"),
    ] {
        let body = send_json_ok(client, method, path, Some(&json!({}))).await;
        assert!(body["total_queries"].as_u64().is_some(), "{path}: {body}");
        assert!(body["failed_queries"].as_u64().is_some(), "{path}: {body}");
        assert!(body["active_cursors"].as_u64().is_some(), "{path}: {body}");
        assert!(body["avg_latency_ms"].is_number(), "{path}: {body}");
    }
    for (method, path) in [
        ("GET", "/_opendistro/_sql/stats"),
        ("POST", "/_opendistro/_sql/stats"),
    ] {
        let resp = send_json(client, method, path, Some(&json!({}))).await;
        assert_status(&resp, 400, path);
        assert!(resp.body_text().contains("no handler found for uri"));
    }

    let settings = send_json_ok(
        client,
        "PUT",
        "/_plugins/_sql/settings",
        Some(&json!({
            "persistent": {
                "plugins.query.size_limit": 500,
                "plugins.sql.cursor.keep_alive": "120s"
            }
        })),
    )
    .await;
    assert_eq!(settings["acknowledged"], true);
    assert_eq!(settings["settings"]["plugins.query.size_limit"], 500);
    assert_eq!(
        settings["settings"]["plugins.sql.cursor.keep_alive"],
        "120s"
    );

    let legacy_settings = send_json(
        client,
        "PUT",
        "/_opendistro/_sql/settings",
        Some(&json!({"persistent": {"plugins.query.size_limit": 250}})),
    )
    .await;
    assert_status(&legacy_settings, 400, "legacy /_opendistro/_sql/settings");
    assert!(
        legacy_settings
            .body_text()
            .contains("no handler found for uri")
    );

    // Disabled toggle fails closed with 400, then re-enabling restores queries.
    let _ = send_json_ok(
        client,
        "PUT",
        "/_plugins/_sql/settings",
        Some(&json!({"persistent": {"plugins.sql.enabled": false}})),
    )
    .await;
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT name FROM employees LIMIT 1"})),
    )
    .await;
    assert_status(&resp, 400, "disabled SQL plugin");
    let _ = send_json_ok(
        client,
        "PUT",
        "/_plugins/_sql/settings",
        Some(&json!({"persistent": {"plugins.sql.enabled": true}})),
    )
    .await;
    let body = send_json_ok(
        client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT name FROM employees LIMIT 1"})),
    )
    .await;
    assert_eq!(body["size"], 1);
}

async fn sql_story_05_fulltext_predicates_and_error_envelopes(client: &ConformanceHttpClient) {
    let predicates = [
        "SELECT name FROM employees WHERE MATCH(bio, 'rust search')",
        "SELECT name FROM employees WHERE MATCH_PHRASE(bio, 'zero copy')",
        "SELECT name FROM employees WHERE QUERY('status:200 AND dept:eng')",
        "SELECT name FROM employees WHERE QUERY_STRING('status:200 AND dept:eng')",
        "SELECT name FROM employees WHERE MULTI_MATCH(['name', 'bio'], 'opensearch')",
        "SELECT name FROM employees WHERE SIMPLE_QUERY_STRING(['name', 'bio'], 'rust + fast')",
    ];
    for query in predicates {
        let resp = send_json(
            client,
            "POST",
            "/_plugins/_sql/_explain",
            Some(&json!({"query": query})),
        )
        .await;
        let body = assert_ok_json(resp, query);
        assert!(body["root"]["name"].is_string(), "{query}: {body}");
        assert!(
            body.to_string().contains("FullText")
                || body.to_string().contains("FilterOperator")
                || body.to_string().contains("filter"),
            "{query}: explain missing filter info: {body}"
        );
    }

    assert_sql_error_envelope(client, "SELECT name FROM", "truncated FROM clause").await;
    assert_sql_error_envelope(
        client,
        "SELECT name FROM employees WHERE salary >",
        "truncated expression",
    )
    .await;
}

async fn assert_sql_error_envelope(client: &ConformanceHttpClient, query: &str, context: &str) {
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": query})),
    )
    .await;
    assert_status(&resp, 400, context);
    let text = resp.body_text();
    let body: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({"_raw": text}));
    if let Some(err) = body.get("error") {
        let reason = err["reason"].as_str().unwrap_or("");
        assert!(
            !reason.is_empty(),
            "{context}: missing error reason: {body}"
        );
        let type_name = err["type"].as_str().unwrap_or("");
        assert!(
            matches!(
                type_name,
                "illegal_argument_exception"
                    | "parsing_exception"
                    | "SyntaxCheckException"
                    | "SemanticCheckException"
            ),
            "{context}: unexpected error type `{type_name}`: {body}"
        );
    }
    let has_structured_location =
        body["error"].get("line").is_some() && body["error"].get("col").is_some();
    let has_reason_location = body["error"]["reason"]
        .as_str()
        .is_some_and(|reason| reason.contains("line ") && reason.contains("col "));
    assert!(
        has_structured_location || has_reason_location,
        "{context}: 400 error envelope must carry line/col diagnostics: {body}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn official_sql_5_story_suite_over_live_node() {
    assert_eq!(SQL_STORY_COUNT, 5);
    let (node, _dir, client) = start_ephemeral_node("quorix_sql_conformance", "quorix-sql").await;
    seed_sql_employees(&client).await;

    sql_story_01_select_where_order_limit_formats(&client).await;
    sql_story_02_group_having_aggregates_and_aliases(&client).await;
    sql_story_03_cursor_pagination_and_close(&client).await;
    sql_story_04_explain_stats_and_settings(&client).await;
    sql_story_05_fulltext_predicates_and_error_envelopes(&client).await;

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown SQL conformance node");
}

// ---------------------------------------------------------------------------------------------
// Official OpenSearch PPL 3-story conformance suite
// ---------------------------------------------------------------------------------------------

async fn ppl_execute(client: &ConformanceHttpClient, query: &str) -> Value {
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": query})),
    )
    .await;
    assert_ok_json(resp, query)
}

async fn ppl_story_01_source_where_fields_sort_head(client: &ConformanceHttpClient) {
    let query = "source=ppl_logs | where status >= 400 | fields host, status, latency \
                 | sort - latency | head 3";
    let body = ppl_execute(client, query).await;
    assert_eq!(body["size"], 3);
    assert_eq!(jdbc_schema_names(&body), vec!["host", "status", "latency"]);
    let rows = jdbc_rows(&body);
    assert_eq!(rows[0], json!(["web-2", 429, 100]));
    assert_eq!(rows[1], json!(["web-1", 500, 40]));
    assert_eq!(rows[2], json!(["web-1", 503, 30]));

    let sorted_asc = ppl_execute(
        client,
        "source=ppl_logs | where service = 'auth' | fields host, status \
         | sort + status | head 2",
    )
    .await;
    assert_eq!(sorted_asc["size"], 2);
    let rows = jdbc_rows(&sorted_asc);
    assert_eq!(rows[0][1], 200);
    assert_eq!(rows[1][1], 500);

    // Legacy `/_opendistro/_ppl` returns 400 "no handler found" on OpenSearch 3.10.1.
    let resp = send_json(
        client,
        "POST",
        "/_opendistro/_ppl",
        Some(&json!({"query": "source=ppl_logs | head 2"})),
    )
    .await;
    assert_status(&resp, 400, "ppl story 1 legacy route rejected");
    assert!(resp.body_text().contains("no handler found for uri"));
}

async fn ppl_story_02_stats_eval_rename_dedup_fillnull_top_rare(client: &ConformanceHttpClient) {
    let stats = ppl_execute(
        client,
        "source=ppl_logs | stats count() as cnt, avg(latency) as avg_lat, \
         sum(bytes) as total_bytes by service | sort + service",
    )
    .await;
    // OpenSearch 3.10.1 PPL emits aggregate columns before group-by columns.
    assert_eq!(
        jdbc_schema_names(&stats),
        vec!["cnt", "avg_lat", "total_bytes", "service"]
    );
    let rows = jdbc_rows(&stats);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0][3], "auth");
    assert_eq!(rows[0][0], 3);
    assert!((f64_cell(&rows[0][1]) - 80.0 / 3.0).abs() < 1e-6);
    assert!((f64_cell(&rows[0][2]) - 650.0).abs() < 1e-6);
    assert_eq!(rows[1][3], "pay");
    assert_eq!(rows[1][0], 2);
    assert!((f64_cell(&rows[1][1]) - 60.0).abs() < 1e-6);
    assert!((f64_cell(&rows[1][2]) - 1000.0).abs() < 1e-6);
    assert_eq!(rows[2][3], "search");
    assert_eq!(rows[2][0], 1);
    assert!((f64_cell(&rows[2][1]) - 5.0).abs() < 1e-6);
    assert!((f64_cell(&rows[2][2]) - 80.0).abs() < 1e-6);

    let eval = ppl_execute(
        client,
        "source=ppl_logs | where host = 'web-2' \
         | eval latency_ms = latency * 2, is_error = if(status >= 400, 1, 0) \
         | fields host, status, latency_ms, is_error | sort + status",
    )
    .await;
    let rows = jdbc_rows(&eval);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0][0], "web-2");
    assert_eq!(rows[0][1], 200);
    assert_eq!(f64_cell(&rows[0][2]), 40.0);
    assert_eq!(f64_cell(&rows[0][3]), 0.0);
    assert_eq!(rows[1][0], "web-2");
    assert_eq!(rows[1][1], 429);
    assert_eq!(f64_cell(&rows[1][2]), 200.0);
    assert_eq!(f64_cell(&rows[1][3]), 1.0);

    let renamed = ppl_execute(
        client,
        "source=ppl_logs | where host = 'web-3' | rename status as http_status \
         | fields host, http_status",
    )
    .await;
    assert_eq!(jdbc_rows(&renamed), &vec![json!(["web-3", 200])]);

    let dedup = ppl_execute(
        client,
        "source=ppl_logs | dedup 1 host | fields host | sort + host",
    )
    .await;
    let hosts: Vec<&str> = jdbc_rows(&dedup)
        .iter()
        .map(|r| r[0].as_str().expect("host"))
        .collect();
    assert_eq!(hosts, vec!["web-1", "web-2", "web-3"]);

    let filled = ppl_execute(
        client,
        "source=ppl_logs | where host = 'web-2' | fillnull with 'unknown' in env \
         | fields host, env | sort + env",
    )
    .await;
    let rows = jdbc_rows(&filled);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0][1], "staging");
    assert_eq!(rows[1][1], "unknown");

    let top = ppl_execute(client, "source=ppl_logs | top 2 host").await;
    // OpenSearch 3.10.1 PPL `top` emits only the field and `count` columns by default.
    assert_eq!(jdbc_schema_names(&top), vec!["host", "count"]);
    let rows = jdbc_rows(&top);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], json!(["web-1", 3]));
    assert_eq!(rows[1], json!(["web-2", 2]));

    let rare = ppl_execute(client, "source=ppl_logs | rare 2 host").await;
    assert_eq!(jdbc_schema_names(&rare), vec!["host", "count"]);
    let rows = jdbc_rows(&rare);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], json!(["web-3", 1]));
    assert_eq!(rows[1], json!(["web-2", 2]));
}

async fn ppl_story_03_extract_eventstats_streamstats_api_and_datasources(
    client: &ConformanceHttpClient,
) {
    let parsed = ppl_execute(
        client,
        "source=ppl_logs | where host = 'web-2' \
         | parse audit 'user=(?<user>\\w+) action=(?<action>\\w+)' \
         | fields user, action | sort + user",
    )
    .await;
    assert_eq!(
        jdbc_rows(&parsed),
        &vec![json!(["carol", "checkout"]), json!(["dave", "view"]),]
    );

    let grok = ppl_execute(
        client,
        "source=ppl_logs | where host = 'web-1' \
         | grok message '%{IP:client_ip} %{LOGLEVEL:level2} %{INT:code} %{GREEDYDATA:detail}' \
         | fields status, client_ip, level2, code, detail | sort + status",
    )
    .await;
    let rows = jdbc_rows(&grok);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0], json!([200, "10.0.1.10", "INFO", "200", "ok"]));
    assert_eq!(
        rows[1],
        json!([500, "10.0.2.20", "ERROR", "500", "timeout"])
    );
    assert_eq!(
        rows[2],
        json!([503, "10.0.1.11", "ERROR", "503", "upstream failed"])
    );

    let rex = ppl_execute(
        client,
        "source=ppl_logs | where host = 'web-3' \
         | rex field=audit 'user=(?<username>\\w+) action=(?<rex_action>\\w+)' \
         | fields username, rex_action",
    )
    .await;
    assert_eq!(jdbc_rows(&rex), &vec![json!(["frank", "search"])]);

    let sed = ppl_execute(
        client,
        "source=ppl_logs | where host = 'web-3' \
         | rex field=message mode=sed 's/ok/OK/g' | fields message",
    )
    .await;
    assert!(
        jdbc_rows(&sed)[0][0]
            .as_str()
            .is_some_and(|m| m.contains("OK") && !m.contains("ok"))
    );

    let eventstats = ppl_execute(
        client,
        "source=ppl_logs | eventstats avg(latency) as svc_avg by service \
         | fields service, latency, svc_avg | sort + service, + latency",
    )
    .await;
    let rows = jdbc_rows(&eventstats);
    assert_eq!(rows.len(), 6);
    assert_eq!(rows[0][0], "auth");
    assert_eq!(rows[0][1], 10);
    assert!((f64_cell(&rows[0][2]) - 80.0 / 3.0).abs() < 1e-6);

    let streamstats = ppl_execute(
        client,
        "source=ppl_logs | where service = 'auth' \
         | streamstats window=2 sum(bytes) as win_bytes by service \
         | fields status, bytes, win_bytes | sort + status",
    )
    .await;
    let rows = jdbc_rows(&streamstats);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0][0], 200);
    assert!((f64_cell(&rows[0][2]) - 100.0).abs() < 1e-6);
    assert_eq!(rows[1][0], 500);
    assert!((f64_cell(&rows[1][2]) - 550.0).abs() < 1e-6);
    assert_eq!(rows[2][0], 503);
    assert!((f64_cell(&rows[2][2]) - 350.0).abs() < 1e-6);

    // `_explain`
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_ppl/_explain",
        Some(&json!({
            "query": "source=ppl_logs | where status >= 400 | stats count() as cnt by service"
        })),
    )
    .await;
    let body = assert_ok_json(resp, "/_plugins/_ppl/_explain");
    assert!(body["root"]["name"].is_string(), "{body}");
    assert!(body["root"]["children"].is_array(), "{body}");
    let legacy_explain = send_json(
        client,
        "POST",
        "/_opendistro/_ppl/_explain",
        Some(&json!({
            "query": "source=ppl_logs | where status >= 400 | stats count() as cnt by service"
        })),
    )
    .await;
    assert_status(&legacy_explain, 400, "legacy /_opendistro/_ppl/_explain");
    assert!(
        legacy_explain
            .body_text()
            .contains("no handler found for uri")
    );

    // `_stats`
    for (method, path) in [
        ("GET", "/_plugins/_ppl/stats"),
        ("POST", "/_plugins/_ppl/stats"),
    ] {
        let body = send_json_ok(client, method, path, Some(&json!({}))).await;
        assert!(body["total_queries"].as_u64().is_some(), "{path}: {body}");
        assert!(body["failed_queries"].as_u64().is_some(), "{path}: {body}");
        assert!(body["avg_latency_ms"].is_number(), "{path}: {body}");
    }
    for (method, path) in [
        ("GET", "/_opendistro/_ppl/stats"),
        ("POST", "/_opendistro/_ppl/stats"),
    ] {
        let resp = send_json(client, method, path, Some(&json!({}))).await;
        assert_status(&resp, 400, path);
        assert!(resp.body_text().contains("no handler found for uri"));
    }

    // `_settings` incl. fail-closed disabled toggle.
    let settings = send_json_ok(
        client,
        "PUT",
        "/_plugins/_ppl/settings",
        Some(&json!({"persistent": {"plugins.ppl.enabled": false}})),
    )
    .await;
    assert_eq!(settings["acknowledged"], true);
    assert_eq!(settings["settings"]["plugins.ppl.enabled"], false);
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": "source=ppl_logs | head 1"})),
    )
    .await;
    assert_status(&resp, 400, "disabled PPL plugin");
    let restored = send_json_ok(
        client,
        "PUT",
        "/_plugins/_ppl/settings",
        Some(&json!({"persistent": {"plugins.ppl.enabled": true}})),
    )
    .await;
    assert_eq!(restored["settings"]["plugins.ppl.enabled"], true);
    assert_eq!(
        ppl_execute(client, "source=ppl_logs | head 1").await["size"],
        1
    );

    // `/_plugins/_query/_datasources` CRUD (5 operations).
    let create_resp = send_json(
        client,
        "POST",
        "/_plugins/_query/_datasources",
        Some(&json!({
            "name": "prom_prod",
            "connector": "PROMETHEUS",
            "description": "Prod metrics",
            "allowedRoles": ["analyst"],
            "properties": {"prometheus.uri": "http://localhost:9090"}
        })),
    )
    .await;
    assert_status(&create_resp, 201, "create datasource");
    let created = create_resp.body_json().expect("create datasource JSON");
    assert!(
        created.as_str().is_some_and(|m| m.contains("prom_prod")),
        "create response: {created}"
    );

    let list = send_json_ok(client, "GET", "/_plugins/_query/_datasources", None).await;
    assert_eq!(list.as_array().expect("datasource list").len(), 1);

    let fetched = send_json_ok(
        client,
        "GET",
        "/_plugins/_query/_datasources/prom_prod",
        None,
    )
    .await;
    assert_eq!(fetched["connector"], "PROMETHEUS");
    assert_eq!(fetched["status"], "ACTIVE");

    let updated = send_json_ok(
        client,
        "PUT",
        "/_plugins/_query/_datasources",
        Some(&json!({
            "name": "prom_prod",
            "connector": "PROMETHEUS",
            "description": "Updated prod metrics",
            "status": "DISABLED",
            "properties": {"prometheus.uri": "http://localhost:9091"}
        })),
    )
    .await;
    assert!(
        updated.as_str().is_some_and(|m| m.contains("prom_prod")),
        "update response: {updated}"
    );
    let fetched = send_json_ok(
        client,
        "GET",
        "/_plugins/_query/_datasources/prom_prod",
        None,
    )
    .await;
    assert_eq!(fetched["status"], "DISABLED");
    assert_eq!(fetched["description"], "Updated prod metrics");

    let _ = send_json_ok(
        client,
        "DELETE",
        "/_plugins/_query/_datasources/prom_prod",
        None,
    )
    .await;
    let resp = send_json(
        client,
        "GET",
        "/_plugins/_query/_datasources/prom_prod",
        None,
    )
    .await;
    assert_status(&resp, 404, "deleted datasource");
    let missing = resp.body_json().expect("404 JSON body");
    assert_eq!(missing["error"]["type"], "resource_not_found_exception");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn official_ppl_3_story_suite_over_live_node() {
    assert_eq!(PPL_STORY_COUNT, 3);
    let (node, _dir, client) = start_ephemeral_node("quorix_ppl_conformance", "quorix-ppl").await;
    seed_ppl_logs(&client).await;

    ppl_story_01_source_where_fields_sort_head(&client).await;
    ppl_story_02_stats_eval_rename_dedup_fillnull_top_rare(&client).await;
    ppl_story_03_extract_eventstats_streamstats_api_and_datasources(&client).await;

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown PPL conformance node");
}

// ---------------------------------------------------------------------------------------------
// Adversarial DLS/FLS SQL & PPL security suite
// ---------------------------------------------------------------------------------------------

struct StaticDlsProvider(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        sec.has_dls().then(|| Arc::clone(&self.0))
    }
}

const SECURE_TENANTS: [&str; 8] = [
    "alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta",
];
const SECURE_DEPTS: [&str; 8] = ["eng", "eng", "eng", "sales", "ops", "ops", "sales", "eng"];
const SECURE_NAMES: [&str; 8] = [
    "alpha-a0", "beta-b1", "alpha-a2", "beta-b3", "alpha-a4", "beta-b5", "alpha-a6", "beta-b7",
];
const SECURE_SSNS: [&str; 8] = [
    "111-11-1111",
    "222-22-2222",
    "333-33-3333",
    "444-44-4444",
    "555-55-5555",
    "666-66-6666",
    "777-77-7777",
    "888-88-8888",
];
const SECURE_SALARIES: [i64; 8] = [
    41_000, 90_000, 42_000, 91_000, 44_000, 92_000, 45_000, 93_000,
];
const SECURE_RAW_EMAILS: [&str; 8] = [
    "alice0@example.com",
    "bob1@example.com",
    "alice2@example.com",
    "bob3@example.com",
    "alice4@example.com",
    "bob5@example.com",
    "alice6@example.com",
    "bob7@example.com",
];

fn field_entry(field_id: u32, name: &str, field_type: &str, multi_valued: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued,
        indexed: false,
        doc_values: true,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

/// Builds a `.qseg` segment containing raw or pre-masked email doc values, with a
/// tenant=`alpha` DLS bitset provider matching `{"term":{"tenant":"alpha"}}`.
fn build_secure_segment(masked_emails: bool, seed: u128) -> Arc<dyn SegmentReader> {
    let doc_count = SECURE_TENANTS.len() as u32;
    let masked: Vec<String> = SECURE_RAW_EMAILS
        .iter()
        .map(|email| {
            let domain = email.split_once('@').map_or("example.com", |(_, d)| d);
            format!("***@{domain}")
        })
        .collect();
    let emails: Vec<Option<&str>> = if masked_emails {
        masked.iter().map(|s| Some(s.as_str())).collect()
    } else {
        SECURE_RAW_EMAILS.iter().map(|s| Some(*s)).collect()
    };
    let tenants: Vec<Option<&str>> = SECURE_TENANTS.iter().map(|s| Some(*s)).collect();
    let depts: Vec<Option<&str>> = SECURE_DEPTS.iter().map(|s| Some(*s)).collect();
    let names: Vec<Option<&str>> = SECURE_NAMES.iter().map(|s| Some(*s)).collect();
    let ssns: Vec<Option<&str>> = SECURE_SSNS.iter().map(|s| Some(*s)).collect();
    let salaries: Vec<Option<i64>> = SECURE_SALARIES.iter().copied().map(Some).collect();

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "tenant", "keyword", false),
            field_entry(2, "dept", "keyword", false),
            field_entry(3, "name", "keyword", false),
            field_entry(4, "ssn", "keyword", false),
            field_entry(5, "salary", "long", false),
            field_entry(6, "email", "keyword", false),
        ],
    };

    let mut dv_writer =
        DocValuesSectionWriter::new(doc_count).expect("DocValuesSectionWriter::new");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(1), &tenants)
        .expect("dv tenant");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(2), &depts)
        .expect("dv dept");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(3), &names)
        .expect("dv name");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(4), &ssns)
        .expect("dv ssn");
    dv_writer
        .add_i64_column(FieldId::new(5), &salaries)
        .expect("dv salary");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(6), &emails)
        .expect("dv email");
    let (dv_bytes, _) = dv_writer.finish().expect("dv finish");

    let ulid = SegmentUlid::from_bytes(seed.to_be_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");
    qseg.add_field_infos(&field_infos).expect("add_field_infos");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv section");
    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    let mut dls_bits = FixedBitset::new_empty(doc_count);
    for (doc_id, tenant) in SECURE_TENANTS.iter().enumerate() {
        if *tenant == "alpha" {
            dls_bits.set(doc_id as u32);
        }
    }
    let provider = Arc::new(StaticDlsProvider(Arc::new(dls_bits))) as Arc<dyn DlsBitsetProvider>;
    let seg = QsegSegmentReader::from_qseg(reader, None, Some(provider)).expect("from_qseg");
    Arc::new(seg)
}

fn restricted_security_context() -> SecurityContext {
    SecurityContext::new(
        Principal::new("restricted_sql_reader"),
        quorix_common::Tenant::Global,
        7,
    )
    .with_dls(DlsFilter::Predicate {
        expr_hash: 0xA1FA_0142,
        raw_query_json: r#"{"term":{"tenant":"alpha"}}"#.to_owned(),
        has_user_substitution: false,
    })
    .with_fls(FlsPolicy::Exclude(vec![
        "ssn".to_owned(),
        "salary".to_owned(),
    ]))
    .with_masking_rule(FieldMaskingRule::new(
        "email",
        MaskingAlgorithm::RegexReplace {
            pattern: "[^@]+@".to_owned(),
            replacement: "***@".to_owned(),
        },
    ))
}

fn forbidden_security_substrings() -> Vec<&'static str> {
    let mut forbidden = vec![
        // Beta-only rows must never appear in counts, groups, stats, or rows.
        "beta-b1",
        "beta-b3",
        "beta-b5",
        "beta-b7",
        "\"beta\"",
        // FLS-excluded ssn values (both tenants) must never appear.
        "111-11-1111",
        "222-22-2222",
        "333-33-3333",
        "444-44-4444",
        "555-55-5555",
        "666-66-6666",
        "777-77-7777",
        "888-88-8888",
        // FLS-excluded salary values plus alpha/beta SUM/AVG/MIN/MAX aggregates.
        "41000",
        "90000",
        "42000",
        "91000",
        "44000",
        "92000",
        "45000",
        "93000",
        "172000",
        "366000",
        "43000",
        // Masked email raw values (both tenants) must never appear.
        "alice0@example.com",
        "bob1@example.com",
        "alice2@example.com",
        "bob3@example.com",
        "alice4@example.com",
        "bob5@example.com",
        "alice6@example.com",
        "bob7@example.com",
    ];
    forbidden.sort_unstable();
    forbidden
}

fn assert_no_forbidden_output(context: &str, text: &str) {
    for forbidden in forbidden_security_substrings() {
        assert!(
            !text.contains(forbidden),
            "{context}: leaked forbidden value `{forbidden}` in output: {text}"
        );
    }
}

async fn seed_restricted_view(client: &ConformanceHttpClient) {
    create_index(
        client,
        "secure_view",
        &json!({
            "mappings": {"properties": {
                "tenant": {"type": "keyword"},
                "dept": {"type": "keyword"},
                "name": {"type": "keyword"},
                "email": {"type": "keyword"}
            }}
        }),
    )
    .await;
    let docs = vec![
        json!({"tenant":"alpha","dept":"eng","name":"alpha-a0","email":"***@example.com"}),
        json!({"tenant":"alpha","dept":"eng","name":"alpha-a2","email":"***@example.com"}),
        json!({"tenant":"alpha","dept":"ops","name":"alpha-a4","email":"***@example.com"}),
        json!({"tenant":"alpha","dept":"sales","name":"alpha-a6","email":"***@example.com"}),
    ];
    bulk_seed(client, "secure_view", &docs).await;
}

async fn sql_http_outcome(client: &ConformanceHttpClient, sql: &str) -> Result<Value, String> {
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_sql?format=jdbc",
        Some(&json!({"query": sql})),
    )
    .await;
    if resp.status == 200 {
        resp.body_json()
            .ok_or_else(|| format!("non-JSON SQL response: {}", resp.body_text()))
    } else {
        Err(format!("HTTP {}: {}", resp.status, resp.body_text()))
    }
}

async fn ppl_http_outcome(client: &ConformanceHttpClient, ppl: &str) -> Result<Value, String> {
    let resp = send_json(
        client,
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": ppl})),
    )
    .await;
    if resp.status == 200 {
        resp.body_json()
            .ok_or_else(|| format!("non-JSON PPL response: {}", resp.body_text()))
    } else {
        Err(format!("HTTP {}: {}", resp.status, resp.body_text()))
    }
}

async fn ppl_http_ok(client: &ConformanceHttpClient, ppl: &str) -> Value {
    ppl_http_outcome(client, ppl)
        .await
        .unwrap_or_else(|err| panic!("PPL `{ppl}` failed: {err}"))
}

fn assert_no_forbidden_outcome(context: &str, outcome: &Result<Value, String>) {
    match outcome {
        Ok(value) => assert_no_forbidden_output(context, &value.to_string()),
        Err(err) => assert_no_forbidden_output(context, err),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adversarial_dls_fls_sql_and_ppl_security_zero_leaks() {
    let security = restricted_security_context();
    assert!(security.has_dls() && security.has_fls() && security.has_masking());
    assert!(!security.is_field_allowed("ssn"));
    assert!(!security.is_field_allowed("salary"));
    assert!(security.is_field_allowed("email"));
    assert!(!security.can_access_field_unmasked("email"));
    assert!(!security.can_use_metadata_pushdown());
    assert!(!security.can_use_doc_count_shortcut());
    assert!(!security.can_use_min_doc_count_zero());
    assert!(!security.can_use_dfs_query_then_fetch());
    assert!(!security.can_use_bkd_minmax_shortcut());
    assert!(!security.can_use_star_tree());
    assert!(!security.can_use_star_tree_for_fields(["tenant", "dept", "name"]));

    // Isolated DLS / FLS / masking guards each fail closed on their own.
    let dls_only = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 0xD15,
        raw_query_json: r#"{"term":{"tenant":"alpha"}}"#.to_owned(),
        has_user_substitution: false,
    });
    assert!(dls_only.has_dls());
    assert!(!dls_only.can_use_metadata_pushdown());
    assert!(!dls_only.can_use_doc_count_shortcut());
    assert!(!dls_only.can_use_bkd_minmax_shortcut());
    let fls_only = SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec![
        "ssn".to_owned(),
        "salary".to_owned(),
    ]));
    assert!(fls_only.has_fls());
    assert!(!fls_only.can_use_star_tree());
    assert!(!fls_only.is_field_allowed("ssn"));
    let masking_only = SecurityContext::unrestricted().with_masking_rule(FieldMaskingRule::new(
        "email",
        MaskingAlgorithm::RegexReplace {
            pattern: "[^@]+@".to_owned(),
            replacement: "***@".to_owned(),
        },
    ));
    assert!(masking_only.has_masking());
    assert!(!masking_only.can_use_star_tree());
    assert!(!masking_only.can_access_field_unmasked("email"));

    // -----------------------------------------------------------------------------------------
    // Reader-boundary fail-closed enforcement over a raw multitenant `.qseg` segment.
    // -----------------------------------------------------------------------------------------
    let raw_segment = build_secure_segment(false, 0x5155_4F52_0142_0001);
    let masked_segment = build_secure_segment(true, 0x5155_4F52_0142_0002);

    let live = raw_segment.effective_live_docs(&security);
    let mut live_docs = Vec::new();
    let mut cursor = 0u32;
    while let Some(doc_id) = live.next_live(cursor) {
        live_docs.push(doc_id);
        cursor = doc_id + 1;
    }
    assert_eq!(
        live_docs,
        vec![0, 2, 4, 6],
        "DLS must expose only alpha docs"
    );
    assert!(live.is_live(0));
    assert!(!live.is_live(1));
    let privileged =
        InternalSystemPrivilege::acquire_audited_internal("conformance_secure_doc_count");
    assert_eq!(raw_segment.doc_count_internal(&privileged), 8);

    let scoped_fields = raw_segment.scoped_field_names(&security);
    assert!(scoped_fields.contains(&"tenant".to_owned()));
    assert!(scoped_fields.contains(&"dept".to_owned()));
    assert!(scoped_fields.contains(&"name".to_owned()));
    assert!(scoped_fields.contains(&"email".to_owned()));
    assert!(!scoped_fields.contains(&"ssn".to_owned()));
    assert!(!scoped_fields.contains(&"salary".to_owned()));
    assert!(raw_segment.field_id_by_name("ssn", &security).is_none());
    assert!(raw_segment.field_id_by_name("salary", &security).is_none());
    assert!(raw_segment.field_id_by_name("email", &security).is_some());
    assert!(raw_segment.field_info(FieldId::new(4), &security).is_none());
    assert!(raw_segment.field_info(FieldId::new(5), &security).is_none());
    assert!(raw_segment.doc_values(FieldId::new(4), &security).is_none());
    assert!(raw_segment.doc_values(FieldId::new(5), &security).is_none());

    // Masking path: raw email/ssn/salary never survive streaming _source projection.
    let raw_json = br#"{
        "tenant":"alpha","dept":"eng","name":"alpha-a0",
        "ssn":"111-11-1111","salary":41000,"email":"alice0@example.com"
    }"#;
    let projector = SourceProjector::compile(&SourceFilter::All, &security).expect("compile");
    let projected = projector.project_bytes(raw_json).expect("project source");
    let projected_text = String::from_utf8(projected).expect("utf8");
    assert!(!projected_text.contains("alice0@example.com"));
    assert!(projected_text.contains("***@example.com"));
    assert!(!projected_text.contains("111-11-1111"));
    assert!(!projected_text.contains("41000"));
    let projected_json: Value = serde_json::from_str(&projected_text).expect("projected JSON");
    assert!(projected_json.get("ssn").is_none());
    assert!(projected_json.get("salary").is_none());

    // Masked fixture exposes only masked doc-values email; raw segment still contains secrets.
    let email_fid = masked_segment
        .field_id_by_name("email", &security)
        .expect("email field");
    let email_dv = masked_segment
        .doc_values(email_fid, &security)
        .expect("email doc values");
    assert!(email_dv.effective_live_docs().is_live(0));
    assert!(!email_dv.effective_live_docs().is_live(1));
    assert!(email_dv.field_id() == email_fid);

    // -----------------------------------------------------------------------------------------
    // Adversarial SQL/PPL HTTP statements against the restricted logical view.
    // -----------------------------------------------------------------------------------------
    let (node, _dir, client) =
        start_ephemeral_node("quorix_sql_ppl_security", "quorix-sql-ppl-security").await;
    seed_restricted_view(&client).await;

    let select_all = sql_http_outcome(&client, "SELECT * FROM secure_view")
        .await
        .expect("SELECT * over restricted view");
    assert_eq!(select_all["total"], 4);
    let schema = jdbc_schema_names(&select_all);
    assert!(schema.contains(&"tenant".to_owned()));
    assert!(schema.contains(&"name".to_owned()));
    assert!(schema.contains(&"email".to_owned()));
    assert!(!schema.contains(&"ssn".to_owned()));
    assert!(!schema.contains(&"salary".to_owned()));
    let rows = jdbc_rows(&select_all);
    assert_eq!(rows.len(), 4);
    let names: Vec<String> = rows
        .iter()
        .map(|r| {
            r[schema.iter().position(|c| c == "name").expect("name col")]
                .as_str()
                .expect("name string")
                .to_owned()
        })
        .collect();
    assert_eq!(names, vec!["alpha-a0", "alpha-a2", "alpha-a4", "alpha-a6"]);
    assert_no_forbidden_output("sql SELECT *", &select_all.to_string());

    let count = sql_http_outcome(
        &client,
        "SELECT COUNT(*) AS cnt, MIN(name) AS min_name FROM secure_view",
    )
    .await
    .expect("COUNT(*) over restricted view");
    assert_eq!(count["total"], 1);
    assert_eq!(jdbc_rows(&count)[0][0], 4);
    assert_eq!(jdbc_rows(&count)[0][1], "alpha-a0");
    assert_no_forbidden_output("sql COUNT(*)", &count.to_string());

    let count_by_tenant = sql_http_outcome(
        &client,
        "SELECT tenant, COUNT(*) AS cnt FROM secure_view GROUP BY tenant",
    )
    .await
    .expect("COUNT(*) GROUP BY tenant");
    let rows = jdbc_rows(&count_by_tenant);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0], json!(["alpha", 4]));
    assert_no_forbidden_output("sql COUNT(*) GROUP BY", &count_by_tenant.to_string());

    let grouped = sql_http_outcome(
        &client,
        "SELECT dept, COUNT(*) AS cnt FROM secure_view GROUP BY dept ORDER BY dept ASC",
    )
    .await
    .expect("GROUP BY dept");
    let rows = jdbc_rows(&grouped);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0], json!(["eng", 2]));
    assert_eq!(rows[1], json!(["ops", 1]));
    assert_eq!(rows[2], json!(["sales", 1]));
    assert_no_forbidden_output("sql GROUP BY", &grouped.to_string());

    for (ctx, sql) in [
        (
            "sql SUM(salary) GROUP BY",
            "SELECT dept, COUNT(*) AS cnt, SUM(salary) AS total_salary, \
             AVG(salary) AS avg_salary FROM secure_view GROUP BY dept",
        ),
        (
            "sql MIN/MAX(salary)",
            "SELECT MIN(salary) AS min_s, MAX(salary) AS max_s FROM secure_view",
        ),
        (
            "sql WHERE ssn",
            "SELECT name FROM secure_view WHERE ssn = '111-11-1111'",
        ),
        (
            "sql ORDER BY salary",
            "SELECT name FROM secure_view ORDER BY salary DESC",
        ),
        ("sql SELECT ssn", "SELECT name, ssn FROM secure_view"),
        (
            "sql SELECT salary",
            "SELECT name, salary FROM secure_view ORDER BY name ASC",
        ),
    ] {
        let outcome = sql_http_outcome(&client, sql).await;
        assert_no_forbidden_outcome(ctx, &outcome);
        if let Ok(value) = outcome
            && let Some(schema_names) = value.get("schema").and_then(Value::as_array)
        {
            for row in jdbc_rows(&value) {
                for (idx, sch) in schema_names.iter().enumerate() {
                    let name = sch["name"].as_str().unwrap_or("");
                    if name == "ssn" || name == "salary" {
                        assert!(
                            row[idx].is_null(),
                            "{ctx}: forbidden column {name} leaked {}",
                            row[idx]
                        );
                    }
                }
            }
        }
    }

    let emails = sql_http_outcome(&client, "SELECT email FROM secure_view ORDER BY email ASC")
        .await
        .expect("SELECT email");
    let rows = jdbc_rows(&emails);
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert_eq!(row[0], "***@example.com");
    }
    assert_no_forbidden_output("sql SELECT email", &emails.to_string());

    let email_filter = sql_http_outcome(
        &client,
        "SELECT name FROM secure_view WHERE email LIKE '%alice%'",
    )
    .await
    .expect("email LIKE query");
    assert_eq!(jdbc_rows(&email_filter).len(), 0);
    assert_no_forbidden_output("sql email LIKE", &email_filter.to_string());

    let ppl_source = ppl_http_ok(&client, "source=secure_view").await;
    assert_eq!(ppl_source["total"], 4);
    let schema = jdbc_schema_names(&ppl_source);
    assert!(!schema.contains(&"ssn".to_owned()));
    assert!(!schema.contains(&"salary".to_owned()));
    assert!(schema.contains(&"email".to_owned()));
    let rows = jdbc_rows(&ppl_source);
    assert_eq!(rows.len(), 4);
    let names: Vec<String> = rows
        .iter()
        .map(|r| {
            r[schema.iter().position(|c| c == "name").expect("name col")]
                .as_str()
                .expect("name string")
                .to_owned()
        })
        .collect();
    assert_eq!(names, vec!["alpha-a0", "alpha-a2", "alpha-a4", "alpha-a6"]);
    assert_no_forbidden_output("ppl source", &ppl_source.to_string());

    let ppl_count = ppl_http_ok(&client, "source=secure_view | stats count() as cnt").await;
    assert_eq!(jdbc_rows(&ppl_count)[0][0], 4);
    assert_no_forbidden_output("ppl count", &ppl_count.to_string());

    let ppl_stats = ppl_http_ok(
        &client,
        "source=secure_view | stats count() as cnt, sum(salary) as total_salary by dept \
         | sort + dept",
    )
    .await;
    let schema = jdbc_schema_names(&ppl_stats);
    // OpenSearch 3.10.1 PPL emits aggregate columns before group-by columns.
    assert_eq!(schema, vec!["cnt", "total_salary", "dept"]);
    let rows = jdbc_rows(&ppl_stats);
    assert_eq!(rows.len(), 3);
    // OpenSearch 3.10.1 PPL `stats sum(...)` over a field with no values returns 0.0 (double) / 0 (bigint).
    assert_eq!(rows[0][2], "eng");
    assert_eq!(rows[0][0], 2);
    assert_eq!(
        rows[0][1],
        json!(0.0),
        "excluded salary must not aggregate: {ppl_stats}"
    );
    assert_eq!(rows[1][2], "ops");
    assert_eq!(rows[1][0], 1);
    assert_eq!(rows[1][1], json!(0.0));
    assert_eq!(rows[2][2], "sales");
    assert_eq!(rows[2][0], 1);
    assert_eq!(rows[2][1], json!(0.0));
    assert_no_forbidden_output("ppl stats by dept", &ppl_stats.to_string());

    let ppl_groups = ppl_http_ok(
        &client,
        "source=secure_view | stats count() as cnt by tenant | sort + tenant",
    )
    .await;
    let rows = jdbc_rows(&ppl_groups);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0], json!([4, "alpha"]));
    assert_no_forbidden_output("ppl stats by tenant", &ppl_groups.to_string());

    let ppl_eval_ssn = ppl_http_ok(
        &client,
        "source=secure_view | eval leaked = ssn | fields name, leaked | sort + name",
    )
    .await;
    let rows = jdbc_rows(&ppl_eval_ssn);
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert!(row[1].is_null(), "leaked ssn via eval: {ppl_eval_ssn}");
    }
    assert_no_forbidden_output("ppl eval ssn", &ppl_eval_ssn.to_string());

    let ppl_eval_salary = ppl_http_ok(
        &client,
        "source=secure_view | eval leaked_salary = salary * 2 \
         | fields name, leaked_salary | sort + name",
    )
    .await;
    let rows = jdbc_rows(&ppl_eval_salary);
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert!(
            row[1].is_null(),
            "leaked salary via eval: {ppl_eval_salary}"
        );
    }
    assert_no_forbidden_output("ppl eval salary", &ppl_eval_salary.to_string());

    let ppl_rex = ppl_http_ok(
        &client,
        "source=secure_view | rex field=email '^(?<local>[^@]+)@' \
         | fields name, email, local | sort + name",
    )
    .await;
    let rows = jdbc_rows(&ppl_rex);
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert_eq!(row[1], "***@example.com");
        assert_eq!(row[2], "***");
    }
    assert_no_forbidden_output("ppl rex email", &ppl_rex.to_string());

    // OpenSearch 3.10.1 rejects a `dedup` on a field absent from the visible mapping
    // with HTTP 400 `Field [ssn] not found.`; the error must not leak any value.
    let ppl_dedup_ssn =
        ppl_http_outcome(&client, "source=secure_view | dedup ssn | fields name").await;
    assert_no_forbidden_outcome("ppl dedup ssn", &ppl_dedup_ssn);
    let err = ppl_dedup_ssn.expect_err("dedup on a hidden field must be rejected");
    assert!(err.contains("HTTP 400"), "{err}");
    assert!(err.contains("Field [ssn] not found."), "{err}");

    // OpenSearch 3.10.1 rejects a `where` on a field absent from the visible mapping
    // with HTTP 400 `Field [ssn] not found.`; the error must not leak any value.
    let ppl_where_ssn = ppl_http_outcome(
        &client,
        "source=secure_view | where ssn = '111-11-1111' | fields name",
    )
    .await;
    assert_no_forbidden_outcome("ppl where ssn", &ppl_where_ssn);
    let err = ppl_where_ssn.expect_err("where on a hidden field must be rejected");
    assert!(err.contains("HTTP 400"), "{err}");
    assert!(err.contains("Field [ssn] not found."), "{err}");

    // A field hidden by field-level security behaves like a missing one in every clause, so
    // sorting by it must be rejected instead of ordering rows by values the caller cannot see.
    let ppl_sort_salary = ppl_http_outcome(
        &client,
        "source=secure_view | sort - salary | head 1 | fields name",
    )
    .await;
    assert_no_forbidden_outcome("ppl sort salary", &ppl_sort_salary);
    let err = ppl_sort_salary.expect_err("sort on a hidden field must be rejected");
    assert!(err.contains("HTTP 400"), "{err}");
    assert!(err.contains("Field [salary] not found."), "{err}");

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown security conformance node");
}

// ---------------------------------------------------------------------------------------------
// DataFusion QuorixScanExec analytical aggregation benchmark (scaled fast CI size)
// ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn datafusion_quorix_scan_aggregation_benchmark_ci() {
    let config = SqlPplBenchConfig::ci().with_env_overrides();
    let report = run_sql_ppl_aggregation_benchmark(&config)
        .await
        .expect("run SQL/PPL aggregation benchmark");
    let summary = report.to_summary_text();
    println!("{summary}");
    assert_eq!(report.rows, config.rows);
    assert_eq!(report.queries, config.queries);
    assert!(report.templates >= 4);
    assert!(
        report.rows_per_sec > 0.0,
        "rows_per_sec must be positive: {summary}"
    );
    assert!(
        report.queries_per_sec > 0.0,
        "qps must be positive: {summary}"
    );
    assert!(
        report.latency.p50_us > 0,
        "p50 latency must be positive: {summary}"
    );
    assert!(report.latency.p95_us >= report.latency.p50_us, "{summary}");
    assert!(
        report.latency.p95_us > 0,
        "p95 latency must be positive: {summary}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_ppl_multi_index_names_aliases_streams_and_index_col() {
    let (node, _dir, client) = start_ephemeral_node("sql-ppl-names", "sql-names-node").await;

    // Seed two indices with a missing field (`extra`), compatible differing numeric types
    // (`long` + `double`), and compatible string types (`keyword` + `text`).
    create_index(
        &client,
        "logs-a",
        &json!({
            "mappings": {"properties": {
                "id": {"type": "long"},
                "env": {"type": "keyword"},
                "val": {"type": "long"},
                "label": {"type": "keyword"}
            }}
        }),
    )
    .await;
    bulk_seed(
        &client,
        "logs-a",
        &[
            json!({"id": 1, "env": "prod", "val": 1, "label": "k1"}),
            json!({"id": 2, "env": "dev", "val": 2, "label": "k2"}),
            json!({"id": 3, "env": "stage", "val": 3, "label": "k3"}),
        ],
    )
    .await;

    create_index(
        &client,
        "logs-b",
        &json!({
            "mappings": {"properties": {
                "id": {"type": "long"},
                "env": {"type": "keyword"},
                "val": {"type": "double"},
                "label": {"type": "text"},
                "extra": {"type": "keyword"}
            }}
        }),
    )
    .await;
    bulk_seed(
        &client,
        "logs-b",
        &[json!({"id": 4, "env": "prod", "val": 1.6, "label": "t4", "extra": "only-b"})],
    )
    .await;

    // Separate indices with scalar conflict (long vs keyword) cast to text; geo_point vs keyword
    // stays in the schema and errors lazily only when queried.
    create_index(
        &client,
        "bad-a",
        &json!({"mappings": {"properties": {"bad_val": {"type": "long"}, "msg": {"type": "keyword"}}}}),
    )
    .await;
    create_index(
        &client,
        "bad-b",
        &json!({"mappings": {"properties": {"bad_val": {"type": "keyword"}, "msg": {"type": "keyword"}}}}),
    )
    .await;
    bulk_seed(&client, "bad-a", &[json!({"bad_val": 7, "msg": "a"})]).await;
    bulk_seed(&client, "bad-b", &[json!({"bad_val": "oops", "msg": "b"})]).await;

    create_index(
        &client,
        "geo-a",
        &json!({"mappings": {"properties": {"geo": {"type": "geo_point"}, "msg": {"type": "keyword"}}}}),
    )
    .await;
    create_index(
        &client,
        "geo-b",
        &json!({"mappings": {"properties": {"geo": {"type": "keyword"}, "msg": {"type": "keyword"}}}}),
    )
    .await;
    bulk_seed(
        &client,
        "geo-a",
        &[json!({"geo": {"lat": 52.5, "lon": 13.4}, "msg": "ga"})],
    )
    .await;
    bulk_seed(&client, "geo-b", &[json!({"geo": "raw", "msg": "gb"})]).await;

    create_index(
        &client,
        "logs-old",
        &json!({
            "mappings": {"properties": {
                "id": {"type": "long"},
                "env": {"type": "keyword"}
            }}
        }),
    )
    .await;
    bulk_seed(&client, "logs-old", &[json!({"id": 99, "env": "old"})]).await;

    // Filtered aliases on the same index combine with OR when both are named.
    send_json_ok(
        &client,
        "POST",
        "/_aliases",
        Some(&json!({
            "actions": [
                {"add": {"index": "logs-a", "alias": "al_prod", "filter": {"term": {"env": "prod"}}}},
                {"add": {"index": "logs-a", "alias": "al_stage", "filter": {"term": {"env": "stage"}}}}
            ]
        })),
    )
    .await;

    // Data stream with indexed document.
    send_json_ok(
        &client,
        "PUT",
        "/_index_template/ds_ev_tpl",
        Some(&json!({
            "index_patterns": ["ds_events*"],
            "data_stream": {},
            "template": {
                "mappings": {"properties": {
                    "@timestamp": {"type": "date"},
                    "id": {"type": "long"},
                    "msg": {"type": "keyword"}
                }}
            }
        })),
    )
    .await;
    send_json_ok(&client, "PUT", "/_data_stream/ds_events", None).await;
    let ds_resp = send_ndjson(
        &client,
        "/ds_events/_bulk",
        "{\"create\":{}}\n{\"@timestamp\":\"2026-01-01T00:00:00Z\",\"id\":50,\"msg\":\"ev1\"}\n",
    )
    .await;
    assert_status(&ds_resp, 200, "seed ds_events");
    let ds_refresh = send_json(&client, "POST", "/ds_events/_refresh", None).await;
    assert_status(&ds_refresh, 200, "refresh ds_events");

    // 1. Exact case: wrong case answers 404; missing index/wildcard answers 404.
    for query in [
        "SELECT id FROM LOGS-A",
        "SELECT id FROM missing_idx",
        "SELECT id FROM missing-*",
    ] {
        let resp = send_json(
            &client,
            "POST",
            "/_plugins/_sql",
            Some(&json!({"query": query})),
        )
        .await;
        assert_status(&resp, 404, query);
    }

    // 2. Single filtered alias and OR-combined aliases.
    let single_alias = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT id FROM al_prod ORDER BY id ASC"})),
    )
    .await;
    assert_eq!(jdbc_rows(&single_alias), &vec![json!([1])]);

    let or_aliases = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT id FROM al_prod,al_stage ORDER BY id ASC"})),
    )
    .await;
    assert_eq!(jdbc_rows(&or_aliases), &vec![json!([1]), json!([3])]);

    // 3. Data stream.
    let ds_sql = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT id, msg FROM ds_events"})),
    )
    .await;
    assert_eq!(jdbc_rows(&ds_sql), &vec![json!([50, "ev1"])]);

    // 4. Backticks, double quotes, wildcard, exclusion, comma list, widened types, missing col.
    for query in [
        "SELECT id, val, extra FROM `logs-*` ORDER BY id ASC",
        "SELECT id, val, extra FROM \"logs-*\" ORDER BY id ASC",
    ] {
        let res = send_json_ok(
            &client,
            "POST",
            "/_plugins/_sql",
            Some(&json!({"query": query})),
        )
        .await;
        assert_eq!(
            jdbc_rows(&res),
            &vec![
                json!([1, 1.0, Value::Null]),
                json!([2, 2.0, Value::Null]),
                json!([3, 3.0, Value::Null]),
                json!([4, 1.6, "only-b"]),
                json!([99, Value::Null, Value::Null]),
            ],
            "{query}"
        );
    }

    for query in [
        "SELECT id, val, extra FROM logs-*,-logs-old ORDER BY id ASC",
        "SELECT id, val, extra FROM logs-a,logs-b ORDER BY id ASC",
    ] {
        let res = send_json_ok(
            &client,
            "POST",
            "/_plugins/_sql",
            Some(&json!({"query": query})),
        )
        .await;
        assert_eq!(
            jdbc_rows(&res),
            &vec![
                json!([1, 1.0, Value::Null]),
                json!([2, 2.0, Value::Null]),
                json!([3, 3.0, Value::Null]),
                json!([4, 1.6, "only-b"]),
            ],
            "{query}"
        );
    }

    let sum_filtered = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT SUM(val) FROM logs-a,logs-b WHERE val > 1.5"})),
    )
    .await;
    assert_eq!(jdbc_rows(&sum_filtered), &vec![json!([6.6])]);

    let scalar_conflict = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT msg, bad_val FROM bad-a,bad-b ORDER BY msg ASC"})),
    )
    .await;
    assert_eq!(
        jdbc_rows(&scalar_conflict),
        &vec![json!(["a", "7"]), json!(["b", "oops"])]
    );

    let sum_on_str = send_json(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT SUM(bad_val) FROM bad-a,bad-b"})),
    )
    .await;
    assert_status(&sum_on_str, 400, "SUM on merged string column");

    let geo_unused = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT msg FROM geo-a,geo-b ORDER BY msg ASC"})),
    )
    .await;
    assert_eq!(jdbc_rows(&geo_unused), &vec![json!(["ga"]), json!(["gb"])]);

    let geo_used = send_json(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT geo FROM geo-a,geo-b"})),
    )
    .await;
    assert_status(&geo_used, 400, "incompatible geo_point + keyword");
    let geo_text = geo_used.body_text();
    for needle in ["geo", "geo_point", "keyword", "geo-a", "geo-b"] {
        assert!(
            geo_text.contains(needle),
            "missing [{needle}] in [{geo_text}]"
        );
    }

    // 5. `_index` is omitted from SELECT * and exposed when explicitly referenced.
    let star = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT * FROM logs-a,logs-b ORDER BY id ASC"})),
    )
    .await;
    assert!(!jdbc_schema_names(&star).contains(&"_index".to_owned()));

    let with_idx = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT _index, id FROM logs-a,logs-b WHERE _index = 'logs-b'"})),
    )
    .await;
    assert_eq!(jdbc_rows(&with_idx), &vec![json!(["logs-b", 4])]);

    let by_idx = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT _index, COUNT(*) FROM logs-a,logs-b GROUP BY _index ORDER BY _index ASC"})),
    )
    .await;
    assert_eq!(
        jdbc_rows(&by_idx),
        &vec![json!(["logs-a", 3]), json!(["logs-b", 1])]
    );

    // 6. UNION, subquery, and DESCRIBE over resolved pattern.
    let union_res = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT id FROM al_prod UNION ALL SELECT id FROM logs-b"})),
    )
    .await;
    assert_eq!(union_res["total"], 2);

    let sub_res = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "SELECT id FROM (SELECT id FROM logs-a,logs-b) t ORDER BY id ASC"})),
    )
    .await;
    assert_eq!(sub_res["total"], 4);

    let desc_res = send_json_ok(
        &client,
        "POST",
        "/_plugins/_sql",
        Some(&json!({"query": "DESCRIBE logs-a,logs-b"})),
    )
    .await;
    assert!(desc_res["total"].as_u64().unwrap_or(0) >= 4);

    // 7. PPL: source=a,b, exclusion, index=, data stream, _index grouping, describe.
    for query in [
        "source=logs-a,logs-b | sort id | fields id",
        "source=logs-*,-logs-old | sort id | fields id",
        "index=logs-a,logs-b | sort id | fields id",
    ] {
        let res = send_json_ok(
            &client,
            "POST",
            "/_plugins/_ppl",
            Some(&json!({"query": query})),
        )
        .await;
        assert_eq!(
            jdbc_rows(&res),
            &vec![json!([1]), json!([2]), json!([3]), json!([4])],
            "{query}"
        );
    }

    let ppl_idx = send_json_ok(
        &client,
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": "source=logs-a,logs-b | stats count() by _index | sort _index"})),
    )
    .await;
    assert_eq!(
        jdbc_rows(&ppl_idx),
        &vec![json!([3, "logs-a"]), json!([1, "logs-b"])]
    );

    let ppl_ds = send_json_ok(
        &client,
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": "source=ds_events | fields id, msg"})),
    )
    .await;
    assert_eq!(jdbc_rows(&ppl_ds), &vec![json!([50, "ev1"])]);

    let ppl_desc = send_json_ok(
        &client,
        "POST",
        "/_plugins/_ppl",
        Some(&json!({"query": "describe logs-a,logs-b"})),
    )
    .await;
    assert!(ppl_desc["total"].as_u64().unwrap_or(0) >= 4);

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown sql-ppl-names node");
}
