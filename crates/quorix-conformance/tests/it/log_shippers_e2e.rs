//! Protocol-exact Fluent Bit and Logstash Data Stream + Ingest Pipeline E2E tests.
//!
//! Verifies 0 dropped records across:
//! - Fluent Bit `out_opensearch` NDJSON `create` batches (`pipeline=logs-enrich`)
//! - Logstash startup handshake (`GET /`, `HEAD /_index_template/logs-template`), batched
//!   `create` ingestion, mid-stream `_rollover`, and search/aggregation across backing generations.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_conformance::{ConformanceHttpClient, HttpRequest};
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

async fn req(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: Vec<(String, String)>,
    content_type: Option<&str>,
    body: Option<Vec<u8>>,
) -> (u16, Vec<u8>) {
    let headers = content_type
        .map(|ct| vec![("content-type".to_owned(), ct.to_owned())])
        .unwrap_or_default();
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query,
            headers,
            body,
        })
        .await
        .expect("http request");
    (resp.status, resp.body)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fluent_bit_and_logstash_data_stream_ingest_zero_drops() {
    let temp = TempDataDir::new("quorix_log_shippers_e2e");
    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("start node");
    let client = ConformanceHttpClient::new(&format!("http://{}", node.local_addr()))
        .with_timeout(Duration::from_secs(3600));

    // 1. Install composable data stream template matching `logs-*`.
    let (st, body) = req(
        &client,
        "PUT",
        "/_index_template/logs-template",
        Vec::new(),
        Some("application/json"),
        Some(
            json!({
                "index_patterns": ["logs-*"],
                "data_stream": {},
                "template": {
                    "mappings": {
                        "properties": {
                            "@timestamp": { "type": "date" },
                            "client_ip": { "type": "ip" },
                            "status": { "type": "long" },
                            "level": { "type": "keyword" },
                            "shipper": { "type": "keyword" },
                            "message": { "type": "text" }
                        }
                    }
                }
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));

    // 2. Install ingest pipeline using grok, date, lowercase, and set.
    let (st, body) = req(
        &client,
        "PUT",
        "/_ingest/pipeline/logs-enrich",
        Vec::new(),
        Some("application/json"),
        Some(
            json!({
                "processors": [
                    { "grok": { "field": "raw_line", "patterns": ["%{IPV4:client_ip} %{INT:status:int}"] } },
                    { "date": { "field": "event_time", "formats": ["ISO8601"] } },
                    { "lowercase": { "field": "level" } },
                    { "set": { "field": "enriched", "value": true } }
                ]
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));

    // 3. Fluent Bit E2E: 200 `create` records (in batches of 25) into `logs-fluentbit` via `pipeline=logs-enrich`.
    for batch_start in (0..200_u32).step_by(25) {
        let mut fb_ndjson = String::new();
        for i in batch_start..(batch_start + 25) {
            fb_ndjson.push_str("{\"create\":{\"_index\":\"logs-fluentbit\"}}\n");
            fb_ndjson.push_str(&format!(
                "{{\"raw_line\":\"203.0.113.{} {}\",\"event_time\":\"2026-12-20T01:{:02}:00Z\",\"level\":\"INFO\",\"shipper\":\"fluent-bit\",\"message\":\"fb record {i}\"}}\n",
                (i % 200) + 1,
                if i % 10 == 0 { 500 } else { 200 },
                i % 60
            ));
        }
        let (st, body) = req(
            &client,
            "POST",
            "/_bulk",
            vec![
                ("pipeline".to_owned(), "logs-enrich".to_owned()),
                ("refresh".to_owned(), "true".to_owned()),
            ],
            Some("application/x-ndjson"),
            Some(fb_ndjson.into_bytes()),
        )
        .await;
        assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
        let fb_bulk: Value = serde_json::from_slice(&body).expect("fb bulk json");
        assert_eq!(fb_bulk["errors"], false, "fb_bulk={}", fb_bulk);
        assert_eq!(fb_bulk["items"].as_array().unwrap().len(), 25);
    }

    let (_, fb_search_raw) = req(
        &client,
        "POST",
        "/logs-fluentbit/_search",
        Vec::new(),
        Some("application/json"),
        Some(
            json!({
                "size": 1,
                "aggs": {
                    "levels": { "terms": { "field": "level" } },
                    "statuses": { "terms": { "field": "status" } }
                }
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;
    let fb_search: Value = serde_json::from_slice(&fb_search_raw).expect("fb search");
    assert_eq!(fb_search["hits"]["total"]["value"], 200);
    assert_eq!(fb_search["hits"]["hits"][0]["_source"]["enriched"], true);
    assert_eq!(fb_search["hits"]["hits"][0]["_source"]["level"], "info");
    assert_eq!(
        fb_search["aggregations"]["levels"]["buckets"][0]["key"],
        "info"
    );
    assert_eq!(
        fb_search["aggregations"]["levels"]["buckets"][0]["doc_count"],
        200
    );

    // 4. Logstash E2E: startup handshake + template probe + 200 records + rollover + 100 records.
    let (st, _) = req(&client, "GET", "/", Vec::new(), None, None).await;
    assert_eq!(st, 200);
    let (st, _) = req(
        &client,
        "HEAD",
        "/_index_template/logs-template",
        Vec::new(),
        None,
        None,
    )
    .await;
    assert_eq!(st, 200);

    let build_ls_batch = |start: u32, count: u32| -> Vec<u8> {
        let mut s = String::new();
        for i in start..(start + count) {
            s.push_str("{\"create\":{\"_index\":\"logs-logstash\"}}\n");
            s.push_str(&format!(
                "{{\"raw_line\":\"198.51.100.{} 201\",\"event_time\":\"2026-12-20T02:{:02}:00Z\",\"level\":\"WARN\",\"shipper\":\"logstash\",\"message\":\"ls record {i}\"}}\n",
                (i % 200) + 1,
                i % 60
            ));
        }
        s.into_bytes()
    };

    for start in (0..200_u32).step_by(25) {
        let (st, body) = req(
            &client,
            "POST",
            "/_bulk",
            vec![
                ("pipeline".to_owned(), "logs-enrich".to_owned()),
                ("refresh".to_owned(), "true".to_owned()),
            ],
            Some("application/x-ndjson"),
            Some(build_ls_batch(start, 25)),
        )
        .await;
        assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
        let ls1: Value = serde_json::from_slice(&body).expect("ls1 json");
        assert_eq!(ls1["errors"], false);
    }

    // Mid-stream rollover to generation 2.
    let (st, body) = req(
        &client,
        "POST",
        "/logs-logstash/_rollover",
        Vec::new(),
        Some("application/json"),
        None,
    )
    .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let ro: Value = serde_json::from_slice(&body).expect("rollover json");
    assert_eq!(ro["rolled_over"], true);
    assert!(ro["new_index"].as_str().unwrap().ends_with("000002"));

    for start in (200..300_u32).step_by(25) {
        let (st, body) = req(
            &client,
            "POST",
            "/_bulk",
            vec![
                ("pipeline".to_owned(), "logs-enrich".to_owned()),
                ("refresh".to_owned(), "true".to_owned()),
            ],
            Some("application/x-ndjson"),
            Some(build_ls_batch(start, 25)),
        )
        .await;
        assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
        let ls2: Value = serde_json::from_slice(&body).expect("ls2 json");
        assert_eq!(ls2["errors"], false);
    }

    // Verify all 300/300 records (0 dropped) across both backing generations.
    let (st, body) = req(
        &client,
        "POST",
        "/logs-logstash/_search",
        Vec::new(),
        Some("application/json"),
        Some(json!({ "size": 0 }).to_string().into_bytes()),
    )
    .await;
    assert_eq!(st, 200);
    let ls_total: Value = serde_json::from_slice(&body).expect("ls total");
    assert_eq!(ls_total["hits"]["total"]["value"], 300);

    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}
