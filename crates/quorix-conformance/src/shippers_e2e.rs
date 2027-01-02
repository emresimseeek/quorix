//! Live wire-protocol E2E conformance harness for log shippers and Grafana.
//!
//! Exercises all four unmodified upstream production shipper and visualization protocols
//! against a live ephemeral [`QuorixNode`]:
//! 1. **Fluent Bit (`out_opensearch`)**: `Suppress_Type_Name On`, `Include_Tag_Key On`,
//!    gzip-compressed `_bulk` NDJSON (`create` for Data Streams, `index` for standard indices).
//! 2. **Logstash (`logstash-output-opensearch`)**: `GET /` version sniff (`3.10.1`),
//!    `_index_template` lifecycle, batched `_bulk` with `@timestamp` and structured metadata,
//!    explicit `_refresh`.
//! 3. **OpenSearch Data Prepper (`opensearch` sink)**: OTel trace (`otel-v1-apm-span-*`) and
//!    log (`logs-otel-v1-*`) setup, `_bulk` ingestion with `traceId`, `spanId`,
//!    `durationInNanos`, `serviceName`, and `status.code`.
//! 4. **Grafana OpenSearch Datasource**: health checks (`GET /`, `GET /_cat/indices`),
//!    Lucene (`query_string`), PPL (`POST /_plugins/_ppl`), `date_histogram`, `terms`,
//!    and `percentiles` aggregations over the ingested events.

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use hyper::body::Bytes;
use hyper::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE, USER_AGENT};
use quorix_cli::{NodeConfig, QuorixNode};
use quorix_common::{CircuitBreakerRegistry, MemoryBudget};
use quorix_http::compression::{ContentEncoding, compress_response_body, decompress_request_body};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::{ConformanceHttpClient, HttpRequest, HttpResponse};

/// Target OpenSearch distribution version expected by shippers and Grafana.
pub const SHIPPERS_TARGET_OPENSEARCH_VERSION: &str = "3.10.1";

/// Target Lucene compatibility version expected by shippers and Grafana.
pub const SHIPPERS_TARGET_LUCENE_VERSION: &str = "10.6.0";

const FLUENT_BIT_DS_INDEX: &str = "logs-fb-app";
const FLUENT_BIT_STD_INDEX: &str = "fluentbit-std-logs";
const LOGSTASH_INDEX: &str = "logstash-events-2026.12.20";
const DATA_PREPPER_SPAN_INDEX: &str = "otel-v1-apm-span-000001";
const DATA_PREPPER_LOG_INDEX: &str = "logs-otel-v1-app";

/// Shipper and visualization pipelines verified by this E2E harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShipperPipelineId {
    FluentBit,
    Logstash,
    DataPrepper,
    Grafana,
}

/// Ordered list of all four verified pipelines.
pub const SHIPPER_PIPELINES: [ShipperPipelineId; 4] = [
    ShipperPipelineId::FluentBit,
    ShipperPipelineId::Logstash,
    ShipperPipelineId::DataPrepper,
    ShipperPipelineId::Grafana,
];

impl ShipperPipelineId {
    /// Canonical pipeline identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FluentBit => "fluent-bit",
            Self::Logstash => "logstash",
            Self::DataPrepper => "data-prepper",
            Self::Grafana => "grafana",
        }
    }

    /// Authentic upstream `User-Agent` header emitted by this pipeline.
    #[must_use]
    pub const fn user_agent(self) -> &'static str {
        match self {
            Self::FluentBit => "Fluent-Bit/3.2",
            Self::Logstash => "logstash-output-opensearch/2.0.2",
            Self::DataPrepper => "DataPrepper/2.11.0",
            Self::Grafana => "Grafana/11.4.0 grafana-opensearch-datasource",
        }
    }
}

/// Outcome of a single wire-protocol check within a pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShipperCheckResult {
    pub id: String,
    pub name: String,
    pub passed: bool,
    pub duration_ms: u64,
    pub detail: Option<String>,
    pub error: Option<String>,
}

/// Per-pipeline outcome aggregating event delivery and check results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShipperPipelineResult {
    pub pipeline: ShipperPipelineId,
    pub user_agent: String,
    pub events_emitted: usize,
    pub events_searchable: usize,
    pub dropped_events: usize,
    pub ingest_retries: usize,
    pub panels_passed: usize,
    pub passed: bool,
    pub passed_checks: usize,
    pub failed_checks: usize,
    pub checks: Vec<ShipperCheckResult>,
}

/// Structured report emitted by [`run_shippers_e2e_suite`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShippersE2eReport {
    pub target_opensearch_version: String,
    pub target_lucene_version: String,
    pub pipelines_total: usize,
    pub pipelines_passed: usize,
    pub total_events_emitted: usize,
    pub total_events_searchable: usize,
    pub dropped_events: usize,
    pub ingest_retries: usize,
    pub grafana_panels_passed: usize,
    pub failed_checks: usize,
    pub total_duration_ms: u64,
    pub pipelines: Vec<ShipperPipelineResult>,
}

impl ShippersE2eReport {
    /// Returns `true` when all 4 pipelines pass with 100% event delivery, zero drops/retries,
    /// and zero failed checks.
    #[must_use]
    pub fn is_all_passed(&self) -> bool {
        self.pipelines_total == SHIPPER_PIPELINES.len()
            && self.pipelines_passed == SHIPPER_PIPELINES.len()
            && self.total_events_emitted > 0
            && self.total_events_emitted == self.total_events_searchable
            && self.dropped_events == 0
            && self.ingest_retries == 0
            && self.grafana_panels_passed >= 5
            && self.failed_checks == 0
    }

    /// Serializes the report as pretty-printed JSON.
    ///
    /// # Panics
    ///
    /// Panics only if `serde_json` fails to serialize primitive fields.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize ShippersE2eReport")
    }

    /// Renders a concise Markdown summary suitable for CI artifacts.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Shippers & Grafana E2E Report");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- Target: OpenSearch `{}` (Lucene `{}`)",
            self.target_opensearch_version, self.target_lucene_version
        );
        let _ = writeln!(
            out,
            "- Pipelines passed: `{}/{}`",
            self.pipelines_passed, self.pipelines_total
        );
        let _ = writeln!(
            out,
            "- Events searchable: `{}/{}` (dropped: `{}`, retries: `{}`)",
            self.total_events_searchable,
            self.total_events_emitted,
            self.dropped_events,
            self.ingest_retries
        );
        let _ = writeln!(
            out,
            "- Grafana panels passed: `{}`",
            self.grafana_panels_passed
        );
        let _ = writeln!(out, "- Failed checks: `{}`", self.failed_checks);
        let _ = writeln!(out, "- Duration: `{} ms`", self.total_duration_ms);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Pipeline | Emitted | Searchable | Dropped | Retries | Panels | Checks | Status |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---|");
        for p in &self.pipelines {
            let status = if p.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} | {} | {}/{} | {} |",
                p.pipeline.as_str(),
                p.events_emitted,
                p.events_searchable,
                p.dropped_events,
                p.ingest_retries,
                p.panels_passed,
                p.passed_checks,
                p.passed_checks + p.failed_checks,
                status
            );
        }
        for p in &self.pipelines {
            for check in &p.checks {
                if !check.passed {
                    let _ = writeln!(
                        out,
                        "\n- FAIL `{}` ({}): {}",
                        check.id,
                        check.name,
                        check.error.as_deref().unwrap_or("unknown error")
                    );
                }
            }
        }
        out
    }
}

/// Runs the complete 4-pipeline E2E conformance suite against a live ephemeral [`QuorixNode`].
pub async fn run_shippers_e2e_suite(data_dir: &Path) -> ShippersE2eReport {
    let suite_start = Instant::now();
    let node = match start_primary_node(data_dir).await {
        Ok(node) => node,
        Err(err) => return build_startup_failure_report(&err, suite_start.elapsed()),
    };

    let client = ConformanceHttpClient::new(&format!("http://{}", node.local_addr()))
        .with_timeout(Duration::from_secs(3600));

    let fb = run_fluent_bit_pipeline(&client).await;
    let ls = run_logstash_pipeline(&client).await;
    let dp = run_data_prepper_pipeline(&client).await;
    let grafana = run_grafana_pipeline(&client).await;

    let _ = node.shutdown_gracefully(Duration::from_secs(5)).await;

    let pipelines = vec![fb, ls, dp, grafana];
    let pipelines_passed = pipelines.iter().filter(|p| p.passed).count();
    let total_events_emitted = pipelines.iter().map(|p| p.events_emitted).sum();
    let total_events_searchable = pipelines.iter().map(|p| p.events_searchable).sum();
    let dropped_events = pipelines.iter().map(|p| p.dropped_events).sum();
    let ingest_retries = pipelines.iter().map(|p| p.ingest_retries).sum();
    let grafana_panels_passed = pipelines.iter().map(|p| p.panels_passed).sum();
    let failed_checks = pipelines.iter().map(|p| p.failed_checks).sum();

    ShippersE2eReport {
        target_opensearch_version: SHIPPERS_TARGET_OPENSEARCH_VERSION.to_owned(),
        target_lucene_version: SHIPPERS_TARGET_LUCENE_VERSION.to_owned(),
        pipelines_total: SHIPPER_PIPELINES.len(),
        pipelines_passed,
        total_events_emitted,
        total_events_searchable,
        dropped_events,
        ingest_retries,
        grafana_panels_passed,
        failed_checks,
        total_duration_ms: suite_start.elapsed().as_millis() as u64,
        pipelines,
    }
}

fn build_startup_failure_report(err: &str, elapsed: Duration) -> ShippersE2eReport {
    let pipelines = SHIPPER_PIPELINES
        .iter()
        .map(|&pipeline| ShipperPipelineResult {
            pipeline,
            user_agent: pipeline.user_agent().to_owned(),
            events_emitted: 0,
            events_searchable: 0,
            dropped_events: 0,
            ingest_retries: 0,
            panels_passed: 0,
            passed: false,
            passed_checks: 0,
            failed_checks: 1,
            checks: vec![ShipperCheckResult {
                id: format!("{}.startup", pipeline.as_str()),
                name: "Start ephemeral QuorixNode".to_owned(),
                passed: false,
                duration_ms: elapsed.as_millis() as u64,
                detail: None,
                error: Some(err.to_owned()),
            }],
        })
        .collect();

    ShippersE2eReport {
        target_opensearch_version: SHIPPERS_TARGET_OPENSEARCH_VERSION.to_owned(),
        target_lucene_version: SHIPPERS_TARGET_LUCENE_VERSION.to_owned(),
        pipelines_total: SHIPPER_PIPELINES.len(),
        pipelines_passed: 0,
        total_events_emitted: 0,
        total_events_searchable: 0,
        dropped_events: 0,
        ingest_retries: 0,
        grafana_panels_passed: 0,
        failed_checks: SHIPPER_PIPELINES.len(),
        total_duration_ms: elapsed.as_millis() as u64,
        pipelines,
    }
}

// ---------------------------------------------------------------------------
// 1. Fluent Bit (`out_opensearch`)
// ---------------------------------------------------------------------------

async fn run_fluent_bit_pipeline(client: &ConformanceHttpClient) -> ShipperPipelineResult {
    let ua = ShipperPipelineId::FluentBit.user_agent();
    let mut checks = Vec::new();
    let mut emitted = 0usize;
    let mut searchable = 0usize;
    let mut dropped = 0usize;
    let mut retries = 0usize;

    // 1a. Install composable data stream template for `logs-fb-*`.
    let c_ds_tpl = run_check(
        "fluent-bit.ds-template",
        "Install Data Stream template logs-fb-*",
        async {
            let body = json!({
                "index_patterns": ["logs-fb-*"],
                "data_stream": {},
                "template": {
                    "mappings": {
                        "properties": {
                            "@timestamp": { "type": "date" },
                            "tag": { "type": "keyword" },
                            "level": { "type": "keyword" },
                            "service": { "type": "keyword" },
                            "status_code": { "type": "long" },
                            "latency_ms": { "type": "double" },
                            "message": { "type": "text" }
                        }
                    }
                }
            })
            .to_string()
            .into_bytes();
            let resp = send_raw(
                client,
                "PUT",
                "/_index_template/logs-fb-template",
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(body),
            )
            .await?;
            let json = expect_json_status(&resp, 200, "fluent-bit ds template")?;
            if json["acknowledged"] != true {
                return Err(format!("expected acknowledged=true, got {json}"));
            }
            Ok("logs-fb-template acknowledged".to_owned())
        },
    )
    .await;
    checks.push(c_ds_tpl);

    // 1b. Create standard index for `index` action tests.
    let c_std_idx = run_check(
        "fluent-bit.std-index",
        "Create standard index fluentbit-std-logs",
        async {
            let body = json!({
                "mappings": {
                    "properties": {
                        "@timestamp": { "type": "date" },
                        "tag": { "type": "keyword" },
                        "level": { "type": "keyword" },
                        "service": { "type": "keyword" },
                        "status_code": { "type": "long" },
                        "latency_ms": { "type": "double" },
                        "message": { "type": "text" }
                    }
                }
            })
            .to_string()
            .into_bytes();
            let resp = send_raw(
                client,
                "PUT",
                &format!("/{FLUENT_BIT_STD_INDEX}"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(body),
            )
            .await?;
            expect_json_status(&resp, 200, "fluent-bit std index")?;
            Ok(format!("created {FLUENT_BIT_STD_INDEX}"))
        },
    )
    .await;
    checks.push(c_std_idx);

    // 1c. Gzip-compressed `_bulk` NDJSON (`create` into Data Stream, Suppress_Type_Name On, Include_Tag_Key On).
    let ds_events = 60usize;
    let c_ds_bulk = run_check(
        "fluent-bit.bulk-gzip-datastream",
        "Gzip _bulk create into Data Stream logs-fb-app",
        async {
            let mut total_ok = 0usize;
            for batch_start in (0..ds_events).step_by(30) {
                let mut ndjson = String::new();
                for i in batch_start..(batch_start + 30).min(ds_events) {
                    // Suppress_Type_Name On: no `_type` field in bulk action metadata.
                    let _ = writeln!(
                        ndjson,
                        r#"{{"create":{{"_index":"{FLUENT_BIT_DS_INDEX}"}}}}"#
                    );
                    let level = if i % 10 == 0 { "ERROR" } else { "INFO" };
                    let status_code = if i % 10 == 0 { 503 } else { 200 };
                    let doc = json!({
                        "@timestamp": format!("2026-12-20T10:{:02}:{:02}Z", (i / 60) % 60, i % 60),
                        "tag": "app.web.access",
                        "level": level,
                        "service": if i % 2 == 0 { "edge-gateway" } else { "auth-api" },
                        "status_code": status_code,
                        "latency_ms": 12.5 + (i % 25) as f64 * 3.1,
                        "message": format!("fluent-bit ds log {i}")
                    });
                    let _ = writeln!(ndjson, "{doc}");
                }
                let gz = gzip_compress(ndjson.as_bytes())?;
                let resp = send_raw(
                    client,
                    "POST",
                    "/_bulk",
                    &[("refresh", "true")],
                    &[
                        (CONTENT_TYPE.as_str(), "application/x-ndjson"),
                        (CONTENT_ENCODING.as_str(), "gzip"),
                        (ACCEPT_ENCODING.as_str(), "gzip"),
                        (USER_AGENT.as_str(), ua),
                    ],
                    Some(gz),
                )
                .await?;
                let (bulk_json, enc) = decode_possibly_gzip_json(&resp, "fluent-bit ds bulk")?;
                if resp.status != 200 {
                    return Err(format!("expected 200, got {}: {bulk_json}", resp.status));
                }
                let (ok, d, r) = count_bulk_items(&bulk_json, "create")?;
                if bulk_json["errors"] != false || d > 0 || r > 0 {
                    return Err(format!(
                        "bulk errors (enc={enc}): ok={ok}, dropped={d}, retries={r}"
                    ));
                }
                total_ok += ok;
            }
            if total_ok != ds_events {
                return Err(format!("expected {ds_events} items, got {total_ok}"));
            }
            Ok(format!(
                "indexed {total_ok} Data Stream events via gzip _bulk"
            ))
        },
    )
    .await;
    if c_ds_bulk.passed {
        emitted += ds_events;
    } else {
        dropped += ds_events;
    }
    checks.push(c_ds_bulk);

    // 1d. Gzip-compressed `_bulk` NDJSON (`index` into standard index).
    let std_events = 40usize;
    let c_std_bulk = run_check(
        "fluent-bit.bulk-gzip-index",
        "Gzip _bulk index into standard index fluentbit-std-logs",
        async {
            let mut total_ok = 0usize;
            for batch_start in (0..std_events).step_by(20) {
                let mut ndjson = String::new();
                for i in batch_start..(batch_start + 20).min(std_events) {
                    let _ = writeln!(
                        ndjson,
                        r#"{{"index":{{"_index":"{FLUENT_BIT_STD_INDEX}"}}}}"#
                    );
                    let doc = json!({
                        "@timestamp": format!("2026-12-20T10:15:{:02}Z", i % 60),
                        "tag": "sys.worker.stdout",
                        "level": if i % 8 == 0 { "WARN" } else { "INFO" },
                        "service": "worker-pool",
                        "status_code": 200,
                        "latency_ms": 5.0 + (i % 10) as f64,
                        "message": format!("fluent-bit std log {i}")
                    });
                    let _ = writeln!(ndjson, "{doc}");
                }
                let gz = gzip_compress(ndjson.as_bytes())?;
                let resp = send_raw(
                    client,
                    "POST",
                    "/_bulk",
                    &[("refresh", "true")],
                    &[
                        (CONTENT_TYPE.as_str(), "application/x-ndjson"),
                        (CONTENT_ENCODING.as_str(), "gzip"),
                        (ACCEPT_ENCODING.as_str(), "gzip"),
                        (USER_AGENT.as_str(), ua),
                    ],
                    Some(gz),
                )
                .await?;
                let (bulk_json, _enc) = decode_possibly_gzip_json(&resp, "fluent-bit std bulk")?;
                if resp.status != 200 {
                    return Err(format!("expected 200, got {}: {bulk_json}", resp.status));
                }
                let (ok, d, r) = count_bulk_items(&bulk_json, "index")?;
                if bulk_json["errors"] != false || d > 0 || r > 0 {
                    return Err(format!("bulk errors: ok={ok}, dropped={d}, retries={r}"));
                }
                total_ok += ok;
            }
            if total_ok != std_events {
                return Err(format!("expected {std_events} items, got {total_ok}"));
            }
            Ok(format!("indexed {total_ok} standard events via gzip _bulk"))
        },
    )
    .await;
    if c_std_bulk.passed {
        emitted += std_events;
    } else {
        dropped += std_events;
    }
    checks.push(c_std_bulk);

    // 1e. Verify 100% searchable + Include_Tag_Key preserved.
    let c_search = run_check(
        "fluent-bit.search-verify",
        "Verify 100% Fluent Bit events searchable with tag key",
        async {
            let ds_hits = search_total_hits(client, FLUENT_BIT_DS_INDEX, ua).await?;
            let std_hits = search_total_hits(client, FLUENT_BIT_STD_INDEX, ua).await?;

            // Verify tag key present on Data Stream sample.
            let resp = send_raw(
                client,
                "POST",
                &format!("/{FLUENT_BIT_DS_INDEX}/_search"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(
                    json!({
                        "size": 1,
                        "query": { "term": { "tag": "app.web.access" } }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let body = expect_json_status(&resp, 200, "fluent-bit tag query")?;
            let tag_hits = body["hits"]["total"]["value"].as_u64().unwrap_or(0) as usize;
            if tag_hits != ds_events {
                return Err(format!(
                    "expected {ds_events} docs with tag=app.web.access, got {tag_hits}"
                ));
            }
            if ds_hits != ds_events || std_hits != std_events {
                return Err(format!(
                    "count mismatch: ds={ds_hits}/{ds_events}, std={std_hits}/{std_events}"
                ));
            }
            Ok(format!(
                "searchable ds={ds_hits}, std={std_hits}, tag verified"
            ))
        },
    )
    .await;
    if c_search.passed {
        searchable = ds_events + std_events;
    } else {
        retries += 0;
    }
    checks.push(c_search);

    finalize_pipeline(
        ShipperPipelineId::FluentBit,
        emitted,
        searchable,
        dropped,
        retries,
        0,
        checks,
    )
}

// ---------------------------------------------------------------------------
// 2. Logstash (`logstash-output-opensearch`)
// ---------------------------------------------------------------------------

async fn run_logstash_pipeline(client: &ConformanceHttpClient) -> ShipperPipelineResult {
    let ua = ShipperPipelineId::Logstash.user_agent();
    let mut checks = Vec::new();
    let mut emitted = 0usize;
    let mut searchable = 0usize;
    let mut dropped = 0usize;
    let retries = 0usize;

    // 2a. Initial `GET /` version sniff (`3.10.1`).
    checks.push(
        run_check(
            "logstash.sniff-version",
            "GET / version sniff (3.10.1)",
            async {
                let resp =
                    send_raw(client, "GET", "/", &[], &[(USER_AGENT.as_str(), ua)], None).await?;
                let json = expect_json_status(&resp, 200, "logstash GET /")?;
                let dist = json["version"]["distribution"].as_str().unwrap_or("");
                let num = json["version"]["number"].as_str().unwrap_or("");
                let lucene = json["version"]["lucene_version"].as_str().unwrap_or("");
                if dist != "opensearch"
                    || num != SHIPPERS_TARGET_OPENSEARCH_VERSION
                    || lucene != SHIPPERS_TARGET_LUCENE_VERSION
                {
                    return Err(format!(
                        "unexpected version handshake: dist={dist}, number={num}, lucene={lucene}"
                    ));
                }
                Ok(format!("sniffed {dist} {num} (lucene {lucene})"))
            },
        )
        .await,
    );

    // 2b. Index template management via `_index_template`.
    checks.push(
        run_check(
            "logstash.index-template",
            "Manage _index_template/logstash-ecs-template",
            async {
                let head_before = send_raw(
                    client,
                    "HEAD",
                    "/_index_template/logstash-ecs-template",
                    &[],
                    &[(USER_AGENT.as_str(), ua)],
                    None,
                )
                .await?;
                if head_before.status != 404 {
                    return Err(format!(
                        "expected 404 before template install, got {}",
                        head_before.status
                    ));
                }

                let tpl = json!({
                    "index_patterns": ["logstash-events-*"],
                    "template": {
                        "mappings": {
                            "properties": {
                                "@timestamp": { "type": "date" },
                                "service": { "type": "keyword" },
                                "level": { "type": "keyword" },
                                "status_code": { "type": "long" },
                                "latency_ms": { "type": "double" },
                                "message": { "type": "text" },
                                "metadata": {
                                    "properties": {
                                        "host": { "type": "keyword" },
                                        "env": { "type": "keyword" },
                                        "region": { "type": "keyword" },
                                        "pod": { "type": "keyword" }
                                    }
                                }
                            }
                        }
                    }
                })
                .to_string()
                .into_bytes();
                let put_resp = send_raw(
                    client,
                    "PUT",
                    "/_index_template/logstash-ecs-template",
                    &[],
                    &[
                        (CONTENT_TYPE.as_str(), "application/json"),
                        (USER_AGENT.as_str(), ua),
                    ],
                    Some(tpl),
                )
                .await?;
                let put_json = expect_json_status(&put_resp, 200, "logstash put template")?;
                if put_json["acknowledged"] != true {
                    return Err(format!("template not acknowledged: {put_json}"));
                }

                let head_after = send_raw(
                    client,
                    "HEAD",
                    "/_index_template/logstash-ecs-template",
                    &[],
                    &[(USER_AGENT.as_str(), ua)],
                    None,
                )
                .await?;
                if head_after.status != 200 {
                    return Err(format!(
                        "expected 200 after template install, got {}",
                        head_after.status
                    ));
                }
                Ok("template installed and verified via HEAD".to_owned())
            },
        )
        .await,
    );

    // 2c. Batched `_bulk` ingest with `@timestamp` and structured metadata.
    let ls_events = 120usize;
    let c_bulk = run_check(
        "logstash.bulk-ingest",
        "Batched _bulk ingest with @timestamp and structured metadata",
        async {
            let mut total_ok = 0usize;
            for batch_start in (0..ls_events).step_by(40) {
                let mut ndjson = String::new();
                for i in batch_start..(batch_start + 40).min(ls_events) {
                    let _ = writeln!(ndjson, r#"{{"index":{{"_index":"{LOGSTASH_INDEX}"}}}}"#);
                    let is_err = i % 12 == 0;
                    let minute = (i / 10) % 60;
                    let second = (i * 5) % 60;
                    let doc = json!({
                        "@timestamp": format!("2026-12-20T11:{minute:02}:{second:02}Z"),
                        "service": match i % 3 {
                            0 => "checkout-api",
                            1 => "inventory-svc",
                            _ => "payment-core",
                        },
                        "level": if is_err { "ERROR" } else { "INFO" },
                        "status_code": if is_err { 500 } else { 200 },
                        "latency_ms": 18.0 + (i % 30) as f64 * 2.5,
                        "message": format!("logstash structured event {i}"),
                        "metadata": {
                            "host": format!("node-{:02}.prod", (i % 4) + 1),
                            "env": "production",
                            "region": if i % 2 == 0 { "eu-central-1" } else { "us-east-1" },
                            "pod": format!("api-pod-{}", i % 6)
                        }
                    });
                    let _ = writeln!(ndjson, "{doc}");
                }
                let resp = send_raw(
                    client,
                    "POST",
                    "/_bulk",
                    &[],
                    &[
                        (CONTENT_TYPE.as_str(), "application/x-ndjson"),
                        (USER_AGENT.as_str(), ua),
                    ],
                    Some(ndjson.into_bytes()),
                )
                .await?;
                let bulk_json = expect_json_status(&resp, 200, "logstash bulk")?;
                let (ok, d, r) = count_bulk_items(&bulk_json, "index")?;
                if bulk_json["errors"] != false || d > 0 || r > 0 {
                    return Err(format!("bulk errors: ok={ok}, dropped={d}, retries={r}"));
                }
                total_ok += ok;
            }
            if total_ok != ls_events {
                return Err(format!("expected {ls_events} items, got {total_ok}"));
            }
            Ok(format!("indexed {total_ok} events in 3 batches"))
        },
    )
    .await;
    if c_bulk.passed {
        emitted = ls_events;
    } else {
        dropped = ls_events;
    }
    checks.push(c_bulk);

    // 2d. Explicit `_refresh` + verify 100% searchable including structured metadata.
    let c_refresh_search = run_check(
        "logstash.refresh-and-search",
        "Explicit _refresh and verify 100% searchable events",
        async {
            let ref_resp = send_raw(
                client,
                "POST",
                &format!("/{LOGSTASH_INDEX}/_refresh"),
                &[],
                &[(USER_AGENT.as_str(), ua)],
                None,
            )
            .await?;
            expect_json_status(&ref_resp, 200, "logstash refresh")?;

            let hits = search_total_hits(client, LOGSTASH_INDEX, ua).await?;
            if hits != ls_events {
                return Err(format!("expected {ls_events} hits, got {hits}"));
            }

            let meta_resp = send_raw(
                client,
                "POST",
                &format!("/{LOGSTASH_INDEX}/_search"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(
                    json!({
                        "size": 0,
                        "query": { "term": { "metadata.env": "production" } }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let meta_json = expect_json_status(&meta_resp, 200, "logstash metadata search")?;
            let meta_hits = meta_json["hits"]["total"]["value"].as_u64().unwrap_or(0) as usize;
            if meta_hits != ls_events {
                return Err(format!(
                    "expected {ls_events} docs matching metadata.env=production, got {meta_hits}"
                ));
            }
            Ok(format!("refreshed & verified {hits}/{ls_events} events"))
        },
    )
    .await;
    if c_refresh_search.passed {
        searchable = ls_events;
    }
    checks.push(c_refresh_search);

    finalize_pipeline(
        ShipperPipelineId::Logstash,
        emitted,
        searchable,
        dropped,
        retries,
        0,
        checks,
    )
}

// ---------------------------------------------------------------------------
// 3. OpenSearch Data Prepper (`opensearch` sink)
// ---------------------------------------------------------------------------

async fn run_data_prepper_pipeline(client: &ConformanceHttpClient) -> ShipperPipelineResult {
    let ua = ShipperPipelineId::DataPrepper.user_agent();
    let mut checks = Vec::new();
    let mut emitted = 0usize;
    let mut searchable = 0usize;
    let mut dropped = 0usize;
    let retries = 0usize;

    // 3a. OTel trace (`otel-v1-apm-span-*`) and log (`logs-otel-v1-*`) templates & index setup.
    checks.push(
        run_check(
            "data-prepper.otel-setup",
            "Setup OTel span and log templates/indices",
            async {
                let span_tpl = json!({
                    "index_patterns": ["otel-v1-apm-span-*"],
                    "template": {
                        "mappings": {
                            "properties": {
                                "traceId": { "type": "keyword" },
                                "spanId": { "type": "keyword" },
                                "parentSpanId": { "type": "keyword" },
                                "name": { "type": "keyword" },
                                "kind": { "type": "keyword" },
                                "startTime": { "type": "date" },
                                "endTime": { "type": "date" },
                                "durationInNanos": { "type": "long" },
                                "serviceName": { "type": "keyword" },
                                "status": {
                                    "properties": {
                                        "code": { "type": "keyword" }
                                    }
                                }
                            }
                        }
                    }
                })
                .to_string()
                .into_bytes();
                let r1 = send_raw(
                    client,
                    "PUT",
                    "/_index_template/otel-v1-apm-span-template",
                    &[],
                    &[
                        (CONTENT_TYPE.as_str(), "application/json"),
                        (USER_AGENT.as_str(), ua),
                    ],
                    Some(span_tpl),
                )
                .await?;
                expect_json_status(&r1, 200, "data-prepper span template")?;

                let r2 = send_raw(
                    client,
                    "PUT",
                    &format!("/{DATA_PREPPER_SPAN_INDEX}"),
                    &[],
                    &[
                        (CONTENT_TYPE.as_str(), "application/json"),
                        (USER_AGENT.as_str(), ua),
                    ],
                    Some(b"{}".to_vec()),
                )
                .await?;
                expect_json_status(&r2, 200, "data-prepper span index")?;

                let log_tpl = json!({
                    "index_patterns": ["logs-otel-v1-*"],
                    "data_stream": {},
                    "template": {
                        "mappings": {
                            "properties": {
                                "@timestamp": { "type": "date" },
                                "traceId": { "type": "keyword" },
                                "spanId": { "type": "keyword" },
                                "serviceName": { "type": "keyword" },
                                "severityText": { "type": "keyword" },
                                "body": { "type": "text" }
                            }
                        }
                    }
                })
                .to_string()
                .into_bytes();
                let r3 = send_raw(
                    client,
                    "PUT",
                    "/_index_template/logs-otel-v1-template",
                    &[],
                    &[
                        (CONTENT_TYPE.as_str(), "application/json"),
                        (USER_AGENT.as_str(), ua),
                    ],
                    Some(log_tpl),
                )
                .await?;
                expect_json_status(&r3, 200, "data-prepper log template")?;
                Ok("OTel span index and log data stream template ready".to_owned())
            },
        )
        .await,
    );

    // 3b. Ingest 60 OTel spans and 40 OTel logs via `_bulk`.
    let span_count = 60usize;
    let log_count = 40usize;
    let c_spans = run_check(
        "data-prepper.bulk-spans",
        "Ingest 60 OTel spans into otel-v1-apm-span-000001",
        async {
            let mut ndjson = String::new();
            for i in 0..span_count {
                let _ = writeln!(
                    ndjson,
                    r#"{{"index":{{"_index":"{DATA_PREPPER_SPAN_INDEX}"}}}}"#
                );
                let service = match i % 4 {
                    0 => "frontend",
                    1 => "order-service",
                    2 => "payment-service",
                    _ => "shipping-service",
                };
                let is_err = i % 15 == 0;
                let doc = json!({
                    "traceId": format!("{:032x}", i + 1),
                    "spanId": format!("{:016x}", i + 100),
                    "parentSpanId": "",
                    "name": "HTTP GET /api/v1/items",
                    "kind": "SPAN_KIND_SERVER",
                    "startTime": format!("2026-12-20T12:{:02}:00Z", i % 60),
                    "endTime": format!("2026-12-20T12:{:02}:01Z", i % 60),
                    "durationInNanos": 1_500_000_i64 + (i as i64 * 850_000),
                    "serviceName": service,
                    "status": {
                        "code": if is_err { "STATUS_CODE_ERROR" } else { "STATUS_CODE_OK" }
                    }
                });
                let _ = writeln!(ndjson, "{doc}");
            }
            let resp = send_raw(
                client,
                "POST",
                "/_bulk",
                &[("refresh", "true")],
                &[
                    (CONTENT_TYPE.as_str(), "application/x-ndjson"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(ndjson.into_bytes()),
            )
            .await?;
            let bulk_json = expect_json_status(&resp, 200, "data-prepper spans bulk")?;
            let (ok, d, r) = count_bulk_items(&bulk_json, "index")?;
            if bulk_json["errors"] != false || d > 0 || r > 0 || ok != span_count {
                return Err(format!(
                    "span bulk mismatch: ok={ok}/{span_count}, dropped={d}, retries={r}"
                ));
            }
            Ok(format!("indexed {ok} OTel spans"))
        },
    )
    .await;
    if c_spans.passed {
        emitted += span_count;
    } else {
        dropped += span_count;
    }
    checks.push(c_spans);

    let c_logs = run_check(
        "data-prepper.bulk-logs",
        "Ingest 40 OTel logs into logs-otel-v1-app",
        async {
            let mut ndjson = String::new();
            for i in 0..log_count {
                let _ = writeln!(
                    ndjson,
                    r#"{{"create":{{"_index":"{DATA_PREPPER_LOG_INDEX}"}}}}"#
                );
                let doc = json!({
                    "@timestamp": format!("2026-12-20T12:{:02}:30Z", i % 60),
                    "traceId": format!("{:032x}", i + 1),
                    "spanId": format!("{:016x}", i + 100),
                    "serviceName": if i % 2 == 0 { "order-service" } else { "payment-service" },
                    "severityText": if i % 10 == 0 { "ERROR" } else { "INFO" },
                    "body": format!("otel log correlated with span {i}")
                });
                let _ = writeln!(ndjson, "{doc}");
            }
            let resp = send_raw(
                client,
                "POST",
                "/_bulk",
                &[("refresh", "true")],
                &[
                    (CONTENT_TYPE.as_str(), "application/x-ndjson"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(ndjson.into_bytes()),
            )
            .await?;
            let bulk_json = expect_json_status(&resp, 200, "data-prepper logs bulk")?;
            let (ok, d, r) = count_bulk_items(&bulk_json, "create")?;
            if bulk_json["errors"] != false || d > 0 || r > 0 || ok != log_count {
                return Err(format!(
                    "log bulk mismatch: ok={ok}/{log_count}, dropped={d}, retries={r}"
                ));
            }
            Ok(format!("indexed {ok} OTel logs"))
        },
    )
    .await;
    if c_logs.passed {
        emitted += log_count;
    } else {
        dropped += log_count;
    }
    checks.push(c_logs);

    // 3c. Query spans & logs verifying zero schema mismatches.
    let c_verify = run_check(
        "data-prepper.schema-verify",
        "Verify 100% OTel spans & logs queryable with exact schema",
        async {
            let span_hits = search_total_hits(client, DATA_PREPPER_SPAN_INDEX, ua).await?;
            let log_hits = search_total_hits(client, DATA_PREPPER_LOG_INDEX, ua).await?;
            if span_hits != span_count || log_hits != log_count {
                return Err(format!(
                    "count mismatch: spans={span_hits}/{span_count}, logs={log_hits}/{log_count}"
                ));
            }

            let err_resp = send_raw(
                client,
                "POST",
                &format!("/{DATA_PREPPER_SPAN_INDEX}/_search"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(
                    json!({
                        "size": 1,
                        "query": { "term": { "status.code": "STATUS_CODE_ERROR" } }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let err_json = expect_json_status(&err_resp, 200, "data-prepper error span query")?;
            let err_hits = err_json["hits"]["total"]["value"].as_u64().unwrap_or(0) as usize;
            if err_hits != 4 {
                return Err(format!(
                    "expected 4 STATUS_CODE_ERROR spans, got {err_hits}"
                ));
            }
            let sample = &err_json["hits"]["hits"][0]["_source"];
            if !sample["durationInNanos"].is_i64() && !sample["durationInNanos"].is_u64() {
                return Err(format!("durationInNanos schema mismatch: {sample}"));
            }
            if !sample["traceId"].is_string() || !sample["spanId"].is_string() {
                return Err(format!("traceId/spanId schema mismatch: {sample}"));
            }
            Ok(format!(
                "verified spans={span_hits}, logs={log_hits}, error_spans={err_hits}"
            ))
        },
    )
    .await;
    if c_verify.passed {
        searchable = span_count + log_count;
    }
    checks.push(c_verify);

    finalize_pipeline(
        ShipperPipelineId::DataPrepper,
        emitted,
        searchable,
        dropped,
        retries,
        0,
        checks,
    )
}

// ---------------------------------------------------------------------------
// 4. Grafana OpenSearch Datasource
// ---------------------------------------------------------------------------

async fn run_grafana_pipeline(client: &ConformanceHttpClient) -> ShipperPipelineResult {
    let ua = ShipperPipelineId::Grafana.user_agent();
    let mut checks = Vec::new();
    let mut panels_passed = 0usize;

    // 4a. Datasource health check: GET / + GET /_cat/indices?format=json.
    checks.push(
        run_check(
            "grafana.health-check",
            "Health check (GET / and GET /_cat/indices)",
            async {
                let root =
                    send_raw(client, "GET", "/", &[], &[(USER_AGENT.as_str(), ua)], None).await?;
                let root_json = expect_json_status(&root, 200, "grafana GET /")?;
                if root_json["version"]["number"] != SHIPPERS_TARGET_OPENSEARCH_VERSION {
                    return Err(format!("unexpected version: {}", root_json["version"]));
                }

                let cat = send_raw(
                    client,
                    "GET",
                    "/_cat/indices",
                    &[("format", "json")],
                    &[(USER_AGENT.as_str(), ua)],
                    None,
                )
                .await?;
                let cat_json = expect_json_status(&cat, 200, "grafana _cat/indices")?;
                let arr = cat_json
                    .as_array()
                    .ok_or_else(|| "expected JSON array from _cat/indices".to_owned())?;
                if arr.is_empty() {
                    return Err("_cat/indices returned empty list".to_owned());
                }
                Ok(format!("healthy, {} indices visible", arr.len()))
            },
        )
        .await,
    );

    // 4b. Panel 1: Lucene `query_string` over Logstash events.
    let p_lucene = run_check(
        "grafana.panel-lucene",
        "Panel: Lucene query_string (ERROR or 5xx logs)",
        async {
            let resp = send_raw(
                client,
                "POST",
                &format!("/{LOGSTASH_INDEX}/_search"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(
                    json!({
                        "size": 10,
                        "query": {
                            "query_string": {
                                "query": "level:ERROR OR status_code:>=500"
                            }
                        }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let body = expect_json_status(&resp, 200, "grafana lucene query")?;
            let total = body["hits"]["total"]["value"].as_u64().unwrap_or(0);
            if total != 10 {
                return Err(format!(
                    "expected 10 ERROR/5xx logstash events, got {total}"
                ));
            }
            Ok(format!("matched {total} error logs"))
        },
    )
    .await;
    if p_lucene.passed {
        panels_passed += 1;
    }
    checks.push(p_lucene);

    // 4c. Panel 2: PPL query (`POST /_plugins/_ppl`) over Logstash events.
    let p_ppl = run_check(
        "grafana.panel-ppl",
        "Panel: PPL query (POST /_plugins/_ppl stats by service)",
        async {
            let ppl_query =
                format!("source = `{LOGSTASH_INDEX}` | stats count() as total by service");
            let resp = send_raw(
                client,
                "POST",
                "/_plugins/_ppl",
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(json!({ "query": ppl_query }).to_string().into_bytes()),
            )
            .await?;
            let body = expect_json_status(&resp, 200, "grafana ppl query")?;
            let rows = body["datarows"]
                .as_array()
                .ok_or_else(|| format!("missing datarows in PPL response: {body}"))?;
            if rows.len() < 3 {
                return Err(format!(
                    "expected >= 3 service rows from PPL, got {}",
                    rows.len()
                ));
            }
            Ok(format!("PPL returned {} service groups", rows.len()))
        },
    )
    .await;
    if p_ppl.passed {
        panels_passed += 1;
    }
    checks.push(p_ppl);

    // 4d. Panel 3: `date_histogram` time-series panel aggregation over Fluent Bit Data Stream.
    let p_date_hist = run_check(
        "grafana.panel-date-histogram",
        "Panel: date_histogram time-series over Fluent Bit logs",
        async {
            let resp = send_raw(
                client,
                "POST",
                &format!("/{FLUENT_BIT_DS_INDEX}/_search"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(
                    json!({
                        "size": 0,
                        "aggs": {
                            "over_time": {
                                "date_histogram": {
                                    "field": "@timestamp",
                                    "fixed_interval": "1m"
                                }
                            }
                        }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let body = expect_json_status(&resp, 200, "grafana date_histogram")?;
            let buckets = body["aggregations"]["over_time"]["buckets"]
                .as_array()
                .ok_or_else(|| format!("missing date_histogram buckets: {body}"))?;
            let doc_sum: u64 = buckets.iter().filter_map(|b| b["doc_count"].as_u64()).sum();
            if buckets.is_empty() || doc_sum != 60 {
                return Err(format!(
                    "expected non-empty buckets summing to 60, got len={} sum={doc_sum}",
                    buckets.len()
                ));
            }
            Ok(format!("{} time buckets, sum={doc_sum}", buckets.len()))
        },
    )
    .await;
    if p_date_hist.passed {
        panels_passed += 1;
    }
    checks.push(p_date_hist);

    // 4e. Panel 4: `terms` top-N breakdown over Data Prepper spans.
    let p_terms = run_check(
        "grafana.panel-terms",
        "Panel: terms top-N breakdown by serviceName",
        async {
            let resp = send_raw(
                client,
                "POST",
                &format!("/{DATA_PREPPER_SPAN_INDEX}/_search"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(
                    json!({
                        "size": 0,
                        "aggs": {
                            "top_services": {
                                "terms": {
                                    "field": "serviceName",
                                    "size": 5
                                }
                            }
                        }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let body = expect_json_status(&resp, 200, "grafana terms agg")?;
            let buckets = body["aggregations"]["top_services"]["buckets"]
                .as_array()
                .ok_or_else(|| format!("missing terms buckets: {body}"))?;
            if buckets.len() != 4 {
                return Err(format!("expected 4 service buckets, got {}", buckets.len()));
            }
            let doc_sum: u64 = buckets.iter().filter_map(|b| b["doc_count"].as_u64()).sum();
            if doc_sum != 60 {
                return Err(format!(
                    "expected 60 total spans across buckets, got {doc_sum}"
                ));
            }
            Ok(format!("{} service buckets, sum={doc_sum}", buckets.len()))
        },
    )
    .await;
    if p_terms.passed {
        panels_passed += 1;
    }
    checks.push(p_terms);

    // 4f. Panel 5: `percentiles` latency panel aggregation over Data Prepper span durations.
    let p_pct = run_check(
        "grafana.panel-percentiles",
        "Panel: percentiles latency aggregation (p50/p95/p99)",
        async {
            let resp = send_raw(
                client,
                "POST",
                &format!("/{DATA_PREPPER_SPAN_INDEX}/_search"),
                &[],
                &[
                    (CONTENT_TYPE.as_str(), "application/json"),
                    (USER_AGENT.as_str(), ua),
                ],
                Some(
                    json!({
                        "size": 0,
                        "aggs": {
                            "latency_pct": {
                                "percentiles": {
                                    "field": "durationInNanos",
                                    "percents": [50, 95, 99]
                                }
                            }
                        }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let body = expect_json_status(&resp, 200, "grafana percentiles agg")?;
            let values = body["aggregations"]["latency_pct"]["values"]
                .as_object()
                .ok_or_else(|| format!("missing percentiles values: {body}"))?;
            let p50 = values
                .get("50.0")
                .or_else(|| values.get("50"))
                .and_then(Value::as_f64);
            let p95 = values
                .get("95.0")
                .or_else(|| values.get("95"))
                .and_then(Value::as_f64);
            let p99 = values
                .get("99.0")
                .or_else(|| values.get("99"))
                .and_then(Value::as_f64);
            let (Some(p50), Some(p95), Some(p99)) = (p50, p95, p99) else {
                return Err(format!("incomplete percentile keys: {values:?}"));
            };
            if !(p50 <= p95 && p95 <= p99 && p50 > 0.0) {
                return Err(format!(
                    "non-monotonic percentiles: p50={p50}, p95={p95}, p99={p99}"
                ));
            }
            Ok(format!("p50={p50:.0}ns, p95={p95:.0}ns, p99={p99:.0}ns"))
        },
    )
    .await;
    if p_pct.passed {
        panels_passed += 1;
    }
    checks.push(p_pct);

    finalize_pipeline(
        ShipperPipelineId::Grafana,
        0,
        0,
        0,
        0,
        panels_passed,
        checks,
    )
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn finalize_pipeline(
    pipeline: ShipperPipelineId,
    events_emitted: usize,
    events_searchable: usize,
    dropped_events: usize,
    ingest_retries: usize,
    panels_passed: usize,
    checks: Vec<ShipperCheckResult>,
) -> ShipperPipelineResult {
    let passed_checks = checks.iter().filter(|c| c.passed).count();
    let failed_checks = checks.len() - passed_checks;
    ShipperPipelineResult {
        pipeline,
        user_agent: pipeline.user_agent().to_owned(),
        events_emitted,
        events_searchable,
        dropped_events,
        ingest_retries,
        panels_passed,
        passed: failed_checks == 0 && dropped_events == 0 && ingest_retries == 0,
        passed_checks,
        failed_checks,
        checks,
    }
}

async fn start_primary_node(data_dir: &Path) -> Result<QuorixNode, String> {
    QuorixNode::start(NodeConfig {
        node_name: "quorix-shippers-e2e".to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![data_dir.to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .map_err(|e| e.to_string())
}

fn test_breakers() -> CircuitBreakerRegistry {
    let budget = MemoryBudget::from_total_bytes(512 * 1024 * 1024, Default::default());
    CircuitBreakerRegistry::from_budget(&budget)
}

async fn run_check<F>(id: &str, name: &str, fut: F) -> ShipperCheckResult
where
    F: std::future::Future<Output = Result<String, String>>,
{
    let start = Instant::now();
    match fut.await {
        Ok(detail) => ShipperCheckResult {
            id: id.to_owned(),
            name: name.to_owned(),
            passed: true,
            duration_ms: start.elapsed().as_millis() as u64,
            detail: Some(detail),
            error: None,
        },
        Err(error) => ShipperCheckResult {
            id: id.to_owned(),
            name: name.to_owned(),
            passed: false,
            duration_ms: start.elapsed().as_millis() as u64,
            detail: None,
            error: Some(error),
        },
    }
}

async fn send_raw(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> Result<HttpResponse, String> {
    client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: query
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            headers: headers
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            body,
        })
        .await
        .map_err(|e| e.to_string())
}

fn expect_json_status(resp: &HttpResponse, expected: u16, ctx: &str) -> Result<Value, String> {
    if resp.status != expected {
        return Err(format!(
            "{ctx}: expected HTTP {expected}, got {} ({})",
            resp.status,
            resp.body_text()
        ));
    }
    resp.body_json()
        .ok_or_else(|| format!("{ctx}: expected JSON response body"))
}

fn gzip_compress(plain: &[u8]) -> Result<Vec<u8>, String> {
    compress_response_body(ContentEncoding::Gzip, plain).map_err(|e| e.to_string())
}

fn decode_possibly_gzip_json(resp: &HttpResponse, ctx: &str) -> Result<(Value, String), String> {
    let enc = resp
        .header(CONTENT_ENCODING.as_str())
        .unwrap_or("identity")
        .to_ascii_lowercase();
    let plain = if enc == "gzip" || enc == "x-gzip" {
        let breakers = test_breakers();
        let (decoded, _guard) = decompress_request_body(
            ContentEncoding::Gzip,
            Bytes::copy_from_slice(&resp.body),
            64 * 1024 * 1024,
            &breakers,
            None,
        )
        .map_err(|e| format!("{ctx}: gzip response decode failed: {e}"))?;
        decoded.to_vec()
    } else {
        resp.body.clone()
    };
    let value: Value = serde_json::from_slice(&plain)
        .map_err(|e| format!("{ctx}: JSON parse failed ({enc}): {e}"))?;
    Ok((value, enc))
}

fn count_bulk_items(
    bulk_json: &Value,
    expected_action: &str,
) -> Result<(usize, usize, usize), String> {
    let items = bulk_json["items"]
        .as_array()
        .ok_or_else(|| format!("missing items array in bulk response: {bulk_json}"))?;
    let mut ok = 0usize;
    let mut dropped = 0usize;
    let mut retries = 0usize;
    for item in items {
        let entry = &item[expected_action];
        let status = entry["status"].as_u64().unwrap_or(0);
        if status == 200 || status == 201 {
            ok += 1;
        } else if status == 429 || status >= 500 {
            retries += 1;
        } else {
            dropped += 1;
        }
    }
    Ok((ok, dropped, retries))
}

async fn search_total_hits(
    client: &ConformanceHttpClient,
    index: &str,
    user_agent: &str,
) -> Result<usize, String> {
    let resp = send_raw(
        client,
        "POST",
        &format!("/{index}/_search"),
        &[],
        &[
            (CONTENT_TYPE.as_str(), "application/json"),
            (USER_AGENT.as_str(), user_agent),
        ],
        Some(json!({ "size": 0 }).to_string().into_bytes()),
    )
    .await?;
    let body = expect_json_status(&resp, 200, &format!("search {index}"))?;
    Ok(body["hits"]["total"]["value"].as_u64().unwrap_or(0) as usize)
}
