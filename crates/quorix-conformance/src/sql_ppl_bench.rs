//! Deterministic SQL/PPL analytical aggregation benchmark harness.
//!
//! Generates a reproducible synthetic dataset, seeds it into a live in-process
//! [`QuorixHttpServer`] backed by the real single-node engine, and executes analytical
//! `COUNT` / `SUM` / `AVG` / `GROUP BY` queries through `POST /_plugins/_sql` and
//! `POST /_plugins/_ppl` (internally backed by DataFusion `QuorixScanExec` and the custom
//! PPL execution-plan operators). Reports rows/sec plus p50/p95/p99 latency.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_common::{BreakerLimits, CircuitBreakerRegistry, FieldId, SegmentUlid};
use quorix_http::{
    HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine, UnifiedHttpHandler,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::{ConformanceHttpClient, HttpRequest};
use crate::painless_bench::SplitMix64;
use crate::vector_bench::LatencySummary;

/// Default row count for a full-scale local benchmark run (`QUORIX_SQL_PPL_BENCH_ROWS`).
pub const DEFAULT_SQL_PPL_BENCH_ROWS: usize = 100_000;

/// Scaled fast row count used by CI tests.
pub const CI_SQL_PPL_BENCH_ROWS: usize = 2_000;

/// Default query count for a full-scale local benchmark run (`QUORIX_SQL_PPL_BENCH_QUERIES`).
pub const DEFAULT_SQL_PPL_BENCH_QUERIES: usize = 100;

/// Scaled fast query count used by CI tests.
pub const CI_SQL_PPL_BENCH_QUERIES: usize = 12;

/// Default deterministic PRNG seed for the synthetic analytics dataset.
pub const DEFAULT_SQL_PPL_BENCH_SEED: u64 = 0x5155_4F52_4958_0142;

/// Query engine used by a benchmark query template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlPplBenchEngine {
    /// Executed through `POST /_plugins/_sql` (DataFusion `QuorixScanExec`).
    Sql,
    /// Executed through `POST /_plugins/_ppl` (custom PPL execution plan over `QuorixScanExec`).
    Ppl,
}

/// Single analytical aggregation query template exercised by the benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqlPplBenchQuery {
    /// Stable template identifier.
    pub name: &'static str,
    /// Execution engine.
    pub engine: SqlPplBenchEngine,
    /// SQL or PPL source text.
    pub text: &'static str,
}

/// Built-in analytical query templates cycling during the benchmark run.
pub const SQL_PPL_BENCH_QUERIES: &[SqlPplBenchQuery] = &[
    SqlPplBenchQuery {
        name: "sql_count_sum_avg",
        engine: SqlPplBenchEngine::Sql,
        text: "SELECT COUNT(*) AS cnt, SUM(amount) AS total_amount, \
               AVG(latency) AS avg_latency FROM bench_index",
    },
    SqlPplBenchQuery {
        name: "sql_group_by_dept",
        engine: SqlPplBenchEngine::Sql,
        text: "SELECT dept, COUNT(*) AS cnt, SUM(amount) AS total_amount, \
               AVG(latency) AS avg_latency FROM bench_index GROUP BY dept",
    },
    SqlPplBenchQuery {
        name: "sql_group_by_dept_region_filtered",
        engine: SqlPplBenchEngine::Sql,
        text: "SELECT dept, region, COUNT(*) AS cnt, SUM(amount) AS total_amount \
               FROM bench_index WHERE status >= 400 GROUP BY dept, region \
               ORDER BY total_amount DESC LIMIT 10",
    },
    SqlPplBenchQuery {
        name: "ppl_stats_by_dept",
        engine: SqlPplBenchEngine::Ppl,
        text: "source=bench_index | stats count() as cnt, sum(amount) as total_amount, \
               avg(latency) as avg_latency by dept | sort + dept",
    },
    SqlPplBenchQuery {
        name: "ppl_stats_by_region",
        engine: SqlPplBenchEngine::Ppl,
        text: "source=bench_index | stats count() as cnt, min(amount) as min_amount, \
               max(amount) as max_amount by region | sort + region",
    },
];

/// Configuration for a SQL/PPL analytical aggregation benchmark run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlPplBenchConfig {
    /// Human-readable profile name.
    pub profile_name: String,
    /// Number of synthetic documents generated and scanned by each query.
    pub rows: usize,
    /// Total number of timed query executions (cycling through templates).
    pub queries: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl SqlPplBenchConfig {
    /// Full-scale local benchmark profile.
    #[must_use]
    pub fn full() -> Self {
        Self {
            profile_name: "sql-ppl-aggregation-full".to_owned(),
            rows: DEFAULT_SQL_PPL_BENCH_ROWS,
            queries: DEFAULT_SQL_PPL_BENCH_QUERIES,
            seed: DEFAULT_SQL_PPL_BENCH_SEED,
        }
    }

    /// Scaled fast CI profile (runs comfortably inside `cargo nextest`).
    #[must_use]
    pub fn ci() -> Self {
        Self {
            profile_name: "sql-ppl-aggregation-ci".to_owned(),
            rows: CI_SQL_PPL_BENCH_ROWS,
            queries: CI_SQL_PPL_BENCH_QUERIES,
            seed: DEFAULT_SQL_PPL_BENCH_SEED,
        }
    }

    /// Applies environment overrides (`QUORIX_SQL_PPL_BENCH_ROWS`,
    /// `QUORIX_SQL_PPL_BENCH_QUERIES`, `QUORIX_SQL_PPL_BENCH_SEED`).
    #[must_use]
    pub fn with_env_overrides(mut self) -> Self {
        if let Ok(raw) = std::env::var("QUORIX_SQL_PPL_BENCH_ROWS")
            && let Ok(rows) = raw.parse::<usize>()
            && rows > 0
        {
            self.rows = rows;
        }
        if let Ok(raw) = std::env::var("QUORIX_SQL_PPL_BENCH_QUERIES")
            && let Ok(queries) = raw.parse::<usize>()
            && queries > 0
        {
            self.queries = queries;
        }
        if let Ok(raw) = std::env::var("QUORIX_SQL_PPL_BENCH_SEED")
            && let Ok(seed) = raw.parse::<u64>()
        {
            self.seed = seed;
        }
        self
    }
}

/// Deterministic columnar dataset for analytical aggregation benchmarks.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalyticsDataset {
    /// Keyword `dept` dimension values (`dept-00`..`dept-15`).
    pub depts: Vec<String>,
    /// Keyword `region` dimension values (`region-0`..`region-7`).
    pub regions: Vec<String>,
    /// Numeric `status` values.
    pub statuses: Vec<i64>,
    /// Numeric `amount` values.
    pub amounts: Vec<i64>,
    /// Floating-point `latency` values.
    pub latencies: Vec<f64>,
}

impl AnalyticsDataset {
    /// Number of documents in the dataset.
    #[must_use]
    pub fn len(&self) -> usize {
        self.depts.len()
    }

    /// Returns `true` when the dataset contains no documents.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.depts.is_empty()
    }
}

/// Deterministically generates a synthetic analytics dataset with `rows` documents.
#[must_use]
pub fn generate_analytics_dataset(rows: usize, seed: u64) -> AnalyticsDataset {
    const DEPT_COUNT: usize = 16;
    const REGION_COUNT: usize = 8;
    const STATUSES: [i64; 8] = [200, 200, 201, 404, 500, 503, 199, 204];

    let mut rng = SplitMix64::new(seed);
    let mut dataset = AnalyticsDataset {
        depts: Vec::with_capacity(rows),
        regions: Vec::with_capacity(rows),
        statuses: Vec::with_capacity(rows),
        amounts: Vec::with_capacity(rows),
        latencies: Vec::with_capacity(rows),
    };
    for _ in 0..rows {
        let dept_idx = rng.gen_range(DEPT_COUNT);
        let region_idx = rng.gen_range(REGION_COUNT);
        let status_idx = rng.gen_range(STATUSES.len());
        dataset.depts.push(format!("dept-{dept_idx:02}"));
        dataset.regions.push(format!("region-{region_idx}"));
        dataset.statuses.push(STATUSES[status_idx]);
        dataset.amounts.push(rng.gen_i64(1, 10_000));
        dataset
            .latencies
            .push((rng.next_u64() % 100_000) as f64 / 100.0);
    }
    dataset
}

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

/// Materializes an [`AnalyticsDataset`] into an in-memory `.qseg` [`SegmentReader`].
pub fn build_analytics_segment(
    dataset: &AnalyticsDataset,
    seed: u128,
) -> Result<Arc<dyn SegmentReader>, String> {
    if dataset.is_empty() {
        return Err("analytics benchmark dataset must not be empty".to_owned());
    }
    let doc_count = dataset.len() as u32;
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "dept", "keyword", false),
            field_entry(2, "region", "keyword", false),
            field_entry(3, "status", "long", false),
            field_entry(4, "amount", "long", false),
            field_entry(5, "latency", "double", false),
        ],
    };

    let depts: Vec<Option<&str>> = dataset.depts.iter().map(|s| Some(s.as_str())).collect();
    let regions: Vec<Option<&str>> = dataset.regions.iter().map(|s| Some(s.as_str())).collect();
    let statuses: Vec<Option<i64>> = dataset.statuses.iter().copied().map(Some).collect();
    let amounts: Vec<Option<i64>> = dataset.amounts.iter().copied().map(Some).collect();
    let latencies: Vec<Option<f64>> = dataset.latencies.iter().copied().map(Some).collect();

    let mut dv_writer =
        DocValuesSectionWriter::new(doc_count).map_err(|e| format!("dv writer: {e}"))?;
    dv_writer
        .add_sorted_keyword_column(FieldId::new(1), &depts)
        .map_err(|e| format!("dv dept: {e}"))?;
    dv_writer
        .add_sorted_keyword_column(FieldId::new(2), &regions)
        .map_err(|e| format!("dv region: {e}"))?;
    dv_writer
        .add_i64_column(FieldId::new(3), &statuses)
        .map_err(|e| format!("dv status: {e}"))?;
    dv_writer
        .add_i64_column(FieldId::new(4), &amounts)
        .map_err(|e| format!("dv amount: {e}"))?;
    dv_writer
        .add_f64_column(FieldId::new(5), &latencies)
        .map_err(|e| format!("dv latency: {e}"))?;
    let (dv_bytes, _) = dv_writer.finish().map_err(|e| format!("dv finish: {e}"))?;

    let ulid = SegmentUlid::from_bytes(seed.to_be_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).map_err(|e| format!("QsegWriter::new: {e}"))?;
    qseg.add_field_infos(&field_infos)
        .map_err(|e| format!("add_field_infos: {e}"))?;
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .map_err(|e| format!("add dv section: {e}"))?;
    let (bytes, _) = qseg.into_bytes().map_err(|e| format!("into_bytes: {e}"))?;
    let reader = Arc::new(QsegReader::open_bytes(bytes).map_err(|e| format!("open_bytes: {e}"))?);
    let segment =
        QsegSegmentReader::from_qseg(reader, None, None).map_err(|e| format!("from_qseg: {e}"))?;
    Ok(Arc::new(segment))
}

fn generous_breakers() -> CircuitBreakerRegistry {
    CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: 512 * 1024 * 1024,
        request: 256 * 1024 * 1024,
        in_flight_requests: 256 * 1024 * 1024,
        fielddata: 256 * 1024 * 1024,
        knn: 256 * 1024 * 1024,
        script: 256 * 1024 * 1024,
    })
}

struct BenchNode {
    client: ConformanceHttpClient,
    handle: Option<ServerHandle>,
}

impl BenchNode {
    async fn start() -> Result<Self, String> {
        let engine = SingleNodeEngine::new().map_err(|e| format!("engine init: {e}"))?;
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(10));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, generous_breakers())
            .await
            .map_err(|e| format!("bind benchmark server: {e}"))?;
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
        let handle = server.start(handler);
        let client = ConformanceHttpClient::new(&format!("http://{addr}"))
            .with_timeout(Duration::from_secs(60));
        Ok(Self {
            client,
            handle: Some(handle),
        })
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.shutdown_and_wait().await;
        }
    }
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Result<(u16, Value), String> {
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: body.map(|b| b.to_string().into_bytes()),
        })
        .await
        .map_err(|e| format!("{method} {path}: {e}"))?;
    let value = serde_json::from_slice(&resp.body)
        .unwrap_or_else(|_| json!({"_raw": String::from_utf8_lossy(&resp.body).into_owned()}));
    Ok((resp.status, value))
}

async fn send_ndjson(
    client: &ConformanceHttpClient,
    path: &str,
    body: &str,
) -> Result<(u16, Value), String> {
    let resp = client
        .send(&HttpRequest {
            method: "POST".to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
            headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
            body: Some(body.as_bytes().to_vec()),
        })
        .await
        .map_err(|e| format!("POST {path}: {e}"))?;
    let value = serde_json::from_slice(&resp.body)
        .unwrap_or_else(|_| json!({"_raw": String::from_utf8_lossy(&resp.body).into_owned()}));
    Ok((resp.status, value))
}

async fn seed_bench_index(
    client: &ConformanceHttpClient,
    dataset: &AnalyticsDataset,
) -> Result<(), String> {
    let (status, body) = send_json(
        client,
        "PUT",
        "/bench_index",
        Some(&json!({
            "mappings": {"properties": {
                "dept": {"type": "keyword"},
                "region": {"type": "keyword"},
                "status": {"type": "long"},
                "amount": {"type": "long"},
                "latency": {"type": "double"}
            }}
        })),
    )
    .await?;
    if status != 200 {
        return Err(format!("create bench_index failed ({status}): {body}"));
    }

    const CHUNK: usize = 2_000;
    let mut offset = 0usize;
    while offset < dataset.len() {
        let end = (offset + CHUNK).min(dataset.len());
        let mut ndjson = String::new();
        for idx in offset..end {
            ndjson.push_str(
                &json!({"index": {"_index": "bench_index", "_id": idx.to_string()}}).to_string(),
            );
            ndjson.push('\n');
            ndjson.push_str(
                &json!({
                    "dept": dataset.depts[idx],
                    "region": dataset.regions[idx],
                    "status": dataset.statuses[idx],
                    "amount": dataset.amounts[idx],
                    "latency": dataset.latencies[idx]
                })
                .to_string(),
            );
            ndjson.push('\n');
        }
        let (status, body) = send_ndjson(client, "/_bulk", &ndjson).await?;
        if status != 200 {
            return Err(format!("bulk seed failed ({status}): {body}"));
        }
        if body.get("errors").and_then(Value::as_bool) == Some(true) {
            return Err(format!("bulk seed reported errors: {body}"));
        }
        offset = end;
    }
    let (status, body) = send_json(client, "POST", "/bench_index/_refresh", None).await?;
    if status != 200 {
        return Err(format!("refresh bench_index failed ({status}): {body}"));
    }
    Ok(())
}

async fn execute_template(
    client: &ConformanceHttpClient,
    template: &SqlPplBenchQuery,
    expected_rows: usize,
) -> Result<(), String> {
    let (path, body) = match template.engine {
        SqlPplBenchEngine::Sql => (
            "/_plugins/_sql?format=jdbc",
            json!({"query": template.text}),
        ),
        SqlPplBenchEngine::Ppl => ("/_plugins/_ppl", json!({"query": template.text})),
    };
    let (status, value) = send_json(client, "POST", path, Some(&body)).await?;
    if status != 200 {
        return Err(format!(
            "template `{}` failed ({status}): {value}",
            template.name
        ));
    }
    let rows = value["datarows"]
        .as_array()
        .ok_or_else(|| format!("template `{}` missing datarows: {value}", template.name))?;
    if rows.is_empty() {
        return Err(format!("template `{}` returned zero rows", template.name));
    }
    if template.name == "sql_count_sum_avg" {
        let count = rows[0][0]
            .as_u64()
            .ok_or_else(|| format!("template `{}` missing COUNT(*) cell", template.name))?;
        if count != expected_rows as u64 {
            return Err(format!(
                "template `{}` scanned {count} rows, expected {expected_rows}",
                template.name
            ));
        }
    }
    Ok(())
}

/// Structured report emitted by a SQL/PPL analytical aggregation benchmark run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqlPplBenchReport {
    /// Profile identifier from [`SqlPplBenchConfig`].
    pub profile_name: String,
    /// Number of documents scanned by each query.
    pub rows: usize,
    /// Total timed query executions.
    pub queries: usize,
    /// Number of validated query templates.
    pub templates: usize,
    /// Total wall-clock elapsed time in milliseconds.
    pub elapsed_ms: f64,
    /// Aggregate scan throughput in rows per second.
    pub rows_per_sec: f64,
    /// Aggregate query throughput in queries per second.
    pub queries_per_sec: f64,
    /// Per-query latency percentile summary.
    pub latency: LatencySummary,
}

impl SqlPplBenchReport {
    /// Formats a concise single-line telemetry summary.
    #[must_use]
    pub fn to_summary_text(&self) -> String {
        format!(
            "profile={} rows={} queries={} templates={} elapsed_ms={:.2} \
             rows_per_sec={:.1} queries_per_sec={:.1} p50_us={} p95_us={} p99_us={}",
            self.profile_name,
            self.rows,
            self.queries,
            self.templates,
            self.elapsed_ms,
            self.rows_per_sec,
            self.queries_per_sec,
            self.latency.p50_us,
            self.latency.p95_us,
            self.latency.p99_us,
        )
    }
}

/// Runs the deterministic SQL/PPL analytical aggregation benchmark over a live ephemeral
/// HTTP server backed by the real single-node engine and DataFusion `QuorixScanExec`.
pub async fn run_sql_ppl_aggregation_benchmark(
    config: &SqlPplBenchConfig,
) -> Result<SqlPplBenchReport, String> {
    if config.rows == 0 || config.queries == 0 {
        return Err("benchmark rows and queries must both be > 0".to_owned());
    }
    let dataset = generate_analytics_dataset(config.rows, config.seed);
    let node = BenchNode::start().await?;
    let result = run_against_node(&node.client, config, &dataset).await;
    node.shutdown().await;
    result
}

async fn run_against_node(
    client: &ConformanceHttpClient,
    config: &SqlPplBenchConfig,
    dataset: &AnalyticsDataset,
) -> Result<SqlPplBenchReport, String> {
    seed_bench_index(client, dataset).await?;

    // Validate every template once before timing.
    for template in SQL_PPL_BENCH_QUERIES {
        execute_template(client, template, config.rows).await?;
    }

    let mut samples_us = Vec::with_capacity(config.queries);
    let started_all = Instant::now();
    for idx in 0..config.queries {
        let template = &SQL_PPL_BENCH_QUERIES[idx % SQL_PPL_BENCH_QUERIES.len()];
        let started = Instant::now();
        execute_template(client, template, config.rows).await?;
        let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        samples_us.push(elapsed_us.max(1));
    }
    let elapsed = started_all.elapsed();
    let elapsed_secs = elapsed.as_secs_f64().max(f64::EPSILON);
    let total_scanned = (config.rows as u64).saturating_mul(config.queries as u64);

    Ok(SqlPplBenchReport {
        profile_name: config.profile_name.clone(),
        rows: config.rows,
        queries: config.queries,
        templates: SQL_PPL_BENCH_QUERIES.len(),
        elapsed_ms: elapsed_secs * 1000.0,
        rows_per_sec: total_scanned as f64 / elapsed_secs,
        queries_per_sec: config.queries as f64 / elapsed_secs,
        latency: LatencySummary::from_samples(samples_us),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_dataset_generation_is_reproducible() {
        let a = generate_analytics_dataset(128, 42);
        let b = generate_analytics_dataset(128, 42);
        let c = generate_analytics_dataset(128, 43);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), 128);
        assert_eq!(a.depts.len(), 128);
        assert_eq!(a.regions.len(), 128);
        assert_eq!(a.statuses.len(), 128);
        assert_eq!(a.amounts.len(), 128);
        assert_eq!(a.latencies.len(), 128);
    }
}
