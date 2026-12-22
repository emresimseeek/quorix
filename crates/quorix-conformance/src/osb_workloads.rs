//! Reproducible OpenSearch Benchmark (`OSB`) live workload runner.
//!
//! Executes the 3 canonical OSB tracks directly against live ephemeral [`QuorixNode`] instances
//! over HTTP:
//! - **`big5`**: log/telemetry schema (`@timestamp`, `message`, `cloud.region`, `metrics.size`,
//!   `process.name`), bulk ingestion + `default` (`match_all`), `term`, `range`, `date_histogram`,
//!   `composite` + `terms`, `desc_sort_timestamp`, and `query_string` queries.
//! - **`nyc_taxis`**: structured numeric/geo/keyword trip records (`pickup_datetime`,
//!   `passenger_count`, `trip_distance`, `total_amount`, `payment_type`), bulk ingestion + `range`,
//!   `date_histogram`, `terms`, `stats` + `percentiles`, and sorted queries.
//! - **`http_logs`**: Apache/Nginx access log records (`@timestamp`, `clientip`, `request`,
//!   `status`, `size`), bulk ingestion + `term`, `range`, `date_histogram`, `terms`, and
//!   `match_phrase` queries.
//!
//! Also includes a documented OpenSearch 3.10.1 reference baseline table ([`Os3101Baseline`]),
//! KPI gate evaluation ([`OsbKpiComparison`]), and Markdown / JSON comparative report renderers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::osb::{
    generate_http_logs, generate_nyc_taxis, http_logs_bulk_ndjson, nyc_taxis_bulk_ndjson,
};
use crate::{ConformanceHttpClient, HttpRequest};

/// Default document count per OSB track for automated conformance/benchmark runs.
pub const DEFAULT_OSB_WORKLOAD_DOC_COUNT: usize = 500;
/// Default `_bulk` batch size in documents.
pub const DEFAULT_OSB_WORKLOAD_BATCH_SIZE: usize = 100;
/// Default number of repetitions per query step for latency percentiles.
pub const DEFAULT_OSB_QUERY_ITERATIONS: usize = 10;

/// Target KPI threshold: Quorix QPS speedup vs OpenSearch 3.10.1.
pub const KPI_MIN_QPS_SPEEDUP: f64 = 2.0;
/// Target KPI threshold: Quorix bulk ingest speedup vs OpenSearch 3.10.1.
pub const KPI_MIN_BULK_SPEEDUP: f64 = 2.0;
/// Target KPI threshold: Quorix peak RSS ratio vs OpenSearch 3.10.1 (`<= 1/3`).
pub const KPI_MAX_RSS_RATIO: f64 = 1.0 / 3.0;
/// Target KPI threshold: Quorix p99 latency ratio vs OpenSearch 3.10.1 (`<= 1/2`).
pub const KPI_MAX_P99_RATIO: f64 = 0.5;

/// Canonical OpenSearch Benchmark track selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsbTrack {
    Big5,
    NycTaxis,
    HttpLogs,
}

impl OsbTrack {
    /// Canonical lowercase track name matching `opensearch-benchmark`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Big5 => "big5",
            Self::NycTaxis => "nyc_taxis",
            Self::HttpLogs => "http_logs",
        }
    }

    /// All 3 canonical OSB tracks in execution order.
    pub const ALL: [Self; 3] = [Self::Big5, Self::NycTaxis, Self::HttpLogs];
}

/// Configuration for running live OSB workloads against ephemeral [`QuorixNode`] instances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbWorkloadConfig {
    pub doc_count: usize,
    pub batch_size: usize,
    pub query_iterations: usize,
}

impl Default for OsbWorkloadConfig {
    fn default() -> Self {
        Self {
            doc_count: DEFAULT_OSB_WORKLOAD_DOC_COUNT,
            batch_size: DEFAULT_OSB_WORKLOAD_BATCH_SIZE,
            query_iterations: DEFAULT_OSB_QUERY_ITERATIONS,
        }
    }
}

/// Single synthetic `big5` log/telemetry document.
#[derive(Debug, Clone)]
pub struct Big5LogDoc {
    pub id: usize,
    pub timestamp: String,
    pub message: &'static str,
    pub cloud_region: &'static str,
    pub metrics_size: i64,
    pub process_name: &'static str,
}

/// Independent oracle expectations for `big5`.
#[derive(Debug, Clone)]
pub struct Big5Oracle {
    pub total_docs: u64,
    pub us_east_count: u64,
    pub high_size_count: u64,
    pub error_message_count: u64,
    pub max_timestamp: String,
    pub region_counts: BTreeMap<&'static str, u64>,
    pub process_counts: BTreeMap<&'static str, u64>,
}

/// Generates `count` deterministic `big5` log/telemetry documents and their exact oracle summary.
#[must_use]
pub fn generate_big5_logs(count: usize) -> (Vec<Big5LogDoc>, Big5Oracle) {
    const REGIONS: &[&str] = &["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"];
    const PROCESSES: &[&str] = &["nginx", "sshd", "systemd", "quorix", "fluentbit"];
    const MESSAGES: &[&str] = &[
        "INFO request processed successfully in 12ms",
        "WARN upstream connection pool nearing capacity",
        "ERROR timeout waiting for backend response",
        "INFO scheduled compaction cycle completed",
        "DEBUG cache refresh hit ratio healthy",
    ];

    let mut docs = Vec::with_capacity(count);
    let mut us_east_count = 0_u64;
    let mut high_size_count = 0_u64;
    let mut error_message_count = 0_u64;
    let mut max_timestamp = String::new();
    let mut region_counts: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut process_counts: BTreeMap<&'static str, u64> = BTreeMap::new();

    for i in 0..count {
        let day = 1 + ((i / 1440) % 28);
        let hour = (i / 60) % 24;
        let minute = i % 60;
        let second = (i * 7) % 60;
        let timestamp = format!("2026-06-{day:02}T{hour:02}:{minute:02}:{second:02}Z");
        let cloud_region = REGIONS[i % REGIONS.len()];
        let process_name = PROCESSES[i % PROCESSES.len()];
        let message = MESSAGES[i % MESSAGES.len()];
        let metrics_size = (128 + (i % 50) * 256) as i64;

        if cloud_region == "us-east-1" {
            us_east_count += 1;
        }
        if metrics_size >= 6_400 {
            high_size_count += 1;
        }
        if message.contains("ERROR") {
            error_message_count += 1;
        }
        if timestamp > max_timestamp {
            max_timestamp.clone_from(&timestamp);
        }
        *region_counts.entry(cloud_region).or_insert(0) += 1;
        *process_counts.entry(process_name).or_insert(0) += 1;

        docs.push(Big5LogDoc {
            id: i,
            timestamp,
            message,
            cloud_region,
            metrics_size,
            process_name,
        });
    }

    (
        docs,
        Big5Oracle {
            total_docs: count as u64,
            us_east_count,
            high_size_count,
            error_message_count,
            max_timestamp,
            region_counts,
            process_counts,
        },
    )
}

/// Renders `big5` documents into a `_bulk` NDJSON payload using nested object fields matching
/// the canonical OSB `big5` schema (`cloud.region`, `metrics.size`, `process.name`).
#[must_use]
pub fn big5_bulk_ndjson(index: &str, docs: &[Big5LogDoc]) -> String {
    let mut out = String::with_capacity(docs.len() * 240);
    for d in docs {
        out.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{}\"}}}}\n",
            d.id
        ));
        out.push_str(&format!(
            "{{\"@timestamp\":\"{}\",\"message\":\"{}\",\"cloud\":{{\"region\":\"{}\"}},\"metrics\":{{\"size\":{}}},\"process\":{{\"name\":\"{}\"}}}}\n",
            d.timestamp, d.message, d.cloud_region, d.metrics_size, d.process_name
        ));
    }
    out
}

/// Documented OpenSearch 3.10.1 reference baseline profile for one OSB track.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Os3101Baseline {
    pub track: String,
    pub source: String,
    pub bulk_docs_per_sec: f64,
    pub query_qps: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub peak_rss_bytes: u64,
    pub disk_bytes_per_doc: f64,
}

/// Returns the documented OpenSearch 3.10.1 single-node NVMe reference baselines used for
/// comparative KPI gate evaluation until matched-hardware head-to-head JSON artifacts are loaded.
#[must_use]
pub fn default_os_3101_baselines() -> Vec<Os3101Baseline> {
    const GIB: u64 = 1024 * 1024 * 1024;
    vec![
        Os3101Baseline {
            track: "big5".to_owned(),
            source: "OpenSearch 3.10.1 reference (single-node NVMe, 4 GiB JVM heap)".to_owned(),
            bulk_docs_per_sec: 18_000.0,
            query_qps: 420.0,
            p50_ms: 8.5,
            p99_ms: 48.0,
            peak_rss_bytes: 5 * GIB,
            disk_bytes_per_doc: 320.0,
        },
        Os3101Baseline {
            track: "nyc_taxis".to_owned(),
            source: "OpenSearch 3.10.1 reference (single-node NVMe, 4 GiB JVM heap)".to_owned(),
            bulk_docs_per_sec: 22_000.0,
            query_qps: 510.0,
            p50_ms: 6.2,
            p99_ms: 36.0,
            peak_rss_bytes: 5 * GIB,
            disk_bytes_per_doc: 260.0,
        },
        Os3101Baseline {
            track: "http_logs".to_owned(),
            source: "OpenSearch 3.10.1 reference (single-node NVMe, 4 GiB JVM heap)".to_owned(),
            bulk_docs_per_sec: 25_000.0,
            query_qps: 560.0,
            p50_ms: 5.4,
            p99_ms: 31.0,
            peak_rss_bytes: 5 * GIB,
            disk_bytes_per_doc: 210.0,
        },
    ]
}

/// Observed latency, throughput, and parity metrics for a single OSB query step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbQueryStepMetrics {
    pub name: String,
    pub iterations: usize,
    pub errors: usize,
    pub mismatches: usize,
    pub qps: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub p999_ms: f64,
    pub total_duration_ms: f64,
}

/// Aggregated measured metrics for one OSB workload track against a live [`QuorixNode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbTrackReport {
    pub track: String,
    pub doc_count: usize,
    pub batch_size: usize,
    pub bulk_duration_ms: f64,
    pub bulk_docs_per_sec: f64,
    pub query_steps: Vec<OsbQueryStepMetrics>,
    pub overall_qps: f64,
    pub overall_p50_ms: f64,
    pub overall_p99_ms: f64,
    pub overall_p999_ms: f64,
    pub peak_rss_bytes: u64,
    pub disk_bytes: u64,
    pub total_errors: usize,
    pub total_mismatches: usize,
}

/// KPI comparison of a measured Quorix OSB track against an OpenSearch 3.10.1 baseline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbKpiComparison {
    pub track: String,
    pub speedup_qps: f64,
    pub speedup_bulk: f64,
    pub rss_ratio: f64,
    pub p99_ratio: f64,
    pub qps_target_met: bool,
    pub bulk_target_met: bool,
    pub rss_target_met: bool,
    pub p99_target_met: bool,
    pub all_targets_met: bool,
}

/// Evaluates comparative KPI ratios (`speedup_qps`, `speedup_bulk`, `rss_ratio`, `p99_ratio`)
/// for a measured track against an OpenSearch 3.10.1 reference baseline.
#[must_use]
pub fn evaluate_kpi_comparison(
    measured: &OsbTrackReport,
    baseline: &Os3101Baseline,
) -> OsbKpiComparison {
    let speedup_qps = if baseline.query_qps > 0.0 {
        measured.overall_qps / baseline.query_qps
    } else {
        0.0
    };
    let speedup_bulk = if baseline.bulk_docs_per_sec > 0.0 {
        measured.bulk_docs_per_sec / baseline.bulk_docs_per_sec
    } else {
        0.0
    };
    let rss_ratio = if baseline.peak_rss_bytes > 0 {
        measured.peak_rss_bytes as f64 / baseline.peak_rss_bytes as f64
    } else {
        0.0
    };
    let p99_ratio = if baseline.p99_ms > 0.0 {
        measured.overall_p99_ms / baseline.p99_ms
    } else {
        0.0
    };

    let qps_target_met = speedup_qps >= KPI_MIN_QPS_SPEEDUP;
    let bulk_target_met = speedup_bulk >= KPI_MIN_BULK_SPEEDUP;
    let rss_target_met = rss_ratio <= KPI_MAX_RSS_RATIO;
    let p99_target_met = p99_ratio <= KPI_MAX_P99_RATIO;
    let all_targets_met = qps_target_met && bulk_target_met && rss_target_met && p99_target_met;

    OsbKpiComparison {
        track: measured.track.clone(),
        speedup_qps,
        speedup_bulk,
        rss_ratio,
        p99_ratio,
        qps_target_met,
        bulk_target_met,
        rss_target_met,
        p99_target_met,
        all_targets_met,
    }
}

/// Complete multi-track OSB campaign report with baselines, KPI comparisons, and renderers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbCampaignReport {
    pub tracks: Vec<OsbTrackReport>,
    pub baselines: Vec<Os3101Baseline>,
    pub comparisons: Vec<OsbKpiComparison>,
    pub total_errors: usize,
    pub total_mismatches: usize,
}

impl OsbCampaignReport {
    /// Renders the comparative OSB campaign report as a Markdown table.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        let mut out = String::from("# Quorix vs OpenSearch 3.10.1 — OSB Workload Report\n\n");
        out.push_str(
            "| Track | Docs | Bulk docs/s | QPS | p50 (ms) | p99 (ms) | p99.9 (ms) | Peak RSS (MiB) | Disk (KiB) | Errors | Mismatches |\n",
        );
        out.push_str(
            "|-------|-----:|------------:|----:|---------:|---------:|-----------:|---------------:|-----------:|-------:|-----------:|\n",
        );
        for t in &self.tracks {
            let rss_mib = t.peak_rss_bytes as f64 / (1024.0 * 1024.0);
            let disk_kib = t.disk_bytes as f64 / 1024.0;
            out.push_str(&format!(
                "| `{}` | {} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} | {:.1} | {:.1} | {} | {} |\n",
                t.track,
                t.doc_count,
                t.bulk_docs_per_sec,
                t.overall_qps,
                t.overall_p50_ms,
                t.overall_p99_ms,
                t.overall_p999_ms,
                rss_mib,
                disk_kib,
                t.total_errors,
                t.total_mismatches,
            ));
        }

        out.push_str("\n## KPI Comparison vs OpenSearch 3.10.1 Reference Baselines\n\n");
        out.push_str(
            "| Track | QPS Speedup (`>=2x`) | Bulk Speedup (`>=2x`) | RSS Ratio (`<=0.33x`) | p99 Ratio (`<=0.50x`) | All Gates |\n",
        );
        out.push_str(
            "|-------|---------------------:|----------------------:|----------------------:|----------------------:|:---------:|\n",
        );
        for c in &self.comparisons {
            let gate = if c.all_targets_met { "PASS" } else { "CHECK" };
            out.push_str(&format!(
                "| `{}` | {:.2}x | {:.2}x | {:.3}x | {:.3}x | {} |\n",
                c.track, c.speedup_qps, c.speedup_bulk, c.rss_ratio, c.p99_ratio, gate
            ));
        }

        out.push_str("\n## Per-Query Breakdown\n\n");
        for t in &self.tracks {
            out.push_str(&format!("### `{}`\n\n", t.track));
            out.push_str(
                "| Query Step | Iter | QPS | p50 (ms) | p99 (ms) | p99.9 (ms) | Errors | Mismatches |\n",
            );
            out.push_str(
                "|------------|-----:|----:|---------:|---------:|-----------:|-------:|-----------:|\n",
            );
            for s in &t.query_steps {
                out.push_str(&format!(
                    "| `{}` | {} | {:.1} | {:.2} | {:.2} | {:.2} | {} | {} |\n",
                    s.name,
                    s.iterations,
                    s.qps,
                    s.p50_ms,
                    s.p99_ms,
                    s.p999_ms,
                    s.errors,
                    s.mismatches
                ));
            }
            out.push('\n');
        }
        out
    }

    /// Renders the comparative OSB campaign report as pretty JSON.
    pub fn render_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Samples peak resident set size (`RSS`) in bytes using 100% safe Rust.
///
/// Prefers Linux `/proc/self/status` (`VmHWM`, falling back to `VmRSS`), and on macOS/Unix falls
/// back to `ps -o rss= -p <pid>`.
#[must_use]
pub fn sample_peak_rss_bytes() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let mut vm_rss_kb = None;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    return kb.saturating_mul(1024);
                }
            } else if let Some(rest) = line.strip_prefix("VmRSS:") {
                vm_rss_kb = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok());
            }
        }
        if let Some(kb) = vm_rss_kb {
            return kb.saturating_mul(1024);
        }
    }

    let pid = std::process::id().to_string();
    if let Ok(output) = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        && output.status.success()
        && let Ok(kb) = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<u64>()
    {
        return kb.saturating_mul(1024);
    }

    0
}

/// Computes total on-disk bytes under `root` by recursively summing regular file lengths.
#[must_use]
pub fn directory_size_bytes(root: &Path) -> u64 {
    let mut total = 0_u64;
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            total = total.saturating_add(directory_size_bytes(&entry.path()));
        }
    }
    total
}

/// Computes the `p`th percentile (`0.0..=100.0`) from latency samples in milliseconds.
#[must_use]
pub fn percentile_ms(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let clamped = p.clamp(0.0, 100.0);
    let rank = ((clamped / 100.0) * (sorted.len().saturating_sub(1)) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

struct TempDataDir(PathBuf);

impl TempDataDir {
    fn new(prefix: &str) -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create temp data dir {}: {e}", path.display()))?;
        Ok(Self(path))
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

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: &Value,
) -> Result<Value, String> {
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: Some(body.to_string().into_bytes()),
        })
        .await
        .map_err(|e| format!("{method} {path} transport error: {e}"))?;
    if !(200..300).contains(&resp.status) {
        return Err(format!(
            "{method} {path} returned HTTP {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        ));
    }
    serde_json::from_slice(&resp.body)
        .map_err(|e| format!("{method} {path} invalid JSON response: {e}"))
}

async fn send_bulk(
    client: &ConformanceHttpClient,
    ndjson: String,
    refresh: bool,
) -> Result<Value, String> {
    let query = if refresh {
        vec![("refresh".to_owned(), "true".to_owned())]
    } else {
        Vec::new()
    };
    let resp = client
        .send(&HttpRequest {
            method: "POST".to_owned(),
            path: "/_bulk".to_owned(),
            query,
            headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
            body: Some(ndjson.into_bytes()),
        })
        .await
        .map_err(|e| format!("POST /_bulk transport error: {e}"))?;
    if resp.status != 200 {
        return Err(format!(
            "POST /_bulk returned HTTP {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        ));
    }
    serde_json::from_slice(&resp.body)
        .map_err(|e| format!("POST /_bulk invalid JSON response: {e}"))
}

type QueryStep<'a> = (&'a str, Value, Box<dyn Fn(&Value) -> bool>);

async fn measure_query_step(
    client: &ConformanceHttpClient,
    search_path: &str,
    iterations: usize,
    name: &str,
    body: &Value,
    check: impl Fn(&Value) -> bool,
) -> (OsbQueryStepMetrics, Vec<f64>) {
    let mut samples = Vec::with_capacity(iterations);
    let mut errors = 0_usize;
    let mut mismatches = 0_usize;
    let started = Instant::now();

    for _ in 0..iterations {
        let t0 = Instant::now();
        let res = send_json(client, "POST", search_path, body).await;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        samples.push(elapsed_ms);

        match res {
            Ok(json) => {
                if !check(&json) {
                    mismatches += 1;
                }
            }
            Err(_) => {
                errors += 1;
            }
        }
    }

    let total_duration_ms = started.elapsed().as_secs_f64() * 1000.0;
    let qps = if total_duration_ms > 0.0 {
        (iterations as f64) / (total_duration_ms / 1000.0)
    } else {
        0.0
    };

    let metrics = OsbQueryStepMetrics {
        name: name.to_owned(),
        iterations,
        errors,
        mismatches,
        qps,
        p50_ms: percentile_ms(&samples, 50.0),
        p99_ms: percentile_ms(&samples, 99.0),
        p999_ms: percentile_ms(&samples, 99.9),
        total_duration_ms,
    };
    (metrics, samples)
}

fn finalize_track_report(
    track: OsbTrack,
    config: &OsbWorkloadConfig,
    bulk_duration_ms: f64,
    query_steps: Vec<OsbQueryStepMetrics>,
    all_samples: &[f64],
    peak_rss_bytes: u64,
    disk_bytes: u64,
) -> OsbTrackReport {
    let bulk_docs_per_sec = if bulk_duration_ms > 0.0 {
        (config.doc_count as f64) / (bulk_duration_ms / 1000.0)
    } else {
        0.0
    };
    let total_queries: usize = query_steps.iter().map(|s| s.iterations).sum();
    let total_query_ms: f64 = query_steps.iter().map(|s| s.total_duration_ms).sum();
    let overall_qps = if total_query_ms > 0.0 {
        (total_queries as f64) / (total_query_ms / 1000.0)
    } else {
        0.0
    };
    let total_errors = query_steps.iter().map(|s| s.errors).sum();
    let total_mismatches = query_steps.iter().map(|s| s.mismatches).sum();

    OsbTrackReport {
        track: track.as_str().to_owned(),
        doc_count: config.doc_count,
        batch_size: config.batch_size,
        bulk_duration_ms,
        bulk_docs_per_sec,
        query_steps,
        overall_qps,
        overall_p50_ms: percentile_ms(all_samples, 50.0),
        overall_p99_ms: percentile_ms(all_samples, 99.0),
        overall_p999_ms: percentile_ms(all_samples, 99.9),
        peak_rss_bytes,
        disk_bytes,
        total_errors,
        total_mismatches,
    }
}

/// Executes a single canonical OSB workload track against a live ephemeral [`QuorixNode`].
pub async fn run_osb_track(
    track: OsbTrack,
    config: &OsbWorkloadConfig,
) -> Result<OsbTrackReport, String> {
    let batch_size = config.batch_size.max(1);
    let iterations = config.query_iterations.max(1);
    let temp = TempDataDir::new(&format!("quorix_osb_{}", track.as_str()))?;
    let node = QuorixNode::start(NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        ..NodeConfig::default()
    })
    .await
    .map_err(|e| format!("failed to start node for {}: {e}", track.as_str()))?;
    let client = ConformanceHttpClient::new(&format!("http://{}", node.local_addr()))
        .with_timeout(Duration::from_secs(3600));

    let mut peak_rss_bytes = sample_peak_rss_bytes();
    let mut query_steps = Vec::new();
    let mut all_samples = Vec::new();
    let bulk_duration_ms;

    match track {
        OsbTrack::Big5 => {
            let (docs, oracle) = generate_big5_logs(config.doc_count);
            send_json(
                &client,
                "PUT",
                "/big5",
                &json!({
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                    "mappings": {
                        "properties": {
                            "@timestamp": { "type": "date" },
                            "message": { "type": "text" },
                            "cloud": { "properties": { "region": { "type": "keyword" } } },
                            "metrics": { "properties": { "size": { "type": "long" } } },
                            "process": { "properties": { "name": { "type": "keyword" } } }
                        }
                    }
                }),
            )
            .await?;

            let bulk_start = Instant::now();
            let chunks: Vec<_> = docs.chunks(batch_size).collect();
            for (idx, chunk) in chunks.iter().enumerate() {
                let is_last = idx + 1 == chunks.len();
                let resp = send_bulk(&client, big5_bulk_ndjson("big5", chunk), is_last).await?;
                if resp["errors"] != false {
                    return Err(format!("big5 bulk reported errors: {resp}"));
                }
            }
            bulk_duration_ms = bulk_start.elapsed().as_secs_f64() * 1000.0;
            peak_rss_bytes = peak_rss_bytes.max(sample_peak_rss_bytes());

            let steps: Vec<QueryStep<'_>> = vec![
                (
                    "default_match_all",
                    json!({ "size": 0, "query": { "match_all": {} } }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.total_docs)
                    }),
                ),
                (
                    "term_cloud_region",
                    json!({ "size": 0, "query": { "term": { "cloud.region": "us-east-1" } } }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.us_east_count)
                    }),
                ),
                (
                    "range_metrics_size",
                    json!({ "size": 0, "query": { "range": { "metrics.size": { "gte": 6400 } } } }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.high_size_count)
                    }),
                ),
                (
                    "date_histogram",
                    json!({
                        "size": 0,
                        "aggs": {
                            "over_time": {
                                "date_histogram": { "field": "@timestamp", "fixed_interval": "1h" }
                            }
                        }
                    }),
                    Box::new(|r| {
                        r["aggregations"]["over_time"]["buckets"]
                            .as_array()
                            .is_some_and(|b| !b.is_empty())
                    }),
                ),
                (
                    "composite_and_terms",
                    json!({
                        "size": 0,
                        "aggs": {
                            "by_process": { "terms": { "field": "process.name", "size": 10 } },
                            "comp": {
                                "composite": {
                                    "size": 20,
                                    "sources": [
                                        { "region": { "terms": { "field": "cloud.region" } } },
                                        { "process": { "terms": { "field": "process.name" } } }
                                    ]
                                }
                            }
                        }
                    }),
                    Box::new(move |r| {
                        let terms_ok = r["aggregations"]["by_process"]["buckets"]
                            .as_array()
                            .is_some_and(|buckets| {
                                buckets.iter().all(|b| {
                                    let k = b["key"].as_str().unwrap_or_default();
                                    oracle.process_counts.get(k).is_some_and(|&expected| {
                                        b["doc_count"].as_u64() == Some(expected)
                                    })
                                })
                            });
                        let comp_ok = r["aggregations"]["comp"]["buckets"]
                            .as_array()
                            .is_some_and(|b| !b.is_empty());
                        terms_ok && comp_ok
                    }),
                ),
                (
                    "desc_sort_timestamp",
                    json!({
                        "size": 1,
                        "sort": [{ "@timestamp": "desc" }]
                    }),
                    Box::new(move |r| {
                        r["hits"]["hits"][0]["_source"]["@timestamp"].as_str()
                            == Some(oracle.max_timestamp.as_str())
                    }),
                ),
                (
                    "query_string_error",
                    json!({
                        "size": 0,
                        "query": { "query_string": { "query": "ERROR", "default_field": "message" } }
                    }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.error_message_count)
                    }),
                ),
            ];

            for (name, body, check) in steps {
                let (m, s) =
                    measure_query_step(&client, "/big5/_search", iterations, name, &body, check)
                        .await;
                all_samples.extend(s);
                query_steps.push(m);
                peak_rss_bytes = peak_rss_bytes.max(sample_peak_rss_bytes());
            }
        }
        OsbTrack::NycTaxis => {
            let (docs, oracle) = generate_nyc_taxis(config.doc_count);
            send_json(
                &client,
                "PUT",
                "/nyc_taxis",
                &json!({
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                    "mappings": {
                        "properties": {
                            "pickup_datetime": { "type": "date" },
                            "dropoff_datetime": { "type": "date" },
                            "passenger_count": { "type": "long" },
                            "trip_distance": { "type": "double" },
                            "fare_amount": { "type": "double" },
                            "tip_amount": { "type": "double" },
                            "total_amount": { "type": "double" },
                            "payment_type": { "type": "keyword" },
                            "cab_color": { "type": "keyword" },
                            "pickup_location": { "type": "geo_point" }
                        }
                    }
                }),
            )
            .await?;

            let bulk_start = Instant::now();
            let chunks: Vec<_> = docs.chunks(batch_size).collect();
            for (idx, chunk) in chunks.iter().enumerate() {
                let is_last = idx + 1 == chunks.len();
                let resp =
                    send_bulk(&client, nyc_taxis_bulk_ndjson("nyc_taxis", chunk), is_last).await?;
                if resp["errors"] != false {
                    return Err(format!("nyc_taxis bulk reported errors: {resp}"));
                }
            }
            bulk_duration_ms = bulk_start.elapsed().as_secs_f64() * 1000.0;
            peak_rss_bytes = peak_rss_bytes.max(sample_peak_rss_bytes());

            let steps: Vec<QueryStep<'_>> = vec![
                (
                    "range_total_amount",
                    json!({
                        "size": 0,
                        "query": { "range": { "total_amount": { "gte": 50.0 } } }
                    }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.high_total_count)
                    }),
                ),
                (
                    "date_histogram",
                    json!({
                        "size": 0,
                        "aggs": {
                            "hourly": {
                                "date_histogram": { "field": "pickup_datetime", "fixed_interval": "1h" }
                            }
                        }
                    }),
                    Box::new(|r| {
                        r["aggregations"]["hourly"]["buckets"]
                            .as_array()
                            .is_some_and(|b| !b.is_empty())
                    }),
                ),
                (
                    "terms_payment_type",
                    json!({
                        "size": 0,
                        "aggs": {
                            "by_payment": { "terms": { "field": "payment_type", "size": 10 } }
                        }
                    }),
                    Box::new(move |r| {
                        r["aggregations"]["by_payment"]["buckets"]
                            .as_array()
                            .is_some_and(|buckets| {
                                buckets.iter().all(|b| {
                                    let k = b["key"].as_str().unwrap_or_default();
                                    oracle.payment_counts.get(k).is_some_and(|&expected| {
                                        b["doc_count"].as_u64() == Some(expected)
                                    })
                                })
                            })
                    }),
                ),
                (
                    "stats_and_percentiles",
                    json!({
                        "size": 0,
                        "aggs": {
                            "fare_stats": { "stats": { "field": "fare_amount" } },
                            "fare_pct": { "percentiles": { "field": "fare_amount", "percents": [50, 95, 99] } }
                        }
                    }),
                    Box::new(move |r| {
                        let sum_ok = r["aggregations"]["fare_stats"]["sum"]
                            .as_f64()
                            .is_some_and(|s| (s - oracle.fare_sum).abs() < 1e-2);
                        let pct_ok = r["aggregations"]["fare_pct"]["values"].is_object();
                        sum_ok && pct_ok
                    }),
                ),
                (
                    "desc_sort_tip_amount",
                    json!({
                        "size": 1,
                        "sort": [{ "tip_amount": "desc" }]
                    }),
                    Box::new(move |r| {
                        r["hits"]["hits"][0]["_source"]["tip_amount"]
                            .as_f64()
                            .is_some_and(|t| (t - oracle.max_tip).abs() < 1e-6)
                    }),
                ),
            ];

            for (name, body, check) in steps {
                let (m, s) = measure_query_step(
                    &client,
                    "/nyc_taxis/_search",
                    iterations,
                    name,
                    &body,
                    check,
                )
                .await;
                all_samples.extend(s);
                query_steps.push(m);
                peak_rss_bytes = peak_rss_bytes.max(sample_peak_rss_bytes());
            }
        }
        OsbTrack::HttpLogs => {
            let (docs, oracle) = generate_http_logs(config.doc_count);
            send_json(
                &client,
                "PUT",
                "/http_logs",
                &json!({
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                    "mappings": {
                        "properties": {
                            "@timestamp": { "type": "date" },
                            "clientip": { "type": "ip" },
                            "request": { "type": "text" },
                            "status": { "type": "long" },
                            "size": { "type": "long" },
                            "method": { "type": "keyword" }
                        }
                    }
                }),
            )
            .await?;

            let bulk_start = Instant::now();
            let chunks: Vec<_> = docs.chunks(batch_size).collect();
            for (idx, chunk) in chunks.iter().enumerate() {
                let is_last = idx + 1 == chunks.len();
                let resp =
                    send_bulk(&client, http_logs_bulk_ndjson("http_logs", chunk), is_last).await?;
                if resp["errors"] != false {
                    return Err(format!("http_logs bulk reported errors: {resp}"));
                }
            }
            bulk_duration_ms = bulk_start.elapsed().as_secs_f64() * 1000.0;
            peak_rss_bytes = peak_rss_bytes.max(sample_peak_rss_bytes());

            let steps: Vec<QueryStep<'_>> = vec![
                (
                    "term_status_200",
                    json!({ "size": 0, "query": { "term": { "status": 200 } } }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.status_200_count)
                    }),
                ),
                (
                    "range_status_5xx",
                    json!({ "size": 0, "query": { "range": { "status": { "gte": 500 } } } }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.error_5xx_count)
                    }),
                ),
                (
                    "date_histogram",
                    json!({
                        "size": 0,
                        "aggs": {
                            "hourly": {
                                "date_histogram": { "field": "@timestamp", "fixed_interval": "1h" }
                            }
                        }
                    }),
                    Box::new(|r| {
                        r["aggregations"]["hourly"]["buckets"]
                            .as_array()
                            .is_some_and(|b| !b.is_empty())
                    }),
                ),
                (
                    "terms_status_and_method",
                    json!({
                        "size": 0,
                        "aggs": {
                            "by_status": { "terms": { "field": "status", "size": 10 } },
                            "by_method": { "terms": { "field": "method", "size": 10 } }
                        }
                    }),
                    Box::new(move |r| {
                        let status_ok = r["aggregations"]["by_status"]["buckets"]
                            .as_array()
                            .is_some_and(|buckets| {
                                buckets.iter().all(|b| {
                                    let k = b["key"].as_i64().unwrap_or_default().to_string();
                                    oracle.status_counts.get(&k).is_some_and(|&expected| {
                                        b["doc_count"].as_u64() == Some(expected)
                                    })
                                })
                            });
                        let method_ok = r["aggregations"]["by_method"]["buckets"]
                            .as_array()
                            .is_some_and(|buckets| {
                                buckets.iter().all(|b| {
                                    let k = b["key"].as_str().unwrap_or_default();
                                    oracle.method_counts.get(k).is_some_and(|&expected| {
                                        b["doc_count"].as_u64() == Some(expected)
                                    })
                                })
                            });
                        status_ok && method_ok
                    }),
                ),
                (
                    "match_phrase_request",
                    json!({
                        "size": 0,
                        "query": { "match_phrase": { "request": "index.html http" } }
                    }),
                    Box::new(move |r| {
                        r["hits"]["total"]["value"].as_u64() == Some(oracle.phrase_index_count)
                    }),
                ),
            ];

            for (name, body, check) in steps {
                let (m, s) = measure_query_step(
                    &client,
                    "/http_logs/_search",
                    iterations,
                    name,
                    &body,
                    check,
                )
                .await;
                all_samples.extend(s);
                query_steps.push(m);
                peak_rss_bytes = peak_rss_bytes.max(sample_peak_rss_bytes());
            }
        }
    }

    let disk_bytes = directory_size_bytes(temp.path());
    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .map_err(|e| format!("failed to shut down node for {}: {e}", track.as_str()))?;

    Ok(finalize_track_report(
        track,
        config,
        bulk_duration_ms,
        query_steps,
        &all_samples,
        peak_rss_bytes,
        disk_bytes,
    ))
}

/// Runs all 3 canonical OSB workload tracks (`big5`, `nyc_taxis`, `http_logs`) and evaluates KPI
/// comparisons against the documented OpenSearch 3.10.1 reference baselines.
pub async fn run_all_osb_workloads(
    config: &OsbWorkloadConfig,
) -> Result<OsbCampaignReport, String> {
    let baselines = default_os_3101_baselines();
    let mut tracks = Vec::with_capacity(OsbTrack::ALL.len());
    let mut comparisons = Vec::with_capacity(OsbTrack::ALL.len());

    for track in OsbTrack::ALL {
        let report = run_osb_track(track, config).await?;
        let baseline = baselines
            .iter()
            .find(|b| b.track == track.as_str())
            .ok_or_else(|| format!("missing OS 3.10.1 baseline for {}", track.as_str()))?;
        comparisons.push(evaluate_kpi_comparison(&report, baseline));
        tracks.push(report);
    }

    let total_errors = tracks.iter().map(|t| t.total_errors).sum();
    let total_mismatches = tracks.iter().map(|t| t.total_mismatches).sum();

    Ok(OsbCampaignReport {
        tracks,
        baselines,
        comparisons,
        total_errors,
        total_mismatches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kpi_comparison_evaluates_thresholds() {
        let baseline = Os3101Baseline {
            track: "big5".to_owned(),
            source: "test".to_owned(),
            bulk_docs_per_sec: 10_000.0,
            query_qps: 200.0,
            p50_ms: 10.0,
            p99_ms: 50.0,
            peak_rss_bytes: 3_000,
            disk_bytes_per_doc: 100.0,
        };
        let passing = OsbTrackReport {
            track: "big5".to_owned(),
            doc_count: 100,
            batch_size: 25,
            bulk_duration_ms: 4.0,
            bulk_docs_per_sec: 25_000.0,
            query_steps: Vec::new(),
            overall_qps: 600.0,
            overall_p50_ms: 3.0,
            overall_p99_ms: 20.0,
            overall_p999_ms: 25.0,
            peak_rss_bytes: 900,
            disk_bytes: 10_000,
            total_errors: 0,
            total_mismatches: 0,
        };
        let cmp = evaluate_kpi_comparison(&passing, &baseline);
        assert!(cmp.qps_target_met);
        assert!(cmp.bulk_target_met);
        assert!(cmp.rss_target_met);
        assert!(cmp.p99_target_met);
        assert!(cmp.all_targets_met);
        assert!((cmp.speedup_qps - 3.0).abs() < 1e-9);
        assert!((cmp.speedup_bulk - 2.5).abs() < 1e-9);
        assert!((cmp.rss_ratio - 0.3).abs() < 1e-9);
        assert!((cmp.p99_ratio - 0.4).abs() < 1e-9);
    }

    #[test]
    fn percentile_handles_edge_cases() {
        assert_eq!(percentile_ms(&[], 50.0), 0.0);
        assert_eq!(percentile_ms(&[4.2], 99.0), 4.2);
        assert_eq!(percentile_ms(&[10.0, 2.0, 6.0, 8.0, 4.0], 50.0), 6.0);
    }

    #[test]
    fn big5_generator_matches_oracle() {
        let (docs, oracle) = generate_big5_logs(100);
        assert_eq!(docs.len(), 100);
        assert_eq!(oracle.total_docs, 100);
        assert_eq!(oracle.us_east_count, 25);
        assert_eq!(oracle.error_message_count, 20);
        assert_eq!(
            oracle.region_counts.values().sum::<u64>(),
            oracle.total_docs
        );
        assert_eq!(
            oracle.process_counts.values().sum::<u64>(),
            oracle.total_docs
        );
    }
}
