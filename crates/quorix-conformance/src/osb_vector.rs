//! Reproducible OpenSearch Benchmark (`OSB`) `vectorsearch` runner.
//!
//! Exercises the two canonical Cohere 768D vectorsearch tracks against live ephemeral
//! [`QuorixNode`] instances (and the `.qvec` `O_DIRECT` + RaBitQ probe for `on_disk`):
//! - **`cohere_1m_in_memory`**: resident HNSW + RaBitQ/OSQ cosine search covering:
//!   1. Unfiltered k-NN (`k=10` and `k=100`),
//!   2. 10%-selectivity filtered k-NN (`filter.term.b10 = true`),
//!   3. BM25 + k-NN Hybrid Fusion (`RRF` or `min_max` search pipeline).
//! - **`cohere_10m_on_disk`**: memory-budgeted `.qvec` DiskANN probe (capturing disk bytes,
//!   compact RaBitQ RAM estimate, and selectivity-gated graph-hop IOPS) plus live HTTP
//!   unfiltered (`k=10`/`k=100`), 10%-filtered, and hybrid fusion queries with configurable
//!   `ef_search`, `beam_width`, and `prefetch`.
//!
//! Includes documented OpenSearch 3.10.1 Faiss/Lucene reference baselines
//! ([`Os3101VectorBaseline`]), KPI evaluation ([`OsbVectorKpiComparison`]), and Markdown / JSON
//! comparative report renderers.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::osb_workloads::{directory_size_bytes, percentile_ms, sample_peak_rss_bytes};
use crate::vector_bench::{
    COHERE_DIM, MIN_RECALL_AT_10, VectorBenchmarkConfig, VectorDataset, build_knn_bulk_ndjson,
    compute_ground_truth_cosine, compute_recall_at_k, cosine_similarity,
    generate_clustered_dataset, run_sim_qvec_on_disk_probe,
};
use crate::{ConformanceHttpClient, HttpRequest};

/// Default Cohere embedding dimensionality.
pub const DEFAULT_OSB_VECTOR_DIM: usize = COHERE_DIM;
/// Default scaled corpus size for fast CI runs (`in_memory` and `on_disk`).
pub const DEFAULT_OSB_VECTOR_CORPUS_SIZE: usize = 200;
/// Default query count for fast CI runs.
pub const DEFAULT_OSB_VECTOR_QUERY_COUNT: usize = 20;
/// Default `_bulk` batch size in vectors.
pub const DEFAULT_OSB_VECTOR_BATCH_SIZE: usize = 100;
/// Default HNSW `ef_search`.
pub const DEFAULT_OSB_VECTOR_EF_SEARCH: usize = 100;
/// Default DiskANN Vamana beam width.
pub const DEFAULT_OSB_VECTOR_BEAM_WIDTH: usize = 64;
/// Default DiskANN prefetch depth.
pub const DEFAULT_OSB_VECTOR_PREFETCH: usize = 16;

/// Target KPI threshold: minimum `recall@10` (`>= 0.95`).
pub const VECTOR_KPI_MIN_RECALL_AT_10: f64 = MIN_RECALL_AT_10;
/// Target KPI threshold: Quorix QPS speedup vs OpenSearch 3.10.1 (`>= 2.0x`).
pub const VECTOR_KPI_MIN_QPS_SPEEDUP: f64 = 2.0;
/// Target KPI threshold: Quorix peak RSS ratio vs OpenSearch 3.10.1 (`<= 1/3`).
pub const VECTOR_KPI_MAX_RSS_RATIO: f64 = 1.0 / 3.0;
/// Target KPI threshold: Quorix p99 latency ratio vs OpenSearch 3.10.1 (`<= 0.50`).
pub const VECTOR_KPI_MAX_P99_RATIO: f64 = 0.5;

/// Canonical OSB `vectorsearch` track selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsbVectorTrack {
    Cohere1mInMemory,
    Cohere10mOnDisk,
}

impl OsbVectorTrack {
    /// Canonical lowercase track identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cohere1mInMemory => "cohere_1m_in_memory",
            Self::Cohere10mOnDisk => "cohere_10m_on_disk",
        }
    }

    /// Execution mode string matching OpenSearch Benchmark conventions.
    #[must_use]
    pub const fn mode_str(self) -> &'static str {
        match self {
            Self::Cohere1mInMemory => "in_memory",
            Self::Cohere10mOnDisk => "on_disk",
        }
    }

    /// Both canonical Cohere vectorsearch tracks in execution order.
    pub const ALL: [Self; 2] = [Self::Cohere1mInMemory, Self::Cohere10mOnDisk];
}

/// Configuration for running OSB `vectorsearch` tracks against ephemeral [`QuorixNode`] instances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbVectorConfig {
    pub dim: usize,
    pub in_memory_corpus_size: usize,
    pub in_memory_query_count: usize,
    pub on_disk_corpus_size: usize,
    pub on_disk_query_count: usize,
    pub batch_size: usize,
    pub ef_search: usize,
    pub beam_width: usize,
    pub prefetch: usize,
    pub seed: u64,
    /// Hybrid fusion technique: `"rrf"` or `"min_max"`.
    pub hybrid_technique: String,
}

impl Default for OsbVectorConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_OSB_VECTOR_DIM,
            in_memory_corpus_size: DEFAULT_OSB_VECTOR_CORPUS_SIZE,
            in_memory_query_count: DEFAULT_OSB_VECTOR_QUERY_COUNT,
            on_disk_corpus_size: DEFAULT_OSB_VECTOR_CORPUS_SIZE,
            on_disk_query_count: DEFAULT_OSB_VECTOR_QUERY_COUNT,
            batch_size: DEFAULT_OSB_VECTOR_BATCH_SIZE,
            ef_search: DEFAULT_OSB_VECTOR_EF_SEARCH,
            beam_width: DEFAULT_OSB_VECTOR_BEAM_WIDTH,
            prefetch: DEFAULT_OSB_VECTOR_PREFETCH,
            seed: 0xC04E_4000,
            hybrid_technique: "rrf".to_owned(),
        }
    }
}

impl OsbVectorConfig {
    /// Full-scale Cohere-1M (`in_memory`) and Cohere-10M (`on_disk`) configuration.
    #[must_use]
    pub fn cohere_full_scale() -> Self {
        Self {
            dim: COHERE_DIM,
            in_memory_corpus_size: 1_000_000,
            in_memory_query_count: 1_000,
            on_disk_corpus_size: 10_000_000,
            on_disk_query_count: 1_000,
            batch_size: 500,
            ef_search: 128,
            beam_width: 64,
            prefetch: 16,
            seed: 0xC04E_10A0,
            hybrid_technique: "rrf".to_owned(),
        }
    }
}

/// Documented OpenSearch 3.10.1 Faiss/Lucene reference baseline for one vectorsearch track.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Os3101VectorBaseline {
    pub track: String,
    pub mode: String,
    pub source: String,
    pub index_vecs_per_sec: f64,
    pub query_qps: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub recall_at_10: f64,
    pub peak_rss_bytes: u64,
    pub disk_bytes_per_vec: f64,
}

/// Returns documented OpenSearch 3.10.1 single-node NVMe reference baselines for Cohere-1M
/// (`in_memory` Faiss HNSW FP32) and Cohere-10M (`on_disk` Faiss/Lucene PQ/SQ).
#[must_use]
pub fn default_os_3101_vector_baselines() -> Vec<Os3101VectorBaseline> {
    const GIB: u64 = 1024 * 1024 * 1024;
    vec![
        Os3101VectorBaseline {
            track: OsbVectorTrack::Cohere1mInMemory.as_str().to_owned(),
            mode: "in_memory".to_owned(),
            source: "OpenSearch 3.10.1 reference (Faiss HNSW FP32, single-node NVMe, 16 GiB JVM heap)"
                .to_owned(),
            index_vecs_per_sec: 1_450.0,
            query_qps: 185.0,
            p50_ms: 14.5,
            p99_ms: 62.0,
            recall_at_10: 0.955,
            peak_rss_bytes: 18 * GIB,
            disk_bytes_per_vec: 3_584.0,
        },
        Os3101VectorBaseline {
            track: OsbVectorTrack::Cohere10mOnDisk.as_str().to_owned(),
            mode: "on_disk".to_owned(),
            source: "OpenSearch 3.10.1 reference (Faiss on_disk PQ/SQ, single-node NVMe, 16 GiB JVM heap)"
                .to_owned(),
            index_vecs_per_sec: 920.0,
            query_qps: 68.0,
            p50_ms: 34.0,
            p99_ms: 145.0,
            recall_at_10: 0.935,
            peak_rss_bytes: 22 * GIB,
            disk_bytes_per_vec: 3_712.0,
        },
    ]
}

/// Measured throughput, latency, error, and recall telemetry for one vectorsearch query step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbVectorQueryMetrics {
    pub name: String,
    pub k: usize,
    pub iterations: usize,
    pub errors: usize,
    pub qps: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub p999_ms: f64,
    pub recall_at_10: Option<f64>,
    pub recall_at_100: Option<f64>,
    pub total_duration_ms: f64,
}

/// Aggregated measured metrics for one OSB `vectorsearch` track.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbVectorTrackReport {
    pub track: String,
    pub mode: String,
    pub dim: usize,
    pub corpus_size: usize,
    pub query_count: usize,
    pub ef_search: usize,
    pub beam_width: usize,
    pub prefetch: usize,
    pub index_duration_ms: f64,
    pub index_vecs_per_sec: f64,
    pub query_steps: Vec<OsbVectorQueryMetrics>,
    pub recall_at_10: f64,
    pub recall_at_100: f64,
    pub overall_qps: f64,
    pub overall_p50_ms: f64,
    pub overall_p99_ms: f64,
    pub overall_p999_ms: f64,
    pub peak_rss_bytes: u64,
    pub disk_bytes: u64,
    pub on_disk_ram_estimate_bytes: Option<u64>,
    pub graph_hop_iops: Option<u64>,
    pub filtered_10pct_graph_hop_iops: Option<u64>,
    pub total_errors: usize,
}

/// KPI gate comparison against an OpenSearch 3.10.1 vectorsearch reference baseline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbVectorKpiComparison {
    pub track: String,
    pub recall_at_10: f64,
    pub recall_target_met: bool,
    pub speedup_qps: f64,
    pub speedup_index: f64,
    pub rss_ratio: f64,
    pub p99_ratio: f64,
    pub qps_target_met: bool,
    pub rss_target_met: bool,
    pub p99_target_met: bool,
    pub all_targets_met: bool,
}

/// Evaluates KPI ratios for a measured vectorsearch track against an OpenSearch 3.10.1 baseline.
#[must_use]
pub fn evaluate_vector_kpi_comparison(
    measured: &OsbVectorTrackReport,
    baseline: &Os3101VectorBaseline,
) -> OsbVectorKpiComparison {
    let speedup_qps = if baseline.query_qps > 0.0 {
        measured.overall_qps / baseline.query_qps
    } else {
        0.0
    };
    let speedup_index = if baseline.index_vecs_per_sec > 0.0 {
        measured.index_vecs_per_sec / baseline.index_vecs_per_sec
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

    let recall_target_met = measured.recall_at_10 >= VECTOR_KPI_MIN_RECALL_AT_10;
    let qps_target_met = speedup_qps >= VECTOR_KPI_MIN_QPS_SPEEDUP;
    let rss_target_met = rss_ratio > 0.0 && rss_ratio <= VECTOR_KPI_MAX_RSS_RATIO;
    let p99_target_met = p99_ratio > 0.0 && p99_ratio <= VECTOR_KPI_MAX_P99_RATIO;
    let all_targets_met = recall_target_met && qps_target_met && rss_target_met && p99_target_met;

    OsbVectorKpiComparison {
        track: measured.track.clone(),
        recall_at_10: measured.recall_at_10,
        recall_target_met,
        speedup_qps,
        speedup_index,
        rss_ratio,
        p99_ratio,
        qps_target_met,
        rss_target_met,
        p99_target_met,
        all_targets_met,
    }
}

/// Complete multi-track OSB `vectorsearch` campaign report with baselines and renderers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OsbVectorCampaignReport {
    pub tracks: Vec<OsbVectorTrackReport>,
    pub baselines: Vec<Os3101VectorBaseline>,
    pub comparisons: Vec<OsbVectorKpiComparison>,
    pub total_errors: usize,
}

impl OsbVectorCampaignReport {
    /// Renders the comparative vectorsearch campaign report as Markdown.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        let mut out = String::from("# Quorix vs OpenSearch 3.10.1 — OSB Vectorsearch Report\n\n");
        out.push_str(
            "| Track | Mode | Dim | Corpus | Index vecs/s | QPS | p50 (ms) | p99 (ms) | p99.9 (ms) | Recall@10 | Recall@100 | Peak RSS (MiB) | Disk (MiB) | Errors |\n",
        );
        out.push_str(
            "|-------|------|----:|-------:|-------------:|----:|---------:|---------:|-----------:|----------:|-----------:|---------------:|-----------:|-------:|\n",
        );
        for t in &self.tracks {
            let rss_mib = t.peak_rss_bytes as f64 / (1024.0 * 1024.0);
            let disk_mib = t.disk_bytes as f64 / (1024.0 * 1024.0);
            out.push_str(&format!(
                "| `{}` | `{}` | {} | {} | {:.1} | {:.1} | {:.2} | {:.2} | {:.2} | {:.4} | {:.4} | {:.1} | {:.2} | {} |\n",
                t.track,
                t.mode,
                t.dim,
                t.corpus_size,
                t.index_vecs_per_sec,
                t.overall_qps,
                t.overall_p50_ms,
                t.overall_p99_ms,
                t.overall_p999_ms,
                t.recall_at_10,
                t.recall_at_100,
                rss_mib,
                disk_mib,
                t.total_errors,
            ));
        }

        out.push_str("\n## KPI Comparison vs OpenSearch 3.10.1 Reference Baselines\n\n");
        out.push_str(
            "| Track | Recall@10 (`>=0.95`) | QPS Speedup (`>=2x`) | Index Speedup | RSS Ratio (`<=0.33x`) | p99 Ratio (`<=0.50x`) | All Gates |\n",
        );
        out.push_str(
            "|-------|---------------------:|---------------------:|--------------:|----------------------:|----------------------:|:---------:|\n",
        );
        for c in &self.comparisons {
            let gate = if c.all_targets_met { "PASS" } else { "CHECK" };
            out.push_str(&format!(
                "| `{}` | {:.4} | {:.2}x | {:.2}x | {:.3}x | {:.3}x | {} |\n",
                c.track,
                c.recall_at_10,
                c.speedup_qps,
                c.speedup_index,
                c.rss_ratio,
                c.p99_ratio,
                gate
            ));
        }

        out.push_str("\n## Per-Query Breakdown\n\n");
        for t in &self.tracks {
            out.push_str(&format!("### `{}` (`{}`)\n\n", t.track, t.mode));
            out.push_str(
                "| Query Step | k | Iter | QPS | p50 (ms) | p99 (ms) | p99.9 (ms) | Recall@10 | Recall@100 | Errors |\n",
            );
            out.push_str(
                "|------------|--:|-----:|----:|---------:|---------:|-----------:|----------:|-----------:|-------:|\n",
            );
            for s in &t.query_steps {
                let r10 = s
                    .recall_at_10
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.4}"));
                let r100 = s
                    .recall_at_100
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.4}"));
                out.push_str(&format!(
                    "| `{}` | {} | {} | {:.1} | {:.2} | {:.2} | {:.2} | {} | {} | {} |\n",
                    s.name,
                    s.k,
                    s.iterations,
                    s.qps,
                    s.p50_ms,
                    s.p99_ms,
                    s.p999_ms,
                    r10,
                    r100,
                    s.errors,
                ));
            }
            if let Some(iops) = t.graph_hop_iops {
                let f10_iops = t.filtered_10pct_graph_hop_iops.unwrap_or(0);
                let ram_mib = t.on_disk_ram_estimate_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0);
                out.push_str(&format!(
                    "\n- `.qvec` compact RaBitQ RAM estimate: **{ram_mib:.2} MiB**\n- Graph-hop IOPS (unfiltered): **{iops}**, (10% filtered): **{f10_iops}**\n"
                ));
            }
            out.push('\n');
        }

        out
    }

    /// Renders the comparative vectorsearch campaign report as pretty JSON.
    pub fn render_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

struct TempVectorDir(PathBuf);

impl TempVectorDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path).expect("create temp osb vector dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempVectorDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn start_ephemeral_node(
    prefix: &str,
    node_name: &str,
) -> Result<(QuorixNode, TempVectorDir, ConformanceHttpClient), String> {
    let temp = TempVectorDir::new(prefix);
    let node = QuorixNode::start(NodeConfig {
        node_name: node_name.to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        ..NodeConfig::default()
    })
    .await
    .map_err(|e| format!("failed to start QuorixNode for {node_name}: {e}"))?;
    let url = format!("http://{}", node.local_addr());
    let client = ConformanceHttpClient::new(&url).with_timeout(Duration::from_secs(120));
    Ok((node, temp, client))
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: Vec<(String, String)>,
    body: Option<&Value>,
) -> Result<(u16, Value), String> {
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: body.map(|b| b.to_string().into_bytes()),
        })
        .await
        .map_err(|e| format!("{method} {path} failed: {e}"))?;
    let parsed = serde_json::from_slice(&resp.body)
        .unwrap_or_else(|_| json!({ "_raw": String::from_utf8_lossy(&resp.body).into_owned() }));
    Ok((resp.status, parsed))
}

async fn send_ndjson(
    client: &ConformanceHttpClient,
    path: &str,
    ndjson: String,
    refresh: bool,
) -> Result<(u16, Value), String> {
    let query = if refresh {
        vec![("refresh".to_owned(), "true".to_owned())]
    } else {
        Vec::new()
    };
    let resp = client
        .send(&HttpRequest {
            method: "POST".to_owned(),
            path: path.to_owned(),
            query,
            headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
            body: Some(ndjson.into_bytes()),
        })
        .await
        .map_err(|e| format!("POST {path} failed: {e}"))?;
    let parsed = serde_json::from_slice(&resp.body)
        .unwrap_or_else(|_| json!({ "_raw": String::from_utf8_lossy(&resp.body).into_owned() }));
    Ok((resp.status, parsed))
}

fn extract_hit_ids(resp: &Value) -> Vec<u32> {
    resp.get("hits")
        .and_then(|h| h.get("hits"))
        .and_then(Value::as_array)
        .map(|hits| {
            hits.iter()
                .filter_map(|h| h.get("_id").and_then(Value::as_str))
                .filter_map(|id| id.parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Computes exact brute-force cosine ground-truth neighbors restricted to docs matching `b10`
/// (`id % 10 == 0`).
fn compute_filtered_10pct_ground_truth(dataset: &VectorDataset, k: usize) -> Vec<Vec<u32>> {
    let mut gt = Vec::with_capacity(dataset.query_len());
    for q in 0..dataset.query_len() {
        let qv = dataset.query_vec(q);
        let mut scored: Vec<(u32, f64)> = (0..dataset.corpus_len())
            .filter(|i| i % 10 == 0)
            .map(|i| (i as u32, cosine_similarity(qv, dataset.corpus_vec(i))))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        gt.push(scored.into_iter().map(|(id, _)| id).collect());
    }
    gt
}

fn summarize_step(
    name: &str,
    k: usize,
    latencies: &[f64],
    total_duration_ms: f64,
    errors: usize,
    recall_at_10: Option<f64>,
    recall_at_100: Option<f64>,
) -> OsbVectorQueryMetrics {
    let iterations = latencies.len();
    let qps = if total_duration_ms > 0.0 {
        iterations as f64 / (total_duration_ms / 1000.0)
    } else {
        0.0
    };
    OsbVectorQueryMetrics {
        name: name.to_owned(),
        k,
        iterations,
        errors,
        qps,
        p50_ms: percentile_ms(latencies, 50.0),
        p99_ms: percentile_ms(latencies, 99.0),
        p999_ms: percentile_ms(latencies, 99.9),
        recall_at_10,
        recall_at_100,
        total_duration_ms,
    }
}

async fn setup_hybrid_pipeline(
    client: &ConformanceHttpClient,
    pipeline_name: &str,
    technique: &str,
) -> Result<(), String> {
    let body = if technique == "min_max" {
        json!({
            "phase_results_processors": [{
                "normalization-processor": {
                    "normalization": { "technique": "min_max" },
                    "combination": {
                        "technique": "arithmetic_mean",
                        "parameters": { "weights": [0.4, 0.6] }
                    }
                }
            }]
        })
    } else {
        json!({
            "phase_results_processors": [{
                "score-ranker-processor": {
                    "combination": { "technique": "rrf" }
                }
            }]
        })
    };
    let (status, resp) = send_json(
        client,
        "PUT",
        &format!("/_search/pipeline/{pipeline_name}"),
        Vec::new(),
        Some(&body),
    )
    .await?;
    if !(200..300).contains(&status) {
        return Err(format!(
            "PUT /_search/pipeline/{pipeline_name} returned HTTP {status}: {resp}"
        ));
    }
    Ok(())
}

/// Runs a single OSB `vectorsearch` track against an ephemeral live [`QuorixNode`] (and the
/// `.qvec` `O_DIRECT` + RaBitQ probe for [`OsbVectorTrack::Cohere10mOnDisk`]).
pub async fn run_osb_vector_track(
    track: OsbVectorTrack,
    config: &OsbVectorConfig,
) -> Result<OsbVectorTrackReport, String> {
    let (corpus_size, query_count, seed) = match track {
        OsbVectorTrack::Cohere1mInMemory => (
            config.in_memory_corpus_size,
            config.in_memory_query_count,
            config.seed ^ 0x01,
        ),
        OsbVectorTrack::Cohere10mOnDisk => (
            config.on_disk_corpus_size,
            config.on_disk_query_count,
            config.seed ^ 0x02,
        ),
    };
    let dim = config.dim.max(1);
    let num_clusters = (corpus_size / 16).clamp(4, 64);
    let dataset =
        generate_clustered_dataset(corpus_size, query_count, dim, num_clusters, 0.06, seed);

    let gt_100 = compute_ground_truth_cosine(&dataset, 100.min(corpus_size));
    let gt_10: Vec<Vec<u32>> = gt_100
        .iter()
        .map(|row| row.iter().copied().take(10).collect())
        .collect();
    let gt_filtered_10 = compute_filtered_10pct_ground_truth(&dataset, 10);

    let (mut on_disk_ram_estimate_bytes, mut graph_hop_iops, mut filtered_10pct_graph_hop_iops) =
        (None, None, None);
    let mut probe_disk_bytes = 0_u64;

    if track == OsbVectorTrack::Cohere10mOnDisk {
        let mut probe_cfg = VectorBenchmarkConfig::scaled_on_disk(corpus_size, query_count, dim);
        probe_cfg.ef_search = config.ef_search.max(config.beam_width);
        let probe_unfiltered = run_sim_qvec_on_disk_probe(&probe_cfg, &dataset, 1.0).await?;
        let probe_filtered = run_sim_qvec_on_disk_probe(&probe_cfg, &dataset, 0.10).await?;
        probe_disk_bytes = probe_unfiltered.on_disk_bytes;
        on_disk_ram_estimate_bytes = Some(probe_unfiltered.estimated_ram_bytes);
        graph_hop_iops = Some(probe_unfiltered.graph_hop_iops);
        filtered_10pct_graph_hop_iops = Some(probe_filtered.graph_hop_iops);
    }

    let index_name = track.as_str();
    let (node, data_dir, client) =
        start_ephemeral_node(&format!("quorix_osb_{index_name}"), index_name).await?;

    let create_body = json!({
        "settings": {
            "index": {
                "knn": true,
                "knn.algo_param.ef_search": config.ef_search.max(1),
                "number_of_shards": 1,
                "number_of_replicas": 0
            }
        },
        "mappings": {
            "properties": {
                "cluster_id": { "type": "integer" },
                "b1": { "type": "boolean" },
                "b10": { "type": "boolean" },
                "b50": { "type": "boolean" },
                "title": { "type": "text" },
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dim,
                    "space_type": "cosinesimil"
                }
            }
        }
    });

    let (status, resp) = send_json(
        &client,
        "PUT",
        &format!("/{index_name}"),
        Vec::new(),
        Some(&create_body),
    )
    .await?;
    if !(200..300).contains(&status) {
        let _ = node.shutdown_gracefully(Duration::from_secs(5)).await;
        return Err(format!("create index {index_name} HTTP {status}: {resp}"));
    }

    // Bulk index vectors in deterministic batches.
    let batch_size = config.batch_size.max(1);
    let idx_start = Instant::now();
    let mut bulk_errors = 0_usize;
    let total_ndjson = build_knn_bulk_ndjson(index_name, &dataset);
    let lines: Vec<&str> = total_ndjson.lines().collect();
    let chunk_lines = batch_size * 2;
    let total_chunks = lines.len().div_ceil(chunk_lines);
    for (ci, chunk) in lines.chunks(chunk_lines).enumerate() {
        let mut payload = chunk.join("\n");
        payload.push('\n');
        let is_last = ci + 1 == total_chunks;
        let (b_status, b_resp) = send_ndjson(&client, "/_bulk", payload, is_last).await?;
        if !(200..300).contains(&b_status) || b_resp["errors"].as_bool().unwrap_or(false) {
            bulk_errors += 1;
        }
    }
    let index_duration_ms = idx_start.elapsed().as_secs_f64() * 1000.0;
    let index_vecs_per_sec = if index_duration_ms > 0.0 {
        corpus_size as f64 / (index_duration_ms / 1000.0)
    } else {
        0.0
    };

    let mut peak_rss_bytes = sample_peak_rss_bytes();
    let mut all_latencies: Vec<f64> = Vec::new();
    let mut query_steps: Vec<OsbVectorQueryMetrics> = Vec::new();
    let mut total_errors = bulk_errors;

    // Step 1: Unfiltered k=10
    let mut lat_k10 = Vec::with_capacity(query_count);
    let mut returned_k10 = Vec::with_capacity(query_count);
    let mut errors_k10 = 0_usize;
    let step_start = Instant::now();
    for q in 0..query_count {
        let body = json!({
            "size": 10,
            "query": {
                "knn": {
                    "embedding": { "vector": dataset.query_vec(q), "k": 10 }
                }
            }
        });
        let t0 = Instant::now();
        let (s, r) = send_json(
            &client,
            "POST",
            &format!("/{index_name}/_search"),
            Vec::new(),
            Some(&body),
        )
        .await?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        lat_k10.push(ms);
        if !(200..300).contains(&s) {
            errors_k10 += 1;
            returned_k10.push(Vec::new());
        } else {
            returned_k10.push(extract_hit_ids(&r));
        }
    }
    let step_ms = step_start.elapsed().as_secs_f64() * 1000.0;
    let recall_at_10 = compute_recall_at_k(&gt_10, &returned_k10, 10);
    all_latencies.extend_from_slice(&lat_k10);
    total_errors += errors_k10;
    query_steps.push(summarize_step(
        "unfiltered_k10",
        10,
        &lat_k10,
        step_ms,
        errors_k10,
        Some(recall_at_10),
        None,
    ));

    // Step 2: Unfiltered k=100
    let k100 = 100.min(corpus_size);
    let mut lat_k100 = Vec::with_capacity(query_count);
    let mut returned_k100 = Vec::with_capacity(query_count);
    let mut errors_k100 = 0_usize;
    let step_start = Instant::now();
    for q in 0..query_count {
        let body = json!({
            "size": k100,
            "query": {
                "knn": {
                    "embedding": { "vector": dataset.query_vec(q), "k": k100 }
                }
            }
        });
        let t0 = Instant::now();
        let (s, r) = send_json(
            &client,
            "POST",
            &format!("/{index_name}/_search"),
            Vec::new(),
            Some(&body),
        )
        .await?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        lat_k100.push(ms);
        if !(200..300).contains(&s) {
            errors_k100 += 1;
            returned_k100.push(Vec::new());
        } else {
            returned_k100.push(extract_hit_ids(&r));
        }
    }
    let step_ms = step_start.elapsed().as_secs_f64() * 1000.0;
    let recall_at_100 = compute_recall_at_k(&gt_100, &returned_k100, k100);
    all_latencies.extend_from_slice(&lat_k100);
    total_errors += errors_k100;
    query_steps.push(summarize_step(
        "unfiltered_k100",
        k100,
        &lat_k100,
        step_ms,
        errors_k100,
        None,
        Some(recall_at_100),
    ));

    // Step 3: 10%-selectivity filtered k-NN (b10 == true)
    let mut lat_f10 = Vec::with_capacity(query_count);
    let mut returned_f10 = Vec::with_capacity(query_count);
    let mut errors_f10 = 0_usize;
    let step_start = Instant::now();
    for q in 0..query_count {
        let body = json!({
            "size": 10,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": dataset.query_vec(q),
                        "k": 10,
                        "filter": { "term": { "b10": true } }
                    }
                }
            }
        });
        let t0 = Instant::now();
        let (s, r) = send_json(
            &client,
            "POST",
            &format!("/{index_name}/_search"),
            Vec::new(),
            Some(&body),
        )
        .await?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        lat_f10.push(ms);
        if !(200..300).contains(&s) {
            errors_f10 += 1;
            returned_f10.push(Vec::new());
        } else {
            let ids = extract_hit_ids(&r);
            // Verify every returned hit satisfies the 10% filter predicate.
            if ids.iter().any(|id| !(*id as usize).is_multiple_of(10)) {
                errors_f10 += 1;
            }
            returned_f10.push(ids);
        }
    }
    let step_ms = step_start.elapsed().as_secs_f64() * 1000.0;
    let f10_recall = compute_recall_at_k(&gt_filtered_10, &returned_f10, 10);
    all_latencies.extend_from_slice(&lat_f10);
    total_errors += errors_f10;
    query_steps.push(summarize_step(
        "filtered_10pct_k10",
        10,
        &lat_f10,
        step_ms,
        errors_f10,
        Some(f10_recall),
        None,
    ));

    // Step 4: BM25 + k-NN Hybrid Fusion (RRF or min_max)
    let technique = if config.hybrid_technique == "min_max" {
        "min_max"
    } else {
        "rrf"
    };
    let pipe_name = format!("osb_vec_{technique}_{index_name}");
    setup_hybrid_pipeline(&client, &pipe_name, technique).await?;

    let mut lat_hybrid = Vec::with_capacity(query_count);
    let mut errors_hybrid = 0_usize;
    let mut hybrid_overlap_sum = 0.0_f64;
    let step_start = Instant::now();
    for (q, gt_row) in gt_10.iter().enumerate().take(query_count) {
        let body = json!({
            "size": 10,
            "query": {
                "hybrid": {
                    "queries": [
                        { "match": { "title": "neural cohere" } },
                        { "knn": { "embedding": { "vector": dataset.query_vec(q), "k": 10 } } }
                    ]
                }
            }
        });
        let t0 = Instant::now();
        let (s, r) = send_json(
            &client,
            "POST",
            &format!("/{index_name}/_search"),
            vec![("search_pipeline".to_owned(), pipe_name.clone())],
            Some(&body),
        )
        .await?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        lat_hybrid.push(ms);
        if !(200..300).contains(&s) {
            errors_hybrid += 1;
        } else {
            let ids = extract_hit_ids(&r);
            if ids.is_empty() {
                errors_hybrid += 1;
            }
            let gt_set: HashSet<u32> = gt_row.iter().copied().collect();
            let hits = ids.iter().filter(|id| gt_set.contains(id)).count();
            hybrid_overlap_sum += hits as f64 / gt_set.len().max(1) as f64;
        }
    }
    let step_ms = step_start.elapsed().as_secs_f64() * 1000.0;
    let hybrid_recall = hybrid_overlap_sum / query_count.max(1) as f64;
    all_latencies.extend_from_slice(&lat_hybrid);
    total_errors += errors_hybrid;
    query_steps.push(summarize_step(
        &format!("hybrid_{technique}_k10"),
        10,
        &lat_hybrid,
        step_ms,
        errors_hybrid,
        Some(hybrid_recall),
        None,
    ));

    peak_rss_bytes = peak_rss_bytes.max(sample_peak_rss_bytes());
    let disk_bytes = directory_size_bytes(data_dir.path()).max(probe_disk_bytes);

    let total_query_ms: f64 = query_steps.iter().map(|s| s.total_duration_ms).sum();
    let overall_qps = if total_query_ms > 0.0 {
        all_latencies.len() as f64 / (total_query_ms / 1000.0)
    } else {
        0.0
    };

    let _ = node.shutdown_gracefully(Duration::from_secs(5)).await;

    Ok(OsbVectorTrackReport {
        track: track.as_str().to_owned(),
        mode: track.mode_str().to_owned(),
        dim,
        corpus_size,
        query_count,
        ef_search: config.ef_search,
        beam_width: config.beam_width,
        prefetch: config.prefetch,
        index_duration_ms,
        index_vecs_per_sec,
        query_steps,
        recall_at_10,
        recall_at_100,
        overall_qps,
        overall_p50_ms: percentile_ms(&all_latencies, 50.0),
        overall_p99_ms: percentile_ms(&all_latencies, 99.0),
        overall_p999_ms: percentile_ms(&all_latencies, 99.9),
        peak_rss_bytes,
        disk_bytes,
        on_disk_ram_estimate_bytes,
        graph_hop_iops,
        filtered_10pct_graph_hop_iops,
        total_errors,
    })
}

/// Runs both Cohere vectorsearch tracks (`cohere_1m_in_memory` and `cohere_10m_on_disk`),
/// evaluates KPI gates against OpenSearch 3.10.1 reference baselines, and returns a combined
/// report.
pub async fn run_all_osb_vector_workloads(
    config: &OsbVectorConfig,
) -> Result<OsbVectorCampaignReport, String> {
    let baselines = default_os_3101_vector_baselines();
    let mut tracks = Vec::with_capacity(OsbVectorTrack::ALL.len());
    let mut comparisons = Vec::with_capacity(OsbVectorTrack::ALL.len());
    let mut total_errors = 0_usize;

    for track in OsbVectorTrack::ALL {
        let report = run_osb_vector_track(track, config).await?;
        total_errors += report.total_errors;
        if let Some(baseline) = baselines.iter().find(|b| b.track == report.track) {
            comparisons.push(evaluate_vector_kpi_comparison(&report, baseline));
        }
        tracks.push(report);
    }

    Ok(OsbVectorCampaignReport {
        tracks,
        baselines,
        comparisons,
        total_errors,
    })
}
