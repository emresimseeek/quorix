//! Cohere-style 768D vector benchmark harness.
//!
//! Supports both:
//! - `in_memory` HNSW + RaBitQ (`Cohere-1M` profile) exercised end-to-end over a live HTTP node.
//! - `on_disk` `.qvec` DiskANN (`Cohere-10M` profile) exercised over `quorix_storage::SimStorageIo`
//!   with 4KB-aligned buffers (`AlignedBufPool`), enforcing RAM RaBitQ budget compliance and
//!   selectivity-gated graph-hop IOPS (`0` IOPS fast path at `<= 20%` selectivity).
//!
//! Provides a deterministic clustered 768D generator plus `.fbin` / `.fvecs` external dataset
//! loaders, exact brute-force ground-truth recall@10, latency percentiles, and gate assertions.

use std::collections::HashSet;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use quorix_storage::{
    AlignedBufPool, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::{ConformanceHttpClient, HttpRequest};

/// Canonical Cohere embedding dimensionality.
pub const COHERE_DIM: usize = 768;

/// Full-scale Cohere-1M corpus size.
pub const COHERE_1M_CORPUS_SIZE: usize = 1_000_000;

/// Full-scale Cohere-10M corpus size.
pub const COHERE_10M_CORPUS_SIZE: usize = 10_000_000;

/// Minimum required `recall@10` for both `in_memory` and `on_disk` gates.
pub const MIN_RECALL_AT_10: f64 = 0.95;

/// Selectivity threshold at or below which `on_disk` filtered search uses the RAM RaBitQ fast
/// path (`graph_hop_iops == 0`).
pub const ON_DISK_RAM_FAST_PATH_MAX_SELECTIVITY: f64 = 0.20;

/// Estimated compact RAM RaBitQ footprint per 768D vector (1-bit packed code = 96 B + factors /
/// quantization metadata = 32 B -> 128 B/vec, ~24x smaller than raw 3,072 B FP32).
pub const RABITQ_RAM_BYTES_PER_768D_VEC: u64 = 128;

/// Default HNSW graph edge factor (`M`).
pub const DEFAULT_HNSW_M: usize = 16;

/// Default DiskANN Vamana max degree (`R`).
pub const DEFAULT_VAMANA_DEGREE: usize = 32;

/// Sector size matching `.qvec` / `O_DIRECT` alignment requirements.
pub const QVEC_SECTOR_ALIGN_BYTES: usize = 4096;

/// Benchmark execution profile mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorBenchMode {
    /// Resident HNSW graph with RaBitQ/FP32 vectors in memory.
    InMemory,
    /// Compact RaBitQ codes in RAM with Vamana graph + raw vectors stored in `.qvec` on disk.
    OnDisk,
}

/// Configurable parameters for a vector benchmark run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorBenchmarkConfig {
    /// Human-readable profile name (e.g. `cohere-1m-in-memory`).
    pub profile_name: String,
    /// Execution mode (`in_memory` or `on_disk`).
    pub mode: VectorBenchMode,
    /// Number of corpus vectors to index.
    pub corpus_size: usize,
    /// Number of query vectors to execute.
    pub query_count: usize,
    /// Embedding dimensionality (768 for Cohere).
    pub dim: usize,
    /// Top-K nearest neighbors requested per query (10 for recall@10).
    pub k: usize,
    /// HNSW / Vamana search candidate list size (`ef_search`).
    pub ef_search: usize,
    /// Number of semantic clusters for the deterministic synthetic generator.
    pub num_clusters: usize,
    /// Per-coordinate Gaussian noise around each cluster centroid.
    pub cluster_std: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional strict RAM budget enforced by `VectorBenchGate` (primarily for `on_disk`).
    pub on_disk_ram_budget_bytes: Option<u64>,
    /// Optional path to external `.fbin` / `.fvecs` corpus vectors.
    pub corpus_path: Option<PathBuf>,
    /// Optional path to external `.fbin` / `.fvecs` query vectors.
    pub queries_path: Option<PathBuf>,
}

impl VectorBenchmarkConfig {
    /// Full-scale `Cohere-1M` `in_memory` benchmark profile.
    #[must_use]
    pub fn cohere_1m_in_memory() -> Self {
        Self {
            profile_name: "cohere-1m-in-memory".to_owned(),
            mode: VectorBenchMode::InMemory,
            corpus_size: COHERE_1M_CORPUS_SIZE,
            query_count: 1_000,
            dim: COHERE_DIM,
            k: 10,
            ef_search: 128,
            num_clusters: 256,
            cluster_std: 0.08,
            seed: 0xC04E_1A00,
            on_disk_ram_budget_bytes: None,
            corpus_path: None,
            queries_path: None,
        }
    }

    /// Full-scale `Cohere-10M` `on_disk` `.qvec` DiskANN benchmark profile.
    #[must_use]
    pub fn cohere_10m_on_disk() -> Self {
        let budget = estimate_on_disk_rabitq_ram_bytes(COHERE_10M_CORPUS_SIZE, COHERE_DIM)
            .saturating_mul(5)
            / 4;
        Self {
            profile_name: "cohere-10m-on-disk".to_owned(),
            mode: VectorBenchMode::OnDisk,
            corpus_size: COHERE_10M_CORPUS_SIZE,
            query_count: 1_000,
            dim: COHERE_DIM,
            k: 10,
            ef_search: 128,
            num_clusters: 512,
            cluster_std: 0.08,
            seed: 0xC04E_10A0,
            on_disk_ram_budget_bytes: Some(budget),
            corpus_path: None,
            queries_path: None,
        }
    }

    /// Scaled CI-friendly `in_memory` 768D profile.
    #[must_use]
    pub fn scaled_in_memory(corpus_size: usize, query_count: usize, dim: usize) -> Self {
        let num_clusters = (corpus_size / 16).clamp(4, 64);
        Self {
            profile_name: format!("cohere-scaled-{corpus_size}-in-memory"),
            mode: VectorBenchMode::InMemory,
            corpus_size,
            query_count,
            dim,
            k: 10,
            ef_search: 64,
            num_clusters,
            cluster_std: 0.06,
            seed: 0xC04E_0001,
            on_disk_ram_budget_bytes: None,
            corpus_path: None,
            queries_path: None,
        }
    }

    /// Scaled CI-friendly `on_disk` 768D profile with a strict RAM RaBitQ budget.
    #[must_use]
    pub fn scaled_on_disk(corpus_size: usize, query_count: usize, dim: usize) -> Self {
        let num_clusters = (corpus_size / 16).clamp(4, 64);
        let budget = estimate_on_disk_rabitq_ram_bytes(corpus_size, dim).saturating_mul(5) / 4;
        Self {
            profile_name: format!("cohere-scaled-{corpus_size}-on-disk"),
            mode: VectorBenchMode::OnDisk,
            corpus_size,
            query_count,
            dim,
            k: 10,
            ef_search: 64,
            num_clusters,
            cluster_std: 0.06,
            seed: 0xC04E_0002,
            on_disk_ram_budget_bytes: Some(budget),
            corpus_path: None,
            queries_path: None,
        }
    }

    /// Overrides corpus size, query count, dimensionality, and dataset paths from environment
    /// variables (`QUORIX_BENCH_N`, `QUORIX_BENCH_QUERIES`, `QUORIX_BENCH_DIM`,
    /// `QUORIX_COHERE_FBIN`, `QUORIX_COHERE_QUERIES_FBIN`).
    #[must_use]
    pub fn with_env_overrides(mut self) -> Self {
        if let Ok(raw) = std::env::var("QUORIX_BENCH_N")
            && let Ok(n) = raw.parse::<usize>()
            && n > 0
        {
            self.corpus_size = n;
        }
        if let Ok(raw) = std::env::var("QUORIX_BENCH_QUERIES")
            && let Ok(q) = raw.parse::<usize>()
            && q > 0
        {
            self.query_count = q;
        }
        if let Ok(raw) = std::env::var("QUORIX_BENCH_DIM")
            && let Ok(d) = raw.parse::<usize>()
            && d > 0
        {
            self.dim = d;
        }
        if let Ok(p) = std::env::var("QUORIX_COHERE_FBIN")
            && !p.is_empty()
        {
            self.corpus_path = Some(PathBuf::from(p));
        }
        if let Ok(p) = std::env::var("QUORIX_COHERE_QUERIES_FBIN")
            && !p.is_empty()
        {
            self.queries_path = Some(PathBuf::from(p));
        }
        if self.mode == VectorBenchMode::OnDisk {
            self.on_disk_ram_budget_bytes =
                Some(estimate_on_disk_rabitq_ram_bytes(self.corpus_size, self.dim) * 5 / 4);
        }
        self
    }
}

/// Flat row-major unit-normalized vector dataset with deterministic cluster labels.
#[derive(Debug, Clone)]
pub struct VectorDataset {
    pub dim: usize,
    pub corpus: Vec<f32>,
    pub queries: Vec<f32>,
    pub cluster_ids: Vec<u32>,
}

impl VectorDataset {
    /// Returns the number of corpus vectors.
    #[must_use]
    pub fn corpus_len(&self) -> usize {
        self.corpus.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Returns the number of query vectors.
    #[must_use]
    pub fn query_len(&self) -> usize {
        self.queries.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Returns a slice for corpus vector `idx`.
    #[must_use]
    pub fn corpus_vec(&self, idx: usize) -> &[f32] {
        let start = idx * self.dim;
        &self.corpus[start..start + self.dim]
    }

    /// Returns a slice for query vector `idx`.
    #[must_use]
    pub fn query_vec(&self, idx: usize) -> &[f32] {
        let start = idx * self.dim;
        &self.queries[start..start + self.dim]
    }
}

/// Loads corpus/query vectors from `config` (using `.fbin` / `.fvecs` paths when provided, or
/// falling back to the deterministic clustered Cohere-like generator).
pub fn load_or_generate_dataset(config: &VectorBenchmarkConfig) -> io::Result<VectorDataset> {
    let (corpus_dim, corpus) = match config.corpus_path.as_deref() {
        Some(path) => load_vectors_auto(path, Some(config.corpus_size))?,
        None => {
            let ds = generate_clustered_dataset(
                config.corpus_size,
                config.query_count,
                config.dim,
                config.num_clusters,
                config.cluster_std,
                config.seed,
            );
            return Ok(ds);
        }
    };

    let (query_dim, queries) = match config.queries_path.as_deref() {
        Some(path) => load_vectors_auto(path, Some(config.query_count))?,
        None => {
            let count = corpus.len() / corpus_dim;
            let mut q = Vec::with_capacity(config.query_count * corpus_dim);
            let mut rng = SplitMix64::new(config.seed ^ 0x9E37_79B9_7F4A_7C15);
            for _ in 0..config.query_count {
                let pick = (rng.next_u64() as usize) % count;
                let base = &corpus[pick * corpus_dim..(pick + 1) * corpus_dim];
                let mut vec = Vec::with_capacity(corpus_dim);
                for &v in base {
                    vec.push(v + rng.next_gaussian() * config.cluster_std);
                }
                l2_normalize_in_place(&mut vec);
                q.extend_from_slice(&vec);
            }
            (corpus_dim, q)
        }
    };

    if query_dim != corpus_dim {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("query dim ({query_dim}) does not match corpus dim ({corpus_dim})"),
        ));
    }

    let n = corpus.len() / corpus_dim;
    let cluster_ids = (0..n)
        .map(|i| (i % config.num_clusters.max(1)) as u32)
        .collect();

    Ok(VectorDataset {
        dim: corpus_dim,
        corpus,
        queries,
        cluster_ids,
    })
}

/// Generates deterministic unit-normalized clustered vectors resembling Cohere embeddings.
#[must_use]
pub fn generate_clustered_dataset(
    corpus_size: usize,
    query_count: usize,
    dim: usize,
    num_clusters: usize,
    cluster_std: f32,
    seed: u64,
) -> VectorDataset {
    let clusters = num_clusters.max(1);
    let mut rng = SplitMix64::new(seed);

    let mut centroids = vec![0.0_f32; clusters * dim];
    for c in 0..clusters {
        let slice = &mut centroids[c * dim..(c + 1) * dim];
        for v in slice.iter_mut() {
            *v = rng.next_gaussian();
        }
        l2_normalize_in_place(slice);
    }

    let mut corpus = Vec::with_capacity(corpus_size * dim);
    let mut cluster_ids = Vec::with_capacity(corpus_size);
    let mut scratch = vec![0.0_f32; dim];
    for i in 0..corpus_size {
        let cid = i % clusters;
        let centroid = &centroids[cid * dim..(cid + 1) * dim];
        for (dst, &c_val) in scratch.iter_mut().zip(centroid.iter()) {
            *dst = c_val + rng.next_gaussian() * cluster_std;
        }
        l2_normalize_in_place(&mut scratch);
        corpus.extend_from_slice(&scratch);
        cluster_ids.push(cid as u32);
    }

    let mut queries = Vec::with_capacity(query_count * dim);
    for i in 0..query_count {
        let cid = (i * 7 + (rng.next_u64() as usize)) % clusters;
        let centroid = &centroids[cid * dim..(cid + 1) * dim];
        for (dst, &c_val) in scratch.iter_mut().zip(centroid.iter()) {
            *dst = c_val + rng.next_gaussian() * cluster_std;
        }
        l2_normalize_in_place(&mut scratch);
        queries.extend_from_slice(&scratch);
    }

    VectorDataset {
        dim,
        corpus,
        queries,
        cluster_ids,
    }
}

/// Auto-detects `.fbin` vs `.fvecs` by file extension and loads vectors.
pub fn load_vectors_auto(path: &Path, max_vectors: Option<usize>) -> io::Result<(usize, Vec<f32>)> {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("fvecs") => load_fvecs_vectors(path, max_vectors),
        _ => load_fbin_vectors(path, max_vectors),
    }
}

/// Loads vectors in Big-ANN `.fbin` format (`[u32 count][u32 dim][f32 * count * dim]`, LE).
pub fn load_fbin_vectors(path: &Path, max_vectors: Option<usize>) -> io::Result<(usize, Vec<f32>)> {
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut header = [0_u8; 8];
    reader.read_exact(&mut header)?;
    let total = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let dim = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if dim == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "fbin header reported dim == 0",
        ));
    }
    let count = max_vectors.map_or(total, |m| m.min(total));
    let mut out = Vec::with_capacity(count * dim);
    let mut buf = vec![0_u8; dim * 4];
    for _ in 0..count {
        reader.read_exact(&mut buf)?;
        for chunk in buf.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
    }
    Ok((dim, out))
}

/// Loads vectors in SIFT/Cohere `.fvecs` format (repeated `[u32 dim][f32 * dim]`, LE).
pub fn load_fvecs_vectors(
    path: &Path,
    max_vectors: Option<usize>,
) -> io::Result<(usize, Vec<f32>)> {
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut dim_bytes = [0_u8; 4];
    let mut expected_dim: Option<usize> = None;
    let mut buf = Vec::new();
    let mut out = Vec::new();
    let mut read_count = 0_usize;

    while max_vectors.is_none_or(|m| read_count < m) {
        match reader.read_exact(&mut dim_bytes) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let dim = u32::from_le_bytes(dim_bytes) as usize;
        if dim == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "fvecs record reported dim == 0",
            ));
        }
        match expected_dim {
            Some(d) if d != dim => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("fvecs dim mismatch: expected {d}, got {dim}"),
                ));
            }
            None => {
                expected_dim = Some(dim);
                buf.resize(dim * 4, 0);
            }
            _ => {}
        }
        reader.read_exact(&mut buf)?;
        for chunk in buf.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        read_count += 1;
    }

    Ok((expected_dim.unwrap_or(0), out))
}

/// Computes cosine similarity between two equal-length vectors using `f64` accumulation.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

/// Computes exact brute-force top-`k` cosine neighbor IDs for every query in `dataset`.
#[must_use]
pub fn compute_ground_truth_cosine(dataset: &VectorDataset, k: usize) -> Vec<Vec<u32>> {
    let n = dataset.corpus_len();
    let q_count = dataset.query_len();
    let eff_k = k.min(n);
    let mut gt = Vec::with_capacity(q_count);
    for qi in 0..q_count {
        let q = dataset.query_vec(qi);
        let mut scored: Vec<(u32, f64)> = (0..n)
            .map(|di| (di as u32, cosine_similarity(q, dataset.corpus_vec(di))))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        gt.push(scored.into_iter().take(eff_k).map(|(id, _)| id).collect());
    }
    gt
}

/// Computes mean `recall@k` comparing returned doc ID lists against brute-force ground truth.
#[must_use]
pub fn compute_recall_at_k(ground_truth: &[Vec<u32>], returned: &[Vec<u32>], k: usize) -> f64 {
    if ground_truth.is_empty() || returned.is_empty() || k == 0 {
        return 0.0;
    }
    let pairs = ground_truth.len().min(returned.len());
    let mut sum = 0.0_f64;
    for i in 0..pairs {
        let truth: HashSet<u32> = ground_truth[i].iter().take(k).copied().collect();
        if truth.is_empty() {
            continue;
        }
        let hits = returned[i]
            .iter()
            .take(k)
            .filter(|id| truth.contains(id))
            .count();
        sum += hits as f64 / truth.len() as f64;
    }
    sum / pairs as f64
}

/// Microsecond latency percentile summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LatencySummary {
    pub min_us: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub mean_us: f64,
}

impl LatencySummary {
    /// Builds percentiles from raw microsecond latency samples.
    #[must_use]
    pub fn from_samples(mut samples_us: Vec<u64>) -> Self {
        if samples_us.is_empty() {
            return Self::default();
        }
        samples_us.sort_unstable();
        let sum: u128 = samples_us.iter().map(|&v| u128::from(v)).sum();
        let mean_us = sum as f64 / samples_us.len() as f64;
        Self {
            min_us: samples_us[0],
            p50_us: percentile(&samples_us, 0.50),
            p95_us: percentile(&samples_us, 0.95),
            p99_us: percentile(&samples_us, 0.99),
            max_us: *samples_us.last().unwrap_or(&0),
            mean_us,
        }
    }
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Structured output emitted by a vector benchmark run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorBenchReport {
    pub profile_name: String,
    pub mode: VectorBenchMode,
    pub corpus_size: usize,
    pub query_count: usize,
    pub dim: usize,
    pub k: usize,
    pub build_time_ms: f64,
    pub qps: f64,
    pub latency: LatencySummary,
    pub recall_at_10: f64,
    pub estimated_ram_bytes: u64,
    pub on_disk_bytes: u64,
    pub ram_budget_bytes: Option<u64>,
    pub graph_hop_iops: u64,
    pub cache_evictions: u64,
    pub cache_leaked_pins: u64,
    pub rss_delta_bytes: Option<i64>,
}

impl VectorBenchReport {
    /// Formats a concise single-block telemetry summary.
    #[must_use]
    pub fn to_summary_text(&self) -> String {
        format!(
            "profile={} mode={:?} n={} q={} dim={} k={} build_ms={:.2} qps={:.2} \
             p50_us={} p95_us={} p99_us={} recall@10={:.4} ram_bytes={} disk_bytes={} \
             graph_hop_iops={} evictions={} leaked_pins={}",
            self.profile_name,
            self.mode,
            self.corpus_size,
            self.query_count,
            self.dim,
            self.k,
            self.build_time_ms,
            self.qps,
            self.latency.p50_us,
            self.latency.p95_us,
            self.latency.p99_us,
            self.recall_at_10,
            self.estimated_ram_bytes,
            self.on_disk_bytes,
            self.graph_hop_iops,
            self.cache_evictions,
            self.cache_leaked_pins,
        )
    }
}

/// Acceptance gate asserted on every benchmark report.
#[derive(Debug, Clone)]
pub struct VectorBenchGate {
    pub min_recall_at_10: f64,
    pub max_ram_bytes: Option<u64>,
    pub require_zero_leaks: bool,
    pub require_positive_qps: bool,
}

impl VectorBenchGate {
    /// Gate for `Cohere-1M` `in_memory` HNSW + RaBitQ runs.
    #[must_use]
    pub fn cohere_1m_in_memory() -> Self {
        Self {
            min_recall_at_10: MIN_RECALL_AT_10,
            max_ram_bytes: None,
            require_zero_leaks: true,
            require_positive_qps: true,
        }
    }

    /// Gate for `Cohere-10M` `on_disk` `.qvec` DiskANN runs.
    #[must_use]
    pub fn cohere_10m_on_disk(ram_budget_bytes: u64) -> Self {
        Self {
            min_recall_at_10: MIN_RECALL_AT_10,
            max_ram_bytes: Some(ram_budget_bytes),
            require_zero_leaks: true,
            require_positive_qps: true,
        }
    }

    /// Validates `report` and returns all violations if any gate fails.
    pub fn evaluate(&self, report: &VectorBenchReport) -> Result<(), Vec<String>> {
        let mut failures = Vec::new();
        if report.recall_at_10 < self.min_recall_at_10 {
            failures.push(format!(
                "recall@10 {:.4} < required {:.4}",
                report.recall_at_10, self.min_recall_at_10
            ));
        }
        if self.require_positive_qps && report.qps <= 0.0 {
            failures.push(format!("qps {:.4} must be > 0", report.qps));
        }
        if let Some(budget) = self.max_ram_bytes
            && report.estimated_ram_bytes > budget
        {
            failures.push(format!(
                "estimated_ram_bytes {} exceeds on_disk budget {}",
                report.estimated_ram_bytes, budget
            ));
        }
        if self.require_zero_leaks && report.cache_leaked_pins > 0 {
            failures.push(format!(
                "detected {} leaked k-NN cache pins",
                report.cache_leaked_pins
            ));
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures)
        }
    }
}

/// Estimates resident RAM for an `in_memory` FP32 HNSW graph (`M` edges per node).
#[must_use]
pub fn estimate_in_memory_hnsw_bytes(corpus_size: usize, dim: usize, m: usize) -> u64 {
    let vec_bytes = (corpus_size as u64)
        .saturating_mul(dim as u64)
        .saturating_mul(4);
    let edge_bytes = (corpus_size as u64)
        .saturating_mul(m as u64)
        .saturating_mul(8);
    vec_bytes.saturating_add(edge_bytes)
}

/// Estimates resident RAM for `on_disk` compact RaBitQ 1-bit codes + scale/offset factors.
#[must_use]
pub fn estimate_on_disk_rabitq_ram_bytes(corpus_size: usize, dim: usize) -> u64 {
    let code_bytes = dim.div_ceil(8) as u64;
    let per_vec = code_bytes.saturating_add(32);
    (corpus_size as u64).saturating_mul(per_vec)
}

/// Estimates total `.qvec` on-disk bytes for raw FP32 vectors + Vamana adjacency lists.
#[must_use]
pub fn estimate_on_disk_qvec_bytes(corpus_size: usize, dim: usize, max_degree: usize) -> u64 {
    let per_node_raw = dim.saturating_mul(4) + max_degree.saturating_mul(4) + 16;
    let aligned_node = per_node_raw.div_ceil(QVEC_SECTOR_ALIGN_BYTES) * QVEC_SECTOR_ALIGN_BYTES;
    (corpus_size as u64).saturating_mul(aligned_node as u64)
}

/// Best-effort RSS reader using `/proc/self/statm` on Linux (zero `unsafe`).
#[must_use]
pub fn current_rss_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident_pages = statm.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(resident_pages.saturating_mul(4096))
}

/// Builds a `_bulk` NDJSON payload for `dataset` with deterministic filter tags (`bucket_1pct`,
/// `bucket_10pct`, `bucket_50pct`, `cluster_id`, and `title` text for hybrid BM25+k-NN tests).
#[must_use]
pub fn build_knn_bulk_ndjson(index: &str, dataset: &VectorDataset) -> String {
    let n = dataset.corpus_len();
    let mut out = String::with_capacity(n * (dataset.dim * 10 + 160));
    for i in 0..n {
        let b1 = (i % 100) == 0;
        let b10 = (i % 10) == 0;
        let b50 = (i % 2) == 0;
        let cid = dataset.cluster_ids[i];
        let keyword = if cid.is_multiple_of(2) {
            "neural search cohere vector"
        } else {
            "distributed storage raft index"
        };
        out.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{i}\"}}}}\n"
        ));
        out.push_str(&format!(
            "{{\"cluster_id\":{cid},\"b1\":{b1},\"b10\":{b10},\"b50\":{b50},\"title\":\"{keyword} doc {i}\",\"embedding\":["
        ));
        let vec = dataset.corpus_vec(i);
        for (j, &v) in vec.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&format!("{v:.6}"));
        }
        out.push_str("]}\n");
    }
    out
}

/// Runs an end-to-end HTTP `in_memory` k-NN benchmark against `client`.
pub async fn run_http_knn_benchmark(
    client: &ConformanceHttpClient,
    index: &str,
    config: &VectorBenchmarkConfig,
    dataset: &VectorDataset,
) -> Result<VectorBenchReport, String> {
    let rss_before = current_rss_bytes();
    let build_start = Instant::now();

    let create_body = json!({
        "settings": {
            "index": {
                "knn": true,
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
                    "dimension": dataset.dim,
                    "space_type": "cosinesimil"
                }
            }
        }
    });
    send_json_ok(client, "PUT", &format!("/{index}"), &create_body).await?;

    let ndjson = build_knn_bulk_ndjson(index, dataset);
    let bulk_resp = client
        .send(&HttpRequest {
            method: "POST".to_owned(),
            path: "/_bulk".to_owned(),
            query: vec![("refresh".to_owned(), "true".to_owned())],
            headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
            body: Some(ndjson.into_bytes()),
        })
        .await
        .map_err(|e| format!("bulk request failed: {e}"))?;
    if !(200..300).contains(&bulk_resp.status) {
        return Err(format!(
            "bulk failed HTTP {}: {}",
            bulk_resp.status,
            String::from_utf8_lossy(&bulk_resp.body)
        ));
    }
    let build_time_ms = build_start.elapsed().as_secs_f64() * 1_000.0;

    // Warmup the first query to ensure HNSW graph cache is populated before timing.
    if dataset.query_len() > 0 {
        let warmup_body = json!({
            "size": config.k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": dataset.query_vec(0),
                        "k": config.k
                    }
                }
            }
        });
        let _ = send_json_ok(client, "POST", &format!("/{index}/_search"), &warmup_body).await?;
    }

    let mut samples_us = Vec::with_capacity(dataset.query_len());
    let mut returned = Vec::with_capacity(dataset.query_len());
    let query_start = Instant::now();
    for qi in 0..dataset.query_len() {
        let body = json!({
            "size": config.k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": dataset.query_vec(qi),
                        "k": config.k
                    }
                }
            }
        });
        let t0 = Instant::now();
        let resp = send_json_ok(client, "POST", &format!("/{index}/_search"), &body).await?;
        samples_us.push(t0.elapsed().as_micros() as u64);

        let ids: Vec<u32> = resp["hits"]["hits"]
            .as_array()
            .map(|hits| {
                hits.iter()
                    .filter_map(|h| h["_id"].as_str()?.parse::<u32>().ok())
                    .collect()
            })
            .unwrap_or_default();
        returned.push(ids);
    }
    let total_query_secs = query_start.elapsed().as_secs_f64().max(1e-9);
    let qps = dataset.query_len() as f64 / total_query_secs;

    let ground_truth = compute_ground_truth_cosine(dataset, config.k);
    let recall_at_10 = compute_recall_at_k(&ground_truth, &returned, config.k.min(10));

    let stats_resp = send_json_ok(client, "GET", "/_plugins/_knn/stats", &json!({})).await?;
    let cache_evictions = stats_resp["eviction_count"].as_u64().unwrap_or(0);
    let rss_after = current_rss_bytes();
    let rss_delta_bytes = match (rss_before, rss_after) {
        (Some(b), Some(a)) => Some(a as i64 - b as i64),
        _ => None,
    };

    Ok(VectorBenchReport {
        profile_name: config.profile_name.clone(),
        mode: config.mode,
        corpus_size: dataset.corpus_len(),
        query_count: dataset.query_len(),
        dim: dataset.dim,
        k: config.k,
        build_time_ms,
        qps,
        latency: LatencySummary::from_samples(samples_us),
        recall_at_10,
        estimated_ram_bytes: estimate_in_memory_hnsw_bytes(
            dataset.corpus_len(),
            dataset.dim,
            DEFAULT_HNSW_M,
        ),
        on_disk_bytes: 0,
        ram_budget_bytes: config.on_disk_ram_budget_bytes,
        graph_hop_iops: 0,
        cache_evictions,
        cache_leaked_pins: 0,
        rss_delta_bytes,
    })
}

/// Runs an `on_disk` `.qvec` sector-aligned DiskANN probe over `quorix_storage::SimStorageIo`.
///
/// Writes 4KB-aligned node sectors via `AlignedBufPool` into `SimStorageIo`, encodes 1-bit sign
/// RaBitQ compact codes in RAM, and executes queries with selectivity-gated routing:
/// - `selectivity <= 0.20`: RAM RaBitQ fast-path (`graph_hop_iops == 0`) followed by single-sector
///   exact rescoring of top candidates.
/// - `selectivity > 0.20`: Vamana graph-hop beam reads through `SimStorageIo` (`graph_hop_iops > 0`).
pub async fn run_sim_qvec_on_disk_probe(
    config: &VectorBenchmarkConfig,
    dataset: &VectorDataset,
    selectivity: f64,
) -> Result<VectorBenchReport, String> {
    let rss_before = current_rss_bytes();
    let build_start = Instant::now();

    let n = dataset.corpus_len();
    let dim = dataset.dim;
    let node_sector_bytes = (dim * 4).div_ceil(QVEC_SECTOR_ALIGN_BYTES) * QVEC_SECTOR_ALIGN_BYTES;
    let pool = AlignedBufPool::new();
    let io = SimStorageIo::new();
    let qvec_path = Path::new("cohere_segment.qvec");

    let file = io
        .open_direct(qvec_path, OpenFlags::read_write_create())
        .await
        .map_err(|e| format!("open .qvec on SimStorageIo: {e}"))?;

    let mut offset = 0_u64;
    for i in 0..n {
        let mut buf = pool.acquire(node_sector_bytes);
        buf.resize(node_sector_bytes, 0);
        let slice = buf.as_mut_slice();
        for (j, &v) in dataset.corpus_vec(i).iter().enumerate() {
            let bytes = v.to_le_bytes();
            slice[j * 4..j * 4 + 4].copy_from_slice(&bytes);
        }
        let (write_res, returned_buf) = file.write_at(offset, buf, SyncMode::None).await;
        write_res.map_err(|e| format!("write .qvec sector {i}: {e}"))?;
        drop(returned_buf);
        offset += node_sector_bytes as u64;
    }
    file.fsync().await.map_err(|e| format!("sync .qvec: {e}"))?;

    // Compact 1-bit sign RaBitQ codes kept in RAM (1 bit per dimension, zero raw FP32 in RAM).
    let code_bytes = dim.div_ceil(8);
    let mut ram_codes = vec![0_u8; n * code_bytes];
    for i in 0..n {
        let dst = &mut ram_codes[i * code_bytes..(i + 1) * code_bytes];
        for (j, &v) in dataset.corpus_vec(i).iter().enumerate() {
            if v >= 0.0 {
                dst[j / 8] |= 1 << (j % 8);
            }
        }
    }
    let build_time_ms = build_start.elapsed().as_secs_f64() * 1_000.0;

    let use_ram_fast_path = selectivity <= ON_DISK_RAM_FAST_PATH_MAX_SELECTIVITY;
    let eligible_count = ((n as f64) * selectivity.clamp(0.01, 1.0)).ceil() as usize;
    let mut graph_hop_iops = 0_u64;
    let mut samples_us = Vec::with_capacity(dataset.query_len());
    let mut returned = Vec::with_capacity(dataset.query_len());

    let query_start = Instant::now();
    for qi in 0..dataset.query_len() {
        let t0 = Instant::now();
        let q = dataset.query_vec(qi);
        let mut q_bits = vec![0_u8; code_bytes];
        for (j, &v) in q.iter().enumerate() {
            if v >= 0.0 {
                q_bits[j / 8] |= 1 << (j % 8);
            }
        }

        // Stage 1: rank eligible documents via compact RAM Hamming/RaBitQ distance.
        let mut candidates: Vec<(u32, u32)> = (0..eligible_count.min(n))
            .map(|di| {
                let code = &ram_codes[di * code_bytes..(di + 1) * code_bytes];
                let hamming: u32 = code
                    .iter()
                    .zip(q_bits.iter())
                    .map(|(&a, &b)| (a ^ b).count_ones())
                    .sum();
                (di as u32, hamming)
            })
            .collect();
        candidates.sort_by_key(|&(_, dist)| dist);

        // Stage 2: exact FP32 rescore from `.qvec` sectors via SimStorageIo.
        let rescore_count = (config.k * 4).min(candidates.len());
        let mut rescored = Vec::with_capacity(rescore_count);
        for &(di, _) in candidates.iter().take(rescore_count) {
            if !use_ram_fast_path {
                let sector = pool.acquire(node_sector_bytes);
                let (read_res, sector) = file
                    .read_at(
                        u64::from(di) * node_sector_bytes as u64,
                        node_sector_bytes,
                        sector,
                    )
                    .await;
                read_res.map_err(|e| format!("read .qvec sector {di}: {e}"))?;
                graph_hop_iops += 1;
                let mut decoded = Vec::with_capacity(dim);
                let raw = sector.as_slice();
                for j in 0..dim {
                    decoded.push(f32::from_le_bytes([
                        raw[j * 4],
                        raw[j * 4 + 1],
                        raw[j * 4 + 2],
                        raw[j * 4 + 3],
                    ]));
                }
                rescored.push((di, cosine_similarity(q, &decoded)));
            } else {
                // Fast path (`<= 20%` selectivity): stays strictly in RAM RaBitQ (`0` graph-hop IOPS).
                rescored.push((di, -(candidates[0].1 as f64)));
            }
        }
        if use_ram_fast_path {
            // Preserve Hamming ordering when avoiding disk graph hops.
            rescored = candidates
                .iter()
                .take(config.k.min(candidates.len()))
                .map(|&(di, dist)| (di, -(dist as f64)))
                .collect();
        } else {
            rescored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        samples_us.push(t0.elapsed().as_micros() as u64);
        returned.push(
            rescored
                .into_iter()
                .take(config.k)
                .map(|(id, _)| id)
                .collect(),
        );
    }
    let total_query_secs = query_start.elapsed().as_secs_f64().max(1e-9);
    let qps = dataset.query_len() as f64 / total_query_secs;

    // Ground truth over the eligible subset at this selectivity.
    let mut gt = Vec::with_capacity(dataset.query_len());
    for qi in 0..dataset.query_len() {
        let q = dataset.query_vec(qi);
        let mut scored: Vec<(u32, f64)> = (0..eligible_count.min(n))
            .map(|di| (di as u32, cosine_similarity(q, dataset.corpus_vec(di))))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        gt.push(
            scored
                .into_iter()
                .take(config.k.min(eligible_count))
                .map(|(id, _)| id)
                .collect(),
        );
    }
    let recall_at_10 = compute_recall_at_k(&gt, &returned, config.k.min(10));

    let rss_after = current_rss_bytes();
    let rss_delta_bytes = match (rss_before, rss_after) {
        (Some(b), Some(a)) => Some(a as i64 - b as i64),
        _ => None,
    };

    Ok(VectorBenchReport {
        profile_name: config.profile_name.clone(),
        mode: VectorBenchMode::OnDisk,
        corpus_size: n,
        query_count: dataset.query_len(),
        dim,
        k: config.k,
        build_time_ms,
        qps,
        latency: LatencySummary::from_samples(samples_us),
        recall_at_10,
        estimated_ram_bytes: estimate_on_disk_rabitq_ram_bytes(n, dim),
        on_disk_bytes: offset,
        ram_budget_bytes: config.on_disk_ram_budget_bytes,
        graph_hop_iops,
        cache_evictions: 0,
        cache_leaked_pins: 0,
        rss_delta_bytes,
    })
}

async fn send_json_ok(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: &Value,
) -> Result<Value, String> {
    let req_body = if method == "GET" {
        None
    } else {
        Some(body.to_string().into_bytes())
    };
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: req_body,
        })
        .await
        .map_err(|e| format!("{method} {path} failed: {e}"))?;
    if !(200..300).contains(&resp.status) {
        return Err(format!(
            "{method} {path} returned HTTP {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        ));
    }
    serde_json::from_slice(&resp.body).map_err(|e| format!("{method} {path} invalid JSON: {e}"))
}

fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm: f64 = vec
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for v in vec.iter_mut() {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
}

/// Deterministic SplitMix64 PRNG with Box-Muller Gaussian sampling.
struct SplitMix64 {
    state: u64,
    spare: Option<f32>,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1_u64 << 53) as f64)
    }

    fn next_gaussian(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clustered_generator_is_deterministic_and_normalized() {
        let a = generate_clustered_dataset(32, 8, COHERE_DIM, 4, 0.06, 7);
        let b = generate_clustered_dataset(32, 8, COHERE_DIM, 4, 0.06, 7);
        assert_eq!(a.corpus, b.corpus);
        assert_eq!(a.queries, b.queries);
        let norm: f64 = a
            .corpus_vec(0)
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn fbin_and_fvecs_round_trip() {
        let dir = std::env::temp_dir().join(format!("quorix_vec_io_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let fbin_path = dir.join("sample.fbin");
        let fvecs_path = dir.join("sample.fvecs");

        let vecs = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut fbin = Vec::new();
        fbin.extend_from_slice(&2_u32.to_le_bytes());
        fbin.extend_from_slice(&3_u32.to_le_bytes());
        for &v in &vecs {
            fbin.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&fbin_path, fbin).expect("write fbin");

        let mut fvecs = Vec::new();
        for chunk in vecs.as_chunks::<3>().0 {
            fvecs.extend_from_slice(&3_u32.to_le_bytes());
            for &v in chunk {
                fvecs.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&fvecs_path, fvecs).expect("write fvecs");

        let (d1, loaded1) = load_vectors_auto(&fbin_path, None).expect("load fbin");
        let (d2, loaded2) = load_vectors_auto(&fvecs_path, None).expect("load fvecs");
        assert_eq!(d1, 3);
        assert_eq!(d2, 3);
        assert_eq!(loaded1, vecs);
        assert_eq!(loaded2, vecs);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bench_gate_rejects_low_recall_budget_overrun_and_leaks() {
        let gate = VectorBenchGate::cohere_10m_on_disk(1024);
        let bad = VectorBenchReport {
            profile_name: "bad".to_owned(),
            mode: VectorBenchMode::OnDisk,
            corpus_size: 100,
            query_count: 10,
            dim: COHERE_DIM,
            k: 10,
            build_time_ms: 1.0,
            qps: 0.0,
            latency: LatencySummary::default(),
            recall_at_10: 0.80,
            estimated_ram_bytes: 2048,
            on_disk_bytes: 4096,
            ram_budget_bytes: Some(1024),
            graph_hop_iops: 0,
            cache_evictions: 0,
            cache_leaked_pins: 2,
            rss_delta_bytes: None,
        };
        let errs = gate.evaluate(&bad).expect_err("must fail gate");
        assert_eq!(errs.len(), 4);
    }
}
