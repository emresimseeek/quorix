//! Distributed scatter-gather search coordinator supporting `query_then_fetch` and
//! `dfs_query_then_fetch` with fail-closed `SecurityContext` propagation.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) and zero hot-path JSON DOM allocations.

#![deny(unsafe_code)]

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    BoxFuture, ClusterState, NodeId, QuorixClock, QuorixError, QuorixResult, QuorixRng,
    SecurityContext, ShardId,
};
use serde::{Deserialize, Serialize};
use tokio::task::JoinSet;

use crate::ars::AdaptiveReplicaSelector;
use crate::routing::{CoordinatorRouter, compute_index_doc_shard_id};

const NANOS_PER_MILLI: u64 = 1_000_000;

/// OpenSearch distributed search execution type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchType {
    /// Two-phase scatter-gather (default): query local shard stats, merge Top-K, fetch winners.
    #[default]
    QueryThenFetch,
    /// Three-phase scatter-gather: DFS global term/field statistics pre-pass, then query & fetch.
    ///
    /// Automatically downgraded to [`SearchType::QueryThenFetch`] when DLS is active on the
    /// request's [`SecurityContext`] to prevent cross-tenant IDF/doc-count leakage.
    DfsQueryThenFetch,
}

/// Shard-level or cluster-global collection statistics used for exact Lucene 10 BM25 scoring.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionStatistics {
    /// Total live document count matching the collection scope.
    pub doc_count: u64,
    /// Sum of token lengths per field (`avgdl = sum_total_term_freq / doc_count`).
    pub field_sum_total_term_freq: BTreeMap<String, u64>,
    /// Per-field per-term document frequency (`field -> (term -> df)`).
    pub term_doc_freqs: BTreeMap<String, BTreeMap<String, u64>>,
}

impl CollectionStatistics {
    /// Creates an empty [`CollectionStatistics`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sums another shard's [`CollectionStatistics`] into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.doc_count = self.doc_count.saturating_add(other.doc_count);
        for (field, &sum_ttf) in &other.field_sum_total_term_freq {
            *self
                .field_sum_total_term_freq
                .entry(field.clone())
                .or_insert(0) += sum_ttf;
        }
        for (field, terms) in &other.term_doc_freqs {
            let dst_terms = self.term_doc_freqs.entry(field.clone()).or_default();
            for (term, &df) in terms {
                *dst_terms.entry(term.clone()).or_insert(0) += df;
            }
        }
    }

    /// Returns the document frequency (`df`) for `(field, term)`.
    #[must_use]
    pub fn doc_freq(&self, field: &str, term: &str) -> u64 {
        self.term_doc_freqs
            .get(field)
            .and_then(|m| m.get(term))
            .copied()
            .unwrap_or(0)
    }

    /// Computes exact `avgdl` in `f64` for `field`.
    #[must_use]
    pub fn avgdl(&self, field: &str) -> f64 {
        if self.doc_count == 0 {
            return 0.0;
        }
        let sum_ttf = self
            .field_sum_total_term_freq
            .get(field)
            .copied()
            .unwrap_or(0);
        (sum_ttf as f64) / (self.doc_count as f64)
    }

    /// Computes Lucene 10 BM25 IDF in `f64`:
    /// `ln(1.0 + (doc_count - df + 0.5) / (df + 0.5))`.
    #[must_use]
    pub fn idf_lucene10(&self, field: &str, term: &str) -> f64 {
        let df = self.doc_freq(field, term) as f64;
        let n = self.doc_count as f64;
        let num = (n - df + 0.5).max(0.0);
        let den = df + 0.5;
        (1.0 + num / den).ln()
    }

    /// Computes exact Lucene 10 BM25 score (omitting the `(k1 + 1)` numerator constant):
    /// `score = idf * freq / (freq + k1 * (1.0 - b + b * doc_len / avgdl))`.
    #[must_use]
    pub fn bm25_score(
        &self,
        field: &str,
        term: &str,
        freq: f64,
        doc_len: f64,
        k1: f64,
        b: f64,
    ) -> f64 {
        if freq <= 0.0 || self.doc_count == 0 {
            return 0.0;
        }
        let idf = self.idf_lucene10(field, term);
        let avgdl = self.avgdl(field);
        let norm_factor = if avgdl > 0.0 {
            1.0 - b + b * (doc_len / avgdl)
        } else {
            1.0
        };
        let denom = freq + k1 * norm_factor;
        if denom <= 0.0 {
            0.0
        } else {
            idf * freq / denom
        }
    }
}

/// Default quantization scale for [`PercentileSketch`] (0.01 resolution).
pub const DEFAULT_PERCENTILE_SCALE: f64 = 100.0;

/// Deterministic, associative, commutative mergeable quantile histogram sketch.
///
/// Values are quantized as `bucket_key = (value * scale).round() as i64` and counted in a
/// sorted `BTreeMap<i64, u64>`. Because `u64` bucket count addition is both associative and
/// commutative, merging shards in flat order or in a 2-level Tree-Reduce produces **bit-exact**
/// identical state and quantile estimates (`p50`, `p95`, `p99`, etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PercentileSketch {
    /// Positive quantization multiplier (e.g. `100.0` for 0.01 precision).
    pub scale: f64,
    /// Ordered quantized bucket counts (`quantized_value -> count`).
    pub buckets: BTreeMap<i64, u64>,
}

impl PercentileSketch {
    /// Creates an empty sketch with the given positive `scale`.
    #[must_use]
    pub fn new(scale: f64) -> Self {
        let safe_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            DEFAULT_PERCENTILE_SCALE
        };
        Self {
            scale: safe_scale,
            buckets: BTreeMap::new(),
        }
    }

    /// Creates a sketch from raw numeric values using [`DEFAULT_PERCENTILE_SCALE`].
    #[must_use]
    pub fn from_values(values: impl IntoIterator<Item = f64>, scale: f64) -> Self {
        let mut sketch = Self::new(scale);
        for v in values {
            sketch.record(v);
        }
        sketch
    }

    /// Records a single finite numeric observation.
    pub fn record(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        let key = (value * self.scale).round() as i64;
        *self.buckets.entry(key).or_insert(0) += 1;
    }

    /// Merges another sketch with the same scale into `self` (associative & commutative).
    pub fn merge_from(&mut self, other: &Self) -> QuorixResult<()> {
        if self.scale.to_bits() != other.scale.to_bits() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "mismatched percentile sketch scales: {} vs {}",
                    self.scale, other.scale
                ),
            });
        }
        for (&k, &v) in &other.buckets {
            *self.buckets.entry(k).or_insert(0) += v;
        }
        Ok(())
    }

    /// Total number of recorded observations.
    #[must_use]
    pub fn total_count(&self) -> u64 {
        self.buckets
            .values()
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    /// Evaluates a single percentile `p` in `0.0..=100.0` using deterministic nearest-rank over
    /// the ordered buckets.
    #[must_use]
    pub fn percentile(&self, p: f64) -> Option<f64> {
        let total = self.total_count();
        if total == 0 {
            return None;
        }
        let clamped = p.clamp(0.0, 100.0);
        let target_rank = ((clamped / 100.0) * (total as f64)).ceil().max(1.0) as u64;
        let mut cumulative = 0u64;
        for (&k, &count) in &self.buckets {
            cumulative = cumulative.saturating_add(count);
            if cumulative >= target_rank {
                return Some((k as f64) / self.scale);
            }
        }
        self.buckets
            .keys()
            .next_back()
            .map(|&k| (k as f64) / self.scale)
    }

    /// Evaluates multiple percentiles, returning `(percent, value)` pairs in requested order.
    #[must_use]
    pub fn evaluate(&self, percents: &[f64]) -> Vec<(f64, Option<f64>)> {
        percents.iter().map(|&p| (p, self.percentile(p))).collect()
    }

    /// Approximate heap byte footprint of this sketch.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.buckets.len() * (std::mem::size_of::<i64>() + std::mem::size_of::<u64>() + 16)
    }
}

/// Partial aggregation specification sent from coordinator to shards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PartialAggSpec {
    /// Term frequency bucket aggregation.
    Terms {
        /// Target keyword/text field.
        field: String,
        /// Maximum number of buckets returned after coordinator reduce.
        size: usize,
    },
    /// Count of non-missing field values.
    ValueCount {
        /// Target field.
        field: String,
    },
    /// Sum metric aggregation.
    Sum {
        /// Target numeric field.
        field: String,
    },
    /// Minimum metric aggregation.
    Min {
        /// Target numeric field.
        field: String,
    },
    /// Maximum metric aggregation.
    Max {
        /// Target numeric field.
        field: String,
    },
    /// Arithmetic mean metric aggregation.
    Avg {
        /// Target numeric field.
        field: String,
    },
    /// Combined `count`/`min`/`max`/`avg`/`sum` stats aggregation.
    Stats {
        /// Target numeric field.
        field: String,
    },
    /// Fixed-interval numeric histogram keyed by `floor(value / interval) as i64`.
    Histogram {
        /// Target numeric field.
        field: String,
        /// Positive bucket width.
        interval: f64,
    },
    /// Fixed-interval date histogram keyed by bucket epoch millis.
    DateHistogram {
        /// Target date field (epoch millis).
        field: String,
        /// Positive bucket width in milliseconds.
        fixed_interval_ms: i64,
    },
    /// Mergeable deterministic percentiles aggregation (e.g., `p50`, `p95`, `p99`).
    Percentiles {
        /// Target numeric field.
        field: String,
        /// Requested percentiles in `0.0..=100.0` (e.g. `[50.0, 95.0, 99.0]`).
        percents: Vec<f64>,
        /// Quantization multiplier for [`PercentileSketch`].
        scale: f64,
    },
}

/// Partial or reduced aggregation result produced by shards and merged by the coordinator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PartialAggResult {
    /// Term bucket counts (`key -> doc_count`).
    Terms {
        /// Bucket counts.
        buckets: BTreeMap<String, u64>,
    },
    /// Non-missing value count.
    ValueCount(u64),
    /// Sum of numeric values.
    Sum(f64),
    /// Minimum numeric value (`None` if no values matched).
    Min(Option<f64>),
    /// Maximum numeric value (`None` if no values matched).
    Max(Option<f64>),
    /// Partial average accumulator (`value = sum / count`).
    Avg {
        /// Sum of values.
        sum: f64,
        /// Number of values.
        count: u64,
    },
    /// Combined numeric statistics accumulator.
    Stats {
        /// Number of values.
        count: u64,
        /// Minimum value.
        min: Option<f64>,
        /// Maximum value.
        max: Option<f64>,
        /// Sum of values.
        sum: f64,
    },
    /// Numeric histogram bucket counts (`bucket_index -> doc_count`).
    Histogram {
        /// Bucket counts keyed by integer bucket index.
        buckets: BTreeMap<i64, u64>,
    },
    /// Date histogram bucket counts (`bucket_epoch_ms -> doc_count`).
    DateHistogram {
        /// Bucket counts keyed by bucket start epoch millis.
        buckets: BTreeMap<i64, u64>,
    },
    /// Deterministic mergeable percentile sketch.
    Percentiles {
        /// Quantized histogram sketch enabling bit-exact associative merging.
        sketch: PercentileSketch,
    },
}

impl PartialAggResult {
    /// Computes the average value for [`PartialAggResult::Avg`] or [`PartialAggResult::Stats`].
    #[must_use]
    pub fn avg_value(&self) -> Option<f64> {
        match *self {
            Self::Avg { sum, count } | Self::Stats { sum, count, .. } if count > 0 => {
                Some(sum / (count as f64))
            }
            _ => None,
        }
    }

    /// Merges another partial aggregation result of the same variant into `self`.
    pub fn merge_from(&mut self, other: &Self) -> QuorixResult<()> {
        match (self, other) {
            (Self::Terms { buckets: dst }, Self::Terms { buckets: src }) => {
                for (k, &v) in src {
                    *dst.entry(k.clone()).or_insert(0) += v;
                }
            }
            (Self::ValueCount(dst), Self::ValueCount(src)) => {
                *dst = dst.saturating_add(*src);
            }
            (Self::Sum(dst), Self::Sum(src)) => {
                *dst += *src;
            }
            (Self::Min(dst), Self::Min(src)) => {
                *dst = merge_min(*dst, *src);
            }
            (Self::Max(dst), Self::Max(src)) => {
                *dst = merge_max(*dst, *src);
            }
            (
                Self::Avg {
                    sum: d_sum,
                    count: d_cnt,
                },
                Self::Avg {
                    sum: s_sum,
                    count: s_cnt,
                },
            ) => {
                *d_sum += *s_sum;
                *d_cnt = d_cnt.saturating_add(*s_cnt);
            }
            (
                Self::Stats {
                    count: d_cnt,
                    min: d_min,
                    max: d_max,
                    sum: d_sum,
                },
                Self::Stats {
                    count: s_cnt,
                    min: s_min,
                    max: s_max,
                    sum: s_sum,
                },
            ) => {
                *d_cnt = d_cnt.saturating_add(*s_cnt);
                *d_min = merge_min(*d_min, *s_min);
                *d_max = merge_max(*d_max, *s_max);
                *d_sum += *s_sum;
            }
            (Self::Histogram { buckets: dst }, Self::Histogram { buckets: src })
            | (Self::DateHistogram { buckets: dst }, Self::DateHistogram { buckets: src }) => {
                for (&k, &v) in src {
                    *dst.entry(k).or_insert(0) += v;
                }
            }
            (Self::Percentiles { sketch: dst }, Self::Percentiles { sketch: src }) => {
                dst.merge_from(src)?;
            }
            (lhs, rhs) => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("mismatched partial aggregation variants: {lhs:?} vs {rhs:?}"),
                });
            }
        }
        Ok(())
    }

    /// Returns `terms` buckets sorted deterministically by `(count desc, key asc)` and truncated
    /// to `size`.
    #[must_use]
    pub fn top_terms(&self, size: usize) -> Vec<(String, u64)> {
        let Self::Terms { buckets } = self else {
            return Vec::new();
        };
        let mut items: Vec<(String, u64)> = buckets.iter().map(|(k, &v)| (k.clone(), v)).collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(size);
        items
    }

    /// Evaluates requested percentiles when this result is [`PartialAggResult::Percentiles`].
    #[must_use]
    pub fn percentile_values(&self, percents: &[f64]) -> Vec<(f64, Option<f64>)> {
        match self {
            Self::Percentiles { sketch } => sketch.evaluate(percents),
            _ => Vec::new(),
        }
    }

    /// Approximate in-memory byte footprint of this partial aggregation result.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        match self {
            Self::Terms { buckets } => {
                base + buckets
                    .keys()
                    .map(|k| std::mem::size_of::<String>() + k.len() + 24)
                    .sum::<usize>()
            }
            Self::Histogram { buckets } | Self::DateHistogram { buckets } => {
                base + buckets.len()
                    * (std::mem::size_of::<i64>() + std::mem::size_of::<u64>() + 16)
            }
            Self::Percentiles { sketch } => base + sketch.estimated_bytes(),
            Self::ValueCount(_)
            | Self::Sum(_)
            | Self::Min(_)
            | Self::Max(_)
            | Self::Avg { .. }
            | Self::Stats { .. } => base,
        }
    }
}

#[inline]
fn merge_min(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

#[inline]
fn merge_max(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Merges per-shard partial aggregation maps into coordinator-reduced results.
pub fn merge_partial_aggs(
    specs: &BTreeMap<String, PartialAggSpec>,
    shard_responses: &[BTreeMap<String, PartialAggResult>],
) -> QuorixResult<BTreeMap<String, PartialAggResult>> {
    let mut merged: BTreeMap<String, PartialAggResult> = BTreeMap::new();
    for shard_aggs in shard_responses {
        for (name, agg) in shard_aggs {
            if let Some(existing) = merged.get_mut(name) {
                existing.merge_from(agg)?;
            } else {
                merged.insert(name.clone(), agg.clone());
            }
        }
    }

    // Apply coordinator-side size truncation on Terms aggregations while preserving deterministic
    // bucket counts.
    for (name, spec) in specs {
        if let PartialAggSpec::Terms { size, .. } = spec
            && let Some(PartialAggResult::Terms { buckets }) = merged.get_mut(name)
            && buckets.len() > *size
        {
            let mut items: Vec<(String, u64)> =
                buckets.iter().map(|(k, &v)| (k.clone(), v)).collect();
            items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            items.truncate(*size);
            buckets.clear();
            for (k, v) in items {
                buckets.insert(k, v);
            }
        }
    }

    Ok(merged)
}

/// Query-phase request dispatched to a single shard copy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardQueryRequest {
    /// Target index name.
    pub index: String,
    /// Target shard ID.
    pub shard_id: ShardId,
    /// Optional structured `(field, term)` pairs used for DFS statistics and BM25 scoring.
    pub query_terms: Vec<(String, String)>,
    /// Raw encoded query DSL bytes (zero JSON DOM allocation).
    pub raw_query: Vec<u8>,
    /// Maximum hits requested from this shard (`from + size`).
    pub from_plus_size: usize,
    /// Partial aggregations to compute locally on the shard.
    pub aggregations: BTreeMap<String, PartialAggSpec>,
    /// Global collection statistics populated only during `dfs_query_then_fetch` when DLS is
    /// inactive.
    pub global_stats: Option<CollectionStatistics>,
    /// Remaining coordinator deadline budget in milliseconds.
    pub remaining_timeout_ms: u64,
}

/// Lightweight Query Phase hit (no `_source` or stored fields fetched yet).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardDocHit {
    /// Owning shard ID.
    pub shard_id: ShardId,
    /// Shard-local document ID.
    pub doc_id: u32,
    /// Computed relevance score.
    pub score: f32,
}

/// Query-phase response returned by a single shard copy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardQueryResponse {
    /// Responding shard ID.
    pub shard_id: ShardId,
    /// Total matching documents on this shard.
    pub total_hits: u64,
    /// Top `from + size` hits sorted locally.
    pub hits: Vec<ShardDocHit>,
    /// Partial aggregation results for this shard.
    pub aggregations: BTreeMap<String, PartialAggResult>,
    /// Node queue-depth signal fed back into ARS.
    pub queue_depth: f64,
}

impl ShardQueryResponse {
    /// Approximate in-memory byte footprint of this shard query response.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let base = std::mem::size_of::<Self>();
        let hits_bytes = self.hits.len() * std::mem::size_of::<ShardDocHit>();
        let aggs_bytes: usize = self
            .aggregations
            .iter()
            .map(|(k, v)| std::mem::size_of::<String>() + k.len() + v.estimated_bytes() + 16)
            .sum();
        base + hits_bytes + aggs_bytes
    }
}

/// Fetch-phase request dispatched only to shards owning final winning hits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardFetchRequest {
    /// Target index name.
    pub index: String,
    /// Target shard ID.
    pub shard_id: ShardId,
    /// Exact winning shard-local document IDs to fetch.
    pub doc_ids: Vec<u32>,
    /// Remaining coordinator deadline budget in milliseconds.
    pub remaining_timeout_ms: u64,
}

/// Single document returned during the Fetch Phase.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchedDoc {
    /// Owning shard ID.
    pub shard_id: ShardId,
    /// Shard-local document ID.
    pub doc_id: u32,
    /// External document `_id`.
    pub id: String,
    /// Raw `_source` bytes (zero JSON DOM allocation).
    pub source: Vec<u8>,
}

/// Fetch-phase response returned by a shard copy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardFetchResponse {
    /// Responding shard ID.
    pub shard_id: ShardId,
    /// Fetched documents matching requested `doc_ids`.
    pub docs: Vec<FetchedDoc>,
    /// Node queue-depth signal fed back into ARS.
    pub queue_depth: f64,
}

/// Final winning hit returned by [`ScatterGatherCoordinator::execute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributedSearchHit {
    /// Owning shard ID.
    pub shard_id: ShardId,
    /// Shard-local document ID.
    pub doc_id: u32,
    /// External document `_id`.
    pub id: String,
    /// Relevance score.
    pub score: f32,
    /// Raw `_source` bytes fetched in Phase 2.
    pub source: Vec<u8>,
}

/// Incoming distributed search request executed by [`ScatterGatherCoordinator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributedSearchRequest {
    /// Target index name.
    pub index: String,
    /// Search execution mode (`query_then_fetch` or `dfs_query_then_fetch`).
    pub search_type: SearchType,
    /// Result window offset.
    pub from: usize,
    /// Result window size.
    pub size: usize,
    /// Optional structured `(field, term)` pairs for DFS stats collection.
    pub query_terms: Vec<(String, String)>,
    /// Raw encoded query DSL bytes (zero JSON DOM allocation).
    pub raw_query: Vec<u8>,
    /// Aggregation specifications to compute across shards and merge on coordinator.
    pub aggregations: BTreeMap<String, PartialAggSpec>,
    /// End-to-end request timeout budget in milliseconds.
    pub timeout_ms: u64,
    /// Optional explicit `_routing` key restricting execution to a single shard.
    pub routing: Option<String>,
}

impl DistributedSearchRequest {
    /// Creates a minimal `query_then_fetch` request with default `from = 0`, `size = 10`, and
    /// `timeout_ms = 30_000`.
    #[must_use]
    pub fn new(index: impl Into<String>) -> Self {
        Self {
            index: index.into(),
            search_type: SearchType::QueryThenFetch,
            from: 0,
            size: 10,
            query_terms: Vec::new(),
            raw_query: Vec::new(),
            aggregations: BTreeMap::new(),
            timeout_ms: 30_000,
            routing: None,
        }
    }
}

/// Execution telemetry returned alongside [`DistributedSearchResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScatterGatherStats {
    /// Total target shards planned for the search.
    pub shards_total: usize,
    /// Number of shards that succeeded in the Query Phase.
    pub shards_succeeded: usize,
    /// Number of shards that failed in the Query Phase.
    pub shards_failed: usize,
    /// `true` when the DFS pre-pass actually ran.
    pub dfs_executed: bool,
    /// `true` when `dfs_query_then_fetch` was requested but auto-disabled due to active DLS.
    pub dfs_disabled_by_dls: bool,
    /// Total number of documents requested in the Fetch Phase.
    pub docs_fetched: usize,
    /// Exact `(shard_id, node_id)` target selected by ARS for each shard.
    pub selected_nodes: Vec<(ShardId, NodeId)>,
}

/// Final response produced by [`ScatterGatherCoordinator::execute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributedSearchResponse {
    /// Sum of matching documents across all target shards.
    pub total_hits: u64,
    /// Merged and fetched Top-K winning hits (`from..from+size`).
    pub hits: Vec<DistributedSearchHit>,
    /// Coordinator-reduced aggregation results.
    pub aggregations: BTreeMap<String, PartialAggResult>,
    /// Execution telemetry.
    pub stats: ScatterGatherStats,
}

/// Object-safe shard execution abstraction supporting both local `quorix-search` shards and
/// remote Plane 1 RPC over `Arc<dyn QuorixNetwork>`.
///
/// Every method requires `&SecurityContext` to preserve fail-closed FGAC propagation across the
/// entire distributed execution pipeline.
pub trait ShardSearchExecutor: Send + Sync {
    /// Collects shard-local [`CollectionStatistics`] during the DFS pre-pass.
    fn collect_dfs_stats<'a>(
        &'a self,
        node_id: &'a NodeId,
        index: &'a str,
        shard_id: ShardId,
        query_terms: &'a [(String, String)],
        remaining_timeout_ms: u64,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<CollectionStatistics>>;

    /// Executes the Query Phase on a single shard copy, returning lightweight scored hits and
    /// partial aggregations.
    fn execute_query_phase<'a>(
        &'a self,
        node_id: &'a NodeId,
        request: &'a ShardQueryRequest,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardQueryResponse>>;

    /// Executes the Fetch Phase for the exact winning `doc_ids` on a single shard copy.
    fn execute_fetch_phase<'a>(
        &'a self,
        node_id: &'a NodeId,
        request: &'a ShardFetchRequest,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardFetchResponse>>;
}

/// Deterministic hit comparator matching OpenSearch tie-breaking:
/// `(score desc, shard_id asc, doc_id asc)` with non-finite/NaN scores ordered last.
#[must_use]
pub fn compare_shard_hits(a: &ShardDocHit, b: &ShardDocHit) -> Ordering {
    let score_ord = match (a.score.is_nan(), b.score.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.score.total_cmp(&a.score),
    };
    score_ord
        .then_with(|| a.shard_id.cmp(&b.shard_id))
        .then_with(|| a.doc_id.cmp(&b.doc_id))
}

/// Coordinator orchestrating ARS selection, optional DFS pre-pass, Query Phase scatter-gather,
/// deterministic merge, and Fetch Phase execution.
pub struct ScatterGatherCoordinator {
    ars: Arc<AdaptiveReplicaSelector>,
    clock: Arc<dyn QuorixClock>,
    executor: Arc<dyn ShardSearchExecutor>,
}

impl ScatterGatherCoordinator {
    /// Creates a new [`ScatterGatherCoordinator`].
    #[must_use]
    pub fn new(
        ars: Arc<AdaptiveReplicaSelector>,
        clock: Arc<dyn QuorixClock>,
        executor: Arc<dyn ShardSearchExecutor>,
    ) -> Self {
        Self {
            ars,
            clock,
            executor,
        }
    }

    /// Executes a distributed search request against `state` with fail-closed `security`.
    pub async fn execute(
        &self,
        state: &ClusterState,
        request: &DistributedSearchRequest,
        security: &SecurityContext,
        rng: &mut dyn QuorixRng,
    ) -> QuorixResult<DistributedSearchResponse> {
        let targets = self.select_targets(state, request, rng)?;
        let shards_total = targets.len();
        let deadline_ns = self
            .clock
            .monotonic_nanos()
            .saturating_add(request.timeout_ms.saturating_mul(NANOS_PER_MILLI));

        let mut stats = ScatterGatherStats {
            shards_total,
            shards_succeeded: 0,
            shards_failed: 0,
            dfs_executed: false,
            dfs_disabled_by_dls: false,
            docs_fetched: 0,
            selected_nodes: targets.clone(),
        };

        // Phase 0 (optional): DFS Pre-Pass — automatically disabled whenever DLS is active!
        let global_stats = if request.search_type == SearchType::DfsQueryThenFetch {
            if !security.can_use_dfs_query_then_fetch() {
                stats.dfs_disabled_by_dls = true;
                None
            } else {
                let remaining_ms = self.remaining_timeout_ms(deadline_ns)?;
                let collected = self
                    .run_dfs_phase(&targets, request, remaining_ms, security)
                    .await?;
                stats.dfs_executed = true;
                Some(collected)
            }
        } else {
            None
        };

        // Phase 1: Query Phase scatter-gather across ARS-selected shard copies.
        let query_timeout_ms = self.remaining_timeout_ms(deadline_ns)?;
        let from_plus_size = request.from.saturating_add(request.size);
        let query_responses = self
            .run_query_phase(
                &targets,
                request,
                from_plus_size,
                global_stats,
                query_timeout_ms,
                security,
            )
            .await?;

        stats.shards_succeeded = query_responses.len();
        stats.shards_failed = shards_total.saturating_sub(query_responses.len());

        // Coordinator Merge: deterministic Top-K hits + partial aggregation reduce.
        let mut total_hits = 0u64;
        let mut all_hits: Vec<ShardDocHit> = Vec::new();
        let mut agg_slices: Vec<BTreeMap<String, PartialAggResult>> =
            Vec::with_capacity(query_responses.len());

        for resp in query_responses {
            total_hits = total_hits.saturating_add(resp.total_hits);
            all_hits.extend(resp.hits);
            agg_slices.push(resp.aggregations);
        }

        all_hits.sort_by(compare_shard_hits);
        let start = request.from.min(all_hits.len());
        let end = request
            .from
            .saturating_add(request.size)
            .min(all_hits.len());
        let winners: Vec<ShardDocHit> = all_hits[start..end].to_vec();
        let aggregations = merge_partial_aggs(&request.aggregations, &agg_slices)?;

        // Phase 2: Fetch Phase — fetch ONLY winning `(shard_id, doc_id)` pairs!
        let mut hits = Vec::with_capacity(winners.len());
        if !winners.is_empty() {
            let fetch_timeout_ms = self.remaining_timeout_ms(deadline_ns)?;
            let fetched_map = self
                .run_fetch_phase(
                    &targets,
                    &request.index,
                    &winners,
                    fetch_timeout_ms,
                    security,
                )
                .await?;
            stats.docs_fetched = winners.len();

            for hit in winners {
                let doc = fetched_map
                    .get(&(hit.shard_id, hit.doc_id))
                    .ok_or_else(|| QuorixError::Internal {
                        reason: format!(
                            "fetch phase missed winning doc ({}, {})",
                            hit.shard_id.as_u32(),
                            hit.doc_id
                        ),
                        caused_by: None,
                    })?;
                hits.push(DistributedSearchHit {
                    shard_id: hit.shard_id,
                    doc_id: hit.doc_id,
                    id: doc.id.clone(),
                    score: hit.score,
                    source: doc.source.clone(),
                });
            }
        }

        Ok(DistributedSearchResponse {
            total_hits,
            hits,
            aggregations,
            stats,
        })
    }

    fn select_targets(
        &self,
        state: &ClusterState,
        request: &DistributedSearchRequest,
        rng: &mut dyn QuorixRng,
    ) -> QuorixResult<Vec<(ShardId, NodeId)>> {
        let mut targets = Vec::new();
        if let Some(routing_key) = request.routing.as_deref() {
            let meta =
                state
                    .index_by_name(&request.index)
                    .ok_or_else(|| QuorixError::IndexNotFound {
                        index: request.index.clone(),
                        index_uuid: None,
                    })?;
            let shard_id = compute_index_doc_shard_id(meta, routing_key, Some(routing_key))?;
            let candidates =
                CoordinatorRouter::resolve_started_copies(state, &request.index, shard_id)?;
            let chosen = self.ars.select_replica(&candidates, rng).ok_or_else(|| {
                QuorixError::UnavailableShards {
                    index: request.index.clone(),
                    index_uuid: None,
                    shard: Some(shard_id),
                    reason: "no selectable shard copy available".to_owned(),
                }
            })?;
            targets.push((shard_id, chosen));
        } else {
            let shards = CoordinatorRouter::resolve_index_shards(state, &request.index)?;
            for (shard_id, candidates) in shards {
                let chosen = self.ars.select_replica(&candidates, rng).ok_or_else(|| {
                    QuorixError::UnavailableShards {
                        index: request.index.clone(),
                        index_uuid: None,
                        shard: Some(shard_id),
                        reason: "no selectable shard copy available".to_owned(),
                    }
                })?;
                targets.push((shard_id, chosen));
            }
        }
        Ok(targets)
    }

    fn remaining_timeout_ms(&self, deadline_ns: u64) -> QuorixResult<u64> {
        let now = self.clock.monotonic_nanos();
        if now >= deadline_ns {
            return Err(QuorixError::Timeout {
                reason: "scatter_gather_search deadline exceeded".to_owned(),
            });
        }
        Ok((deadline_ns - now).div_ceil(NANOS_PER_MILLI))
    }

    async fn run_dfs_phase(
        &self,
        targets: &[(ShardId, NodeId)],
        request: &DistributedSearchRequest,
        remaining_timeout_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<CollectionStatistics> {
        let mut join_set = JoinSet::new();
        for (shard_id, node_id) in targets.iter().cloned() {
            let executor = Arc::clone(&self.executor);
            let ars = Arc::clone(&self.ars);
            let index = request.index.clone();
            let query_terms = request.query_terms.clone();
            let sec = security.clone();
            join_set.spawn(async move {
                let guard = ars.begin_request(&node_id);
                let result = executor
                    .collect_dfs_stats(
                        &node_id,
                        &index,
                        shard_id,
                        &query_terms,
                        remaining_timeout_ms,
                        &sec,
                    )
                    .await;
                guard.finish_with_clock(0.0);
                result
            });
        }

        let mut global = CollectionStatistics::new();
        while let Some(joined) = join_set.join_next().await {
            let shard_stats = joined.map_err(|e| QuorixError::Internal {
                reason: format!("DFS task panicked or cancelled: {e}"),
                caused_by: None,
            })??;
            global.merge(&shard_stats);
        }
        Ok(global)
    }

    async fn run_query_phase(
        &self,
        targets: &[(ShardId, NodeId)],
        request: &DistributedSearchRequest,
        from_plus_size: usize,
        global_stats: Option<CollectionStatistics>,
        remaining_timeout_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<Vec<ShardQueryResponse>> {
        let mut join_set = JoinSet::new();
        for (shard_id, node_id) in targets.iter().cloned() {
            let executor = Arc::clone(&self.executor);
            let ars = Arc::clone(&self.ars);
            let sec = security.clone();
            let shard_req = ShardQueryRequest {
                index: request.index.clone(),
                shard_id,
                query_terms: request.query_terms.clone(),
                raw_query: request.raw_query.clone(),
                from_plus_size,
                aggregations: request.aggregations.clone(),
                global_stats: global_stats.clone(),
                remaining_timeout_ms,
            };
            join_set.spawn(async move {
                let guard = ars.begin_request(&node_id);
                let result = executor
                    .execute_query_phase(&node_id, &shard_req, &sec)
                    .await;
                match &result {
                    Ok(resp) => guard.finish_with_clock(resp.queue_depth),
                    Err(_) => drop(guard),
                }
                result
            });
        }

        let mut responses = Vec::with_capacity(targets.len());
        while let Some(joined) = join_set.join_next().await {
            let shard_resp = joined.map_err(|e| QuorixError::Internal {
                reason: format!("query phase task panicked or cancelled: {e}"),
                caused_by: None,
            })??;
            responses.push(shard_resp);
        }
        Ok(responses)
    }

    async fn run_fetch_phase(
        &self,
        targets: &[(ShardId, NodeId)],
        index: &str,
        winners: &[ShardDocHit],
        remaining_timeout_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<BTreeMap<(ShardId, u32), FetchedDoc>> {
        let node_by_shard: BTreeMap<ShardId, NodeId> = targets.iter().cloned().collect();
        let mut doc_ids_by_shard: BTreeMap<ShardId, Vec<u32>> = BTreeMap::new();
        for hit in winners {
            doc_ids_by_shard
                .entry(hit.shard_id)
                .or_default()
                .push(hit.doc_id);
        }

        let mut join_set = JoinSet::new();
        for (shard_id, doc_ids) in doc_ids_by_shard {
            let node_id = node_by_shard.get(&shard_id).cloned().ok_or_else(|| {
                QuorixError::UnavailableShards {
                    index: index.to_owned(),
                    index_uuid: None,
                    shard: Some(shard_id),
                    reason: "missing selected node for winning shard hit".to_owned(),
                }
            })?;
            let executor = Arc::clone(&self.executor);
            let ars = Arc::clone(&self.ars);
            let sec = security.clone();
            let fetch_req = ShardFetchRequest {
                index: index.to_owned(),
                shard_id,
                doc_ids,
                remaining_timeout_ms,
            };
            join_set.spawn(async move {
                let guard = ars.begin_request(&node_id);
                let result = executor
                    .execute_fetch_phase(&node_id, &fetch_req, &sec)
                    .await;
                match &result {
                    Ok(resp) => guard.finish_with_clock(resp.queue_depth),
                    Err(_) => drop(guard),
                }
                result
            });
        }

        let mut fetched_map: BTreeMap<(ShardId, u32), FetchedDoc> = BTreeMap::new();
        while let Some(joined) = join_set.join_next().await {
            let resp = joined.map_err(|e| QuorixError::Internal {
                reason: format!("fetch phase task panicked or cancelled: {e}"),
                caused_by: None,
            })??;
            for doc in resp.docs {
                fetched_map.insert((doc.shard_id, doc.doc_id), doc);
            }
        }
        Ok(fetched_map)
    }
}
