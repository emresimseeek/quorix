//! OpenSearch 3.10.1 native Hybrid Fusion score normalization and combination engine.
//!
//! Matches `opensearch-project/neural-search` tag `3.10.1.0` bit for bit in `f32` arithmetic:
//! - Normalization: `min_max` (with `MIN_SCORE = 0.001` floor and per-sub-query `lower_bounds` /
//!   `upper_bounds` in `apply`/`clip`/`ignore` modes), `l2` (`f32` sum of squares), `z_score`
//!   (Apache Commons `DescriptiveStatistics` sample std dev, `score == mean -> max`,
//!   `std_dev == 0 -> min`, `z <= 0 -> 0.001`), and `rrf` (HALF_UP quantized to 10 decimal places).
//! - Combination: `arithmetic_mean`, `geometric_mean`, `harmonic_mean`, and `rrf` sum.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use quorix_common::{QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};

/// Default OpenSearch 3.10.1 RRF rank constant (`k = 60`).
pub const DEFAULT_RRF_RANK_CONSTANT: u32 = 60;

/// Minimum allowed RRF rank constant (`RRFScoreNormalizer.MIN_RANK_CONSTANT`).
pub const MIN_RRF_RANK_CONSTANT: u32 = 1;

/// Maximum allowed RRF rank constant (`RRFScoreNormalizer.MAX_RANK_CONSTANT`).
pub const MAX_RRF_RANK_CONSTANT: u32 = 10_000;

/// Minimum normalized score floor used by `min_max` and `z_score` (`0.001f`).
pub const HYBRID_MIN_SCORE_F32: f32 = 0.001;

/// Minimum normalized score floor widened to `f64` for callers expecting `f64`.
pub const HYBRID_MIN_POSITIVE_SCORE: f64 = 0.001;

/// Minimum allowed value for `lower_bounds[].min_score` and `upper_bounds[].max_score`.
pub const MIN_BOUND_SCORE: f32 = -10_000.0;

/// Maximum allowed value for `lower_bounds[].max_score` and `upper_bounds[].max_score`.
pub const MAX_BOUND_SCORE: f32 = 10_000.0;

/// Tolerance for checking that combination weights sum to `1.0`
/// (`ScoreCombinationUtil.DELTA_FOR_WEIGHTS_ASSERTION`).
pub const WEIGHTS_SUM_DELTA: f32 = 0.01;

/// Default lower-bound score (`LowerBound.DEFAULT_LOWER_BOUND_SCORE`).
pub const DEFAULT_LOWER_BOUND_SCORE: f32 = 0.0;

/// Default upper-bound score (`UpperBound.DEFAULT_UPPER_BOUND_SCORE`).
pub const DEFAULT_UPPER_BOUND_SCORE: f32 = 1.0;

const MAX_NORMALIZED_SCORE: f32 = 1.0;
const SINGLE_RESULT_SCORE: f32 = 1.0;
const RRF_SCALE_U128: u128 = 10_000_000_000;
const RRF_SCALE_F64: f64 = 1.0e10;

const fn default_rrf_rank_constant() -> u32 {
    DEFAULT_RRF_RANK_CONSTANT
}

/// Boundary mode for `min_max` `lower_bounds` / `upper_bounds` (`BoundMode.java`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundMode {
    /// Use the bound score as effective min/max when it narrows the normalization range appropriately.
    #[default]
    Apply,
    /// Clip scores outside the bound to `0.001` (lower) or `1.0` (upper).
    Clip,
    /// Ignore the bound score and use the observed min/max.
    Ignore,
}

impl BoundMode {
    /// Parses a `BoundMode` case-insensitively, matching `BoundMode.fromString`.
    /// Empty or whitespace-only strings return [`BoundMode::Apply`].
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::Apply);
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "apply" => Ok(Self::Apply),
            "clip" => Ok(Self::Clip),
            "ignore" => Ok(Self::Ignore),
            _ => Err(QuorixError::IllegalArgument {
                reason: format!("invalid mode: {raw}, valid values are: apply, clip, ignore"),
            }),
        }
    }
}

/// One per-sub-query lower or upper bound for `min_max` normalization (`ScoreBound.java`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScoreBound {
    /// Mode controlling how `score` interacts with observed min/max.
    #[serde(default)]
    pub mode: BoundMode,
    /// Configured bound threshold (`min_score` for lower bounds, `max_score` for upper bounds).
    pub score: f32,
}

impl ScoreBound {
    /// Validates that `score` is finite and within `[MIN_BOUND_SCORE, MAX_BOUND_SCORE]`.
    pub fn validate_score(score: f32, param_name: &str) -> QuorixResult<()> {
        if !score.is_finite() || !(MIN_BOUND_SCORE..=MAX_BOUND_SCORE).contains(&score) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "{param_name} must be a valid finite number between {MIN_BOUND_SCORE:.6} and {MAX_BOUND_SCORE:.6}"
                ),
            });
        }
        Ok(())
    }
}

fn lower_effective_score(bound: Option<ScoreBound>, score: f32, min_s: f32, max_s: f32) -> f32 {
    let Some(b) = bound else {
        return min_s;
    };
    match b.mode {
        BoundMode::Apply => {
            if max_s > b.score && score > b.score {
                b.score
            } else {
                min_s
            }
        }
        BoundMode::Clip => {
            if max_s < b.score {
                min_s
            } else {
                b.score
            }
        }
        BoundMode::Ignore => min_s,
    }
}

fn lower_should_clip(bound: Option<ScoreBound>, score: f32, eff_min: f32) -> bool {
    matches!(bound, Some(b) if b.mode == BoundMode::Clip && score < eff_min)
}

fn upper_effective_score(bound: Option<ScoreBound>, score: f32, min_s: f32, max_s: f32) -> f32 {
    let Some(b) = bound else {
        return max_s;
    };
    match b.mode {
        BoundMode::Apply => {
            if min_s < b.score && score < b.score {
                b.score
            } else {
                max_s
            }
        }
        BoundMode::Clip => {
            if min_s > b.score {
                max_s
            } else {
                b.score
            }
        }
        BoundMode::Ignore => max_s,
    }
}

fn upper_should_clip(bound: Option<ScoreBound>, score: f32, eff_max: f32) -> bool {
    matches!(bound, Some(b) if b.mode == BoundMode::Clip && score > eff_max)
}

/// Normalizes one `f32` score using OpenSearch 3.10.1 `MinMaxScoreNormalizer.normalizeSingleScore`.
#[must_use]
pub fn normalize_min_max_score(
    score: f32,
    min_score: f32,
    max_score: f32,
    lower_bound: Option<ScoreBound>,
    upper_bound: Option<ScoreBound>,
) -> f32 {
    if max_score.total_cmp(&min_score) == Ordering::Equal
        && max_score.total_cmp(&score) == Ordering::Equal
    {
        return SINGLE_RESULT_SCORE;
    }

    let eff_min = lower_effective_score(lower_bound, score, min_score, max_score);
    let eff_max = upper_effective_score(upper_bound, score, min_score, max_score);

    if lower_should_clip(lower_bound, score, eff_min) {
        return HYBRID_MIN_SCORE_F32;
    }
    if upper_should_clip(upper_bound, score, eff_max) {
        return MAX_NORMALIZED_SCORE;
    }

    if eff_max.total_cmp(&eff_min) == Ordering::Equal {
        return SINGLE_RESULT_SCORE;
    }
    let normalized = (score - eff_min) / (eff_max - eff_min);
    if normalized == 0.0_f32 {
        HYBRID_MIN_SCORE_F32
    } else {
        normalized
    }
}

/// Quantized OpenSearch 3.10.1 RRF rank score for a 0-based `rank` (`RRFScoreNormalizer.scoreForRank`).
#[must_use]
pub fn rrf_score_for_rank(rank: usize, rank_constant: u32) -> f32 {
    let denom = u128::from(rank_constant) + (rank as u128) + 1;
    let numer = (2 * RRF_SCALE_U128 + denom) / (2 * denom);
    (numer as f64 / RRF_SCALE_F64) as f32
}

/// Validates an RRF `rank_constant` matches `[MIN_RRF_RANK_CONSTANT, MAX_RRF_RANK_CONSTANT]`.
pub fn validate_rank_constant(rank_constant: i64) -> QuorixResult<u32> {
    if !(i64::from(MIN_RRF_RANK_CONSTANT)..=i64::from(MAX_RRF_RANK_CONSTANT))
        .contains(&rank_constant)
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "rank constant must be in the interval between {MIN_RRF_RANK_CONSTANT} and {MAX_RRF_RANK_CONSTANT}, submitted rank constant: {rank_constant}"
            ),
        });
    }
    Ok(rank_constant as u32)
}

/// Formats `f32` values like Java `Arrays.toString(Float[])` (e.g. `[1.5, -0.5]`, `[]`).
#[must_use]
pub fn format_java_floats(vals: &[f32]) -> String {
    let mut out = String::from("[");
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{v:?}");
    }
    out.push(']');
    out
}

/// Validates combination weights matching `ScoreCombinationUtil.validateWeights`:
/// - every weight in `[0.0, 1.0]`
/// - sum of weights (in `f32`) within `0.01` of `1.0`.
pub fn validate_weights(weights: &[f32]) -> QuorixResult<()> {
    let out_of_range = weights
        .iter()
        .any(|&w| !w.is_finite() || !(0.0_f32..=1.0_f32).contains(&w));
    if out_of_range {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "all weights must be in range [0.0 ... 1.0], submitted weights: {}",
                format_java_floats(weights)
            ),
        });
    }
    let sum: f32 = weights.iter().copied().fold(0.0_f32, |acc, w| acc + w);
    if !sum.is_finite()
        || (f64::from(1.0_f32) - f64::from(sum)).abs() > f64::from(WEIGHTS_SUM_DELTA)
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "sum of weights for combination must be equal to 1.0, submitted weights: {}",
                format_java_floats(weights)
            ),
        });
    }
    Ok(())
}

/// Score normalization technique applied independently to each sub-query's hit list
/// (OpenSearch 3.10.1 `normalization-processor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationTechnique {
    /// Min-max scaling with `MIN_SCORE = 0.001` floor and optional per-sub-query bounds.
    #[default]
    MinMax,
    /// L2 vector normalization in `f32`: `s / sqrt(sum_f32(s_i^2))`.
    L2,
    /// Z-score standardization matching Apache Commons `DescriptiveStatistics`:
    /// `score == mean -> max`, `std_dev == 0 -> min`, `z <= 0 -> 0.001`.
    ZScore,
    /// Reciprocal Rank Fusion normalization (`1 / (rank_constant + rank + 1)` rounded HALF_UP
    /// to 10 decimal places).
    Rrf,
}

/// Score combination technique merging normalized sub-query scores per document
/// (OpenSearch 3.10.1 `normalization-processor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "technique", rename_all = "snake_case")]
pub enum CombinationTechnique {
    /// Weighted arithmetic mean across non-negative scores (missing sub-queries default to `0.0`).
    ArithmeticMean {
        /// Optional per-sub-query weights (defaults to equal weights `1.0`).
        #[serde(default)]
        weights: Option<Vec<f64>>,
    },
    /// Weighted geometric mean across strictly positive scores:
    /// `exp(float(sum(w_q * ln(s_q))) / float(sum_pos(w_q)))`.
    GeometricMean {
        /// Optional per-sub-query weights (defaults to equal weights `1.0`).
        #[serde(default)]
        weights: Option<Vec<f64>>,
    },
    /// Weighted harmonic mean across strictly positive scores:
    /// `sum_pos(w_q) / sum(w_q / s_q)`.
    HarmonicMean {
        /// Optional per-sub-query weights (defaults to equal weights `1.0`).
        #[serde(default)]
        weights: Option<Vec<f64>>,
    },
}

impl Default for CombinationTechnique {
    fn default() -> Self {
        Self::ArithmeticMean { weights: None }
    }
}

impl CombinationTechnique {
    /// Returns the optional per-sub-query weight slice.
    #[must_use]
    pub fn weights(&self) -> Option<&[f64]> {
        match self {
            Self::ArithmeticMean { weights }
            | Self::GeometricMean { weights }
            | Self::HarmonicMean { weights } => weights.as_deref(),
        }
    }
}

/// Parameters for OpenSearch 3.10.1 Reciprocal Rank Fusion (`score-ranker-processor` / `rrf`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RrfParams {
    /// Rank smoothing constant `k` (`1..=10000`, default: `60`).
    #[serde(default = "default_rrf_rank_constant")]
    pub rank_constant: u32,
    /// Optional top-N window per sub-query considered during fusion.
    /// When `None`, every hit returned by each sub-query participates.
    #[serde(default)]
    pub window_size: Option<usize>,
    /// Optional per-sub-query weights (defaults to `1.0` for every sub-query).
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
}

impl Default for RrfParams {
    fn default() -> Self {
        Self {
            rank_constant: DEFAULT_RRF_RANK_CONSTANT,
            window_size: None,
            weights: None,
        }
    }
}

/// Unified hybrid fusion configuration shared by `SearchRequest` and `_search/pipeline`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum HybridFusionConfig {
    /// Two-stage score normalization followed by weighted combination.
    NormalizationAndCombination {
        /// Per-sub-query normalization method.
        #[serde(default)]
        normalization: NormalizationTechnique,
        /// Cross-sub-query score combination method.
        #[serde(default)]
        combination: CombinationTechnique,
        /// Optional per-sub-query lower bounds for `min_max`.
        #[serde(default)]
        lower_bounds: Option<Vec<ScoreBound>>,
        /// Optional per-sub-query upper bounds for `min_max`.
        #[serde(default)]
        upper_bounds: Option<Vec<ScoreBound>>,
        /// Optional `rank_constant` when `normalization == NormalizationTechnique::Rrf`.
        #[serde(default)]
        rrf_rank_constant: Option<u32>,
    },
    /// Rank-based Reciprocal Rank Fusion (`score-ranker-processor`).
    Rrf(RrfParams),
}

impl Default for HybridFusionConfig {
    fn default() -> Self {
        Self::NormalizationAndCombination {
            normalization: NormalizationTechnique::MinMax,
            combination: CombinationTechnique::ArithmeticMean { weights: None },
            lower_bounds: None,
            upper_bounds: None,
            rrf_rank_constant: None,
        }
    }
}

/// Document identity and raw/fused score passed into [`fuse_subquery_hits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridDocHit {
    /// Index of the segment holding `doc_id`.
    pub segment_index: usize,
    /// Segment-local document ordinal.
    pub doc_id: u32,
    /// Sub-query raw score (input) or fused hybrid score (output).
    pub score: f64,
}

fn normalize_min_max_slice(
    scores: &[f32],
    lower_bound: Option<ScoreBound>,
    upper_bound: Option<ScoreBound>,
) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mut min_s = f32::MAX;
    let mut max_s = f32::NEG_INFINITY;
    for &s in scores {
        if s < min_s {
            min_s = s;
        }
        if s > max_s {
            max_s = s;
        }
    }
    scores
        .iter()
        .map(|&s| normalize_min_max_score(s, min_s, max_s, lower_bound, upper_bound))
        .collect()
}

fn normalize_l2_slice(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    // Deliberately accumulate sum-of-squares in `f32`, matching `L2ScoreNormalizer.NormAccumulator`.
    let mut sum_sq = 0.0_f32;
    for &s in scores {
        sum_sq += s * s;
    }
    let norm = f64::from(sum_sq).sqrt() as f32;
    if norm == 0.0_f32 {
        return vec![0.0_f32; scores.len()];
    }
    scores.iter().map(|&s| s / norm).collect()
}

fn normalize_z_score_slice(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let n = scores.len() as f64;
    let mut min_f = f64::INFINITY;
    let mut max_f = f64::NEG_INFINITY;
    let mut sum = 0.0_f64;
    for &s in scores {
        let d = f64::from(s);
        sum += d;
        if d < min_f {
            min_f = d;
        }
        if d > max_f {
            max_f = d;
        }
    }
    // Apache Commons Math two-pass Mean & sample Variance (n - 1 denominator).
    let xbar = sum / n;
    let correction: f64 = scores.iter().map(|&s| f64::from(s) - xbar).sum();
    let mean_f64 = xbar + correction / n;
    let std_dev = if scores.len() == 1 {
        0.0_f32
    } else {
        let accum: f64 = scores
            .iter()
            .map(|&s| {
                let d = f64::from(s) - mean_f64;
                d * d
            })
            .sum();
        let accum2: f64 = scores.iter().map(|&s| f64::from(s) - mean_f64).sum();
        let var = (accum - (accum2 * accum2 / n)) / (n - 1.0);
        var.max(0.0).sqrt() as f32
    };
    let mean = mean_f64 as f32;
    let max_s = max_f as f32;
    let min_s = min_f as f32;

    scores
        .iter()
        .map(|&s| {
            if mean.total_cmp(&s) == Ordering::Equal {
                max_s
            } else if std_dev.total_cmp(&0.0_f32) == Ordering::Equal {
                min_s
            } else {
                let z = (s - mean) / std_dev;
                if z <= 0.0_f32 {
                    HYBRID_MIN_SCORE_F32
                } else {
                    z
                }
            }
        })
        .collect()
}

/// Normalizes a slice of raw sub-query scores according to `technique` using OpenSearch 3.10.1
/// `f32` arithmetic.
#[must_use]
pub fn normalize_scores(scores: &[f64], technique: NormalizationTechnique) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let raw_f32: Vec<f32> = scores.iter().map(|&s| s as f32).collect();
    let out_f32 = match technique {
        NormalizationTechnique::MinMax => normalize_min_max_slice(&raw_f32, None, None),
        NormalizationTechnique::L2 => normalize_l2_slice(&raw_f32),
        NormalizationTechnique::ZScore => normalize_z_score_slice(&raw_f32),
        NormalizationTechnique::Rrf => {
            let mut order: Vec<usize> = (0..raw_f32.len()).collect();
            order.sort_by(|&a, &b| raw_f32[b].total_cmp(&raw_f32[a]));
            let mut ranked = vec![0.0_f32; raw_f32.len()];
            for (rank, idx) in order.into_iter().enumerate() {
                ranked[idx] = rrf_score_for_rank(rank, DEFAULT_RRF_RANK_CONSTANT);
            }
            ranked
        }
    };
    out_f32.into_iter().map(f64::from).collect()
}

/// Validates and resolves per-sub-query weights as `f32`.
fn resolve_weights_f32(num_queries: usize, raw_weights: Option<&[f64]>) -> QuorixResult<Vec<f32>> {
    let Some(raw) = raw_weights else {
        return Ok(vec![1.0_f32; num_queries]);
    };
    if raw.is_empty() {
        // An empty list matches `ScoreCombinationUtil.getWeights` returning `List.of()` (defaults to 1.0)
        // when bypassed in Rust API calls; pipeline parsing rejects `weights: []` upfront.
        return Ok(vec![1.0_f32; num_queries]);
    }
    let weights: Vec<f32> = raw.iter().map(|&v| v as f32).collect();
    validate_weights(&weights)?;
    if weights.len() != num_queries {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "number of weights [{}] must match number of sub-queries [{num_queries}] in hybrid query",
                weights.len()
            ),
        });
    }
    Ok(weights)
}

/// Combines per-sub-query normalized scores for a single document using OpenSearch 3.10.1 `f32`
/// arithmetic. Missing sub-queries (`None`) are treated as `0.0_f32`, matching `ScoreCombiner`.
#[must_use]
pub fn combine_scores(
    per_query_scores: &[Option<f64>],
    weights: &[f64],
    technique: &CombinationTechnique,
) -> f64 {
    let weights_f32: Vec<f32> = weights.iter().map(|&w| w as f32).collect();
    f64::from(combine_scores_f32(
        per_query_scores,
        &weights_f32,
        technique,
    ))
}

fn combine_scores_f32(
    per_query_scores: &[Option<f64>],
    weights: &[f32],
    technique: &CombinationTechnique,
) -> f32 {
    match technique {
        CombinationTechnique::ArithmeticMean { .. } => {
            let mut combined = 0.0_f32;
            let mut sum_of_weights = 0.0_f32;
            for (maybe_s, &w) in per_query_scores.iter().zip(weights.iter()) {
                let s = maybe_s.map_or(0.0_f32, |val| val as f32);
                if s >= 0.0_f32 {
                    combined += s * w;
                    sum_of_weights += w;
                }
            }
            if sum_of_weights == 0.0_f32 {
                0.0_f32
            } else {
                combined / sum_of_weights
            }
        }
        CombinationTechnique::GeometricMean { .. } => {
            let mut weighted_ln_sum = 0.0_f32;
            let mut sum_of_weights = 0.0_f32;
            for (maybe_s, &w) in per_query_scores.iter().zip(weights.iter()) {
                let s = maybe_s.map_or(0.0_f32, |val| val as f32);
                if s <= 0.0_f32 {
                    continue;
                }
                sum_of_weights += w;
                // Java compound assignment `float += double` widens, adds in f64, then narrows to f32.
                weighted_ln_sum =
                    (f64::from(weighted_ln_sum) + f64::from(w) * f64::from(s).ln()) as f32;
            }
            if sum_of_weights == 0.0_f32 {
                0.0_f32
            } else {
                f64::from(weighted_ln_sum / sum_of_weights).exp() as f32
            }
        }
        CombinationTechnique::HarmonicMean { .. } => {
            let mut sum_of_weights = 0.0_f32;
            let mut sum_of_harmonics = 0.0_f32;
            for (maybe_s, &w) in per_query_scores.iter().zip(weights.iter()) {
                let s = maybe_s.map_or(0.0_f32, |val| val as f32);
                if s <= 0.0_f32 {
                    continue;
                }
                sum_of_weights += w;
                sum_of_harmonics += w / s;
            }
            if sum_of_harmonics > 0.0_f32 {
                sum_of_weights / sum_of_harmonics
            } else {
                0.0_f32
            }
        }
    }
}

fn validate_bounds_count(bounds: Option<&[ScoreBound]>, num_queries: usize) -> QuorixResult<()> {
    if let Some(b) = bounds
        && b.len() != num_queries
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "expected bounds array to contain {num_queries} elements matching the number of sub-queries, but found a mismatch"
            ),
        });
    }
    Ok(())
}

/// Fuses per-sub-query hit lists using `config` and returns unique documents sorted by fused
/// score descending, with deterministic tie-breaking by `(segment_index, doc_id)`.
pub fn fuse_subquery_hits(
    subquery_hits: &[Vec<HybridDocHit>],
    config: &HybridFusionConfig,
    boost: f32,
) -> QuorixResult<Vec<HybridDocHit>> {
    let num_queries = subquery_hits.len();
    if num_queries == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "[hybrid] fusion requires at least 1 sub-query".to_owned(),
        });
    }
    if !boost.is_finite() || boost < 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("[hybrid] query [boost] must be finite and >= 0.0, got [{boost}]"),
        });
    }

    let mut fused: Vec<HybridDocHit> = match config {
        HybridFusionConfig::Rrf(params) => {
            let k = validate_rank_constant(i64::from(params.rank_constant))?;
            let weights = resolve_weights_f32(num_queries, params.weights.as_deref())?;
            let mut accum: BTreeMap<(usize, u32), (f32, f32)> = BTreeMap::new();

            for (q_idx, hits) in subquery_hits.iter().enumerate() {
                let w = weights[q_idx];
                let limit = params.window_size.unwrap_or(hits.len()).min(hits.len());
                let mut seen: BTreeSet<(usize, u32)> = BTreeSet::new();
                let mut rank = 0_usize;
                for hit in hits.iter().take(limit) {
                    let key = (hit.segment_index, hit.doc_id);
                    if !seen.insert(key) {
                        continue;
                    }
                    let norm_score = rrf_score_for_rank(rank, k);
                    rank += 1;
                    let entry = accum.entry(key).or_insert((0.0_f32, 0.0_f32));
                    entry.0 += norm_score * w;
                    entry.1 += w;
                }
            }

            accum
                .into_iter()
                .map(|((segment_index, doc_id), (sum_scores, sum_w))| {
                    let combined = if sum_w == 0.0_f32 {
                        0.0_f32
                    } else {
                        sum_scores
                    };
                    HybridDocHit {
                        segment_index,
                        doc_id,
                        score: f64::from(combined * boost),
                    }
                })
                .collect()
        }
        HybridFusionConfig::NormalizationAndCombination {
            normalization,
            combination,
            lower_bounds,
            upper_bounds,
            rrf_rank_constant,
        } => {
            let has_any_hits = subquery_hits.iter().any(|h| !h.is_empty());
            if *normalization == NormalizationTechnique::MinMax && has_any_hits {
                validate_bounds_count(lower_bounds.as_deref(), num_queries)?;
                validate_bounds_count(upper_bounds.as_deref(), num_queries)?;
            }
            if let Some(k) = rrf_rank_constant {
                validate_rank_constant(i64::from(*k))?;
            }
            if *normalization == NormalizationTechnique::ZScore
                && !matches!(combination, CombinationTechnique::ArithmeticMean { .. })
            {
                let comb_name = match combination {
                    CombinationTechnique::ArithmeticMean { .. } => "arithmetic_mean",
                    CombinationTechnique::GeometricMean { .. } => "geometric_mean",
                    CombinationTechnique::HarmonicMean { .. } => "harmonic_mean",
                };
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "provided combination technique {comb_name} is not supported for normalization technique z_score. Supported techniques are: arithmetic_mean"
                    ),
                });
            }
            let weights = resolve_weights_f32(num_queries, combination.weights())?;
            let rrf_k = rrf_rank_constant.unwrap_or(DEFAULT_RRF_RANK_CONSTANT);
            let mut doc_scores: BTreeMap<(usize, u32), Vec<Option<f64>>> = BTreeMap::new();

            for (q_idx, hits) in subquery_hits.iter().enumerate() {
                if hits.is_empty() {
                    continue;
                }
                let raw_f32: Vec<f32> = hits.iter().map(|h| h.score as f32).collect();
                let normalized: Vec<f32> = match normalization {
                    NormalizationTechnique::MinMax => {
                        let lb = lower_bounds.as_deref().and_then(|b| b.get(q_idx).copied());
                        let ub = upper_bounds.as_deref().and_then(|b| b.get(q_idx).copied());
                        normalize_min_max_slice(&raw_f32, lb, ub)
                    }
                    NormalizationTechnique::L2 => normalize_l2_slice(&raw_f32),
                    NormalizationTechnique::ZScore => normalize_z_score_slice(&raw_f32),
                    NormalizationTechnique::Rrf => {
                        let mut order: Vec<usize> = (0..raw_f32.len()).collect();
                        order.sort_by(|&a, &b| raw_f32[b].total_cmp(&raw_f32[a]));
                        let mut ranked = vec![0.0_f32; raw_f32.len()];
                        for (rank, idx) in order.into_iter().enumerate() {
                            ranked[idx] = rrf_score_for_rank(rank, rrf_k);
                        }
                        ranked
                    }
                };
                for (hit, norm_score) in hits.iter().zip(normalized) {
                    let norm_f64 = f64::from(norm_score);
                    let entry = doc_scores
                        .entry((hit.segment_index, hit.doc_id))
                        .or_insert_with(|| vec![None; num_queries]);
                    // Keep the highest score if a duplicate appears inside one sub-query.
                    entry[q_idx] = Some(entry[q_idx].map_or(norm_f64, |prev| prev.max(norm_f64)));
                }
            }

            doc_scores
                .into_iter()
                .map(|((segment_index, doc_id), per_q)| HybridDocHit {
                    segment_index,
                    doc_id,
                    score: f64::from(combine_scores_f32(&per_q, &weights, combination) * boost),
                })
                .collect()
        }
    };

    fused.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.segment_index.cmp(&b.segment_index))
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    Ok(fused)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(doc_id: u32, score: f64) -> HybridDocHit {
        HybridDocHit {
            segment_index: 0,
            doc_id,
            score,
        }
    }

    fn assert_approx(actual: f64, expected: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff < 1e-6,
            "expected {expected:.8}, got {actual:.8} (diff={diff:.8})"
        );
    }

    #[test]
    fn normalize_min_max_exact_and_edge_cases() {
        // MinMaxScoreNormalizer.calculateNormalizedScore replaces 0.0f with MIN_SCORE (0.001f).
        let n = normalize_scores(&[2.0, 5.0, 10.0], NormalizationTechnique::MinMax);
        assert_approx(n[0], 0.001);
        assert_approx(n[1], 0.375);
        assert_approx(n[2], 1.0);

        // Single hit -> 1.0
        assert_eq!(
            normalize_scores(&[4.2], NormalizationTechnique::MinMax),
            vec![1.0]
        );
        // All equal (including 0.0) -> SINGLE_RESULT_SCORE (1.0) in MinMaxScoreNormalizer
        assert_eq!(
            normalize_scores(&[3.0, 3.0, 3.0], NormalizationTechnique::MinMax),
            vec![1.0, 1.0, 1.0]
        );
        assert_eq!(
            normalize_scores(&[0.0, 0.0], NormalizationTechnique::MinMax),
            vec![1.0, 1.0]
        );
    }

    #[test]
    fn normalize_min_max_bounds_modes() {
        let scores = [0.2_f32, 0.5, 0.8];
        // lower apply: eff_min = 0.1 for all -> (0.2-0.1)/(0.8-0.1) = 1/7
        let lb_apply = normalize_min_max_slice(
            &scores,
            Some(ScoreBound {
                mode: BoundMode::Apply,
                score: 0.1,
            }),
            None,
        );
        assert_approx(f64::from(lb_apply[0]), f64::from((0.2_f32 - 0.1) / 0.7));
        assert_approx(f64::from(lb_apply[2]), 1.0);

        // lower clip: 0.2 < 0.4 -> clipped to 0.001; 0.5 -> (0.5-0.4)/(0.8-0.4) = 0.25
        let lb_clip = normalize_min_max_slice(
            &scores,
            Some(ScoreBound {
                mode: BoundMode::Clip,
                score: 0.4,
            }),
            None,
        );
        assert_approx(f64::from(lb_clip[0]), 0.001);
        assert_approx(f64::from(lb_clip[1]), 0.25);
        assert_approx(f64::from(lb_clip[2]), 1.0);

        // upper clip: 0.8 > 0.6 -> clipped to 1.0; 0.5 -> (0.5-0.2)/(0.6-0.2) = 0.75
        let ub_clip = normalize_min_max_slice(
            &scores,
            None,
            Some(ScoreBound {
                mode: BoundMode::Clip,
                score: 0.6,
            }),
        );
        assert_approx(f64::from(ub_clip[0]), 0.001);
        assert_approx(f64::from(ub_clip[1]), 0.75);
        assert_approx(f64::from(ub_clip[2]), 1.0);

        // ignore leaves raw min/max intact
        let ignored = normalize_min_max_slice(
            &scores,
            Some(ScoreBound {
                mode: BoundMode::Ignore,
                score: 0.4,
            }),
            Some(ScoreBound {
                mode: BoundMode::Ignore,
                score: 0.6,
            }),
        );
        assert_approx(f64::from(ignored[0]), 0.001);
        assert_approx(f64::from(ignored[1]), 0.5);
        assert_approx(f64::from(ignored[2]), 1.0);
    }

    #[test]
    fn normalize_l2_and_z_score_exact() {
        let l2 = normalize_scores(&[3.0, 4.0], NormalizationTechnique::L2);
        assert_approx(l2[0], 0.6);
        assert_approx(l2[1], 0.8);
        assert_eq!(
            normalize_scores(&[0.0, 0.0], NormalizationTechnique::L2),
            vec![0.0, 0.0]
        );

        // Apache Commons DescriptiveStatistics: mean = 5.0, sample std_dev = sqrt(32 / 7)
        // score == mean (5.0) returns max_score (9.0); z <= 0.0 returns MIN_SCORE (0.001).
        let z = normalize_scores(
            &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0],
            NormalizationTechnique::ZScore,
        );
        let sample_sd = (32.0_f64 / 7.0).sqrt() as f32;
        assert_approx(z[0], 0.001);
        assert_approx(z[1], 0.001);
        assert_approx(z[4], 9.0);
        assert_approx(z[6], f64::from((7.0_f32 - 5.0) / sample_sd));
        assert_approx(z[7], f64::from((9.0_f32 - 5.0) / sample_sd));

        // All equal: score == mean returns max_score (7.0)
        assert_eq!(
            normalize_scores(&[7.0, 7.0], NormalizationTechnique::ZScore),
            vec![7.0, 7.0]
        );
    }

    #[test]
    fn fuse_rrf_rank_constant_and_window_size() {
        let q1 = vec![hit(1, 10.0), hit(2, 8.0), hit(3, 5.0)];
        let q2 = vec![hit(2, 0.9), hit(4, 0.8), hit(1, 0.7)];
        let cfg = HybridFusionConfig::Rrf(RrfParams {
            rank_constant: 60,
            window_size: Some(2),
            weights: Some(vec![0.5, 0.5]),
        });
        let fused = fuse_subquery_hits(&[q1, q2], &cfg, 1.0).expect("rrf");
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[0].doc_id, 2);
        assert_approx(
            fused[0].score,
            f64::from(rrf_score_for_rank(1, 60) * 0.5 + rrf_score_for_rank(0, 60) * 0.5),
        );
        assert_eq!(fused[1].doc_id, 1);
        assert_approx(fused[1].score, f64::from(rrf_score_for_rank(0, 60) * 0.5));
        assert_eq!(fused[2].doc_id, 4);
        assert_approx(fused[2].score, f64::from(rrf_score_for_rank(1, 60) * 0.5));
        // Verified HALF_UP 10-decimal rounding for denominator 3: 0.3333333333f
        assert_eq!(rrf_score_for_rank(0, 2), 0.333_333_34_f32);
    }

    #[test]
    fn fuse_combinations_arithmetic_geometric_harmonic() {
        let q1 = vec![hit(1, 10.0), hit(2, 6.0), hit(3, 2.0)];
        let q2 = vec![hit(2, 10.0), hit(1, 6.0), hit(3, 2.0)];
        // MinMax gives (MinMaxScoreNormalizer.MIN_SCORE = 0.001f):
        //   doc1: (1.0, 0.5)
        //   doc2: (0.5, 1.0)
        //   doc3: (0.001, 0.001)
        let arith = fuse_subquery_hits(
            &[q1.clone(), q2.clone()],
            &HybridFusionConfig::NormalizationAndCombination {
                normalization: NormalizationTechnique::MinMax,
                combination: CombinationTechnique::ArithmeticMean {
                    weights: Some(vec![0.7, 0.3]),
                },
                lower_bounds: None,
                upper_bounds: None,
                rrf_rank_constant: None,
            },
            1.0,
        )
        .expect("arith");
        assert_eq!(arith[0].doc_id, 1);
        assert_approx(arith[0].score, 0.85);
        assert_eq!(arith[1].doc_id, 2);
        assert_approx(arith[1].score, 0.65);
        assert_eq!(arith[2].doc_id, 3);
        assert_approx(arith[2].score, 0.001);

        let geom = fuse_subquery_hits(
            &[q1.clone(), q2.clone()],
            &HybridFusionConfig::NormalizationAndCombination {
                normalization: NormalizationTechnique::MinMax,
                combination: CombinationTechnique::GeometricMean { weights: None },
                lower_bounds: None,
                upper_bounds: None,
                rrf_rank_constant: None,
            },
            1.0,
        )
        .expect("geom");
        assert_approx(geom[0].score, (1.0_f64 * 0.5_f64).sqrt());
        assert_approx(geom[2].score, 0.001);

        let harm = fuse_subquery_hits(
            &[q1, q2],
            &HybridFusionConfig::NormalizationAndCombination {
                normalization: NormalizationTechnique::MinMax,
                combination: CombinationTechnique::HarmonicMean { weights: None },
                lower_bounds: None,
                upper_bounds: None,
                rrf_rank_constant: None,
            },
            1.0,
        )
        .expect("harm");
        assert_approx(harm[0].score, 2.0 / (1.0 / 1.0 + 1.0 / 0.5));
        assert_approx(harm[2].score, 0.001);
    }

    #[test]
    fn fuse_rejects_invalid_weights_rank_constant_and_bounds() {
        let q = vec![vec![hit(1, 1.0)]];
        assert!(
            fuse_subquery_hits(
                &q,
                &HybridFusionConfig::Rrf(RrfParams {
                    rank_constant: 0,
                    ..RrfParams::default()
                }),
                1.0
            )
            .is_err()
        );
        assert!(
            fuse_subquery_hits(
                &q,
                &HybridFusionConfig::Rrf(RrfParams {
                    rank_constant: 10_001,
                    ..RrfParams::default()
                }),
                1.0
            )
            .is_err()
        );
        assert!(
            fuse_subquery_hits(
                &q,
                &HybridFusionConfig::NormalizationAndCombination {
                    normalization: NormalizationTechnique::MinMax,
                    combination: CombinationTechnique::ArithmeticMean {
                        weights: Some(vec![0.5, 0.5]),
                    },
                    lower_bounds: None,
                    upper_bounds: None,
                    rrf_rank_constant: None,
                },
                1.0
            )
            .is_err()
        );
        assert!(validate_weights(&[1.5, -0.5]).is_err());
        assert!(validate_weights(&[0.5, 0.6]).is_err());
        assert!(validate_weights(&[0.5, 0.505]).is_ok());
        assert!(
            fuse_subquery_hits(
                &q,
                &HybridFusionConfig::NormalizationAndCombination {
                    normalization: NormalizationTechnique::MinMax,
                    combination: CombinationTechnique::ArithmeticMean { weights: None },
                    lower_bounds: Some(vec![
                        ScoreBound {
                            mode: BoundMode::Apply,
                            score: 0.0,
                        },
                        ScoreBound {
                            mode: BoundMode::Apply,
                            score: 0.0,
                        },
                    ]),
                    upper_bounds: None,
                    rrf_rank_constant: None,
                },
                1.0
            )
            .is_err()
        );
    }
}
