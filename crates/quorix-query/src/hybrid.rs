//! OpenSearch 3.10.1 native Hybrid Fusion score normalization and combination engine.
//!
//! Provides exact, reusable normalization (`min_max`, `l2`, `z_score`), combination
//! (`arithmetic_mean`, `geometric_mean`, `harmonic_mean`), and rank-based Reciprocal Rank Fusion
//! (`rrf`) primitives shared between `quorix-search` and future `_search/pipeline` processors
//!.

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::{QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};

/// Default OpenSearch 3.10 RRF rank constant (`k = 60`).
pub const DEFAULT_RRF_RANK_CONSTANT: u32 = 60;

/// Small positive floor used in optional lower-bound clamping for normalization.
pub const HYBRID_MIN_POSITIVE_SCORE: f64 = 0.001;

const fn default_rrf_rank_constant() -> u32 {
    DEFAULT_RRF_RANK_CONSTANT
}

/// Score normalization technique applied independently to each sub-query's hit list
/// (OpenSearch 3.10 `normalization-processor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationTechnique {
    /// Min-max scaling: `(s - min) / (max - min)`.
    ///
    /// Edge cases matching OpenSearch 3.10 `MinMaxScoreNormalizationTechnique`:
    /// - Single hit (`len == 1`): normalized score is `1.0`.
    /// - All hits share the same score (`max == min`, `len > 1`): `1.0` when `s > 0.0`, else `0.0`.
    /// - Normal case (`max > min`): exact `(s - min) / (max - min)`.
    #[default]
    MinMax,
    /// L2 vector normalization: `s / sqrt(sum(s_i^2))`.
    ///
    /// Edge case: when the L2 norm is `0.0` (all scores zero), all normalized scores are `0.0`.
    L2,
    /// Z-score standardization: `(s - mean) / std_dev`.
    ///
    /// Edge case: when `std_dev == 0.0` (single hit or all scores equal), all normalized scores
    /// are `0.0`.
    ZScore,
}

/// Score combination technique merging normalized sub-query scores per document
/// (OpenSearch 3.10 `normalization-processor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "technique", rename_all = "snake_case")]
pub enum CombinationTechnique {
    /// Weighted arithmetic mean: `sum_{q where doc in q} (w_q * s_q) / sum_{all q} w_q`.
    ///
    /// Missing sub-queries contribute `0.0` to the numerator while dividing by the total weight
    /// sum across all sub-queries so documents matching multiple sub-queries rank higher.
    ArithmeticMean {
        /// Optional per-sub-query weights (defaults to equal weights `1.0`).
        #[serde(default)]
        weights: Option<Vec<f64>>,
    },
    /// Weighted geometric mean across participating sub-queries with positive scores:
    /// `exp(sum(w_q * ln(s_q)) / sum_present(w_q))`.
    ///
    /// Returns `0.0` if no sub-query has a positive score for the document.
    GeometricMean {
        /// Optional per-sub-query weights (defaults to equal weights `1.0`).
        #[serde(default)]
        weights: Option<Vec<f64>>,
    },
    /// Weighted harmonic mean across participating sub-queries with positive scores:
    /// `sum_present(w_q) / sum(w_q / s_q)`.
    ///
    /// Returns `0.0` if no sub-query has a positive score for the document.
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

/// Parameters for OpenSearch 3.10 Reciprocal Rank Fusion (`score-ranker-processor` / `rrf`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RrfParams {
    /// Rank smoothing constant `k` (`contribution = w_q / (k + rank_q)`). Default: `60`.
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

/// Unified hybrid fusion configuration shared by `SearchRequest` and future
/// `_search/pipeline` processors.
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
        /// Optional lower-bound floor applied to normalized scores after normalization.
        #[serde(default)]
        lower_bound: Option<f64>,
    },
    /// Rank-based Reciprocal Rank Fusion (`sum_q w_q / (rank_constant + rank_q)`).
    Rrf(RrfParams),
}

impl Default for HybridFusionConfig {
    fn default() -> Self {
        Self::NormalizationAndCombination {
            normalization: NormalizationTechnique::MinMax,
            combination: CombinationTechnique::ArithmeticMean { weights: None },
            lower_bound: None,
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

/// Normalizes a slice of raw sub-query scores according to `technique`.
#[must_use]
pub fn normalize_scores(scores: &[f64], technique: NormalizationTechnique) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    match technique {
        NormalizationTechnique::MinMax => {
            if scores.len() == 1 {
                return vec![if scores[0] > 0.0 { 1.0 } else { 0.0 }];
            }
            let mut min_s = f64::INFINITY;
            let mut max_s = f64::NEG_INFINITY;
            for &s in scores {
                if s < min_s {
                    min_s = s;
                }
                if s > max_s {
                    max_s = s;
                }
            }
            let range = max_s - min_s;
            if range == 0.0 || !range.is_finite() {
                return scores
                    .iter()
                    .map(|&s| if s > 0.0 { 1.0 } else { 0.0 })
                    .collect();
            }
            scores.iter().map(|&s| (s - min_s) / range).collect()
        }
        NormalizationTechnique::L2 => {
            let sum_sq: f64 = scores.iter().map(|&s| s * s).sum();
            let norm = sum_sq.sqrt();
            if norm == 0.0 || !norm.is_finite() {
                return vec![0.0; scores.len()];
            }
            scores.iter().map(|&s| s / norm).collect()
        }
        NormalizationTechnique::ZScore => {
            let n = scores.len() as f64;
            let mean: f64 = scores.iter().sum::<f64>() / n;
            let var: f64 = scores
                .iter()
                .map(|&s| {
                    let d = s - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let std_dev = var.sqrt();
            if std_dev == 0.0 || !std_dev.is_finite() {
                return vec![0.0; scores.len()];
            }
            scores.iter().map(|&s| (s - mean) / std_dev).collect()
        }
    }
}

/// Validates and resolves per-sub-query weights.
fn resolve_weights(
    num_queries: usize,
    raw_weights: Option<&[f64]>,
    require_positive_sum: bool,
) -> QuorixResult<Vec<f64>> {
    let weights = match raw_weights {
        None => vec![1.0; num_queries],
        Some(w) => {
            if w.len() != num_queries {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "hybrid fusion weights length [{}] must match number of sub-queries [{num_queries}]",
                        w.len()
                    ),
                });
            }
            for &val in w {
                if !val.is_finite() || val < 0.0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "hybrid fusion weights must be finite and non-negative, got [{val}]"
                        ),
                    });
                }
            }
            w.to_vec()
        }
    };
    if require_positive_sum {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            return Err(QuorixError::IllegalArgument {
                reason: "hybrid fusion weights must sum to a positive finite number".to_owned(),
            });
        }
    }
    Ok(weights)
}

/// Combines per-sub-query normalized scores for a single document.
#[must_use]
pub fn combine_scores(
    per_query_scores: &[Option<f64>],
    weights: &[f64],
    technique: &CombinationTechnique,
) -> f64 {
    match technique {
        CombinationTechnique::ArithmeticMean { .. } => {
            let total_weight: f64 = weights.iter().sum();
            if total_weight <= 0.0 {
                return 0.0;
            }
            let weighted_sum: f64 = per_query_scores
                .iter()
                .zip(weights.iter())
                .filter_map(|(s, &w)| s.map(|val| w * val))
                .sum();
            weighted_sum / total_weight
        }
        CombinationTechnique::GeometricMean { .. } => {
            let mut log_sum = 0.0_f64;
            let mut weight_sum = 0.0_f64;
            for (maybe_s, &w) in per_query_scores.iter().zip(weights.iter()) {
                if let Some(s) = *maybe_s
                    && s > 0.0
                    && w > 0.0
                {
                    log_sum += w * s.ln();
                    weight_sum += w;
                }
            }
            if weight_sum <= 0.0 {
                0.0
            } else {
                (log_sum / weight_sum).exp()
            }
        }
        CombinationTechnique::HarmonicMean { .. } => {
            let mut recip_sum = 0.0_f64;
            let mut weight_sum = 0.0_f64;
            for (maybe_s, &w) in per_query_scores.iter().zip(weights.iter()) {
                if let Some(s) = *maybe_s
                    && s > 0.0
                    && w > 0.0
                {
                    recip_sum += w / s;
                    weight_sum += w;
                }
            }
            if weight_sum <= 0.0 || recip_sum <= 0.0 {
                0.0
            } else {
                weight_sum / recip_sum
            }
        }
    }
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
    let boost_f64 = f64::from(boost);

    let mut fused: Vec<HybridDocHit> = match config {
        HybridFusionConfig::Rrf(params) => {
            if params.rank_constant == 0 {
                return Err(QuorixError::IllegalArgument {
                    reason: "RRF [rank_constant] must be >= 1".to_owned(),
                });
            }
            let weights = resolve_weights(num_queries, params.weights.as_deref(), true)?;
            let k = f64::from(params.rank_constant);
            let mut accum: BTreeMap<(usize, u32), f64> = BTreeMap::new();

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
                    rank += 1;
                    let contrib = w / (k + rank as f64);
                    *accum.entry(key).or_insert(0.0) += contrib;
                }
            }

            accum
                .into_iter()
                .map(|((segment_index, doc_id), score)| HybridDocHit {
                    segment_index,
                    doc_id,
                    score: score * boost_f64,
                })
                .collect()
        }
        HybridFusionConfig::NormalizationAndCombination {
            normalization,
            combination,
            lower_bound,
        } => {
            if let Some(lb) = lower_bound
                && !lb.is_finite()
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("hybrid fusion [lower_bound] must be finite, got [{lb}]"),
                });
            }
            let weights = resolve_weights(num_queries, combination.weights(), true)?;
            let mut doc_scores: BTreeMap<(usize, u32), Vec<Option<f64>>> = BTreeMap::new();

            for (q_idx, hits) in subquery_hits.iter().enumerate() {
                if hits.is_empty() {
                    continue;
                }
                let raw: Vec<f64> = hits.iter().map(|h| h.score).collect();
                let mut normalized = normalize_scores(&raw, *normalization);
                if let Some(lb) = *lower_bound {
                    for s in &mut normalized {
                        if *s < lb {
                            *s = lb;
                        }
                    }
                }
                for (hit, norm_score) in hits.iter().zip(normalized) {
                    let entry = doc_scores
                        .entry((hit.segment_index, hit.doc_id))
                        .or_insert_with(|| vec![None; num_queries]);
                    // Keep the highest score if a duplicate appears inside one sub-query.
                    entry[q_idx] =
                        Some(entry[q_idx].map_or(norm_score, |prev| prev.max(norm_score)));
                }
            }

            doc_scores
                .into_iter()
                .map(|((segment_index, doc_id), per_q)| HybridDocHit {
                    segment_index,
                    doc_id,
                    score: combine_scores(&per_q, &weights, combination) * boost_f64,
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
            diff < 1e-5,
            "expected {expected:.8}, got {actual:.8} (diff={diff:.8})"
        );
    }

    #[test]
    fn normalize_min_max_exact_and_edge_cases() {
        let n = normalize_scores(&[2.0, 5.0, 10.0], NormalizationTechnique::MinMax);
        assert_approx(n[0], 0.0);
        assert_approx(n[1], 0.375);
        assert_approx(n[2], 1.0);

        // Single hit -> 1.0
        assert_eq!(
            normalize_scores(&[4.2], NormalizationTechnique::MinMax),
            vec![1.0]
        );
        // All equal positive -> 1.0
        assert_eq!(
            normalize_scores(&[3.0, 3.0, 3.0], NormalizationTechnique::MinMax),
            vec![1.0, 1.0, 1.0]
        );
        // All zero -> 0.0
        assert_eq!(
            normalize_scores(&[0.0, 0.0], NormalizationTechnique::MinMax),
            vec![0.0, 0.0]
        );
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

        let z = normalize_scores(
            &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0],
            NormalizationTechnique::ZScore,
        );
        // mean = 5.0, population std_dev = 2.0
        assert_approx(z[0], -1.5);
        assert_approx(z[1], -0.5);
        assert_approx(z[7], 2.0);
        assert_eq!(
            normalize_scores(&[7.0, 7.0], NormalizationTechnique::ZScore),
            vec![0.0, 0.0]
        );
    }

    #[test]
    fn fuse_rrf_rank_constant_and_window_size() {
        let q1 = vec![hit(1, 10.0), hit(2, 8.0), hit(3, 5.0)];
        let q2 = vec![hit(2, 0.9), hit(4, 0.8), hit(1, 0.7)];
        let cfg = HybridFusionConfig::Rrf(RrfParams {
            rank_constant: 60,
            window_size: Some(2),
            weights: Some(vec![1.0, 1.0]),
        });
        let fused = fuse_subquery_hits(&[q1, q2], &cfg, 1.0).expect("rrf");
        // doc 2: rank 2 in q1 + rank 1 in q2 = 1/62 + 1/61
        // doc 1: rank 1 in q1 (rank 3 in q2 excluded by window_size=2) = 1/61
        // doc 4: rank 2 in q2 = 1/62
        // doc 3: excluded by window_size=2
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[0].doc_id, 2);
        assert_approx(fused[0].score, 1.0 / 62.0 + 1.0 / 61.0);
        assert_eq!(fused[1].doc_id, 1);
        assert_approx(fused[1].score, 1.0 / 61.0);
        assert_eq!(fused[2].doc_id, 4);
        assert_approx(fused[2].score, 1.0 / 62.0);
    }

    #[test]
    fn fuse_combinations_arithmetic_geometric_harmonic() {
        let q1 = vec![hit(1, 10.0), hit(2, 6.0), hit(3, 2.0)];
        let q2 = vec![hit(2, 10.0), hit(1, 6.0), hit(3, 2.0)];
        // MinMax gives:
        //   doc1: (1.0, 0.5)
        //   doc2: (0.5, 1.0)
        //   doc3: (0.0, 0.0)
        let arith = fuse_subquery_hits(
            &[q1.clone(), q2.clone()],
            &HybridFusionConfig::NormalizationAndCombination {
                normalization: NormalizationTechnique::MinMax,
                combination: CombinationTechnique::ArithmeticMean {
                    weights: Some(vec![0.7, 0.3]),
                },
                lower_bound: None,
            },
            1.0,
        )
        .expect("arith");
        assert_eq!(arith[0].doc_id, 1);
        assert_approx(arith[0].score, 0.85);
        assert_eq!(arith[1].doc_id, 2);
        assert_approx(arith[1].score, 0.65);
        assert_eq!(arith[2].doc_id, 3);
        assert_approx(arith[2].score, 0.0);

        let geom = fuse_subquery_hits(
            &[q1.clone(), q2.clone()],
            &HybridFusionConfig::NormalizationAndCombination {
                normalization: NormalizationTechnique::MinMax,
                combination: CombinationTechnique::GeometricMean { weights: None },
                lower_bound: None,
            },
            1.0,
        )
        .expect("geom");
        assert_approx(geom[0].score, (1.0_f64 * 0.5_f64).sqrt());

        let harm = fuse_subquery_hits(
            &[q1, q2],
            &HybridFusionConfig::NormalizationAndCombination {
                normalization: NormalizationTechnique::MinMax,
                combination: CombinationTechnique::HarmonicMean { weights: None },
                lower_bound: None,
            },
            1.0,
        )
        .expect("harm");
        assert_approx(harm[0].score, 2.0 / (1.0 / 1.0 + 1.0 / 0.5));
    }

    #[test]
    fn fuse_rejects_invalid_weights_and_rank_constant() {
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
                &HybridFusionConfig::NormalizationAndCombination {
                    normalization: NormalizationTechnique::MinMax,
                    combination: CombinationTechnique::ArithmeticMean {
                        weights: Some(vec![0.5, 0.5]),
                    },
                    lower_bound: None,
                },
                1.0
            )
            .is_err()
        );
    }
}
