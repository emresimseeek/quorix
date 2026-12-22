//! Centroid drift tracking and automatic RaBitQ/HNSW requantization on merge.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use crate::hnsw::config::{HnswBuildLimiter, HnswConfig};
use crate::hnsw::graph::HnswIndex;
use crate::{VectorError, validate_flat_len};

/// Default centroid drift threshold (`||c_live - c_shard|| / avg_norm > 0.25`).
pub const DEFAULT_CENTROID_DRIFT_THRESHOLD: f32 = 0.25;

/// Live vector distribution statistics for a segment or merged batch.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentCentroidStats {
    /// Vector dimension.
    pub dim: usize,
    /// Number of live vectors represented by these statistics.
    pub live_count: usize,
    /// Component-wise arithmetic mean of the live vectors (`len == dim`).
    pub mean: Vec<f32>,
    /// Mean Euclidean norm (`||v||_2`) of the live vectors.
    pub avg_norm: f32,
}

impl SegmentCentroidStats {
    /// Computes centroid statistics from a flat row-major FP32 matrix of live vectors.
    pub fn from_flat(flat: &[f32], dim: usize) -> Result<Self, VectorError> {
        let live_count = validate_flat_len(flat, dim)?;
        if live_count == 0 {
            return Ok(Self {
                dim,
                live_count: 0,
                mean: vec![0.0; dim],
                avg_norm: 0.0,
            });
        }

        let mut mean_acc = vec![0.0f64; dim];
        let mut norm_sum = 0.0f64;
        for row in flat.chunks_exact(dim) {
            let mut sq = 0.0f64;
            for (acc, &val) in mean_acc.iter_mut().zip(row.iter()) {
                let v = f64::from(val);
                *acc += v;
                sq += v * v;
            }
            norm_sum += sq.sqrt();
        }

        let inv_n = 1.0 / live_count as f64;
        let mean = mean_acc
            .into_iter()
            .map(|sum| (sum * inv_n) as f32)
            .collect();
        let avg_norm = (norm_sum * inv_n) as f32;

        Ok(Self {
            dim,
            live_count,
            mean,
            avg_norm,
        })
    }

    /// Merges multiple segment centroid statistics weighted by `live_count`.
    pub fn merge(stats: &[&SegmentCentroidStats]) -> Result<Self, VectorError> {
        let Some(first) = stats.first() else {
            return Err(VectorError::ZeroDimension);
        };
        let dim = first.dim;
        if dim == 0 {
            return Err(VectorError::ZeroDimension);
        }

        let mut mean_acc = vec![0.0f64; dim];
        let mut norm_acc = 0.0f64;
        let mut total_live = 0usize;

        for s in stats {
            if s.dim != dim {
                return Err(VectorError::DimensionMismatch {
                    expected: dim,
                    actual: s.dim,
                });
            }
            if s.mean.len() != dim {
                return Err(VectorError::DimensionMismatch {
                    expected: dim,
                    actual: s.mean.len(),
                });
            }
            if s.live_count == 0 {
                continue;
            }
            let w = s.live_count as f64;
            for (acc, &m) in mean_acc.iter_mut().zip(s.mean.iter()) {
                *acc += f64::from(m) * w;
            }
            norm_acc += f64::from(s.avg_norm) * w;
            total_live = total_live.saturating_add(s.live_count);
        }

        if total_live == 0 {
            return Ok(Self {
                dim,
                live_count: 0,
                mean: vec![0.0; dim],
                avg_norm: 0.0,
            });
        }

        let inv_n = 1.0 / total_live as f64;
        let mean = mean_acc
            .into_iter()
            .map(|sum| (sum * inv_n) as f32)
            .collect();
        let avg_norm = (norm_acc * inv_n) as f32;

        Ok(Self {
            dim,
            live_count: total_live,
            mean,
            avg_norm,
        })
    }

    /// Computes normalized centroid drift ratio `||c_live - c_shard||_2 / avg_norm`.
    ///
    /// Returns `Ok(0.0)` when `live_count == 0` or `avg_norm <= 0.0` (or non-finite).
    pub fn compute_drift_ratio(&self, reference_centroid: &[f32]) -> Result<f32, VectorError> {
        if self.dim == 0 {
            return Err(VectorError::ZeroDimension);
        }
        if self.mean.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: self.mean.len(),
            });
        }
        if reference_centroid.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: reference_centroid.len(),
            });
        }
        if self.live_count == 0 || !self.avg_norm.is_finite() || self.avg_norm <= 0.0 {
            return Ok(0.0);
        }

        let mut sq_diff = 0.0f64;
        for (&live, &ref_c) in self.mean.iter().zip(reference_centroid.iter()) {
            let d = f64::from(live) - f64::from(ref_c);
            sq_diff += d * d;
        }
        let dist = sq_diff.sqrt();
        Ok((dist / f64::from(self.avg_norm)) as f32)
    }
}

/// Decision emitted by centroid drift evaluation before vector segment merge rebuild.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CentroidDriftDecision {
    /// `true` when `drift_ratio > threshold` and RaBitQ requantization must run.
    pub should_requantize: bool,
    /// Measured normalized drift ratio `||c_live - c_shard||_2 / avg_norm`.
    pub drift_ratio: f32,
    /// Configured drift threshold.
    pub threshold: f32,
}

/// Evaluates whether `stats` has drifted past `threshold` relative to `reference_centroid`.
pub fn evaluate_centroid_drift(
    stats: &SegmentCentroidStats,
    reference_centroid: &[f32],
    threshold: f32,
) -> Result<CentroidDriftDecision, VectorError> {
    let drift_ratio = stats.compute_drift_ratio(reference_centroid)?;
    let eff_threshold = if threshold.is_finite() && threshold >= 0.0 {
        threshold
    } else {
        DEFAULT_CENTROID_DRIFT_THRESHOLD
    };
    Ok(CentroidDriftDecision {
        should_requantize: drift_ratio > eff_threshold,
        drift_ratio,
        threshold: eff_threshold,
    })
}

/// Deterministically derives a fresh Block-FHT rotation seed from `base_seed`, `live_count`,
/// and the new live centroid mean. Guarantees the returned seed differs from `base_seed`.
#[must_use]
pub fn derive_requantized_seed(base_seed: u64, live_count: usize, mean: &[f32]) -> u64 {
    let mut state = base_seed
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(live_count as u64);
    for &m in mean {
        state ^= u64::from(m.to_bits());
        state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state ^= state >> 30;
    }
    state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let derived = state ^ (state >> 31);
    if derived == base_seed {
        base_seed ^ 0x51a7_d4f1_9e37_79b9
    } else {
        derived
    }
}

/// Output of [`rebuild_hnsw_with_drift_check`] / [`requantize_merged_vectors`].
#[derive(Debug)]
pub struct DriftRebuildResult {
    /// Rebuilt immutable HNSW index containing only live vectors.
    pub index: HnswIndex,
    /// Centroid drift evaluation decision.
    pub decision: CentroidDriftDecision,
    /// Active rotation centroid used by `index` (fresh `mean` when requantized, else `reference`).
    pub centroid: Vec<f32>,
    /// Active Block-FHT rotation seed used by `index`.
    pub fht_seed: u64,
    /// `true` if full RaBitQ requantization with a fresh `(centroid, fht_seed)` was triggered.
    pub requantized: bool,
}

/// Checks centroid drift of `flat` against `reference_centroid` and rebuilds the HNSW index.
///
/// - When `drift_ratio > threshold`: derives a fresh Block-FHT seed and fits a fresh centroid
///   from `flat` (`requantized == true`).
/// - When `drift_ratio <= threshold`: reuses `(reference_centroid, config.seed)` verbatim
///   (`requantized == false`).
pub fn rebuild_hnsw_with_drift_check(
    flat: &[f32],
    dim: usize,
    reference_centroid: &[f32],
    config: HnswConfig,
    drift_threshold: Option<f32>,
) -> Result<DriftRebuildResult, VectorError> {
    let stats = SegmentCentroidStats::from_flat(flat, dim)?;
    let threshold = drift_threshold.unwrap_or(DEFAULT_CENTROID_DRIFT_THRESHOLD);
    let decision = evaluate_centroid_drift(&stats, reference_centroid, threshold)?;

    if decision.should_requantize {
        let fresh_seed = derive_requantized_seed(config.seed, stats.live_count, &stats.mean);
        let fresh_config = HnswConfig {
            seed: fresh_seed,
            ..config
        };
        let index = HnswIndex::build_from_flat_with_centroid(flat, dim, fresh_config, &stats.mean)?;
        Ok(DriftRebuildResult {
            index,
            decision,
            centroid: stats.mean,
            fht_seed: fresh_seed,
            requantized: true,
        })
    } else {
        let index =
            HnswIndex::build_from_flat_with_centroid(flat, dim, config, reference_centroid)?;
        Ok(DriftRebuildResult {
            index,
            decision,
            centroid: reference_centroid.to_vec(),
            fht_seed: config.seed,
            requantized: false,
        })
    }
}

/// Bounded-concurrency wrapper around [`rebuild_hnsw_with_drift_check`] acquiring a permit from
/// `limiter` before building the merged graph.
pub fn requantize_merged_vectors(
    flat: &[f32],
    dim: usize,
    reference_centroid: &[f32],
    config: HnswConfig,
    drift_threshold: Option<f32>,
    limiter: &HnswBuildLimiter,
) -> Result<DriftRebuildResult, VectorError> {
    let Some(_permit) = limiter.try_acquire() else {
        return Err(VectorError::BuildConcurrencyLimitReached {
            max_concurrent: limiter.max_concurrent(),
        });
    };
    rebuild_hnsw_with_drift_check(flat, dim, reference_centroid, config, drift_threshold)
}
