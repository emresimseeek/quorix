//! Exact OpenSearch 3.10.1 per-engine score transformations, Radial Search threshold inversion,
//! and packed binary Hamming vector store.
//!
//! All formulas in this module were verified directly against `opensearchproject/opensearch:3.10.1`
//! (`opensearch-knn-3.10.1.0.jar`, `lucene-core-10.6.0.jar`, `libopensearchknn_nmslib.so` JNI,
//! and live HTTP responses).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::BinaryHeap;

use quorix_common::{CancellationToken, ParentBitset, QuorixError, QuorixResult};
use roaring::RoaringBitmap;

use crate::DistanceMetric;
use crate::VectorError;
use crate::hnsw::filtered::{
    FilteredPlanStrategy, FilteredSearchParams, FilteredSearchStats, RadialConstraint,
    count_in_bounds,
};
use crate::nested::{ParentDiversifiedCollector, ParentDiversifiedHit, resolve_parent_doc};
use crate::simd_bitplane::BitplaneBackend;
use crate::simd_exact::{
    ExactSimdBackend, cosine_similarity_f32_simd, dot_f32_simd, hamming_distance_bytes,
    l2_squared_f32_simd,
};

pub use quorix_common::{KnnDataType, KnnEngine, KnnSpaceType};

const HAMMING_CANCEL_INTERVAL: usize = 1024;

/// Compiled Radial Search threshold operating directly in internal higher-is-better score space
/// (`-d²` for L2, `cos` for CosineSimil, `dot` for InnerProduct, `-hamming_bits` for Hamming).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledRadialThreshold {
    /// Lower bound in internal higher-is-better score space.
    pub min_internal_score: f32,
    /// Original `min_score` when compiled from [`RadialConstraint::MinScore`].
    ///
    /// Comparing `transform.score_from_internal(internal) >= s` directly avoids FP32 inversion
    /// rounding drift at exact boundaries (e.g. `0.5`, `0.75`, `0.3`).
    pub min_final_score: Option<f32>,
    /// Strict comparison (`>` instead of `>=`) matching OpenSearch 3.10.1 Faiss `max_distance`.
    pub strict: bool,
}

impl CompiledRadialThreshold {
    /// Evaluates whether an internal higher-is-better score satisfies this radial threshold.
    #[inline]
    #[must_use]
    pub fn matches_internal_score(self, internal_score: f32, transform: ScoreTransform) -> bool {
        if !internal_score.is_finite() {
            return false;
        }
        if let Some(min_final) = self.min_final_score {
            transform.score_from_internal(internal_score) >= min_final
        } else if self.strict {
            internal_score > self.min_internal_score
        } else {
            internal_score >= self.min_internal_score
        }
    }

    /// Converts [`Self::min_internal_score`] into an upper bound in internal lower-is-better
    /// graph traversal distance (`d²`, `1 - cos`, `-dot`).
    #[inline]
    #[must_use]
    pub fn max_internal_graph_distance(self, metric: DistanceMetric) -> f32 {
        match metric {
            DistanceMetric::L2 | DistanceMetric::InnerProduct => -self.min_internal_score,
            DistanceMetric::Cosine => 1.0_f32 - self.min_internal_score,
        }
    }
}

/// Engine-aware OpenSearch 3.10.1 score transformation and Radial Search threshold compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScoreTransform {
    /// Target OpenSearch engine semantics (`lucene`, `faiss`, `nmslib`).
    pub engine: KnnEngine,
    /// Configured space type (`l2`, `cosinesimil`, `innerproduct`, `hamming`).
    pub space_type: KnnSpaceType,
    /// Vector element data type (`float`, `byte`, `binary`).
    pub data_type: KnnDataType,
}

impl ScoreTransform {
    /// Creates and validates a [`ScoreTransform`].
    pub fn new(
        engine: KnnEngine,
        space_type: KnnSpaceType,
        data_type: KnnDataType,
    ) -> QuorixResult<Self> {
        let transform = Self {
            engine,
            space_type,
            data_type,
        };
        transform.validate()?;
        Ok(transform)
    }

    /// Validates OpenSearch 3.10.1 engine × space_type × data_type compatibility.
    ///
    /// Note: `engine: nmslib` is intentionally **accepted** for `float` vectors across `l2`,
    /// `cosinesimil`, and `innerproduct` so existing OpenSearch applications execute drop-in on
    /// Quorix's native Rust SIMD engine.
    pub fn validate(self) -> QuorixResult<()> {
        if self.space_type == KnnSpaceType::Hamming && self.data_type != KnnDataType::Binary {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Space type [{}] is not supported with [{}] data type",
                    self.space_type.as_str(),
                    self.data_type.as_str()
                ),
            });
        }
        if self.data_type == KnnDataType::Binary && self.space_type != KnnSpaceType::Hamming {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Space type [{}] is not supported with [binary] data type",
                    self.space_type.as_str()
                ),
            });
        }
        match self.engine {
            KnnEngine::Lucene => Ok(()),
            KnnEngine::Faiss => {
                if self.space_type == KnnSpaceType::CosineSimil
                    && self.data_type == KnnDataType::Byte
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: "Faiss engine does not support cosine similarity with byte vectors. Please use float data type or choose a different space type like l2 or innerproduct.".to_owned(),
                    });
                }
                Ok(())
            }
            KnnEngine::Nmslib => {
                if self.data_type != KnnDataType::Float {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "nmslib engine only supports [float] data type, got [{}]",
                            self.data_type.as_str()
                        ),
                    });
                }
                if self.space_type == KnnSpaceType::Hamming {
                    return Err(QuorixError::IllegalArgument {
                        reason: "nmslib engine does not support [hamming] space type".to_owned(),
                    });
                }
                Ok(())
            }
        }
    }

    /// Returns the corresponding internal [`DistanceMetric`] for float/byte vector stores,
    /// or `None` for [`KnnSpaceType::Hamming`] (backed by [`BinaryHammingStore`]).
    #[inline]
    #[must_use]
    pub const fn internal_metric(self) -> Option<DistanceMetric> {
        match self.space_type {
            KnnSpaceType::L2 => Some(DistanceMetric::L2),
            KnnSpaceType::CosineSimil => Some(DistanceMetric::Cosine),
            KnnSpaceType::InnerProduct => Some(DistanceMetric::InnerProduct),
            KnnSpaceType::Hamming => None,
        }
    }

    /// Converts an internal higher-is-better score (`-d²`, `cos`, `dot`, `-hamming_bits`) into
    /// the exact OpenSearch 3.10.1 `_score` for this `(engine, space_type)`.
    #[inline]
    #[must_use]
    pub fn score_from_internal(self, internal_score: f32) -> f32 {
        match self.space_type {
            KnnSpaceType::L2 | KnnSpaceType::Hamming => {
                let d = (-internal_score).max(0.0_f32);
                1.0_f32 / (1.0_f32 + d)
            }
            KnnSpaceType::CosineSimil => ((1.0_f32 + internal_score) / 2.0_f32).max(0.0_f32),
            KnnSpaceType::InnerProduct => {
                if internal_score >= 0.0_f32 {
                    internal_score + 1.0_f32
                } else {
                    1.0_f32 / (1.0_f32 - internal_score)
                }
            }
        }
    }

    /// Mirrors OpenSearch 3.10.1 `KNNEngine.score(raw, spaceType)`.
    ///
    /// - `Lucene`: identity `raw` (Lucene `VectorSimilarityFunction` already returns final score)
    /// - `Faiss`: `l2`/`hamming -> 1/(1+raw)`, `cosinesimil -> max((2-(1-raw))/2, 0)`,
    ///   `innerproduct -> SpaceType.INNER_PRODUCT.scoreTranslation(-raw)`
    /// - `Nmslib`: `l2`/`hamming -> 1/(1+raw)`, `cosinesimil -> max((2-raw)/2, 0)`,
    ///   `innerproduct -> SpaceType.INNER_PRODUCT.scoreTranslation(raw)`
    #[inline]
    #[must_use]
    pub fn score_from_raw_engine_output(self, raw: f32) -> f32 {
        match self.engine {
            KnnEngine::Lucene => raw,
            KnnEngine::Faiss => match self.space_type {
                KnnSpaceType::L2 | KnnSpaceType::Hamming => 1.0_f32 / (1.0_f32 + raw),
                KnnSpaceType::CosineSimil => ((2.0_f32 - (1.0_f32 - raw)) / 2.0_f32).max(0.0_f32),
                KnnSpaceType::InnerProduct => inner_product_space_translation(-raw),
            },
            KnnEngine::Nmslib => match self.space_type {
                KnnSpaceType::L2 | KnnSpaceType::Hamming => 1.0_f32 / (1.0_f32 + raw),
                KnnSpaceType::CosineSimil => ((2.0_f32 - raw) / 2.0_f32).max(0.0_f32),
                KnnSpaceType::InnerProduct => inner_product_space_translation(raw),
            },
        }
    }

    /// Computes exact OpenSearch 3.10.1 `_score` directly for two `f32` vectors.
    pub fn score_vectors_f32(self, a: &[f32], b: &[f32]) -> QuorixResult<f32> {
        self.validate()?;
        if a.len() != b.len() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "vector dimension mismatch: expected {}, got {}",
                    a.len(),
                    b.len()
                ),
            });
        }
        if self.space_type == KnnSpaceType::Hamming {
            return Err(QuorixError::IllegalArgument {
                reason: "Hamming space is not supported with float vectors".to_owned(),
            });
        }
        if self.space_type == KnnSpaceType::CosineSimil {
            validate_non_zero_f32(a, "query")?;
            validate_non_zero_f32(b, "document")?;
        }
        let backend = ExactSimdBackend::detect();
        let internal = match self.space_type {
            KnnSpaceType::L2 => -l2_squared_f32_simd(a, b, backend),
            KnnSpaceType::CosineSimil => cosine_similarity_f32_simd(a, b, backend),
            KnnSpaceType::InnerProduct => dot_f32_simd(a, b, backend),
            KnnSpaceType::Hamming => unreachable!("checked above"),
        };
        Ok(self.score_from_internal(internal))
    }

    /// Computes exact OpenSearch 3.10.1 `_score` directly for two signed `i8` byte vectors.
    pub fn score_vectors_i8(self, a: &[i8], b: &[i8]) -> QuorixResult<f32> {
        self.validate()?;
        if a.len() != b.len() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "byte vector dimension mismatch: expected {}, got {}",
                    a.len(),
                    b.len()
                ),
            });
        }
        if self.space_type == KnnSpaceType::Hamming {
            return Err(QuorixError::IllegalArgument {
                reason: "Hamming space requires binary data type".to_owned(),
            });
        }
        if self.space_type == KnnSpaceType::CosineSimil {
            validate_non_zero_i8(a, "query")?;
            validate_non_zero_i8(b, "document")?;
        }
        let internal = match self.space_type {
            KnnSpaceType::L2 => {
                let mut d_sq = 0_f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let diff = f64::from(x) - f64::from(y);
                    d_sq += diff * diff;
                }
                -(d_sq as f32)
            }
            KnnSpaceType::CosineSimil => {
                let mut dot = 0_f64;
                let mut norm_a = 0_f64;
                let mut norm_b = 0_f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let xf = f64::from(x);
                    let yf = f64::from(y);
                    dot += xf * yf;
                    norm_a += xf * xf;
                    norm_b += yf * yf;
                }
                (dot / (norm_a * norm_b).sqrt()) as f32
            }
            KnnSpaceType::InnerProduct => {
                let mut dot = 0_f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    dot += f64::from(x) * f64::from(y);
                }
                dot as f32
            }
            KnnSpaceType::Hamming => unreachable!("checked above"),
        };
        Ok(self.score_from_internal(internal))
    }

    /// Computes exact OpenSearch 3.10.1 `_score` for two packed binary vectors (`hamming`).
    pub fn score_vectors_binary(self, a: &[u8], b: &[u8]) -> QuorixResult<f32> {
        self.validate()?;
        if self.space_type != KnnSpaceType::Hamming {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "binary vector scoring requires [hamming] space type, got [{}]",
                    self.space_type.as_str()
                ),
            });
        }
        if a.len() != b.len() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "binary vector byte length mismatch: expected {}, got {}",
                    a.len(),
                    b.len()
                ),
            });
        }
        let dist = hamming_distance_bytes(a, b, BitplaneBackend::detect());
        Ok(self.score_from_internal(-(dist as f32)))
    }

    /// Validates a [`RadialConstraint`] against OpenSearch 3.10.1 bounds for this space type.
    pub fn validate_radial_constraint(self, radial: RadialConstraint) -> QuorixResult<()> {
        match radial {
            RadialConstraint::MaxDistance(d) => {
                if !d.is_finite() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[knn] requires finite [max_distance]".to_owned(),
                    });
                }
                if self.space_type != KnnSpaceType::InnerProduct && d < 0.0_f32 {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "[knn] requires distance to be non-negative for space type: {}",
                            self.space_type.as_str()
                        ),
                    });
                }
            }
            RadialConstraint::MinScore(s) => {
                if !s.is_finite() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[knn] requires finite [min_score]".to_owned(),
                    });
                }
                if s < 0.0_f32 {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "[knn] requires score to be non-negative for space type: {}",
                            self.space_type.as_str()
                        ),
                    });
                }
                if s == 0.0_f32 && self.space_type != KnnSpaceType::CosineSimil {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "score cannot be 0 when space type is [{}]",
                            self.space_type.as_str()
                        ),
                    });
                }
                if s > 1.0_f32 && self.space_type != KnnSpaceType::InnerProduct {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "[knn] requires score to be in the range [0, 1] for space type: {}",
                            self.space_type.as_str()
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Compiles a [`RadialConstraint`] into an internal-space [`CompiledRadialThreshold`].
    pub fn compile_radial(self, radial: RadialConstraint) -> QuorixResult<CompiledRadialThreshold> {
        self.validate()?;
        self.validate_radial_constraint(radial)?;
        match radial {
            RadialConstraint::MinScore(s) => {
                let min_internal_score = match self.space_type {
                    KnnSpaceType::L2 | KnnSpaceType::Hamming => -((1.0_f32 / s) - 1.0_f32),
                    KnnSpaceType::CosineSimil => 2.0_f32 * s - 1.0_f32,
                    KnnSpaceType::InnerProduct => {
                        if s > 1.0_f32 {
                            s - 1.0_f32
                        } else {
                            1.0_f32 - (1.0_f32 / s)
                        }
                    }
                };
                Ok(CompiledRadialThreshold {
                    min_internal_score,
                    min_final_score: Some(s),
                    strict: false,
                })
            }
            RadialConstraint::MaxDistance(d) => {
                let strict = matches!(self.engine, KnnEngine::Faiss);
                let min_internal_score = match self.space_type {
                    KnnSpaceType::L2 | KnnSpaceType::Hamming => -d,
                    KnnSpaceType::CosineSimil => 1.0_f32 - d,
                    KnnSpaceType::InnerProduct => match self.engine {
                        KnnEngine::Lucene => d,
                        KnnEngine::Faiss | KnnEngine::Nmslib => -d,
                    },
                };
                Ok(CompiledRadialThreshold {
                    min_internal_score,
                    min_final_score: None,
                    strict,
                })
            }
        }
    }

    /// Mirrors OpenSearch 3.10.1 `KNNEngine.distanceToRadialThreshold(maxDistance, spaceType)`.
    pub fn distance_to_radial_threshold(self, max_distance: f32) -> QuorixResult<f32> {
        self.validate()?;
        if !max_distance.is_finite() {
            return Err(QuorixError::IllegalArgument {
                reason: "[knn] requires finite [max_distance]".to_owned(),
            });
        }
        let threshold = match self.engine {
            KnnEngine::Lucene => match self.space_type {
                KnnSpaceType::L2 | KnnSpaceType::Hamming => 1.0_f32 / (1.0_f32 + max_distance),
                KnnSpaceType::CosineSimil => (2.0_f32 - max_distance) / 2.0_f32,
                KnnSpaceType::InnerProduct => {
                    if max_distance <= 0.0_f32 {
                        1.0_f32 / (1.0_f32 - max_distance)
                    } else {
                        max_distance + 1.0_f32
                    }
                }
            },
            KnnEngine::Faiss => match self.space_type {
                KnnSpaceType::L2 | KnnSpaceType::Hamming => max_distance,
                KnnSpaceType::CosineSimil => 1.0_f32 - max_distance,
                KnnSpaceType::InnerProduct => -max_distance,
            },
            KnnEngine::Nmslib => max_distance,
        };
        Ok(threshold)
    }

    /// Mirrors OpenSearch 3.10.1 `KNNEngine.scoreToRadialThreshold(minScore, spaceType)`.
    pub fn score_to_radial_threshold(self, min_score: f32) -> QuorixResult<f32> {
        self.validate()?;
        if !min_score.is_finite() {
            return Err(QuorixError::IllegalArgument {
                reason: "[knn] requires finite [min_score]".to_owned(),
            });
        }
        let threshold = match self.engine {
            KnnEngine::Lucene | KnnEngine::Nmslib => min_score,
            KnnEngine::Faiss => match self.space_type {
                KnnSpaceType::L2 => {
                    if min_score == 0.0_f32 {
                        return Err(QuorixError::IllegalArgument {
                            reason: "score cannot be 0 when space type is [l2]".to_owned(),
                        });
                    }
                    (1.0_f32 / min_score) - 1.0_f32
                }
                KnnSpaceType::CosineSimil => 2.0_f32 * min_score - 1.0_f32,
                KnnSpaceType::InnerProduct => {
                    if min_score > 1.0_f32 {
                        min_score - 1.0_f32
                    } else {
                        1.0_f32 - (1.0_f32 / min_score)
                    }
                }
                KnnSpaceType::Hamming => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "Space [hamming] does not have a score to distance translation"
                            .to_owned(),
                    });
                }
            },
        };
        Ok(threshold)
    }
}

#[inline]
fn inner_product_space_translation(raw: f32) -> f32 {
    if raw >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + raw)
    } else {
        -raw + 1.0_f32
    }
}

/// Rejects an all-zero `f32` query or document vector for `cosinesimil`.
pub fn validate_non_zero_f32(vec: &[f32], role: &str) -> QuorixResult<()> {
    if vec.iter().all(|&v| v == 0.0_f32) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("zero {role} vector is not supported when space type is [cosinesimil]"),
        });
    }
    Ok(())
}

fn validate_non_zero_i8(vec: &[i8], role: &str) -> QuorixResult<()> {
    if vec.iter().all(|&v| v == 0) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("zero {role} vector is not supported when space type is [cosinesimil]"),
        });
    }
    Ok(())
}

/// Packed binary vector store evaluated via SIMD `hamming_distance_bytes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryHammingStore {
    dim_bits: usize,
    bytes_per_vec: usize,
    data: Vec<u8>,
}

impl BinaryHammingStore {
    /// Constructs a validated packed binary store (`dim_bits > 0`, multiple of 8).
    pub fn new(dim_bits: usize, data: Vec<u8>) -> Result<Self, VectorError> {
        if dim_bits == 0 {
            return Err(VectorError::ZeroDimension);
        }
        if !dim_bits.is_multiple_of(8) {
            return Err(VectorError::InvalidHnswConfig(format!(
                "binary vector dimension must be a multiple of 8, got {dim_bits}"
            )));
        }
        let bytes_per_vec = dim_bits / 8;
        if !data.len().is_multiple_of(bytes_per_vec) {
            return Err(VectorError::FlatLengthNotMultiple {
                dim: bytes_per_vec,
                len: data.len(),
            });
        }
        Ok(Self {
            dim_bits,
            bytes_per_vec,
            data,
        })
    }

    /// Constructs a store from OpenSearch-style signed byte rows (`-128..=127`).
    pub fn from_signed_bytes(dim_bits: usize, rows: &[&[i8]]) -> Result<Self, VectorError> {
        if dim_bits == 0 {
            return Err(VectorError::ZeroDimension);
        }
        if !dim_bits.is_multiple_of(8) {
            return Err(VectorError::InvalidHnswConfig(format!(
                "binary vector dimension must be a multiple of 8, got {dim_bits}"
            )));
        }
        let bytes_per_vec = dim_bits / 8;
        let mut data = Vec::with_capacity(rows.len() * bytes_per_vec);
        for row in rows {
            if row.len() != bytes_per_vec {
                return Err(VectorError::DimensionMismatch {
                    expected: bytes_per_vec,
                    actual: row.len(),
                });
            }
            for &b in *row {
                data.push(b as u8);
            }
        }
        Ok(Self {
            dim_bits,
            bytes_per_vec,
            data,
        })
    }

    /// Number of bit dimensions per vector (`bytes_per_vec * 8`).
    #[inline]
    #[must_use]
    pub const fn dim_bits(&self) -> usize {
        self.dim_bits
    }

    /// Number of packed bytes per vector.
    #[inline]
    #[must_use]
    pub const fn bytes_per_vec(&self) -> usize {
        self.bytes_per_vec
    }

    /// Number of vectors stored.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len() / self.bytes_per_vec
    }

    /// Returns `true` when empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Contiguous packed byte slice.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Returns the packed bytes for vector `idx`, if in bounds.
    #[inline]
    #[must_use]
    pub fn vector(&self, idx: usize) -> Option<&[u8]> {
        let start = idx.checked_mul(self.bytes_per_vec)?;
        let end = start.checked_add(self.bytes_per_vec)?;
        self.data.get(start..end)
    }

    /// Decodes an OpenSearch JSON `f32` query vector into packed signed-byte bits (`-128..=127`).
    pub fn decode_signed_byte_query(query: &[f32], bytes_per_vec: usize) -> QuorixResult<Vec<u8>> {
        if query.len() != bytes_per_vec {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Query vector has invalid dimension: {}. Dimension should be: {}",
                    query.len().saturating_mul(8),
                    bytes_per_vec.saturating_mul(8)
                ),
            });
        }
        let mut out = Vec::with_capacity(bytes_per_vec);
        for &v in query {
            if !v.is_finite() || v.fract() != 0.0_f32 {
                return Err(QuorixError::IllegalArgument {
                    reason: "[data_type] field was set as [binary] in index mapping. But, KNN vector values are floats instead of byte integers".to_owned(),
                });
            }
            if !(-128.0_f32..=127.0_f32).contains(&v) {
                return Err(QuorixError::IllegalArgument {
                    reason: "[data_type] field was set as [binary] in index mapping. But, KNN vector values are not within in the byte range [-128, 127]".to_owned(),
                });
            }
            out.push((v as i8) as u8);
        }
        Ok(out)
    }

    /// Executes filtered exact SIMD Hamming search returning `(vec_idx, score)` sorted descending.
    pub fn search_filtered(
        &self,
        query_bytes: &[u8],
        allowed_vec_indices: &RoaringBitmap,
        params: &FilteredSearchParams,
    ) -> QuorixResult<(Vec<(u32, f32)>, FilteredSearchStats)> {
        if let Some(cancel) = &params.base.cancel {
            cancel.check()?;
        }
        if query_bytes.len() != self.bytes_per_vec {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "binary query byte length mismatch: expected {}, got {}",
                    self.bytes_per_vec,
                    query_bytes.len()
                ),
            });
        }
        let num_nodes = self.len();
        let target = params.final_limit();
        let eligible = count_in_bounds(allowed_vec_indices, num_nodes);
        if target == 0 || num_nodes == 0 || eligible == 0 {
            return Ok((
                Vec::new(),
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: eligible,
                    distance_computations: 0,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            ));
        }

        let transform = params.score_transform;
        let compiled = match (transform, params.radial) {
            (Some(t), Some(r)) => Some(t.compile_radial(r)?),
            (Some(t), None) => {
                t.validate()?;
                None
            }
            (None, _) => None,
        };
        let backend = BitplaneBackend::detect();
        let mut heap: BinaryHeap<HammingMinItem> = BinaryHeap::with_capacity(target.min(4096) + 1);
        let mut dist_comps = 0usize;
        let mut checked = 0usize;

        for vec_idx in allowed_vec_indices.iter() {
            if vec_idx as usize >= num_nodes {
                break;
            }
            checked += 1;
            if checked.is_multiple_of(HAMMING_CANCEL_INTERVAL)
                && let Some(cancel) = &params.base.cancel
            {
                cancel.check()?;
            }
            let row = self
                .vector(vec_idx as usize)
                .expect("vec_idx checked < num_nodes");
            let dist = hamming_distance_bytes(query_bytes, row, backend) as f32;
            let internal_score = -dist;
            dist_comps += 1;
            let passes = match (compiled, transform, params.radial) {
                (Some(c), Some(t), _) => c.matches_internal_score(internal_score, t),
                (None, _, Some(r)) => r.matches_score(internal_score, DistanceMetric::L2),
                _ => true,
            };
            if !passes {
                continue;
            }
            let item = HammingMinItem {
                internal_score,
                vec_idx,
            };
            if heap.len() < target {
                heap.push(item);
            } else if let Some(worst) = heap.peek()
                && item.internal_score.total_cmp(&worst.internal_score)
                    == std::cmp::Ordering::Greater
            {
                heap.pop();
                heap.push(item);
            } else if let Some(worst) = heap.peek()
                && item.internal_score.to_bits() == worst.internal_score.to_bits()
                && item.vec_idx < worst.vec_idx
            {
                heap.pop();
                heap.push(item);
            }
        }

        let mut hits: Vec<(u32, f32)> = heap
            .into_iter()
            .map(|it| {
                let final_score = transform.map_or(it.internal_score, |t| {
                    t.score_from_internal(it.internal_score)
                });
                (it.vec_idx, final_score)
            })
            .collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        hits.truncate(target);

        Ok((
            hits,
            FilteredSearchStats {
                strategy: FilteredPlanStrategy::ExactBruteForce,
                eligible_cardinality: eligible,
                distance_computations: dist_comps,
                one_hop_checked: 0,
                two_hop_expansions: 0,
            },
        ))
    }

    /// Executes parent-diversified nested Hamming search over packed binary child vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn search_parent_diversified(
        &self,
        query_bytes: &[u8],
        doc_ids: &[u32],
        parent_bitset: ParentBitset<'_>,
        allowed_vec_indices: Option<&RoaringBitmap>,
        params: &FilteredSearchParams,
        inner_hits_per_parent: usize,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<(Vec<ParentDiversifiedHit>, FilteredSearchStats)> {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        if query_bytes.len() != self.bytes_per_vec {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "binary query byte length mismatch: expected {}, got {}",
                    self.bytes_per_vec,
                    query_bytes.len()
                ),
            });
        }
        if doc_ids.len() != self.len() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "binary nested doc_ids length mismatch: expected {}, got {}",
                    self.len(),
                    doc_ids.len()
                ),
            });
        }
        let num_nodes = self.len();
        let limit = params.final_limit();
        let eligible =
            allowed_vec_indices.map_or(num_nodes as u64, |bm| count_in_bounds(bm, num_nodes));
        if limit == 0 || num_nodes == 0 || eligible == 0 {
            return Ok((
                Vec::new(),
                FilteredSearchStats {
                    strategy: FilteredPlanStrategy::ExactBruteForce,
                    eligible_cardinality: eligible,
                    distance_computations: 0,
                    one_hop_checked: 0,
                    two_hop_expansions: 0,
                },
            ));
        }

        let transform = params.score_transform;
        let compiled = match (transform, params.radial) {
            (Some(t), Some(r)) => Some(t.compile_radial(r)?),
            (Some(t), None) => {
                t.validate()?;
                None
            }
            (None, _) => None,
        };
        let backend = BitplaneBackend::detect();
        let mut collector = ParentDiversifiedCollector::new(limit, inner_hits_per_parent);
        let mut dist_comps = 0usize;
        let mut checked = 0usize;

        let mut visit = |vec_idx: u32| -> QuorixResult<()> {
            checked += 1;
            if checked.is_multiple_of(HAMMING_CANCEL_INTERVAL)
                && let Some(tok) = cancel
            {
                tok.check()?;
            }
            let child_doc_id = doc_ids[vec_idx as usize];
            let Some(parent_doc_id) = resolve_parent_doc(parent_bitset, child_doc_id) else {
                return Ok(());
            };
            let row = self
                .vector(vec_idx as usize)
                .expect("vec_idx checked < num_nodes");
            let dist = hamming_distance_bytes(query_bytes, row, backend) as f32;
            let internal_score = -dist;
            dist_comps += 1;
            let passes = match (compiled, transform, params.radial) {
                (Some(c), Some(t), _) => c.matches_internal_score(internal_score, t),
                (None, _, Some(r)) => r.matches_score(internal_score, DistanceMetric::L2),
                _ => true,
            };
            if passes {
                collector.insert(parent_doc_id, vec_idx, child_doc_id, dist, internal_score);
            }
            Ok(())
        };

        if let Some(bm) = allowed_vec_indices {
            for vec_idx in bm.iter() {
                if vec_idx as usize >= num_nodes {
                    break;
                }
                visit(vec_idx)?;
            }
        } else {
            for vec_idx in 0..num_nodes as u32 {
                visit(vec_idx)?;
            }
        }

        let mut hits = collector.into_sorted_hits(limit);
        if let Some(t) = transform {
            for hit in &mut hits {
                hit.best_score = t.score_from_internal(hit.best_score);
                for child in &mut hit.matched_children {
                    child.2 = t.score_from_internal(child.2);
                }
            }
        }

        Ok((
            hits,
            FilteredSearchStats {
                strategy: FilteredPlanStrategy::ExactBruteForce,
                eligible_cardinality: eligible,
                distance_computations: dist_comps,
                one_hop_checked: 0,
                two_hop_expansions: 0,
            },
        ))
    }
}

#[derive(Debug, Clone, Copy)]
struct HammingMinItem {
    internal_score: f32,
    vec_idx: u32,
}

impl PartialEq for HammingMinItem {
    fn eq(&self, other: &Self) -> bool {
        self.internal_score.to_bits() == other.internal_score.to_bits()
            && self.vec_idx == other.vec_idx
    }
}

impl Eq for HammingMinItem {}

impl PartialOrd for HammingMinItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HammingMinItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reverse order so `BinaryHeap::peek` returns the worst (lowest score, highest vec_idx).
        other
            .internal_score
            .total_cmp(&self.internal_score)
            .then_with(|| self.vec_idx.cmp(&other.vec_idx))
    }
}
