//! Async batched FP32 Stage-2 rescorer backed exclusively by `RandomReadWrite::read_batch`.
//!
//! Fetches cold raw FP32 vectors via pooled 4KB-aligned [`AlignedBuf`] buffers without ever
//! touching or faulting an `mmap` mapping.

use std::sync::Arc;

use quorix_common::{CancellationToken, QuorixError, QuorixResult};
use quorix_storage::{AlignedBuf, AlignedBufPool, PAGE_SIZE, RandomReadWrite};

use crate::DistanceMetric;
use crate::hnsw::filtered::RadialConstraint;
use crate::scoring::{KnnSpaceType, ScoreTransform, validate_non_zero_f32};
use crate::simd_exact::{
    ExactSimdBackend, cosine_similarity_f32_simd, dot_f32_simd, l2_squared_f32_simd,
};

/// Telemetry returned by [`AsyncFp32Rescorer::rescore_candidates`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RescoreStats {
    /// Number of `RandomReadWrite::read_batch` invocations executed.
    pub batch_calls: usize,
    /// Number of raw FP32 candidate vectors fetched and rescored.
    pub vectors_fetched: usize,
    /// Total aligned bytes requested across the batch.
    pub bytes_read: usize,
}

/// Stage-2 exact FP32 rescorer fetching raw vectors via `RandomReadWrite::read_batch`.
pub struct AsyncFp32Rescorer<'a, F: RandomReadWrite> {
    file: &'a F,
    pool: &'a Arc<AlignedBufPool>,
    fp32_base_offset: u64,
    dim: usize,
}

impl<'a, F: RandomReadWrite> AsyncFp32Rescorer<'a, F> {
    /// Creates a rescorer targeting contiguous LE `f32` vectors starting at `fp32_base_offset`.
    #[must_use]
    pub const fn new(
        file: &'a F,
        pool: &'a Arc<AlignedBufPool>,
        fp32_base_offset: u64,
        dim: usize,
    ) -> Self {
        Self {
            file,
            pool,
            fp32_base_offset,
            dim,
        }
    }

    /// Fetches all `candidates` in a single `read_batch` call, scores them in exact FP32 SIMD,
    /// and returns the top `k` sorted by descending score (ties broken by ascending node ID).
    pub async fn rescore_candidates(
        &self,
        query: &[f32],
        candidates: &[(u32, f32)],
        k: usize,
        metric: DistanceMetric,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<(Vec<(u32, f32)>, RescoreStats)> {
        self.rescore_candidates_radial(query, candidates, k, metric, None, cancel)
            .await
    }

    /// Fetches all `candidates` in a single `read_batch` call, scores them in exact FP32 SIMD,
    /// applies an optional [`RadialConstraint`], and returns up to `k` hits sorted by descending
    /// score (ties broken by ascending node ID).
    pub async fn rescore_candidates_radial(
        &self,
        query: &[f32],
        candidates: &[(u32, f32)],
        k: usize,
        metric: DistanceMetric,
        radial: Option<RadialConstraint>,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<(Vec<(u32, f32)>, RescoreStats)> {
        self.rescore_candidates_with_transform(query, candidates, k, metric, radial, None, cancel)
            .await
    }

    /// Fetches all `candidates` in a single `read_batch` call, scores them in exact FP32 SIMD,
    /// evaluates an optional engine-aware [`RadialConstraint`], translates final scores at most
    /// once via `transform`, and returns up to `k` hits sorted descending.
    #[allow(clippy::too_many_arguments)]
    pub async fn rescore_candidates_with_transform(
        &self,
        query: &[f32],
        candidates: &[(u32, f32)],
        k: usize,
        metric: DistanceMetric,
        radial: Option<RadialConstraint>,
        transform: Option<ScoreTransform>,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<(Vec<(u32, f32)>, RescoreStats)> {
        if let Some(token) = cancel {
            token.check()?;
        }
        if query.len() != self.dim {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "rescore query dim mismatch: expected {}, got {}",
                    self.dim,
                    query.len()
                ),
            });
        }
        let compiled = match transform {
            Some(t) => {
                t.validate()?;
                if t.internal_metric() != Some(metric) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "score_transform space type [{}] does not match vector index metric [{metric:?}]",
                            t.space_type.as_str()
                        ),
                    });
                }
                if t.space_type == KnnSpaceType::CosineSimil {
                    validate_non_zero_f32(query, "query")?;
                }
                match radial {
                    Some(r) => Some(t.compile_radial(r)?),
                    None => None,
                }
            }
            None => None,
        };
        if k == 0 || candidates.is_empty() {
            return Ok((Vec::new(), RescoreStats::default()));
        }

        let vec_bytes = self.dim * 4;
        let page_mask = !((PAGE_SIZE as u64) - 1);
        let mut ops: Vec<(u64, usize, AlignedBuf)> = Vec::with_capacity(candidates.len());
        let mut intra_offsets = Vec::with_capacity(candidates.len());
        let mut total_bytes = 0usize;

        for &(vec_idx, _) in candidates {
            let byte_offset = self
                .fp32_base_offset
                .checked_add(u64::from(vec_idx) * (vec_bytes as u64))
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "FP32 rescore byte offset overflow".to_owned(),
                })?;
            let aligned_offset = byte_offset & page_mask;
            let intra = (byte_offset - aligned_offset) as usize;
            let read_len = (intra + vec_bytes).next_multiple_of(PAGE_SIZE);
            let buf = self.pool.acquire(read_len);
            ops.push((aligned_offset, read_len, buf));
            intra_offsets.push(intra);
            total_bytes += read_len;
        }

        let results = self.file.read_batch(ops).await;
        if let Some(token) = cancel {
            token.check()?;
        }

        let backend = ExactSimdBackend::detect();
        let mut scratch = vec![0.0f32; self.dim];
        let mut scored = Vec::with_capacity(candidates.len());

        for ((&(vec_idx, _), &intra), (read_res, buf)) in
            candidates.iter().zip(intra_offsets.iter()).zip(results)
        {
            let got = read_res?;
            if got < intra + vec_bytes {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "short FP32 rescore read for vec_idx={vec_idx}: expected {} bytes, got {got}",
                        intra + vec_bytes
                    ),
                    caused_by: None,
                });
            }
            let slice = &buf.as_slice()[intra..intra + vec_bytes];
            let (chunks, _) = slice.as_chunks::<4>();
            for (dst, src) in scratch.iter_mut().zip(chunks.iter()) {
                *dst = f32::from_le_bytes(*src);
            }
            let exact_score = match metric {
                DistanceMetric::L2 => -l2_squared_f32_simd(query, &scratch, backend),
                DistanceMetric::InnerProduct => dot_f32_simd(query, &scratch, backend),
                DistanceMetric::Cosine => cosine_similarity_f32_simd(query, &scratch, backend),
            };
            let passes = match (compiled, transform, radial) {
                (Some(c), Some(t), _) => c.matches_internal_score(exact_score, t),
                (None, _, Some(r)) => r.matches_score(exact_score, metric),
                _ => true,
            };
            if passes {
                scored.push((vec_idx, exact_score));
            }
            drop(buf);
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        if let Some(t) = transform {
            for &mut (_, ref mut s) in &mut scored {
                *s = t.score_from_internal(*s);
            }
        }

        Ok((
            scored,
            RescoreStats {
                batch_calls: 1,
                vectors_fetched: candidates.len(),
                bytes_read: total_bytes,
            },
        ))
    }
}
