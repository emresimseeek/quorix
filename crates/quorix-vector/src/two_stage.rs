//! Two-stage 4-bit RaBitQ store: 1-bit MSB `VPOPCNTDQ`/AVX2/NEON pre-screen + 4-bit refinement.
//!
//! Each 4-bit RaBitQ code `level_index in 0..=15` decomposes exactly into its sign MSB and 3-bit
//! residual:
//!
//! `level_4bit = 2 * level_index - 15 = 8 * (2 * msb - 1) + (2 * rem3 - 7)`
//!
//! Stage 1 scans only the packed 1-bit MSB codes using [`crate::simd_bitplane`] (`4-bitplane`),
//! keeping the top `prescreen_k` candidates. Stage 2 refines ONLY those candidates using the
//! full 4-bit packed codes via [`crate::simd_dot`] (`VNNI`/`VPMADDUBSW`/`UDOT`).

use crate::rabitq::{RaBitQBits, RaBitQFactors, RaBitQStore};
use crate::simd_bitplane::BitplaneBackend;
use crate::simd_dot::SimdDotBackend;
use crate::{DistanceMetric, VectorError, validate_flat_len};

/// Exact decomposition of a 4-bit RaBitQ level index (`0..=15`) into `(msb, rem3)`.
///
/// Satisfies `2 * level_index - 15 == 8 * (2 * msb as i32 - 1) + (2 * rem3 as i32 - 7)`.
#[must_use]
pub const fn decompose_4bit_level(level_index: u8) -> (bool, u8) {
    let idx = level_index & 0x0f;
    ((idx >> 3) != 0, idx & 0x07)
}

/// 4-bit RaBitQ store paired with an extracted 1-bit MSB sign plane for fast two-stage search.
#[derive(Debug, Clone)]
pub struct TwoStageRaBitQ4Store {
    inner_4bit: RaBitQStore,
    msb_1bit: RaBitQStore,
}

impl TwoStageRaBitQ4Store {
    /// Fits the centroid on up to the first `10_000` vectors and builds both the 4-bit store and
    /// its exact 1-bit MSB pre-screen store sharing the same rotator.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, VectorError> {
        let _ = validate_flat_len(flat, dim)?;
        let inner_4bit =
            RaBitQStore::build_from_flat(flat, dim, RaBitQBits::Four, block_size, seed)?;
        let mut msb_1bit = RaBitQStore::new(inner_4bit.rotator().clone(), RaBitQBits::One);
        msb_1bit.encode_batch(flat.chunks_exact(dim))?;
        Ok(Self {
            inner_4bit,
            msb_1bit,
        })
    }

    /// Underlying 4-bit RaBitQ store used for Stage 2 refinement.
    #[must_use]
    pub fn store_4bit(&self) -> &RaBitQStore {
        &self.inner_4bit
    }

    /// Extracted 1-bit sign store used for Stage 1 pre-screening.
    #[must_use]
    pub fn store_1bit(&self) -> &RaBitQStore {
        &self.msb_1bit
    }

    /// Number of stored vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner_4bit.len()
    }

    /// Returns whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner_4bit.is_empty()
    }

    /// Parallel SoA 4-bit factors.
    #[must_use]
    pub fn factors_4bit(&self) -> &[RaBitQFactors] {
        self.inner_4bit.factors()
    }

    /// Executes two-stage search: 1-bit 4-bitplane pre-screen to `prescreen_k`, then 4-bit SIMD
    /// refinement to top `k`.
    pub fn search_two_stage(
        &self,
        query: &[f32],
        k: usize,
        prescreen_k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        self.search_two_stage_with_backends(
            query,
            k,
            prescreen_k,
            metric,
            BitplaneBackend::detect(),
            SimdDotBackend::detect(),
        )
    }

    /// Executes two-stage search with explicit Stage 1 and Stage 2 SIMD backends.
    pub fn search_two_stage_with_backends(
        &self,
        query: &[f32],
        k: usize,
        prescreen_k: usize,
        metric: DistanceMetric,
        stage1_backend: BitplaneBackend,
        stage2_backend: SimdDotBackend,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        let stage1_limit = prescreen_k.max(k).min(self.len());
        let candidates = self.msb_1bit.search_top_k_bitplane4_with_backend(
            query,
            stage1_limit,
            metric,
            stage1_backend,
        )?;
        let prepared_4bit = self
            .inner_4bit
            .prepare_query_simd_with_backend(query, stage2_backend)?;

        let mut refined: Vec<(usize, f32)> = candidates
            .into_iter()
            .map(|(idx, _)| (idx, self.inner_4bit.score_simd(&prepared_4bit, idx, metric)))
            .collect();
        refined.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        refined.truncate(k);
        Ok(refined)
    }
}
