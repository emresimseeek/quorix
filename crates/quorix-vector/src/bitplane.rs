//! 4-bitplane asymmetric query quantization for 1-bit packed RaBitQ codes.
//!
//! Each rotated query coordinate `q_r[j]` is linearly quantized to an unsigned 4-bit integer
//! `q_u4[j] in 0..=15` (`q_r[j] ≈ min_val + delta * q_u4[j]`) and transposed into 4 bitplanes
//! `planes[0..4]`. Padding bits `j >= dim` in the final byte of every plane are always zero.
//!
//! Combined with a 1-bit packed RaBitQ code `c` representing signed levels `level_j = 2*c_j - 1`:
//!
//! `⟨q_r, level⟩ ≈ delta * (2 * weighted_dot - sum_q) + min_val * (2 * code_pop - dim)`
//!
//! where `weighted_dot = sum_{b=0..4} (popcount(c & planes[b]) << b)` is computed directly by
//! [`crate::simd_bitplane::dot_4bitplane_with_popcount`] with zero copies of `c`.

use crate::VectorError;
use crate::simd_bitplane::{BitplaneBackend, dot_4bitplane, dot_4bitplane_with_popcount};

/// A rotated vector quantized into 4 unsigned bitplanes (`0..=15` per coordinate).
#[derive(Debug, Clone)]
pub struct QuantizedBitplane4 {
    dim: usize,
    bytes_per_vector: usize,
    min_val: f32,
    delta: f32,
    sum_q: u32,
    planes: [Vec<u8>; 4],
}

impl QuantizedBitplane4 {
    /// Quantizes `values` linearly into 4 bitplanes (`0..=15`).
    ///
    /// Constant, zero, or non-finite spans emit all-zero bitplanes with `delta = 0.0` and
    /// `sum_q = 0`.
    pub fn from_rotated(values: &[f32]) -> Result<Self, VectorError> {
        if values.is_empty() {
            return Err(VectorError::ZeroDimension);
        }
        let dim = values.len();
        let bytes_per_vector = dim.div_ceil(8);
        let mut planes = [
            vec![0u8; bytes_per_vector],
            vec![0u8; bytes_per_vector],
            vec![0u8; bytes_per_vector],
            vec![0u8; bytes_per_vector],
        ];

        let mut min_val = values[0];
        let mut max_val = values[0];
        for &v in &values[1..] {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }

        let span = max_val - min_val;
        if !min_val.is_finite() || !max_val.is_finite() || !span.is_finite() || span <= 1.0e-20 {
            return Ok(Self {
                dim,
                bytes_per_vector,
                min_val: if min_val.is_finite() { min_val } else { 0.0 },
                delta: 0.0,
                sum_q: 0,
                planes,
            });
        }

        let delta = span / 15.0;
        let inv_delta = 1.0 / delta;
        let mut sum_q = 0u32;
        for (coord, &value) in values.iter().enumerate() {
            let q = ((value - min_val) * inv_delta).round().clamp(0.0, 15.0) as u8;
            sum_q += u32::from(q);
            let byte_idx = coord / 8;
            let bit_mask = 1u8 << (coord % 8);
            if (q & 1) != 0 {
                planes[0][byte_idx] |= bit_mask;
            }
            if (q & 2) != 0 {
                planes[1][byte_idx] |= bit_mask;
            }
            if (q & 4) != 0 {
                planes[2][byte_idx] |= bit_mask;
            }
            if (q & 8) != 0 {
                planes[3][byte_idx] |= bit_mask;
            }
        }

        Ok(Self {
            dim,
            bytes_per_vector,
            min_val,
            delta,
            sum_q,
            planes,
        })
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Packed bytes per bitplane (`dim.div_ceil(8)`).
    #[must_use]
    pub fn bytes_per_vector(&self) -> usize {
        self.bytes_per_vector
    }

    /// Linear quantization lower bound.
    #[must_use]
    pub fn min_val(&self) -> f32 {
        self.min_val
    }

    /// Linear quantization step size (`(max - min) / 15.0`).
    #[must_use]
    pub fn delta(&self) -> f32 {
        self.delta
    }

    /// Sum of quantized 4-bit coordinates `sum_j q_u4[j]`.
    #[must_use]
    pub fn sum_q(&self) -> u32 {
        self.sum_q
    }

    /// Borrows all 4 bitplane slices (`planes[0..4]`).
    #[must_use]
    pub fn planes(&self) -> [&[u8]; 4] {
        [
            self.planes[0].as_slice(),
            self.planes[1].as_slice(),
            self.planes[2].as_slice(),
            self.planes[3].as_slice(),
        ]
    }

    /// Estimates `⟨values, level(code)⟩` and returns `(dot, masked_code_popcount)`.
    ///
    /// Signed levels follow `level_j = 2 * code_bit_j - 1`. Dirty trailing padding bits in
    /// `code` (when `dim % 8 != 0`) are masked out so external slices cannot skew the result.
    #[must_use]
    pub fn dot_with_code(&self, code: &[u8], backend: BitplaneBackend) -> (f32, u32) {
        let accum = dot_4bitplane_with_popcount(code, self.planes(), backend);
        let code_pop = masked_popcount(accum.code_popcount, code, self.dim);
        let dot = self.reconstruct(accum.weighted_dot, code_pop);
        (dot, code_pop)
    }

    /// Estimates `⟨values, level(code)⟩` reusing a precomputed masked code popcount.
    #[must_use]
    pub fn dot_with_code_and_popcount(
        &self,
        code: &[u8],
        masked_code_pop: u32,
        backend: BitplaneBackend,
    ) -> f32 {
        let weighted_dot = dot_4bitplane(code, self.planes(), backend);
        self.reconstruct(weighted_dot, masked_code_pop)
    }

    #[inline]
    fn reconstruct(&self, weighted_dot: u32, masked_code_pop: u32) -> f32 {
        let q_term = 2_i64 * i64::from(weighted_dot) - i64::from(self.sum_q);
        let c_term =
            2_i64 * i64::from(masked_code_pop) - i64::try_from(self.dim).unwrap_or(i64::MAX);
        self.delta * (q_term as f32) + self.min_val * (c_term as f32)
    }
}

#[inline]
fn masked_popcount(raw_popcount: u32, code: &[u8], dim: usize) -> u32 {
    let rem = dim % 8;
    if rem == 0 {
        return raw_popcount;
    }
    let last_byte = *code.last().expect("dim > 0 guarantees non-empty code");
    let valid_mask = (1u8 << rem) - 1;
    let dirty_bits = (last_byte & !valid_mask).count_ones();
    raw_popcount.saturating_sub(dirty_bits)
}

/// Prepared query state for zero-copy 4-bitplane asymmetric 1-bit RaBitQ scoring.
#[derive(Debug, Clone)]
pub struct BitplaneQuery4 {
    dim: usize,
    backend: BitplaneBackend,
    pub(crate) q_norm_sq_centered: f32,
    pub(crate) q_norm_sq: f32,
    pub(crate) q_dot_centroid: f32,
    pub(crate) centroid_norm_sq: f32,
    query_centered: QuantizedBitplane4,
    query_raw: QuantizedBitplane4,
    centroid: QuantizedBitplane4,
}

impl BitplaneQuery4 {
    /// Builds a prepared 4-bitplane query from rotated vectors and precomputed norms.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        dim: usize,
        backend: BitplaneBackend,
        q_norm_sq_centered: f32,
        q_norm_sq: f32,
        q_dot_centroid: f32,
        centroid_norm_sq: f32,
        q_centered_rot: &[f32],
        q_raw_rot: &[f32],
        centroid_rot: &[f32],
    ) -> Result<Self, VectorError> {
        let query_centered = QuantizedBitplane4::from_rotated(q_centered_rot)?;
        let query_raw = QuantizedBitplane4::from_rotated(q_raw_rot)?;
        let centroid = QuantizedBitplane4::from_rotated(centroid_rot)?;
        Ok(Self {
            dim,
            backend,
            q_norm_sq_centered,
            q_norm_sq,
            q_dot_centroid,
            centroid_norm_sq,
            query_centered,
            query_raw,
            centroid,
        })
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Selected SIMD backend for scoring calls using this prepared query.
    #[must_use]
    pub fn backend(&self) -> BitplaneBackend {
        self.backend
    }

    /// Returns a copy configured to dispatch scoring calls with `backend`.
    #[must_use]
    pub fn with_backend(mut self, backend: BitplaneBackend) -> Self {
        self.backend = backend;
        self
    }

    /// 4-bitplane quantization of the centered rotated query `P(q - c)`.
    #[must_use]
    pub fn query_centered(&self) -> &QuantizedBitplane4 {
        &self.query_centered
    }

    /// 4-bitplane quantization of the uncentered rotated query `P(q)`.
    #[must_use]
    pub fn query_raw(&self) -> &QuantizedBitplane4 {
        &self.query_raw
    }

    /// 4-bitplane quantization of the rotated centroid `P(c)`.
    #[must_use]
    pub fn centroid(&self) -> &QuantizedBitplane4 {
        &self.centroid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_dirty_trailing_bits_and_handles_constant_vector() {
        let values: Vec<f32> = (0..13).map(|i| (i as f32 - 6.0) * 0.25).collect();
        let qp = QuantizedBitplane4::from_rotated(&values).expect("quantize");
        assert_eq!(qp.bytes_per_vector(), 2);

        let clean = [0b1010_1101u8, 0b0001_0110u8];
        let dirty = [0b1010_1101u8, 0b1111_0110u8];
        assert_eq!(
            qp.dot_with_code(&clean, BitplaneBackend::Scalar),
            qp.dot_with_code(&dirty, BitplaneBackend::Scalar)
        );
        assert_eq!(
            qp.dot_with_code(&clean, BitplaneBackend::detect()),
            qp.dot_with_code(&dirty, BitplaneBackend::detect())
        );

        let constant = QuantizedBitplane4::from_rotated(&[3.5f32; 17]).expect("constant");
        assert_eq!(constant.delta(), 0.0);
        assert_eq!(constant.sum_q(), 0);
        assert!(constant.planes().iter().all(|p| p.iter().all(|&b| b == 0)));
        let (dot, pop) = constant.dot_with_code(&[0xffu8; 3], BitplaneBackend::Scalar);
        assert_eq!(pop, 17);
        assert_eq!(dot, 3.5 * 17.0);
    }

    #[test]
    fn rejects_empty_vector() {
        assert_eq!(
            QuantizedBitplane4::from_rotated(&[]).unwrap_err(),
            VectorError::ZeroDimension
        );
    }
}
