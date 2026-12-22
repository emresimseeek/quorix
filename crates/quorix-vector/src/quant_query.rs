//! Safe 8-bit asymmetric query quantization for 2-bit/4-bit RaBitQ and SQ8 SIMD kernels.

use crate::VectorError;
use crate::simd_dot::QuantDotAccum;

/// Linearly quantized `u8` (`0..=255`) representation of a rotated query vector.
#[derive(Debug, Clone)]
pub struct QuantizedQueryU8 {
    dim: usize,
    min_val: f32,
    delta: f32,
    sum_q: u64,
    values: Vec<u8>,
}

impl QuantizedQueryU8 {
    /// Quantizes `values` linearly into `0..=255`.
    ///
    /// Constant, zero, or non-finite inputs produce all-zero bytes with `delta = 0.0` and
    /// `sum_q = 0`.
    pub fn from_rotated(values: &[f32]) -> Result<Self, VectorError> {
        if values.is_empty() {
            return Err(VectorError::ZeroDimension);
        }
        let dim = values.len();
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
                min_val: if min_val.is_finite() { min_val } else { 0.0 },
                delta: 0.0,
                sum_q: 0,
                values: vec![0u8; dim],
            });
        }

        let delta = span / 255.0;
        let inv_delta = 1.0 / delta;
        let mut quantized = Vec::with_capacity(dim);
        let mut sum_q = 0u64;
        for &v in values {
            let q = ((v - min_val) * inv_delta).round().clamp(0.0, 255.0) as u8;
            sum_q += u64::from(q);
            quantized.push(q);
        }
        Ok(Self {
            dim,
            min_val,
            delta,
            sum_q,
            values: quantized,
        })
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Quantized lower bound.
    #[must_use]
    pub fn min_val(&self) -> f32 {
        self.min_val
    }

    /// Quantization step `(max - min) / 255.0`.
    #[must_use]
    pub fn delta(&self) -> f32 {
        self.delta
    }

    /// Exact sum of quantized query bytes `sum_j q_u8[j]`.
    #[must_use]
    pub fn sum_q(&self) -> u64 {
        self.sum_q
    }

    /// Quantized query byte slice (`len == dim`).
    #[must_use]
    pub fn values(&self) -> &[u8] {
        &self.values
    }

    /// Exact linear dot reconstruction for `k`-bit RaBitQ signed odd levels `2*c - (levels - 1)`.
    #[must_use]
    pub fn reconstruct_rabitq_dot(&self, accum: QuantDotAccum, levels: usize) -> f32 {
        let bias = (levels - 1) as i128;
        let q_term = 2 * i128::from(accum.dot) - bias * i128::from(self.sum_q);
        let c_term = 2 * i128::from(accum.sum_a) - bias * (self.dim as i128);
        self.delta * (q_term as f32) + self.min_val * (c_term as f32)
    }

    /// Exact linear dot reconstruction for biased SQ8 codes `code = level + 128`.
    #[must_use]
    pub fn reconstruct_sq8_dot(&self, accum: QuantDotAccum) -> f32 {
        let q_term = i128::from(accum.dot) - 128 * i128::from(self.sum_q);
        let c_term = i128::from(accum.sum_a) - 128 * (self.dim as i128);
        self.delta * (q_term as f32) + self.min_val * (c_term as f32)
    }
}
