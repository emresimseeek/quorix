//! Quantized positive float weight codecs (`SPARSE_WEIGHT`) for `sparse_vector` / `rank_features`
//! / `neural_sparse` posting lists.
//!
//! Supported quantization modes:
//! - [`SparseWeightQuant::Byte1`]: Unsigned 8-bit log2-quantized positive float covering
//!   `[2^-12, 2^14]` (`~0.000244` to `16384.0`) with `< 3.7%` max relative rounding error across
//!   8 orders of magnitude. Strictly monotonic in `u8` integer order.
//! - [`SparseWeightQuant::Byte2`]: Positive IEEE-754 binary16 (FP16) bit pattern in
//!   `0x0001..=0x7BFF` covering `[5.96e-8, 65504.0]` with `~0.05%` max relative error. Strictly
//!   monotonic in `u16` integer order.
//!
//! Because both encodings are strictly monotonic with respect to their unsigned integer code,
//! recording `Impact::new(max_code, 0)` in [`crate::postings::ImpactFrontier`] yields an exact,
//! zero-wire-change Pareto upper bound for L0 and L1 Block-Max WAND skip-lists.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use core::fmt;

use quorix_common::{QuorixError, QuorixResult};

/// Minimum log2 exponent represented by [`SparseWeightQuant::Byte1`] (`2^-12 ≈ 0.00024414`).
pub const BYTE1_LOG2_MIN: f32 = -12.0;

/// Maximum log2 exponent represented by [`SparseWeightQuant::Byte1`] (`2^14 = 16384.0`).
pub const BYTE1_LOG2_MAX: f32 = 14.0;

/// Span of the log2 range for [`SparseWeightQuant::Byte1`].
const BYTE1_LOG2_SPAN: f32 = BYTE1_LOG2_MAX - BYTE1_LOG2_MIN;

/// Step size in log2 space per quantization bucket for [`SparseWeightQuant::Byte1`].
const BYTE1_LOG2_STEP: f32 = BYTE1_LOG2_SPAN / 255.0;

/// Smallest positive non-zero IEEE-754 binary16 (FP16) subnormal code (`2^-24 ≈ 5.9604645e-8`).
pub const FP16_MIN_POS_CODE: u16 = 0x0001;

/// Largest finite positive IEEE-754 binary16 (FP16) code (`65504.0`).
pub const FP16_MAX_FINITE_CODE: u16 = 0x7BFF;

/// Block container tag for 1B/2B quantized positive float weight posting blocks.
pub const BLOCK_TAG_SPARSE_WEIGHT: u8 = 0b01;

/// `SPARSE_WEIGHT` block header flag indicating 1-byte (`u8`) quantized weights.
pub const SPARSE_WEIGHT_FLAG_BYTE1: u8 = 0x04;

/// `SPARSE_WEIGHT` block header flag indicating 2-byte (`u16` FP16) quantized weights.
pub const SPARSE_WEIGHT_FLAG_BYTE2: u8 = 0x08;

/// Term container mode for 1-byte quantized `SPARSE_WEIGHT` postings lists.
pub const CONTAINER_MODE_SPARSE_WEIGHT_1B: u8 = 2;

/// Term container mode for 2-byte quantized `SPARSE_WEIGHT` postings lists.
pub const CONTAINER_MODE_SPARSE_WEIGHT_2B: u8 = 3;

/// Quantization width for `SPARSE_WEIGHT` posting blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SparseWeightQuant {
    /// 1-byte (`u8`) unsigned log2-quantized positive float (`[2^-12, 2^14]`).
    Byte1,
    /// 2-byte (`u16`) positive IEEE-754 binary16 (FP16) float (`[5.96e-8, 65504.0]`).
    #[default]
    Byte2,
}

impl SparseWeightQuant {
    /// Number of bytes per quantized weight entry.
    #[must_use]
    #[inline]
    pub const fn bytes_per_weight(self) -> usize {
        match self {
            Self::Byte1 => 1,
            Self::Byte2 => 2,
        }
    }

    /// Corresponding `.qseg` Section 2 `TermPostingMeta::container_mode`.
    #[must_use]
    #[inline]
    pub const fn container_mode(self) -> u8 {
        match self {
            Self::Byte1 => CONTAINER_MODE_SPARSE_WEIGHT_1B,
            Self::Byte2 => CONTAINER_MODE_SPARSE_WEIGHT_2B,
        }
    }

    /// Corresponding `SPARSE_WEIGHT` block header flag bit.
    #[must_use]
    #[inline]
    pub const fn header_flag(self) -> u8 {
        match self {
            Self::Byte1 => SPARSE_WEIGHT_FLAG_BYTE1,
            Self::Byte2 => SPARSE_WEIGHT_FLAG_BYTE2,
        }
    }

    /// Recovers the quantization mode from a `TermPostingMeta::container_mode`, if sparse.
    #[must_use]
    #[inline]
    pub const fn from_container_mode(mode: u8) -> Option<Self> {
        match mode {
            CONTAINER_MODE_SPARSE_WEIGHT_1B => Some(Self::Byte1),
            CONTAINER_MODE_SPARSE_WEIGHT_2B => Some(Self::Byte2),
            _ => None,
        }
    }

    /// Validates and quantizes a positive finite `f32` weight to a monotonic `u32` code.
    #[inline]
    pub fn quantize_code(self, weight: f32) -> QuorixResult<u32> {
        validate_sparse_weight(weight)?;
        Ok(match self {
            Self::Byte1 => u32::from(quantize_weight_u8(weight)),
            Self::Byte2 => u32::from(quantize_weight_f16(weight)),
        })
    }

    /// Dequantizes a previously encoded monotonic `u32` code back to a positive `f32`.
    #[must_use]
    #[inline]
    pub fn dequantize_code(self, code: u32) -> f32 {
        match self {
            Self::Byte1 => dequantize_weight_u8(code.min(u32::from(u8::MAX)) as u8),
            Self::Byte2 => {
                let c = code.clamp(
                    u32::from(FP16_MIN_POS_CODE),
                    u32::from(FP16_MAX_FINITE_CODE),
                );
                dequantize_weight_f16(c as u16)
            }
        }
    }

    /// Encodes a slice of validated quantized codes into `out` (little-endian for `Byte2`).
    pub fn encode_codes(self, codes: &[u32], out: &mut Vec<u8>) {
        match self {
            Self::Byte1 => {
                out.reserve(codes.len());
                for &code in codes {
                    out.push(code.min(u32::from(u8::MAX)) as u8);
                }
            }
            Self::Byte2 => {
                out.reserve(codes.len() * 2);
                for &code in codes {
                    out.extend_from_slice(&(code as u16).to_le_bytes());
                }
            }
        }
    }

    /// Decodes `count` quantized codes from `src` into `out` (up to `out.len()`).
    pub fn decode_codes(
        self,
        src: &[u8],
        count: usize,
        out: &mut [u32],
    ) -> Result<(), SparseWeightError> {
        let bpw = self.bytes_per_weight();
        let needed = count
            .checked_mul(bpw)
            .ok_or(SparseWeightError::UnexpectedEof)?;
        if src.len() < needed {
            return Err(SparseWeightError::UnexpectedEof);
        }
        if out.len() < count {
            return Err(SparseWeightError::OutputTooSmall {
                needed: count,
                available: out.len(),
            });
        }
        match self {
            Self::Byte1 => {
                for i in 0..count {
                    out[i] = u32::from(src[i]);
                }
            }
            Self::Byte2 => {
                for i in 0..count {
                    let lo = src[i * 2];
                    let hi = src[i * 2 + 1];
                    out[i] = u32::from(u16::from_le_bytes([lo, hi]));
                }
            }
        }
        Ok(())
    }

    /// Decodes `count` quantized codes from `src` directly into positive `f32` weights.
    pub fn decode_weights(
        self,
        src: &[u8],
        count: usize,
        out: &mut [f32],
    ) -> Result<(), SparseWeightError> {
        let bpw = self.bytes_per_weight();
        let needed = count
            .checked_mul(bpw)
            .ok_or(SparseWeightError::UnexpectedEof)?;
        if src.len() < needed {
            return Err(SparseWeightError::UnexpectedEof);
        }
        if out.len() < count {
            return Err(SparseWeightError::OutputTooSmall {
                needed: count,
                available: out.len(),
            });
        }
        match self {
            Self::Byte1 => {
                for i in 0..count {
                    out[i] = dequantize_weight_u8(src[i]);
                }
            }
            Self::Byte2 => {
                for i in 0..count {
                    let code = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                    out[i] = dequantize_weight_f16(code);
                }
            }
        }
        Ok(())
    }
}

/// Errors produced by `SPARSE_WEIGHT` validation or decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseWeightError {
    /// Input weight was non-positive, NaN, or infinite.
    InvalidWeight {
        /// Human-readable reason.
        reason: String,
    },
    /// Input slice was shorter than required for the encoded weight count.
    UnexpectedEof,
    /// Caller output buffer had fewer slots than `count`.
    OutputTooSmall {
        /// Number of slots required.
        needed: usize,
        /// Number of slots supplied.
        available: usize,
    },
}

impl fmt::Display for SparseWeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWeight { reason } => write!(f, "invalid sparse weight: {reason}"),
            Self::UnexpectedEof => f.write_str("unexpected EOF while decoding sparse weights"),
            Self::OutputTooSmall { needed, available } => write!(
                f,
                "sparse weight output buffer too small: need {needed}, got {available}"
            ),
        }
    }
}

impl std::error::Error for SparseWeightError {}

impl From<SparseWeightError> for QuorixError {
    fn from(err: SparseWeightError) -> Self {
        match err {
            SparseWeightError::InvalidWeight { reason } => Self::IllegalArgument { reason },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Validates that a sparse feature / neural_sparse weight is finite and strictly positive (`> 0.0`).
#[inline]
pub fn validate_sparse_weight(weight: f32) -> QuorixResult<f32> {
    if !weight.is_finite() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("sparse weight must be finite, got [{weight}]"),
        });
    }
    if weight <= 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("sparse weight must be strictly positive (> 0.0), got [{weight}]"),
        });
    }
    Ok(weight)
}

/// Largest feature code: the code of `f32::MAX`.
pub const FEATURE_MAX_CODE: u32 = 0x7F7F_FFFF >> 15;

/// Encodes a positive feature value as stored by a Lucene `FeatureField`: the float bits shifted
/// right by 15, which keeps the exponent and eight mantissa bits. The code is at least `1` and is
/// monotonic in `weight`.
#[must_use]
#[inline]
pub fn encode_feature_code(weight: f32) -> u32 {
    (weight.to_bits() >> 15).clamp(1, FEATURE_MAX_CODE)
}

/// Decodes a feature code back to the (reduced precision) value it stands for.
#[must_use]
#[inline]
pub fn decode_feature_code(code: u32) -> f32 {
    if code > FEATURE_MAX_CODE {
        f32::MAX
    } else {
        f32::from_bits(code << 15)
    }
}

/// Quantizes a strictly positive finite `f32` into an unsigned 8-bit log2 code (`0..=255`).
///
/// Strictly monotonic non-decreasing in `weight`. Values below `2^-12` clamp to `0`; values above
/// `2^14` clamp to `255`.
#[must_use]
#[inline]
pub fn quantize_weight_u8(weight: f32) -> u8 {
    let clamped = weight.max(f32::MIN_POSITIVE);
    let lg = clamped.log2().clamp(BYTE1_LOG2_MIN, BYTE1_LOG2_MAX);
    let scaled = ((lg - BYTE1_LOG2_MIN) / BYTE1_LOG2_STEP).round();
    scaled.clamp(0.0, 255.0) as u8
}

/// Dequantizes an unsigned 8-bit log2 code (`0..=255`) back to a positive `f32`.
///
/// Strictly monotonic increasing in `code`.
#[must_use]
#[inline]
pub fn dequantize_weight_u8(code: u8) -> f32 {
    let lg = BYTE1_LOG2_MIN + (f32::from(code) * BYTE1_LOG2_STEP);
    lg.exp2()
}

/// Quantizes a strictly positive finite `f32` into a positive IEEE-754 binary16 (FP16) bit
/// pattern in `0x0001..=0x7BFF` (round-to-nearest-even).
///
/// Because FP16 shares IEEE-754 sign/exponent/mantissa ordering, the returned `u16` is strictly
/// monotonic non-decreasing in `weight`.
#[must_use]
#[inline]
pub fn quantize_weight_f16(weight: f32) -> u16 {
    let bits = weight.to_bits();
    // Extract positive magnitude (caller validates > 0 and finite).
    let abs_bits = bits & 0x7FFF_FFFF;
    let exp = ((abs_bits >> 23) & 0xFF) as i32;
    let mant = abs_bits & 0x007F_FFFF;

    // Re-bias exponent from f32 (127) to f16 (15).
    let f16_exp = exp - 127 + 15;

    if f16_exp >= 31 {
        return FP16_MAX_FINITE_CODE;
    }

    if f16_exp <= 0 {
        // Subnormal or underflow to minimum positive subnormal (never zero).
        let shift = 14 - f16_exp; // shift applied to (1 << 23 | mant)
        if shift > 24 {
            return FP16_MIN_POS_CODE;
        }
        let sig = mant | 0x0080_0000;
        let round_bit = 1_u32 << (shift - 1);
        let rounded = (sig + round_bit) >> shift;
        let code = rounded.clamp(
            u32::from(FP16_MIN_POS_CODE),
            u32::from(FP16_MAX_FINITE_CODE),
        );
        return code as u16;
    }

    // Normal FP16 number with round-to-nearest-even on the discarded 13 bits.
    let lsb = (mant >> 13) & 1;
    let round = mant + 0x0FFF + lsb;
    let mut out_exp = f16_exp as u32;
    let mut out_mant = round >> 13;
    if out_mant >= 0x0400 {
        out_mant = 0;
        out_exp += 1;
        if out_exp >= 31 {
            return FP16_MAX_FINITE_CODE;
        }
    }
    let code = (out_exp << 10) | out_mant;
    code.clamp(
        u32::from(FP16_MIN_POS_CODE),
        u32::from(FP16_MAX_FINITE_CODE),
    ) as u16
}

/// Dequantizes a positive IEEE-754 binary16 (FP16) bit pattern back to `f32`.
///
/// Strictly monotonic increasing on `0x0001..=0x7BFF`.
#[must_use]
#[inline]
pub fn dequantize_weight_f16(code: u16) -> f32 {
    let bits = u32::from(code & 0x7FFF);
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;

    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        // Subnormal: mant * 2^-24
        return (mant as f32) * (1.0 / 16_777_216.0);
    }
    if exp == 31 {
        return f32::from_bits(0x7F7F_FFFF); // clamp to finite max
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    let f32_mant = mant << 13;
    f32::from_bits(f32_exp | f32_mant)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte1_quantization_monotonic_and_accurate() {
        let mut prev = 0.0_f32;
        for code in 0..=u8::MAX {
            let w = dequantize_weight_u8(code);
            assert!(w > 0.0 && w.is_finite());
            assert!(w > prev, "byte1 dequantize must be strictly increasing");
            let round = quantize_weight_u8(w);
            assert_eq!(round, code, "byte1 round-trip failed for code {code}");
            prev = w;
        }

        // Typical SPLADE / neural_sparse weights have < 4% relative error.
        for &w in &[0.01_f32, 0.1, 0.5, 1.0, 2.5, 10.0, 123.4, 1000.0] {
            let code = quantize_weight_u8(w);
            let dq = dequantize_weight_u8(code);
            let rel_err = (dq - w).abs() / w;
            assert!(
                rel_err < 0.04,
                "byte1 rel_err={rel_err} too large for w={w}, dq={dq}"
            );
        }
    }

    #[test]
    fn byte2_fp16_quantization_monotonic_and_accurate() {
        let mut prev = 0.0_f32;
        for code in FP16_MIN_POS_CODE..=FP16_MAX_FINITE_CODE {
            let w = dequantize_weight_f16(code);
            assert!(w > 0.0 && w.is_finite());
            assert!(w > prev, "fp16 dequantize must be strictly increasing");
            prev = w;
        }

        // High precision across wide positive range (< 0.1% relative error).
        for &w in &[0.001_f32, 0.05, 0.5, 1.0, 2.75, 10.125, 250.0, 10000.0] {
            let code = quantize_weight_f16(w);
            let dq = dequantize_weight_f16(code);
            let rel_err = (dq - w).abs() / w;
            assert!(
                rel_err < 0.001,
                "fp16 rel_err={rel_err} too large for w={w}, dq={dq}"
            );
        }

        // Verify exact round-trip for monotonicity of quantize on sorted values.
        let vals = [1e-7_f32, 1e-4, 0.01, 0.1, 0.5, 1.0, 3.25, 100.0, 50_000.0];
        let mut prev_code = 0_u16;
        for &v in &vals {
            let c = quantize_weight_f16(v);
            assert!(c >= prev_code);
            assert!(c >= FP16_MIN_POS_CODE);
            assert!(c <= FP16_MAX_FINITE_CODE);
            prev_code = c;
        }
    }

    #[test]
    fn rejects_non_positive_nan_and_inf() {
        for bad in [
            0.0_f32,
            -0.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(matches!(
                validate_sparse_weight(bad),
                Err(QuorixError::IllegalArgument { .. })
            ));
            assert!(matches!(
                SparseWeightQuant::Byte1.quantize_code(bad),
                Err(QuorixError::IllegalArgument { .. })
            ));
            assert!(matches!(
                SparseWeightQuant::Byte2.quantize_code(bad),
                Err(QuorixError::IllegalArgument { .. })
            ));
        }
    }
}
