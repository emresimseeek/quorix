//! Pure safe Rust IEEE 754 binary16 (`f16`) conversion helpers.
//!
//! The implementation uses round-to-nearest-even and preserves signed zero, infinities, and NaN
//! sign/payload information without requiring any external dependency or `unsafe` code.

/// Sign bit mask for binary16.
pub const F16_SIGN_MASK: u16 = 0x8000;
/// Exponent bit mask for binary16.
pub const F16_EXPONENT_MASK: u16 = 0x7c00;
/// Mantissa bit mask for binary16.
pub const F16_MANTISSA_MASK: u16 = 0x03ff;

/// Encodes an IEEE 754 binary32 value as IEEE 754 binary16 bits using round-to-nearest-even.
///
/// Normals, subnormals, signed zeros, infinities, and NaNs are handled explicitly. Values whose
/// magnitude overflows binary16 become signed infinities; values that underflow round to signed
/// zero or the nearest subnormal.
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;

    // Infinities and NaNs.
    if exponent == 0xff {
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        let payload = (mantissa >> 13) as u16;
        // Set the quiet-NaN bit while preserving the top payload bits.
        return sign | 0x7e00 | (payload & 0x01ff);
    }

    // Normal binary32 values (including zero, handled by exponent == 0 path below).
    if exponent == 0 {
        // Zero or binary32 subnormal (far too small to be a binary16 subnormal except zero).
        return sign;
    }

    let unbiased = exponent - 127;

    // Overflow to signed infinity.
    if unbiased > 15 {
        return sign | 0x7c00;
    }

    if unbiased >= -14 {
        // Normal binary16.
        let half_exp = unbiased + 15;
        let mut mant10 = mantissa >> 13;
        let round_bits = mantissa & 0x1fff;
        let half = 0x1000u32;
        let lsb = mant10 & 1;
        let round_up = round_bits > half || (round_bits == half && lsb == 1);
        if round_up {
            mant10 += 1;
        }
        let mut half_exp = half_exp as u32;
        if mant10 >= 0x400 {
            mant10 = 0;
            half_exp += 1;
        }
        if half_exp >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((half_exp as u16) << 10) | (mant10 as u16);
    }

    if unbiased >= -25 {
        // Subnormal binary16 (the -25 case can round up to the smallest subnormal).
        let shift = (-1 - unbiased) as u32; // 14..=24
        let full = (1u32 << 23) | mantissa;
        let mut quotient = full >> shift;
        let remainder = full & ((1u32 << shift) - 1);
        let half_remainder = 1u32 << (shift - 1);
        let round_up =
            remainder > half_remainder || (remainder == half_remainder && (quotient & 1) == 1);
        if round_up {
            quotient += 1;
        }
        // quotient may carry into the smallest normal encoding (0x0400), which is valid.
        return sign | (quotient as u16);
    }

    // Underflow to signed zero.
    sign
}

/// Decodes IEEE 754 binary16 bits into an IEEE 754 binary32 value.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x03ff) as u32;

    if exponent == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        // Normalize binary16 subnormal.
        let mut m = mantissa;
        let mut exp = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            exp -= 1;
        }
        m &= 0x03ff;
        let f_exp = (exp + 127) as u32;
        return f32::from_bits(sign | (f_exp << 23) | (m << 13));
    }

    if exponent == 0x1f {
        if mantissa == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (mantissa << 13));
    }

    let f_exp = exponent + 112; // 127 - 15
    f32::from_bits(sign | (f_exp << 23) | (mantissa << 13))
}

/// Returns whether binary16 bits encode a NaN.
#[must_use]
pub fn f16_is_nan(bits: u16) -> bool {
    (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0
}

/// Returns whether binary16 bits encode an infinity.
#[must_use]
pub fn f16_is_infinite(bits: u16) -> bool {
    (bits & 0x7fff) == 0x7c00
}

#[cfg(test)]
mod tests {
    use super::{f16_bits_to_f32, f16_is_infinite, f16_is_nan, f32_to_f16_bits};

    #[test]
    fn round_trips_special_values_and_subnormals() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());

        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert!(f16_is_infinite(0x7c00));
        assert!(f16_bits_to_f32(0x7c00).is_infinite());
        assert!(f16_bits_to_f32(0xfc00).is_sign_negative());

        let nan_bits = f32_to_f16_bits(f32::NAN);
        assert!(f16_is_nan(nan_bits));
        assert!(f16_bits_to_f32(nan_bits).is_nan());
        let neg_nan = f32_to_f16_bits(-f32::NAN);
        assert!(f16_is_nan(neg_nan));
        assert!(f16_bits_to_f32(neg_nan).is_nan());
        assert!(f16_bits_to_f32(0x7e01).is_nan());

        const MIN_SUBNORMAL: f32 = f32::from_bits(0x3380_0000); // 2^-24
        // Smallest positive subnormal is 2^-24.
        assert_eq!(f16_bits_to_f32(0x0001), MIN_SUBNORMAL);
        assert_eq!(f32_to_f16_bits(MIN_SUBNORMAL), 0x0001);
        // Largest subnormal: 1023 * 2^-24.
        let largest_sub = f16_bits_to_f32(0x03ff);
        assert_eq!(largest_sub, 1023.0 * MIN_SUBNORMAL);
        assert_eq!(f32_to_f16_bits(largest_sub), 0x03ff);
        // Rounding the largest subnormal plus half an ulp carries to 0x0400.
        assert_eq!(f32_to_f16_bits(1024.0 * MIN_SUBNORMAL), 0x0400);
        // Half of the smallest subnormal ties to even zero; just above rounds up.
        assert_eq!(f32_to_f16_bits(MIN_SUBNORMAL * 0.5), 0x0000);
        assert_eq!(f32_to_f16_bits(MIN_SUBNORMAL * 0.500_1), 0x0001);

        // Normal values.
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xc000), -2.0);
        // Overflow to infinity.
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(-1.0e9), 0xfc00);
        // Underflow to signed zero.
        assert_eq!(f32_to_f16_bits(1.0e-20), 0x0000);
        assert_eq!(f32_to_f16_bits(-1.0e-20), 0x8000);
    }

    #[test]
    fn decode_encode_is_identity_for_all_finite_f16_patterns() {
        // Fast under normal builds; under Miri we still keep the list small to keep tests snappy.
        let step = if cfg!(miri) { 257 } else { 1 };
        let mut bits: u32 = 0;
        while bits <= 0xffff {
            let h = bits as u16;
            if !f16_is_nan(h) {
                let roundtrip = f32_to_f16_bits(f16_bits_to_f32(h));
                assert_eq!(roundtrip, h, "mismatch for f16 bits {h:#06x}");
            }
            bits += step;
        }
    }
}
