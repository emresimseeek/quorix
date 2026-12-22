//! Exact Lucene 10 `SmallFloat` 1-byte length norm codec.
//!
//! Mirrors Lucene's `SmallFloat.intToByte4` / `SmallFloat.byte4ToInt` encoding:
//! - Values `0..=23` are encoded exactly (`NUM_FREE_VALUES = 24`).
//! - Values `24..=i32::MAX` use a 3-bit mantissa and 5-bit shifted exponent (clamping inputs
//!   above `i32::MAX` to byte `255` = `2_013_265_944`).

/// Maximum value returned by Lucene `SmallFloat.longToInt4(i32::MAX)`.
pub const SMALL_FLOAT_MAX_INT4: u32 = 231;

/// Number of unshifted exact integer values (`0..24`) stored at the bottom of the byte range.
pub const SMALL_FLOAT_NUM_FREE_VALUES: u32 = 255 - SMALL_FLOAT_MAX_INT4;

/// Precomputed 256-entry lookup table decoding 1-byte `SmallFloat` norms into token lengths.
pub const BYTE4_TO_INT_LUT: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = byte4_to_int(i as u8);
        i += 1;
    }
    table
};

/// Encodes an effective field length using Lucene 10 `SmallFloat.intToByte4` semantics.
///
/// Inputs larger than `i32::MAX` are clamped to `i32::MAX` (encoding to `255`).
#[inline]
#[must_use]
pub const fn int_to_byte4(value: u32) -> u8 {
    let clamped = if value > i32::MAX as u32 {
        i32::MAX as u32
    } else {
        value
    };
    if clamped < SMALL_FLOAT_NUM_FREE_VALUES {
        return clamped as u8;
    }

    let shifted = clamped - SMALL_FLOAT_NUM_FREE_VALUES;
    let num_bits = 32 - shifted.leading_zeros();
    if num_bits < 4 {
        (SMALL_FLOAT_NUM_FREE_VALUES + shifted) as u8
    } else {
        let shift = num_bits - 4;
        let mantissa = (shifted >> shift) & 0x07;
        let raw = ((shift + 1) << 3) | mantissa;
        (SMALL_FLOAT_NUM_FREE_VALUES + raw) as u8
    }
}

/// Decodes a 1-byte Lucene 10 `SmallFloat.byte4ToInt` norm back into its quantized field length.
#[inline]
#[must_use]
pub const fn byte4_to_int(encoded: u8) -> u32 {
    let i = encoded as u32;
    if i < SMALL_FLOAT_NUM_FREE_VALUES {
        return i;
    }

    let raw = i - SMALL_FLOAT_NUM_FREE_VALUES;
    let bits = raw & 0x07;
    let exp = raw >> 3;
    if exp == 0 {
        SMALL_FLOAT_NUM_FREE_VALUES + bits
    } else {
        SMALL_FLOAT_NUM_FREE_VALUES + ((bits | 0x08) << (exp - 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_float_exact_range_and_known_quantizations() {
        assert_eq!(SMALL_FLOAT_NUM_FREE_VALUES, 24);
        assert_eq!(SMALL_FLOAT_MAX_INT4, 231);

        // Lucene guarantees exact 1:1 round-trip for 0..=40.
        for len in 0..=40u32 {
            let enc = int_to_byte4(len);
            assert_eq!(enc, len as u8, "len {len} should encode directly");
            assert_eq!(byte4_to_int(enc), len, "len {len} should decode exactly");
            assert_eq!(BYTE4_TO_INT_LUT[usize::from(enc)], len);
        }

        // First quantized steps and upper saturation boundary.
        assert_eq!(int_to_byte4(41), 40);
        assert_eq!(byte4_to_int(40), 40);
        assert_eq!(int_to_byte4(42), 41);
        assert_eq!(byte4_to_int(41), 42);
        assert_eq!(int_to_byte4(43), 41);
        assert_eq!(int_to_byte4(i32::MAX as u32), 255);
        assert_eq!(int_to_byte4(u32::MAX), 255);
        assert_eq!(byte4_to_int(255), 2_013_265_944);
        assert_eq!(BYTE4_TO_INT_LUT[255], 2_013_265_944);
    }

    #[test]
    fn small_float_is_strictly_monotonic_and_idempotent() {
        let mut prev = byte4_to_int(0);
        assert_eq!(int_to_byte4(prev), 0);
        for b in 1..=255u8 {
            let decoded = byte4_to_int(b);
            assert!(
                decoded > prev,
                "byte4_to_int must be strictly monotonic: b={b} decoded={decoded} prev={prev}"
            );
            assert_eq!(
                BYTE4_TO_INT_LUT[usize::from(b)],
                decoded,
                "LUT mismatch at byte {b}"
            );
            assert_eq!(
                int_to_byte4(decoded),
                b,
                "re-encoding decoded value {decoded} must yield {b}"
            );
            prev = decoded;
        }
    }
}
