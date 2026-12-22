//! Unsigned LEB128 varint codecs and `VINT_TAIL` (`0b10`) postings tail encoder/decoder
//!.
//!
//! Trailing posting lists with fewer than `128` entries are stored using D1 delta-encoded docIDs
//! and optional term frequencies. When `freqs` is omitted or every frequency equals `1`, the
//! `BLOCK_FLAG_ALL_TF_ONE` flag is set and zero frequency bytes are emitted.

use core::fmt;

use quorix_common::QuorixError;

use crate::postings::bp128::BLOCK_LEN;

/// Maximum byte length of an unsigned LEB128-encoded `u32`.
pub const MAX_VARINT_U32_LEN: usize = 5;

/// Maximum byte length of an unsigned LEB128-encoded `u64`.
pub const MAX_VARINT_U64_LEN: usize = 10;

/// Bitmask extracting the 2-bit posting block container tag from a block header byte.
pub const BLOCK_TAG_MASK: u8 = 0b11;

/// Posting block header tag for trailing `< 128` postings.
pub const BLOCK_TAG_VINT_TAIL: u8 = 0b10;

/// Posting block header flag indicating the term carries term frequencies.
pub const BLOCK_FLAG_HAS_FREQS: u8 = 0x04;

/// Posting block header flag indicating every `tf` in the block equals `1` (`0` payload bytes).
pub const BLOCK_FLAG_ALL_TF_ONE: u8 = 0x08;

/// Reserved upper bits in a `VINT_TAIL` header byte (must be zero).
pub const VINT_TAIL_RESERVED_MASK: u8 = 0xF0;

/// Errors produced by varint or `VINT_TAIL` encoding/decoding operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarintError {
    /// Input ended before completing a varint or `VINT_TAIL` block.
    UnexpectedEof,
    /// Varint payload exceeded the target integer bit width (`32` or `64`).
    Overflow {
        /// Target unsigned integer width in bits.
        max_bits: u8,
    },
    /// `VINT_TAIL` header tag bits or flag combination was invalid.
    InvalidTailTag {
        /// Raw header byte observed.
        found: u8,
    },
    /// `VINT_TAIL` header reserved upper bits (`0xF0`) were non-zero.
    NonZeroReservedBits {
        /// Raw header byte observed.
        byte: u8,
    },
    /// `VINT_TAIL` posting count was outside `1..128`.
    InvalidTailCount {
        /// Invalid count observed or supplied.
        count: usize,
    },
    /// Document IDs were not strictly ascending (or first docID was below `base_doc_id`).
    NonMonotonicDocIds,
    /// Decoded D1 delta accumulation overflowed `u32`.
    DocIdOverflow,
    /// Term frequency was zero (must be `>= 1`).
    InvalidFrequency {
        /// Invalid frequency value observed or supplied.
        freq: u32,
    },
    /// `doc_ids` and `freqs` slices had different lengths.
    MismatchedLengths {
        /// Length of `doc_ids`.
        docs: usize,
        /// Length of `freqs`.
        freqs: usize,
    },
}

impl fmt::Display for VarintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected EOF while decoding varint / VINT_TAIL"),
            Self::Overflow { max_bits } => {
                write!(f, "varint exceeded maximum width of {max_bits} bits")
            }
            Self::InvalidTailTag { found } => {
                write!(f, "invalid VINT_TAIL header byte {found:#04x}")
            }
            Self::NonZeroReservedBits { byte } => {
                write!(
                    f,
                    "non-zero reserved bits in VINT_TAIL header byte {byte:#04x}"
                )
            }
            Self::InvalidTailCount { count } => {
                write!(
                    f,
                    "invalid VINT_TAIL count {count}; expected 1..{}",
                    BLOCK_LEN
                )
            }
            Self::NonMonotonicDocIds => {
                f.write_str("VINT_TAIL document IDs must be strictly ascending")
            }
            Self::DocIdOverflow => f.write_str("VINT_TAIL docID delta accumulation overflowed u32"),
            Self::InvalidFrequency { freq } => {
                write!(f, "invalid term frequency {freq}; expected >= 1")
            }
            Self::MismatchedLengths { docs, freqs } => {
                write!(
                    f,
                    "VINT_TAIL slice length mismatch: docs={docs}, freqs={freqs}"
                )
            }
        }
    }
}

impl std::error::Error for VarintError {}

/// Maps caller slice/monotonicity errors (`MismatchedLengths`, `NonMonotonicDocIds`) to
/// [`QuorixError::IllegalArgument`] and wire decode failures to
/// [`QuorixError::StorageCorruption`].
impl From<VarintError> for QuorixError {
    fn from(err: VarintError) -> Self {
        match err {
            VarintError::MismatchedLengths { .. } | VarintError::NonMonotonicDocIds => {
                Self::IllegalArgument {
                    reason: err.to_string(),
                }
            }
            VarintError::UnexpectedEof
            | VarintError::Overflow { .. }
            | VarintError::InvalidTailTag { .. }
            | VarintError::NonZeroReservedBits { .. }
            | VarintError::InvalidTailCount { .. }
            | VarintError::DocIdOverflow
            | VarintError::InvalidFrequency { .. } => Self::StorageCorruption {
                reason: err.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Returns the encoded unsigned LEB128 byte length of a `u32` (`1..=5`).
#[must_use]
#[inline]
pub const fn encoded_varint_u32_len(val: u32) -> usize {
    let bits = 32 - val.leading_zeros();
    if bits == 0 {
        1
    } else {
        (bits as usize).div_ceil(7)
    }
}

/// Returns the encoded unsigned LEB128 byte length of a `u64` (`1..=10`).
#[must_use]
#[inline]
pub const fn encoded_varint_u64_len(val: u64) -> usize {
    let bits = 64 - val.leading_zeros();
    if bits == 0 {
        1
    } else {
        (bits as usize).div_ceil(7)
    }
}

/// Appends an unsigned LEB128-encoded `u32` to `out`, returning bytes written (`1..=5`).
#[inline]
pub fn encode_varint_u32(mut val: u32, out: &mut Vec<u8>) -> usize {
    let start = out.len();
    loop {
        let low = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            out.push(low);
            break;
        }
        out.push(low | 0x80);
    }
    out.len() - start
}

/// Decodes an unsigned LEB128-encoded `u32` from the start of `input`.
///
/// Returns `(value, bytes_consumed)`. Strictly validates that a 5th byte has value `<= 0x0F`.
#[inline]
pub fn decode_varint_u32(input: &[u8]) -> Result<(u32, usize), VarintError> {
    let mut result = 0_u32;
    let mut shift = 0_u32;
    for (idx, &byte) in input.iter().take(MAX_VARINT_U32_LEN).enumerate() {
        if idx == MAX_VARINT_U32_LEN - 1 && byte > 0x0F {
            return Err(VarintError::Overflow { max_bits: 32 });
        }
        result |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok((result, idx + 1));
        }
        shift += 7;
    }
    if input.len() < MAX_VARINT_U32_LEN {
        Err(VarintError::UnexpectedEof)
    } else {
        Err(VarintError::Overflow { max_bits: 32 })
    }
}

/// Appends an unsigned LEB128-encoded `u64` to `out`, returning bytes written (`1..=10`).
#[inline]
pub fn encode_varint_u64(mut val: u64, out: &mut Vec<u8>) -> usize {
    let start = out.len();
    loop {
        let low = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            out.push(low);
            break;
        }
        out.push(low | 0x80);
    }
    out.len() - start
}

/// Decodes an unsigned LEB128-encoded `u64` from the start of `input`.
///
/// Returns `(value, bytes_consumed)`. Strictly validates that a 10th byte has value `<= 0x01`.
#[inline]
pub fn decode_varint_u64(input: &[u8]) -> Result<(u64, usize), VarintError> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    for (idx, &byte) in input.iter().take(MAX_VARINT_U64_LEN).enumerate() {
        if idx == MAX_VARINT_U64_LEN - 1 && byte > 0x01 {
            return Err(VarintError::Overflow { max_bits: 64 });
        }
        result |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok((result, idx + 1));
        }
        shift += 7;
    }
    if input.len() < MAX_VARINT_U64_LEN {
        Err(VarintError::UnexpectedEof)
    } else {
        Err(VarintError::Overflow { max_bits: 64 })
    }
}

/// Metadata returned after decoding a `VINT_TAIL` postings block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VintTailDecoded {
    /// Number of postings written into `doc_out[..count]` and `tf_out[..count]` (`1..128`).
    pub count: usize,
    /// Whether the posting list stores term frequencies.
    pub has_freqs: bool,
    /// Whether all frequencies in this tail equal `1` (`0` frequency bytes stored).
    pub all_tf_one: bool,
    /// Total bytes consumed from the input slice.
    pub bytes_consumed: usize,
}

/// Encodes `< 128` trailing postings as a `VINT_TAIL` (`0b10`) block into `out`.
///
/// Validates all inputs before mutating `out`. When `freqs` is `None` or every frequency equals
/// `1`, sets [`BLOCK_FLAG_ALL_TF_ONE`] and emits zero frequency bytes.
///
/// Returns the total number of bytes appended to `out`.
pub fn encode_vint_tail(
    base_doc_id: u32,
    doc_ids: &[u32],
    freqs: Option<&[u32]>,
    out: &mut Vec<u8>,
) -> Result<usize, VarintError> {
    let count = doc_ids.len();
    if count == 0 || count >= BLOCK_LEN {
        return Err(VarintError::InvalidTailCount { count });
    }

    let mut prev = base_doc_id;
    for (idx, &doc_id) in doc_ids.iter().enumerate() {
        if idx == 0 {
            if doc_id < prev {
                return Err(VarintError::NonMonotonicDocIds);
            }
        } else if doc_id <= prev {
            return Err(VarintError::NonMonotonicDocIds);
        }
        prev = doc_id;
    }

    let (has_freqs, all_tf_one) = if let Some(fs) = freqs {
        if fs.len() != count {
            return Err(VarintError::MismatchedLengths {
                docs: count,
                freqs: fs.len(),
            });
        }
        let mut all_one = true;
        for &tf in fs {
            if tf == 0 {
                return Err(VarintError::InvalidFrequency { freq: tf });
            }
            if tf != 1 {
                all_one = false;
            }
        }
        (true, all_one)
    } else {
        (false, true)
    };

    let start = out.len();
    let mut header = BLOCK_TAG_VINT_TAIL;
    if has_freqs {
        header |= BLOCK_FLAG_HAS_FREQS;
    }
    if all_tf_one {
        header |= BLOCK_FLAG_ALL_TF_ONE;
    }
    out.push(header);
    out.push(count as u8);

    let mut prev = base_doc_id;
    for &doc_id in doc_ids {
        encode_varint_u32(doc_id - prev, out);
        prev = doc_id;
    }

    if let Some(fs) = freqs
        && !all_tf_one
    {
        for &tf in fs {
            encode_varint_u32(tf, out);
        }
    }

    Ok(out.len() - start)
}

/// Decodes a `VINT_TAIL` (`0b10`) block into `doc_out[..count]` and `tf_out[..count]`.
pub fn decode_vint_tail(
    base_doc_id: u32,
    input: &[u8],
    doc_out: &mut [u32; BLOCK_LEN],
    tf_out: &mut [u32; BLOCK_LEN],
) -> Result<VintTailDecoded, VarintError> {
    if input.len() < 2 {
        return Err(VarintError::UnexpectedEof);
    }

    let header = input[0];
    if (header & VINT_TAIL_RESERVED_MASK) != 0 {
        return Err(VarintError::NonZeroReservedBits { byte: header });
    }
    if (header & BLOCK_TAG_MASK) != BLOCK_TAG_VINT_TAIL {
        return Err(VarintError::InvalidTailTag { found: header });
    }

    let has_freqs = (header & BLOCK_FLAG_HAS_FREQS) != 0;
    let all_tf_one = (header & BLOCK_FLAG_ALL_TF_ONE) != 0;
    if !has_freqs && !all_tf_one {
        return Err(VarintError::InvalidTailTag { found: header });
    }

    let count = usize::from(input[1]);
    if count == 0 || count >= BLOCK_LEN {
        return Err(VarintError::InvalidTailCount { count });
    }

    let mut pos = 2usize;
    let mut prev = base_doc_id;
    for (idx, dst) in doc_out[..count].iter_mut().enumerate() {
        let (delta, used) = decode_varint_u32(&input[pos..])?;
        pos += used;
        if idx > 0 && delta == 0 {
            return Err(VarintError::NonMonotonicDocIds);
        }
        let doc_id = prev.checked_add(delta).ok_or(VarintError::DocIdOverflow)?;
        *dst = doc_id;
        prev = doc_id;
    }

    if has_freqs && !all_tf_one {
        for dst in &mut tf_out[..count] {
            let (tf, used) = decode_varint_u32(&input[pos..])?;
            pos += used;
            if tf == 0 {
                return Err(VarintError::InvalidFrequency { freq: tf });
            }
            *dst = tf;
        }
    } else {
        tf_out[..count].fill(1);
    }

    Ok(VintTailDecoded {
        count,
        has_freqs,
        all_tf_one,
        bytes_consumed: pos,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_u32_and_u64_boundaries_and_errors() {
        let u32_cases = [
            0_u32,
            1,
            127,
            128,
            16_383,
            16_384,
            (1 << 21) - 1,
            1 << 21,
            (1 << 28) - 1,
            1 << 28,
            i32::MAX as u32,
            u32::MAX,
        ];
        for val in u32_cases {
            let mut buf = Vec::new();
            let written = encode_varint_u32(val, &mut buf);
            assert_eq!(written, encoded_varint_u32_len(val));
            assert_eq!(buf.len(), written);
            let (decoded, used) = decode_varint_u32(&buf).expect("decode u32");
            assert_eq!(decoded, val);
            assert_eq!(used, written);
        }

        let u64_cases = [
            0_u64,
            1,
            127,
            128,
            u64::from(u32::MAX),
            5_u64 * 1024 * 1024 * 1024,
            (1_u64 << 63) - 1,
            1_u64 << 63,
            u64::MAX,
        ];
        for val in u64_cases {
            let mut buf = Vec::new();
            let written = encode_varint_u64(val, &mut buf);
            assert_eq!(written, encoded_varint_u64_len(val));
            assert_eq!(buf.len(), written);
            let (decoded, used) = decode_varint_u64(&buf).expect("decode u64");
            assert_eq!(decoded, val);
            assert_eq!(used, written);
        }

        assert_eq!(decode_varint_u32(&[]), Err(VarintError::UnexpectedEof));
        assert_eq!(decode_varint_u32(&[0x80]), Err(VarintError::UnexpectedEof));
        assert_eq!(
            decode_varint_u32(&[0x80, 0x80, 0x80, 0x80, 0x10]),
            Err(VarintError::Overflow { max_bits: 32 })
        );
        assert_eq!(
            decode_varint_u32(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x01]),
            Err(VarintError::Overflow { max_bits: 32 })
        );

        assert_eq!(decode_varint_u64(&[]), Err(VarintError::UnexpectedEof));
        assert_eq!(
            decode_varint_u64(&[0x80; 9]),
            Err(VarintError::UnexpectedEof)
        );
        assert_eq!(
            decode_varint_u64(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02]),
            Err(VarintError::Overflow { max_bits: 64 })
        );
    }

    #[test]
    fn vint_tail_round_trip_all_counts_and_compactness() {
        let mut doc_out = [0_u32; BLOCK_LEN];
        let mut tf_out = [0_u32; BLOCK_LEN];

        // doc_id = 0 allowed when base_doc_id = 0
        let mut buf = Vec::new();
        let written = encode_vint_tail(0, &[0], Some(&[1]), &mut buf).expect("encode doc 0");
        assert_eq!(written, 3); // 1B header + 1B count + 1B delta(0) + 0B tf
        let decoded = decode_vint_tail(0, &buf, &mut doc_out, &mut tf_out).expect("decode doc 0");
        assert_eq!(
            decoded,
            VintTailDecoded {
                count: 1,
                has_freqs: true,
                all_tf_one: true,
                bytes_consumed: 3,
            }
        );
        assert_eq!(doc_out[0], 0);
        assert_eq!(tf_out[0], 1);

        // Sweep all valid tail counts 1..=127
        for count in 1..BLOCK_LEN {
            let docs: Vec<u32> = (0..count).map(|i| 1000 + (i as u32) * 3 + 1).collect();
            let ones = vec![1_u32; count];
            let vars: Vec<u32> = (0..count).map(|i| (i as u32 % 17) + 1).collect();

            let mut buf_none = Vec::new();
            let mut buf_ones = Vec::new();
            let mut buf_vars = Vec::new();

            let n_none = encode_vint_tail(1000, &docs, None, &mut buf_none).expect("none");
            let n_ones = encode_vint_tail(1000, &docs, Some(&ones), &mut buf_ones).expect("ones");
            let n_vars = encode_vint_tail(1000, &docs, Some(&vars), &mut buf_vars).expect("vars");

            assert_eq!(n_none, n_ones);
            assert!(n_vars > n_ones || count == 1);

            let d_none =
                decode_vint_tail(1000, &buf_none, &mut doc_out, &mut tf_out).expect("decode none");
            assert_eq!(d_none.count, count);
            assert!(!d_none.has_freqs);
            assert!(d_none.all_tf_one);
            assert_eq!(d_none.bytes_consumed, n_none);
            assert_eq!(&doc_out[..count], docs.as_slice());
            assert!(tf_out[..count].iter().all(|&tf| tf == 1));

            let d_ones =
                decode_vint_tail(1000, &buf_ones, &mut doc_out, &mut tf_out).expect("decode ones");
            assert_eq!(d_ones.count, count);
            assert!(d_ones.has_freqs);
            assert!(d_ones.all_tf_one);
            assert_eq!(d_ones.bytes_consumed, n_ones);
            assert_eq!(&doc_out[..count], docs.as_slice());
            assert_eq!(&tf_out[..count], ones.as_slice());

            let d_vars =
                decode_vint_tail(1000, &buf_vars, &mut doc_out, &mut tf_out).expect("decode vars");
            assert_eq!(d_vars.count, count);
            assert!(d_vars.has_freqs);
            assert_eq!(d_vars.all_tf_one, count == 1);
            assert_eq!(d_vars.bytes_consumed, n_vars);
            assert_eq!(&doc_out[..count], docs.as_slice());
            assert_eq!(&tf_out[..count], vars.as_slice());
        }
    }

    #[test]
    fn vint_tail_rejects_malformed_inputs_and_wire_bytes() {
        let mut buf = Vec::new();
        assert_eq!(
            encode_vint_tail(0, &[], None, &mut buf),
            Err(VarintError::InvalidTailCount { count: 0 })
        );
        let full = vec![1_u32; BLOCK_LEN];
        assert_eq!(
            encode_vint_tail(0, &full, None, &mut buf),
            Err(VarintError::InvalidTailCount { count: BLOCK_LEN })
        );
        assert_eq!(
            encode_vint_tail(5, &[4], None, &mut buf),
            Err(VarintError::NonMonotonicDocIds)
        );
        assert_eq!(
            encode_vint_tail(0, &[1, 1], None, &mut buf),
            Err(VarintError::NonMonotonicDocIds)
        );
        assert_eq!(
            encode_vint_tail(0, &[1, 2], Some(&[1]), &mut buf),
            Err(VarintError::MismatchedLengths { docs: 2, freqs: 1 })
        );
        assert_eq!(
            encode_vint_tail(0, &[1, 2], Some(&[1, 0]), &mut buf),
            Err(VarintError::InvalidFrequency { freq: 0 })
        );
        assert!(buf.is_empty(), "failed encode must not leave partial bytes");

        let mut doc_out = [0_u32; BLOCK_LEN];
        let mut tf_out = [0_u32; BLOCK_LEN];
        assert_eq!(
            decode_vint_tail(0, &[0x02], &mut doc_out, &mut tf_out),
            Err(VarintError::UnexpectedEof)
        );
        assert_eq!(
            decode_vint_tail(0, &[0x1A, 1, 1], &mut doc_out, &mut tf_out),
            Err(VarintError::NonZeroReservedBits { byte: 0x1A })
        );
        assert_eq!(
            decode_vint_tail(0, &[0x08, 1, 1], &mut doc_out, &mut tf_out),
            Err(VarintError::InvalidTailTag { found: 0x08 })
        );
        assert_eq!(
            decode_vint_tail(0, &[0x02, 1, 1], &mut doc_out, &mut tf_out),
            Err(VarintError::InvalidTailTag { found: 0x02 })
        );
        assert_eq!(
            decode_vint_tail(0, &[0x0A, 0], &mut doc_out, &mut tf_out),
            Err(VarintError::InvalidTailCount { count: 0 })
        );
        assert_eq!(
            decode_vint_tail(0, &[0x0A, 128], &mut doc_out, &mut tf_out),
            Err(VarintError::InvalidTailCount { count: 128 })
        );
        assert_eq!(
            decode_vint_tail(0, &[0x0A, 2, 1, 0], &mut doc_out, &mut tf_out),
            Err(VarintError::NonMonotonicDocIds)
        );
        assert_eq!(
            decode_vint_tail(u32::MAX, &[0x0A, 1, 1], &mut doc_out, &mut tf_out),
            Err(VarintError::DocIdOverflow)
        );
        assert_eq!(
            decode_vint_tail(0, &[0x06, 1, 1, 0], &mut doc_out, &mut tf_out),
            Err(VarintError::InvalidFrequency { freq: 0 })
        );

        assert!(matches!(
            QuorixError::from(VarintError::NonMonotonicDocIds),
            QuorixError::IllegalArgument { .. }
        ));
        assert!(matches!(
            QuorixError::from(VarintError::MismatchedLengths { docs: 2, freqs: 1 }),
            QuorixError::IllegalArgument { .. }
        ));
        assert!(matches!(
            QuorixError::from(VarintError::UnexpectedEof),
            QuorixError::StorageCorruption { .. }
        ));
    }
}
