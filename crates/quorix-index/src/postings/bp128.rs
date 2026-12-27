//! Safe high-throughput `SIMD-BP128` 128-doc vertical bit-packing codec.
//!
//! Encodes and decodes 128 `u32` integers in canonical 4-lane vertical interleaved
//! layout (`32` quads of 4 lanes, `bit_width * 16` bytes per block for `bit_width in 0..=32`).
//! Features:
//! - 100% safe Rust dispatched at runtime via [`quorix_common::SimdCaps::detect`] (unconditionally
//!   selecting [`pulp::Arch::Scalar`] under Miri).
//! - Zero byte-assembly tearing: 128-bit quads loaded/stored via `pulp::cast` on `pulp::u32x4`.
//! - Safe hardware NEON `u32x4` ops (`Bp128LaneOps`) via `pulp::aarch64::Neon` with portable
//!   `ScalarLaneOps` fallback on non-aarch64 targets.
//! - Outlined (`#[inline(never)]`) per-bit-width `K = 0..=32` unrolled kernels dispatched via a
//!   33-entry function table to keep hot kernels compact in L1i cache.
//! - Fused two-level parallel SIMD D1 prefix-sum (`unpack_doc_ids` / `unpack_doc_ids_batch`).
//! - 0-byte `all_tf_one` fast path (`pack_tfs` / `unpack_tfs`).

use core::fmt;

use pulp::{Arch, Simd, WithSimd, bytemuck, u32x4};
use quorix_common::{QuorixError, SimdCaps};

/// Number of integers in a single `SIMD-BP128` block.
pub const BLOCK_LEN: usize = 128;

/// Number of 4-lane quads per 128-doc block (`128 / 4`).
pub const QUADS_PER_BLOCK: usize = 32;

/// Maximum supported bit width (`32` bits per `u32`).
pub const MAX_BIT_WIDTH: u8 = 32;

/// Maximum encoded byte length of a single 128-doc block (`32 * 16`).
pub const MAX_ENCODED_BYTES: usize = 512;

/// Extracts element `idx` (`0..128`) directly from a packed `SIMD-BP128` block without unpacking
/// the remaining 127 values.
#[inline]
pub fn unpack_one(bit_width: u8, input: &[u8], idx: usize) -> Result<u32, Bp128Error> {
    debug_assert!(idx < BLOCK_LEN);
    if bit_width > MAX_BIT_WIDTH {
        return Err(Bp128Error::InvalidBitWidth(bit_width));
    }
    let needed = encoded_bytes(bit_width);
    if input.len() < needed {
        return Err(Bp128Error::BufferTooSmall {
            expected: needed,
            actual: input.len(),
        });
    }
    if bit_width == 0 {
        return Ok(0);
    }
    let k = idx >> 2;
    let lane = idx & 3;
    if bit_width == MAX_BIT_WIDTH {
        let off = (k << 4) + (lane << 2);
        return Ok(u32::from_le_bytes([
            input[off],
            input[off + 1],
            input[off + 2],
            input[off + 3],
        ]));
    }
    let bw = usize::from(bit_width);
    let bit_pos = k * bw;
    let w = bit_pos >> 5;
    let o = (bit_pos & 31) as u32;
    let off = (w << 4) + (lane << 2);
    let lo = u32::from_le_bytes([input[off], input[off + 1], input[off + 2], input[off + 3]]) >> o;
    let mask = (1_u32 << bit_width) - 1;
    let val = if o + u32::from(bit_width) > 32 {
        let next_off = ((w + 1) << 4) + (lane << 2);
        let hi = u32::from_le_bytes([
            input[next_off],
            input[next_off + 1],
            input[next_off + 2],
            input[next_off + 3],
        ]) << (32 - o);
        (lo | hi) & mask
    } else {
        lo & mask
    };
    Ok(val)
}

/// Returns the encoded byte length for a 128-doc block of the given `bit_width` (`0..=32`).
///
/// # Panics
///
/// Panics if `bit_width > MAX_BIT_WIDTH`.
#[must_use]
#[inline]
pub const fn encoded_bytes(bit_width: u8) -> usize {
    assert!(bit_width <= MAX_BIT_WIDTH);
    (bit_width as usize) * 16
}

/// Metadata header for a 128-doc term-frequency (`tf`) block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TfBlockHeader {
    /// Packed bit width (`0..=32`). Always `0` when `all_tf_one == true`.
    pub bit_width: u8,
    /// Fast-path flag indicating every term frequency in the block equals `1` (`0` payload bytes).
    pub all_tf_one: bool,
}

impl TfBlockHeader {
    /// Returns the number of payload bytes stored for this `tf` block.
    #[must_use]
    #[inline]
    pub const fn encoded_len(self) -> usize {
        if self.all_tf_one {
            0
        } else {
            encoded_bytes(self.bit_width)
        }
    }
}

/// Errors produced by `SIMD-BP128` packing or unpacking operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bp128Error {
    /// `bit_width` exceeded `32`.
    InvalidBitWidth(u8),
    /// Input or output slice was shorter than required.
    BufferTooSmall {
        /// Minimum required byte length.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
    /// Input value required more bits than the requested `bit_width`.
    ValueExceedsBitWidth {
        /// Requested bit width.
        bit_width: u8,
        /// Minimum bit width required by the values.
        required: u8,
    },
    /// Document IDs were not monotonically non-decreasing relative to `base_doc_id`.
    NonMonotonicDocIds,
}

impl fmt::Display for Bp128Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBitWidth(b) => {
                write!(f, "invalid SIMD-BP128 bit width {b}; expected 0..=32")
            }
            Self::BufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "buffer too small: expected at least {expected} bytes, got {actual}"
                )
            }
            Self::ValueExceedsBitWidth {
                bit_width,
                required,
            } => {
                write!(
                    f,
                    "value requires {required} bits, exceeding requested bit_width {bit_width}"
                )
            }
            Self::NonMonotonicDocIds => {
                write!(f, "document IDs must be monotonically non-decreasing")
            }
        }
    }
}

impl std::error::Error for Bp128Error {}

impl From<Bp128Error> for QuorixError {
    fn from(err: Bp128Error) -> Self {
        match err {
            Bp128Error::ValueExceedsBitWidth { .. } | Bp128Error::NonMonotonicDocIds => {
                Self::IllegalArgument {
                    reason: err.to_string(),
                }
            }
            Bp128Error::InvalidBitWidth(_) | Bp128Error::BufferTooSmall { .. } => {
                Self::StorageCorruption {
                    reason: err.to_string(),
                    caused_by: None,
                }
            }
        }
    }
}

/// Runtime-dispatched safe `SIMD-BP128` codec.
#[derive(Debug, Clone, Copy)]
pub struct Bp128Codec {
    arch: Arch,
}

impl Default for Bp128Codec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Bp128Codec {
    /// Probes host SIMD capabilities via [`SimdCaps::detect`] (scalar under Miri).
    #[must_use]
    #[inline]
    pub fn new() -> Self {
        Self {
            arch: SimdCaps::detect().arch(),
        }
    }

    /// Creates a codec pinned to the portable scalar backend.
    #[must_use]
    #[inline]
    pub const fn scalar() -> Self {
        Self { arch: Arch::Scalar }
    }

    /// Creates a codec pinned to an explicit [`pulp::Arch`] dispatcher.
    #[must_use]
    #[inline]
    pub const fn with_arch(arch: Arch) -> Self {
        Self { arch }
    }

    /// Returns the active [`pulp::Arch`].
    #[must_use]
    #[inline]
    pub const fn arch(&self) -> Arch {
        self.arch
    }

    /// Computes the minimum bit width (`0..=32`) needed to encode all 128 values.
    #[must_use]
    #[inline]
    pub fn compute_bit_width(&self, values: &[u32; BLOCK_LEN]) -> u8 {
        let combined = self.arch.dispatch(OrReduce128(values));
        (32 - combined.leading_zeros()) as u8
    }

    /// Packs 128 raw `u32` values using the minimal bit width, returning `(bit_width, bytes_written)`.
    pub fn pack_raw(
        &self,
        values: &[u32; BLOCK_LEN],
        out: &mut [u8],
    ) -> Result<(u8, usize), Bp128Error> {
        let bit_width = self.compute_bit_width(values);
        let written = self.pack_raw_with_width(values, bit_width, out)?;
        Ok((bit_width, written))
    }

    /// Packs 128 raw `u32` values using an explicit `bit_width` (`0..=32`).
    pub fn pack_raw_with_width(
        &self,
        values: &[u32; BLOCK_LEN],
        bit_width: u8,
        out: &mut [u8],
    ) -> Result<usize, Bp128Error> {
        if bit_width > MAX_BIT_WIDTH {
            return Err(Bp128Error::InvalidBitWidth(bit_width));
        }
        let needed = encoded_bytes(bit_width);
        if out.len() < needed {
            return Err(Bp128Error::BufferTooSmall {
                expected: needed,
                actual: out.len(),
            });
        }
        if bit_width < MAX_BIT_WIDTH {
            let combined = self.arch.dispatch(OrReduce128(values));
            let required = (32 - combined.leading_zeros()) as u8;
            if required > bit_width {
                return Err(Bp128Error::ValueExceedsBitWidth {
                    bit_width,
                    required,
                });
            }
        }
        self.dispatch_pack_block(values, bit_width, &mut out[..needed]);
        Ok(needed)
    }

    /// Unpacks 128 raw `u32` values from `input`, returning bytes consumed (`bit_width * 16`).
    #[inline(never)]
    pub fn unpack_raw(
        &self,
        bit_width: u8,
        input: &[u8],
        out: &mut [u32; BLOCK_LEN],
    ) -> Result<usize, Bp128Error> {
        if bit_width > MAX_BIT_WIDTH {
            return Err(Bp128Error::InvalidBitWidth(bit_width));
        }
        let needed = encoded_bytes(bit_width);
        if input.len() < needed {
            return Err(Bp128Error::BufferTooSmall {
                expected: needed,
                actual: input.len(),
            });
        }
        self.dispatch_unpack_block::<false>(bit_width, &input[..needed], 0, out);
        Ok(needed)
    }

    /// Unpacks multiple raw 128-doc blocks under a single [`pulp::Arch`] dispatch, returning total bytes consumed.
    ///
    /// # Panics
    ///
    /// Panics if `bit_widths.len() != out_blocks.len()`.
    #[inline(never)]
    pub fn unpack_raw_batch(
        &self,
        bit_widths: &[u8],
        input: &[u8],
        out_blocks: &mut [[u32; BLOCK_LEN]],
    ) -> Result<usize, Bp128Error> {
        assert_eq!(bit_widths.len(), out_blocks.len());
        let mut expected = 0usize;
        for &bw in bit_widths {
            if bw > MAX_BIT_WIDTH {
                return Err(Bp128Error::InvalidBitWidth(bw));
            }
            expected += encoded_bytes(bw);
        }
        if input.len() < expected {
            return Err(Bp128Error::BufferTooSmall {
                expected,
                actual: input.len(),
            });
        }
        self.dispatch_unpack_raw_batch(bit_widths, input, out_blocks);
        Ok(expected)
    }

    /// Packs 128 monotonically non-decreasing docIDs as D1 deltas relative to `base_doc_id`.
    pub fn pack_doc_ids(
        &self,
        base_doc_id: u32,
        doc_ids: &[u32; BLOCK_LEN],
        out: &mut [u8],
    ) -> Result<(u8, usize), Bp128Error> {
        let mut deltas = [0_u32; BLOCK_LEN];
        let mut prev = base_doc_id;
        for (dst, &doc_id) in deltas.iter_mut().zip(doc_ids.iter()) {
            let Some(delta) = doc_id.checked_sub(prev) else {
                return Err(Bp128Error::NonMonotonicDocIds);
            };
            *dst = delta;
            prev = doc_id;
        }
        self.pack_raw(&deltas, out)
    }

    /// Unpacks 128 docIDs by decoding D1 deltas and running fused SIMD prefix-sum from `base_doc_id`.
    #[inline(never)]
    pub fn unpack_doc_ids(
        &self,
        base_doc_id: u32,
        bit_width: u8,
        input: &[u8],
        out: &mut [u32; BLOCK_LEN],
    ) -> Result<usize, Bp128Error> {
        if bit_width > MAX_BIT_WIDTH {
            return Err(Bp128Error::InvalidBitWidth(bit_width));
        }
        let needed = encoded_bytes(bit_width);
        if input.len() < needed {
            return Err(Bp128Error::BufferTooSmall {
                expected: needed,
                actual: input.len(),
            });
        }
        self.dispatch_unpack_block::<true>(bit_width, &input[..needed], base_doc_id, out);
        Ok(needed)
    }

    /// Unpacks a sequence of D1 delta-encoded docID blocks under one [`pulp::Arch`] dispatch,
    /// chaining `base_doc_id` from each block's final docID (`out[127]`) to the next block.
    ///
    /// # Panics
    ///
    /// Panics if `bit_widths.len() != out_blocks.len()`.
    #[inline(never)]
    pub fn unpack_doc_ids_batch(
        &self,
        initial_base: u32,
        bit_widths: &[u8],
        input: &[u8],
        out_blocks: &mut [[u32; BLOCK_LEN]],
    ) -> Result<usize, Bp128Error> {
        assert_eq!(bit_widths.len(), out_blocks.len());
        let mut expected = 0usize;
        for &bw in bit_widths {
            if bw > MAX_BIT_WIDTH {
                return Err(Bp128Error::InvalidBitWidth(bw));
            }
            expected += encoded_bytes(bw);
        }
        if input.len() < expected {
            return Err(Bp128Error::BufferTooSmall {
                expected,
                actual: input.len(),
            });
        }
        self.dispatch_unpack_doc_ids_batch(initial_base, bit_widths, input, out_blocks);
        Ok(expected)
    }

    /// Packs 128 term frequencies, emitting 0 payload bytes when every `tf == 1`.
    pub fn pack_tfs(
        &self,
        tfs: &[u32; BLOCK_LEN],
        out: &mut [u8],
    ) -> Result<(TfBlockHeader, usize), Bp128Error> {
        let diff_from_one = self.arch.dispatch(OrXorOne128(tfs));
        if diff_from_one == 0 {
            return Ok((
                TfBlockHeader {
                    bit_width: 0,
                    all_tf_one: true,
                },
                0,
            ));
        }
        let (bit_width, written) = self.pack_raw(tfs, out)?;
        Ok((
            TfBlockHeader {
                bit_width,
                all_tf_one: false,
            },
            written,
        ))
    }

    /// Unpacks 128 term frequencies, taking the 0-byte `all_tf_one` fast path when set.
    #[inline(never)]
    pub fn unpack_tfs(
        &self,
        header: TfBlockHeader,
        input: &[u8],
        out: &mut [u32; BLOCK_LEN],
    ) -> Result<usize, Bp128Error> {
        if header.all_tf_one {
            self.arch.dispatch(FillU32(out, 1));
            return Ok(0);
        }
        self.unpack_raw(header.bit_width, input, out)
    }

    /// Unpacks a sequence of `tf` blocks (supporting mixed `all_tf_one` and packed blocks)
    /// under a single [`pulp::Arch`] dispatch.
    ///
    /// # Panics
    ///
    /// Panics if `headers.len() != out_blocks.len()`.
    #[inline(never)]
    pub fn unpack_tfs_batch(
        &self,
        headers: &[TfBlockHeader],
        input: &[u8],
        out_blocks: &mut [[u32; BLOCK_LEN]],
    ) -> Result<usize, Bp128Error> {
        assert_eq!(headers.len(), out_blocks.len());
        let mut expected = 0usize;
        for &h in headers {
            if !h.all_tf_one && h.bit_width > MAX_BIT_WIDTH {
                return Err(Bp128Error::InvalidBitWidth(h.bit_width));
            }
            expected += h.encoded_len();
        }
        if input.len() < expected {
            return Err(Bp128Error::BufferTooSmall {
                expected,
                actual: input.len(),
            });
        }
        self.dispatch_unpack_tfs_batch(headers, input, out_blocks);
        Ok(expected)
    }

    #[inline(always)]
    fn dispatch_pack_block(&self, values: &[u32; BLOCK_LEN], bit_width: u8, out: &mut [u8]) {
        #[cfg(target_arch = "aarch64")]
        match self.arch {
            Arch::Neon(neon) => {
                neon.vectorize(|| pack_block_with_ops(neon, values, bit_width, out));
            }
            _ => {
                pack_block_with_ops(ScalarLaneOps, values, bit_width, out);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.arch.dispatch(|| {
            pack_block_with_ops(ScalarLaneOps, values, bit_width, out);
        });
    }

    #[inline(always)]
    fn dispatch_unpack_block<const DELTA: bool>(
        &self,
        bit_width: u8,
        input: &[u8],
        base_doc_id: u32,
        out: &mut [u32; BLOCK_LEN],
    ) {
        #[cfg(target_arch = "aarch64")]
        match self.arch {
            Arch::Neon(neon) => {
                neon.vectorize(|| {
                    unpack_block_with_ops::<_, DELTA>(neon, bit_width, input, base_doc_id, out);
                });
            }
            _ => {
                unpack_block_with_ops::<_, DELTA>(
                    ScalarLaneOps,
                    bit_width,
                    input,
                    base_doc_id,
                    out,
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.arch.dispatch(|| {
            unpack_block_with_ops::<_, DELTA>(ScalarLaneOps, bit_width, input, base_doc_id, out);
        });
    }

    #[inline(always)]
    fn dispatch_unpack_raw_batch(
        &self,
        bit_widths: &[u8],
        input: &[u8],
        out_blocks: &mut [[u32; BLOCK_LEN]],
    ) {
        #[cfg(target_arch = "aarch64")]
        match self.arch {
            Arch::Neon(neon) => {
                neon.vectorize(|| unpack_raw_batch_with_ops(neon, bit_widths, input, out_blocks));
            }
            _ => {
                unpack_raw_batch_with_ops(ScalarLaneOps, bit_widths, input, out_blocks);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.arch.dispatch(|| {
            unpack_raw_batch_with_ops(ScalarLaneOps, bit_widths, input, out_blocks);
        });
    }

    #[inline(always)]
    fn dispatch_unpack_doc_ids_batch(
        &self,
        initial_base: u32,
        bit_widths: &[u8],
        input: &[u8],
        out_blocks: &mut [[u32; BLOCK_LEN]],
    ) {
        #[cfg(target_arch = "aarch64")]
        match self.arch {
            Arch::Neon(neon) => {
                neon.vectorize(|| {
                    unpack_doc_ids_batch_with_ops(
                        neon,
                        initial_base,
                        bit_widths,
                        input,
                        out_blocks,
                    );
                });
            }
            _ => {
                unpack_doc_ids_batch_with_ops(
                    ScalarLaneOps,
                    initial_base,
                    bit_widths,
                    input,
                    out_blocks,
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.arch.dispatch(|| {
            unpack_doc_ids_batch_with_ops(
                ScalarLaneOps,
                initial_base,
                bit_widths,
                input,
                out_blocks,
            );
        });
    }

    #[inline(always)]
    fn dispatch_unpack_tfs_batch(
        &self,
        headers: &[TfBlockHeader],
        input: &[u8],
        out_blocks: &mut [[u32; BLOCK_LEN]],
    ) {
        #[cfg(target_arch = "aarch64")]
        match self.arch {
            Arch::Neon(neon) => {
                neon.vectorize(|| {
                    unpack_tfs_batch_with_ops(neon, neon, headers, input, out_blocks);
                });
            }
            _ => {
                unpack_tfs_batch_with_ops(ScalarLaneOps, pulp::Scalar, headers, input, out_blocks);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.arch
            .dispatch(UnpackTfsBatchFallbackKernel(headers, input, out_blocks));
    }
}

trait Bp128LaneOps: Copy {
    fn splat(self, v: u32) -> u32x4;
    fn and(self, a: u32x4, b: u32x4) -> u32x4;
    fn or(self, a: u32x4, b: u32x4) -> u32x4;
    fn add(self, a: u32x4, b: u32x4) -> u32x4;
    fn shl_const<const AMT: i32>(self, a: u32x4) -> u32x4;
    fn shr_const<const AMT: i32>(self, a: u32x4) -> u32x4;
    fn shift_lanes_right_1_zero(self, a: u32x4) -> u32x4;
    fn shift_lanes_right_2_zero(self, a: u32x4) -> u32x4;
}

#[cfg(target_arch = "aarch64")]
impl Bp128LaneOps for pulp::aarch64::Neon {
    #[inline(always)]
    fn splat(self, v: u32) -> u32x4 {
        self.splat_u32x4(v)
    }

    #[inline(always)]
    fn and(self, a: u32x4, b: u32x4) -> u32x4 {
        Simd::and_u32s(self, a, b)
    }

    #[inline(always)]
    fn or(self, a: u32x4, b: u32x4) -> u32x4 {
        Simd::or_u32s(self, a, b)
    }

    #[inline(always)]
    fn add(self, a: u32x4, b: u32x4) -> u32x4 {
        self.wrapping_add_u32x4(a, b)
    }

    #[inline(always)]
    fn shl_const<const AMT: i32>(self, a: u32x4) -> u32x4 {
        self.shl_const_u32x4::<AMT>(a)
    }

    #[inline(always)]
    fn shr_const<const AMT: i32>(self, a: u32x4) -> u32x4 {
        self.shr_const_u32x4::<AMT>(a)
    }

    #[inline(always)]
    fn shift_lanes_right_1_zero(self, a: u32x4) -> u32x4 {
        let rotated = self.rotate_right_u32s(a, 1);
        self.and(rotated, u32x4(0, u32::MAX, u32::MAX, u32::MAX))
    }

    #[inline(always)]
    fn shift_lanes_right_2_zero(self, a: u32x4) -> u32x4 {
        let rotated = self.rotate_right_u32s(a, 2);
        self.and(rotated, u32x4(0, 0, u32::MAX, u32::MAX))
    }
}

#[derive(Debug, Clone, Copy)]
struct ScalarLaneOps;

impl Bp128LaneOps for ScalarLaneOps {
    #[inline(always)]
    fn splat(self, v: u32) -> u32x4 {
        u32x4(v, v, v, v)
    }

    #[inline(always)]
    fn and(self, a: u32x4, b: u32x4) -> u32x4 {
        u32x4(a.0 & b.0, a.1 & b.1, a.2 & b.2, a.3 & b.3)
    }

    #[inline(always)]
    fn or(self, a: u32x4, b: u32x4) -> u32x4 {
        u32x4(a.0 | b.0, a.1 | b.1, a.2 | b.2, a.3 | b.3)
    }

    #[inline(always)]
    fn add(self, a: u32x4, b: u32x4) -> u32x4 {
        u32x4(
            a.0.wrapping_add(b.0),
            a.1.wrapping_add(b.1),
            a.2.wrapping_add(b.2),
            a.3.wrapping_add(b.3),
        )
    }

    #[inline(always)]
    fn shl_const<const AMT: i32>(self, a: u32x4) -> u32x4 {
        let s = AMT as u32;
        u32x4(a.0 << s, a.1 << s, a.2 << s, a.3 << s)
    }

    #[inline(always)]
    fn shr_const<const AMT: i32>(self, a: u32x4) -> u32x4 {
        let s = AMT as u32;
        u32x4(a.0 >> s, a.1 >> s, a.2 >> s, a.3 >> s)
    }

    #[inline(always)]
    fn shift_lanes_right_1_zero(self, a: u32x4) -> u32x4 {
        u32x4(0, a.0, a.1, a.2)
    }

    #[inline(always)]
    fn shift_lanes_right_2_zero(self, a: u32x4) -> u32x4 {
        u32x4(0, 0, a.0, a.1)
    }
}

#[inline(always)]
fn shl_imm<L: Bp128LaneOps>(ops: L, v: u32x4, amt: u32) -> u32x4 {
    match amt {
        0 => v,
        1 => ops.shl_const::<1>(v),
        2 => ops.shl_const::<2>(v),
        3 => ops.shl_const::<3>(v),
        4 => ops.shl_const::<4>(v),
        5 => ops.shl_const::<5>(v),
        6 => ops.shl_const::<6>(v),
        7 => ops.shl_const::<7>(v),
        8 => ops.shl_const::<8>(v),
        9 => ops.shl_const::<9>(v),
        10 => ops.shl_const::<10>(v),
        11 => ops.shl_const::<11>(v),
        12 => ops.shl_const::<12>(v),
        13 => ops.shl_const::<13>(v),
        14 => ops.shl_const::<14>(v),
        15 => ops.shl_const::<15>(v),
        16 => ops.shl_const::<16>(v),
        17 => ops.shl_const::<17>(v),
        18 => ops.shl_const::<18>(v),
        19 => ops.shl_const::<19>(v),
        20 => ops.shl_const::<20>(v),
        21 => ops.shl_const::<21>(v),
        22 => ops.shl_const::<22>(v),
        23 => ops.shl_const::<23>(v),
        24 => ops.shl_const::<24>(v),
        25 => ops.shl_const::<25>(v),
        26 => ops.shl_const::<26>(v),
        27 => ops.shl_const::<27>(v),
        28 => ops.shl_const::<28>(v),
        29 => ops.shl_const::<29>(v),
        30 => ops.shl_const::<30>(v),
        31 => ops.shl_const::<31>(v),
        _ => unreachable!("shift amount out of 0..=31"),
    }
}

#[inline(always)]
fn shr_imm<L: Bp128LaneOps>(ops: L, v: u32x4, amt: u32) -> u32x4 {
    match amt {
        0 => v,
        1 => ops.shr_const::<1>(v),
        2 => ops.shr_const::<2>(v),
        3 => ops.shr_const::<3>(v),
        4 => ops.shr_const::<4>(v),
        5 => ops.shr_const::<5>(v),
        6 => ops.shr_const::<6>(v),
        7 => ops.shr_const::<7>(v),
        8 => ops.shr_const::<8>(v),
        9 => ops.shr_const::<9>(v),
        10 => ops.shr_const::<10>(v),
        11 => ops.shr_const::<11>(v),
        12 => ops.shr_const::<12>(v),
        13 => ops.shr_const::<13>(v),
        14 => ops.shr_const::<14>(v),
        15 => ops.shr_const::<15>(v),
        16 => ops.shr_const::<16>(v),
        17 => ops.shr_const::<17>(v),
        18 => ops.shr_const::<18>(v),
        19 => ops.shr_const::<19>(v),
        20 => ops.shr_const::<20>(v),
        21 => ops.shr_const::<21>(v),
        22 => ops.shr_const::<22>(v),
        23 => ops.shr_const::<23>(v),
        24 => ops.shr_const::<24>(v),
        25 => ops.shr_const::<25>(v),
        26 => ops.shr_const::<26>(v),
        27 => ops.shr_const::<27>(v),
        28 => ops.shr_const::<28>(v),
        29 => ops.shr_const::<29>(v),
        30 => ops.shr_const::<30>(v),
        31 => ops.shr_const::<31>(v),
        _ => unreachable!("shift amount out of 0..=31"),
    }
}

struct OrReduce128<'a>(&'a [u32; BLOCK_LEN]);

impl WithSimd for OrReduce128<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (head, tail) = S::as_simd_u32s(self.0);
        let mut acc = simd.splat_u32s(0);
        for &v in head {
            acc = simd.or_u32s(acc, v);
        }
        let mut scalar = reduce_or_u32s::<S>(acc);
        for &x in tail {
            scalar |= x;
        }
        scalar
    }
}

struct OrXorOne128<'a>(&'a [u32; BLOCK_LEN]);

impl WithSimd for OrXorOne128<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (head, tail) = S::as_simd_u32s(self.0);
        let ones = simd.splat_u32s(1);
        let mut acc = simd.splat_u32s(0);
        for &v in head {
            acc = simd.or_u32s(acc, simd.xor_u32s(v, ones));
        }
        let mut scalar = reduce_or_u32s::<S>(acc);
        for &x in tail {
            scalar |= x ^ 1;
        }
        scalar
    }
}

#[inline(always)]
fn reduce_or_u32s<S: Simd>(v: S::u32s) -> u32 {
    let mut buf = [0_u32; 16];
    let (lanes, _) = S::as_mut_simd_u32s(&mut buf);
    lanes[0] = v;
    let mut out = 0_u32;
    for &lane in &buf[..S::U32_LANES] {
        out |= lane;
    }
    out
}

struct FillU32<'a>(&'a mut [u32; BLOCK_LEN], u32);

impl WithSimd for FillU32<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        fill_u32_with_simd(simd, self.0, self.1);
    }
}

#[inline(always)]
fn fill_u32_with_simd<S: Simd>(simd: S, out: &mut [u32; BLOCK_LEN], val: u32) {
    let (head, tail) = S::as_mut_simd_u32s(out);
    let splat = simd.splat_u32s(val);
    for slot in head {
        *slot = splat;
    }
    for slot in tail {
        *slot = val;
    }
}

#[cfg(not(target_arch = "aarch64"))]
struct UnpackTfsBatchFallbackKernel<'a>(&'a [TfBlockHeader], &'a [u8], &'a mut [[u32; BLOCK_LEN]]);

#[cfg(not(target_arch = "aarch64"))]
impl WithSimd for UnpackTfsBatchFallbackKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        unpack_tfs_batch_with_ops(ScalarLaneOps, simd, self.0, self.1, self.2);
    }
}

#[inline(always)]
fn decode_quad(src: &[u8; 16]) -> u32x4 {
    let v: u32x4 = pulp::cast(*src);
    #[cfg(target_endian = "big")]
    let v = u32x4(v.0.to_le(), v.1.to_le(), v.2.to_le(), v.3.to_le());
    v
}

#[inline(always)]
fn encode_quad(v: u32x4, dst: &mut [u8; 16]) {
    #[cfg(target_endian = "big")]
    let v = u32x4(v.0.to_le(), v.1.to_le(), v.2.to_le(), v.3.to_le());
    *dst = pulp::cast(v);
}

#[inline(always)]
fn as_quads(values: &[u32; BLOCK_LEN]) -> &[u32x4; QUADS_PER_BLOCK] {
    bytemuck::cast_slice::<u32, u32x4>(values)
        .try_into()
        .expect("128 u32s is exactly 32 u32x4 quads")
}

#[inline(always)]
fn as_quads_mut(values: &mut [u32; BLOCK_LEN]) -> &mut [u32x4; QUADS_PER_BLOCK] {
    bytemuck::cast_slice_mut::<u32, u32x4>(values)
        .try_into()
        .expect("128 u32s is exactly 32 u32x4 quads")
}

#[inline(always)]
fn intra_prefix4<L: Bp128LaneOps>(ops: L, v: u32x4) -> u32x4 {
    let s1 = ops.add(v, ops.shift_lanes_right_1_zero(v));
    ops.add(s1, ops.shift_lanes_right_2_zero(s1))
}

#[inline(always)]
fn pack_step<L: Bp128LaneOps, const B: usize, const K: usize>(
    ops: L,
    in_quads: &[u32x4; QUADS_PER_BLOCK],
    out_quads: &mut [[u8; 16]],
    acc: &mut u32x4,
    mask_v: u32x4,
) {
    const {
        assert!(B >= 1 && B <= 31);
        assert!(K < QUADS_PER_BLOCK);
    }
    let bit_pos = K * B;
    let w = bit_pos / 32;
    let o = bit_pos % 32;
    let straddles = o + B > 32;
    let completes_word = o + B >= 32;
    let shr_amt = if straddles { (32 - o) as u32 } else { 0 };

    let v = ops.and(in_quads[K], mask_v);
    if o == 0 {
        *acc = v;
    } else {
        *acc = ops.or(*acc, shl_imm(ops, v, o as u32));
    }
    if completes_word {
        encode_quad(*acc, &mut out_quads[w]);
        if straddles {
            *acc = shr_imm(ops, v, shr_amt);
        }
    }
}

#[inline(never)]
fn pack_zero<L: Bp128LaneOps>(_ops: L, _values: &[u32; BLOCK_LEN], _out: &mut [u8]) {}

#[inline(never)]
fn pack_32<L: Bp128LaneOps>(_ops: L, values: &[u32; BLOCK_LEN], out: &mut [u8]) {
    let in_quads = as_quads(values);
    let (out_quads, _) = out[..512].as_chunks_mut::<16>();
    for (&src, dst) in in_quads.iter().zip(out_quads.iter_mut()) {
        encode_quad(src, dst);
    }
}

#[inline(never)]
fn pack_const<L: Bp128LaneOps, const B: usize>(ops: L, values: &[u32; BLOCK_LEN], out: &mut [u8]) {
    let in_quads = as_quads(values);
    let (out_quads, _) = out[..B * 16].as_chunks_mut::<16>();
    assert_eq!(out_quads.len(), B);

    let mask_v = ops.splat((1_u32 << B) - 1);
    let mut acc = ops.splat(0);
    macro_rules! step {
        ($k:expr) => {
            pack_step::<L, B, $k>(ops, in_quads, out_quads, &mut acc, mask_v);
        };
    }
    step!(0);
    step!(1);
    step!(2);
    step!(3);
    step!(4);
    step!(5);
    step!(6);
    step!(7);
    step!(8);
    step!(9);
    step!(10);
    step!(11);
    step!(12);
    step!(13);
    step!(14);
    step!(15);
    step!(16);
    step!(17);
    step!(18);
    step!(19);
    step!(20);
    step!(21);
    step!(22);
    step!(23);
    step!(24);
    step!(25);
    step!(26);
    step!(27);
    step!(28);
    step!(29);
    step!(30);
    step!(31);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn unpack_step<L: Bp128LaneOps, const B: usize, const K: usize, const DELTA: bool>(
    ops: L,
    in_quads: &[[u8; 16]],
    out_quads: &mut [u32x4; QUADS_PER_BLOCK],
    quad_totals: &mut [u32; QUADS_PER_BLOCK],
    cur: &mut u32x4,
    mask_v: u32x4,
) {
    const {
        assert!(B >= 1 && B <= 31);
        assert!(K < QUADS_PER_BLOCK);
    }
    let bit_pos = K * B;
    let w = bit_pos / 32;
    let o = bit_pos % 32;
    let straddles = o + B > 32;
    let next_w = if straddles { w + 1 } else { w };
    let shl_amt = if straddles { (32 - o) as u32 } else { 0 };
    let need_mask = o + B != 32;

    if K > 0 && o == 0 {
        *cur = decode_quad(&in_quads[w]);
    }

    let val = if straddles {
        let next = decode_quad(&in_quads[next_w]);
        let lo = shr_imm(ops, *cur, o as u32);
        let hi = shl_imm(ops, next, shl_amt);
        *cur = next;
        ops.and(ops.or(lo, hi), mask_v)
    } else {
        let shifted = if o == 0 {
            *cur
        } else {
            shr_imm(ops, *cur, o as u32)
        };
        if need_mask {
            ops.and(shifted, mask_v)
        } else {
            shifted
        }
    };

    if DELTA {
        let p = intra_prefix4(ops, val);
        out_quads[K] = p;
        quad_totals[K] = p.3;
    } else {
        out_quads[K] = val;
    }
}

/// Completes level-2 and level-3 fused SIMD prefix-sum across the 32 intra-prefixed quads.
#[inline(always)]
fn apply_fused_prefix_carries<L: Bp128LaneOps>(
    ops: L,
    base_doc_id: u32,
    quad_totals: &[u32; QUADS_PER_BLOCK],
    out_quads: &mut [u32x4; QUADS_PER_BLOCK],
) {
    let total_groups: &[u32x4; 8] = bytemuck::cast_slice::<u32, u32x4>(quad_totals)
        .try_into()
        .expect("32 u32s is exactly 8 u32x4 groups");
    let mut rel_excl = [ops.splat(0); 8];
    let mut group_sums = [0_u32; 8];

    for g in 0..8 {
        let p = intra_prefix4(ops, total_groups[g]);
        group_sums[g] = p.3;
        rel_excl[g] = ops.shift_lanes_right_1_zero(p);
    }

    let mut group_bases = [0_u32; 8];
    let mut running = base_doc_id;
    for g in 0..8 {
        group_bases[g] = running;
        running = running.wrapping_add(group_sums[g]);
    }

    for g in 0..8 {
        let carries = ops.add(rel_excl[g], ops.splat(group_bases[g]));
        let base_q = g * 4;
        out_quads[base_q] = ops.add(out_quads[base_q], ops.splat(carries.0));
        out_quads[base_q + 1] = ops.add(out_quads[base_q + 1], ops.splat(carries.1));
        out_quads[base_q + 2] = ops.add(out_quads[base_q + 2], ops.splat(carries.2));
        out_quads[base_q + 3] = ops.add(out_quads[base_q + 3], ops.splat(carries.3));
    }
}

#[inline(never)]
fn unpack_zero<L: Bp128LaneOps, const DELTA: bool>(
    ops: L,
    _input: &[u8],
    base_doc_id: u32,
    out: &mut [u32; BLOCK_LEN],
) {
    let fill = ops.splat(if DELTA { base_doc_id } else { 0 });
    let out_quads = as_quads_mut(out);
    for slot in out_quads.iter_mut() {
        *slot = fill;
    }
}

#[inline(never)]
fn unpack_32<L: Bp128LaneOps, const DELTA: bool>(
    ops: L,
    input: &[u8],
    base_doc_id: u32,
    out: &mut [u32; BLOCK_LEN],
) {
    let (in_quads, _) = input[..512].as_chunks::<16>();
    let out_quads = as_quads_mut(out);
    if DELTA {
        let mut quad_totals = [0_u32; QUADS_PER_BLOCK];
        for (k, src) in in_quads.iter().enumerate() {
            let p = intra_prefix4(ops, decode_quad(src));
            out_quads[k] = p;
            quad_totals[k] = p.3;
        }
        apply_fused_prefix_carries(ops, base_doc_id, &quad_totals, out_quads);
    } else {
        for (src, dst) in in_quads.iter().zip(out_quads.iter_mut()) {
            *dst = decode_quad(src);
        }
    }
}

#[inline(never)]
fn unpack_const<L: Bp128LaneOps, const B: usize, const DELTA: bool>(
    ops: L,
    input: &[u8],
    base_doc_id: u32,
    out: &mut [u32; BLOCK_LEN],
) {
    let (in_quads, _) = input[..B * 16].as_chunks::<16>();
    assert_eq!(in_quads.len(), B);
    let out_quads = as_quads_mut(out);

    let mask_v = ops.splat((1_u32 << B) - 1);
    let mut quad_totals = [0_u32; QUADS_PER_BLOCK];
    let mut cur = decode_quad(&in_quads[0]);

    macro_rules! step {
        ($k:expr) => {
            unpack_step::<L, B, $k, DELTA>(
                ops,
                in_quads,
                out_quads,
                &mut quad_totals,
                &mut cur,
                mask_v,
            );
        };
    }
    step!(0);
    step!(1);
    step!(2);
    step!(3);
    step!(4);
    step!(5);
    step!(6);
    step!(7);
    step!(8);
    step!(9);
    step!(10);
    step!(11);
    step!(12);
    step!(13);
    step!(14);
    step!(15);
    step!(16);
    step!(17);
    step!(18);
    step!(19);
    step!(20);
    step!(21);
    step!(22);
    step!(23);
    step!(24);
    step!(25);
    step!(26);
    step!(27);
    step!(28);
    step!(29);
    step!(30);
    step!(31);

    if DELTA {
        apply_fused_prefix_carries(ops, base_doc_id, &quad_totals, out_quads);
    }
}

type PackFn<L> = fn(L, &[u32; BLOCK_LEN], &mut [u8]);
type UnpackFn<L> = fn(L, &[u8], u32, &mut [u32; BLOCK_LEN]);

const fn pack_table<L: Bp128LaneOps>() -> [PackFn<L>; 33] {
    [
        pack_zero::<L>,
        pack_const::<L, 1>,
        pack_const::<L, 2>,
        pack_const::<L, 3>,
        pack_const::<L, 4>,
        pack_const::<L, 5>,
        pack_const::<L, 6>,
        pack_const::<L, 7>,
        pack_const::<L, 8>,
        pack_const::<L, 9>,
        pack_const::<L, 10>,
        pack_const::<L, 11>,
        pack_const::<L, 12>,
        pack_const::<L, 13>,
        pack_const::<L, 14>,
        pack_const::<L, 15>,
        pack_const::<L, 16>,
        pack_const::<L, 17>,
        pack_const::<L, 18>,
        pack_const::<L, 19>,
        pack_const::<L, 20>,
        pack_const::<L, 21>,
        pack_const::<L, 22>,
        pack_const::<L, 23>,
        pack_const::<L, 24>,
        pack_const::<L, 25>,
        pack_const::<L, 26>,
        pack_const::<L, 27>,
        pack_const::<L, 28>,
        pack_const::<L, 29>,
        pack_const::<L, 30>,
        pack_const::<L, 31>,
        pack_32::<L>,
    ]
}

const fn unpack_table<L: Bp128LaneOps, const DELTA: bool>() -> [UnpackFn<L>; 33] {
    [
        unpack_zero::<L, DELTA>,
        unpack_const::<L, 1, DELTA>,
        unpack_const::<L, 2, DELTA>,
        unpack_const::<L, 3, DELTA>,
        unpack_const::<L, 4, DELTA>,
        unpack_const::<L, 5, DELTA>,
        unpack_const::<L, 6, DELTA>,
        unpack_const::<L, 7, DELTA>,
        unpack_const::<L, 8, DELTA>,
        unpack_const::<L, 9, DELTA>,
        unpack_const::<L, 10, DELTA>,
        unpack_const::<L, 11, DELTA>,
        unpack_const::<L, 12, DELTA>,
        unpack_const::<L, 13, DELTA>,
        unpack_const::<L, 14, DELTA>,
        unpack_const::<L, 15, DELTA>,
        unpack_const::<L, 16, DELTA>,
        unpack_const::<L, 17, DELTA>,
        unpack_const::<L, 18, DELTA>,
        unpack_const::<L, 19, DELTA>,
        unpack_const::<L, 20, DELTA>,
        unpack_const::<L, 21, DELTA>,
        unpack_const::<L, 22, DELTA>,
        unpack_const::<L, 23, DELTA>,
        unpack_const::<L, 24, DELTA>,
        unpack_const::<L, 25, DELTA>,
        unpack_const::<L, 26, DELTA>,
        unpack_const::<L, 27, DELTA>,
        unpack_const::<L, 28, DELTA>,
        unpack_const::<L, 29, DELTA>,
        unpack_const::<L, 30, DELTA>,
        unpack_const::<L, 31, DELTA>,
        unpack_32::<L, DELTA>,
    ]
}

#[inline(always)]
fn pack_block_with_ops<L: Bp128LaneOps>(
    ops: L,
    values: &[u32; BLOCK_LEN],
    bit_width: u8,
    out: &mut [u8],
) {
    let table = const { pack_table::<L>() };
    table[bit_width as usize](ops, values, out);
}

#[inline(always)]
fn unpack_block_with_ops<L: Bp128LaneOps, const DELTA: bool>(
    ops: L,
    bit_width: u8,
    input: &[u8],
    base_doc_id: u32,
    out: &mut [u32; BLOCK_LEN],
) {
    let table = const { unpack_table::<L, DELTA>() };
    table[bit_width as usize](ops, input, base_doc_id, out);
}

#[inline(always)]
fn unpack_raw_batch_with_ops<L: Bp128LaneOps>(
    ops: L,
    bit_widths: &[u8],
    input: &[u8],
    out_blocks: &mut [[u32; BLOCK_LEN]],
) {
    let table = const { unpack_table::<L, false>() };
    let mut offset = 0usize;
    for (&bw, block) in bit_widths.iter().zip(out_blocks.iter_mut()) {
        let len = encoded_bytes(bw);
        table[bw as usize](ops, &input[offset..offset + len], 0, block);
        offset += len;
    }
}

#[inline(always)]
fn unpack_doc_ids_batch_with_ops<L: Bp128LaneOps>(
    ops: L,
    initial_base: u32,
    bit_widths: &[u8],
    input: &[u8],
    out_blocks: &mut [[u32; BLOCK_LEN]],
) {
    let table = const { unpack_table::<L, true>() };
    let mut offset = 0usize;
    let mut base = initial_base;
    for (&bw, block) in bit_widths.iter().zip(out_blocks.iter_mut()) {
        let len = encoded_bytes(bw);
        table[bw as usize](ops, &input[offset..offset + len], base, block);
        base = block[BLOCK_LEN - 1];
        offset += len;
    }
}

#[inline(always)]
fn unpack_tfs_batch_with_ops<L: Bp128LaneOps, S: Simd>(
    ops: L,
    simd: S,
    headers: &[TfBlockHeader],
    input: &[u8],
    out_blocks: &mut [[u32; BLOCK_LEN]],
) {
    let table = const { unpack_table::<L, false>() };
    let mut offset = 0usize;
    for (&hdr, block) in headers.iter().zip(out_blocks.iter_mut()) {
        if hdr.all_tf_one {
            fill_u32_with_simd(simd, block, 1);
        } else {
            let len = encoded_bytes(hdr.bit_width);
            table[hdr.bit_width as usize](ops, &input[offset..offset + len], 0, block);
            offset += len;
        }
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{QuorixRng, SimRng};

    use super::*;

    #[test]
    fn round_trip_raw_every_bit_width_0_to_32() {
        let codec = Bp128Codec::new();
        let scalar = Bp128Codec::scalar();
        let mut buf = [0_u8; MAX_ENCODED_BYTES];
        let mut scalar_buf = [0_u8; MAX_ENCODED_BYTES];
        let mut rng = SimRng::from_seed(0x1234_5678_9ABC_DEF0);

        for bw in 0..=32_u8 {
            let max_val: u32 = if bw == 0 {
                0
            } else if bw == 32 {
                u32::MAX
            } else {
                (1_u32 << bw) - 1
            };

            let mut input = [0_u32; BLOCK_LEN];
            for (i, slot) in input.iter_mut().enumerate() {
                *slot = match i % 7 {
                    0 => max_val,
                    1 => 0,
                    2 => max_val & 0xAAAA_AAAA,
                    3 => max_val & 0x5555_5555,
                    4 if bw > 0 => 1_u32 << (bw - 1),
                    _ => rng.next_u32() & max_val,
                };
            }
            if bw > 0 {
                input[bw as usize % BLOCK_LEN] |= 1_u32 << (bw - 1);
            }

            let (packed_bw, written) = codec.pack_raw(&input, &mut buf).expect("pack");
            let (scalar_bw, scalar_written) = scalar
                .pack_raw(&input, &mut scalar_buf)
                .expect("scalar pack");
            assert_eq!(packed_bw, bw);
            assert_eq!(scalar_bw, bw);
            assert_eq!(written, encoded_bytes(bw));
            assert_eq!(written, scalar_written);
            assert_eq!(&buf[..written], &scalar_buf[..scalar_written]);

            let mut decoded = [0xDEAD_BEEF_u32; BLOCK_LEN];
            let read = codec
                .unpack_raw(packed_bw, &buf[..written], &mut decoded)
                .expect("unpack");
            assert_eq!(read, written);
            assert_eq!(decoded, input, "mismatch at bit_width={bw}");

            let mut scalar_decoded = [0xBEEF_DEAD_u32; BLOCK_LEN];
            let scalar_read = scalar
                .unpack_raw(packed_bw, &buf[..written], &mut scalar_decoded)
                .expect("scalar unpack");
            assert_eq!(scalar_read, written);
            assert_eq!(scalar_decoded, input, "scalar mismatch at bit_width={bw}");
        }
    }

    #[test]
    fn round_trip_doc_ids_every_bit_width_and_simd_scalar_parity() {
        let codec = Bp128Codec::new();
        let scalar = Bp128Codec::scalar();
        let mut buf = [0_u8; MAX_ENCODED_BYTES];
        let mut scalar_buf = [0_u8; MAX_ENCODED_BYTES];
        let mut rng = SimRng::from_seed(0xCAFE_BABE_0001_0002);

        for bw in 0..=32_u8 {
            let mask: u32 = if bw == 0 {
                0
            } else if bw == 32 {
                u32::MAX
            } else {
                (1_u32 << bw) - 1
            };

            let base: u32 = if bw >= 25 { 17 } else { 1_000_000 };
            let mut doc_ids = [0_u32; BLOCK_LEN];
            let mut running = base;
            for (i, slot) in doc_ids.iter_mut().enumerate() {
                let mut delta = if bw == 0 {
                    0
                } else if bw >= 26 {
                    if i == 17 {
                        1_u32 << (bw - 1)
                    } else {
                        ((rng.next_u32() & mask) >> 8).max(1)
                    }
                } else {
                    (rng.next_u32() & mask).max(1)
                };
                if i == 3 && bw > 0 && bw < 26 {
                    delta |= 1_u32 << (bw - 1);
                }
                running = running
                    .checked_add(delta)
                    .expect("synthetic docID overflow");
                *slot = running;
            }

            let (packed_bw, written) = codec.pack_doc_ids(base, &doc_ids, &mut buf).expect("pack");
            let (scalar_bw, scalar_written) = scalar
                .pack_doc_ids(base, &doc_ids, &mut scalar_buf)
                .expect("scalar pack");
            assert_eq!(packed_bw, bw);
            assert_eq!(scalar_bw, bw);
            assert_eq!(&buf[..written], &scalar_buf[..scalar_written]);

            let mut decoded = [0_u32; BLOCK_LEN];
            let consumed = codec
                .unpack_doc_ids(base, packed_bw, &buf[..written], &mut decoded)
                .expect("unpack");
            assert_eq!(consumed, written);
            assert_eq!(decoded, doc_ids, "docID mismatch at bit_width={bw}");

            let mut scalar_decoded = [0_u32; BLOCK_LEN];
            let scalar_consumed = scalar
                .unpack_doc_ids(base, packed_bw, &buf[..written], &mut scalar_decoded)
                .expect("scalar unpack");
            assert_eq!(scalar_consumed, written);
            assert_eq!(scalar_decoded, doc_ids);
        }
    }

    #[test]
    fn batch_doc_ids_chain_across_16_blocks() {
        let codec = Bp128Codec::new();
        let num_blocks = 16usize;
        let mut rng = SimRng::from_seed(0x5555_6666_7777_8888);
        let initial_base = 42_000_u32;

        let mut expected_blocks = vec![[0_u32; BLOCK_LEN]; num_blocks];
        let mut bit_widths = Vec::with_capacity(num_blocks);
        let mut encoded_stream = Vec::new();
        let mut block_buf = [0_u8; MAX_ENCODED_BYTES];

        let mut base = initial_base;
        for (b_idx, expected_block) in expected_blocks.iter_mut().enumerate() {
            let mut running = base;
            let shift = (b_idx % 12) + 1;
            let mask = (1_u32 << shift) - 1;
            for slot in expected_block.iter_mut() {
                let delta = (rng.next_u32() & mask).max(1);
                running += delta;
                *slot = running;
            }
            let (bw, n) = codec
                .pack_doc_ids(base, expected_block, &mut block_buf)
                .expect("pack block");
            bit_widths.push(bw);
            encoded_stream.extend_from_slice(&block_buf[..n]);
            base = expected_block[BLOCK_LEN - 1];
        }

        let mut decoded_blocks = vec![[0_u32; BLOCK_LEN]; num_blocks];
        let consumed = codec
            .unpack_doc_ids_batch(
                initial_base,
                &bit_widths,
                &encoded_stream,
                &mut decoded_blocks,
            )
            .expect("unpack batch");
        assert_eq!(consumed, encoded_stream.len());
        assert_eq!(decoded_blocks, expected_blocks);

        // Exercise unpack_raw_batch as well for complete coverage.
        let mut raw_blocks = vec![[0_u32; BLOCK_LEN]; num_blocks];
        let raw_consumed = codec
            .unpack_raw_batch(&bit_widths, &encoded_stream, &mut raw_blocks)
            .expect("unpack raw batch");
        assert_eq!(raw_consumed, encoded_stream.len());
        let mut prev = initial_base;
        for (raw, expected) in raw_blocks.iter().zip(expected_blocks.iter()) {
            for (&d, &doc) in raw.iter().zip(expected.iter()) {
                assert_eq!(prev + d, doc);
                prev = doc;
            }
        }
    }

    #[test]
    fn tf_all_one_fast_path_and_mixed_tfs() {
        let codec = Bp128Codec::new();
        let ones = [1_u32; BLOCK_LEN];
        let mut buf = [0_u8; MAX_ENCODED_BYTES];

        let (hdr, written) = codec.pack_tfs(&ones, &mut buf).expect("pack ones");
        assert!(hdr.all_tf_one);
        assert_eq!(hdr.bit_width, 0);
        assert_eq!(written, 0);
        assert_eq!(hdr.encoded_len(), 0);

        let mut decoded = [99_u32; BLOCK_LEN];
        let consumed = codec
            .unpack_tfs(hdr, &[], &mut decoded)
            .expect("unpack ones");
        assert_eq!(consumed, 0);
        assert_eq!(decoded, ones);

        let mut mixed = [1_u32; BLOCK_LEN];
        mixed[0] = 0;
        mixed[63] = 500;
        mixed[127] = 17;
        let (hdr2, written2) = codec.pack_tfs(&mixed, &mut buf).expect("pack mixed");
        assert!(!hdr2.all_tf_one);
        assert_eq!(hdr2.bit_width, 9);
        assert_eq!(written2, 9 * 16);

        let mut out_blocks = [[0_u32; BLOCK_LEN]; 2];
        let mut stream = Vec::new();
        stream.extend_from_slice(&buf[..written2]);
        let batch_consumed = codec
            .unpack_tfs_batch(&[hdr, hdr2], &stream, &mut out_blocks)
            .expect("unpack tf batch");
        assert_eq!(batch_consumed, written2);
        assert_eq!(out_blocks[0], ones);
        assert_eq!(out_blocks[1], mixed);
    }

    #[test]
    fn error_handling_and_quorix_error_conversion() {
        let codec = Bp128Codec::default();
        let mut buf = [0_u8; 32];
        let mut out = [0_u32; BLOCK_LEN];
        let vals = [100_u32; BLOCK_LEN];

        let err_bw = codec
            .pack_raw_with_width(&vals, 33, &mut buf)
            .expect_err("bit width 33 rejected");
        assert_eq!(err_bw, Bp128Error::InvalidBitWidth(33));
        assert!(matches!(
            QuorixError::from(err_bw),
            QuorixError::StorageCorruption { .. }
        ));

        let err_val = codec
            .pack_raw_with_width(&vals, 4, &mut [0_u8; 64])
            .expect_err("value overflow rejected");
        assert_eq!(
            err_val,
            Bp128Error::ValueExceedsBitWidth {
                bit_width: 4,
                required: 7
            }
        );
        assert!(matches!(
            QuorixError::from(err_val),
            QuorixError::IllegalArgument { .. }
        ));

        let err_buf = codec
            .pack_raw_with_width(&vals, 8, &mut buf)
            .expect_err("short output rejected");
        assert_eq!(
            err_buf,
            Bp128Error::BufferTooSmall {
                expected: 128,
                actual: 32
            }
        );
        assert!(matches!(
            QuorixError::from(err_buf),
            QuorixError::StorageCorruption { .. }
        ));

        assert_eq!(
            codec.unpack_raw(8, &buf, &mut out),
            Err(Bp128Error::BufferTooSmall {
                expected: 128,
                actual: 32
            })
        );

        let mut bad_docs = [10_u32; BLOCK_LEN];
        bad_docs[5] = 9;
        let err_mono = codec
            .pack_doc_ids(10, &bad_docs, &mut [0_u8; MAX_ENCODED_BYTES])
            .expect_err("non-monotonic rejected");
        assert_eq!(err_mono, Bp128Error::NonMonotonicDocIds);
        assert!(matches!(
            QuorixError::from(err_mono),
            QuorixError::IllegalArgument { .. }
        ));
        assert_eq!(
            codec.pack_doc_ids(11, &[10_u32; BLOCK_LEN], &mut [0_u8; MAX_ENCODED_BYTES]),
            Err(Bp128Error::NonMonotonicDocIds)
        );

        let miri_arch = Bp128Codec::with_arch(Arch::Scalar);
        #[cfg(miri)]
        assert!(matches!(codec.arch(), Arch::Scalar));
        assert!(matches!(miri_arch.arch(), Arch::Scalar));
    }

    #[test]
    fn unpack_one_matches_full_block_for_every_width_and_index() {
        let codec = Bp128Codec::new();
        let mut buf = [0_u8; MAX_ENCODED_BYTES];
        let mut unpacked = [0_u32; BLOCK_LEN];
        for bw in 0..=MAX_BIT_WIDTH {
            let mask = if bw == 32 {
                u32::MAX
            } else {
                (1_u32 << bw) - 1
            };
            let values: [u32; BLOCK_LEN] =
                std::array::from_fn(|i| (i as u32).wrapping_mul(2_654_435_761) & mask);
            let written = codec
                .pack_raw_with_width(&values, bw, &mut buf)
                .expect("pack_raw_with_width");
            codec
                .unpack_raw(bw, &buf[..written], &mut unpacked)
                .expect("unpack_raw");
            for (idx, &expected) in unpacked.iter().enumerate() {
                assert_eq!(
                    unpack_one(bw, &buf[..written], idx).expect("unpack_one"),
                    expected,
                    "mismatch for bw={bw}, idx={idx}"
                );
            }
        }
    }
}
