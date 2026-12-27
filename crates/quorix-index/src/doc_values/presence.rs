//! Per-4096-doc presence bitmaps and 1024-doc `SelectionMask` SIMD intersection
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::fmt;

use pulp::{Arch, Simd, WithSimd};
use quorix_common::SELECTION_MASK_WORDS;

use crate::doc_values::format::{
    DOC_VALUES_BLOCK_DOCS, DocValuesError, PRESENCE_BITMAP_BYTES, PRESENCE_BITMAP_WORDS,
};

/// Wire discriminant describing the presence bitmap encoding for a 4096-doc block.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresenceKind {
    /// Every valid document in the block has at least one value (`0` bitmap bytes).
    AllPresent = 0,
    /// Zero documents in the block have a value (`0` bitmap bytes).
    AllMissing = 1,
    /// Explicit 512-byte (`[u64; 64]`, 64B-aligned) bitmap following the 64B block header.
    Bitmap = 2,
}

impl PresenceKind {
    /// Returns the wire discriminant byte.
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte into a validated [`PresenceKind`].
    pub fn try_from_u8(raw: u8) -> Result<Self, DocValuesError> {
        match raw {
            0 => Ok(Self::AllPresent),
            1 => Ok(Self::AllMissing),
            2 => Ok(Self::Bitmap),
            _ => Err(DocValuesError::InvalidPresenceKind { raw }),
        }
    }

    /// Returns the exact encoded byte length of the presence payload (`0` or `512`).
    #[must_use]
    #[inline]
    pub const fn encoded_bytes(self) -> usize {
        match self {
            Self::AllPresent | Self::AllMissing => 0,
            Self::Bitmap => PRESENCE_BITMAP_BYTES,
        }
    }
}

impl fmt::Display for PresenceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::AllPresent => "ALL_PRESENT",
            Self::AllMissing => "ALL_MISSING",
            Self::Bitmap => "BITMAP",
        };
        f.write_str(name)
    }
}

impl TryFrom<u8> for PresenceKind {
    type Error = DocValuesError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

/// Owned 4096-bit (`[u64; 64]` = `512 B`) presence bitmap used during block encoding and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresenceBitmap {
    words: [u64; PRESENCE_BITMAP_WORDS],
}

impl Default for PresenceBitmap {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl PresenceBitmap {
    /// Creates an empty bitmap with all 4096 bits cleared.
    #[must_use]
    #[inline]
    pub const fn new_empty() -> Self {
        Self {
            words: [0u64; PRESENCE_BITMAP_WORDS],
        }
    }

    /// Creates a bitmap with the first `block_docs` bits set (`<= 4096`) and tail bits cleared.
    #[must_use]
    pub fn new_all_set(block_docs: usize) -> Self {
        assert!(block_docs <= DOC_VALUES_BLOCK_DOCS);
        let mut bitmap = Self::new_empty();
        let full_words = block_docs / 64;
        for word in &mut bitmap.words[..full_words] {
            *word = u64::MAX;
        }
        let rem = block_docs % 64;
        if rem != 0 {
            bitmap.words[full_words] = (1u64 << rem) - 1;
        }
        bitmap
    }

    /// Sets bit `local_doc` (`< 4096`).
    #[inline]
    pub fn set(&mut self, local_doc: usize) {
        debug_assert!(local_doc < DOC_VALUES_BLOCK_DOCS);
        self.words[local_doc >> 6] |= 1u64 << (local_doc & 63);
    }

    /// Returns `true` if bit `local_doc` (`< 4096`) is set.
    #[must_use]
    #[inline]
    pub fn is_set(&self, local_doc: usize) -> bool {
        debug_assert!(local_doc < DOC_VALUES_BLOCK_DOCS);
        ((self.words[local_doc >> 6] >> (local_doc & 63)) & 1) != 0
    }

    /// Returns the total number of set bits across all 64 words.
    #[must_use]
    #[inline]
    pub fn count_ones(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }

    /// Classifies this bitmap into [`PresenceKind::AllPresent`], [`PresenceKind::AllMissing`], or
    /// [`PresenceKind::Bitmap`] for a block containing `block_docs` valid documents.
    #[must_use]
    pub fn classify(&self, block_docs: usize) -> PresenceKind {
        let present = self.count_ones() as usize;
        if present == 0 {
            PresenceKind::AllMissing
        } else if present == block_docs {
            PresenceKind::AllPresent
        } else {
            PresenceKind::Bitmap
        }
    }

    /// Serializes the bitmap into its 512-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; PRESENCE_BITMAP_BYTES] {
        let mut out = [0u8; PRESENCE_BITMAP_BYTES];
        for (i, &word) in self.words.iter().enumerate() {
            let start = i * 8;
            out[start..start + 8].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Decodes a 512-byte Little-Endian presence bitmap.
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8; PRESENCE_BITMAP_BYTES]) -> Self {
        let mut words = [0u64; PRESENCE_BITMAP_WORDS];
        for (i, word) in words.iter_mut().enumerate() {
            let start = i * 8;
            *word = u64::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]);
        }
        Self { words }
    }

    /// Ensures padding bits `>= block_docs` are zero so corrupt tail bits are rejected on open.
    pub fn validate_tail_zero(
        &self,
        block_docs: usize,
        block_idx: usize,
    ) -> Result<(), DocValuesError> {
        let full_words = block_docs / 64;
        let rem = block_docs % 64;
        if rem != 0 {
            let valid_mask = (1u64 << rem) - 1;
            if (self.words[full_words] & !valid_mask) != 0 {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: format!(
                        "presence bitmap contains set padding bits past doc {block_docs}"
                    ),
                });
            }
            for &word in &self.words[full_words + 1..] {
                if word != 0 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "presence bitmap contains non-zero padding word past doc {block_docs}"
                        ),
                    });
                }
            }
        } else {
            for &word in &self.words[full_words..] {
                if word != 0 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "presence bitmap contains non-zero padding word past doc {block_docs}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Zero-copy view over a block's presence metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresenceSlice<'a> {
    /// Every valid document in the block has a value.
    AllPresent,
    /// No document in the block has a value.
    AllMissing,
    /// Borrowed 512-byte Little-Endian presence bitmap.
    Bitmap(&'a [u8; PRESENCE_BITMAP_BYTES]),
}

impl<'a> PresenceSlice<'a> {
    /// Returns the borrowed 512-byte bitmap slice if [`Self::Bitmap`].
    #[must_use]
    #[inline]
    pub const fn bitmap_bytes(&self) -> Option<&'a [u8; PRESENCE_BITMAP_BYTES]> {
        match self {
            Self::Bitmap(bytes) => Some(bytes),
            Self::AllPresent | Self::AllMissing => None,
        }
    }

    /// Returns `true` if `local_doc` (`< block_docs`) is marked present.
    #[must_use]
    #[inline]
    pub fn is_present(&self, local_doc: usize, block_docs: usize) -> bool {
        if local_doc >= block_docs {
            return false;
        }
        match self {
            Self::AllPresent => true,
            Self::AllMissing => false,
            Self::Bitmap(bytes) => {
                let byte = bytes[local_doc >> 3];
                ((byte >> (local_doc & 7)) & 1) != 0
            }
        }
    }

    /// Loads the 16 `u64` words corresponding to 1024-doc `sub_batch` (`0..4`).
    #[must_use]
    #[inline]
    pub fn sub_batch_words_1024(&self, sub_batch: usize) -> [u64; SELECTION_MASK_WORDS] {
        debug_assert!(sub_batch < 4);
        match self {
            Self::AllPresent => [u64::MAX; SELECTION_MASK_WORDS],
            Self::AllMissing => [0u64; SELECTION_MASK_WORDS],
            Self::Bitmap(bytes) => {
                let base_byte = sub_batch * SELECTION_MASK_WORDS * 8;
                let mut words = [0u64; SELECTION_MASK_WORDS];
                for (i, word) in words.iter_mut().enumerate() {
                    let s = base_byte + i * 8;
                    *word = u64::from_le_bytes([
                        bytes[s],
                        bytes[s + 1],
                        bytes[s + 2],
                        bytes[s + 3],
                        bytes[s + 4],
                        bytes[s + 5],
                        bytes[s + 6],
                        bytes[s + 7],
                    ]);
                }
                words
            }
        }
    }

    /// Intersects `live_mask` with this block's presence bits for 1024-doc `sub_batch` (`0..4`)
    /// and `valid_docs` (`0..=1024`), writing `out_presence` and returning the active doc count.
    pub fn and_with_live_mask_1024(
        &self,
        sub_batch: usize,
        valid_docs: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        arch: Arch,
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
    ) -> u32 {
        if valid_docs == 0 {
            *out_presence = [0u64; SELECTION_MASK_WORDS];
            return 0;
        }
        match self {
            Self::AllMissing => {
                *out_presence = [0u64; SELECTION_MASK_WORDS];
                0
            }
            Self::AllPresent => {
                if valid_docs >= 1024 && live_mask.iter().all(|&w| w == u64::MAX) {
                    *out_presence = *live_mask;
                    return 1024;
                }
                let valid_mask = valid_doc_mask_1024(valid_docs);
                arch.dispatch(And2Mask1024Kernel {
                    a: live_mask,
                    b: &valid_mask,
                    out: out_presence,
                })
            }
            Self::Bitmap(_) => {
                let bmp = self.sub_batch_words_1024(sub_batch);
                let valid_mask = valid_doc_mask_1024(valid_docs);
                arch.dispatch(And3Mask1024Kernel {
                    a: live_mask,
                    b: &bmp,
                    c: &valid_mask,
                    out: out_presence,
                })
            }
        }
    }
}

/// Validates in-place that all padding bits `>= block_docs` in a raw 512B presence bitmap are zero
/// (zero allocation/copy fast path returning immediately for full 4096-doc blocks).
pub fn validate_bitmap_tail_zero_bytes(
    bytes: &[u8; PRESENCE_BITMAP_BYTES],
    block_docs: usize,
    block_idx: usize,
) -> Result<(), DocValuesError> {
    if block_docs >= DOC_VALUES_BLOCK_DOCS {
        return Ok(());
    }
    let first_byte = block_docs / 8;
    let rem_bits = block_docs % 8;
    if rem_bits != 0 {
        let valid_mask = (1u8 << rem_bits) - 1;
        if (bytes[first_byte] & !valid_mask) != 0 {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!("presence bitmap contains set padding bits past doc {block_docs}"),
            });
        }
        if bytes[first_byte + 1..].iter().any(|&b| b != 0) {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "presence bitmap contains non-zero padding byte past doc {block_docs}"
                ),
            });
        }
    } else if bytes[first_byte..].iter().any(|&b| b != 0) {
        return Err(DocValuesError::CorruptBlock {
            block_idx,
            reason: format!("presence bitmap contains non-zero padding byte past doc {block_docs}"),
        });
    }
    Ok(())
}

/// Builds a 1024-doc mask with bits `0..valid_docs.min(1024)` set (safe against shift-by-64).
#[must_use]
#[inline]
pub fn valid_doc_mask_1024(valid_docs: u32) -> [u64; SELECTION_MASK_WORDS] {
    let clamped = valid_docs.min(1024) as usize;
    if clamped == 1024 {
        return [u64::MAX; SELECTION_MASK_WORDS];
    }
    let mut mask = [0u64; SELECTION_MASK_WORDS];
    let full_words = clamped / 64;
    for word in &mut mask[..full_words] {
        *word = u64::MAX;
    }
    let rem = clamped % 64;
    if rem != 0 {
        mask[full_words] = (1u64 << rem) - 1;
    }
    mask
}

/// Computes `out[i] = a[i] & b[i]` via `pulp::Simd` and returns `popcount(out)`.
struct And2Mask1024Kernel<'a> {
    a: &'a [u64; SELECTION_MASK_WORDS],
    b: &'a [u64; SELECTION_MASK_WORDS],
    out: &'a mut [u64; SELECTION_MASK_WORDS],
}

impl WithSimd for And2Mask1024Kernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (a_head, a_tail) = S::as_simd_u64s(self.a);
        let (b_head, b_tail) = S::as_simd_u64s(self.b);
        let (out_head, out_tail) = S::as_mut_simd_u64s(self.out);
        for ((dst, &av), &bv) in out_head.iter_mut().zip(a_head).zip(b_head) {
            *dst = simd.and_u64s(av, bv);
        }
        for ((dst, &av), &bv) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
            *dst = av & bv;
        }
        self.out.iter().map(|w| w.count_ones()).sum()
    }
}

/// Computes `out[i] = a[i] & b[i] & c[i]` via `pulp::Simd` and returns `popcount(out)`.
struct And3Mask1024Kernel<'a> {
    a: &'a [u64; SELECTION_MASK_WORDS],
    b: &'a [u64; SELECTION_MASK_WORDS],
    c: &'a [u64; SELECTION_MASK_WORDS],
    out: &'a mut [u64; SELECTION_MASK_WORDS],
}

impl WithSimd for And3Mask1024Kernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (a_head, a_tail) = S::as_simd_u64s(self.a);
        let (b_head, b_tail) = S::as_simd_u64s(self.b);
        let (c_head, c_tail) = S::as_simd_u64s(self.c);
        let (out_head, out_tail) = S::as_mut_simd_u64s(self.out);
        for (((dst, &av), &bv), &cv) in out_head.iter_mut().zip(a_head).zip(b_head).zip(c_head) {
            *dst = simd.and_u64s(simd.and_u64s(av, bv), cv);
        }
        for (((dst, &av), &bv), &cv) in out_tail.iter_mut().zip(a_tail).zip(b_tail).zip(c_tail) {
            *dst = av & bv & cv;
        }
        self.out.iter().map(|w| w.count_ones()).sum()
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::SimdCaps;

    use super::*;

    #[test]
    fn doc_values_presence_bitmap_classify_and_simd_and() {
        let empty = PresenceBitmap::new_empty();
        assert_eq!(empty.classify(128), PresenceKind::AllMissing);
        let all = PresenceBitmap::new_all_set(130);
        assert_eq!(all.classify(130), PresenceKind::AllPresent);
        all.validate_tail_zero(130, 0).expect("valid tail");

        let mut sparse = PresenceBitmap::new_empty();
        sparse.set(0);
        sparse.set(63);
        sparse.set(64);
        sparse.set(1023);
        sparse.set(1024);
        assert_eq!(sparse.classify(2000), PresenceKind::Bitmap);
        let raw = sparse.to_le_bytes();
        let decoded = PresenceBitmap::from_le_bytes(&raw);
        assert_eq!(decoded, sparse);

        let view = PresenceSlice::Bitmap(&raw);
        let live = [u64::MAX; SELECTION_MASK_WORDS];
        let mut out = [0u64; SELECTION_MASK_WORDS];
        let count =
            view.and_with_live_mask_1024(0, 1024, &live, SimdCaps::detect().arch(), &mut out);
        assert_eq!(count, 4);
        assert_eq!(out[0], (1u64 << 0) | (1u64 << 63));
        assert_eq!(out[1], 1u64);
        assert_eq!(out[15], 1u64 << 63);

        let clipped = view.and_with_live_mask_1024(0, 64, &live, Arch::Scalar, &mut out);
        assert_eq!(clipped, 2);

        let count_sb1 = view.and_with_live_mask_1024(1, 100, &live, Arch::Scalar, &mut out);
        assert_eq!(count_sb1, 1);
        assert_eq!(out[0], 1u64);
    }
}
