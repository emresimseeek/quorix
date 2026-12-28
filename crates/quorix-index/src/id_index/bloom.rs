//! Cache-line-aligned 512-bit SIMD Split-Block Bloom Filter.
//!
//! Uses 64-byte (`8 × u64`) cache-line-aligned blocks with 8-lane branchless multiplicative
//! hashing (`SBBF_SALT` from Putze–Sanders–Singler / Apache Parquet SBBF). At exact `16`
//! bits/key (`2.0` bytes/key) this achieves a ~`0.09%` theoretical false-positive rate (versus
//! ~`1.05%` at `10` bits/key) while keeping every probe inside a single 64-byte cache line.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) structured to auto-vectorize cleanly on
//! NEON and AVX2.

use std::mem::{align_of, size_of};

use xxhash_rust::xxh3::xxh3_64;

use crate::id_index::IdIndexError;

/// Default Bloom filter sizing in bits per key (`2.0` bytes/key, ~`0.09%` theoretical FPR).
pub const DEFAULT_BLOOM_BITS_PER_KEY: u8 = 16;

/// Byte size of a single cache-line-aligned Split-Block Bloom block (`64` bytes).
pub const BLOOM_BLOCK_BYTES: usize = 64;

/// Bit width of a single cache-line-aligned Split-Block Bloom block (`512` bits).
pub const BLOOM_BLOCK_BITS: usize = 512;

/// Canonical 8-lane odd multiplicative mixing constants (Putze–Sanders–Singler / Parquet SBBF).
pub const SBBF_SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

const _: () = {
    assert!(size_of::<BloomBlock>() == BLOOM_BLOCK_BYTES);
    assert!(align_of::<BloomBlock>() == BLOOM_BLOCK_BYTES);
    assert!(BLOOM_BLOCK_BITS == BLOOM_BLOCK_BYTES * 8);
};

/// Computes the canonical 64-bit `XXH3-64` hash for a document `_id`.
#[inline]
#[must_use]
pub fn hash_doc_id(id: &str) -> u64 {
    xxh3_64(id.as_bytes())
}

/// Computes the block count needed for `num_keys` at `bits_per_key` without power-of-2 waste.
fn compute_block_count(num_keys: usize, bits_per_key: u8) -> Result<usize, IdIndexError> {
    if bits_per_key == 0 {
        return Err(IdIndexError::InvalidBitsPerKey { bits_per_key });
    }
    if num_keys == 0 {
        return Ok(0);
    }
    let total_bits =
        num_keys
            .checked_mul(usize::from(bits_per_key))
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "Bloom filter total_bits overflowed usize",
            })?;
    let num_blocks = total_bits.div_ceil(BLOOM_BLOCK_BITS);
    if num_blocks > u32::MAX as usize {
        return Err(IdIndexError::LayoutOverflow {
            reason: "Bloom filter block count exceeds u32::MAX",
        });
    }
    Ok(num_blocks)
}

/// Maps the upper 32 bits of `hash` into `0..num_blocks` via Lemire's fast range reduction.
#[inline]
const fn block_index(hash: u64, num_blocks: usize) -> usize {
    (((hash >> 32) * (num_blocks as u64)) >> 32) as usize
}

/// Computes the 8 single-bit masks selected inside a 512-bit (`8 × u64`) block.
#[inline]
const fn lane_masks(h_lo: u32) -> [u64; 8] {
    [
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[0]) >> 26),
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[1]) >> 26),
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[2]) >> 26),
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[3]) >> 26),
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[4]) >> 26),
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[5]) >> 26),
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[6]) >> 26),
        1u64 << (h_lo.wrapping_mul(SBBF_SALT[7]) >> 26),
    ]
}

/// Branchless, zero-domain-crossing 8-lane membership check with tree reduction.
#[inline(always)]
const fn words_contain_low_hash(words: &[u64; 8], h_lo: u32) -> bool {
    let s0 = h_lo.wrapping_mul(SBBF_SALT[0]) >> 26;
    let s1 = h_lo.wrapping_mul(SBBF_SALT[1]) >> 26;
    let s2 = h_lo.wrapping_mul(SBBF_SALT[2]) >> 26;
    let s3 = h_lo.wrapping_mul(SBBF_SALT[3]) >> 26;
    let s4 = h_lo.wrapping_mul(SBBF_SALT[4]) >> 26;
    let s5 = h_lo.wrapping_mul(SBBF_SALT[5]) >> 26;
    let s6 = h_lo.wrapping_mul(SBBF_SALT[6]) >> 26;
    let s7 = h_lo.wrapping_mul(SBBF_SALT[7]) >> 26;

    let a = (words[0] >> s0) & (words[1] >> s1);
    let b = (words[2] >> s2) & (words[3] >> s3);
    let c = (words[4] >> s4) & (words[5] >> s5);
    let d = (words[6] >> s6) & (words[7] >> s7);
    (((a & b) & (c & d)) & 1) != 0
}

/// Decodes 8 Little-Endian `u64` lanes from an exact 64-byte slice with zero bounds checks.
#[inline]
const fn load_block_words(b: &[u8; BLOOM_BLOCK_BYTES]) -> [u64; 8] {
    [
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
        u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
        u64::from_le_bytes([b[32], b[33], b[34], b[35], b[36], b[37], b[38], b[39]]),
        u64::from_le_bytes([b[40], b[41], b[42], b[43], b[44], b[45], b[46], b[47]]),
        u64::from_le_bytes([b[48], b[49], b[50], b[51], b[52], b[53], b[54], b[55]]),
        u64::from_le_bytes([b[56], b[57], b[58], b[59], b[60], b[61], b[62], b[63]]),
    ]
}

/// Single 512-bit (`64`-byte) cache-line-aligned Split-Block Bloom block (`8 × u64`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BloomBlock {
    words: [u64; 8],
}

impl BloomBlock {
    /// Returns an immutable view of the 8 `u64` lanes in this block.
    #[inline]
    #[must_use]
    pub const fn words(&self) -> &[u64; 8] {
        &self.words
    }

    /// Sets the 8 hashed bit positions determined by the lower 32 bits of a document hash.
    #[inline]
    pub fn insert_low_hash(&mut self, h_lo: u32) {
        let masks = lane_masks(h_lo);
        self.words[0] |= masks[0];
        self.words[1] |= masks[1];
        self.words[2] |= masks[2];
        self.words[3] |= masks[3];
        self.words[4] |= masks[4];
        self.words[5] |= masks[5];
        self.words[6] |= masks[6];
        self.words[7] |= masks[7];
    }

    /// Branchlessly checks whether all 8 hashed bit positions for `h_lo` are set.
    #[inline]
    #[must_use]
    pub const fn contains_low_hash(&self, h_lo: u32) -> bool {
        words_contain_low_hash(&self.words, h_lo)
    }

    /// Serializes this block to its canonical 64-byte Little-Endian wire representation.
    #[inline]
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; BLOOM_BLOCK_BYTES] {
        let mut out = [0u8; BLOOM_BLOCK_BYTES];
        for (i, word) in self.words.iter().enumerate() {
            let start = i * 8;
            out[start..start + 8].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Decodes a block from its canonical 64-byte Little-Endian wire representation.
    #[inline]
    #[must_use]
    pub const fn from_le_bytes(bytes: &[u8; BLOOM_BLOCK_BYTES]) -> Self {
        Self {
            words: load_block_words(bytes),
        }
    }
}

/// Mutable builder for a cache-line-aligned 512-bit Split-Block Bloom Filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitBlockBloomBuilder {
    blocks: Vec<BloomBlock>,
    bits_per_key: u8,
}

impl SplitBlockBloomBuilder {
    /// Creates a builder sized for `num_keys` using [`DEFAULT_BLOOM_BITS_PER_KEY`] (`16`).
    #[must_use]
    pub fn new(num_keys: usize) -> Self {
        Self::with_expected_keys(num_keys, DEFAULT_BLOOM_BITS_PER_KEY)
    }

    /// Creates a builder sized for `num_keys` at exact `bits_per_key`.
    ///
    /// # Panics
    ///
    /// Panics if `bits_per_key == 0` or if the resulting block count overflows.
    #[must_use]
    pub fn with_expected_keys(num_keys: usize, bits_per_key: u8) -> Self {
        Self::try_with_expected_keys(num_keys, bits_per_key)
            .expect("valid SplitBlockBloomBuilder parameters")
    }

    /// Fallible variant of [`Self::with_expected_keys`].
    pub fn try_with_expected_keys(num_keys: usize, bits_per_key: u8) -> Result<Self, IdIndexError> {
        let num_blocks = compute_block_count(num_keys, bits_per_key)?;
        Ok(Self {
            blocks: vec![BloomBlock::default(); num_blocks],
            bits_per_key,
        })
    }

    /// Returns the configured target bits per key.
    #[inline]
    #[must_use]
    pub const fn bits_per_key(&self) -> u8 {
        self.bits_per_key
    }

    /// Returns the number of 64-byte blocks allocated in this filter.
    #[inline]
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns the serialized byte length of the block array (`block_count * 64`).
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.blocks.len() * BLOOM_BLOCK_BYTES
    }

    /// Returns `true` when this filter contains zero blocks (sized for `0` keys).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Inserts a precomputed 64-bit `XXH3-64` hash into the filter.
    #[inline]
    pub fn insert_hash(&mut self, hash: u64) {
        if self.blocks.is_empty() {
            return;
        }
        let idx = block_index(hash, self.blocks.len());
        self.blocks[idx].insert_low_hash(hash as u32);
    }

    /// Hashes `id` with `XXH3-64` and inserts it into the filter.
    #[inline]
    pub fn insert(&mut self, id: &str) {
        self.insert_hash(hash_doc_id(id));
    }

    /// Hashes `bytes` with `XXH3-64` and inserts it into the filter.
    #[inline]
    pub fn insert_bytes(&mut self, bytes: &[u8]) {
        self.insert_hash(xxh3_64(bytes));
    }

    /// Probes membership using a precomputed 64-bit `XXH3-64` hash.
    #[inline]
    #[must_use]
    pub fn might_contain_hash(&self, hash: u64) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let idx = block_index(hash, self.blocks.len());
        let Some(block) = self.blocks.get(idx) else {
            return false;
        };
        block.contains_low_hash(hash as u32)
    }

    /// Probes membership for document `_id`.
    #[inline]
    #[must_use]
    pub fn might_contain(&self, id: &str) -> bool {
        self.might_contain_hash(hash_doc_id(id))
    }

    /// Probes membership for raw bytes.
    #[inline]
    #[must_use]
    pub fn might_contain_bytes(&self, bytes: &[u8]) -> bool {
        self.might_contain_hash(xxh3_64(bytes))
    }

    /// Appends the Little-Endian serialized block array into `out`.
    pub fn encode_blocks_into(&self, out: &mut Vec<u8>) {
        out.reserve(self.byte_len());
        for block in &self.blocks {
            out.extend_from_slice(&block.to_le_bytes());
        }
    }

    /// Streams the Little-Endian block array directly to `out` without allocating a copy.
    pub fn write_blocks_to<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        for block in &self.blocks {
            out.write_all(&block.to_le_bytes())?;
        }
        Ok(())
    }

    /// Returns the Little-Endian serialized block array as an owned `Vec<u8>`.
    #[must_use]
    pub fn to_block_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        self.encode_blocks_into(&mut out);
        out
    }

    /// Finalizes this builder into an immutable [`SplitBlockBloomFilter`].
    #[must_use]
    pub fn build(self) -> SplitBlockBloomFilter {
        SplitBlockBloomFilter {
            blocks: self.blocks.into_boxed_slice(),
            bits_per_key: self.bits_per_key,
        }
    }
}

/// Owned immutable cache-line-aligned 512-bit Split-Block Bloom Filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitBlockBloomFilter {
    blocks: Box<[BloomBlock]>,
    bits_per_key: u8,
}

impl SplitBlockBloomFilter {
    /// Returns the configured target bits per key.
    #[inline]
    #[must_use]
    pub const fn bits_per_key(&self) -> u8 {
        self.bits_per_key
    }

    /// Returns the number of 64-byte blocks in this filter.
    #[inline]
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns the serialized byte length of the block array (`block_count * 64`).
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.blocks.len() * BLOOM_BLOCK_BYTES
    }

    /// Returns `true` when this filter contains zero blocks.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Borrows the underlying 64-byte cache-line-aligned blocks.
    #[inline]
    #[must_use]
    pub fn blocks(&self) -> &[BloomBlock] {
        &self.blocks
    }

    /// Probes membership using a precomputed 64-bit `XXH3-64` hash.
    #[inline]
    #[must_use]
    pub fn might_contain_hash(&self, hash: u64) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let idx = block_index(hash, self.blocks.len());
        let Some(block) = self.blocks.get(idx) else {
            return false;
        };
        block.contains_low_hash(hash as u32)
    }

    /// Probes membership for document `_id`.
    #[inline]
    #[must_use]
    pub fn might_contain(&self, id: &str) -> bool {
        self.might_contain_hash(hash_doc_id(id))
    }

    /// Probes membership for raw bytes.
    #[inline]
    #[must_use]
    pub fn might_contain_bytes(&self, bytes: &[u8]) -> bool {
        self.might_contain_hash(xxh3_64(bytes))
    }

    /// Appends the Little-Endian serialized block array into `out`.
    pub fn encode_blocks_into(&self, out: &mut Vec<u8>) {
        out.reserve(self.byte_len());
        for block in &self.blocks {
            out.extend_from_slice(&block.to_le_bytes());
        }
    }

    /// Streams the Little-Endian block array directly to `out` without allocating a copy.
    pub fn write_blocks_to<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        for block in &self.blocks {
            out.write_all(&block.to_le_bytes())?;
        }
        Ok(())
    }

    /// Returns the Little-Endian serialized block array as an owned `Vec<u8>`.
    #[must_use]
    pub fn to_block_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        self.encode_blocks_into(&mut out);
        out
    }

    /// Decodes an owned filter from a serialized Little-Endian block byte slice.
    pub fn from_block_bytes(bytes: &[u8], bits_per_key: u8) -> Result<Self, IdIndexError> {
        if bits_per_key == 0 {
            return Err(IdIndexError::InvalidBitsPerKey { bits_per_key });
        }
        let (chunks, remainder) = bytes.as_chunks::<BLOOM_BLOCK_BYTES>();
        if !remainder.is_empty() {
            return Err(IdIndexError::InvalidBloomBytes {
                len: bytes.len(),
                block_bytes: BLOOM_BLOCK_BYTES,
            });
        }
        let mut blocks = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            blocks.push(BloomBlock::from_le_bytes(chunk));
        }
        Ok(Self {
            blocks: blocks.into_boxed_slice(),
            bits_per_key,
        })
    }
}

/// Zero-copy view over a serialized Little-Endian 512-bit Split-Block Bloom Filter byte slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitBlockBloomView<'a> {
    blocks: &'a [[u8; BLOOM_BLOCK_BYTES]],
    bits_per_key: u8,
}

impl<'a> SplitBlockBloomView<'a> {
    /// Creates an empty zero-copy view carrying `bits_per_key` metadata.
    #[inline]
    #[must_use]
    pub const fn empty(bits_per_key: u8) -> Self {
        Self {
            blocks: &[],
            bits_per_key,
        }
    }

    /// Wraps a raw serialized block byte slice without copying or allocating.
    pub fn from_bytes(bytes: &'a [u8], bits_per_key: u8) -> Result<Self, IdIndexError> {
        if bits_per_key == 0 {
            return Err(IdIndexError::InvalidBitsPerKey { bits_per_key });
        }
        let (blocks, remainder) = bytes.as_chunks::<BLOOM_BLOCK_BYTES>();
        if !remainder.is_empty() {
            return Err(IdIndexError::InvalidBloomBytes {
                len: bytes.len(),
                block_bytes: BLOOM_BLOCK_BYTES,
            });
        }
        Ok(Self {
            blocks,
            bits_per_key,
        })
    }

    /// Returns the configured target bits per key.
    #[inline]
    #[must_use]
    pub const fn bits_per_key(&self) -> u8 {
        self.bits_per_key
    }

    /// Returns the number of 64-byte blocks in this view.
    #[inline]
    #[must_use]
    pub const fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns the total byte length of the backing block array (`block_count * 64`).
    #[inline]
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.blocks.len() * BLOOM_BLOCK_BYTES
    }

    /// Returns `true` when this view contains zero blocks.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns the raw backing byte slice.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.blocks.as_flattened()
    }

    /// Branchlessly probes membership using a precomputed 64-bit `XXH3-64` hash.
    #[inline]
    #[must_use]
    pub fn might_contain_hash(&self, hash: u64) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let idx = block_index(hash, self.blocks.len());
        let Some(block) = self.blocks.get(idx) else {
            return false;
        };
        let words = load_block_words(block);
        words_contain_low_hash(&words, hash as u32)
    }

    /// Branchlessly probes membership for document `_id`.
    #[inline]
    #[must_use]
    pub fn might_contain(&self, id: &str) -> bool {
        self.might_contain_hash(hash_doc_id(id))
    }

    /// Branchlessly probes membership for raw bytes.
    #[inline]
    #[must_use]
    pub fn might_contain_bytes(&self, bytes: &[u8]) -> bool {
        self.might_contain_hash(xxh3_64(bytes))
    }
}

/// Concurrent power-of-two Split-Block Bloom summary (10 bits/key target, ~1% FPR) shared across
/// flushed-but-unpublished segments so new explicit `_id` writes skip per-segment Bloom probes on
/// a miss. 100% safe Rust; writers synchronize visibility through `ArcSwap` Release/Acquire.
#[derive(Debug)]
pub struct AtomicSummaryBloom {
    words: Box<[std::sync::atomic::AtomicU64]>,
    block_mask: usize,
    max_docs: usize,
}

impl AtomicSummaryBloom {
    /// Minimum block count (`8` × `64 B` = `512 B`, holds `~409` docs at 10 bits/key).
    pub const MIN_BLOCKS: usize = 8;
    /// Maximum block count (`65,536` × `64 B` = `4 MiB`, holds `~3.35M` docs at 10 bits/key).
    pub const MAX_BLOCKS: usize = 65_536;
    /// Target bits per key for the summary filter.
    pub const BITS_PER_KEY: usize = 10;

    /// Returns the exact backing allocation size in bytes for `target_docs`, or `None` when
    /// `target_docs` exceeds the bounded maximum (`MAX_BLOCKS * 512 / 10`).
    #[must_use]
    pub fn byte_len_for_docs(target_docs: usize) -> Option<usize> {
        let max_cap_docs = (Self::MAX_BLOCKS * BLOOM_BLOCK_BITS) / Self::BITS_PER_KEY;
        if target_docs > max_cap_docs {
            return None;
        }
        let needed_blocks = target_docs
            .saturating_mul(Self::BITS_PER_KEY)
            .div_ceil(BLOOM_BLOCK_BITS)
            .max(Self::MIN_BLOCKS)
            .next_power_of_two();
        if needed_blocks > Self::MAX_BLOCKS {
            return None;
        }
        Some(needed_blocks * BLOOM_BLOCK_BYTES)
    }

    /// Allocates a summary filter sized for `target_docs`, or `None` when `target_docs` exceeds
    /// the bounded maximum (`MAX_BLOCKS * 512 / 10`).
    #[must_use]
    pub fn for_docs(target_docs: usize) -> Option<Self> {
        let byte_len = Self::byte_len_for_docs(target_docs)?;
        let needed_blocks = byte_len / BLOOM_BLOCK_BYTES;
        let word_count = needed_blocks * 8;
        let mut words = Vec::with_capacity(word_count);
        words.resize_with(word_count, || std::sync::atomic::AtomicU64::new(0));
        Some(Self {
            words: words.into_boxed_slice(),
            block_mask: needed_blocks - 1,
            max_docs: (needed_blocks * BLOOM_BLOCK_BITS) / Self::BITS_PER_KEY,
        })
    }

    /// Maximum recommended document count before growing (or disabling above `MAX_BLOCKS`).
    #[inline]
    #[must_use]
    pub const fn max_docs(&self) -> usize {
        self.max_docs
    }

    /// Total allocated byte size of the backing word array.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.words.len() * size_of::<u64>()
    }

    /// Sets the 8 lane bits for `hash`. Safe for concurrent inserts; callers must publish the
    /// owning segment list with Release ordering after inserting.
    #[inline]
    pub fn insert_hash(&self, hash: u64) {
        let base = ((hash >> 32) as usize & self.block_mask) * 8;
        let masks = lane_masks(hash as u32);
        for (i, mask) in masks.into_iter().enumerate() {
            self.words[base + i].fetch_or(mask, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Inserts every precomputed hash in `hashes`.
    pub fn insert_hashes(&self, hashes: &[u64]) {
        for &hash in hashes {
            self.insert_hash(hash);
        }
    }

    /// Probes membership using a precomputed `XXH3-64` hash. Returns `false` only when the hash
    /// was definitely never inserted.
    #[inline]
    #[must_use]
    pub fn might_contain_hash(&self, hash: u64) -> bool {
        let base = ((hash >> 32) as usize & self.block_mask) * 8;
        let h_lo = hash as u32;
        for (i, &salt) in SBBF_SALT.iter().enumerate() {
            let bit = 1u64 << (h_lo.wrapping_mul(salt) >> 26);
            if (self.words[base + i].load(std::sync::atomic::Ordering::Relaxed) & bit) == 0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_block_layout_and_alignment() {
        assert_eq!(size_of::<BloomBlock>(), 64);
        assert_eq!(align_of::<BloomBlock>(), 64);

        let blocks = vec![BloomBlock::default(); 4];
        for (i, blk) in blocks.iter().enumerate() {
            let addr = (blk as *const BloomBlock).addr();
            assert_eq!(addr % 64, 0, "block {i} is not 64B-aligned");
        }
    }

    #[test]
    fn empty_filter_rejects_everything_and_validates_inputs() {
        let builder = SplitBlockBloomBuilder::with_expected_keys(0, DEFAULT_BLOOM_BITS_PER_KEY);
        assert!(builder.is_empty());
        assert_eq!(builder.block_count(), 0);
        assert_eq!(builder.byte_len(), 0);
        assert_eq!(builder.bits_per_key(), DEFAULT_BLOOM_BITS_PER_KEY);
        assert!(!builder.might_contain("doc-1"));

        let filter = builder.build();
        assert!(filter.is_empty());
        assert!(!filter.might_contain("doc-1"));
        assert!(!filter.might_contain_hash(0));
        assert!(!filter.might_contain_hash(u64::MAX));

        let raw = filter.to_block_bytes();
        assert!(raw.is_empty());
        let view = SplitBlockBloomView::from_bytes(&raw, 10).expect("empty view");
        assert!(view.is_empty());
        assert_eq!(view.bits_per_key(), 10);
        assert!(!view.might_contain("doc-1"));
        assert!(!SplitBlockBloomView::empty(10).might_contain("doc-1"));

        assert_eq!(
            SplitBlockBloomBuilder::try_with_expected_keys(10, 0),
            Err(IdIndexError::InvalidBitsPerKey { bits_per_key: 0 })
        );
        assert_eq!(
            SplitBlockBloomFilter::from_block_bytes(&[0u8; 63], 10),
            Err(IdIndexError::InvalidBloomBytes {
                len: 63,
                block_bytes: BLOOM_BLOCK_BYTES,
            })
        );
        assert_eq!(
            SplitBlockBloomView::from_bytes(&[0u8; 65], 10),
            Err(IdIndexError::InvalidBloomBytes {
                len: 65,
                block_bytes: BLOOM_BLOCK_BYTES,
            })
        );
        assert_eq!(
            SplitBlockBloomView::from_bytes(&[], 0),
            Err(IdIndexError::InvalidBitsPerKey { bits_per_key: 0 })
        );
    }

    #[test]
    fn round_trip_parity_and_edge_hashes() {
        let mut builder = SplitBlockBloomBuilder::with_expected_keys(256, 10);
        assert_eq!(builder.bits_per_key(), 10);
        assert_eq!(builder.block_count(), (256usize * 10).div_ceil(512));

        let edge_hashes = [0u64, 1, u64::from(u32::MAX), 1u64 << 32, u64::MAX];
        for &h in &edge_hashes {
            builder.insert_hash(h);
        }
        for i in 0..256 {
            builder.insert(&format!("doc-{i}"));
        }
        builder.insert_bytes(b"raw-bytes-key");

        let raw = builder.to_block_bytes();
        let filter = builder.build();
        let decoded = SplitBlockBloomFilter::from_block_bytes(&raw, 10).expect("decode filter");
        let view = SplitBlockBloomView::from_bytes(&raw, 10).expect("open view");

        assert_eq!(filter, decoded);
        assert_eq!(view.as_bytes(), raw.as_slice());
        assert_eq!(view.block_count(), filter.block_count());
        assert_eq!(view.byte_len(), filter.byte_len());

        for &h in &edge_hashes {
            assert!(filter.might_contain_hash(h));
            assert!(decoded.might_contain_hash(h));
            assert!(view.might_contain_hash(h));
        }
        for i in 0..256 {
            let key = format!("doc-{i}");
            assert!(filter.might_contain(&key));
            assert!(decoded.might_contain(&key));
            assert!(view.might_contain(&key));
        }
        assert!(filter.might_contain_bytes(b"raw-bytes-key"));
        assert!(view.might_contain_bytes(b"raw-bytes-key"));
    }

    #[test]
    fn atomic_summary_bloom_has_zero_false_negatives_and_bounds_size() {
        let small = AtomicSummaryBloom::for_docs(200).expect("small bloom");
        assert_eq!(small.byte_len(), 512);
        assert_eq!(AtomicSummaryBloom::byte_len_for_docs(200), Some(512));
        let bloom = AtomicSummaryBloom::for_docs(10_000).expect("bloom");
        assert!(bloom.max_docs() >= 10_000);
        assert_eq!(
            AtomicSummaryBloom::byte_len_for_docs(10_000),
            Some(bloom.byte_len())
        );
        assert!(AtomicSummaryBloom::for_docs(usize::MAX).is_none());
        let mut hashes = Vec::with_capacity(10_000);
        for i in 0..10_000 {
            let h = hash_doc_id(&format!("doc-{i}"));
            hashes.push(h);
        }
        bloom.insert_hashes(&hashes);
        for &h in &hashes {
            assert!(bloom.might_contain_hash(h));
        }
        let mut fp = 0usize;
        for i in 10_000..20_000 {
            if bloom.might_contain_hash(hash_doc_id(&format!("doc-{i}"))) {
                fp += 1;
            }
        }
        assert!(fp < 500, "unexpectedly high false positives: {fp}/10000");
    }
}
