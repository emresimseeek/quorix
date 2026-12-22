//! 1024-document L1d micro-batch primitives.
//!
//! All hot working-set structures are `#[repr(C, align(64))]` so a single 1024-doc micro-batch
//! occupies `7,296` bytes (`<= 8,192` bytes, well within a 32 KB L1d cache alongside multi-field
//! state and stack frames) and aligns cleanly to cache lines and SIMD registers:
//!
//! | Structure | Size | Alignment |
//! |---|---|---|
//! | [`SelectionMask`] (`[u64; 16]`) | `128 B` | `64 B` |
//! | [`ActiveDocIds`] (`[u16; 1024]`) | `2,048 B` | `64 B` |
//! | [`ScoreBuffer`] (`[f32; 1024]`) | `4,096 B` | `64 B` |
//! | [`Bm25NormLut`] (`[f32; 256]`) | `1,024 B` | `64 B` |
//! | **Combined hot working set** | **`7,296 B`** | **`64 B`** |
//!
//! Bitwise mask operations dispatch at runtime through `pulp::WithSimd` (forcing
//! `pulp::Arch::Scalar` under Miri), while explicit `*_with_arch` entrypoints support scalar
//! parity testing.

use core::mem::{align_of, offset_of, size_of};

use pulp::{Arch, Simd, WithSimd};
use quorix_common::{
    Aligned64, BoundedQueryArena, CACHE_LINE_ALIGN, EffectiveLiveDocs, QuorixResult,
    SELECTION_MASK_DOCS, SELECTION_MASK_WORDS,
};

/// Number of documents per L1d micro-batch (`8 x 128` posting blocks).
pub const MICRO_BATCH_DOCS: usize = SELECTION_MASK_DOCS as usize;

/// Number of `u64` words in a 1024-doc [`SelectionMask`].
pub const MICRO_BATCH_WORDS: usize = SELECTION_MASK_WORDS;

/// Number of entries in a Lucene 10 `SmallFloat::byte4ToInt` BM25 length-norm lookup table.
pub const NORM_LUT_LEN: usize = 256;

/// Upper bound in bytes for the combined 1024-doc hot working set (`8 KiB`).
pub const HOT_WORKING_SET_MAX_BYTES: usize = 8192;

/// Combined size in bytes of [`SelectionMask`], [`ActiveDocIds`], [`ScoreBuffer`], and
/// [`Bm25NormLut`] (`7,296 B`).
pub const HOT_WORKING_SET_BYTES: usize = size_of::<SelectionMask>()
    + size_of::<ActiveDocIds>()
    + size_of::<ScoreBuffer>()
    + size_of::<Bm25NormLut>();

/// Returns the default `pulp::Arch` dispatcher for this crate.
///
/// Under Miri, unconditionally returns [`Arch::Scalar`] so verification stays deterministic and
/// free of unsupported host feature queries.
#[must_use]
#[inline]
pub fn default_simd_arch() -> Arch {
    #[cfg(miri)]
    {
        Arch::Scalar
    }
    #[cfg(not(miri))]
    {
        Arch::new()
    }
}

/// 1024-bit selection mask (`128 B`, 2 cache lines, 64B aligned).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SelectionMask(pub [u64; MICRO_BATCH_WORDS]);

impl SelectionMask {
    /// Creates an all-zero selection mask.
    #[must_use]
    #[inline]
    pub const fn new_empty() -> Self {
        Self([0_u64; MICRO_BATCH_WORDS])
    }

    /// Creates an all-ones selection mask (`1024` active bits).
    #[must_use]
    #[inline]
    pub const fn new_all() -> Self {
        Self([u64::MAX; MICRO_BATCH_WORDS])
    }

    /// Wraps raw packed `u64` words in a 64B-aligned [`SelectionMask`].
    #[must_use]
    #[inline]
    pub const fn from_words(words: [u64; MICRO_BATCH_WORDS]) -> Self {
        Self(words)
    }

    /// Returns a shared reference to the underlying `u64` words.
    #[must_use]
    #[inline]
    pub const fn as_words(&self) -> &[u64; MICRO_BATCH_WORDS] {
        &self.0
    }

    /// Returns a mutable reference to the underlying `u64` words.
    #[inline]
    pub fn as_words_mut(&mut self) -> &mut [u64; MICRO_BATCH_WORDS] {
        &mut self.0
    }

    /// Builds a [`SelectionMask`] for `[base_doc, base_doc + 1024)` from `live`, returning the
    /// populated mask and its active document count.
    #[must_use]
    #[inline]
    pub fn from_effective_live_docs(live: &EffectiveLiveDocs<'_>, base_doc: u32) -> (Self, u32) {
        let mut mask = Self::new_empty();
        let active = mask.fill_from_effective_live_docs(live, base_doc);
        (mask, active)
    }

    /// Overwrites all 16 words from `live` covering `[base_doc, base_doc + 1024)` and returns
    /// the number of active documents in the window.
    #[inline]
    pub fn fill_from_effective_live_docs(
        &mut self,
        live: &EffectiveLiveDocs<'_>,
        base_doc: u32,
    ) -> u32 {
        live.fill_selection_mask_1024(base_doc, &mut self.0)
    }

    /// Marks relative document index `idx` (`0..1024`) as active.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= MICRO_BATCH_DOCS`.
    #[inline]
    pub fn set(&mut self, idx: usize) {
        assert!(
            idx < MICRO_BATCH_DOCS,
            "selection mask index {idx} out of bounds (expected < {MICRO_BATCH_DOCS})"
        );
        self.0[idx >> 6] |= 1_u64 << (idx & 63);
    }

    /// Clears relative document index `idx` (`0..1024`).
    ///
    /// # Panics
    ///
    /// Panics if `idx >= MICRO_BATCH_DOCS`.
    #[inline]
    pub fn clear(&mut self, idx: usize) {
        assert!(
            idx < MICRO_BATCH_DOCS,
            "selection mask index {idx} out of bounds (expected < {MICRO_BATCH_DOCS})"
        );
        self.0[idx >> 6] &= !(1_u64 << (idx & 63));
    }

    /// Returns `true` if relative document index `idx` (`0..1024`) is active.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= MICRO_BATCH_DOCS`.
    #[must_use]
    #[inline]
    pub const fn is_set(&self, idx: usize) -> bool {
        assert!(
            idx < MICRO_BATCH_DOCS,
            "selection mask index out of bounds (expected < 1024)"
        );
        (self.0[idx >> 6] & (1_u64 << (idx & 63))) != 0
    }

    /// Clears all 1024 bits.
    #[inline]
    pub fn clear_all(&mut self) {
        self.0 = [0_u64; MICRO_BATCH_WORDS];
    }

    /// Sets all 1024 bits.
    #[inline]
    pub fn set_all(&mut self) {
        self.0 = [u64::MAX; MICRO_BATCH_WORDS];
    }

    /// Returns the total number of set bits in this mask (`0..=1024`).
    #[must_use]
    #[inline]
    pub fn count_ones(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }

    /// Returns `true` if no bits are set.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    /// Returns `true` if all 1024 bits are set.
    #[must_use]
    #[inline]
    pub fn is_full(&self) -> bool {
        self.0.iter().all(|&w| w == u64::MAX)
    }

    /// Returns the smallest active relative document index (`0..1024`), if any.
    #[must_use]
    #[inline]
    pub fn first_set_bit(&self) -> Option<u16> {
        for (word_idx, &word) in self.0.iter().enumerate() {
            if word != 0 {
                return Some(((word_idx << 6) as u16) + (word.trailing_zeros() as u16));
            }
        }
        None
    }

    /// Clears all bits at indices `>= valid_docs`. Safe against shift-by-64 for all `usize` values.
    #[inline]
    pub fn mask_tail(&mut self, valid_docs: usize) {
        if valid_docs >= MICRO_BATCH_DOCS {
            return;
        }
        let full_words = valid_docs / 64;
        let rem = valid_docs % 64;
        if rem == 0 {
            self.0[full_words..].fill(0);
        } else {
            self.0[full_words] &= (1_u64 << rem) - 1;
            self.0[full_words + 1..].fill(0);
        }
    }

    /// Extracts active relative document indices (`0..1024`) in ascending order into `out`
    /// using `trailing_zeros` (`tzcnt`) + `w &= w - 1`, returning the active count.
    #[inline]
    pub fn materialize_active(&self, out: &mut ActiveDocIds) -> usize {
        self.materialize_active_doc_ids(&mut out.0)
    }

    /// Extracts active relative document indices (`0..1024`) in ascending order into `out`
    /// using `trailing_zeros` (`tzcnt`) + `w &= w - 1`, returning the active count.
    #[inline]
    pub fn materialize_active_doc_ids(&self, out: &mut [u16; MICRO_BATCH_DOCS]) -> usize {
        let mut count = 0_usize;
        for (word_idx, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = (word_idx << 6) as u16;
            while w != 0 {
                let bit = w.trailing_zeros() as u16;
                out[count] = base + bit;
                count += 1;
                w &= w - 1;
            }
        }
        count
    }

    /// Invokes `f` for each active relative document index (`0..1024`) in ascending order.
    #[inline]
    pub fn for_each_active(&self, mut f: impl FnMut(u16)) {
        for (word_idx, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = (word_idx << 6) as u16;
            while w != 0 {
                let bit = w.trailing_zeros() as u16;
                f(base + bit);
                w &= w - 1;
            }
        }
    }

    /// Computes `self &= other` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn and_assign(&mut self, other: &Self) {
        self.and_assign_with_arch(other, default_simd_arch());
    }

    /// Computes `self &= other` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn and_assign_with_arch(&mut self, other: &Self, arch: Arch) {
        arch.dispatch(AndAssignKernel {
            dst: &mut self.0,
            rhs: &other.0,
        });
    }

    /// Computes `self |= other` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn or_assign(&mut self, other: &Self) {
        self.or_assign_with_arch(other, default_simd_arch());
    }

    /// Computes `self |= other` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn or_assign_with_arch(&mut self, other: &Self, arch: Arch) {
        arch.dispatch(OrAssignKernel {
            dst: &mut self.0,
            rhs: &other.0,
        });
    }

    /// Computes `self &= !other` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn and_not_assign(&mut self, other: &Self) {
        self.and_not_assign_with_arch(other, default_simd_arch());
    }

    /// Computes `self &= !other` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn and_not_assign_with_arch(&mut self, other: &Self, arch: Arch) {
        arch.dispatch(AndNotAssignKernel {
            dst: &mut self.0,
            rhs: &other.0,
        });
    }

    /// Computes `self = !self` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn not_assign(&mut self) {
        self.not_assign_with_arch(default_simd_arch());
    }

    /// Computes `self = !self` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn not_assign_with_arch(&mut self, arch: Arch) {
        arch.dispatch(NotAssignKernel { dst: &mut self.0 });
    }

    /// Computes `out = self & other` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn and_into(&self, other: &Self, out: &mut Self) {
        self.and_into_with_arch(other, out, default_simd_arch());
    }

    /// Computes `out = self & other` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn and_into_with_arch(&self, other: &Self, out: &mut Self, arch: Arch) {
        arch.dispatch(AndIntoKernel {
            lhs: &self.0,
            rhs: &other.0,
            out: &mut out.0,
        });
    }

    /// Computes `out = self | other` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn or_into(&self, other: &Self, out: &mut Self) {
        self.or_into_with_arch(other, out, default_simd_arch());
    }

    /// Computes `out = self | other` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn or_into_with_arch(&self, other: &Self, out: &mut Self, arch: Arch) {
        arch.dispatch(OrIntoKernel {
            lhs: &self.0,
            rhs: &other.0,
            out: &mut out.0,
        });
    }

    /// Computes `out = self & !other` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn and_not_into(&self, other: &Self, out: &mut Self) {
        self.and_not_into_with_arch(other, out, default_simd_arch());
    }

    /// Computes `out = self & !other` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn and_not_into_with_arch(&self, other: &Self, out: &mut Self, arch: Arch) {
        arch.dispatch(AndNotIntoKernel {
            lhs: &self.0,
            rhs: &other.0,
            out: &mut out.0,
        });
    }

    /// Computes `out = !self` via runtime-dispatched `pulp::WithSimd`.
    #[inline]
    pub fn not_into(&self, out: &mut Self) {
        self.not_into_with_arch(out, default_simd_arch());
    }

    /// Computes `out = !self` using the explicit [`pulp::Arch`] dispatcher.
    #[inline]
    pub fn not_into_with_arch(&self, out: &mut Self, arch: Arch) {
        arch.dispatch(NotIntoKernel {
            src: &self.0,
            out: &mut out.0,
        });
    }
}

impl Default for SelectionMask {
    #[inline]
    fn default() -> Self {
        Self::new_empty()
    }
}

impl AsRef<[u64; MICRO_BATCH_WORDS]> for SelectionMask {
    #[inline]
    fn as_ref(&self) -> &[u64; MICRO_BATCH_WORDS] {
        &self.0
    }
}

impl AsMut<[u64; MICRO_BATCH_WORDS]> for SelectionMask {
    #[inline]
    fn as_mut(&mut self) -> &mut [u64; MICRO_BATCH_WORDS] {
        &mut self.0
    }
}

impl From<[u64; MICRO_BATCH_WORDS]> for SelectionMask {
    #[inline]
    fn from(words: [u64; MICRO_BATCH_WORDS]) -> Self {
        Self(words)
    }
}

struct AndAssignKernel<'a> {
    dst: &'a mut [u64; MICRO_BATCH_WORDS],
    rhs: &'a [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for AndAssignKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_u64s(self.dst);
        let (rhs_head, rhs_tail) = S::as_simd_u64s(self.rhs);
        for (dst, &rhs) in dst_head.iter_mut().zip(rhs_head) {
            *dst = simd.and_u64s(*dst, rhs);
        }
        for (dst, &rhs) in dst_tail.iter_mut().zip(rhs_tail) {
            *dst &= rhs;
        }
    }
}

struct OrAssignKernel<'a> {
    dst: &'a mut [u64; MICRO_BATCH_WORDS],
    rhs: &'a [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for OrAssignKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_u64s(self.dst);
        let (rhs_head, rhs_tail) = S::as_simd_u64s(self.rhs);
        for (dst, &rhs) in dst_head.iter_mut().zip(rhs_head) {
            *dst = simd.or_u64s(*dst, rhs);
        }
        for (dst, &rhs) in dst_tail.iter_mut().zip(rhs_tail) {
            *dst |= rhs;
        }
    }
}

struct AndNotAssignKernel<'a> {
    dst: &'a mut [u64; MICRO_BATCH_WORDS],
    rhs: &'a [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for AndNotAssignKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_u64s(self.dst);
        let (rhs_head, rhs_tail) = S::as_simd_u64s(self.rhs);
        for (dst, &rhs) in dst_head.iter_mut().zip(rhs_head) {
            *dst = simd.and_u64s(*dst, simd.not_u64s(rhs));
        }
        for (dst, &rhs) in dst_tail.iter_mut().zip(rhs_tail) {
            *dst &= !rhs;
        }
    }
}

struct NotAssignKernel<'a> {
    dst: &'a mut [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for NotAssignKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_u64s(self.dst);
        for dst in dst_head {
            *dst = simd.not_u64s(*dst);
        }
        for dst in dst_tail {
            *dst = !*dst;
        }
    }
}

struct AndIntoKernel<'a> {
    lhs: &'a [u64; MICRO_BATCH_WORDS],
    rhs: &'a [u64; MICRO_BATCH_WORDS],
    out: &'a mut [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for AndIntoKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (lhs_head, lhs_tail) = S::as_simd_u64s(self.lhs);
        let (rhs_head, rhs_tail) = S::as_simd_u64s(self.rhs);
        let (out_head, out_tail) = S::as_mut_simd_u64s(self.out);
        for ((out, &lhs), &rhs) in out_head.iter_mut().zip(lhs_head).zip(rhs_head) {
            *out = simd.and_u64s(lhs, rhs);
        }
        for ((out, &lhs), &rhs) in out_tail.iter_mut().zip(lhs_tail).zip(rhs_tail) {
            *out = lhs & rhs;
        }
    }
}

struct OrIntoKernel<'a> {
    lhs: &'a [u64; MICRO_BATCH_WORDS],
    rhs: &'a [u64; MICRO_BATCH_WORDS],
    out: &'a mut [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for OrIntoKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (lhs_head, lhs_tail) = S::as_simd_u64s(self.lhs);
        let (rhs_head, rhs_tail) = S::as_simd_u64s(self.rhs);
        let (out_head, out_tail) = S::as_mut_simd_u64s(self.out);
        for ((out, &lhs), &rhs) in out_head.iter_mut().zip(lhs_head).zip(rhs_head) {
            *out = simd.or_u64s(lhs, rhs);
        }
        for ((out, &lhs), &rhs) in out_tail.iter_mut().zip(lhs_tail).zip(rhs_tail) {
            *out = lhs | rhs;
        }
    }
}

struct AndNotIntoKernel<'a> {
    lhs: &'a [u64; MICRO_BATCH_WORDS],
    rhs: &'a [u64; MICRO_BATCH_WORDS],
    out: &'a mut [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for AndNotIntoKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (lhs_head, lhs_tail) = S::as_simd_u64s(self.lhs);
        let (rhs_head, rhs_tail) = S::as_simd_u64s(self.rhs);
        let (out_head, out_tail) = S::as_mut_simd_u64s(self.out);
        for ((out, &lhs), &rhs) in out_head.iter_mut().zip(lhs_head).zip(rhs_head) {
            *out = simd.and_u64s(lhs, simd.not_u64s(rhs));
        }
        for ((out, &lhs), &rhs) in out_tail.iter_mut().zip(lhs_tail).zip(rhs_tail) {
            *out = lhs & !rhs;
        }
    }
}

struct NotIntoKernel<'a> {
    src: &'a [u64; MICRO_BATCH_WORDS],
    out: &'a mut [u64; MICRO_BATCH_WORDS],
}

impl WithSimd for NotIntoKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (src_head, src_tail) = S::as_simd_u64s(self.src);
        let (out_head, out_tail) = S::as_mut_simd_u64s(self.out);
        for (out, &src) in out_head.iter_mut().zip(src_head) {
            *out = simd.not_u64s(src);
        }
        for (out, &src) in out_tail.iter_mut().zip(src_tail) {
            *out = !src;
        }
    }
}

/// Dense active relative document indices within a 1024-doc micro-batch (`2,048 B`, 64B aligned).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveDocIds(pub [u16; MICRO_BATCH_DOCS]);

impl ActiveDocIds {
    /// Creates a zero-initialized active document ID buffer.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self([0_u16; MICRO_BATCH_DOCS])
    }

    /// Resets all 1024 entries to `0`.
    #[inline]
    pub fn clear(&mut self) {
        self.0.fill(0_u16);
    }

    /// Returns a shared slice over all 1024 entries.
    #[must_use]
    #[inline]
    pub const fn as_slice(&self) -> &[u16] {
        &self.0
    }

    /// Returns a mutable slice over all 1024 entries.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u16] {
        &mut self.0
    }

    /// Returns a shared reference to the fixed-size backing array.
    #[must_use]
    #[inline]
    pub const fn as_array(&self) -> &[u16; MICRO_BATCH_DOCS] {
        &self.0
    }

    /// Returns a mutable reference to the fixed-size backing array.
    #[inline]
    pub fn as_mut_array(&mut self) -> &mut [u16; MICRO_BATCH_DOCS] {
        &mut self.0
    }
}

impl Default for ActiveDocIds {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// 1024-doc floating-point score accumulator buffer (`4,096 B`, 64B aligned).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreBuffer(pub [f32; MICRO_BATCH_DOCS]);

impl ScoreBuffer {
    /// Creates a zero-initialized score buffer.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self([0.0_f32; MICRO_BATCH_DOCS])
    }

    /// Resets all 1024 score slots to `0.0`.
    #[inline]
    pub fn clear(&mut self) {
        self.0.fill(0.0_f32);
    }

    /// Returns a shared slice over all 1024 score entries.
    #[must_use]
    #[inline]
    pub const fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Returns a mutable slice over all 1024 score entries.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.0
    }

    /// Returns a shared reference to the fixed-size backing array.
    #[must_use]
    #[inline]
    pub const fn as_array(&self) -> &[f32; MICRO_BATCH_DOCS] {
        &self.0
    }

    /// Returns a mutable reference to the fixed-size backing array.
    #[inline]
    pub fn as_mut_array(&mut self) -> &mut [f32; MICRO_BATCH_DOCS] {
        &mut self.0
    }

    /// Accumulates `self[i] += rhs[i]` only for indices active in `mask`.
    #[inline]
    pub fn add_assign_masked(&mut self, mask: &SelectionMask, rhs: &Self) {
        mask.for_each_active(|doc_idx| {
            let idx = doc_idx as usize;
            self.0[idx] += rhs.0[idx];
        });
    }

    /// Accumulates `self[i] += value` only for indices active in `mask`.
    #[inline]
    pub fn add_assign_const_masked(&mut self, mask: &SelectionMask, value: f32) {
        mask.for_each_active(|doc_idx| {
            self.0[doc_idx as usize] += value;
        });
    }

    /// Scales `self[i] *= factor` only for indices active in `mask`.
    #[inline]
    pub fn scale_masked(&mut self, mask: &SelectionMask, factor: f32) {
        mask.for_each_active(|doc_idx| {
            self.0[doc_idx as usize] *= factor;
        });
    }
}

impl Default for ScoreBuffer {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Precomputed 256-entry Lucene 10 BM25 table of inverse norms, indexed by the quantized length
/// byte (`1 / (k1 * ((1 - b) + b * byte4_to_int(byte) / avgdl))` in `f32`; `1,024 B`, 64B
/// aligned).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25NormLut(pub [f32; NORM_LUT_LEN]);

impl Bm25NormLut {
    /// Creates a [`Bm25NormLut`] from 256 precomputed norm values.
    #[must_use]
    #[inline]
    pub const fn new(entries: [f32; NORM_LUT_LEN]) -> Self {
        Self(entries)
    }

    /// Creates a zero-initialized [`Bm25NormLut`].
    #[must_use]
    #[inline]
    pub const fn zeroed() -> Self {
        Self([0.0_f32; NORM_LUT_LEN])
    }

    /// Returns a shared slice over all 256 entries.
    #[must_use]
    #[inline]
    pub const fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Returns a mutable slice over all 256 entries.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.0
    }

    /// Returns a shared reference to the fixed-size backing array.
    #[must_use]
    #[inline]
    pub const fn as_array(&self) -> &[f32; NORM_LUT_LEN] {
        &self.0
    }

    /// Returns a mutable reference to the fixed-size backing array.
    #[inline]
    pub fn as_mut_array(&mut self) -> &mut [f32; NORM_LUT_LEN] {
        &mut self.0
    }

    /// Looks up the precomputed BM25 inverse norm for quantized 1-byte `norm`.
    #[must_use]
    #[inline]
    pub const fn get(&self, norm: u8) -> f32 {
        self.0[norm as usize]
    }
}

impl Default for Bm25NormLut {
    #[inline]
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Contiguous 64B-aligned container holding all four 1024-doc L1d working-set buffers with zero
/// inter-field padding (`7,296 B`, `align 64`).
///
/// Bundling all four buffers into a single `#[repr(C, align(64))]` allocation lets
/// [`MicroBatchScratch::allocate`] perform one atomic [`BoundedQueryArena::alloc_aligned64`]
/// reservation against `BreakerKind::Request` and return four disjoint `&mut` borrows in 100%
/// safe Rust.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroBatchBuffers {
    /// 1024-bit selection mask (`128 B`, offset `0`).
    pub selection_mask: SelectionMask,
    /// Dense active relative docID list (`2,048 B`, offset `128`).
    pub active_doc_ids: ActiveDocIds,
    /// 1024-lane BM25 score accumulator (`4,096 B`, offset `2,176`).
    pub score_buffer: ScoreBuffer,
    /// 256-entry BM25 norm lookup table (`1,024 B`, offset `6,272`).
    pub bm25_norm_lut: Bm25NormLut,
}

impl MicroBatchBuffers {
    /// Creates zero-initialized micro-batch working buffers.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            selection_mask: SelectionMask::new_empty(),
            active_doc_ids: ActiveDocIds::new(),
            score_buffer: ScoreBuffer::new(),
            bm25_norm_lut: Bm25NormLut::zeroed(),
        }
    }

    /// Creates zero-initialized micro-batch buffers preloaded with `bm25_norm_lut`.
    #[must_use]
    #[inline]
    pub const fn with_norm_lut(bm25_norm_lut: Bm25NormLut) -> Self {
        Self {
            selection_mask: SelectionMask::new_empty(),
            active_doc_ids: ActiveDocIds::new(),
            score_buffer: ScoreBuffer::new(),
            bm25_norm_lut,
        }
    }
}

impl Default for MicroBatchBuffers {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Borrowed 64B-aligned 1024-doc L1d micro-batch scratch allocated inside a
/// [`BoundedQueryArena`] (`BreakerKind::Request`).
#[derive(Debug)]
pub struct MicroBatchScratch<'a> {
    /// 1024-bit selection mask (`128 B`, 64B aligned).
    pub selection_mask: &'a mut SelectionMask,
    /// Dense active relative document indices (`2,048 B`, 64B aligned).
    pub active_doc_ids: &'a mut ActiveDocIds,
    /// 1024-lane floating-point score accumulator (`4,096 B`, 64B aligned).
    pub score_buffer: &'a mut ScoreBuffer,
    /// 256-entry BM25 length-norm lookup table (`1,024 B`, 64B aligned).
    pub bm25_norm_lut: &'a mut Bm25NormLut,
}

impl<'a> MicroBatchScratch<'a> {
    /// Allocates all four 64B-aligned micro-batch buffers atomically from `arena`.
    ///
    /// Bills exactly `7,296` bytes to `BreakerKind::Request` (and `BreakerKind::Parent`).
    /// Returns HTTP `429 circuit_breaking_exception` with zero leaked bytes if the budget is
    /// exceeded.
    pub fn allocate(arena: &'a mut BoundedQueryArena) -> QuorixResult<Self> {
        let slot = arena.alloc_aligned64(MicroBatchBuffers::new())?;
        Ok(Self::from_buffers(&mut slot.0))
    }

    /// Allocates all four 64B-aligned micro-batch buffers atomically from `arena`, initializing
    /// [`Self::bm25_norm_lut`] with `norm_lut`.
    pub fn allocate_with_norm_lut(
        arena: &'a mut BoundedQueryArena,
        norm_lut: Bm25NormLut,
    ) -> QuorixResult<Self> {
        let slot = arena.alloc_aligned64(MicroBatchBuffers::with_norm_lut(norm_lut))?;
        Ok(Self::from_buffers(&mut slot.0))
    }

    /// Returns the combined hot working-set footprint in bytes (`7,296 B`).
    #[must_use]
    #[inline]
    pub const fn working_set_bytes() -> usize {
        HOT_WORKING_SET_BYTES
    }

    /// Clears `selection_mask` and `score_buffer` for the next 1024-doc window while preserving
    /// `bm25_norm_lut`.
    #[inline]
    pub fn reset_window(&mut self) {
        self.selection_mask.clear_all();
        self.score_buffer.clear();
    }

    /// Clears all four micro-batch buffers.
    #[inline]
    pub fn clear_all(&mut self) {
        self.selection_mask.clear_all();
        self.active_doc_ids.clear();
        self.score_buffer.clear();
        *self.bm25_norm_lut = Bm25NormLut::zeroed();
    }

    #[inline]
    fn from_buffers(buffers: &'a mut MicroBatchBuffers) -> Self {
        Self {
            selection_mask: &mut buffers.selection_mask,
            active_doc_ids: &mut buffers.active_doc_ids,
            score_buffer: &mut buffers.score_buffer,
            bm25_norm_lut: &mut buffers.bm25_norm_lut,
        }
    }
}

// Compile-time invariants locking the 1024-doc L1d working-set layout.
const _: () = {
    assert!(MICRO_BATCH_DOCS == 1024);
    assert!(MICRO_BATCH_WORDS == 16);
    assert!(MICRO_BATCH_WORDS * 64 == MICRO_BATCH_DOCS);
    assert!(NORM_LUT_LEN == 256);

    assert!(size_of::<SelectionMask>() == 128);
    assert!(size_of::<ActiveDocIds>() == 2048);
    assert!(size_of::<ScoreBuffer>() == 4096);
    assert!(size_of::<Bm25NormLut>() == 1024);

    assert!(align_of::<SelectionMask>() == CACHE_LINE_ALIGN);
    assert!(align_of::<ActiveDocIds>() == CACHE_LINE_ALIGN);
    assert!(align_of::<ScoreBuffer>() == CACHE_LINE_ALIGN);
    assert!(align_of::<Bm25NormLut>() == CACHE_LINE_ALIGN);

    assert!(HOT_WORKING_SET_BYTES == 7296);
    assert!(HOT_WORKING_SET_BYTES <= HOT_WORKING_SET_MAX_BYTES);

    assert!(size_of::<MicroBatchBuffers>() == HOT_WORKING_SET_BYTES);
    assert!(align_of::<MicroBatchBuffers>() == CACHE_LINE_ALIGN);
    assert!(size_of::<Aligned64<MicroBatchBuffers>>() == HOT_WORKING_SET_BYTES);
    assert!(align_of::<Aligned64<MicroBatchBuffers>>() == CACHE_LINE_ALIGN);

    assert!(offset_of!(MicroBatchBuffers, selection_mask) == 0);
    assert!(offset_of!(MicroBatchBuffers, active_doc_ids) == 128);
    assert!(offset_of!(MicroBatchBuffers, score_buffer) == 2176);
    assert!(offset_of!(MicroBatchBuffers, bm25_norm_lut) == 6272);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_mask_bit_helpers_and_mask_tail() {
        let mut mask = SelectionMask::default();
        assert!(mask.is_empty());
        assert!(!mask.is_full());
        assert_eq!(mask.first_set_bit(), None);
        assert_eq!(mask.count_ones(), 0);

        for idx in [0, 63, 64, 511, 1023] {
            mask.set(idx);
            assert!(mask.is_set(idx));
        }
        assert_eq!(mask.count_ones(), 5);
        assert_eq!(mask.first_set_bit(), Some(0));
        assert!(!mask.is_empty());

        mask.clear(0);
        assert_eq!(mask.first_set_bit(), Some(63));
        assert!(!mask.is_set(0));

        let round_trip = SelectionMask::from(*mask.as_ref());
        assert_eq!(round_trip, mask);
        assert_eq!(round_trip.as_words(), mask.as_words());

        let mut all = SelectionMask::new_all();
        assert!(all.is_full());
        all.mask_tail(usize::MAX);
        assert!(all.is_full());
        all.mask_tail(1024);
        assert!(all.is_full());
        all.mask_tail(128);
        assert_eq!(all.count_ones(), 128);
        assert!(all.is_set(127));
        assert!(!all.is_set(128));
        all.mask_tail(65);
        assert_eq!(all.count_ones(), 65);
        assert!(all.is_set(64));
        assert!(!all.is_set(65));
        all.mask_tail(64);
        assert_eq!(all.count_ones(), 64);
        all.mask_tail(0);
        assert!(all.is_empty());
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn selection_mask_set_panics_out_of_bounds() {
        let mut mask = SelectionMask::new_empty();
        mask.set(MICRO_BATCH_DOCS);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn selection_mask_clear_panics_out_of_bounds() {
        let mut mask = SelectionMask::new_empty();
        mask.clear(MICRO_BATCH_DOCS);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn selection_mask_is_set_panics_out_of_bounds() {
        let mask = SelectionMask::new_empty();
        let _ = mask.is_set(MICRO_BATCH_DOCS);
    }

    #[test]
    fn score_buffer_masked_ops_preserve_inactive_lanes() {
        let mut scores = ScoreBuffer([f32::NAN; MICRO_BATCH_DOCS]);
        let mut rhs = ScoreBuffer([f32::NEG_INFINITY; MICRO_BATCH_DOCS]);
        let mut mask = SelectionMask::new_empty();

        for idx in [0, 63, 64, 512, 1023] {
            mask.set(idx);
            scores.0[idx] = 1.5;
            rhs.0[idx] = 2.5;
        }

        scores.add_assign_masked(&mask, &rhs);
        scores.add_assign_const_masked(&mask, 1.0);
        scores.scale_masked(&mask, 0.5);

        for (idx, &score) in scores.0.iter().enumerate() {
            if mask.is_set(idx) {
                assert_eq!(score, 2.5);
            } else {
                assert!(score.is_nan(), "inactive lane {idx} was modified");
            }
        }

        scores.clear();
        assert!(scores.as_slice().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn bm25_norm_lut_lookup_and_mutators() {
        let mut lut = Bm25NormLut::default();
        assert!(lut.as_slice().iter().all(|&v| v == 0.0));
        for (i, slot) in lut.as_mut_slice().iter_mut().enumerate() {
            *slot = (i as f32) * 0.25 + 1.0;
        }
        let copied = Bm25NormLut::new(*lut.as_array());
        for norm in 0..=u8::MAX {
            assert_eq!(copied.get(norm), (norm as f32) * 0.25 + 1.0);
        }
        assert_eq!(copied.as_slice().len(), NORM_LUT_LEN);
    }
}
