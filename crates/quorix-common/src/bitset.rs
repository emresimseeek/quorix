//! Zero-cycle bitset views, Block-Join [`ParentBitset`], and [`EffectiveLiveDocs`] primitives.
//!
//! Defined in `quorix-common` so `quorix-index`, `quorix-query`, and `quorix-vector` share parent
//! and live-doc bitsets with zero crate cycles.

use std::ops::RangeInclusive;
use std::sync::Arc;

use crate::error::{QuorixError, QuorixResult};

/// Number of `u64` words in a 1024-document L1d `SelectionMask`.
pub const SELECTION_MASK_WORDS: usize = 16;

/// Number of documents covered by a single 1024-document L1d `SelectionMask` micro-batch.
pub const SELECTION_MASK_DOCS: u32 = 1024;

/// Returns the minimum number of `u64` words required to represent `len_bits` bits.
#[must_use]
pub const fn words_for_bits(len_bits: u32) -> usize {
    (len_bits as u64).div_ceil(64) as usize
}

/// Mask selecting only the valid low bits in the final `u64` word of a bitset with `len_bits` bits.
#[inline]
const fn tail_word_mask(len_bits: u32) -> u64 {
    let rem = len_bits & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Read-only view over a packed `u64` bitset indexed by segment-local `doc_id`.
///
/// Implementations must mask out any padding bits `>= len_bits()` in the final word and return
/// `0` from [`Self::word`] for indices `>= word_count()`.
pub trait BitsetView {
    /// Total logical bit capacity of this view.
    fn len_bits(&self) -> u32;

    /// Returns `true` if [`Self::len_bits`] is zero.
    fn is_empty(&self) -> bool {
        self.len_bits() == 0
    }

    /// Returns `true` if `doc_id < self.len_bits()` and the bit at `doc_id` is set.
    fn contains(&self, doc_id: u32) -> bool;

    /// Returns the total number of set bits in `0..self.len_bits()`.
    fn count_ones(&self) -> u32;

    /// Returns the smallest set bit `>= from_doc`, if any exists within `0..self.len_bits()`.
    fn next_set_bit(&self, from_doc: u32) -> Option<u32>;

    /// Returns the largest set bit `<= from_doc`, if any exists within `0..self.len_bits()`.
    fn prev_set_bit(&self, from_doc: u32) -> Option<u32>;

    /// Number of logical `u64` words (`words_for_bits(self.len_bits())`).
    fn word_count(&self) -> usize;

    /// Returns the masked 64-bit word at `idx`, or `0` if `idx >= self.word_count()`.
    fn word(&self, idx: usize) -> u64;
}

impl<T: BitsetView + ?Sized> BitsetView for &T {
    fn len_bits(&self) -> u32 {
        (**self).len_bits()
    }

    fn is_empty(&self) -> bool {
        (**self).is_empty()
    }

    fn contains(&self, doc_id: u32) -> bool {
        (**self).contains(doc_id)
    }

    fn count_ones(&self) -> u32 {
        (**self).count_ones()
    }

    fn next_set_bit(&self, from_doc: u32) -> Option<u32> {
        (**self).next_set_bit(from_doc)
    }

    fn prev_set_bit(&self, from_doc: u32) -> Option<u32> {
        (**self).prev_set_bit(from_doc)
    }

    fn word_count(&self) -> usize {
        (**self).word_count()
    }

    fn word(&self, idx: usize) -> u64 {
        (**self).word(idx)
    }
}

/// Zero-copy borrowed view over packed `u64` words.
///
/// Dirty tail bits `>= len_bits` in the underlying slice are masked logically on every read and
/// ignored during [`PartialEq`] comparisons so callers never observe out-of-range bits.
#[derive(Debug, Clone, Copy)]
pub struct SliceBitsetView<'a> {
    words: &'a [u64],
    len_bits: u32,
}

impl<'a> SliceBitsetView<'a> {
    /// Creates a [`SliceBitsetView`] over `words` with logical length `len_bits`.
    ///
    /// Extra trailing padding words (e.g., for 64B SIMD alignment) are safely ignored.
    /// Returns [`QuorixError::IllegalArgument`] if `words` is too short for `len_bits`.
    pub fn new(words: &'a [u64], len_bits: u32) -> QuorixResult<Self> {
        let needed = words_for_bits(len_bits);
        if words.len() < needed {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "bitset slice too short for {len_bits} bits: need {needed} words, got {}",
                    words.len()
                ),
            });
        }
        Ok(Self {
            words: &words[..needed],
            len_bits,
        })
    }

    /// Writes the masked words `start..start + out.len()` to `out`; words past the end are `0`.
    #[inline]
    fn fill_words(&self, start: usize, out: &mut [u64]) {
        let available = self.words.len().saturating_sub(start).min(out.len());
        out[..available].copy_from_slice(&self.words[start.min(self.words.len())..][..available]);
        out[available..].fill(0);
        if available > 0 && start + available == self.words.len() {
            out[available - 1] &= tail_word_mask(self.len_bits);
        }
    }

    /// Returns an empty zero-bit [`SliceBitsetView`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            words: &[],
            len_bits: 0,
        }
    }

    /// Returns the raw backing word slice (final word may contain unmasked tail bits `>= len_bits`).
    #[must_use]
    pub const fn as_raw_words(&self) -> &'a [u64] {
        self.words
    }
}

impl PartialEq for SliceBitsetView<'_> {
    fn eq(&self, other: &Self) -> bool {
        if self.len_bits != other.len_bits {
            return false;
        }
        match (self.words.split_last(), other.words.split_last()) {
            (None, None) => true,
            (Some((&a_last, a_prefix)), Some((&b_last, b_prefix))) => {
                let mask = tail_word_mask(self.len_bits);
                a_prefix == b_prefix && (a_last & mask) == (b_last & mask)
            }
            _ => false,
        }
    }
}

impl Eq for SliceBitsetView<'_> {}

impl BitsetView for SliceBitsetView<'_> {
    fn len_bits(&self) -> u32 {
        self.len_bits
    }

    fn contains(&self, doc_id: u32) -> bool {
        if doc_id >= self.len_bits {
            return false;
        }
        let word_idx = (doc_id >> 6) as usize;
        let bit = 1u64 << (doc_id & 63);
        (self.words[word_idx] & bit) != 0
    }

    fn count_ones(&self) -> u32 {
        let Some((&last, prefix)) = self.words.split_last() else {
            return 0;
        };
        let prefix_ones: u32 = prefix.iter().map(|w| w.count_ones()).sum();
        prefix_ones + (last & tail_word_mask(self.len_bits)).count_ones()
    }

    fn next_set_bit(&self, from_doc: u32) -> Option<u32> {
        if from_doc >= self.len_bits {
            return None;
        }
        let start_word = (from_doc >> 6) as usize;
        let first = self.word(start_word) & (u64::MAX << (from_doc & 63));
        if first != 0 {
            return Some((start_word as u32) * 64 + first.trailing_zeros());
        }
        for w_idx in (start_word + 1)..self.words.len() {
            let w = self.word(w_idx);
            if w != 0 {
                return Some((w_idx as u32) * 64 + w.trailing_zeros());
            }
        }
        None
    }

    fn prev_set_bit(&self, from_doc: u32) -> Option<u32> {
        if self.len_bits == 0 {
            return None;
        }
        let clamped = from_doc.min(self.len_bits - 1);
        let start_word = (clamped >> 6) as usize;
        let first_mask = u64::MAX >> (63 - (clamped & 63));
        let first = self.word(start_word) & first_mask;
        if first != 0 {
            return Some((start_word as u32) * 64 + (63 - first.leading_zeros()));
        }
        for w_idx in (0..start_word).rev() {
            let w = self.word(w_idx);
            if w != 0 {
                return Some((w_idx as u32) * 64 + (63 - w.leading_zeros()));
            }
        }
        None
    }

    fn word_count(&self) -> usize {
        self.words.len()
    }

    fn word(&self, idx: usize) -> u64 {
        let Some(&raw) = self.words.get(idx) else {
            return 0;
        };
        if idx + 1 == self.words.len() {
            raw & tail_word_mask(self.len_bits)
        } else {
            raw
        }
    }
}

/// Owned fixed-length bitset storing packed `u64` words with tail bits always cleared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedBitset {
    words: Vec<u64>,
    len_bits: u32,
}

impl FixedBitset {
    /// Creates an all-zero [`FixedBitset`] with `len_bits` logical bits.
    #[must_use]
    pub fn new_empty(len_bits: u32) -> Self {
        Self {
            words: vec![0u64; words_for_bits(len_bits)],
            len_bits,
        }
    }

    /// Creates an all-ones [`FixedBitset`] with `len_bits` logical bits (tail bits zeroed).
    #[must_use]
    pub fn new_all_set(len_bits: u32) -> Self {
        let mut bitset = Self {
            words: vec![u64::MAX; words_for_bits(len_bits)],
            len_bits,
        };
        bitset.mask_tail();
        bitset
    }

    /// Constructs a [`FixedBitset`] from owned `words`, truncating extra padding words and
    /// clearing dirty tail bits `>= len_bits`.
    pub fn from_words(mut words: Vec<u64>, len_bits: u32) -> QuorixResult<Self> {
        let needed = words_for_bits(len_bits);
        if words.len() < needed {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "bitset vec too short for {len_bits} bits: need {needed} words, got {}",
                    words.len()
                ),
            });
        }
        words.truncate(needed);
        let mut bitset = Self { words, len_bits };
        bitset.mask_tail();
        Ok(bitset)
    }

    /// Returns a zero-copy [`SliceBitsetView`] over this bitset.
    #[must_use]
    pub fn as_view(&self) -> SliceBitsetView<'_> {
        SliceBitsetView {
            words: &self.words,
            len_bits: self.len_bits,
        }
    }

    /// Returns the backing packed `u64` words (tail bits `>= len_bits` are guaranteed zero).
    #[must_use]
    pub fn as_words(&self) -> &[u64] {
        &self.words
    }

    /// Returns the backing packed `u64` words for bulk writes.
    ///
    /// Callers must keep every bit `>= len_bits()` zero; this type's `count_ones`, `or_with` and
    /// equality rely on that invariant.
    pub fn as_words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    /// Calls `f` with every set doc id in ascending order.
    pub fn for_each_set_bit(&self, mut f: impl FnMut(u32)) {
        for (idx, &word) in self.words.iter().enumerate() {
            let base = (idx as u32) << 6;
            let mut word = word;
            while word != 0 {
                f(base + word.trailing_zeros());
                word &= word - 1;
            }
        }
    }

    /// Sets bit `doc_id`. Panics if `doc_id >= self.len_bits()`.
    pub fn set(&mut self, doc_id: u32) {
        assert!(
            doc_id < self.len_bits,
            "doc_id {doc_id} out of bounds for FixedBitset of length {}",
            self.len_bits
        );
        self.words[(doc_id >> 6) as usize] |= 1u64 << (doc_id & 63);
    }

    /// Clears bit `doc_id`. Panics if `doc_id >= self.len_bits()`.
    pub fn clear(&mut self, doc_id: u32) {
        assert!(
            doc_id < self.len_bits,
            "doc_id {doc_id} out of bounds for FixedBitset of length {}",
            self.len_bits
        );
        self.words[(doc_id >> 6) as usize] &= !(1u64 << (doc_id & 63));
    }

    /// Computes in-place bitwise AND with `other` (bits past `other.len_bits()` are cleared).
    pub fn and_with<B: BitsetView + ?Sized>(&mut self, other: &B) {
        for (idx, word) in self.words.iter_mut().enumerate() {
            *word &= other.word(idx);
        }
    }

    /// Computes in-place bitwise AND-NOT with `other` (clears bits set in `other`).
    pub fn and_not_with<B: BitsetView + ?Sized>(&mut self, other: &B) {
        for (idx, word) in self.words.iter_mut().enumerate() {
            *word &= !other.word(idx);
        }
    }

    /// Computes in-place bitwise OR with `other`, preserving zeroed tail bits `>= self.len_bits()`.
    pub fn or_with<B: BitsetView + ?Sized>(&mut self, other: &B) {
        for (idx, word) in self.words.iter_mut().enumerate() {
            *word |= other.word(idx);
        }
        self.mask_tail();
    }

    #[inline]
    fn mask_tail(&mut self) {
        if let Some(last) = self.words.last_mut() {
            *last &= tail_word_mask(self.len_bits);
        }
    }
}

impl BitsetView for FixedBitset {
    fn len_bits(&self) -> u32 {
        self.len_bits
    }

    fn contains(&self, doc_id: u32) -> bool {
        self.as_view().contains(doc_id)
    }

    fn count_ones(&self) -> u32 {
        self.as_view().count_ones()
    }

    fn next_set_bit(&self, from_doc: u32) -> Option<u32> {
        self.as_view().next_set_bit(from_doc)
    }

    fn prev_set_bit(&self, from_doc: u32) -> Option<u32> {
        self.as_view().prev_set_bit(from_doc)
    }

    fn word_count(&self) -> usize {
        self.words.len()
    }

    fn word(&self, idx: usize) -> u64 {
        self.as_view().word(idx)
    }
}

/// Block-Join parent marker bitset following the contiguous `[child_0..child_{m-1}, parent]`
/// segment layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParentBitset<'a> {
    view: SliceBitsetView<'a>,
}

impl<'a> ParentBitset<'a> {
    /// Wraps a [`SliceBitsetView`] marking parent document positions.
    #[must_use]
    pub const fn new(view: SliceBitsetView<'a>) -> Self {
        Self { view }
    }

    /// Creates a [`ParentBitset`] directly from packed words and logical document count.
    pub fn from_words(words: &'a [u64], len_bits: u32) -> QuorixResult<Self> {
        SliceBitsetView::new(words, len_bits).map(Self::new)
    }

    /// Returns the underlying [`SliceBitsetView`].
    #[must_use]
    pub const fn as_view(&self) -> SliceBitsetView<'a> {
        self.view
    }

    /// Returns `true` if `doc_id` is marked as a parent document.
    #[must_use]
    pub fn is_parent(&self, doc_id: u32) -> bool {
        self.view.contains(doc_id)
    }

    /// Finds the smallest parent bit `>= from_doc` using `trailing_zeros` (`tzcnt`).
    #[must_use]
    pub fn next_set_bit(&self, from_doc: u32) -> Option<u32> {
        self.view.next_set_bit(from_doc)
    }

    /// Finds the largest parent bit `<= from_doc` using `leading_zeros`.
    #[must_use]
    pub fn prev_set_bit(&self, from_doc: u32) -> Option<u32> {
        self.view.prev_set_bit(from_doc)
    }

    /// Returns the owning parent `doc_id` for `doc_id` (returns `Some(doc_id)` if `doc_id` itself
    /// is a parent document).
    #[must_use]
    pub fn parent_of(&self, doc_id: u32) -> Option<u32> {
        self.next_set_bit(doc_id)
    }

    /// Returns the inclusive child `doc_id` range for `parent_doc_id`, or `None` if
    /// `parent_doc_id` is not a parent or has zero children.
    #[must_use]
    pub fn children_range(&self, parent_doc_id: u32) -> Option<RangeInclusive<u32>> {
        if !self.is_parent(parent_doc_id) || parent_doc_id == 0 {
            return None;
        }
        let prev_doc = parent_doc_id - 1;
        let first_child = self.prev_set_bit(prev_doc).map_or(0, |prev| prev + 1);
        if first_child > prev_doc {
            None
        } else {
            Some(first_child..=prev_doc)
        }
    }

    /// Returns the full atomic Block-Join range `[prev_parent + 1 ..= parent_doc_id]` for
    /// deletions and updates, or `None` if `parent_doc_id` is not a parent.
    #[must_use]
    pub fn block_range(&self, parent_doc_id: u32) -> Option<RangeInclusive<u32>> {
        if !self.is_parent(parent_doc_id) {
            return None;
        }
        let start = if parent_doc_id == 0 {
            0
        } else {
            self.prev_set_bit(parent_doc_id - 1)
                .map_or(0, |prev| prev + 1)
        };
        Some(start..=parent_doc_id)
    }
}

impl BitsetView for ParentBitset<'_> {
    fn len_bits(&self) -> u32 {
        self.view.len_bits()
    }

    fn contains(&self, doc_id: u32) -> bool {
        self.view.contains(doc_id)
    }

    fn count_ones(&self) -> u32 {
        self.view.count_ones()
    }

    fn next_set_bit(&self, from_doc: u32) -> Option<u32> {
        self.view.next_set_bit(from_doc)
    }

    fn prev_set_bit(&self, from_doc: u32) -> Option<u32> {
        self.view.prev_set_bit(from_doc)
    }

    fn word_count(&self) -> usize {
        self.view.word_count()
    }

    fn word(&self, idx: usize) -> u64 {
        self.view.word(idx)
    }
}

/// Effective live document mask combining `.del` tombstones and active DLS bitset.
///
/// Uncached per-request DLS bitsets are held by [`Arc`] inside the `*Owned` variants so their
/// memory is released as soon as the view (and everything derived from it) is dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffectiveLiveDocs<'a> {
    /// No deletions and no DLS restriction: all `0..max_doc` documents are visible.
    AllLive {
        /// Exclusive upper bound of segment-local document IDs.
        max_doc: u32,
    },
    /// Either tombstones or a DLS bitset is active, requiring one mask check.
    SingleMask {
        /// Exclusive upper bound of segment-local document IDs.
        max_doc: u32,
        /// Live or DLS mask view.
        mask: SliceBitsetView<'a>,
    },
    /// Single owned per-request mask (no tombstones); released when the view drops.
    SingleOwned {
        /// Exclusive upper bound of segment-local document IDs.
        max_doc: u32,
        /// Owned DLS mask.
        mask: Arc<FixedBitset>,
    },
    /// Both tombstones and a DLS bitset are active; visibility is their bitwise intersection.
    Intersected {
        /// Exclusive upper bound of segment-local document IDs.
        max_doc: u32,
        /// Segment live-doc mask (`.del` inverted).
        live: SliceBitsetView<'a>,
        /// Active DLS document mask.
        dls: SliceBitsetView<'a>,
    },
    /// Both tombstones and an owned per-request DLS bitset are active.
    IntersectedOwned {
        /// Exclusive upper bound of segment-local document IDs.
        max_doc: u32,
        /// Segment live-doc mask (`.del` inverted).
        live: SliceBitsetView<'a>,
        /// Owned per-request DLS document mask.
        dls: Arc<FixedBitset>,
    },
}

impl<'a> EffectiveLiveDocs<'a> {
    /// Constructs the tightest [`EffectiveLiveDocs`] variant from optional `live` and `dls` masks.
    #[must_use]
    pub const fn from_parts(
        max_doc: u32,
        live: Option<SliceBitsetView<'a>>,
        dls: Option<SliceBitsetView<'a>>,
    ) -> Self {
        match (live, dls) {
            (None, None) => Self::AllLive { max_doc },
            (Some(mask), None) | (None, Some(mask)) => Self::SingleMask { max_doc, mask },
            (Some(live), Some(dls)) => Self::Intersected { max_doc, live, dls },
        }
    }

    /// Constructs an [`EffectiveLiveDocs`] holding an owned per-request mask so its memory is
    /// reclaimed when the returned view drops.
    #[must_use]
    pub const fn from_parts_owned(
        max_doc: u32,
        live: Option<SliceBitsetView<'a>>,
        dls: Arc<FixedBitset>,
    ) -> Self {
        match live {
            None => Self::SingleOwned { max_doc, mask: dls },
            Some(live) => Self::IntersectedOwned { max_doc, live, dls },
        }
    }

    /// Returns the exclusive segment document upper bound (`max_doc`).
    #[must_use]
    pub const fn max_doc(&self) -> u32 {
        match self {
            Self::AllLive { max_doc }
            | Self::SingleMask { max_doc, .. }
            | Self::SingleOwned { max_doc, .. }
            | Self::Intersected { max_doc, .. }
            | Self::IntersectedOwned { max_doc, .. } => *max_doc,
        }
    }

    /// Returns `true` if `doc_id` is live and permitted by DLS.
    #[must_use]
    pub fn is_live(&self, doc_id: u32) -> bool {
        self.contains(doc_id)
    }

    /// Returns the smallest live/permitted `doc_id >= from_doc`, if any.
    #[must_use]
    pub fn next_live(&self, from_doc: u32) -> Option<u32> {
        self.next_set_bit(from_doc)
    }

    /// Returns the largest live/permitted `doc_id <= from_doc`, if any.
    #[must_use]
    pub fn prev_live(&self, from_doc: u32) -> Option<u32> {
        self.prev_set_bit(from_doc)
    }

    /// Populates a 1024-doc L1d `SelectionMask` covering `[base_doc, base_doc + 1024)` and
    /// returns the number of active documents inside that window.
    ///
    /// Always overwrites all 16 words of `out`. Supports both 64-doc aligned and arbitrary
    /// unaligned `base_doc` offsets.
    pub fn fill_selection_mask_1024(
        &self,
        base_doc: u32,
        out: &mut [u64; SELECTION_MASK_WORDS],
    ) -> u32 {
        if base_doc >= self.max_doc() {
            *out = [0u64; SELECTION_MASK_WORDS];
            return 0;
        }

        let start_word = (base_doc >> 6) as usize;
        let shift = base_doc & 63;
        let mut active = 0u32;

        // One call fetches the 17 source words an unaligned window can touch.
        let mut src = [0_u64; SELECTION_MASK_WORDS + 1];
        self.fill_words(start_word, &mut src);
        if shift == 0 {
            for (dst, &w) in out.iter_mut().zip(&src) {
                *dst = w;
                active += w.count_ones();
            }
        } else {
            let inv_shift = 64 - shift;
            for (i, dst) in out.iter_mut().enumerate() {
                let w = (src[i] >> shift) | (src[i + 1] << inv_shift);
                *dst = w;
                active += w.count_ones();
            }
        }

        active
    }

    /// Writes the masked words `start..start + out.len()` to `out`, with the same values
    /// [`BitsetView::word`] returns, but resolving the variant once for the whole run.
    pub fn fill_words(&self, start: usize, out: &mut [u64]) {
        let max_doc = self.max_doc();
        let wc = words_for_bits(max_doc);
        match self {
            Self::AllLive { .. } => out.fill(u64::MAX),
            Self::SingleMask { mask, .. } => mask.fill_words(start, out),
            Self::SingleOwned { mask, .. } => mask.as_view().fill_words(start, out),
            Self::Intersected { live, dls, .. } => {
                live.fill_words(start, out);
                let mut other = [0_u64; SELECTION_MASK_WORDS + 1];
                for (n, chunk) in out.chunks_mut(other.len()).enumerate() {
                    dls.fill_words(start + n * other.len(), &mut other[..chunk.len()]);
                    for (word, &d) in chunk.iter_mut().zip(&other) {
                        *word &= d;
                    }
                }
            }
            Self::IntersectedOwned { live, dls, .. } => {
                let dls = dls.as_view();
                live.fill_words(start, out);
                let mut other = [0_u64; SELECTION_MASK_WORDS + 1];
                for (n, chunk) in out.chunks_mut(other.len()).enumerate() {
                    dls.fill_words(start + n * other.len(), &mut other[..chunk.len()]);
                    for (word, &d) in chunk.iter_mut().zip(&other) {
                        *word &= d;
                    }
                }
            }
        }
        // Words at or past `wc` read as zero and the last word is cut at `max_doc`.
        let from_start = wc.saturating_sub(start).min(out.len());
        out[from_start..].fill(0);
        if from_start > 0 && start + from_start == wc {
            out[from_start - 1] &= tail_word_mask(max_doc);
        }
    }

    /// Upper bound of bits that can ever be set in masked variants (clamped to underlying views).
    #[inline]
    fn effective_limit(&self) -> u32 {
        match self {
            Self::AllLive { max_doc } => *max_doc,
            Self::SingleMask { max_doc, mask } => (*max_doc).min(mask.len_bits()),
            Self::SingleOwned { max_doc, mask } => (*max_doc).min(mask.len_bits()),
            Self::Intersected { max_doc, live, dls } => {
                (*max_doc).min(live.len_bits()).min(dls.len_bits())
            }
            Self::IntersectedOwned { max_doc, live, dls } => {
                (*max_doc).min(live.len_bits()).min(dls.len_bits())
            }
        }
    }
}

impl BitsetView for EffectiveLiveDocs<'_> {
    fn len_bits(&self) -> u32 {
        self.max_doc()
    }

    fn contains(&self, doc_id: u32) -> bool {
        match self {
            Self::AllLive { max_doc } => doc_id < *max_doc,
            Self::SingleMask { max_doc, mask } => doc_id < *max_doc && mask.contains(doc_id),
            Self::SingleOwned { max_doc, mask } => doc_id < *max_doc && mask.contains(doc_id),
            Self::Intersected { max_doc, live, dls } => {
                doc_id < *max_doc && live.contains(doc_id) && dls.contains(doc_id)
            }
            Self::IntersectedOwned { max_doc, live, dls } => {
                doc_id < *max_doc && live.contains(doc_id) && dls.contains(doc_id)
            }
        }
    }

    fn count_ones(&self) -> u32 {
        match self {
            Self::AllLive { max_doc } => *max_doc,
            Self::SingleMask { max_doc, mask } => {
                if mask.len_bits() <= *max_doc {
                    mask.count_ones()
                } else {
                    (0..words_for_bits(*max_doc))
                        .map(|i| self.word(i).count_ones())
                        .sum()
                }
            }
            Self::SingleOwned { max_doc, mask } => {
                if mask.len_bits() <= *max_doc {
                    mask.count_ones()
                } else {
                    (0..words_for_bits(*max_doc))
                        .map(|i| self.word(i).count_ones())
                        .sum()
                }
            }
            Self::Intersected { .. } | Self::IntersectedOwned { .. } => {
                let limit_words = words_for_bits(self.effective_limit());
                (0..limit_words).map(|i| self.word(i).count_ones()).sum()
            }
        }
    }

    fn next_set_bit(&self, from_doc: u32) -> Option<u32> {
        let limit = self.effective_limit();
        if from_doc >= limit {
            return None;
        }
        if matches!(self, Self::AllLive { .. }) {
            return Some(from_doc);
        }
        let start_word = (from_doc >> 6) as usize;
        let end_words = words_for_bits(limit);
        let first = self.word(start_word) & (u64::MAX << (from_doc & 63));
        if first != 0 {
            return Some((start_word as u32) * 64 + first.trailing_zeros());
        }
        for w_idx in (start_word + 1)..end_words {
            let w = self.word(w_idx);
            if w != 0 {
                return Some((w_idx as u32) * 64 + w.trailing_zeros());
            }
        }
        None
    }

    fn prev_set_bit(&self, from_doc: u32) -> Option<u32> {
        let limit = self.effective_limit();
        if limit == 0 {
            return None;
        }
        let clamped = from_doc.min(limit - 1);
        if matches!(self, Self::AllLive { .. }) {
            return Some(clamped);
        }
        let start_word = (clamped >> 6) as usize;
        let first_mask = u64::MAX >> (63 - (clamped & 63));
        let first = self.word(start_word) & first_mask;
        if first != 0 {
            return Some((start_word as u32) * 64 + (63 - first.leading_zeros()));
        }
        for w_idx in (0..start_word).rev() {
            let w = self.word(w_idx);
            if w != 0 {
                return Some((w_idx as u32) * 64 + (63 - w.leading_zeros()));
            }
        }
        None
    }

    fn word_count(&self) -> usize {
        words_for_bits(self.max_doc())
    }

    fn word(&self, idx: usize) -> u64 {
        let max_doc = self.max_doc();
        let wc = words_for_bits(max_doc);
        if idx >= wc {
            return 0;
        }
        let raw = match self {
            Self::AllLive { .. } => u64::MAX,
            Self::SingleMask { mask, .. } => mask.word(idx),
            Self::SingleOwned { mask, .. } => mask.word(idx),
            Self::Intersected { live, dls, .. } => live.word(idx) & dls.word(idx),
            Self::IntersectedOwned { live, dls, .. } => live.word(idx) & dls.word(idx),
        };
        if idx + 1 == wc {
            raw & tail_word_mask(max_doc)
        } else {
            raw
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_live_docs_fill_words_matches_word() {
        let max_doc = 3000_u32;
        let mut live = FixedBitset::new_all_set(2900);
        live.clear(5);
        live.clear(2899);
        let mut dls = FixedBitset::new_empty(3100);
        for id in (0..3100).step_by(3) {
            dls.set(id);
        }
        let variants = [
            EffectiveLiveDocs::from_parts(max_doc, None, None),
            EffectiveLiveDocs::from_parts(max_doc, Some(live.as_view()), None),
            EffectiveLiveDocs::from_parts(max_doc, None, Some(dls.as_view())),
            EffectiveLiveDocs::from_parts(max_doc, Some(live.as_view()), Some(dls.as_view())),
        ];
        for view in &variants {
            for start in [0_usize, 1, 20, 40, 46, 47, 60] {
                let mut got = [0_u64; 17];
                view.fill_words(start, &mut got);
                for (i, &word) in got.iter().enumerate() {
                    assert_eq!(word, view.word(start + i), "start {start} word {i}");
                }
            }
        }
    }

    #[test]
    fn for_each_set_bit_visits_set_ids_in_ascending_order() {
        let mut bits = FixedBitset::new_empty(200);
        for id in [0_u32, 1, 63, 64, 130, 199] {
            bits.set(id);
        }
        let mut seen = Vec::new();
        bits.for_each_set_bit(|id| seen.push(id));
        assert_eq!(seen, [0, 1, 63, 64, 130, 199]);
        let mut none = 0;
        FixedBitset::new_empty(0).for_each_set_bit(|_| none += 1);
        assert_eq!(none, 0);
    }

    fn verify_against_oracle<B: BitsetView + ?Sized>(view: &B, bits: &[bool]) {
        let len = bits.len() as u32;
        assert_eq!(view.len_bits(), len);
        assert_eq!(view.is_empty(), len == 0);
        assert_eq!(view.word_count(), words_for_bits(len));
        let expected_ones = bits.iter().filter(|&&b| b).count() as u32;
        assert_eq!(view.count_ones(), expected_ones);
        assert_eq!(view.word(view.word_count()), 0);
        assert_eq!(view.word(view.word_count() + 7), 0);

        let mut next_oracle = vec![None; bits.len()];
        let mut last_seen = None;
        for (i, &b) in bits.iter().enumerate().rev() {
            if b {
                last_seen = Some(i as u32);
            }
            next_oracle[i] = last_seen;
        }

        let mut prev_oracle = vec![None; bits.len()];
        let mut prev_seen = None;
        for (i, &b) in bits.iter().enumerate() {
            if b {
                prev_seen = Some(i as u32);
            }
            prev_oracle[i] = prev_seen;
        }

        for doc in 0..=len.saturating_add(5) {
            let expected_contains = bits.get(doc as usize).copied().unwrap_or(false);
            let expected_next = next_oracle.get(doc as usize).copied().flatten();
            let expected_prev = if bits.is_empty() {
                None
            } else {
                prev_oracle[(doc as usize).min(bits.len() - 1)]
            };
            assert_eq!(view.contains(doc), expected_contains, "contains({doc})");
            assert_eq!(view.next_set_bit(doc), expected_next, "next_set_bit({doc})");
            assert_eq!(view.prev_set_bit(doc), expected_prev, "prev_set_bit({doc})");
        }
        assert_eq!(view.next_set_bit(u32::MAX), None);
        assert_eq!(
            view.prev_set_bit(u32::MAX),
            prev_oracle.last().copied().flatten()
        );
    }

    #[test]
    fn empty_padding_and_short_slice_validation() {
        let empty = SliceBitsetView::empty();
        verify_against_oracle(&empty, &[]);
        assert_eq!(empty.as_raw_words(), &[] as &[u64]);

        let padded = [0b1010u64, u64::MAX, u64::MAX];
        let view = SliceBitsetView::new(&padded, 4).expect("padded slice valid");
        assert_eq!(view.as_raw_words().len(), 1);
        assert_eq!(view.word(0), 0b1010);
        assert_eq!(view.word(1), 0);
        assert_eq!(view.count_ones(), 2);

        let err = SliceBitsetView::new(&[0u64], 65).expect_err("short slice must fail");
        assert!(matches!(err, QuorixError::IllegalArgument { .. }));

        let owned_err = FixedBitset::from_words(vec![0u64], 65).expect_err("short vec must fail");
        assert!(matches!(owned_err, QuorixError::IllegalArgument { .. }));
        assert_eq!(words_for_bits(u32::MAX), 67_108_864);
    }

    #[test]
    fn dirty_tail_bits_are_masked_everywhere_and_ignored_in_eq() {
        for len_bits in [1u32, 5, 63, 65, 127] {
            let wc = words_for_bits(len_bits);
            let mut dirty = vec![0u64; wc];
            dirty[wc - 1] = !tail_word_mask(len_bits); // ONLY invalid tail bits set
            let clean = vec![0u64; wc];

            let dirty_view = SliceBitsetView::new(&dirty, len_bits).expect("dirty valid");
            let clean_view = SliceBitsetView::new(&clean, len_bits).expect("clean valid");

            assert_eq!(dirty_view, clean_view);
            assert_eq!(dirty_view.word(wc - 1), 0);
            verify_against_oracle(&dirty_view, &vec![false; len_bits as usize]);

            let parent = ParentBitset::new(dirty_view);
            assert_eq!(parent.parent_of(0), None);
            assert_eq!(parent.next_set_bit(0), None);
            assert_eq!(parent.prev_set_bit(len_bits), None);

            let owned = FixedBitset::from_words(dirty.clone(), len_bits).expect("owned valid");
            assert_eq!(owned.as_words(), clean.as_slice());
        }

        let words_a = [0b0101u64 | (0xFFFF_u64 << 4)];
        let words_b = [0b0101u64];
        let view_a = SliceBitsetView::new(&words_a, 4).expect("view_a");
        let view_b = SliceBitsetView::new(&words_b, 4).expect("view_b");
        assert_eq!(view_a, view_b);
    }

    #[test]
    fn oracle_matches_aligned_unaligned_and_boundary_sizes() {
        let sizes = [1u32, 63, 64, 65, 127, 128, 129, 191, 192, 193, 1024, 1025];
        for len_bits in sizes {
            let mut bits = vec![false; len_bits as usize];
            let mut fixed = FixedBitset::new_empty(len_bits);

            for i in 0..len_bits {
                if i == 0
                    || i == len_bits - 1
                    || i % 64 == 0
                    || i % 64 == 63
                    || i.is_multiple_of(17)
                {
                    bits[i as usize] = true;
                    fixed.set(i);
                }
            }

            let dyn_ref: &dyn BitsetView = &fixed;
            verify_against_oracle(dyn_ref, &bits);
            verify_against_oracle(&fixed.as_view(), &bits);

            // Also test all-set construction with dirty tail bits stripped.
            let all_set = FixedBitset::new_all_set(len_bits);
            assert_eq!(all_set.count_ones(), len_bits);
            assert_eq!(all_set.next_set_bit(0), Some(0));
            assert_eq!(all_set.prev_set_bit(len_bits + 10), Some(len_bits - 1));
            assert_eq!(all_set.next_set_bit(len_bits), None);
        }
    }

    #[test]
    fn fixed_bitset_mutations_and_mismatched_lengths() {
        let mut a = FixedBitset::new_empty(70);
        for d in [0, 5, 63, 64, 69] {
            a.set(d);
        }
        a.clear(5);
        assert!(!a.contains(5));

        let mut b = FixedBitset::new_empty(130);
        for d in [0, 63, 65, 69, 70, 71, 129] {
            b.set(d);
        }

        let mut or_res = a.clone();
        or_res.or_with(&b);
        assert_eq!(or_res.count_ones(), 5); // 0, 63, 64, 65, 69 (70, 71, 129 masked out)
        assert_eq!(or_res.word(1) & !tail_word_mask(70), 0);

        let mut and_res = a.clone();
        and_res.and_with(&b);
        assert_eq!(and_res.count_ones(), 3); // 0, 63, 69

        let mut and_not_res = a.clone();
        and_not_res.and_not_with(&b);
        assert_eq!(and_not_res.count_ones(), 1); // 64
        assert_eq!(and_not_res.next_set_bit(0), Some(64));

        // Shorter right-hand operand clears upper words in `and_with`.
        let short = FixedBitset::new_all_set(64);
        let mut narrowed = a.clone();
        narrowed.and_with(&short);
        assert_eq!(narrowed.word(0), a.word(0));
        assert_eq!(narrowed.word(1), 0);
    }

    #[test]
    fn parent_bitset_nested_blocks_and_word_boundaries() {
        // Layout (len_bits = 135):
        // - doc 0: parent (0 children)
        // - doc 1: parent (0 children)
        // - doc 2..=64: children 2..=63, parent 64 (crosses 63/64 word boundary)
        // - doc 65..=128: children 65..=127, parent 128 (crosses 127/128 word boundary)
        // - doc 129: parent (0 children)
        // - doc 130..=134: orphan trailing docs (no parent bit set)
        let mut words = vec![0u64; words_for_bits(135)];
        for p in [0u32, 1, 64, 128, 129] {
            words[(p >> 6) as usize] |= 1u64 << (p & 63);
        }
        // Dirty tail bits >= 135 must never be mistaken for parents.
        words[2] |= !tail_word_mask(135);

        let parent = ParentBitset::from_words(&words, 135).expect("valid ParentBitset");
        assert!(parent.is_parent(0));
        assert!(!parent.is_parent(2));
        assert_eq!(parent.parent_of(0), Some(0));
        assert_eq!(parent.parent_of(1), Some(1));
        assert_eq!(parent.parent_of(2), Some(64));
        assert_eq!(parent.parent_of(63), Some(64));
        assert_eq!(parent.parent_of(64), Some(64));
        assert_eq!(parent.parent_of(65), Some(128));
        assert_eq!(parent.parent_of(127), Some(128));
        assert_eq!(parent.parent_of(128), Some(128));
        assert_eq!(parent.parent_of(129), Some(129));
        assert_eq!(parent.parent_of(130), None);
        assert_eq!(parent.parent_of(134), None);
        assert_eq!(parent.parent_of(135), None);

        assert_eq!(parent.children_range(0), None);
        assert_eq!(parent.children_range(1), None);
        assert_eq!(parent.children_range(2), None);
        assert_eq!(parent.children_range(64), Some(2..=63));
        assert_eq!(parent.children_range(128), Some(65..=127));
        assert_eq!(parent.children_range(129), None);

        assert_eq!(parent.block_range(0), Some(0..=0));
        assert_eq!(parent.block_range(1), Some(1..=1));
        assert_eq!(parent.block_range(2), None);
        assert_eq!(parent.block_range(64), Some(2..=64));
        assert_eq!(parent.block_range(128), Some(65..=128));
        assert_eq!(parent.block_range(129), Some(129..=129));
    }

    #[test]
    fn effective_live_docs_variants_and_mismatched_lengths() {
        let all = EffectiveLiveDocs::from_parts(130, None, None);
        assert_eq!(all, EffectiveLiveDocs::AllLive { max_doc: 130 });
        assert_eq!(all.count_ones(), 130);
        assert!(all.is_live(0));
        assert!(all.is_live(129));
        assert!(!all.is_live(130));
        assert_eq!(all.next_live(12), Some(12));
        assert_eq!(all.next_live(130), None);
        assert_eq!(all.prev_live(500), Some(129));

        // Mask longer than max_doc with dirty bits beyond max_doc.
        let longer = FixedBitset::new_all_set(200);
        let single = EffectiveLiveDocs::from_parts(70, Some(longer.as_view()), None);
        assert!(matches!(single, EffectiveLiveDocs::SingleMask { .. }));
        assert_eq!(single.count_ones(), 70);
        assert_eq!(single.prev_live(200), Some(69));
        assert_eq!(single.word(1) & !tail_word_mask(70), 0);

        // Intersected with mismatched mask lengths (live=130, dls=66, max_doc=100).
        let mut live = FixedBitset::new_empty(130);
        let mut dls = FixedBitset::new_empty(66);
        for d in [0, 3, 63, 64, 65, 99, 129] {
            live.set(d);
        }
        for d in [1, 3, 63, 65] {
            dls.set(d);
        }
        let eff = EffectiveLiveDocs::from_parts(100, Some(live.as_view()), Some(dls.as_view()));
        assert!(matches!(eff, EffectiveLiveDocs::Intersected { .. }));
        let mut oracle = vec![false; 100];
        for d in [3usize, 63, 65] {
            oracle[d] = true;
        }
        verify_against_oracle(&eff, &oracle);
        assert_eq!(eff.next_live(0), Some(3));
        assert_eq!(eff.next_live(4), Some(63));
        assert_eq!(eff.next_live(64), Some(65));
        assert_eq!(eff.next_live(66), None);
        assert_eq!(eff.prev_live(99), Some(65));
    }

    #[test]
    fn fill_selection_mask_1024_aligned_unaligned_and_near_u32_max() {
        let max_doc = 2055u32;
        let mut live = FixedBitset::new_empty(max_doc);
        let mut dls = FixedBitset::new_empty(max_doc);
        for d in 0..max_doc {
            if d % 3 != 0 {
                live.set(d);
            }
            if d % 5 != 0 || d == 1024 || d == 2054 {
                dls.set(d);
            }
        }
        let eff = EffectiveLiveDocs::from_parts(max_doc, Some(live.as_view()), Some(dls.as_view()));

        for base_doc in [0u32, 1, 37, 63, 64, 65, 1024, 1025, 2000, 2054, 2055, 5000] {
            // Pre-fill with all ones to confirm every word is overwritten.
            let mut out = [u64::MAX; SELECTION_MASK_WORDS];
            let active = eff.fill_selection_mask_1024(base_doc, &mut out);

            let mut expected = [0u64; SELECTION_MASK_WORDS];
            let mut expected_active = 0u32;
            for offset in 0..SELECTION_MASK_DOCS {
                let doc = base_doc.saturating_add(offset);
                if doc < max_doc && eff.is_live(doc) {
                    expected[(offset >> 6) as usize] |= 1u64 << (offset & 63);
                    expected_active += 1;
                }
            }
            assert_eq!(out, expected, "mask mismatch at base_doc={base_doc}");
            assert_eq!(
                active, expected_active,
                "count mismatch at base_doc={base_doc}"
            );
        }

        // Verify no overflow near u32::MAX with AllLive.
        let huge = EffectiveLiveDocs::AllLive { max_doc: u32::MAX };
        let mut out = [0u64; SELECTION_MASK_WORDS];
        let active = huge.fill_selection_mask_1024(u32::MAX - 10, &mut out);
        assert_eq!(active, 10);
        assert_eq!(out[0], (1u64 << 10) - 1);
        assert!(out[1..].iter().all(|&w| w == 0));

        // Unaligned base_doc crossing the final word boundary of u32::MAX.
        let mut out_aligned = [u64::MAX; SELECTION_MASK_WORDS];
        let active_aligned = huge.fill_selection_mask_1024(u32::MAX - 127, &mut out_aligned);
        assert_eq!(active_aligned, 127);
        assert_eq!(out_aligned[0], u64::MAX);
        assert_eq!(out_aligned[1], (1u64 << 63) - 1);
        assert!(out_aligned[2..].iter().all(|&w| w == 0));

        let mut out_past = [u64::MAX; SELECTION_MASK_WORDS];
        assert_eq!(huge.fill_selection_mask_1024(u32::MAX, &mut out_past), 0);
        assert!(out_past.iter().all(|&w| w == 0));
    }
}
