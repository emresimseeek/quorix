//! Shareable per-segment match sources for aggregations.
//!
//! A [`MatchSource`] describes which documents each segment contributes (all documents, a
//! bitset, or sorted document ids) without materialising per-window masks on the caller thread.
//! Worker threads open a [`MatchCursor`] per segment and fill only the 1024-doc windows they
//! visit; windows holding no match cost a constant-time check.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::borrow::Cow;
use std::sync::Arc;

use quorix_common::{BitsetView, FixedBitset, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};

use crate::parallel::MonotonicDocCursor;

#[derive(Clone)]
enum Repr {
    All,
    Bitset(Arc<FixedBitset>),
    SortedIds(Arc<[u32]>),
    /// Pre-filled windows (already tail-masked), produced from a caller `FnMut` closure.
    Windows(Arc<[SelectionMask]>),
}

/// Matching documents of one segment.
#[derive(Clone)]
pub struct SegmentMatches(Repr);

impl SegmentMatches {
    /// Every document of the segment matches.
    #[must_use]
    pub fn all() -> Self {
        Self(Repr::All)
    }

    /// No document matches.
    #[must_use]
    pub fn none() -> Self {
        Self(Repr::SortedIds(Arc::from(Vec::new())))
    }

    /// Matches are the set bits of `bits`.
    #[must_use]
    pub fn bitset(bits: Arc<FixedBitset>) -> Self {
        Self(Repr::Bitset(bits))
    }

    /// Matches are `ids`, which must be strictly ascending.
    #[must_use]
    pub fn sorted_ids(ids: Arc<[u32]>) -> Self {
        debug_assert!(ids.windows(2).all(|w| w[0] < w[1]));
        Self(Repr::SortedIds(ids))
    }

    /// Wraps already filled windows (window `i` covers `[i * 1024, (i + 1) * 1024)`).
    #[must_use]
    pub(crate) fn windows(windows: Vec<SelectionMask>) -> Self {
        Self(Repr::Windows(windows.into()))
    }

    /// The matches as a bitset of `max_doc` bits.
    #[must_use]
    pub fn to_bitset(&self, max_doc: u32) -> Arc<FixedBitset> {
        match &self.0 {
            Repr::Bitset(bits) if bits.len_bits() == max_doc => Arc::clone(bits),
            Repr::All => Arc::new(FixedBitset::new_all_set(max_doc)),
            _ => {
                let mut bits = FixedBitset::new_empty(max_doc);
                for &doc in self.doc_ids(max_doc).iter().filter(|&&doc| doc < max_doc) {
                    bits.set(doc);
                }
                Arc::new(bits)
            }
        }
    }

    /// Opens a cursor for reading windows in (mostly) ascending order.
    #[must_use]
    pub fn cursor(&self) -> MatchCursor<'_> {
        MatchCursor(match &self.0 {
            Repr::All => CursorRepr::All,
            Repr::Bitset(bits) => CursorRepr::Bitset(bits),
            Repr::SortedIds(ids) => CursorRepr::Ids(MonotonicDocCursor::new(ids)),
            Repr::Windows(windows) => CursorRepr::Windows(windows),
        })
    }

    /// Number of matching documents in a segment of `max_doc` documents.
    #[must_use]
    pub fn count(&self, max_doc: u32) -> u64 {
        match &self.0 {
            Repr::All => u64::from(max_doc),
            Repr::Bitset(bits) => u64::from(bits.count_ones()),
            Repr::SortedIds(ids) => ids.len() as u64,
            Repr::Windows(windows) => windows.iter().map(|w| u64::from(w.count_ones())).sum(),
        }
    }

    /// Matching document ids in ascending order for a segment of `max_doc` documents.
    #[must_use]
    pub fn doc_ids(&self, max_doc: u32) -> Cow<'_, [u32]> {
        match &self.0 {
            Repr::SortedIds(ids) => Cow::Borrowed(ids),
            Repr::All => Cow::Owned((0..max_doc).collect()),
            Repr::Bitset(bits) => {
                let mut out = Vec::with_capacity(bits.count_ones() as usize);
                for (word_idx, &word) in bits.as_words().iter().enumerate() {
                    let mut w = word;
                    let base = (word_idx as u32) << 6;
                    while w != 0 {
                        out.push(base + w.trailing_zeros());
                        w &= w - 1;
                    }
                }
                Cow::Owned(out)
            }
            Repr::Windows(windows) => {
                let mut out = Vec::new();
                for (win_idx, window) in windows.iter().enumerate() {
                    let base = (win_idx * MICRO_BATCH_DOCS) as u32;
                    for (word_idx, &word) in window.as_words().iter().enumerate() {
                        let mut w = word;
                        while w != 0 {
                            out.push(base + ((word_idx as u32) << 6) + w.trailing_zeros());
                            w &= w - 1;
                        }
                    }
                }
                Cow::Owned(out)
            }
        }
    }
}

enum CursorRepr<'a> {
    All,
    Bitset(&'a FixedBitset),
    Ids(MonotonicDocCursor<'a>),
    Windows(&'a [SelectionMask]),
}

/// Reads one segment's matches window by window; cheap to create, one per worker.
pub struct MatchCursor<'a>(CursorRepr<'a>);

impl MatchCursor<'_> {
    /// Overwrites `mask` with the matches inside `[base_doc, base_doc + 1024)` and returns whether
    /// any bit is set. Bits at or past `max_doc` are cleared.
    #[inline]
    pub fn fill(&mut self, base_doc: u32, max_doc: u32, mask: &mut SelectionMask) -> bool {
        mask.clear_all();
        let any = match &mut self.0 {
            CursorRepr::All => {
                mask.set_all();
                true
            }
            CursorRepr::Bitset(bits) => {
                let start = (base_doc >> 6) as usize;
                let mut acc = 0_u64;
                for (i, dst) in mask.as_words_mut().iter_mut().enumerate() {
                    let word = bits.word(start + i);
                    *dst = word;
                    acc |= word;
                }
                acc != 0
            }
            CursorRepr::Ids(cursor) => cursor.fill_window(base_doc, mask),
            CursorRepr::Windows(windows) => {
                if let Some(pre) = windows.get((base_doc as usize) / MICRO_BATCH_DOCS) {
                    *mask = *pre;
                    !pre.is_empty()
                } else {
                    false
                }
            }
        };
        if !any {
            return false;
        }
        let remaining = max_doc.saturating_sub(base_doc) as usize;
        if remaining < MICRO_BATCH_DOCS {
            mask.mask_tail(remaining);
            return !mask.is_empty();
        }
        true
    }
}

/// Per-segment match description shared (read-only) by every aggregation worker.
#[derive(Clone)]
pub struct MatchSource {
    segments: Vec<SegmentMatches>,
}

impl MatchSource {
    /// Creates a source from one [`SegmentMatches`] per segment, in segment order.
    #[must_use]
    pub fn new(segments: Vec<SegmentMatches>) -> Self {
        Self { segments }
    }

    /// Every document of `segment_count` segments matches.
    #[must_use]
    pub fn all(segment_count: usize) -> Self {
        Self {
            segments: vec![SegmentMatches::all(); segment_count],
        }
    }

    /// Matches of segment `seg_idx`; `None` when the source holds no entry (no matches).
    #[must_use]
    pub fn segment(&self, seg_idx: usize) -> Option<&SegmentMatches> {
        self.segments.get(seg_idx)
    }

    /// Materialises the windows a sequential scan would request from `fill_mask`, in the same
    /// order. Only used for callers that supply an `FnMut` closure.
    pub(crate) fn from_fill_mask<F>(
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
        fill_mask: &mut F,
    ) -> Self
    where
        F: FnMut(usize, u32, &mut SelectionMask) + ?Sized,
    {
        let masks = crate::parallel::collect_window_masks(segments, sec, fill_mask);
        Self {
            segments: masks.into_iter().map(SegmentMatches::windows).collect(),
        }
    }

    /// Returns an `FnMut` filler over this source for code paths that still take a closure.
    pub fn fill_fn(&self) -> impl FnMut(usize, u32, &mut SelectionMask) + '_ {
        let mut cursors: Vec<MatchCursor<'_>> =
            self.segments.iter().map(SegmentMatches::cursor).collect();
        move |seg_idx, base_doc, mask| {
            mask.clear_all();
            if let Some(cursor) = cursors.get_mut(seg_idx) {
                // Tail trimming is the caller's job in the closure protocol.
                cursor.fill(base_doc, u32::MAX, mask);
            }
        }
    }
}

/// Matches of `source` for `seg_idx`, or the empty match set when the source has no entry.
pub(crate) fn matches_or_none(source: &MatchSource, seg_idx: usize) -> Cow<'_, SegmentMatches> {
    match source.segment(seg_idx) {
        Some(m) => Cow::Borrowed(m),
        None => Cow::Owned(SegmentMatches::none()),
    }
}
