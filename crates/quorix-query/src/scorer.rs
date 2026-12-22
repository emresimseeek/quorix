//! Execution traits for 1024-doc micro-batch scoring and Block-Max WAND.
//!
//! Two strictly separated traits correspond to Quorix's two execution paths:
//! - [`BulkAccumScorer`]: many-term disjunctions (`terms > 12`), filters, and aggregations,
//!   accumulating scores in place (`+=`) into a caller-owned 1024-doc buffer without mutating
//!   shared top-K state.
//! - [`BlockMaxIterator`]: selective top-K disjunctions (`terms <= 12`) driving pivot-based
//!   Block-Max WAND over L0/L1 skip lists.

pub use quorix_index::NO_MORE_DOCS;

use crate::batch::{MICRO_BATCH_DOCS, SelectionMask};

/// Windowed bulk-accumulation scorer operating on 1024-doc L1d micro-batches.
///
/// Object-safe (`dyn`-compatible) with blanket implementations for `&mut T` and `Box<T>`.
pub trait BulkAccumScorer {
    /// Evaluates matching documents inside `[base_doc, base_doc + 1024)` masked by `live_mask`.
    ///
    /// Implementations MUST:
    /// - Write matching relative document bits into `out_mask`.
    /// - Accumulate scores in place (`out_scores[rel] += score`) without zeroing unrelated lanes.
    /// - Treat `min_score` as read-only (only the root collector tightens `TopKThreshold`).
    /// - Return the number of matching documents accumulated in this window.
    fn accum_window(
        &mut self,
        base_doc: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
        min_score: f32,
    ) -> u32;

    /// Advances to the first 1024-doc aligned window base `>= align_window_base(target_base_doc)`
    /// that may contain matching documents, or returns `None` when exhausted.
    fn advance_window(&mut self, target_base_doc: u32) -> Option<u32>;
}

impl<T: BulkAccumScorer + ?Sized> BulkAccumScorer for &mut T {
    #[inline]
    fn accum_window(
        &mut self,
        base_doc: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
        min_score: f32,
    ) -> u32 {
        (**self).accum_window(base_doc, live_mask, out_mask, out_scores, min_score)
    }

    #[inline]
    fn advance_window(&mut self, target_base_doc: u32) -> Option<u32> {
        (**self).advance_window(target_base_doc)
    }
}

impl<T: BulkAccumScorer + ?Sized> BulkAccumScorer for Box<T> {
    #[inline]
    fn accum_window(
        &mut self,
        base_doc: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
        min_score: f32,
    ) -> u32 {
        (**self).accum_window(base_doc, live_mask, out_mask, out_scores, min_score)
    }

    #[inline]
    fn advance_window(&mut self, target_base_doc: u32) -> Option<u32> {
        (**self).advance_window(target_base_doc)
    }
}

/// Block-Max WAND posting iterator supporting shallow skip-list probing.
///
/// Object-safe (`dyn`-compatible) with blanket implementations for `&mut T` and `Box<T>`.
pub trait BlockMaxIterator {
    /// Returns the current segment-local document ID, or [`NO_MORE_DOCS`] when exhausted.
    fn doc(&self) -> u32;

    /// Advances to the first matching document `>= target`, returning the new [`Self::doc`] or
    /// [`NO_MORE_DOCS`] if exhausted.
    fn advance(&mut self, target: u32) -> u32;

    /// Advances shallow skip-list metadata to cover `target` without decoding posting blocks,
    /// returning the inclusive upper boundary (`up_to`) of the current impact block or
    /// [`NO_MORE_DOCS`] if exhausted.
    fn advance_shallow(&mut self, target: u32) -> u32;

    /// Returns a sound upper-bound score for all matching documents in `[self.doc(), up_to]`.
    fn max_score(&self, up_to: u32) -> f32;

    /// Returns the exact score of the current document (`self.doc()`).
    fn score(&self) -> f32;
}

impl<T: BlockMaxIterator + ?Sized> BlockMaxIterator for &mut T {
    #[inline]
    fn doc(&self) -> u32 {
        (**self).doc()
    }

    #[inline]
    fn advance(&mut self, target: u32) -> u32 {
        (**self).advance(target)
    }

    #[inline]
    fn advance_shallow(&mut self, target: u32) -> u32 {
        (**self).advance_shallow(target)
    }

    #[inline]
    fn max_score(&self, up_to: u32) -> f32 {
        (**self).max_score(up_to)
    }

    #[inline]
    fn score(&self) -> f32 {
        (**self).score()
    }
}

impl<T: BlockMaxIterator + ?Sized> BlockMaxIterator for Box<T> {
    #[inline]
    fn doc(&self) -> u32 {
        (**self).doc()
    }

    #[inline]
    fn advance(&mut self, target: u32) -> u32 {
        (**self).advance(target)
    }

    #[inline]
    fn advance_shallow(&mut self, target: u32) -> u32 {
        (**self).advance_shallow(target)
    }

    #[inline]
    fn max_score(&self, up_to: u32) -> f32 {
        (**self).max_score(up_to)
    }

    #[inline]
    fn score(&self) -> f32 {
        (**self).score()
    }
}

/// Floors `doc_id` down to the start of its 1024-doc micro-batch window (`doc_id & !1023`).
#[must_use]
#[inline]
pub const fn align_window_base(doc_id: u32) -> u32 {
    doc_id & !((MICRO_BATCH_DOCS as u32) - 1)
}

/// Returns the exclusive end of the 1024-doc window starting at `base_doc`, clamped to `max_doc`
/// without overflowing `u32`.
#[must_use]
#[inline]
pub const fn window_end(base_doc: u32, max_doc: u32) -> u32 {
    let end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    if end < max_doc { end } else { max_doc }
}

/// Returns the number of valid documents (`0..=1024`) inside `[base_doc, max_doc)`.
#[must_use]
#[inline]
pub const fn valid_docs_in_window(base_doc: u32, max_doc: u32) -> usize {
    let rem = max_doc.saturating_sub(base_doc);
    if rem < MICRO_BATCH_DOCS as u32 {
        rem as usize
    } else {
        MICRO_BATCH_DOCS
    }
}

/// Builds a [`SelectionMask`] with bits `0..valid_docs.min(1024)` set (safe against shift-by-64).
#[must_use]
#[inline]
pub const fn valid_tail_mask(valid_docs: usize) -> SelectionMask {
    if valid_docs >= MICRO_BATCH_DOCS {
        return SelectionMask::new_all();
    }
    let mut words = [0_u64; crate::batch::MICRO_BATCH_WORDS];
    let full_words = valid_docs / 64;
    let mut idx = 0;
    while idx < full_words {
        words[idx] = u64::MAX;
        idx += 1;
    }
    let rem = valid_docs % 64;
    if rem != 0 {
        words[full_words] = (1_u64 << rem) - 1;
    }
    SelectionMask::from_words(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_more_docs_matches_quorix_index() {
        assert_eq!(NO_MORE_DOCS, quorix_index::NO_MORE_DOCS);
        assert_eq!(NO_MORE_DOCS, u32::MAX);
    }

    #[test]
    fn window_alignment_helpers_handle_boundaries_and_overflow() {
        assert_eq!(align_window_base(0), 0);
        assert_eq!(align_window_base(1), 0);
        assert_eq!(align_window_base(1023), 0);
        assert_eq!(align_window_base(1024), 1024);
        assert_eq!(align_window_base(2500), 2048);
        assert_eq!(align_window_base(u32::MAX), !1023_u32);

        assert_eq!(window_end(0, 0), 0);
        assert_eq!(window_end(0, 500), 500);
        assert_eq!(window_end(0, 1024), 1024);
        assert_eq!(window_end(0, 2500), 1024);
        assert_eq!(window_end(1024, 1500), 1500);
        assert_eq!(window_end(2048, 1500), 1500);
        assert_eq!(window_end(u32::MAX - 10, u32::MAX), u32::MAX);

        assert_eq!(valid_docs_in_window(0, 0), 0);
        assert_eq!(valid_docs_in_window(0, 1), 1);
        assert_eq!(valid_docs_in_window(0, 1023), 1023);
        assert_eq!(valid_docs_in_window(0, 1024), 1024);
        assert_eq!(valid_docs_in_window(0, 5000), 1024);
        assert_eq!(valid_docs_in_window(1024, 1024), 0);
        assert_eq!(valid_docs_in_window(2048, 1024), 0);
        assert_eq!(valid_docs_in_window(u32::MAX - 10, u32::MAX), 10);
    }

    #[test]
    fn valid_tail_mask_matches_mask_tail_for_all_lengths() {
        for valid in 0..=1030 {
            let mut from_all = SelectionMask::new_all();
            from_all.mask_tail(valid);
            let direct = valid_tail_mask(valid);
            assert_eq!(direct, from_all, "mismatch for valid_docs={valid}");
            assert_eq!(direct.count_ones(), valid.min(MICRO_BATCH_DOCS) as u32);
        }
        assert_eq!(valid_tail_mask(usize::MAX), SelectionMask::new_all());
    }
}
