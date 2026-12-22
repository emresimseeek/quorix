//! Top-K collection, `track_total_hits` semantics and the `TopKThreshold` pruning contract
//!.
//!
//! # Deterministic order & tie soundness
//!
//! Top-K order is `(score DESC, segment_index ASC, doc_id ASC)`. Every pruned executor
//! (Block-Max WAND, `MaxScoreBulkScorer`) feeds the collector strictly in ascending
//! `(segment_index, doc_id)` order, so any later document that *ties* the current heap minimum
//! has a strictly larger `(segment_index, doc_id)` and can never displace it. A document is
//! therefore competitive only when its score is **strictly greater** than
//! [`TopKThreshold::min_competitive_score`], and an upper bound `ub` proves a candidate
//! non-competitive when `ub <= min_competitive_score`.
//!
//! Executors that visit windows out of doc order (best-first seeding after
//! [`TopKCollector::assume_total_exceeds_cap`]) cannot rely on that: they use
//! [`TopKCollector::window_min_competitive_score`], which compares the full
//! `(score, segment_index, doc_id)` key against the heap bottom and is valid for any order.
//!
//! # Sum soundness
//!
//! Exact scores are sums of per-clause `f32` scores (optionally times a `bool` boost): two scores
//! add in `f32`, three or more are summed in `f64` and narrowed once, as Lucene does. Per-clause
//! bounds come from [`crate::Bm25Scorer::max_score_upper_bound`], which is exact. The pruned
//! executors sum bounds in the same order and the same way, so their bounds are exact too; the
//! `f64` bound sums of the remaining shapes are inflated by [`SUM_BOUND_SLACK`] (`1 + 2^-20`, far
//! above the `n * 2^-24` rounding error of an `f32` sum with `n <= 2^4` terms; larger sums use
//! [`sum_bound_slack`]) before being compared, so floating-point non-associativity can never
//! falsely prune a winning document.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};

use crate::batch::{MICRO_BATCH_DOCS, SelectionMask};

/// Conservative multiplicative slack applied to `f64` clause-bound sums (see module docs).
pub const SUM_BOUND_SLACK: f64 = 1.0 + 1.0 / 1_048_576.0;

/// Number of summed terms up to which [`SUM_BOUND_SLACK`] alone covers `f32` accumulation error.
const SUM_BOUND_BASE_TERMS: usize = 16;

/// Multiplicative slack covering the `f32` accumulation error of a sum of `terms` non-negative
/// terms (plus the tie-breaker / boost multiplications).
///
/// Every `f32` operation contributes at most `2^-24` relative error, so a sum of `terms` terms
/// is off by at most `(terms + 2) * 2^-24` relative; the slack is `4 * 2^-24` above that and never
/// below [`SUM_BOUND_SLACK`], so it grows linearly once `terms` exceeds the 16 terms
/// [`SUM_BOUND_SLACK`] was sized for.
#[must_use]
#[inline]
pub fn sum_bound_slack(terms: usize) -> f64 {
    if terms <= SUM_BOUND_BASE_TERMS {
        return SUM_BOUND_SLACK;
    }
    1.0 + (terms as f64 + 6.0) / 16_777_216.0
}

/// Like [`competitive_upper_bound`], with slack scaled to the number of summed terms.
#[must_use]
#[inline]
pub fn competitive_upper_bound_for_terms(clause_bound_sum: f64, boost: f32, terms: usize) -> f64 {
    let scaled = if (boost - 1.0).abs() > f32::EPSILON {
        clause_bound_sum * f64::from(boost.max(0.0))
    } else {
        clause_bound_sum
    };
    scaled * sum_bound_slack(terms)
}

/// Returns the sound upper bound on an `f32` score given the `f64` sum of clause upper bounds
/// and the optional outer `bool` boost.
#[must_use]
#[inline]
pub fn competitive_upper_bound(clause_bound_sum: f64, boost: f32) -> f64 {
    competitive_upper_bound_for_terms(clause_bound_sum, boost, SUM_BOUND_BASE_TERMS)
}

/// Scales a canonical-order `f32` clause-bound sum by `boost` without multiplicative slack.
///
/// Matches the `f32` boost application performed by `MaxScoreBulkScorer` and `BmwDisjunctionScorer`
/// (`if |boost - 1.0| > f32::EPSILON { sum *= boost }`). Returns `f32::INFINITY` for negative or
/// non-finite inputs so callers fail safe without pruning.
#[must_use]
#[inline]
pub(crate) fn scale_upper_bound_f32(sum: f32, boost: f32) -> f32 {
    if !sum.is_finite() || sum < 0.0 || !boost.is_finite() || boost < 0.0 {
        return f32::INFINITY;
    }
    if (boost - 1.0).abs() > f32::EPSILON {
        sum * boost
    } else {
        sum
    }
}

/// Largest `f32` strictly below a positive finite `score`, or `0.0` when no positive score
/// lies below it (non-positive, non-finite or the smallest subnormal input).
///
/// A window bound `ub <= prev_score(bottom)` is equivalent to `ub < bottom`, the condition
/// under which a candidate can be dropped whatever its position relative to the heap bottom.
#[must_use]
#[inline]
pub(crate) fn prev_score(score: f32) -> f32 {
    if !score.is_finite() || score <= 0.0 {
        return 0.0;
    }
    f32::from_bits(score.to_bits() - 1)
}

/// `track_total_hits` request parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackTotalHits {
    /// `track_total_hits: <n>` — count exactly up to `n` hits, then allow score-based skipping.
    Count(u64),
    /// `track_total_hits: true` — exact total, score-based skipping is disabled.
    Accurate,
}

impl TrackTotalHits {
    /// OpenSearch default (`track_total_hits = 10000`).
    pub const DEFAULT: Self = Self::Count(10_000);
}

impl Default for TrackTotalHits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Relation of [`TotalHits::value`] to the real number of matching documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TotalHitsRelation {
    /// `"eq"`: `value` is the exact hit count.
    Eq,
    /// `"gte"`: `value` is a lower bound.
    Gte,
}

/// `hits.total` response object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TotalHits {
    /// Hit count (exact for `Eq`, a lower bound capped at the tracking threshold for `Gte`).
    pub value: u64,
    /// Relation of `value` to the true total.
    pub relation: TotalHitsRelation,
}

/// Shared pruning state: only the root [`TopKCollector`] mutates it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopKThreshold {
    min_competitive_score: f32,
    hits_seen: u64,
    track_total_hits: TrackTotalHits,
    pruning_active: bool,
    total_proven: bool,
    k: usize,
}

impl TopKThreshold {
    /// Creates an inactive threshold for a collector of capacity `k` (`from + size`).
    #[must_use]
    pub const fn new(k: usize, track_total_hits: TrackTotalHits) -> Self {
        Self {
            min_competitive_score: 0.0,
            hits_seen: 0,
            track_total_hits,
            pruning_active: false,
            total_proven: false,
            k,
        }
    }

    /// Whether the caller proved that more than `cap` documents match (see
    /// [`TopKCollector::assume_total_exceeds_cap`]).
    #[must_use]
    pub const fn total_proven(&self) -> bool {
        self.total_proven
    }

    /// Current minimum competitive score (`0.0` until pruning activates).
    #[must_use]
    pub const fn min_competitive_score(&self) -> f32 {
        self.min_competitive_score
    }

    /// Number of hits collected so far.
    #[must_use]
    pub const fn hits_seen(&self) -> u64 {
        self.hits_seen
    }

    /// `track_total_hits` mode.
    #[must_use]
    pub const fn track_total_hits(&self) -> TrackTotalHits {
        self.track_total_hits
    }

    /// Whether score-based skipping is currently permitted.
    #[must_use]
    pub const fn pruning_active(&self) -> bool {
        self.pruning_active
    }

    /// Collector capacity (`from + size`).
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Returns `true` when a candidate whose score is bounded above by `upper_bound` (already
    /// slack-adjusted through [`competitive_upper_bound`]) provably cannot enter the Top-K.
    #[must_use]
    #[inline]
    pub fn cannot_beat(&self, upper_bound: f64) -> bool {
        self.pruning_active && upper_bound <= f64::from(self.min_competitive_score)
    }

    #[inline]
    pub(crate) fn record_hit(&mut self) {
        self.hits_seen = self.hits_seen.saturating_add(1);
    }

    /// Activates/tightens the threshold from the current heap state.
    #[inline]
    pub(crate) fn refresh(&mut self, heap_len: usize, heap_min: Option<f32>) {
        let count = match self.track_total_hits {
            TrackTotalHits::Accurate => return,
            TrackTotalHits::Count(c) => c,
        };
        if self.k == 0 || heap_len < self.k || (!self.total_proven && self.hits_seen <= count) {
            return;
        }
        if let Some(min) = heap_min
            && (!self.pruning_active || min > self.min_competitive_score)
        {
            self.pruning_active = true;
            self.min_competitive_score = min;
        }
    }
}

/// Bit `i` is set when `scores[i] < bound` (false for NaN lanes), computed without branches so
/// the compiler can vectorize the comparison.
#[inline]
fn scores_below(scores: &[f32; 64], bound: f32) -> u64 {
    let mut bits = 0_u64;
    for (i, &score) in scores.iter().enumerate() {
        bits |= u64::from(score < bound) << i;
    }
    bits
}

/// Single Top-K entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopKHit {
    /// Segment ordinal in ascending shard order.
    pub segment_index: usize,
    /// Segment-local doc ID.
    pub doc_id: u32,
    /// Relevance score.
    pub score: f32,
}

/// Heap entry ordered so that the *worst* hit is the greatest (max-heap root).
#[derive(Debug, Clone, Copy)]
struct HeapEntry(TopKHit);

impl HeapEntry {
    #[inline]
    fn rank(&self, other: &Self) -> Ordering {
        // Greater == worse: lower score, then larger segment, then larger doc id.
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.segment_index.cmp(&other.0.segment_index))
            .then_with(|| self.0.doc_id.cmp(&other.0.doc_id))
    }
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.rank(other) == Ordering::Equal
    }
}
impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank(other)
    }
}

/// Final collector output.
#[derive(Debug, Clone, PartialEq)]
pub struct TopKResult {
    /// Hits sorted by `(score DESC, segment_index ASC, doc_id ASC)` (length `<= k`).
    pub hits: Vec<TopKHit>,
    /// `hits.total` with OpenSearch `track_total_hits` semantics.
    pub total_hits: TotalHits,
    /// Best score (`None` when no hit was retained, e.g. `k == 0`).
    pub max_score: Option<f32>,
}

/// Bounded min-heap Top-K collector shared across all segments of a shard.
#[derive(Debug)]
pub struct TopKCollector {
    heap: BinaryHeap<HeapEntry>,
    threshold: TopKThreshold,
    relation_gte: bool,
}

impl TopKCollector {
    /// Creates a collector retaining the best `k` hits (`k == 0` only tracks total hits).
    #[must_use]
    pub fn new(k: usize, track_total_hits: TrackTotalHits) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(k.min(4096).saturating_add(1)),
            threshold: TopKThreshold::new(k, track_total_hits),
            relation_gte: false,
        }
    }

    /// Declares that more than `cap` live documents match, for `TrackTotalHits::Count(cap)`.
    ///
    /// The caller must have proven the claim before any document is scored (for example from
    /// term document frequencies minus deletions). Pruning then starts as soon as the heap is
    /// full instead of after `cap` hits, and [`Self::finish`] reports `(cap, Gte)` even when few
    /// documents were collected. Has no effect for `TrackTotalHits::Accurate`.
    pub fn assume_total_exceeds_cap(&mut self) {
        if matches!(self.threshold.track_total_hits, TrackTotalHits::Count(_)) {
            self.threshold.total_proven = true;
        }
    }

    /// Records every document selected in `mask` (scores indexed by window-relative doc id) of
    /// the window starting at `base_doc`.
    ///
    /// Equivalent to calling [`Self::collect_hit`] for each active bit in ascending order: the
    /// heap content, the hit count and the threshold after the call are identical. The heap
    /// bottom is compared against each score before an entry is built, and the threshold is
    /// refreshed once.
    #[inline]
    pub fn collect_window(
        &mut self,
        segment_index: usize,
        base_doc: u32,
        mask: &SelectionMask,
        scores: &[f32; MICRO_BATCH_DOCS],
    ) {
        let matched = mask.count_ones();
        if matched == 0 {
            return;
        }
        self.threshold.hits_seen = self.threshold.hits_seen.saturating_add(u64::from(matched));
        let k = self.threshold.k;
        if k > 0 {
            let heap = &mut self.heap;
            let words = mask.as_words();
            for (word_idx, &word) in words.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let lane0 = word_idx << 6;
                let lane_scores: &[f32; 64] = scores[lane0..lane0 + 64]
                    .try_into()
                    .expect("a 64-lane slice of a 1024-lane window");
                // A strictly smaller score than the heap bottom loses to every heap entry; the
                // bottom only rises, so the bound taken here stays valid for the whole word.
                let mut survivors = word;
                if heap.len() >= k
                    && let Some(worst) = heap.peek()
                {
                    survivors &= !scores_below(lane_scores, worst.0.score);
                }
                while survivors != 0 {
                    let lane = lane0 + survivors.trailing_zeros() as usize;
                    survivors &= survivors - 1;
                    let entry = HeapEntry(TopKHit {
                        segment_index,
                        doc_id: base_doc + lane as u32,
                        score: scores[lane],
                    });
                    if heap.len() < k {
                        heap.push(entry);
                    } else if let Some(mut worst) = heap.peek_mut()
                        && entry.rank(&worst) == Ordering::Less
                    {
                        *worst = entry;
                    }
                }
            }
        }
        let min = self.heap.peek().map(|e| e.0.score);
        self.threshold.refresh(self.heap.len(), min);
    }

    /// Minimum score a candidate must exceed to matter in a window whose first candidate is
    /// `(segment_index, first_doc)`, or `0.0` while pruning is inactive.
    ///
    /// A candidate with score `s` and key `(segment, doc)` cannot enter the final top-k when
    /// `s < bottom` or `s == bottom` and its key sorts after the heap bottom's key. When the
    /// window's first key sorts after the bottom's, every candidate of the window ties lose, so
    /// the bottom score itself is returned; otherwise the largest score below it, which makes
    /// `ub <= result` equivalent to `ub < bottom`. The result is valid whatever order windows
    /// are visited in.
    #[must_use]
    pub fn window_min_competitive_score(&self, segment_index: usize, first_doc: u32) -> f32 {
        if !self.threshold.pruning_active {
            return 0.0;
        }
        self.window_scoring_floor(segment_index, first_doc)
    }

    /// Like [`Self::window_min_competitive_score`] but available as soon as the heap is full,
    /// whether or not the total hit count is settled.
    ///
    /// Documents at or below the floor cannot enter the top-k, so they need no score; they may
    /// still have to be counted, see [`Self::must_count_matches`].
    #[must_use]
    pub fn window_scoring_floor(&self, segment_index: usize, first_doc: u32) -> f32 {
        if self.threshold.k == 0 || self.heap.len() < self.threshold.k {
            return 0.0;
        }
        let Some(root) = self.heap.peek() else {
            return 0.0;
        };
        let bottom = root.0;
        if (segment_index, first_doc) > (bottom.segment_index, bottom.doc_id) {
            bottom.score
        } else {
            prev_score(bottom.score)
        }
    }

    /// Whether every matching document must still be counted: the total is exact
    /// (`TrackTotalHits::Accurate`) or has not yet exceeded the cap and was not proven to.
    #[must_use]
    pub fn must_count_matches(&self) -> bool {
        match self.threshold.track_total_hits {
            TrackTotalHits::Accurate => true,
            TrackTotalHits::Count(cap) => {
                !self.threshold.total_proven && self.threshold.hits_seen <= cap
            }
        }
    }

    /// Counts `count` matching documents that were not offered to the heap because their score
    /// cannot enter the top-k.
    pub fn add_uncollected_hits(&mut self, count: u64) {
        if count == 0 {
            return;
        }
        self.threshold.hits_seen = self.threshold.hits_seen.saturating_add(count);
        let min = self.heap.peek().map(|e| e.0.score);
        self.threshold.refresh(self.heap.len(), min);
    }

    /// Records a matching document.
    #[inline]
    pub fn collect_hit(&mut self, segment_index: usize, doc_id: u32, score: f32) {
        self.threshold.record_hit();
        let k = self.threshold.k;
        if k > 0 {
            let entry = HeapEntry(TopKHit {
                segment_index,
                doc_id,
                score,
            });
            if self.heap.len() < k {
                self.heap.push(entry);
            } else if let Some(mut worst) = self.heap.peek_mut()
                && entry.rank(&worst) == Ordering::Less
            {
                *worst = entry;
            }
        }
        let min = self.heap.peek().map(|e| e.0.score);
        self.threshold.refresh(self.heap.len(), min);
    }

    /// Notes that matching documents may have been skipped by score-based pruning.
    pub fn note_skipped_hits(&mut self) {
        self.relation_gte = true;
    }

    /// Alias of [`Self::note_skipped_hits`].
    pub fn mark_relation_gte(&mut self) {
        self.relation_gte = true;
    }

    /// Current minimum competitive score (`0.0` until pruning is active).
    #[must_use]
    pub fn min_competitive_score(&self) -> f32 {
        if self.threshold.pruning_active {
            self.threshold.min_competitive_score
        } else {
            0.0
        }
    }

    /// Current minimum score inside the top-k heap when full (`0.0` otherwise).
    #[must_use]
    pub fn heap_min_score(&self) -> f32 {
        if self.threshold.k > 0 && self.heap.len() >= self.threshold.k {
            self.heap.peek().map_or(0.0, |e| e.0.score)
        } else {
            0.0
        }
    }

    /// Current worst entry `(score, doc_id)` inside the top-k heap when full (`None` otherwise).
    ///
    /// Uses the same tie-break ordering as [`TopKResult::hits`]: `(score DESC, segment_index ASC,
    /// doc_id ASC)`. Single-segment callers share `segment_index == 0`, so `doc_id` alone is the
    /// tie-break key.
    #[must_use]
    pub fn heap_bottom(&self) -> Option<(f32, u32)> {
        if self.threshold.k > 0 && self.heap.len() >= self.threshold.k {
            self.heap.peek().map(|e| (e.0.score, e.0.doc_id))
        } else {
            None
        }
    }

    /// Current worst entry of the top-k heap as `(score, segment_index, doc_id)` when full.
    ///
    /// Same ordering as [`Self::heap_bottom`] but keeps the segment so multi-segment callers can
    /// derive a collector-order key for the entry.
    #[must_use]
    pub fn heap_bottom_hit(&self) -> Option<(f32, usize, u32)> {
        if self.threshold.k > 0 && self.heap.len() >= self.threshold.k {
            self.heap
                .peek()
                .map(|e| (e.0.score, e.0.segment_index, e.0.doc_id))
        } else {
            None
        }
    }

    /// Shared threshold view.
    #[must_use]
    pub const fn threshold(&self) -> &TopKThreshold {
        &self.threshold
    }

    /// Mutable threshold access (root collector only).
    pub fn threshold_mut(&mut self) -> &mut TopKThreshold {
        &mut self.threshold
    }

    /// Finishes collection.
    #[must_use]
    pub fn finish(self) -> TopKResult {
        let seen = self.threshold.hits_seen;
        let total_hits = match self.threshold.track_total_hits {
            TrackTotalHits::Accurate => TotalHits {
                value: seen,
                relation: TotalHitsRelation::Eq,
            },
            TrackTotalHits::Count(c) => {
                if seen > c || self.threshold.total_proven {
                    TotalHits {
                        value: c,
                        relation: TotalHitsRelation::Gte,
                    }
                } else if self.relation_gte {
                    TotalHits {
                        value: seen,
                        relation: TotalHitsRelation::Gte,
                    }
                } else {
                    TotalHits {
                        value: seen,
                        relation: TotalHitsRelation::Eq,
                    }
                }
            }
        };
        let hits: Vec<TopKHit> = self
            .heap
            .into_sorted_vec()
            .into_iter()
            .map(|e| e.0)
            .collect();
        let max_score = hits.first().map(|h| h.score);
        TopKResult {
            hits,
            total_hits,
            max_score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_keeps_best_with_deterministic_ties() {
        let mut c = TopKCollector::new(3, TrackTotalHits::Accurate);
        for (seg, doc, score) in [
            (0, 5, 1.0),
            (0, 1, 2.0),
            (0, 2, 1.0),
            (1, 0, 1.0),
            (0, 9, 3.0),
        ] {
            c.collect_hit(seg, doc, score);
        }
        let r = c.finish();
        let ids: Vec<(usize, u32)> = r.hits.iter().map(|h| (h.segment_index, h.doc_id)).collect();
        assert_eq!(ids, vec![(0, 9), (0, 1), (0, 2)]);
        assert_eq!(r.total_hits.value, 5);
        assert_eq!(r.total_hits.relation, TotalHitsRelation::Eq);
        assert_eq!(r.max_score, Some(3.0));
    }

    #[test]
    fn threshold_activates_only_after_count_and_full_heap() {
        let mut c = TopKCollector::new(2, TrackTotalHits::Count(3));
        c.collect_hit(0, 0, 1.0);
        c.collect_hit(0, 1, 2.0);
        c.collect_hit(0, 2, 3.0);
        assert!(!c.threshold().pruning_active());
        c.collect_hit(0, 3, 4.0);
        assert!(c.threshold().pruning_active());
        assert!((c.min_competitive_score() - 3.0).abs() < f32::EPSILON);
        let r = c.finish();
        assert_eq!(r.total_hits.relation, TotalHitsRelation::Gte);
        assert_eq!(r.total_hits.value, 3);
    }

    #[test]
    fn accurate_never_prunes_and_k_zero_counts() {
        let mut c = TopKCollector::new(1, TrackTotalHits::Accurate);
        for d in 0..50 {
            c.collect_hit(0, d, d as f32);
        }
        assert!(!c.threshold().pruning_active());
        let mut z = TopKCollector::new(0, TrackTotalHits::Count(5));
        for d in 0..9 {
            z.collect_hit(0, d, 1.0);
        }
        let r = z.finish();
        assert!(r.hits.is_empty());
        assert_eq!(r.max_score, None);
        assert_eq!(
            r.total_hits,
            TotalHits {
                value: 5,
                relation: TotalHitsRelation::Gte
            }
        );
    }

    fn window_of(scores: &[(u16, f32)]) -> (SelectionMask, [f32; MICRO_BATCH_DOCS]) {
        let mut mask = SelectionMask::new_empty();
        let mut buf = [0.0_f32; MICRO_BATCH_DOCS];
        for &(rel, score) in scores {
            mask.set(rel as usize);
            buf[rel as usize] = score;
        }
        (mask, buf)
    }

    #[test]
    fn collect_window_equals_per_hit_collection() {
        // Scores repeat (heavy ties) so rank order depends on (segment, doc) tie breaking.
        let score_of = |seg: usize, doc: u32| -> f32 {
            let h = (u64::from(doc) * 0x9E37_79B9 + seg as u64 * 7) % 11;
            1.0 + h as f32 * 0.5
        };
        for k in [0_usize, 1, 3, 17, 5000] {
            for track in [
                TrackTotalHits::Count(0),
                TrackTotalHits::Count(40),
                TrackTotalHits::Count(100_000),
                TrackTotalHits::Accurate,
            ] {
                let mut per_hit = TopKCollector::new(k, track);
                let mut bulk = TopKCollector::new(k, track);
                for seg in 0..2_usize {
                    for base in [0_u32, 1024, 3072] {
                        let rels: Vec<(u16, f32)> = (0..1024_u16)
                            .filter(|r| !(u32::from(*r) + base + seg as u32).is_multiple_of(3))
                            .map(|r| (r, score_of(seg, base + u32::from(r))))
                            .collect();
                        for &(rel, score) in &rels {
                            per_hit.collect_hit(seg, base + u32::from(rel), score);
                        }
                        let (mask, buf) = window_of(&rels);
                        bulk.collect_window(seg, base, &mask, &buf);
                        assert_eq!(
                            per_hit.threshold().hits_seen(),
                            bulk.threshold().hits_seen()
                        );
                        assert_eq!(
                            per_hit.threshold().pruning_active(),
                            bulk.threshold().pruning_active()
                        );
                        assert_eq!(
                            per_hit.min_competitive_score(),
                            bulk.min_competitive_score()
                        );
                        assert_eq!(per_hit.heap_bottom_hit(), bulk.heap_bottom_hit());
                    }
                }
                assert_eq!(per_hit.finish(), bulk.finish(), "k={k} track={track:?}");
            }
        }
    }

    #[test]
    fn collect_window_with_empty_mask_changes_nothing() {
        let mut c = TopKCollector::new(2, TrackTotalHits::Count(1));
        let (mask, buf) = window_of(&[]);
        c.collect_window(0, 0, &mask, &buf);
        assert_eq!(c.threshold().hits_seen(), 0);
        assert!(!c.threshold().pruning_active());
    }

    #[test]
    fn proven_total_prunes_from_first_full_heap_and_reports_gte() {
        let mut c = TopKCollector::new(2, TrackTotalHits::Count(1_000));
        c.assume_total_exceeds_cap();
        c.collect_hit(0, 0, 1.0);
        assert!(!c.threshold().pruning_active());
        c.collect_hit(0, 1, 3.0);
        assert!(c.threshold().pruning_active());
        assert!((c.min_competitive_score() - 1.0).abs() < f32::EPSILON);
        let r = c.finish();
        assert_eq!(
            r.total_hits,
            TotalHits {
                value: 1_000,
                relation: TotalHitsRelation::Gte
            }
        );
        assert_eq!(r.hits.len(), 2);

        // Without the declaration the same collector stays exact and inactive.
        let mut exact = TopKCollector::new(2, TrackTotalHits::Count(1_000));
        exact.collect_hit(0, 0, 1.0);
        exact.collect_hit(0, 1, 3.0);
        assert!(!exact.threshold().pruning_active());
        assert_eq!(exact.finish().total_hits.relation, TotalHitsRelation::Eq);
    }

    #[test]
    fn proven_total_is_ignored_when_counting_accurately() {
        let mut c = TopKCollector::new(1, TrackTotalHits::Accurate);
        c.assume_total_exceeds_cap();
        assert!(!c.threshold().total_proven());
        c.collect_hit(0, 0, 1.0);
        c.collect_hit(0, 1, 2.0);
        assert!(!c.threshold().pruning_active());
        let r = c.finish();
        assert_eq!(r.total_hits.value, 2);
        assert_eq!(r.total_hits.relation, TotalHitsRelation::Eq);
    }

    #[test]
    fn window_min_score_is_tie_aware_for_any_visiting_order() {
        let mut c = TopKCollector::new(2, TrackTotalHits::Count(1));
        c.assume_total_exceeds_cap();
        assert_eq!(c.window_min_competitive_score(0, 0), 0.0);
        // Heap bottom: score 2.0 at (segment 1, doc 500).
        c.collect_hit(1, 500, 2.0);
        c.collect_hit(1, 100, 2.0);
        c.collect_hit(0, 7, 5.0);
        let (score, seg, doc) = c.heap_bottom_hit().unwrap();
        assert_eq!((score, seg, doc), (2.0, 1, 100));
        // A window starting after the bottom's key can only tie and lose.
        assert_eq!(c.window_min_competitive_score(1, 101), 2.0);
        assert_eq!(c.window_min_competitive_score(2, 0), 2.0);
        // A window starting at or before it may hold a tying document that wins the tie.
        let below = c.window_min_competitive_score(1, 100);
        assert!(below < 2.0 && prev_score(2.0) == below);
        assert_eq!(c.window_min_competitive_score(0, 0), below);
        // Inactive collectors never prune.
        let idle = TopKCollector::new(2, TrackTotalHits::Count(10));
        assert_eq!(idle.window_min_competitive_score(0, 0), 0.0);
    }

    #[test]
    fn prev_score_is_the_next_lower_float() {
        assert_eq!(prev_score(1.0), f32::from_bits(1.0_f32.to_bits() - 1));
        assert!(prev_score(1.0) < 1.0);
        assert_eq!(prev_score(f32::from_bits(1)), 0.0);
        assert_eq!(prev_score(0.0), 0.0);
        assert_eq!(prev_score(-1.0), 0.0);
        assert_eq!(prev_score(f32::INFINITY), 0.0);
        assert_eq!(prev_score(f32::NAN), 0.0);
    }

    /// Window of scores for lanes `0..n` taken from `f`, zero elsewhere.
    fn window(n: usize, f: impl Fn(usize) -> f32) -> ([f32; MICRO_BATCH_DOCS], SelectionMask) {
        let mut scores = [0.0_f32; MICRO_BATCH_DOCS];
        let mut mask = SelectionMask::new_empty();
        for (lane, slot) in scores.iter_mut().enumerate().take(n) {
            *slot = f(lane);
            mask.set(lane);
        }
        (scores, mask)
    }

    #[test]
    fn collect_window_matches_per_hit_collection() {
        // Repeated scores force ties; windows of different density exercise both heap states.
        let score = |window: usize, lane: usize| {
            let x = (window * 977 + lane * 131) % 53;
            (x % 17) as f32 * 0.25
        };
        for k in [1_usize, 5, 40, 300] {
            for track in [
                TrackTotalHits::Accurate,
                TrackTotalHits::Count(60),
                TrackTotalHits::Count(100_000),
            ] {
                let mut windowed = TopKCollector::new(k, track);
                let mut single = TopKCollector::new(k, track);
                for w in 0..6_usize {
                    let n = [1024, 40, 700, 3, 1024, 200][w];
                    let (scores, mask) = window(n, |lane| score(w, lane));
                    windowed.collect_window(w % 2, (w * 1024) as u32, &mask, &scores);
                    mask.for_each_active(|lane| {
                        single.collect_hit(
                            w % 2,
                            (w * 1024) as u32 + u32::from(lane),
                            scores[lane as usize],
                        );
                    });
                    assert_eq!(windowed.threshold(), single.threshold(), "k={k} w={w}");
                }
                assert_eq!(windowed.finish(), single.finish(), "k={k} track={track:?}");
            }
        }
    }

    #[test]
    fn collect_window_ranks_ties_by_key() {
        let mut c = TopKCollector::new(2, TrackTotalHits::Accurate);
        let (scores, mask) = window(5, |_| 1.0);
        c.collect_window(0, 0, &mask, &scores);
        let (scores, mask) = window(3, |lane| if lane == 1 { 2.0 } else { 1.0 });
        c.collect_window(0, 1024, &mask, &scores);
        let r = c.finish();
        let ids: Vec<u32> = r.hits.iter().map(|h| h.doc_id).collect();
        assert_eq!(ids, vec![1025, 0]);
        assert_eq!(r.total_hits.value, 8);
    }

    #[test]
    fn scoring_floor_exists_before_the_total_is_settled() {
        let mut c = TopKCollector::new(2, TrackTotalHits::Count(10));
        assert_eq!(c.window_scoring_floor(0, 0), 0.0);
        c.collect_hit(0, 0, 1.0);
        assert_eq!(c.window_scoring_floor(0, 0), 0.0);
        c.collect_hit(0, 1, 3.0);
        // The heap is full but only two of ten hits are counted: no skipping yet.
        assert!(!c.threshold().pruning_active());
        assert_eq!(c.window_min_competitive_score(0, 5), 0.0);
        assert_eq!(c.window_scoring_floor(0, 5), 1.0);
        assert_eq!(c.window_scoring_floor(0, 0), prev_score(1.0));
        assert_eq!(c.window_scoring_floor(1, 0), 1.0);
        // `k == 0` never has a floor.
        let z = TopKCollector::new(0, TrackTotalHits::Count(10));
        assert_eq!(z.window_scoring_floor(0, 0), 0.0);
    }

    #[test]
    fn counting_is_required_until_the_total_is_settled() {
        let mut c = TopKCollector::new(1, TrackTotalHits::Count(3));
        assert!(c.must_count_matches());
        c.add_uncollected_hits(3);
        assert!(c.must_count_matches());
        assert!(!c.threshold().pruning_active());
        c.collect_hit(0, 0, 2.0);
        assert!(!c.must_count_matches());
        assert!(c.threshold().pruning_active());
        let r = c.finish();
        assert_eq!(r.total_hits.value, 3);
        assert_eq!(r.total_hits.relation, TotalHitsRelation::Gte);

        let mut proven = TopKCollector::new(1, TrackTotalHits::Count(3));
        proven.assume_total_exceeds_cap();
        assert!(!proven.must_count_matches());

        let accurate = TopKCollector::new(1, TrackTotalHits::Accurate);
        assert!(accurate.must_count_matches());
    }

    #[test]
    fn uncollected_hits_are_counted_and_can_activate_pruning() {
        let mut c = TopKCollector::new(1, TrackTotalHits::Count(4));
        c.collect_hit(0, 0, 2.0);
        assert!(!c.threshold().pruning_active());
        c.add_uncollected_hits(0);
        assert_eq!(c.threshold().hits_seen(), 1);
        c.add_uncollected_hits(4);
        assert_eq!(c.threshold().hits_seen(), 5);
        assert!(c.threshold().pruning_active());
        assert_eq!(c.min_competitive_score(), 2.0);

        let mut exact = TopKCollector::new(1, TrackTotalHits::Accurate);
        exact.collect_hit(0, 0, 2.0);
        exact.add_uncollected_hits(9);
        let r = exact.finish();
        assert_eq!(r.total_hits.value, 10);
        assert_eq!(r.total_hits.relation, TotalHitsRelation::Eq);
    }

    #[test]
    fn scores_below_flags_only_strictly_smaller_lanes() {
        let mut scores = [1.0_f32; 64];
        scores[0] = 0.5;
        scores[7] = f32::NAN;
        scores[63] = -0.0;
        let bits = scores_below(&scores, 1.0);
        assert_eq!(bits, 1 | 1 << 63);
        assert_eq!(scores_below(&scores, 0.0), 0);
    }

    #[test]
    fn relation_serializes_lowercase() {
        let t = TotalHits {
            value: 3,
            relation: TotalHitsRelation::Gte,
        };
        let s = sonic_rs::to_string(&t).unwrap();
        assert_eq!(s, r#"{"value":3,"relation":"gte"}"#);
    }
}
