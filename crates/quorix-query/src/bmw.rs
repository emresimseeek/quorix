//! Pivot-driven Block-Max WAND over `ScopedPostingCursor`s.
//!
//! Used for selective scored disjunctions with `1..=BMW_MAX_TERMS` clauses and
//! `minimum_should_match >= 1`. Exact scores are accumulated in a canonical (original clause
//! index) order so they are bit-identical to the exhaustive micro-batch engine.

use quorix_common::{CancellationToken, QuorixError, QuorixResult};
use quorix_index::{CONTAINER_MODE_DENSE_BITSET, ScopedPostingCursor};

use crate::bm25::{Bm25Scorer, OMITTED_NORM_BYTE};
use crate::scorer::{BlockMaxIterator, NO_MORE_DOCS};
use crate::top_k::{TopKCollector, scale_upper_bound_f32};

/// Maximum clause count routed to Block-Max WAND; larger disjunctions use
/// [`crate::MaxScoreBulkScorer`].
pub const BMW_MAX_TERMS: usize = 12;

/// Block-Max WAND telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BmwStats {
    /// Total posting blocks across all clauses (`DENSE_BITSET` chunks are excluded).
    pub total_blocks: usize,
    /// Posting blocks actually decoded.
    pub decoded_blocks: usize,
    /// `total_blocks - decoded_blocks`.
    pub blocks_skipped: usize,
    /// `advance_shallow` probes issued.
    pub shallow_probes: u64,
    /// Documents whose exact score was computed.
    pub docs_scored: u64,
    /// Doc-ID windows skipped by block-max bounds (or exhausted pivot bounds).
    pub windows_skipped: u64,
}

impl BmwStats {
    /// Accumulates `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.total_blocks += other.total_blocks;
        self.decoded_blocks += other.decoded_blocks;
        self.blocks_skipped += other.blocks_skipped;
        self.shallow_probes += other.shallow_probes;
        self.docs_scored += other.docs_scored;
        self.windows_skipped += other.windows_skipped;
    }
}

/// [`BlockMaxIterator`] over one term's scoped postings.
pub struct TermBlockMaxIterator<'a> {
    cursor: ScopedPostingCursor<'a>,
    scorer: Bm25Scorer,
    norms: Option<&'a [u8]>,
    global_max: f32,
    is_dense: bool,
    /// Most recent `advance_shallow` while still valid: `Some(None)` = no postings at or after
    /// the target, `Some(Some((from_doc, up_to)))` = shallow block window.
    shallow: Option<Option<(u32, u32)>>,
    /// Cached block-max score for the current shallow window (computed once per block).
    shallow_max: Option<f32>,
}

impl std::fmt::Debug for TermBlockMaxIterator<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TermBlockMaxIterator")
            .field("doc", &self.cursor.doc())
            .field("global_max", &self.global_max)
            .finish_non_exhaustive()
    }
}

impl<'a> TermBlockMaxIterator<'a> {
    /// Wraps `cursor` and positions it on its first live document.
    #[must_use]
    pub fn new(
        mut cursor: ScopedPostingCursor<'a>,
        scorer: Bm25Scorer,
        norms: Option<&'a [u8]>,
    ) -> Self {
        let is_dense = cursor.meta().container_mode == CONTAINER_MODE_DENSE_BITSET;
        let mut global_max = 0.0_f32;
        cursor.for_each_impact_in_range(0, NO_MORE_DOCS, |imp| {
            global_max = global_max.max(scorer.max_score_upper_bound(imp.freq, imp.norm));
        });
        cursor.advance(0);
        Self {
            cursor,
            scorer,
            norms,
            global_max,
            is_dense,
            shallow: None,
            shallow_max: None,
        }
    }

    /// Sound upper bound over the entire posting list (computed once at construction).
    #[must_use]
    pub const fn global_max_score(&self) -> f32 {
        self.global_max
    }

    /// Posting blocks decoded so far (`0` for `DENSE_BITSET` terms).
    #[must_use]
    pub fn decoded_block_count(&self) -> usize {
        if self.is_dense {
            0
        } else {
            self.cursor.decoded_block_count()
        }
    }

    /// Total posting blocks (`0` for `DENSE_BITSET` terms, which have no block decode metric).
    #[must_use]
    pub fn total_blocks(&self) -> usize {
        if self.is_dense {
            0
        } else {
            self.cursor.total_blocks()
        }
    }

    /// First deferred decode error, if any.
    #[must_use]
    pub fn error(&self) -> Option<QuorixError> {
        self.cursor.error().map(|e| e.clone().into())
    }

    /// Upper bound over `[from, up_to]`, or `None` when the clause has no postings there.
    ///
    /// `from` is the last `advance_shallow` target when still valid, otherwise `self.doc()`.
    #[must_use]
    pub fn block_max(&self, up_to: u32) -> Option<f32> {
        if let Some(Some((_, shallow_up_to))) = self.shallow
            && up_to <= shallow_up_to
        {
            // The shallow block covers every posting in `[from, shallow_up_to]`.
            return self.shallow_max;
        }
        let mut best: Option<f32> = None;
        let visit = |imp: quorix_index::Impact| {
            let s = self.scorer.max_score_upper_bound(imp.freq, imp.norm);
            best = Some(best.map_or(s, |b| b.max(s)));
        };
        match self.shallow {
            Some(None) => {}
            Some(Some((from, _))) => self.cursor.for_each_impact_in_range(from, up_to, visit),
            None => {
                let from = self.cursor.doc();
                if from != NO_MORE_DOCS {
                    self.cursor.for_each_impact_in_range(from, up_to, visit);
                }
            }
        }
        best
    }
}

impl BlockMaxIterator for TermBlockMaxIterator<'_> {
    #[inline]
    fn doc(&self) -> u32 {
        self.cursor.doc()
    }

    fn advance(&mut self, target: u32) -> u32 {
        self.shallow = None;
        self.cursor.advance(target)
    }

    fn advance_shallow(&mut self, target: u32) -> u32 {
        if let Some(Some((from, up_to))) = self.shallow
            && target >= from
            && target <= up_to
        {
            return up_to;
        }
        let up_to = self.cursor.advance_shallow(target);
        if up_to == NO_MORE_DOCS {
            self.shallow = Some(None);
            self.shallow_max = None;
            return up_to;
        }
        let mut best: Option<f32> = None;
        for imp in self.cursor.impacts() {
            let s = self.scorer.max_score_upper_bound(imp.freq, imp.norm);
            best = Some(best.map_or(s, |b| b.max(s)));
        }
        self.shallow = Some(Some((target, up_to)));
        self.shallow_max = best;
        up_to
    }

    fn max_score(&self, up_to: u32) -> f32 {
        self.block_max(up_to).unwrap_or(0.0)
    }

    #[inline]
    fn score(&self) -> f32 {
        let doc = self.cursor.doc();
        let norm = self.norms.map_or(OMITTED_NORM_BYTE, |n| {
            n.get(doc as usize).copied().unwrap_or(OMITTED_NORM_BYTE)
        });
        self.scorer.score_single(self.cursor.freq().max(1), norm)
    }
}

/// Computes the exact canonical-order upper-bound sum (`f64`, narrowed once to `f32`) for
/// `(clause_idx, bound)` pairs, matching [`BmwDisjunctionScorer`]'s ascending clause-index
/// accumulation order so exact ties can be skipped with zero multiplicative slack.
#[inline]
fn canonical_sum_f32(pairs: &mut [(usize, f32)], boost: f32) -> f32 {
    if pairs.len() > 1 {
        pairs.sort_unstable_by_key(|&(idx, _)| idx);
    }
    let mut sum = 0.0_f64;
    for &(_, b) in pairs.iter() {
        if !b.is_finite() || b < 0.0 {
            return f32::INFINITY;
        }
        sum += f64::from(b);
    }
    scale_upper_bound_f32(sum as f32, boost)
}

/// Pivot-driven Block-Max WAND disjunction (`minimum_should_match >= 1`).
#[derive(Debug)]
pub struct BmwDisjunctionScorer<'a> {
    terms: Vec<TermBlockMaxIterator<'a>>,
    msm: usize,
    boost: f32,
    segment_index: usize,
    floor: u32,
    order: Vec<(u32, usize)>,
    lead: Vec<usize>,
    canon_bounds: Vec<(usize, f32)>,
    stats: BmwStats,
}

impl<'a> BmwDisjunctionScorer<'a> {
    /// Creates a scorer. `terms` MUST be in canonical clause order (matching exhaustive
    /// accumulation order); `boost` is the outer multiplier applied to the clause-score sum.
    #[must_use]
    pub fn new(
        terms: Vec<TermBlockMaxIterator<'a>>,
        msm: usize,
        boost: f32,
        segment_index: usize,
    ) -> Self {
        let n = terms.len();
        Self {
            terms,
            msm: msm.max(1),
            boost,
            segment_index,
            floor: 0,
            order: Vec::with_capacity(n),
            lead: Vec::with_capacity(n),
            canon_bounds: Vec::with_capacity(n),
            stats: BmwStats::default(),
        }
    }

    /// Telemetry (block counters are refreshed by [`Self::run`]).
    #[must_use]
    pub const fn stats(&self) -> BmwStats {
        self.stats
    }

    /// Drives the segment to exhaustion (or to the end of all competitive documents), feeding
    /// matching documents to `collector` in ascending doc-ID order.
    pub fn run(&mut self, collector: &mut TopKCollector) -> QuorixResult<BmwStats> {
        self.run_cancellable(collector, None)
    }

    /// Drives the segment like [`Self::run`], polling `cancel` every 256 iterations and on every
    /// skipped window.
    pub fn run_cancellable(
        &mut self,
        collector: &mut TopKCollector,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<BmwStats> {
        self.drive(collector, cancel)?;
        for t in &self.terms {
            if let Some(err) = t.error() {
                return Err(err);
            }
        }
        self.stats.total_blocks = self
            .terms
            .iter()
            .map(TermBlockMaxIterator::total_blocks)
            .sum();
        self.stats.decoded_blocks = self
            .terms
            .iter()
            .map(TermBlockMaxIterator::decoded_block_count)
            .sum();
        self.stats.blocks_skipped = self
            .stats
            .total_blocks
            .saturating_sub(self.stats.decoded_blocks);
        Ok(self.stats)
    }

    fn drive(
        &mut self,
        collector: &mut TopKCollector,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<()> {
        let msm = self.msm;
        if self.terms.len() < msm {
            return Ok(());
        }
        let mut iter_count = 0_u32;
        loop {
            if let Some(tok) = cancel
                && (iter_count & 255) == 0
            {
                tok.check()?;
            }
            iter_count = iter_count.wrapping_add(1);
            self.order.clear();
            for (i, t) in self.terms.iter().enumerate() {
                let d = t.doc();
                if d != NO_MORE_DOCS {
                    self.order.push((d.max(self.floor), i));
                }
            }
            if self.order.len() < msm {
                return Ok(());
            }
            self.order.sort_unstable();

            let pruning = collector.threshold().pruning_active();
            let mut pivot = None;
            if pruning {
                self.canon_bounds.clear();
            }
            for (pos, &(_, i)) in self.order.iter().enumerate() {
                if pruning {
                    self.canon_bounds
                        .push((i, self.terms[i].global_max_score()));
                }
                if pos + 1 >= msm {
                    if !pruning {
                        pivot = Some(pos);
                        break;
                    }
                    let ub = canonical_sum_f32(&mut self.canon_bounds, self.boost);
                    if !collector.threshold().cannot_beat(f64::from(ub)) {
                        pivot = Some(pos);
                        break;
                    }
                }
            }
            let Some(p) = pivot else {
                // No remaining document can be competitive.
                self.stats.windows_skipped += 1;
                collector.note_skipped_hits();
                return Ok(());
            };
            let pivot_doc = self.order[p].0;
            let mut q = p + 1;
            while q < self.order.len() && self.order[q].0 == pivot_doc {
                q += 1;
            }

            if pruning {
                let mut up_to = u32::MAX;
                for k in 0..q {
                    let i = self.order[k].1;
                    let s = self.terms[i].advance_shallow(pivot_doc);
                    self.stats.shallow_probes += 1;
                    if s != NO_MORE_DOCS {
                        up_to = up_to.min(s);
                    }
                }
                if q < self.order.len() {
                    up_to = up_to.min(self.order[q].0 - 1);
                }
                self.canon_bounds.clear();
                let mut contributors = 0_usize;
                for k in 0..q {
                    let i = self.order[k].1;
                    if let Some(m) = self.terms[i].block_max(up_to) {
                        self.canon_bounds.push((i, m));
                        contributors += 1;
                    }
                }
                let ub = canonical_sum_f32(&mut self.canon_bounds, self.boost);
                if contributors < msm || collector.threshold().cannot_beat(f64::from(ub)) {
                    self.stats.windows_skipped += 1;
                    collector.note_skipped_hits();
                    if let Some(tok) = cancel {
                        tok.check()?;
                    }
                    if up_to == u32::MAX || up_to == NO_MORE_DOCS {
                        return Ok(());
                    }
                    self.floor = up_to + 1;
                    continue;
                }
            }

            // Align lagging lead clauses on the pivot document.
            let mut moved = false;
            for k in 0..q {
                let i = self.order[k].1;
                if self.terms[i].doc() < pivot_doc {
                    self.terms[i].advance(pivot_doc);
                    moved = true;
                }
            }
            if moved {
                continue;
            }

            self.lead.clear();
            self.lead.extend(self.order[..q].iter().map(|&(_, i)| i));
            self.lead.sort_unstable();
            let mut sum = 0.0_f64;
            for &i in &self.lead {
                sum += f64::from(self.terms[i].score());
            }
            let mut score = sum as f32;
            if (self.boost - 1.0).abs() > f32::EPSILON {
                score *= self.boost;
            }
            self.stats.docs_scored += 1;
            collector.collect_hit(self.segment_index, pivot_doc, score);
            match pivot_doc.checked_add(1) {
                Some(next) if next != NO_MORE_DOCS => self.floor = next,
                _ => return Ok(()),
            }
        }
    }
}

/// Runs Block-Max WAND on one segment (see [`BmwDisjunctionScorer`]).
pub fn execute_bmw_disjunction(
    terms: Vec<TermBlockMaxIterator<'_>>,
    minimum_should_match: usize,
    boost: f32,
    segment_index: usize,
    collector: &mut TopKCollector,
) -> QuorixResult<BmwStats> {
    BmwDisjunctionScorer::new(terms, minimum_should_match, boost, segment_index).run(collector)
}

/// Cancellable variant of [`execute_bmw_disjunction`].
pub fn execute_bmw_disjunction_cancellable(
    terms: Vec<TermBlockMaxIterator<'_>>,
    minimum_should_match: usize,
    boost: f32,
    segment_index: usize,
    collector: &mut TopKCollector,
    cancel: Option<&CancellationToken>,
) -> QuorixResult<BmwStats> {
    BmwDisjunctionScorer::new(terms, minimum_should_match, boost, segment_index)
        .run_cancellable(collector, cancel)
}
