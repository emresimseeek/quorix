//! `MaxScoreBulkScorer`: 1024-doc L1d micro-batch MaxScore disjunction.
//!
//! Per window, clauses are partitioned by their window score bound into a *non-essential*
//! prefix (whose cumulative bound cannot beat `min_score`) and *essential* clauses. Documents
//! matching only non-essential clauses cannot be competitive, so only essential clauses drive
//! candidate generation; non-essential clauses are probed solely at surviving candidates.
//! Scores are accumulated in canonical clause order so they equal the exhaustive engine's sums
//! bit-for-bit: two clause scores add in `f32`, three or more are summed in `f64` and narrowed
//! once, as Lucene sums the scores of a disjunction.
//!
//! # Clause counts
//!
//! A window's score bound is the sum of all clause bounds, which almost always beats the
//! threshold when the clauses are frequent terms, although hardly any document matches several
//! of them. From the clause bounds and the threshold the scorer therefore derives the smallest
//! number of matching clauses a document needs to compete (exact canonical-order sums narrowed to `f32`, see
//! `count_mask`). When that number is at least two, the per-clause presence masks of the
//! window are counted bit-sliced and only documents with enough clauses, one of them essential,
//! are decoded for scoring. `DisMax` applies the same rule per field.
//!
//! # Counting
//!
//! While the total hit count is still exact (`track_total_hits: true`, or a cap not yet exceeded
//! and not proven), no window is skipped. The scorer counts every match from the presence masks
//! and scores only documents that can enter the top-k; the unscored matches are reported to the
//! driver, which adds them to the collector's total.
//!
//! # Driver
//!
//! [`drive_top_k`] computes every window's score bound once from impact metadata
//! ([`WindowBounds`], no posting block is decoded). When the caller proved that the total
//! already exceeds the `track_total_hits` cap, the few windows with the highest bounds are
//! scored first to raise the heap bottom, then all other windows are swept in doc order and
//! skipped as soon as their bound cannot enter the top-k. Because windows are then visited out
//! of doc order, every skip decision uses the order-independent tie rule of
//! [`TopKCollector::window_min_competitive_score`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use quorix_common::{CancellationToken, EffectiveLiveDocs, QuorixError, QuorixResult, SegmentUlid};
use quorix_index::{BLOCK_LEN, CONTAINER_MODE_DENSE_BITSET, PostingsError, ScopedPostingCursor};

use crate::batch::{ActiveDocIds, MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, ScoreBuffer, SelectionMask};
use crate::bm25::{Bm25Scorer, OMITTED_NORM_BYTE};
use crate::count_mask::{MAX_SLICED_CLAUSES, SlicedCounter, min_competitive_count};
use crate::exec::CompetitivePruningState;
use crate::scorer::{BulkAccumScorer, NO_MORE_DOCS, valid_docs_in_window, valid_tail_mask};
use crate::top_k::{TopKCollector, TrackTotalHits, scale_upper_bound_f32, sum_bound_slack};

/// Windows scored out of order before the doc-order sweep.
const SEED_WINDOWS: usize = 4;

/// Segments with fewer windows than this are swept without seeding.
const SEED_MIN_WINDOWS: usize = 16;

/// Upper limit on the bytes of per-window clause bounds kept by the process-wide cache.
const BOUNDS_CACHE_BYTES: usize = 16 << 20;
/// Lower limit on the bytes of per-window clause bounds kept by the process-wide cache.
const BOUNDS_CACHE_MIN_BYTES: usize = 2 << 20;

/// Longest per-window bound table (in windows) that is cached.
const BOUNDS_CACHE_MAX_WINDOWS: usize = 1 << 16;

/// Identity of the per-window bounds of one clause: the immutable postings it reads and every
/// scorer parameter the bound depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ClauseBoundsKey {
    segment: SegmentUlid,
    field: String,
    term: Vec<u8>,
    /// `k1`, `b`, `weight` bits and `avgdl` bits.
    scorer: [u64; 4],
}

impl ClauseBoundsKey {
    pub(crate) fn new(segment: SegmentUlid, field: &str, term: &[u8], scorer: &Bm25Scorer) -> Self {
        let params = scorer.params();
        Self {
            segment,
            field: field.to_owned(),
            term: term.to_vec(),
            scorer: [
                u64::from(params.k1.to_bits()),
                u64::from(params.b.to_bits()),
                u64::from(scorer.weight().to_bits()),
                scorer.avgdl().to_bits(),
            ],
        }
    }
}

/// Process-wide cache of per-window clause bounds, emptied whenever it would outgrow its
/// budget (scaled to node memory, between [`BOUNDS_CACHE_MIN_BYTES`] and [`BOUNDS_CACHE_BYTES`]).
struct BoundsCache {
    entries: HashMap<ClauseBoundsKey, Arc<[f32]>>,
    bytes: usize,
    max_bytes: usize,
}

impl Default for BoundsCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            max_bytes: (quorix_common::detect_memory_limit_bytes() / 128)
                .clamp(BOUNDS_CACHE_MIN_BYTES as u64, BOUNDS_CACHE_BYTES as u64)
                as usize,
        }
    }
}

fn bounds_cache() -> &'static Mutex<BoundsCache> {
    static CACHE: OnceLock<Mutex<BoundsCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundsCache::default()))
}

impl BoundsCache {
    fn insert(&mut self, key: ClauseBoundsKey, table: Arc<[f32]>) {
        let size = table.len() * size_of::<f32>() + key.field.len() + key.term.len();
        if size > self.max_bytes {
            return;
        }
        if self.bytes + size > self.max_bytes {
            self.entries.clear();
            self.bytes = 0;
        }
        if self.entries.insert(key, table).is_none() {
            self.bytes += size;
        }
    }
}

/// Marks a window without a posting of the clause in a cached bound table.
const NO_BOUND: f32 = f32::NEG_INFINITY;

/// Upper limit on `windows * clause slots` for which [`WindowBounds`] is materialized.
const MAX_BOUND_SLOTS: usize = 1 << 22;

/// Per-window clause bounds computed once from impact metadata.
#[derive(Debug)]
pub(crate) struct WindowBounds {
    slots: usize,
    /// `windows * slots` clause bounds (`0.0` where the clause has no posting in the window).
    bounds: Vec<f32>,
    /// `windows * slots` flags: the clause has a posting in the window.
    present: Vec<bool>,
    /// Upper bound on the final score of any document of the window, `None` when the window
    /// cannot hold a match.
    window_ub: Vec<Option<f64>>,
}

impl WindowBounds {
    fn with_capacity(slots: usize, windows: usize) -> Self {
        Self {
            slots,
            bounds: Vec::with_capacity(slots * windows),
            present: Vec::with_capacity(slots * windows),
            window_ub: Vec::with_capacity(windows),
        }
    }

    #[inline]
    fn windows(&self) -> usize {
        self.window_ub.len()
    }

    #[inline]
    fn row(&self, window: usize) -> (&[f32], &[bool]) {
        let start = window * self.slots;
        let end = start + self.slots;
        (&self.bounds[start..end], &self.present[start..end])
    }

    /// Row for the window starting at `base_doc`, or `None` when `base_doc` is not a window
    /// start covered by this table.
    #[inline]
    fn row_for_base(&self, base_doc: u32) -> Option<(&[f32], &[bool])> {
        if base_doc & (MICRO_BATCH_DOCS as u32 - 1) != 0 {
            return None;
        }
        let window = base_doc as usize / MICRO_BATCH_DOCS;
        (window < self.windows()).then(|| self.row(window))
    }
}

#[inline]
fn window_count(max_doc: u32) -> usize {
    (max_doc as usize).div_ceil(MICRO_BATCH_DOCS)
}

#[inline]
fn window_last(base_doc: u32, max_doc: u32) -> u32 {
    base_doc
        .saturating_add(MICRO_BATCH_DOCS as u32 - 1)
        .min(max_doc.saturating_sub(1))
}

/// Largest per-posting score bound of `clause` over `[base_doc, win_last]`, `None` without
/// postings there.
#[inline]
fn clause_window_bound(clause: &MaxScoreClause<'_>, base_doc: u32, win_last: u32) -> Option<f32> {
    let mut best: Option<f32> = None;
    let scorer = &clause.scorer;
    clause
        .cursor
        .for_each_impact_in_range(base_doc, win_last, |imp| {
            let s = scorer.max_score_upper_bound(imp.freq, imp.norm);
            best = Some(best.map_or(s, |b| b.max(s)));
        });
    best
}

/// One disjunction clause (`term`) bound to a segment cursor.
pub struct MaxScoreClause<'a> {
    cursor: ScopedPostingCursor<'a>,
    scorer: Bm25Scorer,
    norms: Option<&'a [u8]>,
    pending_docs: [u32; BLOCK_LEN],
    pending_tfs: [u32; BLOCK_LEN],
    pending_len: usize,
    pending_idx: usize,
    cursor_exhausted: bool,
    is_dense: bool,
    dense_tfs: Option<Box<[u32; MICRO_BATCH_DOCS]>>,
    dense_error: Option<PostingsError>,
    bounds_key: Option<ClauseBoundsKey>,
}

impl<'a> MaxScoreClause<'a> {
    /// Creates a clause from its cursor, BM25 scorer and optional segment norms.
    #[must_use]
    pub fn new(
        cursor: ScopedPostingCursor<'a>,
        scorer: Bm25Scorer,
        norms: Option<&'a [u8]>,
    ) -> Self {
        let is_dense = cursor.meta().container_mode == CONTAINER_MODE_DENSE_BITSET;
        Self {
            cursor,
            scorer,
            norms,
            is_dense,
            pending_docs: [0; BLOCK_LEN],
            pending_tfs: [0; BLOCK_LEN],
            pending_len: 0,
            pending_idx: 0,
            cursor_exhausted: false,
            dense_tfs: None,
            dense_error: None,
            bounds_key: None,
        }
    }

    /// Lets the per-window bounds of this clause be shared across queries under `key`.
    #[must_use]
    pub(crate) fn with_bounds_key(mut self, key: ClauseBoundsKey) -> Self {
        self.bounds_key = Some(key);
        self
    }

    /// Bound of every window of `[0, max_doc)` ([`NO_BOUND`] without a posting there), from the
    /// shared cache when this clause has a key and the table is not too long; computed from the
    /// impact metadata otherwise.
    fn window_bound_table(
        &self,
        max_doc: u32,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Option<Arc<[f32]>>> {
        let windows = window_count(max_doc);
        let Some(key) = self.bounds_key.as_ref() else {
            return Ok(None);
        };
        if windows > BOUNDS_CACHE_MAX_WINDOWS {
            return Ok(None);
        }
        if let Ok(cache) = bounds_cache().lock()
            && let Some(table) = cache.entries.get(key)
            && table.len() == windows
        {
            return Ok(Some(Arc::clone(table)));
        }
        let mut table = Vec::with_capacity(windows);
        for w in 0..windows {
            if w & 63 == 0
                && let Some(tok) = cancel
            {
                tok.check()?;
            }
            let base = (w * MICRO_BATCH_DOCS) as u32;
            let last = window_last(base, max_doc);
            table.push(clause_window_bound(self, base, last).unwrap_or(NO_BOUND));
        }
        let table: Arc<[f32]> = table.into();
        if let Ok(mut cache) = bounds_cache().lock() {
            cache.insert(key.clone(), Arc::clone(&table));
        }
        Ok(Some(table))
    }

    /// First deferred decoding error of this clause.
    fn deferred_error(&self) -> Option<QuorixError> {
        if let Some(err) = &self.dense_error {
            return Some(err.clone().into());
        }
        self.cursor.error().map(|err| err.clone().into())
    }

    /// Collects this clause's postings in `[base_doc, win_end)` restricted to `filter_mask`,
    /// writing window-relative doc ids and term frequencies (`>= 1`) in ascending doc order.
    ///
    /// `DENSE_BITSET` terms are extracted a whole window at a time; packed postings are decoded
    /// in bulk blocks, retaining the postings of a block that spans past `win_end` for the next
    /// window.
    fn collect_window(
        &mut self,
        base_doc: u32,
        win_end: u32,
        filter_mask: &SelectionMask,
        out_docs: &mut ActiveDocIds,
        out_tfs: &mut [u32; MICRO_BATCH_DOCS],
    ) -> usize {
        if self.is_dense {
            return self.collect_dense_window(base_doc, filter_mask, out_docs, out_tfs);
        }
        let mut count = 0_usize;
        loop {
            // Ensure `pending` has a posting at or after `base_doc`.
            loop {
                while self.pending_idx < self.pending_len
                    && self.pending_docs[self.pending_idx] < base_doc
                {
                    self.pending_idx += 1;
                }
                if self.pending_idx < self.pending_len {
                    break;
                }
                if self.cursor_exhausted {
                    return count;
                }
                let landed = self.cursor.advance(base_doc);
                if landed == NO_MORE_DOCS {
                    self.cursor_exhausted = true;
                    return count;
                }
                let n = self
                    .cursor
                    .decode_live_block(&mut self.pending_docs, &mut self.pending_tfs);
                if n == 0 {
                    self.cursor_exhausted = true;
                    return count;
                }
                self.pending_len = n;
                self.pending_idx = 0;
            }

            // Postings are sorted: everything before `end` lies inside the window.
            let start = self.pending_idx;
            let end = if self.pending_docs[self.pending_len - 1] < win_end {
                self.pending_len
            } else {
                start + self.pending_docs[start..self.pending_len].partition_point(|&d| d < win_end)
            };
            if filter_mask.is_full() {
                // Every document of the window passes the filter.
                for j in start..end {
                    out_docs.0[count] = (self.pending_docs[j] - base_doc) as u16;
                    out_tfs[count] = self.pending_tfs[j].max(1);
                    count += 1;
                }
            } else {
                for j in start..end {
                    let rel = (self.pending_docs[j] - base_doc) as usize;
                    if filter_mask.is_set(rel) {
                        out_docs.0[count] = rel as u16;
                        out_tfs[count] = self.pending_tfs[j].max(1);
                        count += 1;
                    }
                }
            }
            self.pending_idx = end;
            if end < self.pending_len || self.cursor_exhausted {
                return count;
            }
        }
    }

    /// Window extraction for a `DENSE_BITSET` term: one masked bitset AND plus a frequency
    /// scatter instead of a cursor advance per document. `filter_mask` is a subset of the live
    /// documents of the window, so the live words are not intersected again.
    fn collect_dense_window(
        &mut self,
        base_doc: u32,
        filter_mask: &SelectionMask,
        out_docs: &mut ActiveDocIds,
        out_tfs: &mut [u32; MICRO_BATCH_DOCS],
    ) -> usize {
        let tfs = self
            .dense_tfs
            .get_or_insert_with(|| Box::new([0_u32; MICRO_BATCH_DOCS]));
        let mut matched = [0_u64; MICRO_BATCH_WORDS];
        let extracted = self.cursor.extract_dense_window_tfs_prefiltered_1024(
            base_doc,
            filter_mask.as_words(),
            &mut matched,
            tfs,
        );
        match extracted {
            Some(Ok(n)) if n > 0 => {}
            Some(Err(err)) => {
                self.dense_error.get_or_insert(err);
                return 0;
            }
            _ => return 0,
        }
        let mut count = 0_usize;
        for (word_idx, &word) in matched.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let rel = (word_idx << 6) + w.trailing_zeros() as usize;
                w &= w - 1;
                out_docs.0[count] = rel as u16;
                out_tfs[count] = tfs[rel].max(1);
                count += 1;
            }
        }
        count
    }

    /// Presence pass of a window: fills `buf.mask` with the live documents of `filter_mask`
    /// that have a posting of this clause. `filter_mask` is a subset of the live documents of
    /// the window.
    ///
    /// A `DENSE_BITSET` term reads its bitset words directly and decodes no frequency; packed
    /// postings are decoded into `buf` (documents and frequencies) and reduced to the mask.
    /// [`Self::restrict_window`] then leaves in `buf` exactly the postings to score.
    fn collect_presence(
        &mut self,
        base_doc: u32,
        win_end: u32,
        filter_mask: &SelectionMask,
        buf: &mut ClauseBuf,
    ) {
        buf.len = 0;
        if self.is_dense {
            buf.mask = *filter_mask;
            if self
                .cursor
                .intersect_dense_window_prefiltered_1024(base_doc, buf.mask.as_words_mut())
                .is_none()
            {
                buf.mask.clear_all();
            }
            return;
        }
        buf.mask.clear_all();
        buf.len = self.collect_window(base_doc, win_end, filter_mask, &mut buf.docs, &mut buf.tfs);
        for &rel in &buf.docs.0[..buf.len] {
            buf.mask.set(rel as usize);
        }
    }

    /// Reduces the window state left by [`Self::collect_presence`] to the postings of `keep`:
    /// afterwards `buf.docs[..buf.len]` and `buf.tfs[..buf.len]` hold those, ascending.
    fn restrict_window(&mut self, base_doc: u32, keep: &SelectionMask, buf: &mut ClauseBuf) {
        if self.is_dense {
            let mut wanted = buf.mask;
            wanted.and_assign(keep);
            buf.len = if wanted.is_empty() {
                0
            } else {
                self.collect_dense_window(base_doc, &wanted, &mut buf.docs, &mut buf.tfs)
            };
            return;
        }
        let mut kept = 0_usize;
        for j in 0..buf.len {
            let rel = buf.docs.0[j];
            buf.docs.0[kept] = rel;
            buf.tfs[kept] = buf.tfs[j];
            kept += usize::from(keep.is_set(rel as usize));
        }
        buf.len = kept;
    }
}

impl std::fmt::Debug for MaxScoreClause<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaxScoreClause").finish_non_exhaustive()
    }
}

/// MaxScore telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MaxScoreStats {
    /// Windows that decoded at least one posting block.
    pub windows_evaluated: u64,
    /// Windows skipped without decoding any block (bound pruned, or no clause had postings).
    pub windows_skipped: u64,
    /// Essential clause evaluations (one per clause per evaluated window).
    pub essential_clauses_eval: u64,
    /// Non-essential clause evaluations (one per clause per evaluated window).
    pub non_essential_clauses_eval: u64,
    /// Total posting blocks across clauses (`DENSE_BITSET` chunks included).
    pub total_blocks: usize,
    /// Posting blocks decoded.
    pub decoded_blocks: usize,
    /// `total_blocks - decoded_blocks`.
    pub blocks_skipped: usize,
}

impl MaxScoreStats {
    /// Accumulates `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.windows_evaluated += other.windows_evaluated;
        self.windows_skipped += other.windows_skipped;
        self.essential_clauses_eval += other.essential_clauses_eval;
        self.non_essential_clauses_eval += other.non_essential_clauses_eval;
        self.total_blocks += other.total_blocks;
        self.decoded_blocks += other.decoded_blocks;
        self.blocks_skipped += other.blocks_skipped;
    }
}

struct ClauseBuf {
    docs: ActiveDocIds,
    tfs: [u32; MICRO_BATCH_DOCS],
    len: usize,
    /// Live documents of the window that have a posting of the clause (presence passes only).
    mask: SelectionMask,
}

impl ClauseBuf {
    fn new() -> Self {
        Self {
            docs: ActiveDocIds::new(),
            tfs: [0; MICRO_BATCH_DOCS],
            len: 0,
            mask: SelectionMask::new_empty(),
        }
    }
}

fn window_norms(norms: Option<&[u8]>, base_doc: u32) -> [u8; MICRO_BATCH_DOCS] {
    let mut out = [OMITTED_NORM_BYTE; MICRO_BATCH_DOCS];
    if let Some(src) = norms {
        let start = base_doc as usize;
        if start < src.len() {
            let take = (src.len() - start).min(MICRO_BATCH_DOCS);
            out[..take].copy_from_slice(&src[start..start + take]);
        }
    }
    out
}

/// The norms of a window that lies entirely inside `norms`, borrowed without a copy.
#[inline]
fn full_window_norms(norms: Option<&[u8]>, base_doc: u32) -> Option<&[u8; MICRO_BATCH_DOCS]> {
    let start = base_doc as usize;
    norms?.get(start..start + MICRO_BATCH_DOCS)?.try_into().ok()
}

/// Outcome of the per-window planning of [`MaxScoreBulkScorer`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum WindowPlan {
    /// Fewer than `msm` clauses have a posting in the window.
    TooFew,
    /// No document of the window can compete.
    Pruned,
    /// The window is evaluated: documents need `required` clauses, the first `ne` clauses by
    /// bound are non-essential.
    Run {
        required: usize,
        ne: usize,
        n_present: usize,
        pruned: bool,
    },
}

/// The last plan computed from a bounds-table row, with the inputs it was computed from.
#[derive(Debug, Default)]
struct PlanCache {
    valid: bool,
    min_bits: u32,
    exact: bool,
    bounds: Vec<f32>,
    present: Vec<bool>,
    outcome: Option<WindowPlan>,
}

impl PlanCache {
    /// The cached plan when `row`, `min_score` and `exact` equal the inputs it was computed from.
    fn lookup(
        &self,
        row_bounds: &[f32],
        row_present: &[bool],
        min_score: f32,
        exact: bool,
    ) -> Option<WindowPlan> {
        if !self.valid
            || self.min_bits != min_score.to_bits()
            || self.exact != exact
            || self.present != row_present
            || self.bounds.len() != row_bounds.len()
            || !self
                .bounds
                .iter()
                .zip(row_bounds)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return None;
        }
        self.outcome
    }

    /// Remembers `plan` for `row`; nothing is kept for a window without a table row.
    fn store(
        &mut self,
        row: Option<(&[f32], &[bool])>,
        min_score: f32,
        exact: bool,
        plan: WindowPlan,
    ) {
        let Some((row_bounds, row_present)) = row else {
            self.valid = false;
            return;
        };
        self.valid = true;
        self.min_bits = min_score.to_bits();
        self.exact = exact;
        self.bounds.clear();
        self.bounds.extend_from_slice(row_bounds);
        self.present.clear();
        self.present.extend_from_slice(row_present);
        self.outcome = Some(plan);
    }
}

/// Windowed MaxScore disjunction scorer (`msm >= 1`).
pub struct MaxScoreBulkScorer<'a> {
    clauses: Vec<MaxScoreClause<'a>>,
    bufs: Vec<ClauseBuf>,
    bounds: Vec<(f32, usize)>,
    clause_bounds: Vec<f32>,
    in_ne: Vec<bool>,
    essential: Vec<bool>,
    present: Vec<bool>,
    msm: usize,
    boost: f32,
    max_doc: u32,
    table: Option<Arc<WindowBounds>>,
    stats: MaxScoreStats,
    plan: PlanCache,
    pruned_last: bool,
    /// Every matching document of a window must be counted, even those that cannot compete.
    exact_count: bool,
    /// Matching documents of the last window that were counted but not scored.
    uncounted: u32,
    error: Option<QuorixError>,
    /// `f64` window accumulator for windows that sum three or more clause scores (Lucene sums
    /// them in a `double` and narrows once). Present only for scorers with three or more
    /// clauses and all zero between windows.
    wide: Option<Box<[f64; MICRO_BATCH_DOCS]>>,
}

impl std::fmt::Debug for MaxScoreBulkScorer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaxScoreBulkScorer")
            .field("clauses", &self.clauses.len())
            .field("msm", &self.msm)
            .field("max_doc", &self.max_doc)
            .finish_non_exhaustive()
    }
}

impl<'a> MaxScoreBulkScorer<'a> {
    /// Creates a scorer. `clauses` MUST be in canonical clause order; `boost` is the outer
    /// multiplier the caller applies to accumulated sums (used for sound bounds only here).
    #[must_use]
    pub fn new(clauses: Vec<MaxScoreClause<'a>>, msm: usize, boost: f32, max_doc: u32) -> Self {
        let n = clauses.len();
        Self {
            clauses,
            bufs: (0..n * 2).map(|_| ClauseBuf::new()).collect(),
            bounds: Vec::with_capacity(n),
            clause_bounds: vec![0.0; n],
            in_ne: vec![false; n],
            essential: vec![false; n],
            present: vec![false; n],
            msm: msm.max(1),
            boost,
            max_doc,
            table: None,
            stats: MaxScoreStats::default(),
            plan: PlanCache::default(),
            pruned_last: false,
            exact_count: false,
            uncounted: 0,
            error: None,
            wide: (n >= 3).then(|| Box::new([0.0_f64; MICRO_BATCH_DOCS])),
        }
    }

    /// Telemetry snapshot with block counters refreshed.
    #[must_use]
    pub fn stats(&self) -> MaxScoreStats {
        let mut s = self.stats;
        s.total_blocks = self.clauses.iter().map(|c| c.cursor.total_blocks()).sum();
        s.decoded_blocks = self
            .clauses
            .iter()
            .map(|c| c.cursor.decoded_block_count())
            .sum();
        s.blocks_skipped = s.total_blocks.saturating_sub(s.decoded_blocks);
        s
    }

    /// Returns (and clears) whether the last window dropped potentially matching documents
    /// because of `min_score`.
    pub fn take_pruned(&mut self) -> bool {
        std::mem::take(&mut self.pruned_last)
    }

    /// Returns the first deferred cursor error.
    pub fn take_error(&mut self) -> Option<QuorixError> {
        if self.error.is_none() {
            self.error = self.clauses.iter().find_map(MaxScoreClause::deferred_error);
        }
        self.error.take()
    }

    fn clause_has_postings(&self, i: usize, base_doc: u32, last: u32) -> bool {
        let mut any = false;
        self.clauses[i]
            .cursor
            .for_each_impact_in_range(base_doc, last, |_| any = true);
        any
    }

    /// Cached per-window bound tables of the clauses (`None` for a clause without a key).
    fn clause_bound_tables(
        &self,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Vec<Option<Arc<[f32]>>>> {
        self.clauses
            .iter()
            .map(|c| c.window_bound_table(self.max_doc, cancel))
            .collect()
    }

    /// Window evaluation from per-clause presence masks: only documents that match at least
    /// `required` clauses, one of them essential, are scored.
    ///
    /// With `count_matches`, the documents matching `msm` clauses that are left unscored are
    /// recorded in `self.uncounted` so the caller can still count them.
    #[allow(clippy::too_many_arguments)]
    fn accum_window_masked(
        &mut self,
        base_doc: u32,
        win_end: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
        required: usize,
        count_matches: bool,
    ) -> u32 {
        let n_present = self.present.iter().filter(|&&p| p).count();
        if !count_matches && required == n_present {
            return self
                .accum_window_conjunction(base_doc, win_end, live_mask, out_mask, out_scores);
        }
        let n_clauses = self.clauses.len();
        let mut counter = SlicedCounter::new();
        let mut essential_union = [0_u64; MICRO_BATCH_WORDS];
        for i in 0..n_clauses {
            if !self.present[i] {
                continue;
            }
            if self.essential[i] {
                self.stats.essential_clauses_eval += 1;
            } else {
                self.stats.non_essential_clauses_eval += 1;
            }
            let buf = &mut self.bufs[i];
            self.clauses[i].collect_presence(base_doc, win_end, live_mask, buf);
            let words = buf.mask.as_words();
            counter.add(words);
            if self.essential[i] {
                for (union, &w) in essential_union.iter_mut().zip(words) {
                    *union |= w;
                }
            }
        }
        let mut words = [0_u64; MICRO_BATCH_WORDS];
        counter.at_least(required, &mut words);
        for (w, &union) in words.iter_mut().zip(&essential_union) {
            *w &= union;
        }
        let candidates = SelectionMask::from_words(words);
        let n_candidates = candidates.count_ones();
        if count_matches {
            counter.at_least(self.msm, &mut words);
            let matched = SelectionMask::from_words(words).count_ones();
            self.uncounted = matched.saturating_sub(n_candidates);
        }
        if n_candidates == 0 {
            return 0;
        }
        self.score_candidates(base_doc, &candidates, out_scores);
        *out_mask = candidates;
        n_candidates
    }

    /// Window evaluation when every present clause must match (`required` equals the number of
    /// present clauses) and non-competing matches need not be counted: the presence masks are
    /// intersected as they are collected, so each clause only looks at documents that all earlier
    /// clauses matched, and `DENSE_BITSET` clauses are skipped once no document is left. Packed
    /// clauses are still advanced so their cursors stay in step with the window.
    fn accum_window_conjunction(
        &mut self,
        base_doc: u32,
        win_end: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
    ) -> u32 {
        let mut running = *live_mask;
        let mut alive = true;
        for i in 0..self.clauses.len() {
            if !self.present[i] {
                continue;
            }
            if self.essential[i] {
                self.stats.essential_clauses_eval += 1;
            } else {
                self.stats.non_essential_clauses_eval += 1;
            }
            if !alive && self.clauses[i].is_dense {
                continue;
            }
            let buf = &mut self.bufs[i];
            self.clauses[i].collect_presence(base_doc, win_end, &running, buf);
            if alive {
                running = buf.mask;
                alive = !running.is_empty();
            }
        }
        if !alive {
            return 0;
        }
        let n_candidates = running.count_ones();
        self.score_candidates(base_doc, &running, out_scores);
        *out_mask = running;
        n_candidates
    }

    /// Restricts every present clause to `candidates` and accumulates the scores of its postings
    /// into `out_scores`, in canonical clause order.
    fn score_candidates(
        &mut self,
        base_doc: u32,
        candidates: &SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
    ) {
        let wide = self.use_wide_sum();
        for i in 0..self.clauses.len() {
            if !self.present[i] {
                continue;
            }
            let c = &mut self.clauses[i];
            let buf = &mut self.bufs[i];
            c.restrict_window(base_doc, candidates, buf);
            if buf.len == 0 {
                continue;
            }
            let owned;
            let norms = match full_window_norms(c.norms, base_doc) {
                Some(norms) => norms,
                None => {
                    owned = window_norms(c.norms, base_doc);
                    &owned
                }
            };
            match self.wide.as_deref_mut().filter(|_| wide) {
                Some(acc) => c.scorer.score_window_1024_masked_accum_f64(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    acc,
                ),
                None => c.scorer.score_window_1024_masked_accum_into(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    out_scores,
                ),
            }
        }
        if wide {
            self.drain_wide(candidates, out_scores);
        }
    }

    /// Whether this window sums three or more clause scores, which needs the `f64` accumulator.
    #[inline]
    fn use_wide_sum(&self) -> bool {
        self.wide.is_some() && self.present.iter().filter(|&&p| p).count() >= 3
    }

    /// Narrows the `f64` sums of the `docs` slots into `out_scores` and zeroes them.
    fn drain_wide(&mut self, docs: &SelectionMask, out_scores: &mut [f32; MICRO_BATCH_DOCS]) {
        if let Some(acc) = self.wide.as_deref_mut() {
            docs.for_each_active(|rel| {
                let slot = usize::from(rel);
                out_scores[slot] += acc[slot] as f32;
                acc[slot] = 0.0;
            });
        }
    }

    /// Computes every window's clause bounds and score bound, or `None` when the table would
    /// exceed [`MAX_BOUND_SLOTS`].
    fn compute_bounds(
        &self,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Option<WindowBounds>> {
        let n = self.clauses.len();
        let windows = window_count(self.max_doc);
        if n == 0 || windows.saturating_mul(n) > MAX_BOUND_SLOTS {
            return Ok(None);
        }
        let mut table = WindowBounds::with_capacity(n, windows);
        let clause_tables = self.clause_bound_tables(cancel)?;
        for w in 0..windows {
            if w & 63 == 0
                && let Some(tok) = cancel
            {
                tok.check()?;
            }
            let base = (w * MICRO_BATCH_DOCS) as u32;
            let last = window_last(base, self.max_doc);
            let mut present_count = 0_usize;
            let mut sum = 0.0_f64;
            let mut valid = true;
            for (c, cached) in self.clauses.iter().zip(&clause_tables) {
                let b = match cached {
                    Some(t) => Some(t[w]).filter(|&v| v != NO_BOUND),
                    None => clause_window_bound(c, base, last),
                };
                let value = b.unwrap_or(0.0);
                if b.is_some() {
                    present_count += 1;
                }
                if !value.is_finite() || value < 0.0 {
                    valid = false;
                }
                sum += f64::from(value);
                table.bounds.push(value);
                table.present.push(b.is_some());
            }
            let ub = (present_count >= self.msm).then(|| {
                if valid {
                    f64::from(scale_upper_bound_f32(sum as f32, self.boost))
                } else {
                    f64::INFINITY
                }
            });
            table.window_ub.push(ub);
        }
        Ok(Some(table))
    }

    /// Bounds, required clause count and essential/non-essential split of the window at
    /// `base_doc` for `min_score`. Consecutive windows with identical table rows reuse the
    /// previous plan: it is a pure function of the row, `min_score` and the exact-count flag, and
    /// the clause state it leaves in `self` stays untouched while the plan is reused.
    fn plan_window(&mut self, base_doc: u32, win_last: u32, min_score: f32) -> WindowPlan {
        // 1. Sound per-clause window bounds (no posting block is decoded).
        let n_clauses = self.clauses.len();
        let row = self.table.as_deref().and_then(|t| t.row_for_base(base_doc));
        if let Some((row_bounds, row_present)) = row {
            if let Some(plan) =
                self.plan
                    .lookup(row_bounds, row_present, min_score, self.exact_count)
            {
                return plan;
            }
        } else {
            self.plan.valid = false;
        }
        self.bounds.clear();
        if let Some((row_bounds, row_present)) = row {
            for i in 0..n_clauses {
                self.clause_bounds[i] = row_bounds[i];
                if row_present[i] {
                    self.bounds.push((row_bounds[i], i));
                }
            }
        } else {
            self.clause_bounds.fill(0.0);
            for i in 0..n_clauses {
                if let Some(b) = clause_window_bound(&self.clauses[i], base_doc, win_last) {
                    self.clause_bounds[i] = b;
                    self.bounds.push((b, i));
                }
            }
        }
        if self.bounds.len() < self.msm {
            self.plan
                .store(row, min_score, self.exact_count, WindowPlan::TooFew);
            return WindowPlan::TooFew;
        }
        self.bounds
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let n_present = self.bounds.len();
        self.present.iter_mut().for_each(|p| *p = false);
        for &(_, i) in &self.bounds {
            self.present[i] = true;
        }

        // 2. Smallest clause count a document needs to compete, tie-aware full-window skip and
        //    non-essential prefix partition, all from exact canonical-order sums narrowed once to `f32` (zero
        //    multiplicative slack). While matches must be counted, every match is still counted
        //    but only documents that can compete are scored.
        let count_matches = self.exact_count;
        let mut pruning = min_score > 0.0;
        if pruning && count_matches && n_present > MAX_SLICED_CLAUSES {
            pruning = false;
        }
        let mut required = self.msm;
        let mut ne = 0_usize;
        if pruning {
            let mut full_sum = 0.0_f64;
            let mut full_valid = true;
            for &b in &self.clause_bounds {
                if !b.is_finite() || b < 0.0 {
                    full_valid = false;
                    break;
                }
                full_sum += f64::from(b);
            }
            let full_sum = full_sum as f32;
            let boost = self.boost;
            if n_present <= MAX_SLICED_CLAUSES {
                let mut present_bounds = [0.0_f32; MAX_SLICED_CLAUSES];
                let mut n = 0_usize;
                for i in 0..n_clauses {
                    if self.present[i] {
                        present_bounds[n] = self.clause_bounds[i];
                        n += 1;
                    }
                }
                required = required.max(min_competitive_count(&present_bounds[..n], 1, |fold| {
                    scale_upper_bound_f32(fold, boost) > min_score
                }));
            } else if full_valid && scale_upper_bound_f32(full_sum, boost) <= min_score {
                required = n_present + 1;
            }
            if required > n_present {
                if !count_matches {
                    self.plan
                        .store(row, min_score, self.exact_count, WindowPlan::Pruned);
                    return WindowPlan::Pruned;
                }
            } else {
                self.in_ne.fill(false);
                for (k, &(ub, idx)) in self.bounds.iter().enumerate() {
                    if k + 1 == n_present {
                        break;
                    }
                    self.in_ne[idx] = true;
                    let prefix_ub = if k == 0 {
                        scale_upper_bound_f32(ub, self.boost)
                    } else {
                        let mut sum = 0.0_f64;
                        let mut valid = true;
                        for j in 0..n_clauses {
                            if !self.in_ne[j] {
                                continue;
                            }
                            let b = self.clause_bounds[j];
                            if !b.is_finite() || b < 0.0 {
                                valid = false;
                                break;
                            }
                            sum += f64::from(b);
                        }
                        if valid {
                            scale_upper_bound_f32(sum as f32, self.boost)
                        } else {
                            f32::INFINITY
                        }
                    };
                    if prefix_ub <= min_score {
                        ne = k + 1;
                    } else {
                        break;
                    }
                }
            }
        }
        let pruned = !count_matches && pruning && (ne > 0 || required > self.msm);
        self.essential.iter_mut().for_each(|e| *e = false);
        for &(_, i) in &self.bounds[ne..] {
            self.essential[i] = true;
        }

        let plan = WindowPlan::Run {
            required,
            ne,
            n_present,
            pruned,
        };
        self.plan.store(row, min_score, self.exact_count, plan);
        plan
    }
}

impl BulkAccumScorer for MaxScoreBulkScorer<'_> {
    fn accum_window(
        &mut self,
        base_doc: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
        min_score: f32,
    ) -> u32 {
        out_mask.clear_all();
        self.pruned_last = false;
        self.uncounted = 0;
        if live_mask.is_empty() || base_doc >= self.max_doc {
            return 0;
        }
        let win_last = window_last(base_doc, self.max_doc);
        let win_end = win_last + 1;

        let plan = self.plan_window(base_doc, win_last, min_score);
        let (required, n_present, pruned) = match plan {
            WindowPlan::TooFew => {
                self.stats.windows_skipped += 1;
                return 0;
            }
            WindowPlan::Pruned => {
                self.stats.windows_skipped += 1;
                self.pruned_last = true;
                return 0;
            }
            WindowPlan::Run {
                required,
                n_present,
                pruned,
                ..
            } => (required, n_present, pruned),
        };
        self.pruned_last = pruned;
        let n_clauses = self.clauses.len();
        let count_matches = self.exact_count;
        let pruning = min_score > 0.0 && !(count_matches && n_present > MAX_SLICED_CLAUSES);

        self.stats.windows_evaluated += 1;
        if n_present <= MAX_SLICED_CLAUSES && (required >= 2 || (count_matches && pruning)) {
            return self.accum_window_masked(
                base_doc,
                win_end,
                live_mask,
                out_mask,
                out_scores,
                required,
                count_matches,
            );
        }

        // 3. Essential clauses generate the candidate set.
        let mut candidates = SelectionMask::new_empty();
        for i in 0..n_clauses {
            if !self.essential[i] {
                continue;
            }
            self.stats.essential_clauses_eval += 1;
            let buf = &mut self.bufs[i];
            buf.len = self.clauses[i].collect_window(
                base_doc,
                win_end,
                live_mask,
                &mut buf.docs,
                &mut buf.tfs,
            );
            for &rel in &buf.docs.0[..buf.len] {
                candidates.set(rel as usize);
            }
        }
        if candidates.is_empty() {
            return 0;
        }

        // 4. Canonical-order scoring (accumulated straight into the caller buffer) and, for
        //    `msm > 1`, exact clause counting.
        let mut counts = if self.msm > 1 {
            Some([0_u16; MICRO_BATCH_DOCS])
        } else {
            None
        };
        let wide = self.use_wide_sum();
        for i in 0..n_clauses {
            if !self.present[i] {
                continue;
            }
            let buf_idx = if self.essential[i] { i } else { n_clauses + i };
            if !self.essential[i] {
                self.stats.non_essential_clauses_eval += 1;
                let buf = &mut self.bufs[buf_idx];
                buf.len = self.clauses[i].collect_window(
                    base_doc,
                    win_end,
                    &candidates,
                    &mut buf.docs,
                    &mut buf.tfs,
                );
            }
            let c = &self.clauses[i];
            let buf = &self.bufs[buf_idx];
            if buf.len == 0 {
                continue;
            }
            if let Some(counts) = counts.as_mut() {
                for &rel in &buf.docs.0[..buf.len] {
                    counts[rel as usize] += 1;
                }
            }
            let owned;
            let norms = match full_window_norms(c.norms, base_doc) {
                Some(norms) => norms,
                None => {
                    owned = window_norms(c.norms, base_doc);
                    &owned
                }
            };
            match self.wide.as_deref_mut().filter(|_| wide) {
                Some(acc) => c.scorer.score_window_1024_masked_accum_f64(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    acc,
                ),
                None => c.scorer.score_window_1024_masked_accum_into(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    out_scores,
                ),
            }
        }
        if wide {
            self.drain_wide(&candidates, out_scores);
        }

        // Candidates below `msm` keep no score so the caller buffer stays zero outside
        // `out_mask`.
        match counts {
            Some(counts) => {
                let required = self.msm as u16;
                let mut matched = 0_u32;
                candidates.for_each_active(|rel| {
                    if counts[rel as usize] >= required {
                        out_mask.set(rel as usize);
                        matched += 1;
                    } else {
                        out_scores[rel as usize] = 0.0;
                    }
                });
                matched
            }
            None => {
                *out_mask = candidates;
                candidates.count_ones()
            }
        }
    }

    fn advance_window(&mut self, target_base_doc: u32) -> Option<u32> {
        let mut base = crate::scorer::align_window_base(target_base_doc);
        while base < self.max_doc {
            let last = base.saturating_add(MICRO_BATCH_DOCS as u32 - 1);
            let mut has = 0_usize;
            for i in 0..self.clauses.len() {
                if self.clause_has_postings(i, base, last) {
                    has += 1;
                }
            }
            if has >= self.msm {
                return Some(base);
            }
            base = base.checked_add(MICRO_BATCH_DOCS as u32)?;
        }
        None
    }
}

impl TopKWindowScorer for MaxScoreBulkScorer<'_> {
    fn build_bounds(
        &self,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Option<WindowBounds>> {
        self.compute_bounds(cancel)
    }

    fn install_bounds(&mut self, bounds: Arc<WindowBounds>) {
        self.table = Some(bounds);
    }

    fn driver_set_exact_count(&mut self, exact: bool) {
        self.exact_count = exact;
    }

    fn driver_take_uncounted(&mut self) -> u32 {
        std::mem::take(&mut self.uncounted)
    }

    fn driver_take_pruned(&mut self) -> bool {
        self.take_pruned()
    }

    fn driver_take_error(&mut self) -> Option<QuorixError> {
        self.take_error()
    }

    fn driver_note_skipped(&mut self, windows: u64) {
        self.stats.windows_skipped += windows;
    }

    fn driver_stats(&self) -> MaxScoreStats {
        self.stats()
    }

    fn output_boost(&self) -> Option<f32> {
        ((self.boost - 1.0).abs() > f32::EPSILON).then_some(self.boost)
    }
}

/// Window scorer driven by [`drive_top_k`].
pub(crate) trait TopKWindowScorer: BulkAccumScorer {
    /// Bounds of every window, or `None` when they are not materialized for this segment.
    fn build_bounds(
        &self,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Option<WindowBounds>>;
    /// Installs the table so `accum_window` reuses it instead of re-reading impact metadata.
    fn install_bounds(&mut self, bounds: Arc<WindowBounds>);
    /// Sets whether every matching document of the following windows must be counted. Documents
    /// that cannot compete are then left unscored but reported by [`Self::driver_take_uncounted`]
    /// instead of being dropped.
    fn driver_set_exact_count(&mut self, exact: bool);
    /// Returns (and clears) the matching documents of the last window that were counted but not
    /// placed in the output mask.
    fn driver_take_uncounted(&mut self) -> u32;
    /// Returns (and clears) whether the last window dropped potentially matching documents.
    fn driver_take_pruned(&mut self) -> bool;
    /// First deferred cursor error.
    fn driver_take_error(&mut self) -> Option<QuorixError>;
    /// Counts `windows` skipped by the driver without calling `accum_window`.
    fn driver_note_skipped(&mut self, windows: u64);
    /// Telemetry snapshot with block counters refreshed.
    fn driver_stats(&self) -> MaxScoreStats;
    /// Factor the driver applies to the accumulated scores, `None` when `accum_window` already
    /// applied it.
    fn output_boost(&self) -> Option<f32>;
}

/// Source of fresh scorers over new cursors, used to sweep windows after seeding.
pub(crate) type ReopenScorer<'r, S> = &'r mut dyn FnMut() -> QuorixResult<S>;

struct DriveCtx<'c> {
    segment_index: usize,
    max_doc: u32,
    cancel: Option<&'c CancellationToken>,
    shared: Option<&'c CompetitivePruningState>,
}

struct WindowScratch {
    out_mask: SelectionMask,
    scores: ScoreBuffer,
}

/// Minimum score a window starting at `base_doc` must exceed, from the local heap and, when
/// present, the threshold shared across segments. Both are valid for any visiting order.
fn window_min_score(collector: &TopKCollector, ctx: &DriveCtx<'_>, base_doc: u32) -> f32 {
    let local = collector.window_min_competitive_score(ctx.segment_index, base_doc);
    let shared = ctx
        .shared
        .and_then(CompetitivePruningState::min_competitive_bound)
        .map_or(0.0, |bound| bound.min_score_for(base_doc));
    local.max(shared)
}

/// Scores one window and feeds its matches to `collector`.
fn eval_window<S: TopKWindowScorer>(
    scorer: &mut S,
    base_doc: u32,
    live_docs: &EffectiveLiveDocs<'_>,
    collector: &mut TopKCollector,
    ctx: &DriveCtx<'_>,
    scratch: &mut WindowScratch,
) -> QuorixResult<()> {
    let mut live_mask = SelectionMask::new_empty();
    let active = live_mask.fill_from_effective_live_docs(live_docs, base_doc);
    if active == 0 {
        return Ok(());
    }
    live_mask.and_assign(&valid_tail_mask(valid_docs_in_window(
        base_doc,
        ctx.max_doc,
    )));
    // While the total is still being counted, a window is never skipped: documents that cannot
    // enter the top-k are counted but left unscored.
    let counting = collector.must_count_matches()
        && !ctx
            .shared
            .is_some_and(CompetitivePruningState::total_exceeds_cap);
    let min_score = if counting {
        collector.window_scoring_floor(ctx.segment_index, base_doc)
    } else {
        window_min_score(collector, ctx, base_doc)
    };
    scorer.driver_set_exact_count(counting);
    scorer.accum_window(
        base_doc,
        &live_mask,
        &mut scratch.out_mask,
        &mut scratch.scores.0,
        min_score,
    );
    let uncounted = scorer.driver_take_uncounted();
    if scorer.driver_take_pruned() {
        collector.note_skipped_hits();
    }
    if let Some(err) = scorer.driver_take_error() {
        return Err(err);
    }
    if uncounted > 0 {
        collector.add_uncollected_hits(u64::from(uncounted));
        if let Some(shared) = ctx.shared {
            shared.record_hits(u64::from(uncounted));
        }
    }
    if scratch.out_mask.is_empty() {
        return Ok(());
    }
    if let Some(boost) = scorer.output_boost() {
        scratch.scores.scale_masked(&scratch.out_mask, boost);
    }
    collector.collect_window(
        ctx.segment_index,
        base_doc,
        &scratch.out_mask,
        &scratch.scores.0,
    );
    if let Some(shared) = ctx.shared {
        shared.record_hits(u64::from(scratch.out_mask.count_ones()));
        if let Some((score, seg, doc)) = collector.heap_bottom_hit() {
            shared.publish_bottom(score, seg, doc);
        }
    }
    let scores = &mut scratch.scores.0;
    scratch
        .out_mask
        .for_each_active(|rel| scores[rel as usize] = 0.0);
    Ok(())
}

/// Whether the collector can ever raise a minimum competitive score, so per-window bounds can
/// skip windows: never for `k == 0` or an accurate total, where the table would only duplicate
/// the bounds the scorer computes per window.
fn bounds_can_prune(k: usize, track: TrackTotalHits) -> bool {
    k > 0 && !matches!(track, TrackTotalHits::Accurate)
}

/// Whether scoring the highest-bound windows first can fill a heap of `k` hits, which is what
/// makes the seed windows set a threshold before the doc-order sweep.
fn seeding_can_fill_heap(k: usize) -> bool {
    k <= SEED_WINDOWS * MICRO_BATCH_DOCS
}

/// Window indices to score first: the `SEED_WINDOWS` highest bounds (ties: lower doc first),
/// returned in ascending doc order because posting cursors only move forward.
fn pick_seed_windows(bounds: &WindowBounds) -> Vec<usize> {
    let mut ranked: Vec<(f64, usize)> = bounds
        .window_ub
        .iter()
        .enumerate()
        .filter_map(|(w, ub)| ub.map(|ub| (ub, w)))
        .collect();
    let by_rank = |a: &(f64, usize), b: &(f64, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if ranked.len() > SEED_WINDOWS {
        ranked.select_nth_unstable_by(SEED_WINDOWS - 1, by_rank);
        ranked.truncate(SEED_WINDOWS);
    }
    let mut windows: Vec<usize> = ranked.into_iter().map(|(_, w)| w).collect();
    windows.sort_unstable();
    windows
}

/// Drives `scorer` over one segment, feeding `collector`.
///
/// Without a proven total (or without `reopen`) windows are visited in ascending doc order. With
/// a proven total the highest-bound windows are scored first on `scorer`, then `reopen` supplies
/// a scorer over fresh cursors for the doc-order sweep that skips the seed windows and every
/// window whose bound cannot enter the top-k.
fn drive_top_k<S: TopKWindowScorer>(
    mut scorer: S,
    reopen: Option<ReopenScorer<'_, S>>,
    live_docs: &EffectiveLiveDocs<'_>,
    collector: &mut TopKCollector,
    ctx: &DriveCtx<'_>,
) -> QuorixResult<MaxScoreStats> {
    let mut scratch = WindowScratch {
        out_mask: SelectionMask::new_empty(),
        scores: ScoreBuffer::new(),
    };
    let prunable = bounds_can_prune(
        collector.threshold().k(),
        collector.threshold().track_total_hits(),
    );
    let table = if prunable {
        scorer.build_bounds(ctx.cancel)?
    } else {
        None
    };
    let Some(bounds) = table.map(Arc::new) else {
        let mut next = 0_u32;
        while let Some(base) = scorer.advance_window(next) {
            if let Some(tok) = ctx.cancel {
                tok.check()?;
            }
            eval_window(&mut scorer, base, live_docs, collector, ctx, &mut scratch)?;
            next = match base.checked_add(MICRO_BATCH_DOCS as u32) {
                Some(n) => n,
                None => break,
            };
        }
        if let Some(err) = scorer.driver_take_error() {
            return Err(err);
        }
        return Ok(scorer.driver_stats());
    };
    scorer.install_bounds(Arc::clone(&bounds));
    let windows = bounds.windows();

    let mut seeded: Vec<usize> = Vec::new();
    let mut seed_stats: Option<MaxScoreStats> = None;
    if let Some(reopen) = reopen
        && collector.threshold().total_proven()
        && collector.threshold().k() > 0
        && seeding_can_fill_heap(collector.threshold().k())
        && windows >= SEED_MIN_WINDOWS
    {
        seeded = pick_seed_windows(&bounds);
        for &w in &seeded {
            if let Some(tok) = ctx.cancel {
                tok.check()?;
            }
            let base = (w * MICRO_BATCH_DOCS) as u32;
            let min = window_min_score(collector, ctx, base);
            if min > 0.0 && bounds.window_ub[w].is_some_and(|ub| ub <= f64::from(min)) {
                scorer.driver_note_skipped(1);
                collector.note_skipped_hits();
                continue;
            }
            eval_window(&mut scorer, base, live_docs, collector, ctx, &mut scratch)?;
        }
        seed_stats = Some(scorer.driver_stats());
        scorer = reopen()?;
        scorer.install_bounds(Arc::clone(&bounds));
    }

    // Largest bound among the windows the sweep still has to visit, from each window on.
    let mut suffix_max = vec![f64::NEG_INFINITY; windows + 1];
    for w in (0..windows).rev() {
        suffix_max[w] = suffix_max[w + 1];
        if let Some(ub) = bounds.window_ub[w]
            && seeded.binary_search(&w).is_err()
        {
            suffix_max[w] = suffix_max[w].max(ub);
        }
    }
    for w in 0..windows {
        if seeded.binary_search(&w).is_ok() {
            continue;
        }
        let Some(ub) = bounds.window_ub[w] else {
            continue;
        };
        if let Some(tok) = ctx.cancel {
            tok.check()?;
        }
        let base = (w * MICRO_BATCH_DOCS) as u32;
        let min = window_min_score(collector, ctx, base);
        if min > 0.0 {
            let min = f64::from(min);
            if suffix_max[w] <= min {
                let remaining = (w..windows)
                    .filter(|&r| bounds.window_ub[r].is_some() && seeded.binary_search(&r).is_err())
                    .count();
                scorer.driver_note_skipped(remaining as u64);
                collector.note_skipped_hits();
                break;
            }
            if ub <= min {
                scorer.driver_note_skipped(1);
                collector.note_skipped_hits();
                continue;
            }
        }
        eval_window(&mut scorer, base, live_docs, collector, ctx, &mut scratch)?;
    }
    if let Some(err) = scorer.driver_take_error() {
        return Err(err);
    }
    let mut stats = scorer.driver_stats();
    if let Some(mut carried) = seed_stats {
        carried.merge(&stats);
        carried.total_blocks = stats.total_blocks;
        carried.blocks_skipped = carried.total_blocks.saturating_sub(carried.decoded_blocks);
        stats = carried;
    }
    Ok(stats)
}

/// Runs MaxScore over one segment in 1024-doc windows, feeding `collector` (`min_score` is read
/// from the collector per window; only the collector tightens it).
#[allow(clippy::too_many_arguments)]
pub fn execute_max_score_disjunction(
    clauses: Vec<MaxScoreClause<'_>>,
    minimum_should_match: usize,
    boost: f32,
    segment_index: usize,
    max_doc: u32,
    live_docs: &EffectiveLiveDocs<'_>,
    collector: &mut TopKCollector,
) -> QuorixResult<MaxScoreStats> {
    execute_max_score_disjunction_cancellable(
        clauses,
        minimum_should_match,
        boost,
        segment_index,
        max_doc,
        live_docs,
        collector,
        None,
    )
}

/// Cancellable variant of [`execute_max_score_disjunction`], polling `cancel` at every 1024-doc
/// micro-batch boundary.
#[allow(clippy::too_many_arguments)]
pub fn execute_max_score_disjunction_cancellable(
    clauses: Vec<MaxScoreClause<'_>>,
    minimum_should_match: usize,
    boost: f32,
    segment_index: usize,
    max_doc: u32,
    live_docs: &EffectiveLiveDocs<'_>,
    collector: &mut TopKCollector,
    cancel: Option<&CancellationToken>,
) -> QuorixResult<MaxScoreStats> {
    execute_max_score_disjunction_shared(
        clauses,
        None,
        minimum_should_match,
        boost,
        segment_index,
        max_doc,
        live_docs,
        collector,
        cancel,
        None,
    )
}

/// MaxScore driver with the pieces only the shard executor provides: `reopen` returns clauses
/// over fresh cursors (enabling best-first seeding once the collector's total is proven) and
/// `shared` is the threshold shared with the other segments of the query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_max_score_disjunction_shared<'a>(
    clauses: Vec<MaxScoreClause<'a>>,
    reopen: Option<&mut dyn FnMut() -> QuorixResult<Vec<MaxScoreClause<'a>>>>,
    minimum_should_match: usize,
    boost: f32,
    segment_index: usize,
    max_doc: u32,
    live_docs: &EffectiveLiveDocs<'_>,
    collector: &mut TopKCollector,
    cancel: Option<&CancellationToken>,
    shared: Option<&CompetitivePruningState>,
) -> QuorixResult<MaxScoreStats> {
    let scorer = MaxScoreBulkScorer::new(clauses, minimum_should_match, boost, max_doc);
    let mut reopen_scorer = reopen.map(|open| {
        move || -> QuorixResult<MaxScoreBulkScorer<'a>> {
            Ok(MaxScoreBulkScorer::new(
                open()?,
                minimum_should_match,
                boost,
                max_doc,
            ))
        }
    });
    let ctx = DriveCtx {
        segment_index,
        max_doc,
        cancel,
        shared,
    };
    drive_top_k(
        scorer,
        reopen_scorer
            .as_mut()
            .map(|f| f as ReopenScorer<'_, MaxScoreBulkScorer<'a>>),
        live_docs,
        collector,
        &ctx,
    )
}

/// Sound upper bound on a DisMax score over a subset of fields with bounds `bounds`
/// (`(field_bound, field_idx)`).
///
/// For 0, 1, or 2 fields (or any field count when `tie_breaker == 0.0`), the bound is computed
/// directly in `f32` matching `eval_dis_max_window`'s exact formula so tied windows are skipped
/// with zero multiplicative slack. For 3+ fields with `tie_breaker > 0.0`, [`sum_bound_slack`] (scaled with
/// the field count) is applied in `f64` to cover non-associative `other_scores` accumulation order.
#[inline]
fn dismax_subset_upper_bound(bounds: &[(f32, usize)], tie_breaker: f32, boost: f32) -> f64 {
    if bounds.is_empty() {
        return 0.0;
    }
    if !tie_breaker.is_finite()
        || tie_breaker < 0.0
        || !boost.is_finite()
        || boost < 0.0
        || bounds.iter().any(|&(b, _)| !b.is_finite() || b < 0.0)
    {
        return f64::INFINITY;
    }
    if tie_breaker == 0.0 {
        let max_b = bounds.iter().fold(0.0_f32, |acc, &(b, _)| acc.max(b));
        return f64::from(max_b * boost);
    }
    if bounds.len() == 1 {
        return f64::from(bounds[0].0 * boost);
    }
    if bounds.len() == 2 {
        let a = bounds[0].0;
        let b = bounds[1].0;
        // Check both max choices so the bound stays sound even when tie_breaker > 1.0.
        let u0 = (a + tie_breaker * b) * boost;
        let u1 = (b + tie_breaker * a) * boost;
        return f64::from(u0.max(u1));
    }
    let tb = f64::from(tie_breaker);
    let b_f64 = f64::from(boost);
    let total: f64 = bounds.iter().map(|&(b, _)| f64::from(b)).sum();
    let mut best = 0.0_f64;
    for &(max_b, _) in bounds {
        let mb = f64::from(max_b);
        best = best.max((mb + tb * (total - mb)) * b_f64);
    }
    best * sum_bound_slack(bounds.len())
}

/// Score bound of a field sub-disjunction from its clause bounds (`0.0` where absent): the
/// canonical-order sum (`f64`, narrowed once) scaled by the field boost, `None` when fewer than `msm` clauses
/// have a posting in the window and `INFINITY` when a bound is invalid.
fn field_bound(clause_bounds: &[f32], present: &[bool], msm: usize, boost: f32) -> Option<f32> {
    let present_count = present.iter().filter(|&&p| p).count();
    if present_count < msm {
        return None;
    }
    let mut sum = 0.0_f64;
    for &b in clause_bounds {
        if !b.is_finite() || b < 0.0 {
            return Some(f32::INFINITY);
        }
        sum += f64::from(b);
    }
    let sum = sum as f32;
    Some(scale_upper_bound_f32(sum, boost))
}

/// One field sub-disjunction inside a [`MaxScoreDisMaxScorer`].
pub struct DisMaxField<'a> {
    clauses: Vec<MaxScoreClause<'a>>,
    bufs: Vec<ClauseBuf>,
    clause_bounds: Vec<f32>,
    present: Vec<bool>,
    msm: usize,
    boost: f32,
    matched: SelectionMask,
    scores: ScoreBuffer,
    /// `f64` sums of the clause scores of a window that matches three or more clauses; all zero
    /// between windows. Present only for fields of three or more clauses.
    wide: Option<Box<[f64; MICRO_BATCH_DOCS]>>,
    has_field_match: bool,
}

impl std::fmt::Debug for DisMaxField<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DisMaxField")
            .field("clauses", &self.clauses.len())
            .field("msm", &self.msm)
            .finish_non_exhaustive()
    }
}

impl<'a> DisMaxField<'a> {
    /// Creates a field sub-disjunction in canonical clause order.
    #[must_use]
    pub fn new(clauses: Vec<MaxScoreClause<'a>>, msm: usize, boost: f32) -> Self {
        let n = clauses.len();
        Self {
            clauses,
            bufs: (0..n).map(|_| ClauseBuf::new()).collect(),
            clause_bounds: vec![0.0; n],
            present: vec![false; n],
            msm: msm.max(1),
            boost,
            matched: SelectionMask::new_empty(),
            scores: ScoreBuffer::new(),
            wide: (n >= 3).then(|| Box::new([0.0_f64; MICRO_BATCH_DOCS])),
            has_field_match: false,
        }
    }

    /// Whether this window sums three or more clause scores of the field.
    #[inline]
    fn use_wide_sum(&self) -> bool {
        self.wide.is_some() && self.present.iter().filter(|&&p| p).count() >= 3
    }

    /// Narrows the `f64` sums of the `docs` slots into `scores` and zeroes them.
    fn drain_wide(&mut self, docs: &SelectionMask) {
        if let Some(acc) = self.wide.as_deref_mut() {
            docs.for_each_active(|rel| {
                let slot = usize::from(rel);
                self.scores.0[slot] += acc[slot] as f32;
                acc[slot] = 0.0;
            });
        }
    }

    fn has_window_postings(&self, base_doc: u32, win_last: u32) -> bool {
        let mut count = 0_usize;
        for c in &self.clauses {
            let mut any = false;
            c.cursor
                .for_each_impact_in_range(base_doc, win_last, |_| any = true);
            if any {
                count += 1;
                if count >= self.msm {
                    return true;
                }
            }
        }
        false
    }

    fn window_bound(&mut self, base_doc: u32, win_last: u32) -> Option<f32> {
        let n = self.clauses.len();
        self.present.fill(false);
        self.clause_bounds.fill(0.0);
        for i in 0..n {
            if let Some(b) = clause_window_bound(&self.clauses[i], base_doc, win_last) {
                self.present[i] = true;
                self.clause_bounds[i] = b;
            }
        }
        field_bound(&self.clause_bounds, &self.present, self.msm, self.boost)
    }

    /// Like [`Self::window_bound`] from a precomputed table row covering this field's clauses.
    fn window_bound_from_row(&mut self, bounds: &[f32], present: &[bool]) -> Option<f32> {
        self.clause_bounds.copy_from_slice(bounds);
        self.present.copy_from_slice(present);
        field_bound(&self.clause_bounds, &self.present, self.msm, self.boost)
    }

    /// Score bounds of the clauses with a posting in the window, in canonical clause order.
    /// Only valid for fields of at most [`MAX_SLICED_CLAUSES`] clauses.
    fn present_bounds(&self, out: &mut [f32; MAX_SLICED_CLAUSES]) -> usize {
        let mut n = 0_usize;
        for (i, &present) in self.present.iter().enumerate() {
            if present {
                out[n] = self.clause_bounds[i];
                n += 1;
            }
        }
        n
    }

    /// Presence pass: collects the live documents of every clause with a posting in the window
    /// and adds them to `counter`.
    fn collect_presence_all(
        &mut self,
        base_doc: u32,
        win_end: u32,
        live_mask: &SelectionMask,
        counter: &mut SlicedCounter,
        is_essential: bool,
        stats: &mut MaxScoreStats,
    ) {
        for i in 0..self.clauses.len() {
            if !self.present[i] {
                continue;
            }
            if is_essential {
                stats.essential_clauses_eval += 1;
            } else {
                stats.non_essential_clauses_eval += 1;
            }
            let buf = &mut self.bufs[i];
            self.clauses[i].collect_presence(base_doc, win_end, live_mask, buf);
            counter.add(buf.mask.as_words());
        }
    }

    /// Scores the documents of `scored` (after [`Self::collect_presence_all`]) and leaves them
    /// as the field's matches.
    fn score_restricted(&mut self, base_doc: u32, scored: &SelectionMask) {
        self.matched = *scored;
        self.has_field_match = !scored.is_empty();
        if scored.is_empty() {
            return;
        }
        let wide = self.use_wide_sum();
        for i in 0..self.clauses.len() {
            if !self.present[i] {
                continue;
            }
            let buf = &mut self.bufs[i];
            self.clauses[i].restrict_window(base_doc, scored, buf);
            if buf.len == 0 {
                continue;
            }
            let owned;
            let norms = match full_window_norms(self.clauses[i].norms, base_doc) {
                Some(norms) => norms,
                None => {
                    owned = window_norms(self.clauses[i].norms, base_doc);
                    &owned
                }
            };
            match self.wide.as_deref_mut().filter(|_| wide) {
                Some(acc) => self.clauses[i].scorer.score_window_1024_masked_accum_f64(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    acc,
                ),
                None => self.clauses[i].scorer.score_window_1024_masked_accum(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    &mut self.scores,
                ),
            }
        }
        if wide {
            self.drain_wide(scored);
        }
        if (self.boost - 1.0).abs() > f32::EPSILON {
            self.scores.scale_masked(&self.matched, self.boost);
        }
    }

    fn eval_field(
        &mut self,
        base_doc: u32,
        win_end: u32,
        filter_mask: &SelectionMask,
        is_essential: bool,
        stats: &mut MaxScoreStats,
    ) -> bool {
        self.matched.clear_all();
        self.has_field_match = false;
        if filter_mask.is_empty() {
            return false;
        }
        let n = self.clauses.len();
        let mut candidates = SelectionMask::new_empty();
        let mut counts = if self.msm > 1 {
            Some([0_u16; MICRO_BATCH_DOCS])
        } else {
            None
        };
        let wide = self.use_wide_sum();
        for i in 0..n {
            if !self.present[i] {
                continue;
            }
            if is_essential {
                stats.essential_clauses_eval += 1;
            } else {
                stats.non_essential_clauses_eval += 1;
            }
            let buf = &mut self.bufs[i];
            buf.len = self.clauses[i].collect_window(
                base_doc,
                win_end,
                filter_mask,
                &mut buf.docs,
                &mut buf.tfs,
            );
            if buf.len == 0 {
                continue;
            }
            for &rel in &buf.docs.0[..buf.len] {
                let idx = rel as usize;
                candidates.set(idx);
                if let Some(ref mut c) = counts {
                    c[idx] += 1;
                }
            }
            let owned;
            let norms = match full_window_norms(self.clauses[i].norms, base_doc) {
                Some(norms) => norms,
                None => {
                    owned = window_norms(self.clauses[i].norms, base_doc);
                    &owned
                }
            };
            match self.wide.as_deref_mut().filter(|_| wide) {
                Some(acc) => self.clauses[i].scorer.score_window_1024_masked_accum_f64(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    acc,
                ),
                None => self.clauses[i].scorer.score_window_1024_masked_accum(
                    &buf.docs,
                    buf.len,
                    norms,
                    &buf.tfs[..buf.len],
                    &mut self.scores,
                ),
            }
        }
        if wide {
            self.drain_wide(&candidates);
        }
        if candidates.is_empty() {
            return false;
        }
        if let Some(counts) = counts {
            let required = self.msm as u16;
            candidates.for_each_active(|rel| {
                let idx = rel as usize;
                if counts[idx] >= required {
                    self.matched.set(idx);
                } else {
                    self.scores.0[idx] = 0.0;
                }
            });
        } else {
            self.matched = candidates;
        }
        if self.matched.is_empty() {
            return false;
        }
        if (self.boost - 1.0).abs() > f32::EPSILON {
            self.scores.scale_masked(&self.matched, self.boost);
        }
        self.has_field_match = true;
        true
    }
}

/// Windowed MaxScore-style top-K scorer for `DisMax(tie_breaker)` over term disjunctions.
///
/// Per 1024-doc window, computes each field's tight upper bound (canonical-order sum of its term
/// `max_score_upper_bound`s), partitions fields into non-essential and essential sets using the
/// DisMax bound `max_f (B_f + tie_breaker * sum_{g != f} B_g) * boost`, and skips the entire
/// window when no subset can beat `min_score`. Scores are combined in canonical field order to
/// stay bit-identical to `eval_dis_max_window`.
pub struct MaxScoreDisMaxScorer<'a> {
    fields: Vec<DisMaxField<'a>>,
    bounds: Vec<(f32, usize)>,
    max_buf: ScoreBuffer,
    /// Sum of the non-maximal field scores in `f64`, as Lucene sums them in a `double`.
    other_buf: Box<[f64; MICRO_BATCH_DOCS]>,
    tie_breaker: f32,
    boost: f32,
    max_doc: u32,
    /// First table slot of each field (fields' clauses laid out back to back).
    slot_offsets: Vec<usize>,
    table: Option<Arc<WindowBounds>>,
    stats: MaxScoreStats,
    pruned_last: bool,
    /// Every matching document of a window must be counted, even those that cannot compete.
    exact_count: bool,
    /// Matching documents of the last window that were counted but not scored.
    uncounted: u32,
    /// Every field is small enough for bit-sliced clause counting.
    mask_capable: bool,
    /// Per field: clauses a document needs in the field (see [`Self::field_requirements`]).
    field_required: Vec<usize>,
    field_counters: Vec<SlicedCounter>,
    field_scored: Vec<SelectionMask>,
    error: Option<QuorixError>,
}

/// `field_required` value of a field that cannot produce a competitive document.
const FIELD_DEAD: usize = usize::MAX;

impl std::fmt::Debug for MaxScoreDisMaxScorer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaxScoreDisMaxScorer")
            .field("fields", &self.fields.len())
            .field("tie_breaker", &self.tie_breaker)
            .field("max_doc", &self.max_doc)
            .finish_non_exhaustive()
    }
}

impl<'a> MaxScoreDisMaxScorer<'a> {
    /// Creates a DisMax scorer over canonical-order fields.
    #[must_use]
    pub fn new(fields: Vec<DisMaxField<'a>>, tie_breaker: f32, boost: f32, max_doc: u32) -> Self {
        let n = fields.len();
        let fields_mask_capable = fields.iter().all(|f| f.clauses.len() <= MAX_SLICED_CLAUSES);
        let mut slot_offsets = Vec::with_capacity(n);
        let mut next_slot = 0_usize;
        for f in &fields {
            slot_offsets.push(next_slot);
            next_slot += f.clauses.len();
        }
        Self {
            fields,
            bounds: Vec::with_capacity(n),
            max_buf: ScoreBuffer::new(),
            other_buf: Box::new([0.0; MICRO_BATCH_DOCS]),
            tie_breaker,
            boost,
            max_doc,
            slot_offsets,
            table: None,
            stats: MaxScoreStats::default(),
            pruned_last: false,
            exact_count: false,
            uncounted: 0,
            mask_capable: fields_mask_capable,
            field_required: vec![0; n],
            field_counters: vec![SlicedCounter::new(); n],
            field_scored: vec![SelectionMask::new_empty(); n],
            error: None,
        }
    }

    /// Telemetry snapshot with block counters refreshed.
    #[must_use]
    pub fn stats(&self) -> MaxScoreStats {
        let mut s = self.stats;
        s.total_blocks = self
            .fields
            .iter()
            .flat_map(|f| &f.clauses)
            .map(|c| c.cursor.total_blocks())
            .sum();
        s.decoded_blocks = self
            .fields
            .iter()
            .flat_map(|f| &f.clauses)
            .map(|c| c.cursor.decoded_block_count())
            .sum();
        s.blocks_skipped = s.total_blocks.saturating_sub(s.decoded_blocks);
        s
    }

    /// Returns (and clears) whether the last window skipped potentially matching documents.
    pub fn take_pruned(&mut self) -> bool {
        std::mem::take(&mut self.pruned_last)
    }

    /// Returns the first deferred cursor error.
    pub fn take_error(&mut self) -> Option<QuorixError> {
        if self.error.is_none() {
            self.error = self
                .fields
                .iter()
                .flat_map(|f| &f.clauses)
                .find_map(MaxScoreClause::deferred_error);
        }
        self.error.take()
    }

    /// Fills `field_required` with the clauses a document needs in each field to compete and
    /// returns whether that narrows the candidates.
    ///
    /// Without a tie breaker a document scores its best field, so it competes only through a
    /// field in which it matches `field_required` clauses (`FIELD_DEAD`: the field cannot reach
    /// the threshold). With a tie breaker the score also grows with the other fields, so a field
    /// is judged against the best case in which every other field reaches its full window
    /// bound, and a document must reach `field_required` clauses in every present field (`0`:
    /// no constraint). Fields without enough postings in the window are `FIELD_DEAD` without a
    /// tie breaker and unconstrained with one.
    fn field_requirements(&mut self, min_score: f32) -> bool {
        let tb = self.tie_breaker;
        let boost = self.boost;
        let min_f64 = f64::from(min_score);
        let mut required = std::mem::take(&mut self.field_required);
        let mut narrows = false;
        let mut others: Vec<(f32, usize)> = Vec::with_capacity(self.bounds.len());
        for (f, req) in required.iter_mut().enumerate() {
            let field = &self.fields[f];
            if !self.bounds.iter().any(|&(_, g)| g == f) {
                *req = if tb == 0.0 { FIELD_DEAD } else { 0 };
                continue;
            }
            let mut present_bounds = [0.0_f32; MAX_SLICED_CLAUSES];
            let n = field.present_bounds(&mut present_bounds);
            let field_boost = field.boost;
            if tb == 0.0 {
                let t = min_competitive_count(&present_bounds[..n], field.msm, |fold| {
                    let bound = scale_upper_bound_f32(fold, field_boost);
                    dismax_subset_upper_bound(&[(bound, f)], tb, boost) > min_f64
                });
                if t > n {
                    *req = FIELD_DEAD;
                } else {
                    *req = t;
                    narrows |= t >= 2;
                }
            } else {
                let bounds = &self.bounds;
                let mut competitive = |fold: f32| {
                    others.clear();
                    others.extend(bounds.iter().filter(|&&(_, g)| g != f).copied());
                    others.push((scale_upper_bound_f32(fold, field_boost), f));
                    dismax_subset_upper_bound(&others, tb, boost) > min_f64
                };
                let t = if competitive(0.0) {
                    0
                } else {
                    min_competitive_count(&present_bounds[..n], 1, &mut competitive)
                };
                *req = t;
                narrows |= t >= 1;
            }
        }
        self.field_required = required;
        narrows
    }

    /// Candidate generation and scoring of one window from per-field clause counts. Leaves each
    /// field's matches and scores for the canonical-order combination and returns the number of
    /// documents matching some field when matches must be counted (`0` otherwise).
    ///
    /// `hopeless` marks a window in which no document can compete: only the count is produced.
    fn eval_masked(
        &mut self,
        base_doc: u32,
        win_end: u32,
        live_mask: &SelectionMask,
        ne: usize,
        hopeless: bool,
    ) -> u32 {
        let count = self.exact_count;
        let tie_free = self.tie_breaker == 0.0;
        let mut counters = std::mem::take(&mut self.field_counters);
        let mut scored = std::mem::take(&mut self.field_scored);
        counters.fill(SlicedCounter::new());
        scored.fill(SelectionMask::new_empty());

        for (rank, &(_, f)) in self.bounds.iter().enumerate() {
            let alive = !hopeless && self.field_required[f] != FIELD_DEAD;
            if count || !tie_free || alive {
                self.fields[f].collect_presence_all(
                    base_doc,
                    win_end,
                    live_mask,
                    &mut counters[f],
                    rank >= ne,
                    &mut self.stats,
                );
            }
        }

        let mut words = [0_u64; MICRO_BATCH_WORDS];
        let mut match_all = [0_u64; MICRO_BATCH_WORDS];
        let mut match_essential = [0_u64; MICRO_BATCH_WORDS];
        let mut candidates = if tie_free {
            [0_u64; MICRO_BATCH_WORDS]
        } else {
            [u64::MAX; MICRO_BATCH_WORDS]
        };
        for (rank, &(_, f)) in self.bounds.iter().enumerate() {
            if count || !tie_free {
                counters[f].at_least(self.fields[f].msm, &mut words);
                for (i, &w) in words.iter().enumerate() {
                    match_all[i] |= w;
                    if rank >= ne {
                        match_essential[i] |= w;
                    }
                }
            }
            let required = self.field_required[f];
            if hopeless || (tie_free && required == FIELD_DEAD) {
                continue;
            }
            counters[f].at_least(required, &mut words);
            if tie_free {
                for (i, &w) in words.iter().enumerate() {
                    candidates[i] |= w;
                }
                scored[f] = SelectionMask::from_words(words);
            } else {
                for (i, &w) in words.iter().enumerate() {
                    candidates[i] &= w;
                }
            }
        }
        if hopeless {
            candidates = [0; MICRO_BATCH_WORDS];
        } else if !tie_free {
            for (c, &w) in candidates.iter_mut().zip(&match_essential) {
                *c &= w;
            }
        }
        let candidates = SelectionMask::from_words(candidates);
        if !candidates.is_empty() {
            if !tie_free {
                for &(_, f) in &self.bounds {
                    counters[f].at_least(self.fields[f].msm, &mut words);
                    let mut mask = SelectionMask::from_words(words);
                    mask.and_assign(&candidates);
                    scored[f] = mask;
                }
            }
            for (f, mask) in scored.iter().enumerate() {
                self.fields[f].score_restricted(base_doc, mask);
            }
        }
        self.field_counters = counters;
        self.field_scored = scored;
        if count {
            SelectionMask::from_words(match_all).count_ones()
        } else {
            0
        }
    }

    /// Computes every window's field bounds and DisMax score bound, or `None` when the table
    /// would exceed [`MAX_BOUND_SLOTS`].
    fn compute_bounds(
        &self,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Option<WindowBounds>> {
        let slots: usize = self.fields.iter().map(|f| f.clauses.len()).sum();
        let windows = window_count(self.max_doc);
        if slots == 0 || windows.saturating_mul(slots) > MAX_BOUND_SLOTS {
            return Ok(None);
        }
        let mut table = WindowBounds::with_capacity(slots, windows);
        let mut field_bounds: Vec<(f32, usize)> = Vec::with_capacity(self.fields.len());
        let field_tables = self
            .fields
            .iter()
            .map(|field| {
                field
                    .clauses
                    .iter()
                    .map(|c| c.window_bound_table(self.max_doc, cancel))
                    .collect::<QuorixResult<Vec<_>>>()
            })
            .collect::<QuorixResult<Vec<_>>>()?;
        for w in 0..windows {
            if w & 63 == 0
                && let Some(tok) = cancel
            {
                tok.check()?;
            }
            let base = (w * MICRO_BATCH_DOCS) as u32;
            let last = window_last(base, self.max_doc);
            field_bounds.clear();
            for (f, field) in self.fields.iter().enumerate() {
                let start = table.bounds.len();
                for (c, cached) in field.clauses.iter().zip(&field_tables[f]) {
                    let b = match cached {
                        Some(t) => Some(t[w]).filter(|&v| v != NO_BOUND),
                        None => clause_window_bound(c, base, last),
                    };
                    table.bounds.push(b.unwrap_or(0.0));
                    table.present.push(b.is_some());
                }
                if let Some(bound) = field_bound(
                    &table.bounds[start..],
                    &table.present[start..],
                    field.msm,
                    field.boost,
                ) {
                    field_bounds.push((bound, f));
                }
            }
            table.window_ub.push(if field_bounds.is_empty() {
                None
            } else {
                Some(dismax_subset_upper_bound(
                    &field_bounds,
                    self.tie_breaker,
                    self.boost,
                ))
            });
        }
        Ok(Some(table))
    }
}

impl BulkAccumScorer for MaxScoreDisMaxScorer<'_> {
    fn accum_window(
        &mut self,
        base_doc: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
        min_score: f32,
    ) -> u32 {
        out_mask.clear_all();
        self.pruned_last = false;
        self.uncounted = 0;
        if live_mask.is_empty() || base_doc >= self.max_doc {
            return 0;
        }
        let win_last = window_last(base_doc, self.max_doc);
        let win_end = win_last + 1;
        let n_fields = self.fields.len();

        // 1. Sound per-field window upper bounds (no posting block is decoded).
        self.bounds.clear();
        let row = self.table.as_deref().and_then(|t| t.row_for_base(base_doc));
        for f in 0..n_fields {
            self.fields[f].has_field_match = false;
            self.fields[f].matched.clear_all();
            let bound = match row {
                Some((row_bounds, row_present)) => {
                    let start = self.slot_offsets[f];
                    let end = start + self.fields[f].clauses.len();
                    self.fields[f]
                        .window_bound_from_row(&row_bounds[start..end], &row_present[start..end])
                }
                None => self.fields[f].window_bound(base_doc, win_last),
            };
            if let Some(b) = bound {
                self.bounds.push((b, f));
            }
        }
        if self.bounds.is_empty() {
            self.stats.windows_skipped += 1;
            return 0;
        }
        self.bounds
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        // 2. Full-window skip and non-essential field prefix partition. While matches must be
        //    counted, a window is never skipped: documents that cannot compete are counted but
        //    left unscored.
        let count_matches = self.exact_count;
        let mut pruning = min_score > 0.0;
        if pruning && count_matches && !self.mask_capable {
            pruning = false;
        }
        let mut ne = 0_usize;
        let mut hopeless = false;
        if pruning {
            let min_f64 = f64::from(min_score);
            if dismax_subset_upper_bound(&self.bounds, self.tie_breaker, self.boost) <= min_f64 {
                if !count_matches {
                    self.stats.windows_skipped += 1;
                    self.pruned_last = true;
                    return 0;
                }
                hopeless = true;
            } else {
                let n_present = self.bounds.len();
                for k in 0..n_present {
                    if k + 1 == n_present {
                        break;
                    }
                    if dismax_subset_upper_bound(&self.bounds[..=k], self.tie_breaker, self.boost)
                        <= min_f64
                    {
                        ne = k + 1;
                    } else {
                        break;
                    }
                }
            }
        }
        self.pruned_last = !count_matches && ne > 0;

        // 3. Fields generate the candidate set. With bit-sliced clause counts a document must
        //    also match the number of clauses it needs to compete; that is only worth the
        //    presence pass when it narrows the candidates or when matches must be counted.
        self.stats.windows_evaluated += 1;
        let mut matched_all = 0_u32;
        let masked = pruning
            && self.mask_capable
            && (hopeless || self.field_requirements(min_score) || count_matches);
        if masked {
            self.pruned_last = !count_matches;
            matched_all = self.eval_masked(base_doc, win_end, live_mask, ne, hopeless);
        } else {
            let mut candidates = SelectionMask::new_empty();
            for &(_, f) in &self.bounds[ne..] {
                if self.fields[f].eval_field(base_doc, win_end, live_mask, true, &mut self.stats) {
                    candidates.or_assign(&self.fields[f].matched);
                }
            }
            if candidates.is_empty() {
                return 0;
            }

            // 4. When tie_breaker > 0, probe non-essential fields solely at surviving
            //    candidates. When tie_breaker == 0, non-essential fields cannot beat min_score
            //    or add tie score.
            if self.tie_breaker != 0.0 {
                for &(_, f) in &self.bounds[..ne] {
                    self.fields[f].eval_field(
                        base_doc,
                        win_end,
                        &candidates,
                        false,
                        &mut self.stats,
                    );
                }
            }
        }
        let use_tb = self.tie_breaker != 0.0;

        // 5. Canonical field-order DisMax combination matching `eval_dis_max_window` bit-for-bit.
        let tb = self.tie_breaker;
        let boost = self.boost;
        let mut seen = SelectionMask::new_empty();
        for f in 0..n_fields {
            let field = &mut self.fields[f];
            if !field.has_field_match {
                continue;
            }
            let f_scores = &mut field.scores;
            if seen.is_empty() {
                field.matched.for_each_active(|rel| {
                    let idx = rel as usize;
                    self.max_buf.0[idx] = f_scores.0[idx];
                    f_scores.0[idx] = 0.0;
                });
            } else if use_tb {
                field.matched.for_each_active(|rel| {
                    let idx = rel as usize;
                    let s = f_scores.0[idx];
                    f_scores.0[idx] = 0.0;
                    if !seen.is_set(idx) {
                        self.max_buf.0[idx] = s;
                    } else if s > self.max_buf.0[idx] {
                        self.other_buf[idx] += f64::from(self.max_buf.0[idx]);
                        self.max_buf.0[idx] = s;
                    } else {
                        self.other_buf[idx] += f64::from(s);
                    }
                });
            } else {
                field.matched.for_each_active(|rel| {
                    let idx = rel as usize;
                    let s = f_scores.0[idx];
                    f_scores.0[idx] = 0.0;
                    if !seen.is_set(idx) || s > self.max_buf.0[idx] {
                        self.max_buf.0[idx] = s;
                    }
                });
            }
            seen.or_assign(&field.matched);
            field.matched.clear_all();
            field.has_field_match = false;
        }
        if use_tb {
            seen.for_each_active(|rel| {
                let idx = rel as usize;
                let combined =
                    (f64::from(self.max_buf.0[idx]) + f64::from(tb) * self.other_buf[idx]) as f32;
                out_scores[idx] += combined * boost;
                self.max_buf.0[idx] = 0.0;
                self.other_buf[idx] = 0.0;
            });
        } else {
            seen.for_each_active(|rel| {
                let idx = rel as usize;
                out_scores[idx] += self.max_buf.0[idx] * boost;
                self.max_buf.0[idx] = 0.0;
            });
        }
        *out_mask = seen;
        let scored = seen.count_ones();
        self.uncounted = matched_all.saturating_sub(scored);
        scored
    }

    fn advance_window(&mut self, target_base_doc: u32) -> Option<u32> {
        let mut base = crate::scorer::align_window_base(target_base_doc);
        while base < self.max_doc {
            let last = base.saturating_add(MICRO_BATCH_DOCS as u32 - 1);
            if self
                .fields
                .iter()
                .any(|f| f.has_window_postings(base, last))
            {
                return Some(base);
            }
            base = base.checked_add(MICRO_BATCH_DOCS as u32)?;
        }
        None
    }
}

impl TopKWindowScorer for MaxScoreDisMaxScorer<'_> {
    fn build_bounds(
        &self,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Option<WindowBounds>> {
        self.compute_bounds(cancel)
    }

    fn install_bounds(&mut self, bounds: Arc<WindowBounds>) {
        self.table = Some(bounds);
    }

    fn driver_set_exact_count(&mut self, exact: bool) {
        self.exact_count = exact;
    }

    fn driver_take_uncounted(&mut self) -> u32 {
        std::mem::take(&mut self.uncounted)
    }

    fn driver_take_pruned(&mut self) -> bool {
        self.take_pruned()
    }

    fn driver_take_error(&mut self) -> Option<QuorixError> {
        self.take_error()
    }

    fn driver_note_skipped(&mut self, windows: u64) {
        self.stats.windows_skipped += windows;
    }

    fn driver_stats(&self) -> MaxScoreStats {
        self.stats()
    }

    fn output_boost(&self) -> Option<f32> {
        None
    }
}

/// Runs [`MaxScoreDisMaxScorer`] over one segment in 1024-doc windows, polling `cancel` at every
/// micro-batch boundary.
#[allow(clippy::too_many_arguments)]
pub fn execute_max_score_dismax_cancellable(
    fields: Vec<DisMaxField<'_>>,
    tie_breaker: f32,
    boost: f32,
    segment_index: usize,
    max_doc: u32,
    live_docs: &EffectiveLiveDocs<'_>,
    collector: &mut TopKCollector,
    cancel: Option<&CancellationToken>,
) -> QuorixResult<MaxScoreStats> {
    execute_max_score_dismax_shared(
        fields,
        None,
        tie_breaker,
        boost,
        segment_index,
        max_doc,
        live_docs,
        collector,
        cancel,
        None,
    )
}

/// DisMax driver with the pieces only the shard executor provides: `reopen` returns fields over
/// fresh cursors (enabling best-first seeding once the collector's total is proven) and
/// `shared` is the threshold shared with the other segments of the query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_max_score_dismax_shared<'a>(
    fields: Vec<DisMaxField<'a>>,
    reopen: Option<&mut dyn FnMut() -> QuorixResult<Vec<DisMaxField<'a>>>>,
    tie_breaker: f32,
    boost: f32,
    segment_index: usize,
    max_doc: u32,
    live_docs: &EffectiveLiveDocs<'_>,
    collector: &mut TopKCollector,
    cancel: Option<&CancellationToken>,
    shared: Option<&CompetitivePruningState>,
) -> QuorixResult<MaxScoreStats> {
    let scorer = MaxScoreDisMaxScorer::new(fields, tie_breaker, boost, max_doc);
    let mut reopen_scorer = reopen.map(|open| {
        move || -> QuorixResult<MaxScoreDisMaxScorer<'a>> {
            Ok(MaxScoreDisMaxScorer::new(
                open()?,
                tie_breaker,
                boost,
                max_doc,
            ))
        }
    });
    let ctx = DriveCtx {
        segment_index,
        max_doc,
        cancel,
        shared,
    };
    drive_top_k(
        scorer,
        reopen_scorer
            .as_mut()
            .map(|f| f as ReopenScorer<'_, MaxScoreDisMaxScorer<'a>>),
        live_docs,
        collector,
        &ctx,
    )
}

#[cfg(test)]
mod window_bound_tests {
    use super::*;

    fn table(window_ub: &[Option<f64>]) -> WindowBounds {
        WindowBounds {
            slots: 2,
            bounds: (0..window_ub.len() * 2).map(|i| i as f32).collect(),
            present: vec![true; window_ub.len() * 2],
            window_ub: window_ub.to_vec(),
        }
    }

    #[test]
    fn seed_windows_take_highest_bounds_with_lower_doc_first_on_ties() {
        let ub = [
            Some(1.0),
            Some(5.0),
            None,
            Some(5.0),
            Some(7.0),
            Some(5.0),
            Some(5.0),
            Some(2.0),
        ];
        assert_eq!(pick_seed_windows(&table(&ub)), vec![1, 3, 4, 5]);
        let few = [Some(1.0), None, Some(3.0)];
        assert_eq!(pick_seed_windows(&table(&few)), vec![0, 2]);
        assert!(pick_seed_windows(&table(&[None, None])).is_empty());
    }

    #[test]
    fn bounds_are_built_only_when_a_threshold_can_form() {
        assert!(bounds_can_prune(10, TrackTotalHits::Count(10_000)));
        assert!(!bounds_can_prune(10, TrackTotalHits::Accurate));
        assert!(!bounds_can_prune(0, TrackTotalHits::Count(10_000)));
    }

    #[test]
    fn seeding_requires_a_heap_the_seed_windows_can_fill() {
        let capacity = SEED_WINDOWS * MICRO_BATCH_DOCS;
        assert!(seeding_can_fill_heap(capacity));
        assert!(!seeding_can_fill_heap(capacity + 1));
        assert!(!seeding_can_fill_heap(10_000));
    }

    #[test]
    fn rows_are_addressed_by_window_start() {
        let t = table(&[Some(1.0), Some(2.0), Some(3.0)]);
        let (b, p) = t.row_for_base(1024).unwrap();
        assert_eq!(b, &[2.0, 3.0]);
        assert_eq!(p, &[true, true]);
        assert!(t.row_for_base(1).is_none());
        assert!(t.row_for_base(3 * 1024).is_none());
    }

    #[test]
    fn field_bound_needs_msm_present_clauses_and_flags_invalid_bounds() {
        assert_eq!(field_bound(&[1.0, 2.0], &[true, true], 1, 1.0), Some(3.0));
        assert_eq!(field_bound(&[1.0, 0.0], &[true, false], 1, 2.0), Some(2.0));
        assert_eq!(field_bound(&[1.0, 0.0], &[true, false], 2, 1.0), None);
        assert_eq!(
            field_bound(&[f32::NAN, 1.0], &[true, true], 1, 1.0),
            Some(f32::INFINITY)
        );
        assert_eq!(field_bound(&[-1.0], &[true], 1, 1.0), Some(f32::INFINITY));
    }

    #[test]
    fn full_window_norms_borrow_only_complete_windows() {
        let norms: Vec<u8> = (0..1500).map(|i| (i % 251) as u8).collect();
        let full = full_window_norms(Some(&norms), 0).unwrap();
        assert_eq!(full[..], norms[..1024]);
        assert!(full_window_norms(Some(&norms), 1024).is_none());
        assert!(full_window_norms(None, 0).is_none());
        let tail = window_norms(Some(&norms), 1024);
        assert_eq!(tail[..476], norms[1024..]);
        assert!(tail[476..].iter().all(|&b| b == OMITTED_NORM_BYTE));
    }

    #[test]
    fn window_counts_and_last_docs_clamp_to_max_doc() {
        assert_eq!(window_count(0), 0);
        assert_eq!(window_count(1), 1);
        assert_eq!(window_count(1024), 1);
        assert_eq!(window_count(1025), 2);
        assert_eq!(window_last(0, 1500), 1023);
        assert_eq!(window_last(1024, 1500), 1499);
        assert_eq!(window_last(u32::MAX - 10, u32::MAX), u32::MAX - 1);
    }
}

#[cfg(test)]
mod dismax_bound_tests {
    use super::*;

    #[test]
    fn dismax_subset_bound_covers_f32_accumulation_for_many_fields() {
        // Each tiny term is just above half an ULP of the running sum, so every f32 addition
        // rounds up and the accumulated score drifts above the exact sum by ~n * 2^-24.
        let tiny = f32::from_bits(0x3380_0000) * (1.0 + f32::EPSILON * 8.0);
        for n in [3_usize, 17, 100, 1000] {
            let mut bounds = vec![(1.0_f32, 0_usize)];
            bounds.extend((1..=n).map(|i| (tiny, i)));
            let mut acc = 1.0_f32;
            for _ in 0..n {
                acc += tiny;
            }
            let bound = dismax_subset_upper_bound(&bounds, 1.0, 1.0);
            assert!(
                bound >= f64::from(acc),
                "n={n} bound={bound} accumulated={acc}"
            );
        }
    }
}

#[cfg(test)]
mod bounds_cache_tests {
    use super::*;

    fn key(term: u8, scorer: u64) -> ClauseBoundsKey {
        ClauseBoundsKey {
            segment: SegmentUlid::from_bytes([7; 16]),
            field: "title".to_owned(),
            term: vec![term],
            scorer: [1, 2, 3, scorer],
        }
    }

    #[test]
    fn keys_separate_terms_and_scorer_parameters() {
        assert_eq!(key(1, 9), key(1, 9));
        assert_ne!(key(1, 9), key(2, 9));
        assert_ne!(key(1, 9), key(1, 10));
    }

    #[test]
    fn cache_restarts_instead_of_outgrowing_its_budget() {
        let mut cache = BoundsCache::default();
        let table: Arc<[f32]> = vec![0.0_f32; 1 << 20].into();
        let per_entry = table.len() * size_of::<f32>() + "title".len() + 1;
        let fit = BOUNDS_CACHE_BYTES / per_entry;
        for i in 0..fit {
            cache.insert(key(i as u8, 0), Arc::clone(&table));
        }
        assert_eq!(cache.entries.len(), fit);
        assert!(cache.bytes <= BOUNDS_CACHE_BYTES);
        cache.insert(key(200, 0), Arc::clone(&table));
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.bytes, per_entry);
        // Re-inserting a key does not grow the accounted size.
        cache.insert(key(200, 0), Arc::clone(&table));
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.bytes, per_entry);
    }

    #[test]
    fn absent_windows_are_marked_below_every_bound() {
        const { assert!(NO_BOUND < 0.0) };
    }
}

#[cfg(test)]
mod plan_cache_tests {
    use super::*;

    const RUN: WindowPlan = WindowPlan::Run {
        required: 2,
        ne: 1,
        n_present: 2,
        pruned: true,
    };

    #[test]
    fn identical_row_and_inputs_reuse_the_plan() {
        let mut cache = PlanCache::default();
        let bounds = [1.5_f32, 2.5];
        let present = [true, true];
        cache.store(Some((&bounds, &present)), 0.5, false, RUN);
        assert_eq!(cache.lookup(&bounds, &present, 0.5, false), Some(RUN));
    }

    #[test]
    fn any_changed_input_misses() {
        let mut cache = PlanCache::default();
        let bounds = [1.5_f32, 2.5];
        let present = [true, true];
        cache.store(Some((&bounds, &present)), 0.5, false, RUN);
        assert_eq!(cache.lookup(&[1.5, 2.75], &present, 0.5, false), None);
        assert_eq!(cache.lookup(&bounds, &[true, false], 0.5, false), None);
        assert_eq!(cache.lookup(&bounds, &present, 0.75, false), None);
        assert_eq!(cache.lookup(&bounds, &present, 0.5, true), None);
    }

    #[test]
    fn rows_are_compared_bitwise() {
        let mut cache = PlanCache::default();
        cache.store(Some((&[0.0], &[true])), 0.0, false, WindowPlan::TooFew);
        assert_eq!(cache.lookup(&[-0.0], &[true], 0.0, false), None);
        assert_eq!(
            cache.lookup(&[0.0], &[true], 0.0, false),
            Some(WindowPlan::TooFew)
        );
    }

    #[test]
    fn a_window_without_a_row_drops_the_plan() {
        let mut cache = PlanCache::default();
        cache.store(Some((&[1.0], &[true])), 0.0, false, WindowPlan::Pruned);
        cache.store(None, 0.0, false, WindowPlan::Pruned);
        assert_eq!(cache.lookup(&[1.0], &[true], 0.0, false), None);
    }
}
