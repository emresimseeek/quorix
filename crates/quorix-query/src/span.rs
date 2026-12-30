//! OpenSearch 3.10.1 span query engine with Lucene 10 span BM25 scoring.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks). All segment access
//! flows through [`SegmentReader`] with `&SecurityContext`, so tombstones, DLS, and FLS are
//! enforced fail-closed at the storage boundary.
//!
//! # Span convention
//!
//! A [`Span`] is a half-open token-position range `[start, end)` exactly like Lucene's `Spans`
//! (`startPosition()` inclusive, `endPosition()` exclusive): a single term at position `p` is
//! `[p, p + 1)`. [`Span::width`] is the Lucene `Spans.width()` "slop distance": the total gap
//! between matched sub-spans (`0` for exact / leaf matches).
//!
//! Every [`SpanIterator`] yields spans in ascending `(start, end)` order per document. The same
//! span may come more than once, for example from two clauses of a `span_or`; each one counts.
//!
//! # Scoring
//!
//! Per matching document the sloppy span frequency is accumulated in `f32` as
//! `freq = sum(1.0 / (1.0 + span.width))` over every emitted span (the width of an unordered
//! near match is its whole extent, like Lucene `NearSpansUnordered.width()`; Lucene
//! `SpanScorer` / `Similarity.sloppyFreq`; exact matches contribute `1.0`). The document score is
//! the exact Lucene 10 BM25 form (`(k1 + 1)` numerator omitted):
//!
//! ```text
//! weight = boost * (sum_idf as f32)                 // sum over unique (field, term) leaves
//! score  = weight - weight / (1 + freq * inv[norm_byte])
//! idf    = (f32) ln(1 + (N - df + 0.5) / (df + 0.5)) // N/df shard-level when planned
//! ```
//!
//! `sum_idf` adds the `f32` idf values in `f64`. `inv` is the 256-entry
//! `1 / (k1 * ((1 - b) + b * dl / avgdl))` table in `f32` (see `bm25`) of the
//! scoring field (the field of the first leaf). Only the **root** boost multiplies the weight
//! (Lucene builds a single `SpanWeight` at the root; nested boosts are ignored for scoring).
//!
//! # Complexity
//!
//! `span_near` uses Lucene-style forward-only cursors (ordered: stretch/shrink; unordered: advance
//! the minimum-start cursor), so highly repetitive positions never cause quadratic blowup.
//! `span_not` / `span_containing` / `span_within` use sorted prefix/suffix extrema plus binary
//! search (`O(n log n)`).

use std::collections::{HashMap, HashSet};

use hashbrown::HashMap as FastHashMap;
use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    CancellationToken, CircuitBreakerRegistry, MemoryReservation, QuorixError, QuorixResult,
    SecurityContext,
};
use quorix_index::{
    PositionOccurrence, ScopedPositionsReader, ScopedTermDict, SegmentReader, TermMeta,
};

use crate::automaton::{
    RequestBytesGuard, compile_regexp, compile_wildcard,
    expand_fuzzy_terms_with_cancel_and_breakers,
};
use crate::batch::{Bm25NormLut, ScoreBuffer, SelectionMask};
use crate::bm25::{Bm25Params, OMITTED_NORM_BYTE, ShardFieldStats, compute_avgdl, compute_idf};
use crate::dsl::{Query, SpanQuery};
use crate::exec::{QueryExecutionStats, ShardStatsView, cache_term_stat};
use crate::phrase::{PhraseModel, expand_prefix_terms_with_cancel, score_phrase_bm25};

/// Expansion cap for `span_multi` `prefix` / `wildcard` / `regexp` (Lucene
/// `BooleanQuery.getMaxClauseCount()` parity).
pub const SPAN_MULTI_MAX_EXPANSIONS: usize = 1_024;

/// Shard-level term statistics cache shared with phrase scoring.
pub(crate) type TermStatCache = HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>;

// ============================================================================
// Spans & iterators
// ============================================================================

/// Half-open token-position span `[start, end)` with Lucene `width()` slop distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// Inclusive start position.
    pub start: u32,
    /// Exclusive end position (`> start`).
    pub end: u32,
    /// Total internal gap (`0` for exact matches).
    pub width: u32,
}

impl Span {
    /// Creates a span.
    #[inline]
    #[must_use]
    pub const fn new(start: u32, end: u32, width: u32) -> Self {
        Self { start, end, width }
    }
}

/// Composable span iterator yielding canonical ascending `(start, end)` spans for one document.
pub trait SpanIterator {
    /// Returns the next span or `None` when exhausted.
    fn next_span(&mut self) -> Option<Span>;
}

/// Sorts `spans` by `(start, end)`.
pub fn sort_spans(spans: &mut [Span]) {
    spans.sort_by_key(|s| (s.start, s.end));
}

/// Drains every remaining span of `iter` into a vector.
pub fn drain_spans(iter: &mut dyn SpanIterator) -> Vec<Span> {
    let mut out = Vec::new();
    while let Some(s) = iter.next_span() {
        out.push(s);
    }
    out
}

/// Accumulates the Lucene sloppy span frequency `sum(1 / (1 + width))`.
///
/// Returns `(matched_any, freq)`.
#[must_use]
pub fn accumulate_span_freq(iter: &mut dyn SpanIterator) -> (bool, f64) {
    let mut matched = false;
    let mut freq = 0.0_f32;
    while let Some(s) = iter.next_span() {
        matched = true;
        // Lucene adds a double to a float: every step is rounded.
        freq = (f64::from(freq) + 1.0 / (1.0 + f64::from(s.width))) as f32;
    }
    (matched, f64::from(freq))
}

/// Iterator over a sorted vector of spans.
#[derive(Debug, Clone, Default)]
pub struct VecSpanIterator {
    spans: Vec<Span>,
    idx: usize,
}

impl VecSpanIterator {
    /// Creates an iterator, sorting `spans` first.
    #[must_use]
    pub fn new(mut spans: Vec<Span>) -> Self {
        sort_spans(&mut spans);
        Self { spans, idx: 0 }
    }

    /// Creates an iterator assuming `spans` is already sorted.
    #[must_use]
    pub const fn from_sorted(spans: Vec<Span>) -> Self {
        Self { spans, idx: 0 }
    }
}

impl SpanIterator for VecSpanIterator {
    #[inline]
    fn next_span(&mut self) -> Option<Span> {
        let s = self.spans.get(self.idx).copied()?;
        self.idx += 1;
        Some(s)
    }
}

/// Converts sorted token positions into unit spans `[p, p + 1)`.
#[must_use]
pub fn term_spans(positions: &[u32]) -> Vec<Span> {
    let mut out: Vec<Span> = positions
        .iter()
        .map(|&p| Span::new(p, p.saturating_add(1), 0))
        .collect();
    sort_spans(&mut out);
    out
}

/// Sorted union of child span lists; a span of two lists comes twice.
#[must_use]
pub fn or_spans(children: Vec<Vec<Span>>) -> Vec<Span> {
    let mut out: Vec<Span> = children.into_iter().flatten().collect();
    sort_spans(&mut out);
    out
}

/// Keeps spans with `end <= max_end` (Lucene `SpanFirstQuery` / `SpanPositionRangeQuery[0, end)`).
#[must_use]
pub fn first_spans(spans: &[Span], max_end: u32) -> Vec<Span> {
    let mut out = Vec::new();
    for s in spans {
        if s.start >= max_end {
            // Sorted: every later span starts at or after `max_end` and so ends after it.
            break;
        }
        if s.end <= max_end {
            out.push(*s);
        }
    }
    out
}

/// Ordered `span_near`: clauses appear in order with non-overlapping spans and
/// `sum(gaps) <= slop`. Every span of the first clause gives at most one match, with the next
/// spans that fit behind it (Lucene `NearSpansOrdered`): two matches may end at the same place.
#[must_use]
pub fn near_ordered(subs: &[Vec<Span>], slop: u32) -> Vec<Span> {
    let k = subs.len();
    if k == 0 || subs.iter().any(Vec::is_empty) {
        return Vec::new();
    }
    if k == 1 {
        return subs[0].clone();
    }
    let mut idx = vec![0_usize; k];
    let mut out = Vec::new();
    'outer: loop {
        // Stretch: each clause must start at or after the previous clause's end.
        for i in 1..k {
            let prev_end = subs[i - 1][idx[i - 1]].end;
            while subs[i][idx[i]].start < prev_end {
                idx[i] += 1;
                if idx[i] >= subs[i].len() {
                    break 'outer;
                }
            }
        }
        let mut width = 0_u64;
        for i in 0..k - 1 {
            width += u64::from(subs[i + 1][idx[i + 1]].start - subs[i][idx[i]].end);
        }
        if width <= u64::from(slop) {
            out.push(Span::new(
                subs[0][idx[0]].start,
                subs[k - 1][idx[k - 1]].end,
                u32::try_from(width).unwrap_or(u32::MAX),
            ));
        }
        idx[0] += 1;
        if idx[0] >= subs[0].len() {
            break;
        }
    }
    out
}

/// Unordered `span_near`: one span per clause, `(max_end - min_start) - sum(len) <= slop`
/// (Lucene `NearSpansUnordered`). Two equal clauses may match the very same span.
#[must_use]
pub fn near_unordered(subs: &[Vec<Span>], slop: u32) -> Vec<Span> {
    let k = subs.len();
    if k == 0 || subs.iter().any(Vec::is_empty) {
        return Vec::new();
    }
    if k == 1 {
        return subs[0].clone();
    }
    let mut idx = vec![0_usize; k];
    let mut out = Vec::new();
    // The end of the window only grows, also when the clause that reached it moved on.
    let mut max_end = subs.iter().map(|sub| sub[0].end).max().unwrap_or(0);
    loop {
        let mut first = 0;
        let mut total_len = 0_i64;
        for (i, sub) in subs.iter().enumerate() {
            let (s, least) = (sub[idx[i]], subs[first][idx[first]]);
            if (s.start, s.end) < (least.start, least.end) {
                first = i;
            }
            total_len += i64::from(s.end - s.start);
        }
        let min_start = subs[first][idx[first]].start;
        if i64::from(max_end) - i64::from(min_start) - total_len <= i64::from(slop) {
            // Lucene `NearSpansUnordered.width()` is the whole extent of the window, not the
            // gap that `slop` limits, so a perfectly adjacent pair still scores as 1 / (1 + 2).
            out.push(Span::new(min_start, max_end, max_end - min_start));
        }
        idx[first] += 1;
        let Some(next) = subs[first].get(idx[first]) else {
            break;
        };
        max_end = max_end.max(next.end);
    }
    out
}

/// `span_not`: keeps `include` spans without an `exclude` span that overlaps them, their `pre`
/// positions before or their `post` positions after.
#[must_use]
pub fn not_spans(include: &[Span], exclude: &[Span], pre: u32, post: u32) -> Vec<Span> {
    let mut at = 0;
    include
        .iter()
        .filter(|inc| {
            while exclude
                .get(at)
                .is_some_and(|e| i64::from(e.end) <= i64::from(inc.start) - i64::from(pre))
            {
                at += 1;
            }
            exclude
                .get(at)
                .is_none_or(|e| i64::from(e.start) - i64::from(post) >= i64::from(inc.end))
        })
        .copied()
        .collect()
}

/// `span_containing`: emits `big` spans that contain a `little` span. Like Lucene, only the first
/// `little` span that does not start before the `big` one is looked at.
#[must_use]
pub fn containing_spans(little: &[Span], big: &[Span]) -> Vec<Span> {
    big.iter()
        .filter(|b| {
            let i = little.partition_point(|l| l.start < b.start);
            little.get(i).is_some_and(|l| l.end <= b.end)
        })
        .copied()
        .collect()
}

/// `span_within`: emits `little` spans enclosed by a `big` span. Like Lucene, only the first `big`
/// span that ends late enough is looked at.
#[must_use]
pub fn within_spans(little: &[Span], big: &[Span]) -> Vec<Span> {
    let mut at = 0;
    little
        .iter()
        .filter(|l| {
            while big.get(at).is_some_and(|b| b.end < l.end) {
                at += 1;
            }
            big.get(at).is_some_and(|b| b.start <= l.start)
        })
        .copied()
        .collect()
}

macro_rules! materialized_iter {
    ($(#[$m:meta])* $name:ident) => {
        $(#[$m])*
        #[derive(Debug, Clone, Default)]
        pub struct $name(VecSpanIterator);

        impl SpanIterator for $name {
            #[inline]
            fn next_span(&mut self) -> Option<Span> {
                self.0.next_span()
            }
        }
    };
}

materialized_iter!(
    /// Leaf iterator over a term's sorted positions.
    TermSpanIterator
);
materialized_iter!(
    /// `span_or` iterator.
    OrSpanIterator
);
materialized_iter!(
    /// `span_near` iterator.
    NearSpanIterator
);
materialized_iter!(
    /// `span_not` iterator.
    NotSpanIterator
);
materialized_iter!(
    /// `span_first` iterator.
    FirstSpanIterator
);
materialized_iter!(
    /// `span_containing` iterator.
    ContainingSpanIterator
);
materialized_iter!(
    /// `span_within` iterator.
    WithinSpanIterator
);

impl TermSpanIterator {
    /// Creates a leaf iterator from token `positions` (any order, duplicates allowed).
    #[must_use]
    pub fn new(positions: &[u32]) -> Self {
        Self(VecSpanIterator::from_sorted(term_spans(positions)))
    }
}

impl OrSpanIterator {
    /// Merges child iterators into their sorted union.
    #[must_use]
    pub fn new(mut children: Vec<Box<dyn SpanIterator>>) -> Self {
        let lists = children
            .iter_mut()
            .map(|c| drain_spans(c.as_mut()))
            .collect();
        Self(VecSpanIterator::from_sorted(or_spans(lists)))
    }
}

impl NearSpanIterator {
    /// Builds ordered (`in_order`) or unordered proximity matches over `children`.
    #[must_use]
    pub fn new(mut children: Vec<Box<dyn SpanIterator>>, slop: u32, in_order: bool) -> Self {
        let lists: Vec<Vec<Span>> = children
            .iter_mut()
            .map(|c| drain_spans(c.as_mut()))
            .collect();
        let spans = if in_order {
            near_ordered(&lists, slop)
        } else {
            near_unordered(&lists, slop)
        };
        Self(VecSpanIterator::from_sorted(spans))
    }
}

impl NotSpanIterator {
    /// Keeps the `include` spans that [`not_spans`] keeps.
    #[must_use]
    pub fn new(
        mut include: Box<dyn SpanIterator>,
        mut exclude: Box<dyn SpanIterator>,
        pre: u32,
        post: u32,
    ) -> Self {
        let inc = drain_spans(include.as_mut());
        let exc = drain_spans(exclude.as_mut());
        Self(VecSpanIterator::from_sorted(not_spans(
            &inc, &exc, pre, post,
        )))
    }
}

impl FirstSpanIterator {
    /// Keeps spans with `end <= max_end`.
    #[must_use]
    pub fn new(mut inner: Box<dyn SpanIterator>, max_end: u32) -> Self {
        let spans = drain_spans(inner.as_mut());
        Self(VecSpanIterator::from_sorted(first_spans(&spans, max_end)))
    }
}

impl ContainingSpanIterator {
    /// Emits `big` spans containing a `little` span.
    #[must_use]
    pub fn new(mut little: Box<dyn SpanIterator>, mut big: Box<dyn SpanIterator>) -> Self {
        let l = drain_spans(little.as_mut());
        let b = drain_spans(big.as_mut());
        Self(VecSpanIterator::from_sorted(containing_spans(&l, &b)))
    }
}

impl WithinSpanIterator {
    /// Emits `little` spans enclosed by a `big` span.
    #[must_use]
    pub fn new(mut little: Box<dyn SpanIterator>, mut big: Box<dyn SpanIterator>) -> Self {
        let l = drain_spans(little.as_mut());
        let b = drain_spans(big.as_mut());
        Self(VecSpanIterator::from_sorted(within_spans(&l, &b)))
    }
}

// ============================================================================
// Term expansion (`span_multi`)
// ============================================================================

/// Pre-expanded term metadata for `span_multi` nodes in one segment, keyed by node pointer
/// address.
pub(crate) type PreexpandedSpanMulti = FastHashMap<usize, Vec<(Vec<u8>, TermMeta)>>;

fn span_multi_too_many_terms(field: &str, pattern: &str) -> QuorixError {
    QuorixError::IllegalState {
        reason: format!(
            "[{field}:{pattern} ] exceeds maxClauseCount [ Boolean maxClauseCount is set to {SPAN_MULTI_MAX_EXPANSIONS}]"
        ),
    }
}

/// Expands every `span_multi` leaf inside `q` once for `segment` so window evaluation never
/// re-walks the term dictionary per 1024-doc batch.
///
/// Memory for retained terms is reserved incrementally against
/// [`quorix_common::BreakerKind::Request`] and returned with the map so it is released on drop.
pub(crate) fn preexpand_span_multi(
    q: &SpanQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<(PreexpandedSpanMulti, Option<MemoryReservation>)> {
    fn walk(
        q: &SpanQuery,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        cancel: Option<&CancellationToken>,
        out: &mut PreexpandedSpanMulti,
        guard: &mut RequestBytesGuard<'_>,
    ) -> QuorixResult<()> {
        match q {
            SpanQuery::Term(_) => {}
            SpanQuery::Multi(m) => {
                let field = multi_field(&m.inner);
                if let Some(fid) = segment.field_id_by_name(field, sec)
                    && let Some(dict) = segment.term_dict(fid, sec)
                {
                    let terms = expand_multi_terms_with_cancel_and_breakers(
                        &m.inner, &dict, cancel, guard,
                    )?;
                    out.insert(std::ptr::from_ref(m).addr(), terms);
                }
            }
            SpanQuery::Near(n) => {
                for c in &n.clauses {
                    walk(c, segment, sec, cancel, out, guard)?;
                }
            }
            SpanQuery::Or(o) => {
                for c in &o.clauses {
                    walk(c, segment, sec, cancel, out, guard)?;
                }
            }
            SpanQuery::Not(n) => {
                walk(&n.include, segment, sec, cancel, out, guard)?;
                walk(&n.exclude, segment, sec, cancel, out, guard)?;
            }
            SpanQuery::First(f) => walk(&f.inner, segment, sec, cancel, out, guard)?,
            SpanQuery::Containing(c) => {
                walk(&c.little, segment, sec, cancel, out, guard)?;
                walk(&c.big, segment, sec, cancel, out, guard)?;
            }
            SpanQuery::Within(c) => {
                walk(&c.little, segment, sec, cancel, out, guard)?;
                walk(&c.big, segment, sec, cancel, out, guard)?;
            }
            SpanQuery::FieldMasking(m) => {
                if sec.can_access_field_unmasked(&m.field) {
                    walk(&m.inner, segment, sec, cancel, out, guard)?;
                }
            }
        }
        Ok(())
    }
    let mut out = PreexpandedSpanMulti::new();
    let mut guard = RequestBytesGuard::new(breakers);
    walk(q, segment, sec, cancel, &mut out, &mut guard)?;
    Ok((out, guard.into_reservation()))
}

/// Expands a `span_multi` inner `prefix` / `wildcard` / `regexp` / `fuzzy` query against `dict`.
pub(crate) fn expand_multi_terms(
    inner: &Query,
    dict: &ScopedTermDict<'_>,
) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
    let mut guard = RequestBytesGuard::new(None);
    expand_multi_terms_with_cancel_and_breakers(inner, dict, None, &mut guard)
}

/// Like [`expand_multi_terms`], checking `cancel` periodically, enforcing
/// [`SPAN_MULTI_MAX_EXPANSIONS`] during the walk, and charging retained terms to `guard`.
fn expand_multi_terms_with_cancel_and_breakers(
    inner: &Query,
    dict: &ScopedTermDict<'_>,
    cancel: Option<&CancellationToken>,
    guard: &mut RequestBytesGuard<'_>,
) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
    match inner {
        Query::Prefix(q) => {
            let terms = expand_prefix_terms_with_cancel(
                dict,
                q.value.as_bytes(),
                SPAN_MULTI_MAX_EXPANSIONS + 1,
                cancel,
            )?;
            if terms.len() > SPAN_MULTI_MAX_EXPANSIONS {
                return Err(span_multi_too_many_terms(
                    &q.field,
                    &format!("{}*", q.value),
                ));
            }
            let bytes: usize = terms
                .iter()
                .map(|(t, _)| std::mem::size_of::<(Vec<u8>, TermMeta)>() + t.len())
                .sum();
            guard.grow(bytes as u64)?;
            Ok(terms)
        }
        Query::Wildcard(q) => {
            let dfa = compile_wildcard(&q.value, q.case_insensitive, q.max_determinized_states)?;
            let mut terms = Vec::new();
            dfa.intersect_term_dict_stream_with_cancel(
                dict,
                Some(SPAN_MULTI_MAX_EXPANSIONS + 1),
                cancel,
                |t, m| {
                    if terms.len() >= SPAN_MULTI_MAX_EXPANSIONS {
                        return Err(span_multi_too_many_terms(&q.field, &q.value));
                    }
                    let bytes = std::mem::size_of::<(Vec<u8>, TermMeta)>() + t.len();
                    guard.grow(bytes as u64)?;
                    terms.push((t.to_vec(), m));
                    Ok(true)
                },
            )?;
            Ok(terms)
        }
        Query::Regexp(q) => {
            let dfa = compile_regexp(
                &q.value,
                q.flags,
                q.case_insensitive,
                q.max_determinized_states,
            )?;
            let mut terms = Vec::new();
            dfa.intersect_term_dict_stream_with_cancel(
                dict,
                Some(SPAN_MULTI_MAX_EXPANSIONS + 1),
                cancel,
                |t, m| {
                    if terms.len() >= SPAN_MULTI_MAX_EXPANSIONS {
                        return Err(span_multi_too_many_terms(
                            &q.field,
                            &format!("/{}/", q.value),
                        ));
                    }
                    let bytes = std::mem::size_of::<(Vec<u8>, TermMeta)>() + t.len();
                    guard.grow(bytes as u64)?;
                    terms.push((t.to_vec(), m));
                    Ok(true)
                },
            )?;
            Ok(terms)
        }
        Query::Fuzzy(q) => {
            let (terms, fuzzy_res) = expand_fuzzy_terms_with_cancel_and_breakers(
                dict,
                &q.value,
                q.fuzziness,
                q.prefix_length,
                q.max_expansions,
                q.transpositions,
                cancel,
                guard.breakers(),
            )?;
            drop(fuzzy_res);
            let bytes: usize = terms
                .iter()
                .map(|t| std::mem::size_of::<(Vec<u8>, TermMeta)>() + t.term.len())
                .sum();
            guard.grow(bytes as u64)?;
            Ok(terms.into_iter().map(|t| (t.term, t.meta)).collect())
        }
        _ => Err(QuorixError::IllegalArgument {
            reason:
                "[span_multi] [match] must be a [prefix], [wildcard], [regexp], or [fuzzy] query"
                    .to_owned(),
        }),
    }
}

/// Wrapper preserving the previous helper signature used by `prepare` fallback.
pub(crate) fn expand_multi_terms_with_cancel(
    inner: &Query,
    dict: &ScopedTermDict<'_>,
    cancel: Option<&CancellationToken>,
) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
    let mut guard = RequestBytesGuard::new(None);
    expand_multi_terms_with_cancel_and_breakers(inner, dict, cancel, &mut guard)
}

fn multi_field(inner: &Query) -> &str {
    match inner {
        Query::Prefix(q) => &q.field,
        Query::Wildcard(q) => &q.field,
        Query::Regexp(q) => &q.field,
        Query::Fuzzy(q) => &q.field,
        _ => "",
    }
}

/// Collects shard-level term statistics for every span leaf into `cache`.
pub(crate) fn collect_span_stats(
    q: &SpanQuery,
    shard_stats: &mut ShardStatsView<'_>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    cache: &mut TermStatCache,
) -> QuorixResult<()> {
    let mut leaves: Vec<&SpanQuery> = Vec::new();
    q.for_each_weight_leaf(&mut |l| leaves.push(l));
    let mut all_terms: Vec<(String, Vec<u8>)> = Vec::new();
    for leaf in leaves {
        match leaf {
            SpanQuery::Term(t) => {
                shard_stats.with_every_field_type(|shard_stats| {
                    cache_term_stat(&t.field, t.value.as_bytes(), shard_stats, cache)
                })?;
                all_terms.push((t.field.clone(), t.value.as_bytes().to_vec()));
            }
            SpanQuery::Multi(m) => {
                let field = multi_field(&m.inner);
                for seg in segments {
                    let Some(fid) = seg.field_id_by_name(field, sec) else {
                        continue;
                    };
                    let Some(dict) = seg.term_dict(fid, sec) else {
                        continue;
                    };
                    for (bytes, _) in expand_multi_terms(&m.inner, &dict)? {
                        shard_stats.with_every_field_type(|shard_stats| {
                            cache_term_stat(field, &bytes, shard_stats, cache)
                        })?;
                        all_terms.push((field.to_owned(), bytes));
                    }
                }
            }
            _ => {}
        }
    }
    // A term counts towards the weight in every segment, also in those that lack it.
    // FieldMaskingSpanQuery uses collection statistics of the masked field with term frequencies
    // from each leaf's real field.
    let masked_fs = shard_stats.with_every_field_type(|s| s.field_stats(q.field()));
    let masked_fs = (masked_fs.doc_count > 0).then_some(masked_fs);
    let mut seen: HashSet<(String, Vec<u8>)> = HashSet::new();
    let mut sum = 0.0_f64;
    let mut first = None;
    for key in all_terms {
        if seen.contains(&key) {
            continue;
        }
        if let Some((leaf_fs, df)) = cache.get(&key) {
            let fs = masked_fs.unwrap_or(*leaf_fs);
            first.get_or_insert(fs);
            if *df > 0 {
                let eff_n = fs.doc_count.max(*df).max(1);
                sum += f64::from(compute_idf(eff_n, (*df).min(eff_n)) as f32);
            }
        }
        seen.insert(key);
    }
    if let Some(fs) = first {
        cache.insert((span_sum_key(q), Vec::new()), (fs, sum.to_bits()));
    }
    Ok(())
}

/// Cache field under which the shard-wide or DFS idf sum and field statistics of a span query are
/// kept. The root boost is normalized so explanations match even after separating the boost node.
pub(crate) fn span_sum_key(q: &SpanQuery) -> String {
    if q.boost() == 1.0 {
        return format!("\u{0}span_idf:{q:?}");
    }
    let mut unit = q.clone();
    match &mut unit {
        SpanQuery::Term(q) => q.boost = 1.0,
        SpanQuery::Near(q) => q.boost = 1.0,
        SpanQuery::Or(q) => q.boost = 1.0,
        SpanQuery::Not(q) => q.boost = 1.0,
        SpanQuery::First(q) => q.boost = 1.0,
        SpanQuery::Multi(q) => q.boost = 1.0,
        SpanQuery::Containing(q) => q.boost = 1.0,
        SpanQuery::Within(q) => q.boost = 1.0,
        SpanQuery::FieldMasking(q) => q.boost = 1.0,
    }
    format!("\u{0}span_idf:{unit:?}")
}

// ============================================================================
// Segment-local preparation
// ============================================================================

struct Leaf {
    field: String,
    terms: Vec<(Vec<u8>, TermMeta)>,
    /// Whether its terms count towards the weight of the query.
    weighs: bool,
}

enum Node {
    Empty,
    Leaf(usize),
    Near {
        clauses: Vec<Node>,
        slop: u32,
        in_order: bool,
    },
    Or(Vec<Node>),
    Not {
        include: Box<Node>,
        exclude: Box<Node>,
        pre: u32,
        post: u32,
    },
    First {
        inner: Box<Node>,
        end: u32,
    },
    Containing {
        little: Box<Node>,
        big: Box<Node>,
    },
    Within {
        little: Box<Node>,
        big: Box<Node>,
    },
}

fn is_empty(n: &Node) -> bool {
    matches!(n, Node::Empty)
}

fn prepare(
    q: &SpanQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    leaves: &mut Vec<Leaf>,
    preexpanded: Option<&PreexpandedSpanMulti>,
    cancel: Option<&CancellationToken>,
) -> QuorixResult<Node> {
    Ok(match q {
        SpanQuery::Term(t) => {
            let Some(fid) = segment.field_id_by_name(&t.field, sec) else {
                return Ok(Node::Empty);
            };
            let Some(dict) = segment.term_dict(fid, sec) else {
                return Ok(Node::Empty);
            };
            let Some(meta) = dict.seek_exact(t.value.as_bytes())? else {
                return Ok(Node::Empty);
            };
            if segment
                .field_info(fid, sec)
                .is_some_and(|fi| fi.indexed && !fi.has_positions)
            {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "field \"{}\" was indexed without position data; cannot run SpanTermQuery (term={})",
                        t.field, t.value
                    ),
                });
            }
            leaves.push(Leaf {
                field: t.field.clone(),
                terms: vec![(t.value.as_bytes().to_vec(), meta)],
                weighs: true,
            });
            Node::Leaf(leaves.len() - 1)
        }
        SpanQuery::Multi(m) => {
            let field = multi_field(&m.inner);
            let terms = if let Some(cached) =
                preexpanded.and_then(|map| map.get(&std::ptr::from_ref(m).addr()))
            {
                cached.clone()
            } else {
                let Some(fid) = segment.field_id_by_name(field, sec) else {
                    return Ok(Node::Empty);
                };
                let Some(dict) = segment.term_dict(fid, sec) else {
                    return Ok(Node::Empty);
                };
                expand_multi_terms_with_cancel(&m.inner, &dict, cancel)?
            };
            if terms.is_empty() {
                return Ok(Node::Empty);
            }
            leaves.push(Leaf {
                field: field.to_owned(),
                terms,
                weighs: true,
            });
            Node::Leaf(leaves.len() - 1)
        }
        SpanQuery::Near(n) => {
            let mut clauses = Vec::with_capacity(n.clauses.len());
            for c in &n.clauses {
                let p = prepare(c, segment, sec, leaves, preexpanded, cancel)?;
                if is_empty(&p) {
                    return Ok(Node::Empty);
                }
                clauses.push(p);
            }
            Node::Near {
                clauses,
                slop: n.slop,
                in_order: n.in_order,
            }
        }
        SpanQuery::Or(o) => {
            let mut clauses = Vec::with_capacity(o.clauses.len());
            for c in &o.clauses {
                let p = prepare(c, segment, sec, leaves, preexpanded, cancel)?;
                if !is_empty(&p) {
                    clauses.push(p);
                }
            }
            if clauses.is_empty() {
                Node::Empty
            } else {
                Node::Or(clauses)
            }
        }
        SpanQuery::Not(n) => {
            let include = prepare(&n.include, segment, sec, leaves, preexpanded, cancel)?;
            if is_empty(&include) {
                return Ok(Node::Empty);
            }
            let included = leaves.len();
            let exclude = prepare(&n.exclude, segment, sec, leaves, preexpanded, cancel)?;
            for leaf in &mut leaves[included..] {
                leaf.weighs = false;
            }
            if is_empty(&exclude) {
                include
            } else {
                Node::Not {
                    include: Box::new(include),
                    exclude: Box::new(exclude),
                    pre: n.pre,
                    post: n.post,
                }
            }
        }
        SpanQuery::First(f) => {
            let inner = prepare(&f.inner, segment, sec, leaves, preexpanded, cancel)?;
            if is_empty(&inner) {
                Node::Empty
            } else {
                Node::First {
                    inner: Box::new(inner),
                    end: f.end,
                }
            }
        }
        SpanQuery::Containing(c) => {
            let little = prepare(&c.little, segment, sec, leaves, preexpanded, cancel)?;
            let big = prepare(&c.big, segment, sec, leaves, preexpanded, cancel)?;
            if is_empty(&little) || is_empty(&big) {
                Node::Empty
            } else {
                Node::Containing {
                    little: Box::new(little),
                    big: Box::new(big),
                }
            }
        }
        SpanQuery::Within(c) => {
            let little = prepare(&c.little, segment, sec, leaves, preexpanded, cancel)?;
            let big = prepare(&c.big, segment, sec, leaves, preexpanded, cancel)?;
            if is_empty(&little) || is_empty(&big) {
                Node::Empty
            } else {
                Node::Within {
                    little: Box::new(little),
                    big: Box::new(big),
                }
            }
        }
        // Masking only renames the logical field; enforce field security on both fields while
        // keeping leaves on their real postings.
        SpanQuery::FieldMasking(m) => {
            if !sec.can_access_field_unmasked(&m.field)
                || segment
                    .field_id_by_name(&m.field, sec)
                    .and_then(|fid| segment.postings(fid, sec))
                    .is_none()
            {
                return Ok(Node::Empty);
            }
            prepare(&m.inner, segment, sec, leaves, preexpanded, cancel)?
        }
    })
}

/// Phase 1: sound doc-ID candidate mask for `node` over `[base_doc, base_doc + 1024)`.
fn approx_mask(
    node: &Node,
    leaves: &[Leaf],
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active: &SelectionMask,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<SelectionMask> {
    if active.is_empty() {
        return Ok(SelectionMask::new_empty());
    }
    match node {
        Node::Empty => Ok(SelectionMask::new_empty()),
        Node::Leaf(i) => {
            let leaf = &leaves[*i];
            let Some(fid) = segment.field_id_by_name(&leaf.field, sec) else {
                return Ok(SelectionMask::new_empty());
            };
            let Some(postings) = segment.postings(fid, sec) else {
                return Ok(SelectionMask::new_empty());
            };
            let mut out = SelectionMask::new_empty();
            for (_, meta) in &leaf.terms {
                let mut cursor = postings.open_cursor_from_term_meta(meta)?;
                active.for_each_active(|rel| {
                    let doc = base_doc + u32::from(rel);
                    if cursor.advance(doc) == doc {
                        out.set(rel as usize);
                        stats.visited_postings = stats.visited_postings.saturating_add(1);
                    }
                });
            }
            Ok(out)
        }
        Node::Near { clauses, .. } => {
            let mut mask = *active;
            for c in clauses {
                if mask.is_empty() {
                    break;
                }
                let m = approx_mask(c, leaves, segment, sec, base_doc, &mask, stats)?;
                mask.and_assign(&m);
            }
            Ok(mask)
        }
        Node::Or(clauses) => {
            let mut mask = SelectionMask::new_empty();
            for c in clauses {
                let m = approx_mask(c, leaves, segment, sec, base_doc, active, stats)?;
                mask.or_assign(&m);
            }
            Ok(mask)
        }
        Node::Not { include, .. } => {
            approx_mask(include, leaves, segment, sec, base_doc, active, stats)
        }
        Node::First { inner, .. } => {
            approx_mask(inner, leaves, segment, sec, base_doc, active, stats)
        }
        Node::Containing { little, big } | Node::Within { little, big } => {
            let m = approx_mask(little, leaves, segment, sec, base_doc, active, stats)?;
            if m.is_empty() {
                return Ok(m);
            }
            approx_mask(big, leaves, segment, sec, base_doc, &m, stats)
        }
    }
}

/// Phase 2: per-leaf `ScopedPositions` readers (forward-only over ascending candidate docs).
struct PosReaders<'a> {
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    readers: Vec<Option<Vec<ScopedPositionsReader<'a>>>>,
    occ_buf: Vec<PositionOccurrence>,
}

impl<'a> PosReaders<'a> {
    fn new(segment: &'a dyn SegmentReader, sec: &'a SecurityContext, n_leaves: usize) -> Self {
        Self {
            segment,
            sec,
            readers: (0..n_leaves).map(|_| None).collect(),
            occ_buf: Vec::new(),
        }
    }

    fn leaf_positions(&mut self, idx: usize, leaf: &Leaf, doc_id: u32) -> QuorixResult<Vec<u32>> {
        if self.readers[idx].is_none() {
            let mut rs = Vec::with_capacity(leaf.terms.len());
            if let Some(fid) = self.segment.field_id_by_name(&leaf.field, self.sec)
                && let Some(view) = self.segment.try_positions_offsets(fid, self.sec)?
            {
                for (_, meta) in &leaf.terms {
                    rs.push(view.open_term(meta)?);
                }
            }
            self.readers[idx] = Some(rs);
        }
        let mut out = Vec::new();
        if let Some(rs) = self.readers[idx].as_mut() {
            for r in rs {
                if r.read_doc_occurrences(doc_id, &mut self.occ_buf)? {
                    out.extend(self.occ_buf.iter().map(|o| o.position));
                }
            }
        }
        Ok(out)
    }

    fn build(
        &mut self,
        node: &Node,
        leaves: &[Leaf],
        doc_id: u32,
    ) -> QuorixResult<Box<dyn SpanIterator>> {
        Ok(match node {
            Node::Empty => Box::new(VecSpanIterator::default()),
            Node::Leaf(i) => {
                let pos = self.leaf_positions(*i, &leaves[*i], doc_id)?;
                Box::new(TermSpanIterator::new(&pos))
            }
            Node::Near {
                clauses,
                slop,
                in_order,
            } => {
                let kids = self.build_all(clauses, leaves, doc_id)?;
                Box::new(NearSpanIterator::new(kids, *slop, *in_order))
            }
            Node::Or(clauses) => {
                let kids = self.build_all(clauses, leaves, doc_id)?;
                Box::new(OrSpanIterator::new(kids))
            }
            Node::Not {
                include,
                exclude,
                pre,
                post,
            } => {
                let inc = self.build(include, leaves, doc_id)?;
                let exc = self.build(exclude, leaves, doc_id)?;
                Box::new(NotSpanIterator::new(inc, exc, *pre, *post))
            }
            Node::First { inner, end } => {
                let it = self.build(inner, leaves, doc_id)?;
                Box::new(FirstSpanIterator::new(it, *end))
            }
            Node::Containing { little, big } => {
                let l = self.build(little, leaves, doc_id)?;
                let b = self.build(big, leaves, doc_id)?;
                Box::new(ContainingSpanIterator::new(l, b))
            }
            Node::Within { little, big } => {
                let l = self.build(little, leaves, doc_id)?;
                let b = self.build(big, leaves, doc_id)?;
                Box::new(WithinSpanIterator::new(l, b))
            }
        })
    }

    fn build_all(
        &mut self,
        nodes: &[Node],
        leaves: &[Leaf],
        doc_id: u32,
    ) -> QuorixResult<Vec<Box<dyn SpanIterator>>> {
        let mut out = Vec::with_capacity(nodes.len());
        for n in nodes {
            out.push(self.build(n, leaves, doc_id)?);
        }
        Ok(out)
    }
}

/// Sums `idf` over unique `(field, term)` leaves, falling back to segment-local statistics when
/// the shard-level `cache` has no entry.
fn sum_idf_and_field_stats(
    scoring_field: &str,
    leaves: &[Leaf],
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    cache: &TermStatCache,
) -> (f64, ShardFieldStats) {
    let masked_fs = leaves
        .iter()
        .any(|l| l.weighs && l.field.as_str() != scoring_field)
        .then(|| {
            segment
                .field_id_by_name(scoring_field, sec)
                .and_then(|fid| segment.field_bm25_stats(fid, sec))
                .map(|fs| ShardFieldStats::from_segment_stats(std::iter::once(fs)))
                .filter(|fs| fs.doc_count > 0)
        })
        .flatten();
    let mut seen: HashSet<(&str, &[u8])> = HashSet::new();
    let mut sum = 0.0_f64;
    let mut scoring_stats: Option<ShardFieldStats> = masked_fs;
    for (li, leaf) in leaves.iter().filter(|l| l.weighs).enumerate() {
        let seg_fs = || {
            segment
                .field_id_by_name(&leaf.field, sec)
                .and_then(|fid| segment.field_bm25_stats(fid, sec))
                .map(|fs| ShardFieldStats::from_segment_stats(std::iter::once(fs)))
                .unwrap_or_default()
        };
        for (bytes, meta) in &leaf.terms {
            if !seen.insert((leaf.field.as_str(), bytes.as_slice())) {
                continue;
            }
            let (leaf_fs, df) = cache.get(&(leaf.field.clone(), bytes.clone())).map_or_else(
                || (seg_fs(), u64::from(meta.doc_freq)),
                |(fs, df)| (*fs, *df),
            );
            let fs = masked_fs.unwrap_or(leaf_fs);
            if li == 0 && scoring_stats.is_none() {
                scoring_stats = Some(fs);
            }
            let eff_n = fs.doc_count.max(df).max(1);
            sum += f64::from(compute_idf(eff_n, df.min(eff_n)) as f32);
        }
        if li == 0 && scoring_stats.is_none() {
            scoring_stats = Some(seg_fs());
        }
    }
    (sum, scoring_stats.unwrap_or_default())
}

/// Document and total term frequency of the unique `(field, term)` leaves, as a model scores them.
fn span_term_counts(leaves: &[Leaf], cache: &TermStatCache) -> Vec<(u64, u64)> {
    let mut seen: HashSet<(&str, &[u8])> = HashSet::new();
    let mut out = Vec::new();
    for leaf in leaves.iter().filter(|l| l.weighs) {
        for (bytes, meta) in &leaf.terms {
            if !seen.insert((leaf.field.as_str(), bytes.as_slice())) {
                continue;
            }
            out.push(cache.get(&(leaf.field.clone(), bytes.clone())).map_or(
                (u64::from(meta.doc_freq), meta.total_term_freq),
                |(fs, df)| (*df, fs.term_total_freq),
            ));
        }
    }
    out
}

/// Frequency of `q` in one document, `None` when it does not match.
pub(crate) fn freq_in_doc(
    q: &SpanQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    doc_id: u32,
) -> QuorixResult<Option<f64>> {
    let mut leaves = Vec::new();
    let root = prepare(q, segment, sec, &mut leaves, None, None)?;
    if is_empty(&root) {
        return Ok(None);
    }
    let mut readers = PosReaders::new(segment, sec, leaves.len());
    let (hit, freq) = accumulate_span_freq(readers.build(&root, &leaves, doc_id)?.as_mut());
    Ok(hit.then_some(freq))
}

/// Evaluates a [`SpanQuery`] over a 1024-doc micro-batch window using two-phase execution:
/// postings approximation first, `ScopedPositions` decoding only for surviving candidates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_span_window(
    q: &SpanQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    _analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    term_stat_cache: &TermStatCache,
    preexpanded: Option<&PreexpandedSpanMulti>,
    cancel: Option<&CancellationToken>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    if active_mask.is_empty() {
        return Ok(());
    }
    // Defense in depth: alias rewriting or programmatic ASTs may bypass the parser.
    q.validate()?;
    let mut leaves = Vec::new();
    let root = prepare(q, segment, sec, &mut leaves, preexpanded, cancel)?;
    if is_empty(&root) {
        return Ok(());
    }
    let candidates = approx_mask(&root, &leaves, segment, sec, base_doc, active_mask, stats)?;
    if candidates.is_empty() {
        return Ok(());
    }

    let boost = q.boost();
    let mut model: Option<PhraseModel> = None;
    let (sum_idf, norm_lut, norms) = if needs_score {
        let (mut sum_idf, mut fs) =
            sum_idf_and_field_stats(q.field(), &leaves, segment, sec, term_stat_cache);
        if let Some((cached_fs, bits)) = term_stat_cache.get(&(span_sum_key(q), Vec::new())) {
            sum_idf = f64::from_bits(*bits);
            fs = *cached_fs;
        }
        let lut = Bm25NormLut::from_params(
            fs.similarity.params(bm25),
            compute_avgdl(fs.sum_total_term_freq, fs.doc_count),
        );
        // `BooleanSimilarity`: a matching span scores its boost.
        let sum_idf = if fs.similarity.is_boolean() {
            1.0
        } else {
            sum_idf
        };
        // Norms come from the logical (masked) field, matching Lucene FieldMaskingSpanQuery.
        let norms = segment
            .field_id_by_name(q.field(), sec)
            .and_then(|fid| segment.norms(fid, sec));
        model = fs
            .similarity
            .model()
            .map(|m| PhraseModel::new(m, &fs, &span_term_counts(&leaves, term_stat_cache)));
        (sum_idf, lut, norms)
    } else {
        (0.0, Bm25NormLut([0.0; 256]), None)
    };

    let mut readers = PosReaders::new(segment, sec, leaves.len());
    let mut matched = SelectionMask::new_empty();
    let mut err: Option<QuorixError> = None;
    candidates.for_each_active(|rel| {
        if err.is_some() {
            return;
        }
        let doc_id = base_doc + u32::from(rel);
        stats.positions_decoded_docs = stats.positions_decoded_docs.saturating_add(1);
        match readers.build(&root, &leaves, doc_id) {
            Ok(mut it) => {
                let (hit, freq) = accumulate_span_freq(it.as_mut());
                if hit {
                    matched.set(rel as usize);
                    if needs_score {
                        let norm_byte = norms
                            .and_then(|n| n.get(doc_id as usize).copied())
                            .unwrap_or(OMITTED_NORM_BYTE);
                        out_scores.0[rel as usize] += match &model {
                            Some(model) => model.score(boost, freq, norm_byte),
                            None => score_phrase_bm25(sum_idf, boost, freq, &norm_lut, norm_byte),
                        };
                    }
                }
            }
            Err(e) => err = Some(e),
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    out_mask.or_assign(&matched);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(a: u32, b: u32) -> Span {
        Span::new(a, b, 0)
    }

    fn terms(p: &[u32]) -> Vec<Span> {
        term_spans(p)
    }

    fn se(v: &[Span]) -> Vec<(u32, u32)> {
        v.iter().map(|x| (x.start, x.end)).collect()
    }

    #[test]
    fn a_span_of_two_clauses_counts_twice() {
        let v = or_spans(vec![terms(&[2]), terms(&[0, 2])]);
        assert_eq!(se(&v), vec![(0, 1), (2, 3), (2, 3)]);
    }

    #[test]
    fn ordered_near_slop_and_width() {
        let a = terms(&[0, 10]);
        let b = terms(&[1, 13]);
        let exact = near_ordered(&[a.clone(), b.clone()], 0);
        assert_eq!(se(&exact), vec![(0, 2)]);
        let sloppy = near_ordered(&[a, b], 2);
        assert_eq!(sloppy, vec![Span::new(0, 2, 0), Span::new(10, 14, 2)]);
    }

    #[test]
    fn every_start_of_an_ordered_near_counts() {
        // Three starts share the end at 18; each one counts with its own width.
        let a = terms(&[15, 16, 17, 19, 24]);
        let b = terms(&[18, 20, 27]);
        let spans = near_ordered(&[a, b], 2);
        assert_eq!(
            spans.iter().map(|s| (s.start, s.width)).collect::<Vec<_>>(),
            vec![(15, 2), (16, 1), (17, 0), (19, 0), (24, 2)]
        );
    }

    #[test]
    fn ordered_near_rejects_reverse_order() {
        let a = terms(&[5]);
        let b = terms(&[2]);
        assert!(near_ordered(&[a, b], 10).is_empty());
    }

    #[test]
    fn unordered_near_accepts_reverse_and_the_same_span_twice() {
        let a = terms(&[5]);
        let b = terms(&[2]);
        let m = near_unordered(&[a, b], 2);
        assert_eq!(m, vec![Span::new(2, 6, 4)]);
        let x = terms(&[3]);
        assert_eq!(near_unordered(&[x.clone(), x], 0), vec![Span::new(3, 4, 1)]);
    }

    #[test]
    fn unordered_near_width_is_window_extent() {
        // "quick fox quick": both windows are adjacent pairs, each scores 1 / (1 + 2).
        let quick = terms(&[0, 2]);
        let fox = terms(&[1]);
        let m = near_unordered(&[quick, fox], 4);
        assert_eq!(m, vec![Span::new(0, 2, 2), Span::new(1, 3, 2)]);
        let mut it = VecSpanIterator::new(m);
        let (_, f) = accumulate_span_freq(&mut it);
        assert!((f - f64::from(2.0_f32 / 3.0_f32)).abs() < 1e-12);
    }

    #[test]
    fn repeated_positions_are_linear() {
        let n = if cfg!(miri) { 256_u32 } else { 50_000_u32 };
        let a: Vec<u32> = (0..n).map(|i| i * 2).collect();
        let b: Vec<u32> = (0..n).map(|i| i * 2 + 1).collect();
        let m = near_ordered(&[terms(&a), terms(&b)], 0);
        assert_eq!(m.len(), n as usize);
        // Unordered also matches every `b_i a_{i+1}` pair: 2n - 1 matches.
        let m = near_unordered(&[terms(&a), terms(&b)], 0);
        assert_eq!(m.len(), 2 * n as usize - 1);
    }

    #[test]
    fn not_pre_post() {
        let inc = terms(&[5]);
        let exc = terms(&[7]);
        assert_eq!(not_spans(&inc, &exc, 0, 0).len(), 1);
        assert_eq!(not_spans(&inc, &exc, 0, 2).len(), 0);
        assert_eq!(not_spans(&inc, &exc, 2, 1).len(), 1);
        let exc = terms(&[3]);
        assert_eq!(not_spans(&inc, &exc, 2, 0).len(), 0);
        assert_eq!(not_spans(&inc, &exc, 1, 2).len(), 1);
    }

    #[test]
    fn first_boundary() {
        let v = terms(&[0, 1, 2, 3]);
        assert_eq!(first_spans(&v, 2).len(), 2);
        assert_eq!(first_spans(&v, 0).len(), 0);
    }

    #[test]
    fn containing_and_within() {
        let big = vec![s(0, 5), s(10, 12)];
        let little = vec![s(2, 3)];
        assert_eq!(se(&containing_spans(&little, &big)), vec![(0, 5)]);
        assert_eq!(se(&within_spans(&little, &big)), vec![(2, 3)]);
        assert!(within_spans(&[s(6, 7)], &big).is_empty());
    }

    #[test]
    fn freq_accumulation() {
        let mut it = VecSpanIterator::new(vec![Span::new(0, 2, 0), Span::new(5, 9, 1)]);
        let (hit, f) = accumulate_span_freq(&mut it);
        assert!(hit);
        assert!((f - 1.5).abs() < 1e-12);
    }
}
