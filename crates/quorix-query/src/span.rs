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
//! Every [`SpanIterator`] yields spans in canonical ascending `(start, end)` order per document
//! with duplicate `(start, end)` pairs collapsed (keeping the smallest `width`).
//!
//! # Scoring
//!
//! Per matching document the sloppy span frequency is accumulated in `f64` as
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

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    PositionOccurrence, ScopedPositionsReader, ScopedTermDict, SegmentReader, TermMeta,
};

use crate::automaton::{compile_regexp, compile_wildcard, expand_fuzzy_terms};
use crate::batch::{Bm25NormLut, ScoreBuffer, SelectionMask};
use crate::bm25::{Bm25Params, OMITTED_NORM_BYTE, ShardFieldStats, compute_avgdl, compute_idf};
use crate::dsl::{Query, SpanQuery};
use crate::exec::{QueryExecutionStats, ShardStatsView, cache_term_stat};
use crate::phrase::{PhraseModel, expand_prefix_terms, score_phrase_bm25};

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

/// Sorts `spans` into canonical `(start, end)` order and collapses duplicate `(start, end)`
/// pairs keeping the smallest `width`.
pub fn canonicalize(spans: &mut Vec<Span>) {
    spans.sort_unstable_by_key(|s| (s.start, s.end, s.width));
    spans.dedup_by_key(|s| (s.start, s.end));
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
    let mut freq = 0.0_f64;
    while let Some(s) = iter.next_span() {
        matched = true;
        freq += 1.0 / (1.0 + f64::from(s.width));
    }
    (matched, freq)
}

/// Iterator over an already canonical vector of spans.
#[derive(Debug, Clone, Default)]
pub struct VecSpanIterator {
    spans: Vec<Span>,
    idx: usize,
}

impl VecSpanIterator {
    /// Creates an iterator, canonicalizing `spans` first.
    #[must_use]
    pub fn new(mut spans: Vec<Span>) -> Self {
        canonicalize(&mut spans);
        Self { spans, idx: 0 }
    }

    /// Creates an iterator assuming `spans` is already canonical.
    #[must_use]
    pub const fn from_canonical(spans: Vec<Span>) -> Self {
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
    canonicalize(&mut out);
    out
}

/// Sorted union of child span lists.
#[must_use]
pub fn or_spans(children: Vec<Vec<Span>>) -> Vec<Span> {
    let mut out: Vec<Span> = children.into_iter().flatten().collect();
    canonicalize(&mut out);
    out
}

/// Keeps spans with `end <= max_end` (Lucene `SpanFirstQuery` / `SpanPositionRangeQuery[0, end)`).
#[must_use]
pub fn first_spans(spans: &[Span], max_end: u32) -> Vec<Span> {
    let mut out = Vec::new();
    for s in spans {
        if s.start >= max_end {
            // Canonical order: every later span starts at or after `max_end` and so ends after it.
            break;
        }
        if s.end <= max_end {
            out.push(*s);
        }
    }
    out
}

/// Ordered `span_near`: clauses appear in order with non-overlapping spans and
/// `sum(gaps) <= slop`. Forward-only cursors (Lucene `NearSpansOrdered` stretch/shrink).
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
        // Shrink: pull earlier clauses as close as possible to the following clause.
        for i in (0..k - 1).rev() {
            let next_start = subs[i + 1][idx[i + 1]].start;
            while idx[i] + 1 < subs[i].len() && subs[i][idx[i] + 1].end <= next_start {
                idx[i] += 1;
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
    canonicalize(&mut out);
    out
}

/// Unordered `span_near`: one span per clause, `(max_end - min_start) - sum(len) <= slop`
/// (Lucene `NearSpansUnordered`). Clauses whose span lists are identical are treated as repeated
/// clauses and never match the very same span twice.
#[must_use]
pub fn near_unordered(subs: &[Vec<Span>], slop: u32) -> Vec<Span> {
    let mut groups = vec![0_usize; subs.len()];
    for i in 0..subs.len() {
        groups[i] = (0..i).find(|&j| subs[j] == subs[i]).unwrap_or(i);
    }
    near_unordered_grouped(subs, slop, &groups)
}

/// Unordered `span_near` where `groups[i] == groups[j]` marks clauses `i` and `j` as the same
/// logical clause (structurally identical queries): such clauses must match distinct spans.
#[must_use]
pub fn near_unordered_grouped(subs: &[Vec<Span>], slop: u32, groups: &[usize]) -> Vec<Span> {
    let k = subs.len();
    if k == 0 || subs.iter().any(Vec::is_empty) {
        return Vec::new();
    }
    if k == 1 {
        return subs[0].clone();
    }
    let mut idx = vec![0_usize; k];
    let mut out = Vec::new();
    loop {
        let mut min_i = 0;
        let mut min_start = u32::MAX;
        let mut max_end = 0_u32;
        let mut total_len = 0_i64;
        for (i, sub) in subs.iter().enumerate() {
            let s = sub[idx[i]];
            if s.start < min_start {
                min_start = s.start;
                min_i = i;
            }
            max_end = max_end.max(s.end);
            total_len += i64::from(s.end - s.start);
        }
        let mut distinct = true;
        'dup: for i in 0..k {
            for j in (i + 1)..k {
                if groups.get(i) == groups.get(j) && subs[i][idx[i]] == subs[j][idx[j]] {
                    distinct = false;
                    break 'dup;
                }
            }
        }
        let width = (i64::from(max_end) - i64::from(min_start) - total_len).max(0);
        if distinct && width <= i64::from(slop) {
            // Lucene `NearSpansUnordered.width()` is the whole extent of the window, not the
            // gap that `slop` limits, so a perfectly adjacent pair still scores as 1 / (1 + 2).
            out.push(Span::new(min_start, max_end, max_end - min_start));
        }
        idx[min_i] += 1;
        if idx[min_i] >= subs[min_i].len() {
            break;
        }
    }
    canonicalize(&mut out);
    out
}

/// `span_not`: keeps `include` spans NOT overlapping any `[e.start - pre, e.end + post)`.
#[must_use]
pub fn not_spans(include: &[Span], exclude: &[Span], pre: u32, post: u32) -> Vec<Span> {
    if exclude.is_empty() {
        return include.to_vec();
    }
    // `exclude` is canonical (sorted by start): prefix maxima of `end` answer
    // "does any exclude with start - pre < inc.end also satisfy end + post > inc.start".
    let mut prefix_max_end = Vec::with_capacity(exclude.len());
    let mut m = 0_u32;
    for e in exclude {
        m = m.max(e.end);
        prefix_max_end.push(m);
    }
    include
        .iter()
        .filter(|inc| {
            let bound = i64::from(inc.end) + i64::from(pre);
            let n = exclude.partition_point(|e| i64::from(e.start) < bound);
            let overlapped =
                n > 0 && i64::from(prefix_max_end[n - 1]) + i64::from(post) > i64::from(inc.start);
            !overlapped
        })
        .copied()
        .collect()
}

/// `span_containing`: emits `big` spans containing at least one `little` span.
#[must_use]
pub fn containing_spans(little: &[Span], big: &[Span]) -> Vec<Span> {
    if little.is_empty() {
        return Vec::new();
    }
    let mut suffix_min_end = vec![u32::MAX; little.len()];
    let mut m = u32::MAX;
    for (i, l) in little.iter().enumerate().rev() {
        m = m.min(l.end);
        suffix_min_end[i] = m;
    }
    big.iter()
        .filter(|b| {
            let i = little.partition_point(|l| l.start < b.start);
            i < little.len() && suffix_min_end[i] <= b.end
        })
        .copied()
        .collect()
}

/// `span_within`: emits `little` spans enclosed by at least one `big` span.
#[must_use]
pub fn within_spans(little: &[Span], big: &[Span]) -> Vec<Span> {
    if big.is_empty() {
        return Vec::new();
    }
    let mut prefix_max_end = Vec::with_capacity(big.len());
    let mut m = 0_u32;
    for b in big {
        m = m.max(b.end);
        prefix_max_end.push(m);
    }
    little
        .iter()
        .filter(|l| {
            let n = big.partition_point(|b| b.start <= l.start);
            n > 0 && prefix_max_end[n - 1] >= l.end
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
        Self(VecSpanIterator::from_canonical(term_spans(positions)))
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
        Self(VecSpanIterator::from_canonical(or_spans(lists)))
    }
}

impl NearSpanIterator {
    /// Builds ordered (`in_order`) or unordered proximity matches over `children`.
    #[must_use]
    pub fn new(children: Vec<Box<dyn SpanIterator>>, slop: u32, in_order: bool) -> Self {
        Self::with_groups(children, slop, in_order, None)
    }

    /// Like [`Self::new`], with explicit unordered duplicate-clause `groups` (see
    /// [`near_unordered_grouped`]); `None` groups clauses by identical span lists.
    #[must_use]
    pub fn with_groups(
        mut children: Vec<Box<dyn SpanIterator>>,
        slop: u32,
        in_order: bool,
        groups: Option<&[usize]>,
    ) -> Self {
        let lists: Vec<Vec<Span>> = children
            .iter_mut()
            .map(|c| drain_spans(c.as_mut()))
            .collect();
        let spans = if in_order {
            near_ordered(&lists, slop)
        } else if let Some(g) = groups {
            near_unordered_grouped(&lists, slop, g)
        } else {
            near_unordered(&lists, slop)
        };
        Self(VecSpanIterator::from_canonical(spans))
    }
}

impl NotSpanIterator {
    /// Excludes `include` spans overlapping the padded `exclude` spans.
    #[must_use]
    pub fn new(
        mut include: Box<dyn SpanIterator>,
        mut exclude: Box<dyn SpanIterator>,
        pre: u32,
        post: u32,
    ) -> Self {
        let inc = drain_spans(include.as_mut());
        let exc = drain_spans(exclude.as_mut());
        Self(VecSpanIterator::from_canonical(not_spans(
            &inc, &exc, pre, post,
        )))
    }
}

impl FirstSpanIterator {
    /// Keeps spans with `end <= max_end`.
    #[must_use]
    pub fn new(mut inner: Box<dyn SpanIterator>, max_end: u32) -> Self {
        let spans = drain_spans(inner.as_mut());
        Self(VecSpanIterator::from_canonical(first_spans(
            &spans, max_end,
        )))
    }
}

impl ContainingSpanIterator {
    /// Emits `big` spans containing a `little` span.
    #[must_use]
    pub fn new(mut little: Box<dyn SpanIterator>, mut big: Box<dyn SpanIterator>) -> Self {
        let l = drain_spans(little.as_mut());
        let b = drain_spans(big.as_mut());
        Self(VecSpanIterator::from_canonical(containing_spans(&l, &b)))
    }
}

impl WithinSpanIterator {
    /// Emits `little` spans enclosed by a `big` span.
    #[must_use]
    pub fn new(mut little: Box<dyn SpanIterator>, mut big: Box<dyn SpanIterator>) -> Self {
        let l = drain_spans(little.as_mut());
        let b = drain_spans(big.as_mut());
        Self(VecSpanIterator::from_canonical(within_spans(&l, &b)))
    }
}

// ============================================================================
// Term expansion (`span_multi`)
// ============================================================================

/// Expands a `span_multi` inner `prefix` / `wildcard` / `regexp` / `fuzzy` query against `dict`.
pub(crate) fn expand_multi_terms(
    inner: &Query,
    dict: &ScopedTermDict<'_>,
) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
    match inner {
        Query::Prefix(q) => {
            expand_prefix_terms(dict, q.value.as_bytes(), SPAN_MULTI_MAX_EXPANSIONS)
        }
        Query::Wildcard(q) => {
            let dfa = compile_wildcard(&q.value, q.case_insensitive, q.max_determinized_states)?;
            dfa.intersect_term_dict(dict, Some(SPAN_MULTI_MAX_EXPANSIONS))
        }
        Query::Regexp(q) => {
            let dfa = compile_regexp(
                &q.value,
                q.flags,
                q.case_insensitive,
                q.max_determinized_states,
            )?;
            dfa.intersect_term_dict(dict, Some(SPAN_MULTI_MAX_EXPANSIONS))
        }
        Query::Fuzzy(q) => Ok(expand_fuzzy_terms(
            dict,
            &q.value,
            q.fuzziness,
            q.prefix_length,
            q.max_expansions,
            q.transpositions,
        )?
        .into_iter()
        .map(|t| (t.term, t.meta))
        .collect()),
        _ => Err(QuorixError::IllegalArgument {
            reason:
                "[span_multi] [match] must be a [prefix], [wildcard], [regexp], or [fuzzy] query"
                    .to_owned(),
        }),
    }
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
    q.for_each_leaf(&mut |l| leaves.push(l));
    let mut has_multi = false;
    let mut all_terms: Vec<(String, Vec<u8>)> = Vec::new();
    for leaf in leaves {
        match leaf {
            SpanQuery::Term(t) => {
                cache_term_stat(&t.field, t.value.as_bytes(), shard_stats, cache)?;
                all_terms.push((t.field.clone(), t.value.as_bytes().to_vec()));
            }
            SpanQuery::Multi(m) => {
                has_multi = true;
                let field = multi_field(&m.inner);
                for seg in segments {
                    let Some(fid) = seg.field_id_by_name(field, sec) else {
                        continue;
                    };
                    let Some(dict) = seg.term_dict(fid, sec) else {
                        continue;
                    };
                    for (bytes, _) in expand_multi_terms(&m.inner, &dict)? {
                        cache_term_stat(field, &bytes, shard_stats, cache)?;
                        all_terms.push((field.to_owned(), bytes));
                    }
                }
            }
            _ => {}
        }
    }
    if has_multi {
        // Terms expanded in any segment count towards the weight of every segment.
        let mut seen: HashSet<(String, Vec<u8>)> = HashSet::new();
        let mut sum = 0.0_f64;
        let mut first = None;
        for key in all_terms {
            if !seen.insert(key.clone()) {
                continue;
            }
            if let Some((fs, df)) = cache.get(&key) {
                first.get_or_insert(*fs);
                let eff_n = fs.doc_count.max(*df).max(1);
                sum += f64::from(compute_idf(eff_n, (*df).min(eff_n)) as f32);
            }
        }
        if let Some(fs) = first {
            cache.insert((span_sum_key(q), Vec::new()), (fs, sum.to_bits()));
        }
    }
    Ok(())
}

/// Cache field under which the shard-wide idf sum of a span query with multi-term leaves is kept.
fn span_sum_key(q: &SpanQuery) -> String {
    format!("\u{0}span_idf:{q:?}")
}

// ============================================================================
// Segment-local preparation
// ============================================================================

struct Leaf {
    field: String,
    terms: Vec<(Vec<u8>, TermMeta)>,
}

enum Node {
    Empty,
    Leaf(usize),
    Near {
        clauses: Vec<Node>,
        slop: u32,
        in_order: bool,
        /// Structural-duplicate clause groups (unordered distinctness guard).
        groups: Vec<usize>,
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
                .is_some_and(|fi| fi.indexed && fi.field_type == "text" && !fi.has_positions)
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
            });
            Node::Leaf(leaves.len() - 1)
        }
        SpanQuery::Multi(m) => {
            let field = multi_field(&m.inner);
            let Some(fid) = segment.field_id_by_name(field, sec) else {
                return Ok(Node::Empty);
            };
            let Some(dict) = segment.term_dict(fid, sec) else {
                return Ok(Node::Empty);
            };
            let terms = expand_multi_terms(&m.inner, &dict)?;
            if terms.is_empty() {
                return Ok(Node::Empty);
            }
            leaves.push(Leaf {
                field: field.to_owned(),
                terms,
            });
            Node::Leaf(leaves.len() - 1)
        }
        SpanQuery::Near(n) => {
            let mut clauses = Vec::with_capacity(n.clauses.len());
            for c in &n.clauses {
                let p = prepare(c, segment, sec, leaves)?;
                if is_empty(&p) {
                    return Ok(Node::Empty);
                }
                clauses.push(p);
            }
            let mut groups = vec![0_usize; n.clauses.len()];
            for i in 0..n.clauses.len() {
                groups[i] = (0..i)
                    .find(|&j| n.clauses[j].canonical_eq(&n.clauses[i]))
                    .unwrap_or(i);
            }
            Node::Near {
                clauses,
                slop: n.slop,
                in_order: n.in_order,
                groups,
            }
        }
        SpanQuery::Or(o) => {
            let mut clauses = Vec::with_capacity(o.clauses.len());
            for c in &o.clauses {
                let p = prepare(c, segment, sec, leaves)?;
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
            let include = prepare(&n.include, segment, sec, leaves)?;
            if is_empty(&include) {
                return Ok(Node::Empty);
            }
            let exclude = prepare(&n.exclude, segment, sec, leaves)?;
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
            let inner = prepare(&f.inner, segment, sec, leaves)?;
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
            let little = prepare(&c.little, segment, sec, leaves)?;
            let big = prepare(&c.big, segment, sec, leaves)?;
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
            let little = prepare(&c.little, segment, sec, leaves)?;
            let big = prepare(&c.big, segment, sec, leaves)?;
            if is_empty(&little) || is_empty(&big) {
                Node::Empty
            } else {
                Node::Within {
                    little: Box::new(little),
                    big: Box::new(big),
                }
            }
        }
        // Masking only renames the logical field; leaves keep evaluating on their real field.
        SpanQuery::FieldMasking(m) => prepare(&m.inner, segment, sec, leaves)?,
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
                && let Some(view) = self.segment.positions_offsets(fid, self.sec)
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
                groups,
            } => {
                let kids = self.build_all(clauses, leaves, doc_id)?;
                Box::new(NearSpanIterator::with_groups(
                    kids,
                    *slop,
                    *in_order,
                    Some(groups),
                ))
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
    leaves: &[Leaf],
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    cache: &TermStatCache,
) -> (f64, ShardFieldStats) {
    let mut seen: HashSet<(&str, &[u8])> = HashSet::new();
    let mut sum = 0.0_f64;
    let mut scoring_stats: Option<ShardFieldStats> = None;
    for (li, leaf) in leaves.iter().enumerate() {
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
            let (fs, df) = cache.get(&(leaf.field.clone(), bytes.clone())).map_or_else(
                || (seg_fs(), u64::from(meta.doc_freq)),
                |(fs, df)| (*fs, *df),
            );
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
    for leaf in leaves {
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
    let root = prepare(q, segment, sec, &mut leaves)?;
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
        let (mut sum_idf, fs) = sum_idf_and_field_stats(&leaves, segment, sec, term_stat_cache);
        let mut has_multi = false;
        q.for_each_leaf(&mut |l| has_multi |= matches!(l, SpanQuery::Multi(_)));
        if has_multi && let Some((_, bits)) = term_stat_cache.get(&(span_sum_key(q), Vec::new())) {
            sum_idf = f64::from_bits(*bits);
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
        let norms = leaves
            .first()
            .and_then(|l| segment.field_id_by_name(&l.field, sec))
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
    fn canonicalize_sorts_and_dedups_keeping_min_width() {
        let mut v = vec![Span::new(2, 3, 5), Span::new(0, 1, 0), Span::new(2, 3, 1)];
        canonicalize(&mut v);
        assert_eq!(v, vec![Span::new(0, 1, 0), Span::new(2, 3, 1)]);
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
    fn ordered_near_rejects_reverse_order() {
        let a = terms(&[5]);
        let b = terms(&[2]);
        assert!(near_ordered(&[a, b], 10).is_empty());
    }

    #[test]
    fn unordered_near_accepts_reverse_and_distinct_same_term() {
        let a = terms(&[5]);
        let b = terms(&[2]);
        let m = near_unordered(&[a, b], 2);
        assert_eq!(m, vec![Span::new(2, 6, 4)]);
        let x = terms(&[3]);
        assert!(near_unordered(&[x.clone(), x], 5).is_empty());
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
        assert!((f - 2.0 / 3.0).abs() < 1e-12);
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
        assert_eq!(not_spans(&inc, &exc, 2, 0).len(), 0);
        assert_eq!(not_spans(&inc, &exc, 1, 0).len(), 1);
        let exc = terms(&[3]);
        assert_eq!(not_spans(&inc, &exc, 0, 2).len(), 0);
        assert_eq!(not_spans(&inc, &exc, 0, 1).len(), 1);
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
