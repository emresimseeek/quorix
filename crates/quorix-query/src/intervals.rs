//! Lucene 10 linear-time minimal-interval query engine.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext` so tombstones
//! (`.del`), DLS, and FLS are enforced fail-closed at the storage boundary.
//!
//! Every [`IntervalIterator`] guarantees minimal, non-dominated intervals in strictly increasing
//! `start` and `end` order (`prev.start < cur.start && prev.end < cur.end`). Each sub-iterator
//! advances strictly forward with zero backtracking, giving linear-time execution on nested
//! `all_of` / `any_of` trees even over highly repetitive text.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::rc::Rc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{PositionOccurrence, ScopedPositionsReader, SegmentReader, TermMeta};

use crate::automaton::{
    DEFAULT_FUZZY_MAX_EXPANSIONS, DEFAULT_MAX_DETERMINIZED_STATES, compile_regexp,
    compile_wildcard, expand_fuzzy_terms,
};
use crate::batch::{ScoreBuffer, SelectionMask};
use crate::dsl::{
    IntervalAllOfRule, IntervalAnyOfRule, IntervalFilter, IntervalFuzzyRule, IntervalMatchRule,
    IntervalPrefixRule, IntervalRegexpRule, IntervalRule, IntervalWildcardRule, IntervalsQuery,
};
use crate::exec::QueryExecutionStats;
use crate::phrase::{analyze_phrase_tokens, expand_prefix_terms};
use crate::script_exec::{CompiledSearchScript, ScriptParam, ScriptValue};
use quorix_painless::ScriptContext;

/// Default Lucene 10 saturating interval scoring parameter (`k1 = 1.2`).
pub const DEFAULT_INTERVAL_K1: f32 = 1.0;

/// Default expansion cap for `prefix` / `wildcard` interval leaves.
const DEFAULT_INTERVAL_MAX_EXPANSIONS: usize = 1_024;

/// A single minimal, non-dominated position interval `[start, end]` inside a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    /// Inclusive start token position (`>= 0`).
    pub start: i32,
    /// Inclusive end token position (`>= start`).
    pub end: i32,
    /// Total internal gap count (`>= 0`).
    pub gaps: i32,
}

impl Interval {
    /// Creates a new interval.
    #[inline]
    #[must_use]
    pub const fn new(start: i32, end: i32, gaps: i32) -> Self {
        Self { start, end, gaps }
    }
}

/// Lucene 10 minimal-interval iterator.
///
/// Implementations yield intervals with strictly increasing `start` and `end`.
pub trait IntervalIterator {
    /// Advances to the next minimal, non-dominated interval, or `None` when exhausted.
    fn next_interval(&mut self) -> Option<Interval>;
}

/// Computes Lucene 10 saturating interval score: `boost * (1 - k1 / (k1 + freq))`, in the
/// order of operations of Lucene.
///
/// Strictly monotonic in `freq` and bounded above by `boost`.
#[must_use]
#[inline]
pub fn score_interval_freq(freq: f32, boost: f32, k1: f32) -> f32 {
    if freq <= 0.0 || boost == 0.0 {
        return 0.0;
    }
    boost * (1.0 - k1 / (k1 + freq))
}

/// Accumulates sloppy interval frequency across all minimal intervals emitted by `iter`.
///
/// Each interval contributes `1.0 / (1.0 + iv.gaps)`. Returns `(matched_any, freq)`.
#[must_use]
pub fn accumulate_interval_freq(iter: &mut dyn IntervalIterator) -> (bool, f32) {
    let mut matched = false;
    let mut freq = 0.0_f32;
    while let Some(iv) = iter.next_interval() {
        matched = true;
        // Lucene adds a double to a float: every step is rounded.
        freq = (f64::from(freq) + 1.0 / (1.0 + f64::from(iv.gaps.max(0)))) as f32;
    }
    (matched, freq)
}

// ============================================================================
// Core Linear-Time Minimal Interval Iterators
// ============================================================================

/// Iterator yielding zero intervals.
#[derive(Debug, Default)]
pub struct EmptyIntervalIterator;

impl IntervalIterator for EmptyIntervalIterator {
    #[inline]
    fn next_interval(&mut self) -> Option<Interval> {
        None
    }
}

/// Leaf iterator over a sorted, deduplicated list of document token positions.
#[derive(Debug, Clone)]
pub struct TermIntervalIterator {
    positions: Vec<u32>,
    idx: usize,
}

impl TermIntervalIterator {
    /// Creates a new iterator from `positions` (sorts & deduplicates if needed).
    #[must_use]
    pub fn new(mut positions: Vec<u32>) -> Self {
        if positions.len() > 1 {
            positions.sort_unstable();
            positions.dedup();
        }
        Self { positions, idx: 0 }
    }

    /// Creates a new iterator assuming `positions` is already strictly ascending.
    #[must_use]
    pub fn from_sorted_unique(positions: Vec<u32>) -> Self {
        Self { positions, idx: 0 }
    }
}

impl IntervalIterator for TermIntervalIterator {
    #[inline]
    fn next_interval(&mut self) -> Option<Interval> {
        let &pos = self.positions.get(self.idx)?;
        self.idx += 1;
        let p = i32::try_from(pos).unwrap_or(i32::MAX);
        Some(Interval::new(p, p, 0))
    }
}

/// Wraps any [`IntervalIterator`] and retains only intervals with `gaps <= max_gaps`.
pub struct MaxGapsIntervalIterator {
    inner: Box<dyn IntervalIterator>,
    max_gaps: i32,
}

impl MaxGapsIntervalIterator {
    /// Wraps `inner` with an inclusive upper bound `max_gaps` (`< 0` means unbounded).
    #[allow(clippy::new_ret_no_self)]
    #[must_use]
    pub fn new(inner: Box<dyn IntervalIterator>, max_gaps: i32) -> Box<dyn IntervalIterator> {
        if max_gaps < 0 {
            inner
        } else {
            Box::new(Self { inner, max_gaps })
        }
    }
}

impl IntervalIterator for MaxGapsIntervalIterator {
    fn next_interval(&mut self) -> Option<Interval> {
        while let Some(iv) = self.inner.next_interval() {
            if iv.gaps <= self.max_gaps {
                return Some(iv);
            }
        }
        None
    }
}

/// Linear-time ordered conjunction iterator (`all_of` with `ordered: true`).
///
/// Each child interval starts strictly after the previous child ends (`cur[i-1].end < cur[i].start`).
/// On every step, child positions are pulled forward up to `cur[i+1].start` to minimize the span
/// without backtracking.
pub struct OrderedIntervalIterator {
    subs: Vec<Box<dyn IntervalIterator>>,
    cur: Vec<Interval>,
    peeked: Vec<Option<Interval>>,
    initialized: bool,
    exhausted: bool,
}

impl OrderedIntervalIterator {
    /// Builds an ordered conjunction iterator from `subs`.
    #[allow(clippy::new_ret_no_self)]
    #[must_use]
    pub fn new(subs: Vec<Box<dyn IntervalIterator>>) -> Box<dyn IntervalIterator> {
        match subs.len() {
            0 => Box::new(EmptyIntervalIterator),
            1 => subs.into_iter().next().expect("len == 1"),
            n => Box::new(Self {
                subs,
                cur: vec![Interval::new(0, 0, 0); n],
                peeked: vec![None; n],
                initialized: false,
                exhausted: false,
            }),
        }
    }

    #[inline]
    fn pull(&mut self, i: usize) -> Option<Interval> {
        if let Some(p) = self.peeked[i].take() {
            Some(p)
        } else {
            self.subs[i].next_interval()
        }
    }

    fn init(&mut self) -> bool {
        self.initialized = true;
        let Some(first) = self.pull(0) else {
            self.exhausted = true;
            return false;
        };
        self.cur[0] = first;
        for i in 1..self.subs.len() {
            let prev_end = self.cur[i - 1].end;
            loop {
                let Some(next) = self.pull(i) else {
                    self.exhausted = true;
                    return false;
                };
                if next.start > prev_end {
                    self.cur[i] = next;
                    break;
                }
            }
        }
        true
    }

    fn minimize_from_left(&mut self) {
        let k = self.subs.len();
        for i in (0..(k - 1)).rev() {
            let limit = self.cur[i + 1].start;
            while let Some(next) = self.pull(i) {
                if next.end < limit {
                    self.cur[i] = next;
                } else {
                    self.peeked[i] = Some(next);
                    break;
                }
            }
        }
    }

    fn current_interval(&self) -> Interval {
        let start = self.cur[0].start;
        let end = self.cur[self.cur.len() - 1].end;
        let mut gaps = self.cur[0].gaps;
        for i in 1..self.cur.len() {
            let between = (self.cur[i].start - self.cur[i - 1].end - 1).max(0);
            gaps = gaps
                .saturating_add(self.cur[i].gaps)
                .saturating_add(between);
        }
        Interval::new(start, end, gaps)
    }
}

impl IntervalIterator for OrderedIntervalIterator {
    fn next_interval(&mut self) -> Option<Interval> {
        if self.exhausted {
            return None;
        }
        if !self.initialized {
            if !self.init() {
                return None;
            }
        } else {
            // Advance sub[0] strictly past its previous position, then propagate forward.
            let Some(next0) = self.pull(0) else {
                self.exhausted = true;
                return None;
            };
            self.cur[0] = next0;
            for i in 1..self.subs.len() {
                if self.cur[i].start > self.cur[i - 1].end {
                    break;
                }
                let prev_end = self.cur[i - 1].end;
                loop {
                    let Some(next) = self.pull(i) else {
                        self.exhausted = true;
                        return None;
                    };
                    if next.start > prev_end {
                        self.cur[i] = next;
                        break;
                    }
                }
            }
        }

        self.minimize_from_left();
        Some(self.current_interval())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct UnorderedHeapItem {
    start: i32,
    end: i32,
    gaps: i32,
    idx: usize,
}

/// Linear-time unordered conjunction iterator (`all_of` with `ordered: false`).
///
/// Uses a min-heap ordered by `(start ASC, end ASC, idx ASC)` and shrinks the left boundary
/// whenever advancing the smallest-`start` sub-iterator does not increase `max_end`.
pub struct UnorderedIntervalIterator {
    subs: Vec<Box<dyn IntervalIterator>>,
    active: Vec<Interval>,
    heap: BinaryHeap<Reverse<UnorderedHeapItem>>,
    span_buf: Vec<(i32, i32)>,
    max_end: i32,
    last_emitted_start: i32,
    initialized: bool,
    exhausted: bool,
}

impl UnorderedIntervalIterator {
    /// Builds an unordered conjunction iterator from `subs`.
    #[allow(clippy::new_ret_no_self)]
    #[must_use]
    pub fn new(subs: Vec<Box<dyn IntervalIterator>>) -> Box<dyn IntervalIterator> {
        match subs.len() {
            0 => Box::new(EmptyIntervalIterator),
            1 => subs.into_iter().next().expect("len == 1"),
            n => Box::new(Self {
                subs,
                active: vec![Interval::new(0, 0, 0); n],
                heap: BinaryHeap::with_capacity(n),
                span_buf: Vec::with_capacity(n),
                max_end: i32::MIN,
                last_emitted_start: -1,
                initialized: false,
                exhausted: false,
            }),
        }
    }

    fn init(&mut self) -> bool {
        self.initialized = true;
        self.max_end = i32::MIN;
        for i in 0..self.subs.len() {
            let Some(iv) = self.subs[i].next_interval() else {
                self.exhausted = true;
                return false;
            };
            self.active[i] = iv;
            self.max_end = self.max_end.max(iv.end);
            self.heap.push(Reverse(UnorderedHeapItem {
                start: iv.start,
                end: iv.end,
                gaps: iv.gaps,
                idx: i,
            }));
        }
        true
    }

    fn compute_gaps(&mut self) -> i32 {
        let mut sum_gaps = 0_i32;
        self.span_buf.clear();
        for iv in &self.active {
            sum_gaps = sum_gaps.saturating_add(iv.gaps);
            self.span_buf.push((iv.start, iv.end));
        }
        self.span_buf.sort_unstable();
        let mut covered_end = self.span_buf[0].1;
        let mut between_gaps = 0_i32;
        for &(s, e) in &self.span_buf[1..] {
            if s > covered_end.saturating_add(1) {
                between_gaps = between_gaps.saturating_add(s - covered_end - 1);
            }
            covered_end = covered_end.max(e);
        }
        sum_gaps.saturating_add(between_gaps)
    }
}

impl IntervalIterator for UnorderedIntervalIterator {
    fn next_interval(&mut self) -> Option<Interval> {
        if self.exhausted {
            return None;
        }
        if !self.initialized && !self.init() {
            return None;
        }

        loop {
            let Reverse(top) = self.heap.peek().copied()?;
            let cand_start = top.start;
            let cand_end = self.max_end;

            // Advance the sub-iterator with the smallest `start`.
            let Reverse(popped) = self.heap.pop()?;
            match self.subs[popped.idx].next_interval() {
                Some(next) => {
                    // Wait to emit until we cannot shrink `start` without growing `end`,
                    // and guarantee `cand_start > last_emitted_start`.
                    let should_emit = cand_start > self.last_emitted_start && next.end > cand_end;
                    let gaps = if should_emit { self.compute_gaps() } else { 0 };
                    self.active[popped.idx] = next;
                    self.max_end = self.max_end.max(next.end);
                    self.heap.push(Reverse(UnorderedHeapItem {
                        start: next.start,
                        end: next.end,
                        gaps: next.gaps,
                        idx: popped.idx,
                    }));
                    if should_emit {
                        self.last_emitted_start = cand_start;
                        return Some(Interval::new(cand_start, cand_end, gaps));
                    }
                }
                None => {
                    self.exhausted = true;
                    if cand_start > self.last_emitted_start {
                        let gaps = self.compute_gaps();
                        self.last_emitted_start = cand_start;
                        return Some(Interval::new(cand_start, cand_end, gaps));
                    }
                    return None;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DisjunctionHeapItem {
    end: i32,
    start: i32,
    gaps: i32,
    idx: usize,
}

impl Ord for DisjunctionHeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap by (end ASC, start DESC, gaps ASC, idx ASC) via reversed ordering.
        other
            .end
            .cmp(&self.end)
            .then_with(|| self.start.cmp(&other.start))
            .then_with(|| other.gaps.cmp(&self.gaps))
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for DisjunctionHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Linear-time disjunction iterator (`any_of`).
///
/// Uses a min-heap ordered by `(end ASC, start DESC, gaps ASC)` and drops any dominated interval
/// whose `start <= last_emitted_start` (since its `end >= last_emitted_end`).
pub struct DisjunctionIntervalIterator {
    subs: Vec<Box<dyn IntervalIterator>>,
    heap: BinaryHeap<DisjunctionHeapItem>,
    last_emitted_start: i32,
    initialized: bool,
}

impl DisjunctionIntervalIterator {
    /// Builds a disjunction iterator from `subs`.
    #[allow(clippy::new_ret_no_self)]
    #[must_use]
    pub fn new(subs: Vec<Box<dyn IntervalIterator>>) -> Box<dyn IntervalIterator> {
        match subs.len() {
            0 => Box::new(EmptyIntervalIterator),
            1 => subs.into_iter().next().expect("len == 1"),
            n => Box::new(Self {
                subs,
                heap: BinaryHeap::with_capacity(n),
                last_emitted_start: -1,
                initialized: false,
            }),
        }
    }

    fn init(&mut self) {
        self.initialized = true;
        for i in 0..self.subs.len() {
            if let Some(iv) = self.subs[i].next_interval() {
                self.heap.push(DisjunctionHeapItem {
                    end: iv.end,
                    start: iv.start,
                    gaps: iv.gaps,
                    idx: i,
                });
            }
        }
    }
}

impl IntervalIterator for DisjunctionIntervalIterator {
    fn next_interval(&mut self) -> Option<Interval> {
        if !self.initialized {
            self.init();
        }
        while let Some(top) = self.heap.pop() {
            if let Some(next) = self.subs[top.idx].next_interval() {
                self.heap.push(DisjunctionHeapItem {
                    end: next.end,
                    start: next.start,
                    gaps: next.gaps,
                    idx: top.idx,
                });
            }
            if top.start > self.last_emitted_start {
                self.last_emitted_start = top.start;
                return Some(Interval::new(top.start, top.end, top.gaps));
            }
        }
        None
    }
}

/// Relational operator backing [`FilteringIntervalIterator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterRelation {
    /// `source.start > filter.end`
    After,
    /// `source.end < filter.start`
    Before,
    /// `filter.start <= source.start && source.end <= filter.end`
    ContainedBy,
    /// `source.start <= filter.start && filter.end <= source.end`
    Containing,
    /// Negation of [`Self::ContainedBy`].
    NotContainedBy,
    /// Negation of [`Self::Containing`].
    NotContaining,
    /// `filter.start <= source.end && source.start <= filter.end`
    Overlapping,
    /// Negation of [`Self::Overlapping`].
    NotOverlapping,
    /// The filter is a script ([`PreparedRule::ScriptFilter`]), not an interval source.
    Script,
}

/// Linear-time relational filter iterator implementing all 8 Lucene 10 boundary predicates.
pub struct FilteringIntervalIterator {
    source: Box<dyn IntervalIterator>,
    filter: Box<dyn IntervalIterator>,
    filter_cur: Option<Interval>,
    filter_started: bool,
    relation: FilterRelation,
}

impl FilteringIntervalIterator {
    /// Wraps `source` with a relational `filter` iterator.
    #[allow(clippy::new_ret_no_self)]
    #[must_use]
    pub fn new(
        source: Box<dyn IntervalIterator>,
        filter: Box<dyn IntervalIterator>,
        relation: FilterRelation,
    ) -> Box<dyn IntervalIterator> {
        Box::new(Self {
            source,
            filter,
            filter_cur: None,
            filter_started: false,
            relation,
        })
    }

    #[inline]
    fn ensure_filter_started(&mut self) -> Option<Interval> {
        if !self.filter_started {
            self.filter_started = true;
            self.filter_cur = self.filter.next_interval();
        }
        self.filter_cur
    }

    #[inline]
    fn advance_filter(&mut self) -> Option<Interval> {
        self.filter_cur = self.filter.next_interval();
        self.filter_cur
    }

    fn matches(&mut self, s: Interval) -> bool {
        let mut f = self.ensure_filter_started();
        match self.relation {
            FilterRelation::After => {
                // First filter interval has the smallest `end`; if it ends strictly before
                // `s.start`, `s` is after `f`.
                matches!(f, Some(fv) if fv.end < s.start)
            }
            FilterRelation::Before => {
                while let Some(fv) = f {
                    if fv.start > s.end {
                        return true;
                    }
                    f = self.advance_filter();
                }
                false
            }
            FilterRelation::ContainedBy => {
                while let Some(fv) = f {
                    if fv.end >= s.end {
                        return fv.start <= s.start;
                    }
                    f = self.advance_filter();
                }
                false
            }
            FilterRelation::Containing => {
                while let Some(fv) = f {
                    if fv.start >= s.start {
                        return fv.end <= s.end;
                    }
                    f = self.advance_filter();
                }
                false
            }
            FilterRelation::NotContainedBy => {
                while let Some(fv) = f {
                    if fv.end >= s.end {
                        return fv.start > s.start;
                    }
                    f = self.advance_filter();
                }
                true
            }
            FilterRelation::NotContaining => {
                while let Some(fv) = f {
                    if fv.start >= s.start {
                        return fv.end > s.end;
                    }
                    f = self.advance_filter();
                }
                true
            }
            FilterRelation::Overlapping => {
                while let Some(fv) = f {
                    if fv.end >= s.start {
                        return fv.start <= s.end;
                    }
                    f = self.advance_filter();
                }
                false
            }
            FilterRelation::NotOverlapping => {
                while let Some(fv) = f {
                    if fv.end >= s.start {
                        return fv.start > s.end;
                    }
                    f = self.advance_filter();
                }
                true
            }
            FilterRelation::Script => true,
        }
    }
}

impl IntervalIterator for FilteringIntervalIterator {
    fn next_interval(&mut self) -> Option<Interval> {
        while let Some(s) = self.source.next_interval() {
            if self.matches(s) {
                return Some(s);
            }
        }
        None
    }
}

// ============================================================================
// Two-Phase Segment Execution
// ============================================================================

/// Pre-resolved term metadata for a single leaf interval rule on one segment.
struct PreparedTermGroup {
    field: String,
    metas: Vec<TermMeta>,
}

/// Upper bound on `unordered_no_overlap` clauses: the fold rebuilds its left side twice per step.
const MAX_NO_OVERLAP_CHILDREN: usize = 8;

enum Children<'a> {
    Slots(&'a [PreparedTermGroup]),
    Rules(&'a [PreparedRule]),
}

impl Children<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Slots(s) => s.len(),
            Self::Rules(r) => r.len(),
        }
    }
}

/// Script of an interval `script` filter, compiled once per window.
struct ScriptFilter {
    script: RefCell<CompiledSearchScript>,
    error: RefCell<Option<QuorixError>>,
}

/// Keeps the intervals of `source` for which the script answers `true`.
struct ScriptFilteringIterator {
    source: Box<dyn IntervalIterator>,
    filter: Rc<ScriptFilter>,
}

impl IntervalIterator for ScriptFilteringIterator {
    fn next_interval(&mut self) -> Option<Interval> {
        while let Some(s) = self.source.next_interval() {
            if self.filter.error.borrow().is_some() {
                return None;
            }
            let interval = ScriptParam::Object(BTreeMap::from([
                ("start".to_owned(), ScriptParam::Int(i64::from(s.start))),
                ("end".to_owned(), ScriptParam::Int(i64::from(s.end))),
                ("gaps".to_owned(), ScriptParam::Int(i64::from(s.gaps))),
            ]));
            let verdict = self
                .filter
                .script
                .borrow_mut()
                .eval_with_params(&[("interval".to_owned(), interval)], None);
            match verdict {
                Ok(ScriptValue::Bool(true)) => return Some(s),
                Ok(ScriptValue::Bool(false)) => {}
                Ok(_) => {
                    *self.filter.error.borrow_mut() = Some(QuorixError::IllegalArgument {
                        reason: "interval filter script must return a boolean".to_owned(),
                    });
                    return None;
                }
                Err(err) => {
                    *self.filter.error.borrow_mut() = Some(err);
                    return None;
                }
            }
        }
        None
    }
}

/// First error a script filter hit while it ran, if any.
fn take_script_error(rule: &PreparedRule) -> Option<QuorixError> {
    match rule {
        PreparedRule::ScriptFilter(f) => f.error.borrow_mut().take(),
        PreparedRule::Empty | PreparedRule::TermUnion { .. } => None,
        PreparedRule::Match { filter, .. } => {
            filter.as_deref().and_then(|f| take_script_error(&f.1))
        }
        PreparedRule::AllOf { rules, filter, .. } => rules
            .iter()
            .find_map(take_script_error)
            .or_else(|| filter.as_deref().and_then(|f| take_script_error(&f.1))),
        PreparedRule::AnyOf { rules, filter } => rules
            .iter()
            .find_map(take_script_error)
            .or_else(|| filter.as_deref().and_then(|f| take_script_error(&f.1))),
    }
}

enum PreparedRule {
    Empty,
    ScriptFilter(Rc<ScriptFilter>),
    Match {
        /// Each slot holds one or more terms (for `pos_inc == 0` query synonyms).
        slots: Vec<PreparedTermGroup>,
        max_gaps: i32,
        ordered: bool,
        no_overlap: bool,
        filter: Option<Box<(FilterRelation, PreparedRule)>>,
    },
    TermUnion {
        group: PreparedTermGroup,
    },
    AllOf {
        rules: Vec<PreparedRule>,
        max_gaps: i32,
        ordered: bool,
        no_overlap: bool,
        filter: Option<Box<(FilterRelation, PreparedRule)>>,
    },
    AnyOf {
        rules: Vec<PreparedRule>,
        filter: Option<Box<(FilterRelation, PreparedRule)>>,
    },
}

fn prepare_rule(
    rule: &IntervalRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<PreparedRule> {
    match rule {
        IntervalRule::Match(r) => prepare_match_rule(r, default_field, segment, sec, analyzers),
        IntervalRule::Prefix(r) => prepare_prefix_rule(r, default_field, segment, sec, analyzers),
        IntervalRule::Wildcard(r) => {
            prepare_wildcard_rule(r, default_field, segment, sec, analyzers)
        }
        IntervalRule::Fuzzy(r) => prepare_fuzzy_rule(r, default_field, segment, sec, analyzers),
        IntervalRule::Regexp(r) => prepare_regexp_rule(r, default_field, segment, sec),
        IntervalRule::AllOf(r) => prepare_all_of_rule(r, default_field, segment, sec, analyzers),
        IntervalRule::AnyOf(r) => prepare_any_of_rule(r, default_field, segment, sec, analyzers),
    }
}

fn resolve_analyzer_owned(
    explicit: Option<&str>,
    field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> String {
    if let Some(name) = explicit {
        return name.to_owned();
    }
    if let Some(fid) = segment.field_id_by_name(field, sec)
        && let Some(info) = segment.field_info(fid, sec)
        && let Some(name) = &info.analyzer
    {
        return name.clone();
    }
    "standard".to_owned()
}

fn prepare_match_rule(
    r: &IntervalMatchRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<PreparedRule> {
    let field = r.use_field.as_deref().unwrap_or(default_field);
    if r.use_field.is_some() {
        require_positions(field, segment, sec)?;
    }
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let Some(dict) = segment.term_dict(fid, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let analyzer_name = resolve_analyzer_owned(r.analyzer.as_deref(), field, segment, sec);
    let tokens = analyze_phrase_tokens(analyzers, &analyzer_name, &r.query)?;
    if tokens.is_empty() {
        return Ok(PreparedRule::Empty);
    }

    // Group `pos_inc == 0` synonyms sharing the same relative position into a single slot.
    let mut grouped: Vec<(u32, Vec<String>)> = Vec::new();
    for tok in tokens {
        if let Some((last_pos, terms)) = grouped.last_mut()
            && *last_pos == tok.rel_pos
        {
            if !terms.iter().any(|t| t == &tok.term) {
                terms.push(tok.term);
            }
        } else {
            grouped.push((tok.rel_pos, vec![tok.term]));
        }
    }

    let mut slots = Vec::with_capacity(grouped.len());
    for (_, terms) in grouped {
        let mut metas = Vec::new();
        for term in terms {
            if let Some(meta) = dict.seek_exact(term.as_bytes())? {
                metas.push(meta);
            }
        }
        if metas.is_empty() {
            return Ok(PreparedRule::Empty);
        }
        slots.push(PreparedTermGroup {
            field: field.to_owned(),
            metas,
        });
    }

    let filter = prepare_opt_filter(r.filter.as_deref(), default_field, segment, sec, analyzers)?;
    Ok(PreparedRule::Match {
        slots,
        max_gaps: r.max_gaps,
        ordered: r.ordered,
        no_overlap: r.no_overlap,
        filter,
    })
}

fn prepare_prefix_rule(
    r: &IntervalPrefixRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<PreparedRule> {
    let field = r.use_field.as_deref().unwrap_or(default_field);
    if r.use_field.is_some() {
        require_positions(field, segment, sec)?;
    }
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let Some(dict) = segment.term_dict(fid, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let prefix = maybe_analyze_single_term(
        &r.prefix,
        r.analyzer.as_deref(),
        field,
        segment,
        sec,
        analyzers,
    )?;
    let expanded = expand_prefix_terms(&dict, prefix.as_bytes(), DEFAULT_INTERVAL_MAX_EXPANSIONS)?;
    if expanded.is_empty() {
        return Ok(PreparedRule::Empty);
    }
    let metas = expanded.into_iter().map(|(_, m)| m).collect();
    Ok(PreparedRule::TermUnion {
        group: PreparedTermGroup {
            field: field.to_owned(),
            metas,
        },
    })
}

fn prepare_wildcard_rule(
    r: &IntervalWildcardRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<PreparedRule> {
    let field = r.use_field.as_deref().unwrap_or(default_field);
    if r.use_field.is_some() {
        require_positions(field, segment, sec)?;
    }
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let Some(dict) = segment.term_dict(fid, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let _ = (r.analyzer.as_deref(), analyzers);
    let dfa = compile_wildcard(&r.pattern, false, DEFAULT_MAX_DETERMINIZED_STATES)?;
    let expanded = dfa.intersect_term_dict(&dict, Some(DEFAULT_INTERVAL_MAX_EXPANSIONS))?;
    if expanded.is_empty() {
        return Ok(PreparedRule::Empty);
    }
    let metas = expanded.into_iter().map(|(_, m)| m).collect();
    Ok(PreparedRule::TermUnion {
        group: PreparedTermGroup {
            field: field.to_owned(),
            metas,
        },
    })
}

fn prepare_regexp_rule(
    r: &IntervalRegexpRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<PreparedRule> {
    let field = r.use_field.as_deref().unwrap_or(default_field);
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let Some(dict) = segment.term_dict(fid, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let dfa = compile_regexp(
        &r.pattern,
        r.flags,
        r.case_insensitive,
        DEFAULT_MAX_DETERMINIZED_STATES,
    )?;
    let cap = r.max_expansions.unwrap_or(DEFAULT_INTERVAL_MAX_EXPANSIONS);
    let expanded = dfa.intersect_term_dict(&dict, Some(cap))?;
    if expanded.is_empty() {
        return Ok(PreparedRule::Empty);
    }
    let metas = expanded.into_iter().map(|(_, m)| m).collect();
    Ok(PreparedRule::TermUnion {
        group: PreparedTermGroup {
            field: field.to_owned(),
            metas,
        },
    })
}

fn prepare_fuzzy_rule(
    r: &IntervalFuzzyRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<PreparedRule> {
    let field = r.use_field.as_deref().unwrap_or(default_field);
    if r.use_field.is_some() {
        require_positions(field, segment, sec)?;
    }
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let Some(dict) = segment.term_dict(fid, sec) else {
        return Ok(PreparedRule::Empty);
    };
    let term = maybe_analyze_single_term(
        &r.term,
        r.analyzer.as_deref(),
        field,
        segment,
        sec,
        analyzers,
    )?;
    let expanded = expand_fuzzy_terms(
        &dict,
        &term,
        r.fuzziness,
        r.prefix_length,
        DEFAULT_FUZZY_MAX_EXPANSIONS,
        r.transpositions,
    )?;
    if expanded.is_empty() {
        return Ok(PreparedRule::Empty);
    }
    let metas = expanded.into_iter().map(|t| t.meta).collect();
    Ok(PreparedRule::TermUnion {
        group: PreparedTermGroup {
            field: field.to_owned(),
            metas,
        },
    })
}

fn prepare_all_of_rule(
    r: &IntervalAllOfRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<PreparedRule> {
    if r.intervals.is_empty() {
        return Ok(PreparedRule::Empty);
    }
    let mut rules = Vec::with_capacity(r.intervals.len());
    for child in &r.intervals {
        let prepared = prepare_rule(child, default_field, segment, sec, analyzers)?;
        if matches!(prepared, PreparedRule::Empty) {
            return Ok(PreparedRule::Empty);
        }
        rules.push(prepared);
    }
    let filter = prepare_opt_filter(r.filter.as_deref(), default_field, segment, sec, analyzers)?;
    Ok(PreparedRule::AllOf {
        rules,
        max_gaps: r.max_gaps,
        ordered: r.ordered,
        no_overlap: r.no_overlap,
        filter,
    })
}

fn prepare_any_of_rule(
    r: &IntervalAnyOfRule,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<PreparedRule> {
    let mut rules = Vec::with_capacity(r.intervals.len());
    for child in &r.intervals {
        let prepared = prepare_rule(child, default_field, segment, sec, analyzers)?;
        if !matches!(prepared, PreparedRule::Empty) {
            rules.push(prepared);
        }
    }
    if rules.is_empty() {
        return Ok(PreparedRule::Empty);
    }
    let filter = prepare_opt_filter(r.filter.as_deref(), default_field, segment, sec, analyzers)?;
    Ok(PreparedRule::AnyOf { rules, filter })
}

fn prepare_opt_filter(
    filter: Option<&IntervalFilter>,
    default_field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Option<Box<(FilterRelation, PreparedRule)>>> {
    let Some(f) = filter else {
        return Ok(None);
    };
    let relation = match f {
        IntervalFilter::After(_) => FilterRelation::After,
        IntervalFilter::Before(_) => FilterRelation::Before,
        IntervalFilter::ContainedBy(_) => FilterRelation::ContainedBy,
        IntervalFilter::Containing(_) => FilterRelation::Containing,
        IntervalFilter::NotContainedBy(_) => FilterRelation::NotContainedBy,
        IntervalFilter::NotContaining(_) => FilterRelation::NotContaining,
        IntervalFilter::Overlapping(_) => FilterRelation::Overlapping,
        IntervalFilter::NotOverlapping(_) => FilterRelation::NotOverlapping,
        IntervalFilter::Script(_) => FilterRelation::Script,
    };
    if let IntervalFilter::Script(spec) = f {
        let mut wrapped = spec.clone();
        wrapped.source = format!("def interval = params.interval; {}", spec.source);
        let script = CompiledSearchScript::compile(&wrapped, ScriptContext::Filter)?;
        return Ok(Some(Box::new((
            FilterRelation::Script,
            PreparedRule::ScriptFilter(Rc::new(ScriptFilter {
                script: RefCell::new(script),
                error: RefCell::new(None),
            })),
        ))));
    }
    let Some(inner) = f.rule() else {
        return Ok(None);
    };
    let rule = prepare_rule(inner, default_field, segment, sec, analyzers)?;
    Ok(Some(Box::new((relation, rule))))
}

fn maybe_analyze_single_term(
    text: &str,
    explicit_analyzer: Option<&str>,
    field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<String> {
    if let Some(name) = explicit_analyzer {
        let tokens = analyze_phrase_tokens(analyzers, name, text)?;
        if let Some(first) = tokens.into_iter().next() {
            return Ok(first.term);
        }
        return Ok(text.to_owned());
    }
    let _ = (field, segment, sec);
    Ok(text.to_owned())
}

/// Phase 1: computes a sound doc-ID approximation mask over `[base_doc, base_doc + 1024)`.
fn approx_rule_mask(
    rule: &PreparedRule,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<SelectionMask> {
    if active_mask.is_empty() {
        return Ok(SelectionMask::new_empty());
    }
    match rule {
        PreparedRule::Empty => Ok(SelectionMask::new_empty()),
        PreparedRule::ScriptFilter(_) => Ok(*active_mask),
        PreparedRule::TermUnion { group } => {
            approx_term_group(group, segment, sec, base_doc, active_mask, stats)
        }
        PreparedRule::Match { slots, filter, .. } => {
            let mut mask = *active_mask;
            for slot in slots {
                if mask.is_empty() {
                    return Ok(mask);
                }
                let slot_mask = approx_term_group(slot, segment, sec, base_doc, &mask, stats)?;
                mask.and_assign(&slot_mask);
            }
            narrow_by_positive_filter(filter.as_deref(), mask, segment, sec, base_doc, stats)
        }
        PreparedRule::AllOf { rules, filter, .. } => {
            let mut mask = *active_mask;
            for child in rules {
                if mask.is_empty() {
                    return Ok(mask);
                }
                let child_mask = approx_rule_mask(child, segment, sec, base_doc, &mask, stats)?;
                mask.and_assign(&child_mask);
            }
            narrow_by_positive_filter(filter.as_deref(), mask, segment, sec, base_doc, stats)
        }
        PreparedRule::AnyOf { rules, filter } => {
            let mut mask = SelectionMask::new_empty();
            for child in rules {
                let child_mask =
                    approx_rule_mask(child, segment, sec, base_doc, active_mask, stats)?;
                mask.or_assign(&child_mask);
            }
            narrow_by_positive_filter(filter.as_deref(), mask, segment, sec, base_doc, stats)
        }
    }
}

fn narrow_by_positive_filter(
    filter: Option<&(FilterRelation, PreparedRule)>,
    mut mask: SelectionMask,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<SelectionMask> {
    if mask.is_empty() {
        return Ok(mask);
    }
    if let Some((rel, f_rule)) = filter
        && matches!(
            rel,
            FilterRelation::After
                | FilterRelation::Before
                | FilterRelation::ContainedBy
                | FilterRelation::Containing
                | FilterRelation::Overlapping
        )
    {
        let f_mask = approx_rule_mask(f_rule, segment, sec, base_doc, &mask, stats)?;
        mask.and_assign(&f_mask);
    }
    Ok(mask)
}

fn approx_term_group(
    group: &PreparedTermGroup,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<SelectionMask> {
    let Some(fid) = segment.field_id_by_name(&group.field, sec) else {
        return Ok(SelectionMask::new_empty());
    };
    let Some(postings) = segment.postings(fid, sec) else {
        return Ok(SelectionMask::new_empty());
    };
    let mut out = SelectionMask::new_empty();
    for meta in &group.metas {
        let mut cursor = postings.open_cursor_from_term_meta(meta)?;
        active_mask.for_each_active(|rel| {
            let doc = base_doc + u32::from(rel);
            if cursor.advance(doc) == doc {
                out.set(rel as usize);
                stats.visited_postings = stats.visited_postings.saturating_add(1);
            }
        });
    }
    Ok(out)
}

/// Phase 2: per-doc cached positions reader.
type TermPosKey = (String, u64, u32);

struct DocPosCache<'a> {
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    readers: HashMap<TermPosKey, ScopedPositionsReader<'a>>,
    doc_positions: HashMap<TermPosKey, Vec<u32>>,
    occ_buf: Vec<PositionOccurrence>,
}

impl<'a> DocPosCache<'a> {
    fn new(segment: &'a dyn SegmentReader, sec: &'a SecurityContext) -> Self {
        Self {
            segment,
            sec,
            readers: HashMap::new(),
            doc_positions: HashMap::new(),
            occ_buf: Vec::new(),
        }
    }

    fn clear_doc(&mut self) {
        self.doc_positions.clear();
    }

    fn read_group(&mut self, doc_id: u32, group: &PreparedTermGroup) -> QuorixResult<Vec<u32>> {
        let mut out = Vec::new();
        for meta in &group.metas {
            let key = (group.field.clone(), meta.pos_offset, meta.doc_freq);
            if let Some(cached) = self.doc_positions.get(&key) {
                out.extend_from_slice(cached);
                continue;
            }
            if !self.readers.contains_key(&key) {
                let Some(fid) = self.segment.field_id_by_name(&group.field, self.sec) else {
                    self.doc_positions.insert(key, Vec::new());
                    continue;
                };
                let Some(pos_view) = self.segment.positions_offsets(fid, self.sec) else {
                    self.doc_positions.insert(key, Vec::new());
                    continue;
                };
                let reader = pos_view.open_term(meta)?;
                self.readers.insert(key.clone(), reader);
            }
            let reader = self.readers.get_mut(&key).expect("inserted above");
            let mut positions = Vec::new();
            if reader.read_doc_occurrences(doc_id, &mut self.occ_buf)? {
                positions.extend(self.occ_buf.iter().map(|o| o.position));
            }
            out.extend_from_slice(&positions);
            self.doc_positions.insert(key, positions);
        }
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
        Ok(out)
    }

    fn build_iter(
        &mut self,
        doc_id: u32,
        rule: &PreparedRule,
    ) -> QuorixResult<Box<dyn IntervalIterator>> {
        match rule {
            PreparedRule::Empty => Ok(Box::new(EmptyIntervalIterator)),
            PreparedRule::ScriptFilter(_) => Ok(Box::new(EmptyIntervalIterator)),
            PreparedRule::TermUnion { group } => {
                let pos = self.read_group(doc_id, group)?;
                if pos.is_empty() {
                    Ok(Box::new(EmptyIntervalIterator))
                } else {
                    Ok(Box::new(TermIntervalIterator::from_sorted_unique(pos)))
                }
            }
            PreparedRule::Match {
                slots,
                max_gaps,
                ordered,
                no_overlap,
                filter,
            } => {
                let children = Children::Slots(slots);
                let Some(gated) =
                    self.combine(doc_id, &children, *ordered, *no_overlap, *max_gaps)?
                else {
                    return Ok(Box::new(EmptyIntervalIterator));
                };
                self.wrap_filter(doc_id, gated, filter.as_deref())
            }
            PreparedRule::AllOf {
                rules,
                max_gaps,
                ordered,
                no_overlap,
                filter,
            } => {
                let children = Children::Rules(rules);
                let Some(gated) =
                    self.combine(doc_id, &children, *ordered, *no_overlap, *max_gaps)?
                else {
                    return Ok(Box::new(EmptyIntervalIterator));
                };
                self.wrap_filter(doc_id, gated, filter.as_deref())
            }
            PreparedRule::AnyOf { rules, filter } => {
                let mut subs = Vec::with_capacity(rules.len());
                for child in rules {
                    subs.push(self.build_iter(doc_id, child)?);
                }
                let raw = DisjunctionIntervalIterator::new(subs);
                self.wrap_filter(doc_id, raw, filter.as_deref())
            }
        }
    }

    fn child_iter(
        &mut self,
        doc_id: u32,
        children: &Children<'_>,
        idx: usize,
    ) -> QuorixResult<Option<Box<dyn IntervalIterator>>> {
        match children {
            Children::Slots(slots) => {
                let pos = self.read_group(doc_id, &slots[idx])?;
                if pos.is_empty() {
                    return Ok(None);
                }
                Ok(Some(Box::new(TermIntervalIterator::from_sorted_unique(
                    pos,
                ))))
            }
            Children::Rules(rules) => self.build_iter(doc_id, &rules[idx]).map(Some),
        }
    }

    /// Combines the children as `ordered`, `unordered` or `unordered_no_overlap`, then bounds the
    /// gaps. `None` means a child has no positions in this document.
    fn combine(
        &mut self,
        doc_id: u32,
        children: &Children<'_>,
        ordered: bool,
        no_overlap: bool,
        max_gaps: i32,
    ) -> QuorixResult<Option<Box<dyn IntervalIterator>>> {
        let n = children.len();
        let raw = if no_overlap && !ordered && n >= 2 {
            if n > MAX_NO_OVERLAP_CHILDREN {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "unordered_no_overlap supports at most {MAX_NO_OVERLAP_CHILDREN} clauses"
                    ),
                });
            }
            self.no_overlap_iter(doc_id, children, n, max_gaps)?
        } else {
            let mut subs = Vec::with_capacity(n);
            for i in 0..n {
                match self.child_iter(doc_id, children, i)? {
                    Some(it) => subs.push(it),
                    None => return Ok(None),
                }
            }
            if ordered {
                Some(OrderedIntervalIterator::new(subs))
            } else {
                Some(UnorderedIntervalIterator::new(subs))
            }
        };
        Ok(raw.map(|r| MaxGapsIntervalIterator::new(r, max_gaps)))
    }

    /// `or(ordered(a, b), ordered(b, a))`, folded left over the first `k` children.
    fn no_overlap_iter(
        &mut self,
        doc_id: u32,
        children: &Children<'_>,
        k: usize,
        max_gaps: i32,
    ) -> QuorixResult<Option<Box<dyn IntervalIterator>>> {
        let pair = |this: &mut Self| -> QuorixResult<Option<[Box<dyn IntervalIterator>; 2]>> {
            let left = if k == 2 {
                this.child_iter(doc_id, children, 0)?
            } else {
                this.no_overlap_iter(doc_id, children, k - 1, max_gaps)?
                    .map(|inner| MaxGapsIntervalIterator::new(inner, max_gaps))
            };
            let right = this.child_iter(doc_id, children, k - 1)?;
            Ok(left.zip(right).map(|(l, r)| [l, r]))
        };
        let (Some([a1, b1]), Some([a2, b2])) = (pair(self)?, pair(self)?) else {
            return Ok(None);
        };
        Ok(Some(DisjunctionIntervalIterator::new(vec![
            OrderedIntervalIterator::new(vec![a1, b1]),
            OrderedIntervalIterator::new(vec![b2, a2]),
        ])))
    }

    fn wrap_filter(
        &mut self,
        doc_id: u32,
        source: Box<dyn IntervalIterator>,
        filter: Option<&(FilterRelation, PreparedRule)>,
    ) -> QuorixResult<Box<dyn IntervalIterator>> {
        let Some((rel, f_rule)) = filter else {
            return Ok(source);
        };
        if let PreparedRule::ScriptFilter(script) = f_rule {
            return Ok(Box::new(ScriptFilteringIterator {
                source,
                filter: Rc::clone(script),
            }));
        }
        let f_iter = self.build_iter(doc_id, f_rule)?;
        Ok(FilteringIntervalIterator::new(source, f_iter, *rel))
    }
}

/// Evaluates an [`IntervalsQuery`] over a 1024-doc micro-batch window using two-phase execution.
#[allow(clippy::too_many_arguments)]
/// Fails when `field` is an indexed text field without positions.
fn require_positions(
    field: &str,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    if let Some(fid) = segment.field_id_by_name(field, sec)
        && segment.field_info(fid, sec).is_some_and(|fi| {
            fi.indexed
                && (fi.field_type == "match_only_text"
                    || (fi.field_type == "text" && !fi.has_positions))
        })
    {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!(
                    "Cannot create intervals over field [{field}] with no positions indexed"
                ),
            },
        ));
    }
    Ok(())
}

/// Evaluates an [`IntervalsQuery`] over a 1024-doc micro-batch window using two-phase execution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_intervals_window(
    q: &IntervalsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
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
    if let Some(fid) = segment.field_id_by_name(&q.field, sec)
        && segment.field_info(fid, sec).is_some_and(|fi| {
            fi.indexed
                && (fi.field_type == "match_only_text"
                    || (fi.field_type == "text" && !fi.has_positions))
        })
    {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!(
                    "Cannot create intervals over field [{}] with no positions indexed",
                    q.field
                ),
            },
        ));
    }
    let prepared = prepare_rule(&q.rule, &q.field, segment, sec, analyzers)?;
    if matches!(prepared, PreparedRule::Empty) {
        return Ok(());
    }

    // Phase 1: doc-ID approximation mask.
    let candidates = approx_rule_mask(&prepared, segment, sec, base_doc, active_mask, stats)?;
    if candidates.is_empty() {
        return Ok(());
    }

    // Phase 2: decode `ScopedPositions` only for surviving candidates.
    let mut cache = DocPosCache::new(segment, sec);
    let mut matched = SelectionMask::new_empty();
    let mut decode_err: Option<QuorixError> = None;

    candidates.for_each_active(|rel| {
        if decode_err.is_some() {
            return;
        }
        let doc_id = base_doc + u32::from(rel);
        stats.positions_decoded_docs = stats.positions_decoded_docs.saturating_add(1);
        cache.clear_doc();

        match cache.build_iter(doc_id, &prepared) {
            Ok(mut iter) => {
                let (hit, freq) = accumulate_interval_freq(iter.as_mut());
                if hit {
                    matched.set(rel as usize);
                    if needs_score {
                        out_scores.0[rel as usize] +=
                            score_interval_freq(freq, q.boost, DEFAULT_INTERVAL_K1);
                    }
                }
            }
            Err(e) => {
                decode_err = Some(e);
            }
        }
    });

    if decode_err.is_none() {
        decode_err = take_script_error(&prepared);
    }
    if let Some(err) = decode_err {
        return Err(err);
    }

    out_mask.or_assign(&matched);
    Ok(())
}
