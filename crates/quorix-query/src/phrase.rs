//! Two-phase exact & Lucene-exact sloppy phrase verifier.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext` so tombstones
//! (`.del`), DLS, and FLS are enforced fail-closed at the storage boundary.

use std::collections::HashMap;

use hashbrown::HashMap as FastHashMap;
use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    CONTAINER_MODE_DENSE_BITSET, ScopedDenseBitset, ScopedPositions, ScopedPositionsReader,
    ScopedPostings, ScopedTermDict, SegmentReader, TermMeta,
};

use crate::batch::{Bm25NormLut, ScoreBuffer, SelectionMask};
use crate::bm25::{
    Bm25Params, OMITTED_NORM_BYTE, ShardFieldStats, compute_avgdl, compute_idf, norm_lengths,
    term_sim_stats,
};
use crate::dsl::{MatchPhrasePrefixQuery, MatchPhraseQuery, ZeroTermsQuery};
use crate::exec::{PersistentPostingCursor, QueryExecutionStats, ShardStatsView};
use quorix_common::similarity_model::SimModel;

/// Single analyzed phrase token carrying its relative position within the query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhraseToken {
    /// Analyzed term text.
    pub term: String,
    /// Relative token position (0-based; preserves `pos_inc == 0` synonyms and `pos_inc > 1` gaps).
    pub rel_pos: u32,
}

/// Analyzes `text` using `analyzer_name` while preserving `pos_inc == 0` stacked synonyms and
/// `pos_inc > 1` stop-word gaps as relative token positions.
pub fn analyze_phrase_tokens(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<Vec<PhraseToken>> {
    analyze_phrase_text(analyzers, analyzer_name, text).map(|(tokens, _)| tokens)
}

/// Like [`analyze_phrase_tokens`]; also tells whether the last token ends where the text ends.
pub(crate) fn analyze_phrase_text(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<(Vec<PhraseToken>, bool)> {
    let analyzer = analyzers
        .resolve(analyzer_name)
        .map_err(|_| QuorixError::Parsing {
            reason: format!("unknown analyzer [{analyzer_name}]"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut tokens = Vec::new();
    let mut position = 0_i64;
    let mut first = true;
    let mut end = 0;
    while let Some(tok) = stream.next_token() {
        end = tok.end_utf16;
        if first {
            first = false;
            position = 0;
        } else {
            position += i64::from(tok.pos_inc);
        }
        tokens.push(PhraseToken {
            term: tok.text.to_owned(),
            rel_pos: position.max(0) as u32,
        });
    }
    let ends_with_text = end as usize == text.encode_utf16().count();
    Ok((tokens, ends_with_text))
}

/// Groups analyzed phrase tokens sharing the same relative position (query-side synonyms).
#[derive(Debug, Clone, PartialEq, Eq)]
struct PhraseSlot {
    rel_pos: u32,
    terms: Vec<String>,
}

fn group_phrase_slots(tokens: &[PhraseToken]) -> Vec<PhraseSlot> {
    let mut slots: Vec<PhraseSlot> = Vec::new();
    for tok in tokens {
        if let Some(last) = slots.last_mut()
            && last.rel_pos == tok.rel_pos
        {
            if !last.terms.iter().any(|t| t == &tok.term) {
                last.terms.push(tok.term.clone());
            }
        } else {
            slots.push(PhraseSlot {
                rel_pos: tok.rel_pos,
                terms: vec![tok.term.clone()],
            });
        }
    }
    slots
}

/// Computes Lucene 10 exact phrase frequency (`slop == 0`) for a single document.
///
/// Each element of `slot_positions` corresponds to a phrase slot with relative offset `rel_pos`
/// and a **sorted** list of document positions where that slot's term(s) occurred.
///
/// Handles:
/// - Repeated phrase terms (e.g. `"to be or not to be"`) by advancing per-slot cursors independently.
/// - Document-side `pos_inc == 0` synonyms (multiple terms sharing the same position).
/// - Query-side `pos_inc == 0` synonyms (already merged into sorted per-slot lists).
#[must_use]
pub fn exact_phrase_freq(slot_offsets: &[u32], slot_positions: &[Vec<u32>]) -> f64 {
    let k = slot_offsets.len();
    if k == 0 || slot_positions.len() != k {
        return 0.0;
    }
    let mut cursors = vec![0_usize; k];
    exact_phrase_freq_with_cursors(slot_offsets, slot_positions, &mut cursors)
}

#[inline]
fn exact_phrase_freq_with_cursors(
    slot_offsets: &[u32],
    slot_positions: &[Vec<u32>],
    cursors: &mut [usize],
) -> f64 {
    let k = slot_offsets.len();
    if slot_positions.len() != k {
        return 0.0;
    }
    exact_phrase_freq_by_slot(slot_offsets, |i| slot_positions[i].as_slice(), cursors)
}

/// Returns `true` when some position of `p1` equals a position of `p0` plus `delta`.
#[inline]
fn pair_at_distance(p0: &[u32], p1: &[u32], delta: i64) -> bool {
    exact_pair_freq(p0, p1, delta) > 0
}

/// Counts aligned pairs `(i, j)` where `p1[j] == p0[i] + delta`, matching Lucene's
/// `ExactPhraseMatcher` duplicate-position semantics (advancing both cursors on equality).
#[inline]
fn exact_pair_freq(p0: &[u32], p1: &[u32], delta: i64) -> u32 {
    let n0 = p0.len();
    let n1 = p1.len();
    if n0 == 0 || n1 == 0 {
        return 0;
    }
    if n0 == 1 && n1 == 1 {
        return u32::from(i64::from(p1[0]) == i64::from(p0[0]) + delta);
    }
    if delta >= 0
        && let Ok(d) = u32::try_from(delta)
        && let Some(max_target) = p0[n0 - 1].checked_add(d)
    {
        let min_target = p0[0] + d;
        if max_target < p1[0] || min_target > p1[n1 - 1] {
            return 0;
        }
        return exact_pair_freq_u32(p0, p1, d);
    }
    if delta < 0
        && let Ok(neg_d) = u32::try_from(-delta)
        && let Some(max_target) = p1[n1 - 1].checked_add(neg_d)
    {
        let min_target = p1[0] + neg_d;
        if max_target < p0[0] || min_target > p0[n0 - 1] {
            return 0;
        }
        return exact_pair_freq_u32(p1, p0, neg_d);
    }
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut freq = 0_u32;
    while i < n0 && j < n1 {
        let target = i64::from(p0[i]) + delta;
        let cur = i64::from(p1[j]);
        freq += u32::from(cur == target);
        i += usize::from(target <= cur);
        j += usize::from(cur <= target);
    }
    freq
}

/// Counts aligned pairs where `p1[j] == p0[i] + d` assuming `p0[n0 - 1] + d <= u32::MAX`.
#[inline]
fn exact_pair_freq_u32(p0: &[u32], p1: &[u32], d: u32) -> u32 {
    let n0 = p0.len();
    let n1 = p1.len();
    if n0.saturating_mul(4) < n1 {
        // Skewed: iterate short `p0`, gallop into long `p1`.
        let mut j = 0_usize;
        let mut freq = 0_u32;
        for &a in p0 {
            let target = a + d;
            if j >= n1 {
                break;
            }
            if p1[j] < target {
                let mut step = 1_usize;
                let mut lo = j + 1;
                while lo < n1 && p1[lo] < target {
                    j = lo;
                    lo = lo.saturating_add(step);
                    step <<= 1;
                }
                let hi = lo.min(n1);
                j += 1 + p1[j + 1..hi].partition_point(|&v| v < target);
                if j >= n1 {
                    break;
                }
            }
            if p1[j] == target {
                freq += 1;
                j += 1;
            }
        }
        return freq;
    }
    if n1.saturating_mul(4) < n0 {
        // Skewed: iterate short `p1`, gallop into long `p0` seeking `p1[j] - d`.
        let mut i = 0_usize;
        let mut freq = 0_u32;
        for &b in p1 {
            if b < d {
                continue;
            }
            let target = b - d;
            if i >= n0 {
                break;
            }
            if p0[i] < target {
                let mut step = 1_usize;
                let mut lo = i + 1;
                while lo < n0 && p0[lo] < target {
                    i = lo;
                    lo = lo.saturating_add(step);
                    step <<= 1;
                }
                let hi = lo.min(n0);
                i += 1 + p0[i + 1..hi].partition_point(|&v| v < target);
                if i >= n0 {
                    break;
                }
            }
            if p0[i] == target {
                freq += 1;
                i += 1;
            }
        }
        return freq;
    }
    // Balanced: branchless 4x4 block probe advances 4 elements per step on the common no-match
    // path; matching blocks fall back to exact duplicate-position semantics.
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut freq = 0_u32;
    while i + 4 <= n0 && j + 4 <= n1 {
        let a0 = p0[i] + d;
        let a1 = p0[i + 1] + d;
        let a2 = p0[i + 2] + d;
        let a3 = p0[i + 3] + d;
        let b0 = p1[j];
        let b1 = p1[j + 1];
        let b2 = p1[j + 2];
        let b3 = p1[j + 3];
        let m0 = (a0 == b0) | (a0 == b1) | (a0 == b2) | (a0 == b3);
        let m1 = (a1 == b0) | (a1 == b1) | (a1 == b2) | (a1 == b3);
        let m2 = (a2 == b0) | (a2 == b1) | (a2 == b2) | (a2 == b3);
        let m3 = (a3 == b0) | (a3 == b1) | (a3 == b2) | (a3 == b3);
        if m0 | m1 | m2 | m3 {
            let i_end = i + 4;
            let j_end = j + 4;
            while i < i_end && j < j_end {
                let target = p0[i] + d;
                let cur = p1[j];
                freq += u32::from(cur == target);
                i += usize::from(target <= cur);
                j += usize::from(cur <= target);
            }
        } else {
            // No match in the 4x4 box implies a3 != b3, so advancing the smaller max is exact.
            i += usize::from(a3 < b3) << 2;
            j += usize::from(b3 < a3) << 2;
        }
    }
    while i < n0 && j < n1 {
        let target = p0[i] + d;
        let cur = p1[j];
        freq += u32::from(cur == target);
        i += usize::from(target <= cur);
        j += usize::from(cur <= target);
    }
    freq
}

/// Exact phrase frequency over `slot_offsets.len()` slots whose sorted position lists are
/// returned by `positions(slot)`.
#[inline]
fn exact_phrase_freq_by_slot<'p>(
    slot_offsets: &[u32],
    positions: impl Fn(usize) -> &'p [u32],
    cursors: &mut [usize],
) -> f64 {
    let k = slot_offsets.len();
    if k == 0 || cursors.len() < k {
        return 0.0;
    }
    if k == 2 {
        let delta = i64::from(slot_offsets[1]) - i64::from(slot_offsets[0]);
        return f64::from(exact_pair_freq(positions(0), positions(1), delta));
    }
    if k > 1 && (0..k).all(|i| positions(i).len() == 1) {
        // One occurrence per slot: the phrase matches iff every slot sits at the same anchor.
        let anchor = i64::from(positions(0)[0]) - i64::from(slot_offsets[0]);
        let aligned =
            (1..k).all(|i| i64::from(positions(i)[0]) - i64::from(slot_offsets[i]) == anchor);
        return if aligned { 1.0 } else { 0.0 };
    }
    if (0..k).any(|i| positions(i).is_empty()) {
        return 0.0;
    }
    for c in &mut cursors[..k] {
        *c = 0;
    }
    let mut freq = 0.0_f64;
    let first = positions(0);

    'outer: loop {
        if cursors[0] >= first.len() {
            break;
        }
        let base = i64::from(first[cursors[0]]) - i64::from(slot_offsets[0]);
        cursors[0] += 1;

        for i in 1..k {
            let target = base + i64::from(slot_offsets[i]);
            let list = positions(i);
            let mut c = cursors[i];
            while c < list.len() && i64::from(list[c]) < target {
                c += 1;
            }
            cursors[i] = c;
            if c >= list.len() {
                break 'outer;
            }
            if i64::from(list[c]) != target {
                continue 'outer;
            }
        }

        for cursor in &mut cursors[1..k] {
            *cursor += 1;
        }
        freq += 1.0;
    }

    freq
}

/// Cursor of one phrase slot inside [`SloppyScratch`].
#[derive(Debug, Clone, Copy, Default)]
struct SloppyPp {
    /// Position of the slot inside the phrase.
    offset: i64,
    /// Current document position minus `offset`.
    position: i64,
    /// Positions of the slot not read yet.
    remaining: usize,
    /// Index of the next position to read.
    next: usize,
    rpt_group: i32,
    rpt_ind: usize,
}

/// Reusable buffers of the sloppy phrase matcher.
#[derive(Debug, Default)]
pub struct SloppyScratch {
    pps: Vec<SloppyPp>,
    /// 1-based binary heap of slot indices, ordered like Lucene's `PhraseQueue`.
    heap: Vec<u32>,
    /// Slot indices of all repeat groups, group after group, each sorted by offset.
    group_members: Vec<u32>,
    group_ranges: Vec<(usize, usize)>,
    stack: Vec<u32>,
    marks: Vec<bool>,
}

struct SloppyMatcher<'a> {
    s: &'a mut SloppyScratch,
    positions: &'a [Vec<u32>],
    slop: i64,
    end: i64,
    has_rpts: bool,
    positioned: bool,
    match_length: i64,
}

impl SloppyMatcher<'_> {
    fn less(&self, a: u32, b: u32) -> bool {
        let (x, y) = (&self.s.pps[a as usize], &self.s.pps[b as usize]);
        if x.position != y.position {
            return x.position < y.position;
        }
        if x.offset != y.offset {
            return x.offset < y.offset;
        }
        a < b
    }

    fn heap_add(&mut self, pp: u32) {
        self.s.heap.push(pp);
        let mut i = self.s.heap.len() - 1;
        while i > 1 && self.less(pp, self.s.heap[i >> 1]) {
            self.s.heap[i] = self.s.heap[i >> 1];
            i >>= 1;
        }
        self.s.heap[i] = pp;
    }

    fn heap_pop(&mut self) -> Option<u32> {
        let size = self.s.heap.len() - 1;
        if size == 0 {
            return None;
        }
        let top = self.s.heap[1];
        self.s.heap[1] = self.s.heap[size];
        self.s.heap.pop();
        let size = size - 1;
        if size > 1 {
            let node = self.s.heap[1];
            let mut i = 1;
            let mut j = 2;
            if j < size && self.less(self.s.heap[j + 1], self.s.heap[j]) {
                j += 1;
            }
            while j <= size && self.less(self.s.heap[j], node) {
                self.s.heap[i] = self.s.heap[j];
                i = j;
                j = i << 1;
                if j < size && self.less(self.s.heap[j + 1], self.s.heap[j]) {
                    j += 1;
                }
            }
            self.s.heap[i] = node;
        }
        Some(top)
    }

    fn heap_top(&self) -> Option<u32> {
        self.s.heap.get(1).copied()
    }

    fn next_position(&mut self, pp: u32) -> bool {
        let list = &self.positions[pp as usize];
        let cur = &mut self.s.pps[pp as usize];
        if cur.remaining == 0 {
            return false;
        }
        cur.remaining -= 1;
        cur.position = i64::from(list[cur.next]) - cur.offset;
        cur.next += 1;
        true
    }

    fn first_position(&mut self, pp: u32) {
        let len = self.positions[pp as usize].len();
        let cur = &mut self.s.pps[pp as usize];
        cur.remaining = len;
        cur.next = 0;
        self.next_position(pp);
    }

    fn advance_pp(&mut self, pp: u32) -> bool {
        if !self.next_position(pp) {
            return false;
        }
        self.end = self.end.max(self.s.pps[pp as usize].position);
        true
    }

    fn tp_pos(&self, pp: u32) -> i64 {
        let cur = &self.s.pps[pp as usize];
        cur.position + cur.offset
    }

    fn lesser(&self, a: u32, b: u32) -> u32 {
        let (x, y) = (&self.s.pps[a as usize], &self.s.pps[b as usize]);
        if x.position < y.position || (x.position == y.position && x.offset < y.offset) {
            a
        } else {
            b
        }
    }

    /// Index inside its group of a member that sits on the same document position as `pp`.
    fn collide(&self, pp: u32) -> Option<usize> {
        let (lo, hi) = self.s.group_ranges[self.s.pps[pp as usize].rpt_group as usize];
        let pos = self.tp_pos(pp);
        self.s.group_members[lo..hi]
            .iter()
            .find(|&&m| m != pp && self.tp_pos(m) == pos)
            .map(|&m| self.s.pps[m as usize].rpt_ind)
    }

    fn advance_rpts(&mut self, mut pp: u32) -> bool {
        if self.s.pps[pp as usize].rpt_group < 0 {
            return true;
        }
        let (lo, hi) = self.s.group_ranges[self.s.pps[pp as usize].rpt_group as usize];
        let len = hi - lo;
        self.s.marks.clear();
        self.s.marks.resize(len, false);
        let mut marked = 0_usize;
        let k0 = self.s.pps[pp as usize].rpt_ind;
        while let Some(k) = self.collide(pp) {
            pp = self.lesser(pp, self.s.group_members[lo + k]);
            if !self.advance_pp(pp) {
                return false;
            }
            if k != k0 && !self.s.marks[k] {
                self.s.marks[k] = true;
                marked += 1;
            }
        }
        self.s.stack.clear();
        while marked > 0 {
            let Some(pp2) = self.heap_pop() else { break };
            self.s.stack.push(pp2);
            let cur = self.s.pps[pp2 as usize];
            if cur.rpt_group >= 0 && cur.rpt_ind < len && self.s.marks[cur.rpt_ind] {
                self.s.marks[cur.rpt_ind] = false;
                marked -= 1;
            }
        }
        for i in (0..self.s.stack.len()).rev() {
            let pp2 = self.s.stack[i];
            self.heap_add(pp2);
        }
        true
    }

    /// Positions the cursors on the first match candidate; `false` when a slot is exhausted.
    fn reset(&mut self, term_ids: &[u32]) -> bool {
        let k = self.s.pps.len();
        self.end = i64::MIN;
        self.s.heap.clear();
        self.s.heap.push(0);
        self.match_length = i64::MAX;
        self.s.group_members.clear();
        self.s.group_ranges.clear();
        for pp in 0..k as u32 {
            self.first_position(pp);
            self.s.pps[pp as usize].rpt_group = -1;
        }
        // Slots that share a term or overlapping term set form a repeat group even when
        // their first occurrences do not sit on the same position (matching Lucene's
        // `SloppyPhraseMatcher`, which groups by term identity before advancing).
        for i in 0..k {
            if self.s.pps[i].rpt_group >= 0 {
                continue;
            }
            let start = self.s.group_members.len();
            for j in i + 1..k {
                if self.s.pps[j].rpt_group < 0
                    && self.s.pps[j].offset != self.s.pps[i].offset
                    && term_ids[j] == term_ids[i]
                {
                    if self.s.group_members.len() == start {
                        self.s.group_members.push(i as u32);
                    }
                    self.s.group_members.push(j as u32);
                }
            }
            if self.s.group_members.len() > start {
                let g = self.s.group_ranges.len() as i32;
                let end = self.s.group_members.len();
                let pps = &self.s.pps;
                self.s.group_members[start..end].sort_by_key(|&m| pps[m as usize].offset);
                for (ind, idx) in (start..end).enumerate() {
                    let m = self.s.group_members[idx] as usize;
                    self.s.pps[m].rpt_group = g;
                    self.s.pps[m].rpt_ind = ind;
                }
                self.s.group_ranges.push((start, end));
            }
        }
        self.has_rpts = !self.s.group_ranges.is_empty();
        for g in 0..self.s.group_ranges.len() {
            let (lo, hi) = self.s.group_ranges[g];
            for j in 1..hi - lo {
                let m = self.s.group_members[lo + j];
                while (lo..lo + j).any(|p| self.tp_pos(self.s.group_members[p]) == self.tp_pos(m)) {
                    if !self.next_position(m) {
                        return false;
                    }
                }
            }
        }
        for pp in 0..k as u32 {
            self.end = self.end.max(self.s.pps[pp as usize].position);
            self.heap_add(pp);
        }
        true
    }

    fn next_match(&mut self) -> bool {
        if !self.positioned {
            return false;
        }
        let Some(mut pp) = self.heap_pop() else {
            return false;
        };
        self.match_length = self.end - self.s.pps[pp as usize].position;
        let mut next = self
            .heap_top()
            .map_or(i64::MAX, |t| self.s.pps[t as usize].position);
        while self.advance_pp(pp) {
            if self.has_rpts && !self.advance_rpts(pp) {
                break;
            }
            if self.s.pps[pp as usize].position > next {
                self.heap_add(pp);
                if self.match_length <= self.slop {
                    return true;
                }
                let Some(popped) = self.heap_pop() else {
                    self.positioned = false;
                    return false;
                };
                pp = popped;
                next = self
                    .heap_top()
                    .map_or(i64::MAX, |t| self.s.pps[t as usize].position);
                self.match_length = self.end - self.s.pps[pp as usize].position;
            } else {
                let len2 = self.end - self.s.pps[pp as usize].position;
                if len2 < self.match_length {
                    self.match_length = len2;
                }
            }
        }
        self.positioned = false;
        self.match_length <= self.slop
    }
}

/// Computes the sloppy phrase frequency of one document the way Lucene's `SloppyPhraseMatcher`
/// and `PhraseScorer` do: `1 / (1 + matchLength)` of every match summed in `f32`.
///
/// `slot_positions[i]` holds the sorted document positions of slot `i`; slots that share a
/// `slot_term_ids` value are the same query term and must not bind to the same occurrence.
#[must_use]
pub fn sloppy_phrase_freq(
    slot_offsets: &[u32],
    slot_term_ids: &[u32],
    slot_positions: &[Vec<u32>],
    slop: u32,
) -> f64 {
    sloppy_phrase_freq_with(
        &mut SloppyScratch::default(),
        slot_offsets,
        slot_term_ids,
        slot_positions,
        slop,
    )
}

/// [`sloppy_phrase_freq`] with caller-owned buffers.
#[must_use]
pub fn sloppy_phrase_freq_with(
    scratch: &mut SloppyScratch,
    slot_offsets: &[u32],
    slot_term_ids: &[u32],
    slot_positions: &[Vec<u32>],
    slop: u32,
) -> f64 {
    let k = slot_offsets.len();
    if k == 0 || slot_positions.len() != k || slot_term_ids.len() != k {
        return 0.0;
    }
    if slot_positions.iter().any(Vec::is_empty) {
        return 0.0;
    }
    if k == 1 {
        return slot_positions[0].len() as f64;
    }
    scratch.pps.clear();
    scratch.pps.extend(slot_offsets.iter().map(|&o| SloppyPp {
        offset: i64::from(o),
        ..SloppyPp::default()
    }));
    let mut m = SloppyMatcher {
        s: scratch,
        positions: slot_positions,
        slop: i64::from(slop),
        end: i64::MIN,
        has_rpts: false,
        positioned: false,
        match_length: i64::MAX,
    };
    m.positioned = m.reset(slot_term_ids);
    if !m.next_match() {
        return 0.0;
    }
    let weight = |len: i64| 1.0_f32 / (1.0_f32 + len as f32);
    let mut freq = weight(m.match_length);
    while m.next_match() {
        freq += weight(m.match_length);
    }
    f64::from(freq)
}

/// Frequency of a phrase in one document, as the scorer computes it. `slots` are the relative
/// positions with the terms that may stand there; `None` when the document has no term of a slot.
pub fn phrase_freq_in_doc(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    field: &str,
    slots: &[(u32, Vec<String>)],
    slop: u32,
    doc_id: u32,
) -> Option<f64> {
    let fid = segment.field_id_by_name(field, sec)?;
    let dict = segment.term_dict(fid, sec)?;
    let view = segment.positions_offsets(fid, sec)?;
    let mut offsets = Vec::with_capacity(slots.len());
    let mut ids = Vec::with_capacity(slots.len());
    let mut positions = Vec::with_capacity(slots.len());
    let mut seen: Vec<&[String]> = Vec::new();
    for (offset, terms) in slots {
        let mut list = Vec::new();
        for term in terms {
            let Some(meta) = dict.seek_exact(term.as_bytes()).ok()? else {
                continue;
            };
            let mut of_term = Vec::new();
            let mut reader = view.open_term(&meta).ok()?;
            if reader.read_doc_positions_into(doc_id, &mut of_term).ok()? {
                list.append(&mut of_term);
            }
        }
        if list.is_empty() {
            return None;
        }
        list.sort_unstable();
        list.dedup();
        let id = seen.iter().position(|t| t == terms).unwrap_or_else(|| {
            seen.push(terms);
            seen.len() - 1
        });
        offsets.push(*offset);
        ids.push(id as u32);
        positions.push(list);
    }
    Some(if slop == 0 {
        exact_phrase_freq(&offsets, &positions)
    } else {
        sloppy_phrase_freq(&offsets, &ids, &positions, slop)
    })
}

/// Weight of a phrase: `boost * (sum_idf as f32)`. `sum_idf` is the `f64` sum of the `f32`-narrowed
/// idf of every term, which Lucene narrows once more before multiplying with the boost.
#[must_use]
#[inline]
fn phrase_weight(boost: f32, sum_idf: f64) -> f32 {
    boost * (sum_idf as f32)
}

/// Per-term scorer for a single-position shingle slot (`MultiPhraseQuery` rewriting to a
/// `BooleanQuery` of `SHOULD` `TermQuery`s), aligned 1:1 with `slot_metas[0]`.
#[derive(Debug, Clone)]
enum SingleSlotTerm {
    Boolean,
    Bm25(f64),
    Model(PhraseModel),
}

impl SingleSlotTerm {
    #[inline]
    fn score(&self, boost: f32, freq: f64, norm_lut: &Bm25NormLut, norm_byte: u8) -> f32 {
        match self {
            Self::Boolean => {
                if freq > 0.0 {
                    boost
                } else {
                    0.0
                }
            }
            Self::Bm25(idf) => score_phrase_bm25(*idf, boost, freq, norm_lut, norm_byte),
            Self::Model(model) => model.score(boost, freq, norm_byte),
        }
    }
}

/// A `DFR`, `DFI`, `IB` or language model similarity scoring a phrase: the model score of every
/// term of the phrase at the phrase frequency, summed, as Lucene's `MultiSimScorer` does.
#[derive(Debug, Clone)]
pub(crate) struct PhraseModel {
    model: SimModel,
    terms: Vec<quorix_common::similarity_model::SimStats>,
    lengths: Box<[f32; crate::batch::NORM_LUT_LEN]>,
}

impl PhraseModel {
    /// Terms are `(doc_freq, total_term_freq)` pairs of the phrase.
    pub(crate) fn new(model: SimModel, field: &ShardFieldStats, terms: &[(u64, u64)]) -> Self {
        Self {
            model,
            terms: terms
                .iter()
                .map(|&(df, ttf)| term_sim_stats(&field.with_term_total_freq(ttf), df, 1.0))
                .collect(),
            lengths: Box::new(norm_lengths()),
        }
    }

    /// Score of a document with the phrase frequency `freq` and the given norm byte.
    pub(crate) fn score(&self, boost: f32, freq: f64, norm_byte: u8) -> f32 {
        if freq <= 0.0 || boost == 0.0 {
            return 0.0;
        }
        let len = self.lengths[usize::from(norm_byte)];
        let mut sum = 0.0_f64;
        for stats in &self.terms {
            let mut stats = *stats;
            stats.boost = f64::from(boost);
            sum += f64::from(self.model.score(&stats, freq as f32, len));
        }
        sum as f32
    }
}

/// Computes Lucene 10 Phrase BM25 score (`score = weight - weight / (1 + freq * inv)`), where
/// `weight = boost * (sum_idf as f32)` and `inv = norm_lut[norm_byte]` is the inverse norm.
#[must_use]
#[inline]
pub fn score_phrase_bm25(
    sum_idf: f64,
    boost: f32,
    phrase_freq: f64,
    norm_lut: &Bm25NormLut,
    norm_byte: u8,
) -> f32 {
    if phrase_freq <= 0.0 || boost == 0.0 || sum_idf <= 0.0 {
        return 0.0;
    }
    let weight = phrase_weight(boost, sum_idf);
    let freq = phrase_freq as f32;
    let inv = norm_lut.0[norm_byte as usize];
    weight - weight / (1.0_f32 + freq * inv)
}

/// Resolves the analyzer name for a field across segments, falling back to `"standard"`.
pub(crate) fn resolve_field_analyzer(
    explicit: Option<&str>,
    field: &str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> String {
    if let Some(name) = explicit {
        return name.to_owned();
    }
    for seg in segments {
        if let Some(fid) = seg.field_id_by_name(field, sec)
            && let Some(info) = seg.field_info(fid, sec)
            && let Some(name) = &info.analyzer
        {
            return name.clone();
        }
    }
    "standard".to_owned()
}

/// Expands `prefix` lexicographically against `dict` up to `max_expansions` terms.
pub(crate) fn expand_prefix_terms(
    dict: &ScopedTermDict<'_>,
    prefix: &[u8],
    max_expansions: usize,
) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
    expand_prefix_terms_with_cancel(dict, prefix, max_expansions, None)
}

/// Like [`expand_prefix_terms`], checking `cancel` every
/// [`crate::automaton::DICT_CANCEL_CHECK_INTERVAL`] visited terms.
pub(crate) fn expand_prefix_terms_with_cancel(
    dict: &ScopedTermDict<'_>,
    prefix: &[u8],
    max_expansions: usize,
    cancel: Option<&quorix_common::CancellationToken>,
) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
    if max_expansions == 0 {
        return Ok(Vec::new());
    }
    if let Some(tok) = cancel {
        tok.check()?;
    }
    #[cfg(test)]
    crate::automaton::note_test_dict_walk();
    let mut out = Vec::new();
    let mut iter = dict.prefix_iter(prefix);
    let mut visited = 0_usize;
    while let Some((term, meta)) = iter.next_ref()? {
        visited += 1;
        if let Some(tok) = cancel
            && visited.is_multiple_of(crate::automaton::DICT_CANCEL_CHECK_INTERVAL)
        {
            tok.check()?;
        }
        out.push((term.to_vec(), meta));
        if out.len() >= max_expansions {
            break;
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PhraseCacheKey {
    field: String,
    query_text: String,
    slop: u32,
    expand_last_prefix: bool,
    max_expansions: usize,
    analyzer: Option<String>,
    zero_terms_all: bool,
}

const MAX_POOLED_PHRASE_SLOTS: usize = 4;
const MAX_POOLED_WINDOW_POS_LEN: usize = 128 * 1024;

struct PhraseScratch {
    dense_tfs: Option<Box<[u32; crate::batch::MICRO_BATCH_DOCS]>>,
    single_slot_tfs: Option<Box<[u32; crate::batch::MICRO_BATCH_DOCS]>>,
    min_slot_tfs: Option<Box<[u32; crate::batch::MICRO_BATCH_DOCS]>>,
    cur_slot_tfs: Option<Box<[u32; crate::batch::MICRO_BATCH_DOCS]>>,
    /// Per-slot positions of every candidate of the current window, back to back.
    window_positions: Vec<Vec<u32>>,
    /// Per-slot `(start, len)` of each window-relative document inside `window_positions`.
    window_ranges: Vec<Box<[(u32, u32); crate::batch::MICRO_BATCH_DOCS]>>,
    /// Alias-resolved root slot of every slot, filled once per window.
    slot_roots: Vec<usize>,
    /// Compact dense window `(words, tfs)` decoded once for `min_tf` pruning and reused in Phase 2.
    predecoded_words: Vec<[u64; crate::batch::MICRO_BATCH_WORDS]>,
    predecoded_tfs: Vec<Box<[u32; crate::batch::MICRO_BATCH_DOCS]>>,
    predecoded_counts: Vec<Option<usize>>,
}

thread_local! {
    static PHRASE_SCRATCH_POOL: std::cell::RefCell<Option<PhraseScratch>> =
        const { std::cell::RefCell::new(None) };
}

impl PhraseScratch {
    const fn new() -> Self {
        Self {
            dense_tfs: None,
            single_slot_tfs: None,
            min_slot_tfs: None,
            cur_slot_tfs: None,
            window_positions: Vec::new(),
            window_ranges: Vec::new(),
            slot_roots: Vec::new(),
            predecoded_words: Vec::new(),
            predecoded_tfs: Vec::new(),
            predecoded_counts: Vec::new(),
        }
    }

    fn take_pooled() -> Self {
        PHRASE_SCRATCH_POOL
            .try_with(|cell| cell.borrow_mut().take())
            .ok()
            .flatten()
            .unwrap_or_else(Self::new)
    }

    fn return_pooled(mut self) {
        self.window_positions.truncate(MAX_POOLED_PHRASE_SLOTS);
        for v in &mut self.window_positions {
            v.clear();
            if v.capacity() > MAX_POOLED_WINDOW_POS_LEN {
                *v = Vec::new();
            }
        }
        self.window_ranges.truncate(MAX_POOLED_PHRASE_SLOTS);
        self.slot_roots.clear();
        if self.slot_roots.capacity() > 64 {
            self.slot_roots = Vec::new();
        }
        self.predecoded_words.truncate(MAX_POOLED_PHRASE_SLOTS);
        self.predecoded_tfs.truncate(MAX_POOLED_PHRASE_SLOTS);
        self.predecoded_counts.clear();
        let _ = PHRASE_SCRATCH_POOL.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                *slot = Some(self);
            }
        });
    }

    #[inline]
    fn alloc_window_u32() -> Box<[u32; crate::batch::MICRO_BATCH_DOCS]> {
        vec![0_u32; crate::batch::MICRO_BATCH_DOCS]
            .into_boxed_slice()
            .try_into()
            .expect("MICRO_BATCH_DOCS length matches array size")
    }
}

/// Per-worker mutable posting/position cursor state paired with a [`ResolvedPhraseEntry`].
struct PhraseMutableState<'a> {
    /// Persistent posting cursors parallel to `slot_metas` so consecutive ascending 1024-doc
    /// windows reuse open cursors instead of reopening and re-seeking from doc 0.
    slot_cursors: Vec<Vec<Option<PersistentPostingCursor<'a>>>>,
    pos_readers: Vec<Vec<ScopedPositionsReader<'a>>>,
    /// Reusable per-slot decoded position buffers to avoid heap allocations per 1024-doc window.
    slot_positions: Vec<Vec<u32>>,
    /// Reusable per-slot cursor array for `exact_phrase_freq_with_cursors`.
    scratch_cursors: Vec<usize>,
    last_base_doc: Option<u32>,
    sloppy: SloppyScratch,
}

impl<'a> PhraseMutableState<'a> {
    fn new(slots_len: usize, slot_metas: &[Vec<TermMeta>]) -> Self {
        let slot_cursors = slot_metas
            .iter()
            .map(|metas| (0..metas.len()).map(|_| None).collect())
            .collect();
        Self {
            slot_cursors,
            pos_readers: Vec::new(),
            slot_positions: vec![Vec::new(); slots_len],
            scratch_cursors: vec![0_usize; slots_len],
            last_base_doc: None,
            sloppy: SloppyScratch::default(),
        }
    }
}

/// Per-segment cache of prepared phrase state (term metadata, pre-opened dense bitsets, BM25
/// parameters, persistent lockstep positions readers, and reusable scratch buffers) reused across
/// 1024-doc micro-batch windows.
pub(crate) struct PhraseCursorCache<'a> {
    states: FastHashMap<PhraseCacheKey, (ResolvedPhraseEntry<'a>, PhraseMutableState<'a>)>,
    /// Per-worker cursor states indexed by `ResolvedSegmentPlan::phrase_slots` ordinal.
    resolved_cursors: Vec<Option<PhraseMutableState<'a>>>,
    scratch: Option<PhraseScratch>,
}

impl<'a> PhraseCursorCache<'a> {
    pub(crate) fn new() -> Self {
        Self {
            states: FastHashMap::new(),
            resolved_cursors: Vec::new(),
            scratch: Some(PhraseScratch::take_pooled()),
        }
    }

    pub(crate) fn resize_resolved(&mut self, len: usize) {
        self.resolved_cursors.resize_with(len, || None);
    }
}

impl Drop for PhraseCursorCache<'_> {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            scratch.return_pooled();
        }
    }
}

/// Read-only per-segment resolution for a `match_phrase` or `match_phrase_prefix` query node,
/// created once before the window loop and shared across all micro-batches and worker threads.
pub(crate) struct ResolvedPhraseEntry<'a> {
    fid: Option<quorix_common::FieldId>,
    postings: Option<ScopedPostings<'a>>,
    tokens_empty: bool,
    zero_terms_all: bool,
    no_match: bool,
    slots_len: usize,
    slot_offsets: Vec<u32>,
    slot_term_ids: Vec<u32>,
    term_alias: Vec<Option<usize>>,
    slot_metas: Vec<Vec<TermMeta>>,
    /// Pre-opened, validated `DENSE_BITSET` readers parallel to `slot_metas` (`None` for sparse).
    slot_dense: Vec<Vec<Option<ScopedDenseBitset<'a>>>>,
    /// `true` when at least one single-term slot is an all-`tf == 1` `DENSE_BITSET`, guaranteeing
    /// that the minimum slot TF of every surviving candidate is identically `1`.
    has_single_term_tf_one_slot: bool,
    /// Slot indices sorted by ascending total `doc_freq` so Phase 1 intersects rarest terms first.
    intersect_order: Vec<usize>,
    positions_view: Option<ScopedPositions<'a>>,
    sum_idf: f64,
    /// Per-term scorers aligned 1:1 with `slot_metas[0]` when a single-position shingle query
    /// rewrites to a BooleanQuery of TermQueries (Lucene `MultiPhraseQuery.rewrite`).
    single_slot_term_idfs: Option<Vec<SingleSlotTerm>>,
    norm_lut: Bm25NormLut,
    norms: Option<&'a [u8]>,
    /// Set when the field does not score with BM25.
    model: Option<Box<PhraseModel>>,
    /// True for `match_only_text`, where OpenSearch scores every phrase match as `boost`.
    constant_score: bool,
    max_doc: u32,
}

impl<'a> ResolvedPhraseEntry<'a> {
    /// Sound upper bound on the score any document can get from this phrase: BM25 scores are
    /// `weight - weight / (1 + freq * inv) <= weight` with `weight = boost * (sum_idf as f32)`. Returns
    /// `0` when nothing can match and the boost for an all-matching empty analysis.
    pub(crate) fn score_cap(&self, boost: f32, zero_terms_all: bool) -> Option<f32> {
        if self.no_match {
            return Some(0.0);
        }
        if self.tokens_empty {
            return Some(if zero_terms_all { boost } else { 0.0 });
        }
        if self.fid.is_none() || self.postings.is_none() {
            return Some(0.0);
        }
        if self.constant_score {
            return Some(boost.max(0.0));
        }
        if self.model.is_some() {
            return None;
        }
        let weight = phrase_weight(boost, self.sum_idf.max(0.0));
        if !weight.is_finite() {
            return None;
        }
        Some(weight)
    }

    /// Score of a document with phrase frequency `freq`.
    #[inline]
    fn score(&self, boost: f32, freq: f64, norm_byte: u8) -> f32 {
        if self.constant_score {
            return boost;
        }
        match &self.model {
            Some(model) => model.score(boost, freq, norm_byte),
            None => score_phrase_bm25(self.sum_idf, boost, freq, &self.norm_lut, norm_byte),
        }
    }

    fn empty_placeholder() -> Self {
        Self {
            fid: None,
            postings: None,
            tokens_empty: false,
            zero_terms_all: false,
            no_match: true,
            slots_len: 0,
            slot_offsets: Vec::new(),
            slot_term_ids: Vec::new(),
            term_alias: Vec::new(),
            slot_metas: Vec::new(),
            slot_dense: Vec::new(),
            has_single_term_tf_one_slot: false,
            intersect_order: Vec::new(),
            positions_view: None,
            sum_idf: 0.0,
            single_slot_term_idfs: None,
            norm_lut: Bm25NormLut([0.0; 256]),
            norms: None,
            model: None,
            constant_score: false,
            max_doc: 0,
        }
    }
}

fn tokens_have_gaps(tokens: &[PhraseToken]) -> bool {
    let slots = group_phrase_slots(tokens);
    slots
        .windows(2)
        .any(|w| w[1].rel_pos.saturating_sub(w[0].rel_pos) > 1)
}

fn build_query_shingles(tokens: &[PhraseToken]) -> Vec<PhraseToken> {
    let slots = group_phrase_slots(tokens);
    let mut out = Vec::with_capacity(slots.len().saturating_sub(1));
    for (i, w) in slots.windows(2).enumerate() {
        for a in &w[0].terms {
            for b in &w[1].terms {
                out.push(PhraseToken {
                    term: format!("{a} {b}"),
                    rel_pos: i as u32,
                });
            }
        }
    }
    out
}

/// Resolves a `match_phrase` query once for a segment so all windows and workers share pre-opened
/// `DENSE_BITSET` handles, term metadata, and BM25 parameters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_match_phrase_entry<'a>(
    q: &MatchPhraseQuery,
    segment: &'a dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<ResolvedPhraseEntry<'a>> {
    prepare_phrase_state(
        &q.field,
        &q.query,
        false,
        0,
        q.slop,
        q.analyzer.as_deref(),
        matches!(q.zero_terms_query, ZeroTermsQuery::All),
        segment,
        sec,
        analyzers,
        bm25,
        term_stat_cache,
    )
}

/// Resolves a `match_phrase_prefix` query once for a segment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_match_phrase_prefix_entry<'a>(
    q: &MatchPhrasePrefixQuery,
    segment: &'a dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<ResolvedPhraseEntry<'a>> {
    prepare_phrase_state(
        &q.field,
        &q.query,
        true,
        q.max_expansions,
        0,
        q.analyzer.as_deref(),
        matches!(q.zero_terms_query, ZeroTermsQuery::All),
        segment,
        sec,
        analyzers,
        bm25,
        term_stat_cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_phrase_state<'a>(
    field: &str,
    query_text: &str,
    expand_last_prefix: bool,
    max_expansions: usize,
    slop: u32,
    explicit_analyzer: Option<&str>,
    zero_terms_all: bool,
    segment: &'a dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<ResolvedPhraseEntry<'a>> {
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(ResolvedPhraseEntry::empty_placeholder());
    };
    let constant_score = segment
        .field_info(fid, sec)
        .is_some_and(|fi| fi.field_type == "match_only_text");
    if expand_last_prefix
        && let Some(fi) = segment.field_info(fid, sec)
        && !matches!(
            fi.field_type.as_str(),
            "text" | "match_only_text" | "search_as_you_type"
        )
    {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!(
                    "Can only use phrase prefix queries on text fields - not on [{field}] which is of type [{}]",
                    fi.field_type
                ),
            },
        ));
    }
    let analyzer_name = explicit_analyzer
        .or_else(|| {
            segment
                .field_info(fid, sec)
                .and_then(|fi| fi.analyzer.as_deref())
        })
        .unwrap_or("standard");
    let tokens = analyze_phrase_tokens(analyzers, analyzer_name, query_text)?;
    if tokens.is_empty() {
        let mut state = ResolvedPhraseEntry::empty_placeholder();
        state.fid = Some(fid);
        state.tokens_empty = true;
        state.zero_terms_all = zero_terms_all;
        state.no_match = false;
        return Ok(state);
    }

    // On the hidden `._index_prefix` field, OpenSearch allows single-term `match_phrase`
    // (TermQuery) and rejects multi-term `match_phrase` and any `match_phrase_prefix`.
    if field.ends_with(quorix_index::INDEX_PREFIX_SUFFIX)
        && (expand_last_prefix || group_phrase_slots(&tokens).len() > 1)
    {
        let kind = if expand_last_prefix {
            "phrase prefix"
        } else {
            "phrase"
        };
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!(
                    "Can only use {kind} queries on text fields - not on [{field}] which is of type [prefix]"
                ),
            },
        ));
    }

    // Use the hidden `._index_phrase` shingle field when present in this segment (1.0.0 segments
    // fall back to the parent field). FLS was already checked on the parent field above.
    let phrase_field_name;
    let (fid, field, tokens) = if !expand_last_prefix
        && slop == 0
        && group_phrase_slots(&tokens).len() >= 2
        && !tokens_have_gaps(&tokens)
    {
        let candidate = format!("{field}{}", quorix_index::FAST_PHRASE_SUFFIX);
        if let Some(pfid) = segment.field_id_by_name(&candidate, sec)
            && segment
                .field_info(pfid, sec)
                .is_some_and(|fi| fi.indexed && fi.has_positions)
        {
            phrase_field_name = candidate;
            (
                pfid,
                phrase_field_name.as_str(),
                build_query_shingles(&tokens),
            )
        } else {
            (fid, field, tokens)
        }
    } else {
        (fid, field, tokens)
    };

    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(ResolvedPhraseEntry::empty_placeholder());
    };

    let slots = group_phrase_slots(&tokens);
    let last_slot_idx = slots.len() - 1;
    if slots.len() > 1
        && segment.field_info(fid, sec).is_some_and(|fi| {
            fi.indexed && matches!(fi.field_type.as_str(), "text" | "keyword") && !fi.has_positions
        })
    {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalState {
                reason: format!(
                    "field:[{field}] was indexed without position data; cannot run PhraseQuery"
                ),
            },
        ));
    }

    let mut slot_resolved: Vec<Vec<(String, TermMeta)>> = Vec::with_capacity(slots.len());
    for (i, slot) in slots.iter().enumerate() {
        let mut resolved = Vec::new();
        if expand_last_prefix && i == last_slot_idx {
            for t in &slot.terms {
                for (term_bytes, meta) in expand_prefix_terms(&dict, t.as_bytes(), max_expansions)?
                {
                    if let Ok(s) = std::str::from_utf8(&term_bytes) {
                        resolved.push((s.to_owned(), meta));
                    }
                }
            }
        } else {
            for t in &slot.terms {
                if let Some(meta) = dict.seek_exact(t.as_bytes())? {
                    resolved.push((t.clone(), meta));
                }
            }
        }
        if resolved.is_empty() {
            return Ok(ResolvedPhraseEntry::empty_placeholder());
        }
        slot_resolved.push(resolved);
    }

    // Prepare BM25 phrase scoring parameters once per segment/window stream.
    let (sum_idf, single_slot_term_idfs, norm_lut, norms, model) = compute_phrase_scoring(
        field,
        &slots,
        &slot_resolved,
        expand_last_prefix,
        last_slot_idx,
        segment,
        fid,
        sec,
        term_stat_cache,
        bm25,
    );
    let slot_metas: Vec<Vec<TermMeta>> = slot_resolved
        .iter()
        .map(|terms| terms.iter().map(|(_, meta)| *meta).collect())
        .collect();
    let mut slot_dense: Vec<Vec<Option<ScopedDenseBitset<'a>>>> =
        Vec::with_capacity(slot_metas.len());
    let mut has_single_term_tf_one_slot = false;
    for metas in &slot_metas {
        let mut denses = Vec::with_capacity(metas.len());
        for meta in metas {
            let dense = if meta.container_mode == CONTAINER_MODE_DENSE_BITSET {
                Some(postings.open_dense_bitset(meta.to_term_posting_meta())?)
            } else {
                None
            };
            denses.push(dense);
        }
        if metas.len() == 1 && denses[0].as_ref().is_some_and(|d| !d.has_tf_stream()) {
            has_single_term_tf_one_slot = true;
        }
        slot_dense.push(denses);
    }
    let mut intersect_order: Vec<usize> = (0..slot_metas.len()).collect();
    intersect_order.sort_by_key(|&i| {
        slot_metas[i]
            .iter()
            .fold(0_u64, |acc, m| acc.saturating_add(u64::from(m.doc_freq)))
    });

    let mut slot_offsets = Vec::with_capacity(slots.len());
    let mut slot_term_ids = Vec::with_capacity(slots.len());
    let mut term_key_to_id: FastHashMap<String, u32> = FastHashMap::new();
    let mut next_term_id = 0_u32;
    let mut term_alias: Vec<Option<usize>> = vec![None; slots.len()];
    let mut first_slot_for_key: FastHashMap<String, usize> = FastHashMap::new();
    for (i, slot) in slots.iter().enumerate() {
        slot_offsets.push(slot.rel_pos);
        let is_prefix_slot = expand_last_prefix && i == last_slot_idx;
        if is_prefix_slot {
            // Two slots share a repeat group when their expanded term sets overlap, without
            // setting `term_alias` (the prefix slot still reads its own union postings list).
            let prefix_terms: hashbrown::HashSet<&str> =
                slot_resolved[i].iter().map(|(t, _)| t.as_str()).collect();
            let mut matched_tid: Option<u32> = None;
            for (prev, prev_resolved) in slot_resolved[..i].iter().enumerate() {
                if prev_resolved
                    .iter()
                    .any(|(t, _)| prefix_terms.contains(t.as_str()))
                {
                    let tid = slot_term_ids[prev];
                    match matched_tid {
                        None => matched_tid = Some(tid),
                        Some(target) if tid != target => {
                            for id in &mut slot_term_ids {
                                if *id == tid {
                                    *id = target;
                                }
                            }
                        }
                        Some(_) => {}
                    }
                }
            }
            let tid = matched_tid.unwrap_or_else(|| {
                let id = next_term_id;
                next_term_id += 1;
                id
            });
            slot_term_ids.push(tid);
        } else {
            let key = slot.terms.join("\0");
            if let Some(&prev) = first_slot_for_key.get(&key) {
                term_alias[i] = Some(prev);
            } else {
                first_slot_for_key.insert(key.clone(), i);
            }
            let tid = *term_key_to_id.entry(key).or_insert_with(|| {
                let id = next_term_id;
                next_term_id += 1;
                id
            });
            slot_term_ids.push(tid);
        }
    }

    let positions_view = if slots.len() > 1 {
        segment.try_positions_offsets(fid, sec)?
    } else {
        None
    };
    if slots.len() > 1 && positions_view.is_none() {
        return Ok(ResolvedPhraseEntry::empty_placeholder());
    }

    Ok(ResolvedPhraseEntry {
        fid: Some(fid),
        postings: Some(postings),
        tokens_empty: false,
        zero_terms_all,
        no_match: false,
        slots_len: slots.len(),
        slot_offsets,
        slot_term_ids,
        term_alias,
        slot_metas,
        slot_dense,
        has_single_term_tf_one_slot,
        intersect_order,
        positions_view,
        sum_idf,
        single_slot_term_idfs,
        norm_lut,
        norms,
        model,
        constant_score,
        max_doc: segment.effective_live_docs(sec).max_doc(),
    })
}

type PhraseScoring<'a> = (
    f64,
    Option<Vec<SingleSlotTerm>>,
    Bm25NormLut,
    Option<&'a [u8]>,
    Option<Box<PhraseModel>>,
);

#[allow(clippy::too_many_arguments)]
fn compute_phrase_scoring<'a>(
    field: &str,
    slots: &[PhraseSlot],
    slot_resolved: &[Vec<(String, TermMeta)>],
    expand_last_prefix: bool,
    last_slot_idx: usize,
    segment: &'a dyn SegmentReader,
    fid: quorix_common::FieldId,
    sec: &SecurityContext,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    bm25: Bm25Params,
) -> PhraseScoring<'a> {
    let mut field_stats = ShardFieldStats::default();
    let mut total_idf = 0.0_f64;
    let mut single_slot_term_idfs: Option<Vec<SingleSlotTerm>> = None;
    // Document and total term frequency of every term, for the models that are not BM25.
    let mut term_counts: Vec<(u64, u64)> = Vec::new();

    for (i, slot) in slots.iter().enumerate() {
        if expand_last_prefix && i == last_slot_idx {
            // Every expanded term weighs in with the idf of its own document frequency.
            let mut term_dfs = Vec::with_capacity(slot_resolved[i].len());
            for (term_str, meta) in &slot_resolved[i] {
                if let Some((fs, df)) =
                    term_stat_cache.get(&(field.to_owned(), term_str.as_bytes().to_vec()))
                {
                    if field_stats.doc_count == 0 {
                        field_stats = *fs;
                    }
                    term_dfs.push(*df);
                    term_counts.push((*df, fs.term_total_freq));
                } else {
                    term_dfs.push(u64::from(meta.doc_freq));
                    term_counts.push((u64::from(meta.doc_freq), meta.total_term_freq));
                }
            }
            if field_stats.doc_count == 0
                && let Some(fs) = segment.field_bm25_stats(fid, sec)
            {
                field_stats = ShardFieldStats::from_segment_stats(std::iter::once(fs));
            }
            let eff_doc_count = field_stats
                .doc_count
                .max(term_dfs.iter().copied().max().unwrap_or(0))
                .max(1);
            if slots.len() == 1 && slot_resolved[i].len() > 1 {
                // Single-slot `match_phrase_prefix` scores as a disjunction of each expanded term
                // with its own IDF, matching Lucene's `MultiPhraseQuery` / `PrefixQuery`.
                let boost_factor = f64::from(field_stats.similarity.boost_factor());
                let sim_model = field_stats.similarity.model();
                let is_bool = field_stats.similarity.is_boolean();
                let mut scorers = Vec::with_capacity(slot_resolved[i].len());
                for (term_str, meta) in &slot_resolved[i] {
                    let (df, ttf) = term_stat_cache
                        .get(&(field.to_owned(), term_str.as_bytes().to_vec()))
                        .filter(|(_, df)| *df > 0)
                        .map_or(
                            (u64::from(meta.doc_freq), meta.total_term_freq),
                            |(fs, df)| (*df, fs.term_total_freq),
                        );
                    if is_bool {
                        scorers.push(SingleSlotTerm::Boolean);
                        total_idf += 1.0;
                    } else if let Some(model) = sim_model {
                        let pm = PhraseModel::new(model, &field_stats, &[(df, ttf)]);
                        scorers.push(SingleSlotTerm::Model(pm));
                        total_idf +=
                            f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32);
                    } else {
                        let idf =
                            f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32)
                                * boost_factor;
                        scorers.push(SingleSlotTerm::Bm25(idf));
                        total_idf +=
                            f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32);
                    }
                }
                single_slot_term_idfs = Some(scorers);
            } else {
                for df in term_dfs {
                    total_idf +=
                        f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32);
                }
            }
        } else {
            let mut term_dfs = Vec::with_capacity(slot.terms.len());
            let counts_before = term_counts.len();
            for t in &slot.terms {
                if let Some((fs, df)) =
                    term_stat_cache.get(&(field.to_owned(), t.as_bytes().to_vec()))
                {
                    if field_stats.doc_count == 0 {
                        field_stats = *fs;
                    }
                    term_dfs.push(*df);
                    term_counts.push((*df, fs.term_total_freq));
                }
            }
            if field_stats.doc_count == 0
                && let Some(fs) = segment.field_bm25_stats(fid, sec)
            {
                field_stats = ShardFieldStats::from_segment_stats(std::iter::once(fs));
            }
            if term_dfs.iter().all(|&df| df == 0) {
                term_dfs = slot_resolved[i]
                    .iter()
                    .map(|(_, meta)| u64::from(meta.doc_freq))
                    .collect();
                term_counts.truncate(counts_before);
                term_counts.extend(
                    slot_resolved[i]
                        .iter()
                        .map(|(_, meta)| (u64::from(meta.doc_freq), meta.total_term_freq)),
                );
            }
            let eff_doc_count = field_stats
                .doc_count
                .max(term_dfs.iter().copied().max().unwrap_or(0))
                .max(1);
            // A single position with multiple terms:
            // - On the parent field, OpenSearch builds a Lucene SynonymQuery (max df, sum ttf).
            // - On the hidden `._index_phrase` shingle field, OpenSearch builds a MultiPhraseQuery
            //   whose rewrite is a BooleanQuery of SHOULD TermQueries summed individually.
            if slots.len() == 1 && !expand_last_prefix && term_dfs.len() > 1 {
                if field.ends_with(quorix_index::FAST_PHRASE_SUFFIX) {
                    // Build per-term scorers from `slot_resolved[i]` so the slice stays aligned
                    // 1:1 with `slot_metas[0]` even when earlier terms of the slot are missing in
                    // this segment, while looking up shard-wide stats for each resolved term.
                    let boost_factor = f64::from(field_stats.similarity.boost_factor());
                    let sim_model = field_stats.similarity.model();
                    let is_bool = field_stats.similarity.is_boolean();
                    let mut scorers = Vec::with_capacity(slot_resolved[i].len());
                    for (term_str, meta) in &slot_resolved[i] {
                        let (df, ttf) = term_stat_cache
                            .get(&(field.to_owned(), term_str.as_bytes().to_vec()))
                            .filter(|(_, df)| *df > 0)
                            .map_or(
                                (u64::from(meta.doc_freq), meta.total_term_freq),
                                |(fs, df)| (*df, fs.term_total_freq),
                            );
                        if is_bool {
                            scorers.push(SingleSlotTerm::Boolean);
                            total_idf += 1.0;
                        } else if let Some(model) = sim_model {
                            let pm = PhraseModel::new(model, &field_stats, &[(df, ttf)]);
                            scorers.push(SingleSlotTerm::Model(pm));
                            total_idf +=
                                f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32);
                        } else {
                            let idf =
                                f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32)
                                    * boost_factor;
                            scorers.push(SingleSlotTerm::Bm25(idf));
                            total_idf +=
                                f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32);
                        }
                    }
                    single_slot_term_idfs = Some(scorers);
                } else {
                    let blended_df = term_dfs.iter().copied().max().unwrap_or(0);
                    let sum_ttf: u64 = term_counts[counts_before..]
                        .iter()
                        .map(|&(_, ttf)| ttf)
                        .fold(0, u64::saturating_add);
                    term_counts.truncate(counts_before);
                    term_counts.push((blended_df, sum_ttf));
                    total_idf +=
                        f64::from(compute_idf(eff_doc_count, blended_df.min(eff_doc_count)) as f32);
                }
            } else {
                for df in term_dfs {
                    total_idf +=
                        f64::from(compute_idf(eff_doc_count, df.min(eff_doc_count)) as f32);
                }
            }
        }
    }

    let avgdl = compute_avgdl(field_stats.sum_total_term_freq, field_stats.doc_count);
    let lut = Bm25NormLut::from_params(field_stats.similarity.params(bm25), avgdl);
    let model = field_stats
        .similarity
        .model()
        .map(|model| Box::new(PhraseModel::new(model, &field_stats, &term_counts)));
    // A boolean similarity weighs a phrase with its boost alone (or per matching shingle term);
    // the legacy one scales the weight. Single-slot shingle terms already have boost_factor applied.
    let total_idf = if field_stats.similarity.is_boolean() {
        if let Some(ref terms) = single_slot_term_idfs {
            terms.len().max(1) as f64
        } else {
            1.0
        }
    } else {
        total_idf * f64::from(field_stats.similarity.boost_factor())
    };
    (
        total_idf,
        single_slot_term_idfs,
        lut,
        segment.norms(fid, sec),
        model,
    )
}

fn ensure_phrase_readers<'a>(
    state: &ResolvedPhraseEntry<'a>,
    cursor_state: &mut PhraseMutableState<'a>,
    base_doc: u32,
) -> QuorixResult<()> {
    if state.slots_len <= 1 {
        return Ok(());
    }
    let need_reset = cursor_state.pos_readers.is_empty()
        || cursor_state
            .last_base_doc
            .is_some_and(|last| base_doc <= last);
    if need_reset {
        let Some(ref view) = state.positions_view else {
            return Ok(());
        };
        let mut readers = Vec::with_capacity(state.slot_metas.len());
        for (metas, denses) in state.slot_metas.iter().zip(state.slot_dense.iter()) {
            let mut slot_readers = Vec::with_capacity(metas.len());
            for (meta, dense) in metas.iter().zip(denses.iter()) {
                slot_readers.push(view.open_term_with_dense(meta, dense.clone())?);
            }
            readers.push(slot_readers);
        }
        cursor_state.pos_readers = readers;
    }
    cursor_state.last_base_doc = Some(base_doc);
    Ok(())
}

/// Evaluates a `match_phrase` query over a 1024-doc micro-batch window using two-phase execution:
/// 1. Intersect term postings against `active_mask` (respecting sibling filters/musts).
/// 2. Decode `ScopedPositions` ONLY for surviving candidate documents (`positions_decoded_docs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_match_phrase_window<'a>(
    q: &MatchPhraseQuery,
    segment: &'a dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    competitive_pruning: Option<&crate::exec::CompetitivePruningState>,
    resolved: Option<(usize, &ResolvedPhraseEntry<'a>)>,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    phrase_cache: &mut PhraseCursorCache<'a>,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    eval_phrase_window_impl(
        &q.field,
        &q.query,
        q.slop,
        false,
        0,
        q.analyzer.as_deref(),
        q.zero_terms_query,
        q.boost,
        segment,
        sec,
        analyzers,
        bm25,
        term_stat_cache,
        base_doc,
        active_mask,
        needs_score,
        competitive_pruning,
        resolved,
        out_mask,
        out_scores,
        phrase_cache,
        stats,
    )
}

/// Evaluates a `match_phrase_prefix` query over a 1024-doc micro-batch window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_match_phrase_prefix_window<'a>(
    q: &MatchPhrasePrefixQuery,
    segment: &'a dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    competitive_pruning: Option<&crate::exec::CompetitivePruningState>,
    resolved: Option<(usize, &ResolvedPhraseEntry<'a>)>,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    phrase_cache: &mut PhraseCursorCache<'a>,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    eval_phrase_window_impl(
        &q.field,
        &q.query,
        q.slop,
        true,
        q.max_expansions,
        q.analyzer.as_deref(),
        q.zero_terms_query,
        q.boost,
        segment,
        sec,
        analyzers,
        bm25,
        term_stat_cache,
        base_doc,
        active_mask,
        needs_score,
        competitive_pruning,
        resolved,
        out_mask,
        out_scores,
        phrase_cache,
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_phrase_window_impl<'a>(
    field: &str,
    query_text: &str,
    slop: u32,
    expand_last_prefix: bool,
    max_expansions: usize,
    explicit_analyzer: Option<&str>,
    zero_terms_query: ZeroTermsQuery,
    boost: f32,
    segment: &'a dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    competitive_pruning: Option<&crate::exec::CompetitivePruningState>,
    resolved: Option<(usize, &ResolvedPhraseEntry<'a>)>,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    phrase_cache: &mut PhraseCursorCache<'a>,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let PhraseCursorCache {
        states,
        resolved_cursors,
        scratch,
    } = phrase_cache;
    let scratch = scratch.get_or_insert_with(PhraseScratch::new);

    if let Some((slot, state)) = resolved {
        if resolved_cursors.len() <= slot {
            resolved_cursors.resize_with(slot + 1, || None);
        }
        let cursor_state = resolved_cursors[slot]
            .get_or_insert_with(|| PhraseMutableState::new(state.slots_len, &state.slot_metas));
        return eval_phrase_window_core(
            state,
            cursor_state,
            scratch,
            slop,
            boost,
            segment,
            sec,
            base_doc,
            active_mask,
            needs_score,
            competitive_pruning,
            out_mask,
            out_scores,
            stats,
        );
    }

    let zero_terms_all = matches!(zero_terms_query, ZeroTermsQuery::All);
    let key = PhraseCacheKey {
        field: field.to_owned(),
        query_text: query_text.to_owned(),
        slop,
        expand_last_prefix,
        max_expansions,
        analyzer: explicit_analyzer.map(str::to_owned),
        zero_terms_all,
    };
    if !states.contains_key(&key) {
        let prepared = prepare_phrase_state(
            field,
            query_text,
            expand_last_prefix,
            max_expansions,
            slop,
            explicit_analyzer,
            zero_terms_all,
            segment,
            sec,
            analyzers,
            bm25,
            term_stat_cache,
        )?;
        let cursor_state = PhraseMutableState::new(prepared.slots_len, &prepared.slot_metas);
        states.insert(key.clone(), (prepared, cursor_state));
    }
    let (state, cursor_state) = states.get_mut(&key).expect("inserted above");
    eval_phrase_window_core(
        state,
        cursor_state,
        scratch,
        slop,
        boost,
        segment,
        sec,
        base_doc,
        active_mask,
        needs_score,
        competitive_pruning,
        out_mask,
        out_scores,
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_phrase_window_core<'a>(
    state: &ResolvedPhraseEntry<'a>,
    cursor_state: &mut PhraseMutableState<'a>,
    scratch: &mut PhraseScratch,
    slop: u32,
    boost: f32,
    segment: &'a dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    competitive_pruning: Option<&crate::exec::CompetitivePruningState>,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    if state.no_match {
        return Ok(());
    }
    if state.tokens_empty {
        if state.zero_terms_all {
            *out_mask = *active_mask;
            if needs_score && boost != 0.0 {
                out_scores.add_assign_const_masked(out_mask, boost);
            }
        }
        return Ok(());
    }

    if state.fid.is_none() {
        return Ok(());
    }
    let Some(ref postings) = state.postings else {
        return Ok(());
    };

    // Fast upper-bound rejection: constant `boost` for `match_only_text`, phrase weight for BM25.
    let prune_bound = if needs_score && state.model.is_none() {
        competitive_pruning.and_then(crate::exec::CompetitivePruningState::min_competitive_bound)
    } else {
        None
    };
    if let Some(bound) = prune_bound {
        let max_weight = if state.constant_score {
            boost
        } else {
            phrase_weight(boost, state.sum_idf)
        };
        if crate::exec::CompetitivePruningState::bound_can_skip(bound, max_weight, base_doc) {
            return Ok(());
        }
    }

    // Window-level impact bound, before any posting window or position is touched: for an exact
    // phrase `freq <= min over slots of tf`, and a document's norm byte is at least the maximum of
    // the chunk minimum norms of its slots, so the chunk directory entries of the single-term
    // `DENSE_BITSET` slots bound every score in this window. Also rejects windows where one slot
    // has no posting at all.
    if let Some(bound) = prune_bound
        && !state.constant_score
        && slop == 0
        && state.slots_len > 1
    {
        let mut max_tf = u32::MAX;
        let mut min_norm = 0_u8;
        for (metas, dense_slot) in state.slot_metas.iter().zip(&state.slot_dense) {
            if metas.len() != 1 {
                continue;
            }
            let Some(ref dense) = dense_slot[0] else {
                continue;
            };
            let Some((tf, norm)) = dense.window_impact_bound(base_doc) else {
                return Ok(());
            };
            max_tf = max_tf.min(tf);
            min_norm = min_norm.max(norm);
        }
        if max_tf != u32::MAX {
            // Exact: the score grows with the frequency and shrinks with the norm byte.
            let upper = score_phrase_bm25(
                state.sum_idf,
                boost,
                f64::from(max_tf),
                &state.norm_lut,
                min_norm,
            );
            if crate::exec::CompetitivePruningState::bound_can_skip(bound, upper, base_doc) {
                return Ok(());
            }
        }
    }

    // Phase 1: posting-driven conjunction first, positions last.
    // For DENSE_BITSET terms, intersect at word granularity (16 x u64 + effective live-docs mask)
    // via pre-opened `ScopedDenseBitset` handles instead of re-opening/validating per window.
    let mut candidates = *active_mask;
    if candidates.is_empty() {
        return Ok(());
    }
    let PhraseScratch {
        dense_tfs,
        single_slot_tfs,
        min_slot_tfs,
        cur_slot_tfs,
        predecoded_words,
        predecoded_tfs,
        predecoded_counts,
        ..
    } = scratch;
    let single_slot_tfs_needed = state.slots_len == 1 && needs_score;
    let mut single_slot_all_one = false;
    let mut single_slot_from_dense = false;
    let mut single_slot_from_buf = false;
    let track_min_tf =
        state.slots_len > 1 && slop == 0 && prune_bound.is_some() && !state.constant_score;
    let min_tfs_known_one = track_min_tf && state.has_single_term_tf_one_slot;
    let need_min_tf = track_min_tf && !min_tfs_known_one;
    let mut min_tfs_initialized = false;
    let mut live_intersected = false;
    let win_end = base_doc.saturating_add(crate::batch::MICRO_BATCH_DOCS as u32);
    let max_doc = state.max_doc;
    let mut dense_words = [0_u64; crate::batch::MICRO_BATCH_WORDS];
    if need_min_tf {
        predecoded_counts.clear();
        predecoded_counts.resize(state.slots_len, None);
    }
    let mut deferred_dense_slots = [false; 8];
    let mut any_deferred_dense = false;
    for &slot_idx in &state.intersect_order {
        let slot_metas = &state.slot_metas[slot_idx];
        let slot_dense = &state.slot_dense[slot_idx];
        let slot_cursors = &mut cursor_state.slot_cursors[slot_idx];
        if candidates.is_empty() {
            return Ok(());
        }
        let is_multi_term_slot = slot_metas.len() > 1;
        if !is_multi_term_slot && let Some(ref dense) = slot_dense[0] {
            let want_single_tfs = slot_idx == 0 && single_slot_tfs_needed;
            if want_single_tfs && dense.has_tf_stream() {
                let d_tfs = dense_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
                let matched = dense.extract_window_tfs_1024(
                    base_doc,
                    candidates.as_words(),
                    &mut dense_words,
                    d_tfs,
                )?;
                live_intersected = true;
                stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
                if matched == 0 {
                    return Ok(());
                }
                candidates = SelectionMask::from_words(dense_words);
                single_slot_from_dense = true;
            } else {
                let matched = dense.intersect_window_1024(base_doc, candidates.as_words_mut());
                live_intersected = true;
                stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
                if matched == 0 {
                    return Ok(());
                }
                if want_single_tfs {
                    single_slot_all_one = true;
                } else if need_min_tf
                    && dense.has_tf_stream()
                    && slot_idx < deferred_dense_slots.len()
                {
                    // Defer dense tf decoding until after all slot masks intersect, then reuse
                    // the compact decoded window directly in Phase 2.
                    deferred_dense_slots[slot_idx] = true;
                    any_deferred_dense = true;
                } else if need_min_tf && dense.has_tf_stream() {
                    let d_tfs = dense_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
                    let matched = dense.extract_window_tfs_1024(
                        base_doc,
                        candidates.as_words(),
                        &mut dense_words,
                        d_tfs,
                    )?;
                    if matched == 0 {
                        return Ok(());
                    }
                    let m_tfs = min_slot_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
                    if !min_tfs_initialized {
                        for (word_idx, &word_bits) in candidates.0.iter().enumerate() {
                            let mut w = word_bits;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let idx = (word_idx << 6) + bit;
                                m_tfs[idx] = d_tfs[idx];
                            }
                        }
                        min_tfs_initialized = true;
                    } else {
                        for (word_idx, &word_bits) in candidates.0.iter().enumerate() {
                            let mut w = word_bits;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let idx = (word_idx << 6) + bit;
                                let t = d_tfs[idx];
                                if t < m_tfs[idx] {
                                    m_tfs[idx] = t;
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }

        let want_single_tfs = slot_idx == 0 && single_slot_tfs_needed;
        if want_single_tfs {
            let s_tfs = single_slot_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
            if is_multi_term_slot {
                s_tfs.fill(0);
            }
            single_slot_from_buf = true;
        }
        if need_min_tf {
            let c_tfs = cur_slot_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
            if is_multi_term_slot {
                c_tfs.fill(0);
            }
        }
        let mut slot_mask = SelectionMask::new_empty();
        for (meta_idx, meta) in slot_metas.iter().enumerate() {
            if let Some(ref dense) = slot_dense[meta_idx] {
                if (need_min_tf || want_single_tfs) && dense.has_tf_stream() {
                    let d_tfs = dense_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
                    let matched = dense.extract_window_tfs_1024(
                        base_doc,
                        candidates.as_words(),
                        &mut dense_words,
                        d_tfs,
                    )?;
                    live_intersected = true;
                    stats.visited_postings =
                        stats.visited_postings.saturating_add(u64::from(matched));
                    if matched > 0 {
                        let term_mask = SelectionMask::from_words(dense_words);
                        slot_mask.or_assign(&term_mask);
                        for (word_idx, &word_bits) in term_mask.0.iter().enumerate() {
                            let mut w = word_bits;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let idx = (word_idx << 6) + bit;
                                let tf = d_tfs[idx];
                                if want_single_tfs
                                    && let Some(s_tfs) = single_slot_tfs.as_deref_mut()
                                {
                                    s_tfs[idx] = s_tfs[idx].saturating_add(tf);
                                }
                                if need_min_tf && let Some(c_tfs) = cur_slot_tfs.as_deref_mut() {
                                    c_tfs[idx] = c_tfs[idx].saturating_add(tf);
                                }
                            }
                        }
                    }
                } else {
                    let mut term_mask = candidates;
                    let matched = dense.intersect_window_1024(base_doc, term_mask.as_words_mut());
                    live_intersected = true;
                    stats.visited_postings =
                        stats.visited_postings.saturating_add(u64::from(matched));
                    if matched > 0 {
                        slot_mask.or_assign(&term_mask);
                        if want_single_tfs || need_min_tf {
                            for (word_idx, &word_bits) in term_mask.0.iter().enumerate() {
                                let mut w = word_bits;
                                while w != 0 {
                                    let bit = w.trailing_zeros() as usize;
                                    w &= w - 1;
                                    let idx = (word_idx << 6) + bit;
                                    if want_single_tfs
                                        && let Some(s_tfs) = single_slot_tfs.as_deref_mut()
                                    {
                                        s_tfs[idx] = s_tfs[idx].saturating_add(1);
                                    }
                                    if need_min_tf && let Some(c_tfs) = cur_slot_tfs.as_deref_mut()
                                    {
                                        c_tfs[idx] = c_tfs[idx].saturating_add(1);
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            let dense_enough =
                u64::from(meta.doc_freq).saturating_mul(16) >= u64::from(max_doc.max(1));
            if slot_cursors[meta_idx].is_none() {
                slot_cursors[meta_idx] = Some(PersistentPostingCursor::open(postings, *meta)?);
            }
            let persistent = slot_cursors[meta_idx].as_mut().expect("initialized above");
            persistent.for_each_in_window(postings, base_doc, win_end, dense_enough, |d, tf| {
                let rel = (d - base_doc) as usize;
                if candidates.is_set(rel) {
                    slot_mask.set(rel);
                    stats.visited_postings = stats.visited_postings.saturating_add(1);
                    if want_single_tfs && let Some(s_tfs) = single_slot_tfs.as_deref_mut() {
                        if is_multi_term_slot {
                            s_tfs[rel] = s_tfs[rel].saturating_add(tf);
                        } else {
                            s_tfs[rel] = tf;
                        }
                    }
                    if need_min_tf && let Some(c_tfs) = cur_slot_tfs.as_deref_mut() {
                        if is_multi_term_slot {
                            c_tfs[rel] = c_tfs[rel].saturating_add(tf);
                        } else {
                            c_tfs[rel] = tf;
                        }
                    }
                }
            })?;
        }
        candidates.and_assign(&slot_mask);
        if need_min_tf && let Some(c_tfs) = cur_slot_tfs.as_deref() {
            let m_tfs = min_slot_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
            if !min_tfs_initialized {
                for (word_idx, &word_bits) in candidates.0.iter().enumerate() {
                    let mut w = word_bits;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let idx = (word_idx << 6) + bit;
                        m_tfs[idx] = c_tfs[idx];
                    }
                }
                min_tfs_initialized = true;
            } else {
                for (word_idx, &word_bits) in candidates.0.iter().enumerate() {
                    let mut w = word_bits;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let idx = (word_idx << 6) + bit;
                        let t = c_tfs[idx];
                        if t < m_tfs[idx] {
                            m_tfs[idx] = t;
                        }
                    }
                }
            }
        }
    }

    if candidates.is_empty() {
        return Ok(());
    }

    // Decode deferred single-term dense slot tfs once for surviving candidates only, and keep the
    // compact `(words, tfs, count)` arrays for Phase 2 so `window_term_tfs_1024` is not repeated.
    if any_deferred_dense {
        while predecoded_words.len() < state.slots_len.min(deferred_dense_slots.len()) {
            predecoded_words.push([0_u64; crate::batch::MICRO_BATCH_WORDS]);
        }
        while predecoded_tfs.len() < state.slots_len.min(deferred_dense_slots.len()) {
            predecoded_tfs.push(PhraseScratch::alloc_window_u32());
        }
        let m_tfs = min_slot_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
        for (slot_idx, &deferred) in deferred_dense_slots.iter().enumerate() {
            if !deferred {
                continue;
            }
            let Some(dense) = &state.slot_dense[slot_idx][0] else {
                continue;
            };
            let p_words = &mut predecoded_words[slot_idx];
            let p_tfs = &mut predecoded_tfs[slot_idx];
            let count = dense.window_term_tfs_1024(base_doc, p_words, p_tfs)? as usize;
            predecoded_counts[slot_idx] = Some(count);
            let mut rank_base = 0_usize;
            for (word_idx, &term_word) in p_words.iter().enumerate() {
                let mut w = candidates.0[word_idx];
                while w != 0 {
                    let bit = w.trailing_zeros();
                    w &= w - 1;
                    let rank = rank_base + (term_word & ((1_u64 << bit) - 1)).count_ones() as usize;
                    let idx = (word_idx << 6) + bit as usize;
                    let t = p_tfs[rank];
                    if !min_tfs_initialized || t < m_tfs[idx] {
                        m_tfs[idx] = t;
                    }
                }
                rank_base += term_word.count_ones() as usize;
            }
            min_tfs_initialized = true;
        }
    }

    // Ensure every surviving candidate is live/DLS-permitted once per window so Phase 2 can
    // skip per-doc `is_live()` checks inside `ScopedPositionsReader`.
    if !live_intersected {
        let (live_mask, live_count) =
            SelectionMask::from_effective_live_docs(&segment.effective_live_docs(sec), base_doc);
        if live_count == 0 {
            return Ok(());
        }
        candidates.and_assign(&live_mask);
        if candidates.is_empty() {
            return Ok(());
        }
    }

    // Fast path for single-slot phrase (no cross-position verification needed).
    if state.slots_len == 1 {
        *out_mask = candidates;
        if needs_score {
            if state.constant_score {
                if boost != 0.0 {
                    out_scores.add_assign_const_masked(&candidates, boost);
                }
                return Ok(());
            }
            let norms = state.norms;
            if let Some(ref term_scorers) = state.single_slot_term_idfs {
                // MultiPhraseQuery with a single position rewrites to a BooleanQuery of SHOULD
                // TermQueries: sum each shingle's score in f64 and narrow once.
                let mut acc = [0.0_f64; crate::batch::MICRO_BATCH_DOCS];
                let slot_metas = &state.slot_metas[0];
                let slot_dense = &state.slot_dense[0];
                debug_assert_eq!(slot_metas.len(), term_scorers.len());
                for (meta_idx, (meta, scorer)) in
                    slot_metas.iter().zip(term_scorers.iter()).enumerate()
                {
                    if let Some(ref dense) = slot_dense[meta_idx] {
                        if dense.has_tf_stream() {
                            let d_tfs =
                                dense_tfs.get_or_insert_with(PhraseScratch::alloc_window_u32);
                            let matched = dense.extract_window_tfs_1024(
                                base_doc,
                                candidates.as_words(),
                                &mut dense_words,
                                d_tfs,
                            )?;
                            if matched > 0 {
                                let term_mask = SelectionMask::from_words(dense_words);
                                term_mask.for_each_active(|rel| {
                                    let doc_id = base_doc + u32::from(rel);
                                    let norm_byte = norms
                                        .and_then(|n| n.get(doc_id as usize).copied())
                                        .unwrap_or(OMITTED_NORM_BYTE);
                                    acc[rel as usize] += f64::from(scorer.score(
                                        boost,
                                        f64::from(d_tfs[rel as usize]),
                                        &state.norm_lut,
                                        norm_byte,
                                    ));
                                });
                            }
                        } else {
                            let mut term_mask = candidates;
                            let matched =
                                dense.intersect_window_1024(base_doc, term_mask.as_words_mut());
                            if matched > 0 {
                                term_mask.for_each_active(|rel| {
                                    let doc_id = base_doc + u32::from(rel);
                                    let norm_byte = norms
                                        .and_then(|n| n.get(doc_id as usize).copied())
                                        .unwrap_or(OMITTED_NORM_BYTE);
                                    acc[rel as usize] += f64::from(scorer.score(
                                        boost,
                                        1.0,
                                        &state.norm_lut,
                                        norm_byte,
                                    ));
                                });
                            }
                        }
                    } else if let Some(ref postings) = state.postings {
                        let mut cursor = PersistentPostingCursor::open(postings, *meta)?;
                        let dense_enough = u64::from(meta.doc_freq).saturating_mul(16)
                            >= u64::from(max_doc.max(1));
                        cursor.for_each_in_window(
                            postings,
                            base_doc,
                            win_end,
                            dense_enough,
                            |d, tf| {
                                let rel = (d - base_doc) as usize;
                                if candidates.is_set(rel) {
                                    let norm_byte = norms
                                        .and_then(|n| n.get(d as usize).copied())
                                        .unwrap_or(OMITTED_NORM_BYTE);
                                    acc[rel] += f64::from(scorer.score(
                                        boost,
                                        f64::from(tf),
                                        &state.norm_lut,
                                        norm_byte,
                                    ));
                                }
                            },
                        )?;
                    }
                }
                candidates.for_each_active(|rel| {
                    out_scores.0[rel as usize] += acc[rel as usize] as f32;
                });
            } else if single_slot_all_one {
                candidates.for_each_active(|rel| {
                    let doc_id = base_doc + u32::from(rel);
                    let norm_byte = norms
                        .and_then(|n| n.get(doc_id as usize).copied())
                        .unwrap_or(OMITTED_NORM_BYTE);
                    out_scores.0[rel as usize] += state.score(boost, 1.0, norm_byte);
                });
            } else if let Some(tfs) = if single_slot_from_dense {
                dense_tfs.as_deref()
            } else if single_slot_from_buf {
                single_slot_tfs.as_deref()
            } else {
                None
            } {
                candidates.for_each_active(|rel| {
                    let doc_id = base_doc + u32::from(rel);
                    let norm_byte = norms
                        .and_then(|n| n.get(doc_id as usize).copied())
                        .unwrap_or(OMITTED_NORM_BYTE);
                    let freq = f64::from(tfs[rel as usize]);
                    out_scores.0[rel as usize] += state.score(boost, freq, norm_byte);
                });
            }
        }
        return Ok(());
    }

    // Block-level competitive skip (QPOS): once total-hit counting has passed the
    // `track_total_hits` threshold and the top-k heap is full, drop whole 128-doc blocks
    // (and individual candidates inside surviving blocks) whose `(upper, first_doc)` cannot
    // beat `prune_bound`, avoiding both `ensure_phrase_readers` and position decoding.
    if track_min_tf && let Some(bound) = prune_bound {
        let min_tfs_slice = if min_tfs_known_one {
            None
        } else {
            min_slot_tfs.as_deref()
        };
        let sum_idf = state.sum_idf;
        let norm_lut = &state.norm_lut;
        let norms = state.norms;
        for block in 0..8_usize {
            let w0 = block * 2;
            let w1 = w0 + 1;
            let bits0 = candidates.0[w0];
            let bits1 = candidates.0[w1];
            if (bits0 | bits1) == 0 {
                continue;
            }
            let block_first_rel = if bits0 != 0 {
                (w0 << 6) + bits0.trailing_zeros() as usize
            } else {
                (w1 << 6) + bits1.trailing_zeros() as usize
            };
            let block_first_doc = base_doc + block_first_rel as u32;
            let mut block_max_tf = if min_tfs_slice.is_none() {
                1_u32
            } else {
                0_u32
            };
            let mut best_norm_byte = OMITTED_NORM_BYTE;
            let mut best_inv = norm_lut.0[OMITTED_NORM_BYTE as usize];
            for &(word_idx, bits) in &[(w0, bits0), (w1, bits1)] {
                let mut w = bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let rel = (word_idx << 6) + bit;
                    if let Some(min_tfs) = min_tfs_slice {
                        let tf = min_tfs[rel];
                        if tf > block_max_tf {
                            block_max_tf = tf;
                        }
                    }
                    let doc_id = base_doc + rel as u32;
                    let norm_byte = norms
                        .and_then(|n| n.get(doc_id as usize).copied())
                        .unwrap_or(OMITTED_NORM_BYTE);
                    let inv = norm_lut.0[norm_byte as usize];
                    if inv > best_inv {
                        best_inv = inv;
                        best_norm_byte = norm_byte;
                    }
                }
            }
            let block_upper = score_phrase_bm25(
                sum_idf,
                boost,
                f64::from(block_max_tf),
                norm_lut,
                best_norm_byte,
            );
            if crate::exec::CompetitivePruningState::bound_can_skip(
                bound,
                block_upper,
                block_first_doc,
            ) {
                candidates.0[w0] = 0;
                candidates.0[w1] = 0;
                continue;
            }
            for &(word_idx, mut w) in &[(w0, bits0), (w1, bits1)] {
                let mut keep = w;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let rel = (word_idx << 6) + bit;
                    let doc_id = base_doc + rel as u32;
                    let norm_byte = norms
                        .and_then(|n| n.get(doc_id as usize).copied())
                        .unwrap_or(OMITTED_NORM_BYTE);
                    let tf = min_tfs_slice.map_or(1_u32, |min_tfs| min_tfs[rel]);
                    let upper =
                        score_phrase_bm25(sum_idf, boost, f64::from(tf), norm_lut, norm_byte);
                    if crate::exec::CompetitivePruningState::bound_can_skip(bound, upper, doc_id) {
                        keep &= !(1_u64 << bit);
                    }
                }
                candidates.0[word_idx] = keep;
            }
        }
        if candidates.is_empty() {
            return Ok(());
        }
    }

    // Phase 2: decode Section 3 positions only for surviving live candidates using persistent
    // readers and reused buffers (zero offset decoding, zero per-window heap allocations).
    ensure_phrase_readers(state, cursor_state, base_doc)?;
    if cursor_state.pos_readers.len() != state.slots_len {
        return Ok(());
    }

    let ResolvedPhraseEntry {
        slot_offsets,
        slot_term_ids,
        term_alias,
        norms,
        ..
    } = state;
    let PhraseMutableState {
        pos_readers,
        slot_positions,
        scratch_cursors,
        sloppy,
        ..
    } = cursor_state;
    let PhraseScratch {
        window_positions,
        window_ranges,
        slot_roots,
        predecoded_words,
        predecoded_tfs,
        predecoded_counts,
        ..
    } = scratch;

    if slot_positions.len() < slot_offsets.len() {
        slot_positions.resize_with(slot_offsets.len(), Vec::new);
    }
    if scratch_cursors.len() < slot_offsets.len() {
        scratch_cursors.resize(slot_offsets.len(), 0);
    }
    let mut matched = SelectionMask::new_empty();

    // Exact phrases over single-term slots read the positions of all candidates of the window
    // per slot in one pass; sloppy phrases and multi-term slots keep the per-document path.
    let use_window_positions = slop == 0
        && state.slot_metas.iter().all(|metas| metas.len() == 1)
        && pos_readers.iter().all(|readers| readers.len() == 1);
    if use_window_positions {
        if window_positions.len() < slot_offsets.len() {
            window_positions.resize_with(slot_offsets.len(), Vec::new);
        }
        while window_ranges.len() < slot_offsets.len() {
            window_ranges.push(Box::new([(0, 0); crate::batch::MICRO_BATCH_DOCS]));
        }
        // Alias roots are resolved once per window; every slot then reads its own flat
        // `(start, len)` table and position buffer.
        slot_roots.clear();
        for slot in 0..slot_offsets.len() {
            let mut root = slot;
            while let Some(parent) = term_alias[root] {
                root = parent;
            }
            slot_roots.push(root);
        }
        stats.positions_decoded_docs = stats
            .positions_decoded_docs
            .saturating_add(u64::from(candidates.count_ones()));
        for i in 0..slot_offsets.len() {
            if term_alias[i].is_none() {
                window_positions[i].clear();
                if any_deferred_dense && let Some(&Some(count)) = predecoded_counts.get(i) {
                    pos_readers[i][0].read_window_positions_with_tfs(
                        base_doc,
                        candidates.as_words(),
                        &predecoded_words[i],
                        &predecoded_tfs[i],
                        count,
                        &mut window_positions[i],
                        &mut window_ranges[i],
                    )?;
                } else {
                    pos_readers[i][0].read_window_positions_into(
                        base_doc,
                        candidates.as_words(),
                        &mut window_positions[i],
                        &mut window_ranges[i],
                    )?;
                }
            }
            if i == 1 && slot_offsets.len() > 2 {
                // With the first two slots decoded, a candidate without an adjacent pair of them
                // cannot match; the remaining slots are decoded for the survivors only.
                let delta = i64::from(slot_offsets[1]) - i64::from(slot_offsets[0]);
                let (r0, r1) = (slot_roots[0], slot_roots[1]);
                for (word_idx, word) in candidates.0.iter_mut().enumerate() {
                    let mut w = *word;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let rel = (word_idx << 6) + bit;
                        let (s0, l0) = window_ranges[r0][rel];
                        let (s1, l1) = window_ranges[r1][rel];
                        let p0 = &window_positions[r0][s0 as usize..(s0 + l0) as usize];
                        let p1 = &window_positions[r1][s1 as usize..(s1 + l1) as usize];
                        if !pair_at_distance(p0, p1, delta) {
                            *word &= !(1_u64 << bit);
                        }
                    }
                }
                if candidates.is_empty() {
                    *out_mask = matched;
                    return Ok(());
                }
            }
        }
    }

    if use_window_positions {
        let roots: &[usize] = slot_roots;
        let win_norms: &[u8] = norms
            .and_then(|n| n.get(base_doc as usize..))
            .map_or(&[], |n| &n[..n.len().min(crate::batch::MICRO_BATCH_DOCS)]);
        if roots.len() == 2 {
            // Direct 2-slot loop without closures or per-candidate slot indirection.
            let delta = i64::from(slot_offsets[1]) - i64::from(slot_offsets[0]);
            let ranges0: &[(u32, u32); crate::batch::MICRO_BATCH_DOCS] = &window_ranges[roots[0]];
            let ranges1: &[(u32, u32); crate::batch::MICRO_BATCH_DOCS] = &window_ranges[roots[1]];
            let pos0: &[u32] = &window_positions[roots[0]];
            let pos1: &[u32] = &window_positions[roots[1]];
            for (word_idx, &word_bits) in candidates.0.iter().enumerate() {
                let mut w = word_bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let rel = (word_idx << 6) + bit;
                    let (s0, l0) = ranges0[rel];
                    let (s1, l1) = ranges1[rel];
                    let p0 = &pos0[s0 as usize..(s0 + l0) as usize];
                    let p1 = &pos1[s1 as usize..(s1 + l1) as usize];
                    let freq = exact_pair_freq(p0, p1, delta);
                    if freq > 0 {
                        matched.set(rel);
                        if needs_score {
                            let norm_byte =
                                win_norms.get(rel).copied().unwrap_or(OMITTED_NORM_BYTE);
                            out_scores.0[rel] += state.score(boost, f64::from(freq), norm_byte);
                        }
                    }
                }
            }
            *out_mask = matched;
            return Ok(());
        }
        let offset0 = i64::from(slot_offsets[0]);
        let ranges0: &[(u32, u32); crate::batch::MICRO_BATCH_DOCS] = &window_ranges[roots[0]];
        let positions0: &[u32] = &window_positions[roots[0]];
        // Per-slot tables and offsets of slots 1.. are looked up once per window, not per
        // candidate; phrases with more slots than the table holds take the generic path.
        const HOISTED_SLOTS: usize = 8;
        let others = roots.len() - 1;
        type HoistedSlot<'h> = (&'h [(u32, u32)], &'h [u32], i64);
        let mut hoisted: [HoistedSlot<'_>; HOISTED_SLOTS] = [(&[], &[], 0); HOISTED_SLOTS];
        let mut hoisted_len = 0_usize;
        if others <= HOISTED_SLOTS {
            for (entry, (&root, &slot_offset)) in hoisted
                .iter_mut()
                .zip(roots[1..].iter().zip(&slot_offsets[1..]))
            {
                *entry = (
                    &window_ranges[root][..],
                    &window_positions[root][..],
                    i64::from(slot_offset),
                );
                hoisted_len += 1;
            }
        }
        for (word_idx, &word_bits) in candidates.0.iter().enumerate() {
            let mut w = word_bits;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let rel = (word_idx << 6) + bit;
                let (s0, l0) = ranges0[rel];
                let mut freq = 0.0_f64;
                let mut resolved = false;
                if l0 == 1 && hoisted_len == others {
                    // One occurrence per slot: a match needs every slot at the same anchor.
                    let anchor = i64::from(positions0[s0 as usize]) - offset0;
                    let mut all_one = true;
                    let mut aligned = true;
                    for &(slot_ranges, slot_positions, slot_offset) in &hoisted[..hoisted_len] {
                        let (s, l) = slot_ranges[rel];
                        if l != 1 {
                            all_one = false;
                            break;
                        }
                        aligned &= i64::from(slot_positions[s as usize]) - slot_offset == anchor;
                    }
                    if all_one {
                        freq = if aligned { 1.0 } else { 0.0 };
                        resolved = true;
                    }
                }
                if !resolved {
                    let window_ranges = &*window_ranges;
                    let window_positions = &*window_positions;
                    let positions_of = |slot: usize| {
                        let root = roots[slot];
                        let (start, len) = window_ranges[root][rel];
                        &window_positions[root][start as usize..(start + len) as usize]
                    };
                    freq = exact_phrase_freq_by_slot(slot_offsets, positions_of, scratch_cursors);
                }
                if freq > 0.0 {
                    matched.set(rel);
                    if needs_score {
                        let norm_byte = win_norms.get(rel).copied().unwrap_or(OMITTED_NORM_BYTE);
                        out_scores.0[rel] += state.score(boost, freq, norm_byte);
                    }
                }
            }
        }
        *out_mask = matched;
        return Ok(());
    }

    for (word_idx, &word_bits) in candidates.0.iter().enumerate() {
        let mut w = word_bits;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let rel = (word_idx << 6) + bit;
            let doc_id = base_doc + rel as u32;

            stats.positions_decoded_docs = stats.positions_decoded_docs.saturating_add(1);

            let mut missing_slot = false;
            for i in 0..slot_offsets.len() {
                slot_positions[i].clear();
                if let Some(alias_idx) = term_alias[i] {
                    let (left, right) = slot_positions.split_at_mut(i);
                    right[0].extend_from_slice(&left[alias_idx]);
                    continue;
                }
                for reader in &mut pos_readers[i] {
                    if !reader.read_live_doc_positions_into(doc_id, &mut slot_positions[i])? {
                        continue;
                    }
                }
                if slot_positions[i].is_empty() {
                    missing_slot = true;
                    break;
                }
                if slot_positions[i].len() > 1 && pos_readers[i].len() > 1 {
                    slot_positions[i].sort_unstable();
                }
            }
            if missing_slot {
                continue;
            }

            let freq = if slop == 0 {
                exact_phrase_freq_with_cursors(slot_offsets, slot_positions, scratch_cursors)
            } else {
                sloppy_phrase_freq_with(sloppy, slot_offsets, slot_term_ids, slot_positions, slop)
            };

            if freq > 0.0 {
                matched.set(rel);
                if needs_score {
                    let norm_byte = norms
                        .and_then(|n| n.get(doc_id as usize).copied())
                        .unwrap_or(OMITTED_NORM_BYTE);
                    out_scores.0[rel] += state.score(boost, freq, norm_byte);
                }
            }
        }
    }

    *out_mask = matched;
    Ok(())
}

/// Collects shard-level BM25 term stats for a phrase query into `cache`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_phrase_stats(
    field: &str,
    query_text: &str,
    explicit_analyzer: Option<&str>,
    expand_last_prefix: bool,
    max_expansions: usize,
    shard_stats: &mut ShardStatsView<'_>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    cache: &mut HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<()> {
    let analyzer_name = resolve_field_analyzer(explicit_analyzer, field, segments, sec);
    let tokens = analyze_phrase_tokens(analyzers, &analyzer_name, query_text)?;
    if tokens.is_empty() {
        return Ok(());
    }
    let slots = group_phrase_slots(&tokens);
    let last_slot_idx = slots.len() - 1;
    let fs = shard_stats.field_stats(field);

    for (i, slot) in slots.iter().enumerate() {
        if expand_last_prefix && i == last_slot_idx {
            for t in &slot.terms {
                for seg in segments {
                    let Some(fid) = seg.field_id_by_name(field, sec) else {
                        continue;
                    };
                    let Some(dict) = seg.term_dict(fid, sec) else {
                        continue;
                    };
                    for (term_bytes, _) in expand_prefix_terms(&dict, t.as_bytes(), max_expansions)?
                    {
                        let key = (field.to_owned(), term_bytes.clone());
                        if cache.contains_key(&key) {
                            continue;
                        }
                        let (df, ttf) = shard_stats.term_freqs_exact(field, &term_bytes)?;
                        let clamped_df = df.min(fs.doc_count);
                        cache.insert(key, (fs.with_term_total_freq(ttf), clamped_df));
                    }
                }
            }
        } else {
            for t in &slot.terms {
                let term_bytes = t.as_bytes();
                let key = (field.to_owned(), term_bytes.to_vec());
                if cache.contains_key(&key) {
                    continue;
                }
                let (df, ttf) = shard_stats.term_freqs_exact(field, term_bytes)?;
                let clamped_df = df.min(fs.doc_count);
                cache.insert(key, (fs.with_term_total_freq(ttf), clamped_df));
            }
        }
    }

    // Collect BM25 stats for the hidden `._index_phrase` field when any segment has it.
    if !expand_last_prefix && slots.len() >= 2 && !tokens_have_gaps(&tokens) {
        let phrase_field = format!("{field}{}", quorix_index::FAST_PHRASE_SUFFIX);
        let has_phrase_field = segments.iter().any(|seg| {
            seg.field_id_by_name(&phrase_field, sec).is_some_and(|fid| {
                seg.field_info(fid, sec)
                    .is_some_and(|fi| fi.indexed && fi.has_positions)
            })
        });
        if has_phrase_field {
            let pfs = shard_stats.field_stats(&phrase_field);
            for shingle in build_query_shingles(&tokens) {
                let term_bytes = shingle.term.as_bytes();
                let key = (phrase_field.clone(), term_bytes.to_vec());
                if cache.contains_key(&key) {
                    continue;
                }
                let (df, ttf) = shard_stats.term_freqs_exact(&phrase_field, term_bytes)?;
                let clamped_df = df.min(pfs.doc_count);
                cache.insert(key, (pfs.with_term_total_freq(ttf), clamped_df));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {

    #[test]
    fn phrase_model_sums_the_term_scores_at_the_phrase_frequency() {
        use quorix_common::similarity_model::SimStats;
        let model = SimModel::LmJelinekMercer(0.3_f32.to_bits());
        let field = ShardFieldStats::new(100, 1_000);
        let phrase = PhraseModel::new(model, &field, &[(10, 25), (4, 6)]);
        let norm_byte = 20_u8;
        let len = norm_lengths()[usize::from(norm_byte)];
        let expected: f64 = [(10_i64, 25_i64), (4, 6)]
            .iter()
            .map(|&(df, ttf)| {
                let stats = SimStats::new(2.0, 100, 1_000, df, ttf);
                f64::from(model.score(&stats, 3.0, len))
            })
            .sum();
        assert_eq!(phrase.score(2.0, 3.0, norm_byte), expected as f32);
        assert_eq!(phrase.score(2.0, 0.0, norm_byte), 0.0);
    }
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use quorix_analysis::AnalyzerRegistry;
    use quorix_common::{FieldId, SecurityContext, SegmentUlid};
    use quorix_index::{
        FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IndexOptions, NormsWriter,
        PositionOccurrence, PositionsSectionWriter, PostingInput, PostingsSectionWriter,
        QsegReader, QsegSegmentReader, QsegWriter, SectionKind, TermDictSectionWriter, TermMeta,
        int_to_byte4,
    };

    use super::*;
    use crate::dsl::Query;

    use crate::batch::{MICRO_BATCH_DOCS, ScoreBuffer, SelectionMask};
    use crate::exec::{CompetitivePruningState, TopKSearchOptions, execute_top_k_on_segment};
    use crate::top_k::{TotalHitsRelation, TrackTotalHits};

    fn ulid_from_seed(seed: u64) -> SegmentUlid {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&seed.to_be_bytes());
        bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
        SegmentUlid::from_bytes(bytes)
    }

    /// Builds a multi-window synthetic segment where `"marathon"`, `"trail"`, and `"running"`
    /// are all stored as `DENSE_BITSET` postings with mixed matching phrases, non-matching
    /// conjunctions, and varying document lengths/term frequencies.
    fn build_dense_phrase_segment(doc_count: u32, with_offsets: bool) -> QsegSegmentReader {
        build_dense_phrase_segment_with_mode(doc_count, with_offsets, false)
    }

    fn build_dense_phrase_segment_with_mode(
        doc_count: u32,
        with_offsets: bool,
        uniform_ties: bool,
    ) -> QsegSegmentReader {
        build_dense_phrase_segment_full(doc_count, with_offsets, uniform_ties, true)
    }

    /// Like [`build_dense_phrase_segment_with_mode`]; with `norms_enabled == false` the field is
    /// mapped with `norms: false`, so the postings carry the omitted-norm byte and no norms
    /// section is written.
    fn build_dense_phrase_segment_full(
        doc_count: u32,
        with_offsets: bool,
        uniform_ties: bool,
        norms_enabled: bool,
    ) -> QsegSegmentReader {
        let mut qseg = QsegWriter::new(ulid_from_seed(99_001), doc_count).expect("QsegWriter::new");
        let index_options = if with_offsets {
            IndexOptions::Offsets
        } else {
            IndexOptions::Positions
        };

        let field_infos = FieldInfosProto {
            schema_version: 1,
            fields: vec![FieldInfoEntry {
                field_id: 1,
                name: "description".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: norms_enabled,
                has_positions: true,
                has_offsets: with_offsets,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            }],
        };
        qseg.add_field_infos(&field_infos).expect("add_field_infos");

        let mut postings_writer = PostingsSectionWriter::new();
        let mut positions_writer = PositionsSectionWriter::new();
        let mut td_writer = TermDictSectionWriter::new();
        let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

        let mut terms: BTreeMap<&str, BTreeMap<u32, Vec<PositionOccurrence>>> = BTreeMap::new();
        let mut norms: Vec<u8> = Vec::with_capacity(doc_count as usize);
        let mut sum_ttf = 0_u64;

        let occ = |pos: u32| {
            if with_offsets {
                let start = pos * 8;
                PositionOccurrence::with_offsets(pos, start, start + 6)
            } else {
                PositionOccurrence::position_only(pos)
            }
        };

        for doc_id in 0..doc_count {
            // Vary document lengths sharply across 128-doc blocks so some blocks score much higher
            // than others and block-level pruning can skip low-scoring blocks cleanly. When
            // `uniform_ties` is true, every matching doc shares the exact same length and tf.
            let is_short_boosted = !uniform_ties && doc_id % 197 == 0;
            let dl: u32 = if uniform_ties {
                10
            } else if is_short_boosted {
                3
            } else {
                40 + (doc_id % 120)
            };
            norms.push(int_to_byte4(dl));
            sum_ttf += u64::from(dl);

            let mode = doc_id % 5;
            if mode == 0 || mode == 1 {
                // Exact phrase match: "marathon trail running" at [0, 1, 2].
                terms
                    .entry("marathon")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(0));
                terms
                    .entry("trail")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(1));
                terms
                    .entry("running")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(2));
                if is_short_boosted {
                    // Add a second occurrence on short boosted docs for clear top-k separation.
                    terms
                        .entry("marathon")
                        .or_default()
                        .entry(doc_id)
                        .or_default()
                        .push(occ(3));
                    terms
                        .entry("trail")
                        .or_default()
                        .entry(doc_id)
                        .or_default()
                        .push(occ(4));
                    terms
                        .entry("running")
                        .or_default()
                        .entry(doc_id)
                        .or_default()
                        .push(occ(5));
                }
            } else if mode == 2 {
                // Non-matching conjunction: all 3 terms exist, but wrong order/spacing.
                terms
                    .entry("running")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(0));
                terms
                    .entry("marathon")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(2));
                terms
                    .entry("trail")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(5));
            } else if mode == 3 {
                // Only two of three terms.
                terms
                    .entry("marathon")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(0));
                terms
                    .entry("trail")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(1));
            } else {
                // Only one term.
                terms
                    .entry("running")
                    .or_default()
                    .entry(doc_id)
                    .or_default()
                    .push(occ(0));
            }
        }

        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(terms.len());
        let mut sum_df = 0_u64;
        for (term, per_doc) in &terms {
            let mut posting_inputs = Vec::with_capacity(per_doc.len());
            let mut pos_inputs: Vec<(u32, Vec<PositionOccurrence>)> =
                Vec::with_capacity(per_doc.len());
            for (&doc_id, occs) in per_doc {
                let tf = occs.len() as u32;
                let norm_byte = if norms_enabled {
                    norms[doc_id as usize]
                } else {
                    OMITTED_NORM_BYTE
                };
                posting_inputs.push(PostingInput::new(doc_id, tf, norm_byte));
                pos_inputs.push((doc_id, occs.clone()));
            }
            sum_df += posting_inputs.len() as u64;
            let p_meta = postings_writer
                .write_term_dense_bitset(&posting_inputs, true)
                .expect("write_term_dense_bitset");
            let pos_meta = positions_writer
                .write_term(
                    index_options,
                    pos_inputs.iter().map(|(d, v)| (*d, v.as_slice())),
                )
                .expect("write_term positions");
            let term_meta = TermMeta::from(&p_meta)
                .with_positions_meta(&pos_meta)
                .expect("with_positions_meta");
            entries.push((term.as_bytes().to_vec(), term_meta));
        }

        td_writer
            .write_field(
                1,
                u64::from(doc_count),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write_field");
        if norms_enabled {
            norms_writer
                .add_field(FieldId::new(1), norms)
                .expect("norms");
        }

        let (td_bytes, _) = td_writer.finish().expect("td");
        let postings_bytes = postings_writer.finish();
        let positions_bytes = positions_writer.finish().expect("positions");

        qseg.add_section(SectionKind::TermDictFst, td_bytes)
            .expect("add td");
        qseg.add_section(SectionKind::Postings, postings_bytes)
            .expect("add postings");
        qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
            .expect("add positions");
        if norms_enabled {
            norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
        }

        qseg.set_field_stats(vec![FieldBm25Stats {
            field_id: 1,
            doc_count: u64::from(doc_count),
            sum_total_term_freq: sum_ttf,
            sum_doc_freq: sum_df,
        }]);

        let (bytes, _) = qseg.into_bytes().expect("into_bytes");
        let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
        QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg")
    }

    fn run_phrase_windows(
        query: &MatchPhraseQuery,
        segment: &QsegSegmentReader,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        doc_count: u32,
        pruning: Option<&CompetitivePruningState>,
    ) -> (Vec<(u32, f32)>, QueryExecutionStats) {
        let segments: &[&dyn SegmentReader] = &[segment];
        let mut shard_stats = ShardStatsView::from_segments(segments, sec);
        let mut term_stat_cache = HashMap::new();
        collect_phrase_stats(
            &query.field,
            &query.query,
            query.analyzer.as_deref(),
            false,
            0,
            &mut shard_stats,
            segments,
            sec,
            analyzers,
            &mut term_stat_cache,
        )
        .expect("collect_phrase_stats");

        let mut cache = PhraseCursorCache::new();
        let mut stats = QueryExecutionStats::default();
        let mut hits = Vec::new();
        let bm25 = Bm25Params::default();

        let mut base_doc = 0_u32;
        while base_doc < doc_count {
            let valid = (doc_count - base_doc).min(MICRO_BATCH_DOCS as u32) as usize;
            let mut active = SelectionMask::new_all();
            active.mask_tail(valid);
            let mut out_mask = SelectionMask::new_empty();
            let mut out_scores = ScoreBuffer::new();
            eval_match_phrase_window(
                query,
                segment,
                sec,
                analyzers,
                bm25,
                &term_stat_cache,
                base_doc,
                &active,
                true,
                pruning,
                None,
                &mut out_mask,
                &mut out_scores,
                &mut cache,
                &mut stats,
            )
            .expect("eval_match_phrase_window");
            out_mask.for_each_active(|rel| {
                hits.push((base_doc + u32::from(rel), out_scores.0[rel as usize]));
            });
            base_doc = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
        }

        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        (hits, stats)
    }

    #[test]
    fn dense_phrase_pruned_matches_exhaustive_top_k_and_totals() {
        let doc_count = 2_560_u32;
        let expected_total = (0..doc_count).filter(|d| d % 5 == 0 || d % 5 == 1).count();
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let parsed = crate::dsl::parse_query_dsl(
            r#"{"match_phrase":{"description":"marathon trail running"}}"#,
        )
        .expect("parse_query_dsl");
        let Query::MatchPhrase(mp) = parsed.clone() else {
            panic!("expected MatchPhrase query");
        };

        for with_offsets in [false, true] {
            let seg = build_dense_phrase_segment(doc_count, with_offsets);

            // 1. Exhaustive window evaluation (no competitive pruning).
            let (exhaustive_hits, exhaustive_stats) =
                run_phrase_windows(&mp, &seg, &sec, &analyzers, doc_count, None);
            assert_eq!(exhaustive_hits.len(), expected_total);
            let exhaustive_top10: Vec<(u32, u32)> = exhaustive_hits
                .iter()
                .take(10)
                .map(|&(d, s)| (d, s.to_bits()))
                .collect();

            // 2. Pruned window evaluation with threshold equal to the 10th-best score.
            let pruning = CompetitivePruningState::new(100);
            pruning.record_hits(101);
            pruning.publish_min_competitive_score(exhaustive_hits[9].1, exhaustive_hits[9].0);
            let (pruned_hits, pruned_stats) =
                run_phrase_windows(&mp, &seg, &sec, &analyzers, doc_count, Some(&pruning));
            let pruned_top10: Vec<(u32, u32)> = pruned_hits
                .iter()
                .take(10)
                .map(|&(d, s)| (d, s.to_bits()))
                .collect();

            assert_eq!(
                pruned_top10, exhaustive_top10,
                "pruned top-10 must match exhaustive bit-for-bit (with_offsets={with_offsets})"
            );
            assert!(
                pruned_stats.positions_decoded_docs < exhaustive_stats.positions_decoded_docs,
                "block-level pruning must skip decoding positions for non-competitive docs"
            );

            // 3. End-to-end top-k API parity: `track_total_hits: true` vs capped count.
            let mut accurate_opts = TopKSearchOptions::new(&analyzers, &sec);
            accurate_opts.size = 10;
            accurate_opts.track_total_hits = TrackTotalHits::Accurate;
            let accurate =
                execute_top_k_on_segment(&parsed, &seg, accurate_opts).expect("accurate");
            assert_eq!(accurate.total_hits.relation, TotalHitsRelation::Eq);
            assert_eq!(accurate.total_hits.value, expected_total as u64);

            let mut capped_opts = TopKSearchOptions::new(&analyzers, &sec);
            capped_opts.size = 10;
            capped_opts.track_total_hits = TrackTotalHits::Count(250);
            let capped = execute_top_k_on_segment(&parsed, &seg, capped_opts).expect("capped");

            let accurate_top10: Vec<(u32, u32)> = accurate
                .hits
                .iter()
                .map(|h| (h.doc_id, h.score.to_bits()))
                .collect();
            let capped_top10: Vec<(u32, u32)> = capped
                .hits
                .iter()
                .map(|h| (h.doc_id, h.score.to_bits()))
                .collect();
            assert_eq!(capped_top10, accurate_top10);
            assert_eq!(accurate_top10, exhaustive_top10);
            assert!(
                capped.total_hits.value >= 250,
                "capped total_hits must be at least the tracking threshold"
            );
        }
    }

    /// The window-level impact bound (chunk directory `max_tf` / `min_norm` of the dense slots)
    /// must never drop a document that the unpruned path would return, on a field with norms and
    /// on one with norms disabled.
    #[test]
    fn window_impact_bound_matches_unpruned_path_with_and_without_norms() {
        let doc_count = 6_144_u32;
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let parsed = crate::dsl::parse_query_dsl(
            r#"{"match_phrase":{"description":"marathon trail running"}}"#,
        )
        .expect("parse_query_dsl");
        let Query::MatchPhrase(mp) = parsed else {
            panic!("expected MatchPhrase query");
        };

        for norms_enabled in [true, false] {
            let seg = build_dense_phrase_segment_full(doc_count, false, false, norms_enabled);
            let (exhaustive, _) = run_phrase_windows(&mp, &seg, &sec, &analyzers, doc_count, None);
            assert!(exhaustive.len() > 400, "norms_enabled={norms_enabled}");
            let by_doc: HashMap<u32, u32> =
                exhaustive.iter().map(|&(d, s)| (d, s.to_bits())).collect();

            for rank in [1_usize, 10, 100, 400] {
                let (thr_doc, thr_score) = exhaustive[rank - 1];
                let pruning = CompetitivePruningState::new(100);
                pruning.record_hits(101);
                pruning.publish_min_competitive_score(thr_score, thr_doc);
                let (pruned, _) =
                    run_phrase_windows(&mp, &seg, &sec, &analyzers, doc_count, Some(&pruning));

                // Every surviving hit is scored exactly like the unpruned path.
                for &(d, s) in &pruned {
                    assert_eq!(
                        by_doc.get(&d).copied(),
                        Some(s.to_bits()),
                        "doc {d} score differs (norms_enabled={norms_enabled}, rank={rank})"
                    );
                }
                // Nothing that can still enter the top-`rank` is lost.
                let pruned_docs: std::collections::HashSet<u32> =
                    pruned.iter().map(|&(d, _)| d).collect();
                for &(d, s) in &exhaustive {
                    let competitive = s > thr_score || (s == thr_score && d <= thr_doc);
                    if competitive {
                        assert!(
                            pruned_docs.contains(&d),
                            "competitive doc {d} (score {s}) was pruned \
                             (norms_enabled={norms_enabled}, rank={rank})"
                        );
                    }
                }
                let exhaustive_topk: Vec<(u32, u32)> = exhaustive
                    .iter()
                    .take(rank)
                    .map(|&(d, s)| (d, s.to_bits()))
                    .collect();
                let pruned_topk: Vec<(u32, u32)> = pruned
                    .iter()
                    .take(rank)
                    .map(|&(d, s)| (d, s.to_bits()))
                    .collect();
                assert_eq!(
                    pruned_topk, exhaustive_topk,
                    "top-{rank} (norms_enabled={norms_enabled})"
                );
            }
        }
    }

    #[test]
    fn dense_phrase_tie_aware_pruning_skips_tied_blocks() {
        let doc_count = 6_144_u32;
        let expected_total = (0..doc_count).filter(|d| d % 5 == 0 || d % 5 == 1).count();
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let parsed = crate::dsl::parse_query_dsl(
            r#"{"match_phrase":{"description":"marathon trail running"}}"#,
        )
        .expect("parse_query_dsl");
        let Query::MatchPhrase(mp) = parsed.clone() else {
            panic!("expected MatchPhrase query");
        };

        let seg = build_dense_phrase_segment_with_mode(doc_count, false, true);

        let (exhaustive_hits, exhaustive_stats) =
            run_phrase_windows(&mp, &seg, &sec, &analyzers, doc_count, None);
        assert_eq!(exhaustive_hits.len(), expected_total);
        let exhaustive_top10: Vec<(u32, u32)> = exhaustive_hits
            .iter()
            .take(10)
            .map(|&(d, s)| (d, s.to_bits()))
            .collect();
        // Verify all matching docs share an exact score tie.
        let tied_score_bits = exhaustive_top10[0].1;
        assert!(
            exhaustive_hits
                .iter()
                .all(|&(_, s)| s.to_bits() == tied_score_bits),
            "expected all matching docs to share an exact score tie"
        );

        let pruning = CompetitivePruningState::new(100);
        pruning.record_hits(101);
        pruning.publish_min_competitive_score(exhaustive_hits[9].1, exhaustive_hits[9].0);
        let (pruned_hits, pruned_stats) =
            run_phrase_windows(&mp, &seg, &sec, &analyzers, doc_count, Some(&pruning));
        let pruned_top10: Vec<(u32, u32)> = pruned_hits
            .iter()
            .take(10)
            .map(|&(d, s)| (d, s.to_bits()))
            .collect();
        assert_eq!(pruned_top10, exhaustive_top10);
        assert!(
            pruned_stats.positions_decoded_docs * 4 < exhaustive_stats.positions_decoded_docs,
            "tie-aware pruning must skip most tied blocks (pruned={}, exhaustive={})",
            pruned_stats.positions_decoded_docs,
            exhaustive_stats.positions_decoded_docs
        );

        let mut accurate_opts = TopKSearchOptions::new(&analyzers, &sec);
        accurate_opts.size = 10;
        accurate_opts.track_total_hits = TrackTotalHits::Accurate;
        let accurate = execute_top_k_on_segment(&parsed, &seg, accurate_opts).expect("accurate");
        let mut capped_opts = TopKSearchOptions::new(&analyzers, &sec);
        capped_opts.size = 10;
        capped_opts.track_total_hits = TrackTotalHits::Count(250);
        let capped = execute_top_k_on_segment(&parsed, &seg, capped_opts).expect("capped");
        let accurate_top10: Vec<(u32, u32)> = accurate
            .hits
            .iter()
            .map(|h| (h.doc_id, h.score.to_bits()))
            .collect();
        let capped_top10: Vec<(u32, u32)> = capped
            .hits
            .iter()
            .map(|h| (h.doc_id, h.score.to_bits()))
            .collect();
        assert_eq!(capped_top10, accurate_top10);
        assert_eq!(accurate_top10, exhaustive_top10);
    }

    #[test]
    fn multi_window_phrase_resolved_matches_exhaustive_and_naive() {
        let doc_count = 3_072_u32;
        let expected_phrase_total = (0..doc_count).filter(|d| d % 5 == 0 || d % 5 == 1).count();
        let expected_single_total = (0..doc_count).filter(|d| d % 5 != 4).count();
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();

        let phrase_q = crate::dsl::parse_query_dsl(
            r#"{"match_phrase":{"description":"marathon trail running"}}"#,
        )
        .expect("parse phrase query");
        let Query::MatchPhrase(phrase_mp) = phrase_q.clone() else {
            panic!("expected MatchPhrase query");
        };
        let single_q =
            crate::dsl::parse_query_dsl(r#"{"match_phrase":{"description":"marathon"}}"#)
                .expect("parse single-term phrase query");

        for uniform_ties in [true, false] {
            let seg = build_dense_phrase_segment_with_mode(doc_count, false, uniform_ties);

            let (fallback_hits, _) =
                run_phrase_windows(&phrase_mp, &seg, &sec, &analyzers, doc_count, None);
            assert_eq!(fallback_hits.len(), expected_phrase_total);
            assert!(
                fallback_hits.iter().all(|&(d, _)| d % 5 == 0 || d % 5 == 1),
                "naive position check failed (uniform_ties={uniform_ties})"
            );
            let fallback_top25: Vec<(u32, u32)> = fallback_hits
                .iter()
                .take(25)
                .map(|&(d, s)| (d, s.to_bits()))
                .collect();

            let mut exh_opts = TopKSearchOptions::new(&analyzers, &sec);
            exh_opts.size = 25;
            exh_opts.track_total_hits = TrackTotalHits::Accurate;
            exh_opts.force_strategy = Some(crate::exec::DisjunctionStrategy::Exhaustive);
            let exh = execute_top_k_on_segment(&phrase_q, &seg, exh_opts).expect("exhaustive");

            let mut def_opts = TopKSearchOptions::new(&analyzers, &sec);
            def_opts.size = 25;
            def_opts.track_total_hits = TrackTotalHits::Accurate;
            let def = execute_top_k_on_segment(&phrase_q, &seg, def_opts).expect("default");

            let mut capped_opts = TopKSearchOptions::new(&analyzers, &sec);
            capped_opts.size = 25;
            capped_opts.track_total_hits = TrackTotalHits::Count(150);
            let capped = execute_top_k_on_segment(&phrase_q, &seg, capped_opts).expect("capped");

            let exh_top: Vec<(u32, u32)> = exh
                .hits
                .iter()
                .map(|h| (h.doc_id, h.score.to_bits()))
                .collect();
            let def_top: Vec<(u32, u32)> = def
                .hits
                .iter()
                .map(|h| (h.doc_id, h.score.to_bits()))
                .collect();
            let capped_top: Vec<(u32, u32)> = capped
                .hits
                .iter()
                .map(|h| (h.doc_id, h.score.to_bits()))
                .collect();

            assert_eq!(exh.total_hits.relation, TotalHitsRelation::Eq);
            assert_eq!(exh.total_hits.value, expected_phrase_total as u64);
            assert_eq!(def.total_hits.relation, TotalHitsRelation::Eq);
            assert_eq!(def.total_hits.value, expected_phrase_total as u64);
            assert_eq!(def_top, exh_top);
            assert_eq!(capped_top, exh_top);
            assert_eq!(exh_top, fallback_top25);

            // Single-slot phrase query covers both all-TF-1 and mixed-TF dense paths.
            let mut s_exh_opts = TopKSearchOptions::new(&analyzers, &sec);
            s_exh_opts.size = 25;
            s_exh_opts.track_total_hits = TrackTotalHits::Accurate;
            s_exh_opts.force_strategy = Some(crate::exec::DisjunctionStrategy::Exhaustive);
            let s_exh =
                execute_top_k_on_segment(&single_q, &seg, s_exh_opts).expect("single exhaustive");

            let mut s_def_opts = TopKSearchOptions::new(&analyzers, &sec);
            s_def_opts.size = 25;
            s_def_opts.track_total_hits = TrackTotalHits::Accurate;
            let s_def =
                execute_top_k_on_segment(&single_q, &seg, s_def_opts).expect("single default");

            let s_exh_top: Vec<(u32, u32)> = s_exh
                .hits
                .iter()
                .map(|h| (h.doc_id, h.score.to_bits()))
                .collect();
            let s_def_top: Vec<(u32, u32)> = s_def
                .hits
                .iter()
                .map(|h| (h.doc_id, h.score.to_bits()))
                .collect();
            assert_eq!(s_exh.total_hits.value, expected_single_total as u64);
            assert_eq!(s_def.total_hits.value, expected_single_total as u64);
            assert!(s_def.hits.iter().all(|h| h.doc_id % 5 != 4));
            assert_eq!(s_def_top, s_exh_top);
        }
    }

    #[test]
    fn window_positions_match_per_doc_reads_across_skipped_and_mixed_windows() {
        let doc_count = 5_000_u32;
        let sec = SecurityContext::unrestricted();
        let segment = build_dense_phrase_segment(doc_count, false);
        let fid = segment
            .field_id_by_name("description", &sec)
            .expect("field id");
        let dict = segment.term_dict(fid, &sec).expect("term dict");
        let view = segment
            .positions_offsets(fid, &sec)
            .expect("positions view");

        for term in ["marathon", "trail", "running"] {
            let meta = dict
                .seek_exact(term.as_bytes())
                .expect("seek_exact")
                .expect("term present");
            let mut batched = view.open_term(&meta).expect("open batched");
            let mut per_doc = view.open_term(&meta).expect("open per doc");
            let mut rng = 0x9E37_79B9_7F4A_7C15_u64 ^ u64::from(meta.doc_freq);

            let mut base_doc = 0_u32;
            let mut window = 0_usize;
            while base_doc < doc_count {
                let valid = (doc_count - base_doc).min(MICRO_BATCH_DOCS as u32) as usize;
                // Windows 1 and 3 are never visited, so the cursor has to sum the gap.
                let visited = window != 1 && window != 3;
                if visited {
                    let mut words = [0_u64; 16];
                    for word in &mut words {
                        rng = rng
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        // Sparse, dense and empty words all occur.
                        *word = match (rng >> 60) & 3 {
                            0 => 0,
                            1 => rng,
                            2 => u64::MAX,
                            _ => rng & (rng >> 7),
                        };
                    }
                    let mut mask = SelectionMask::from_words(words);
                    mask.mask_tail(valid);

                    let mut out = Vec::new();
                    let mut ranges = Box::new([(u32::MAX, u32::MAX); MICRO_BATCH_DOCS]);
                    if window % 5 == 4 {
                        // Per-document reads on the same reader keep it consistent for the
                        // following batched window.
                        mask.for_each_active(|rel| {
                            let start = out.len();
                            batched
                                .read_live_doc_positions_into(base_doc + u32::from(rel), &mut out)
                                .expect("per-doc read");
                            ranges[rel as usize] = (start as u32, (out.len() - start) as u32);
                        });
                    } else {
                        batched
                            .read_window_positions_into(
                                base_doc,
                                mask.as_words(),
                                &mut out,
                                &mut ranges,
                            )
                            .expect("window read");
                    }

                    mask.for_each_active(|rel| {
                        let mut expected = Vec::new();
                        per_doc
                            .read_live_doc_positions_into(base_doc + u32::from(rel), &mut expected)
                            .expect("reference read");
                        let (start, len) = ranges[rel as usize];
                        assert_eq!(
                            &out[start as usize..(start + len) as usize],
                            expected.as_slice(),
                            "term {term} doc {}",
                            base_doc + u32::from(rel)
                        );
                    });
                }
                base_doc += MICRO_BATCH_DOCS as u32;
                window += 1;
            }
        }
    }

    #[test]
    fn exact_phrase_freq_single_occurrence_fast_path_matches_two_pointer() {
        let offsets = [0_u32, 1, 2];
        let aligned = [vec![4_u32], vec![5], vec![6]];
        let shifted = [vec![4_u32], vec![5], vec![7]];
        assert_eq!(exact_phrase_freq(&offsets, &aligned), 1.0);
        assert_eq!(exact_phrase_freq(&offsets, &shifted), 0.0);
        let two = [vec![9_u32], vec![10]];
        assert_eq!(exact_phrase_freq(&[0, 1], &two), 1.0);
        assert_eq!(exact_phrase_freq(&[0, 2], &two), 0.0);
        // A repeated term at slots 0 and 2 with one occurrence cannot form the phrase.
        let repeated = [vec![3_u32], vec![4], vec![3]];
        assert_eq!(exact_phrase_freq(&offsets, &repeated), 0.0);
    }

    fn test_term_meta(doc_freq: u32, total_term_freq: u64) -> TermMeta {
        TermMeta {
            doc_freq,
            total_term_freq,
            postings_offset: 0,
            skip_offset: 0,
            postings_len: 0,
            block_count: 1,
            container_mode: 0,
            flags: 0,
            pos_offset: 0,
            pos_len: 0,
            start_offsets_offset: 0,
            start_offsets_len: 0,
            len_offsets_offset: 0,
            len_offsets_len: 0,
        }
    }

    #[test]
    fn single_slot_shingle_aligns_idfs_when_first_term_missing_in_segment() {
        let seg = build_dense_phrase_segment(4, false);
        let field = "body._index_phrase";
        let fid = FieldId::new(0);
        let sec = SecurityContext::unrestricted();
        let meta_b = test_term_meta(5, 5);
        let meta_a = test_term_meta(1, 1);
        let slots = vec![PhraseSlot {
            terms: vec!["a_shingle".to_owned(), "b_shingle".to_owned()],
            rel_pos: 0,
        }];
        let mut cache = HashMap::new();
        let fs = ShardFieldStats::new(100, 500);
        cache.insert((field.to_owned(), b"a_shingle".to_vec()), (fs, 1));
        cache.insert((field.to_owned(), b"b_shingle".to_vec()), (fs, 40));

        // Segment 1 has only `b_shingle` (first shingle `a_shingle` is absent).
        let (_, split_scorers, lut, _, _) = compute_phrase_scoring(
            field,
            &slots,
            &[vec![("b_shingle".to_owned(), meta_b)]],
            false,
            0,
            &seg,
            fid,
            &sec,
            &cache,
            Bm25Params::default(),
        );
        // Merged segment has both `a_shingle` and `b_shingle`.
        let (_, merged_scorers, _, _, _) = compute_phrase_scoring(
            field,
            &slots,
            &[vec![
                ("a_shingle".to_owned(), meta_a),
                ("b_shingle".to_owned(), meta_b),
            ]],
            false,
            0,
            &seg,
            fid,
            &sec,
            &cache,
            Bm25Params::default(),
        );
        let split = split_scorers.expect("split scorers");
        let merged = merged_scorers.expect("merged scorers");
        assert_eq!(split.len(), 1);
        assert_eq!(merged.len(), 2);
        // `b_shingle` must get its own df=40 IDF, matching index 1 of the merged segment.
        assert_eq!(
            split[0].score(1.5, 2.0, &lut, OMITTED_NORM_BYTE),
            merged[1].score(1.5, 2.0, &lut, OMITTED_NORM_BYTE),
        );
        assert_ne!(
            split[0].score(1.5, 2.0, &lut, OMITTED_NORM_BYTE),
            merged[0].score(1.5, 2.0, &lut, OMITTED_NORM_BYTE),
        );
    }

    #[test]
    fn single_slot_shingle_respects_boolean_legacy_and_model_similarities() {
        let seg = build_dense_phrase_segment(4, false);
        let field = "body._index_phrase";
        let fid = FieldId::new(0);
        let sec = SecurityContext::unrestricted();
        let meta = test_term_meta(10, 20);
        let slots = vec![PhraseSlot {
            terms: vec!["s1".to_owned(), "s2".to_owned()],
            rel_pos: 0,
        }];
        let resolved = vec![vec![("s1".to_owned(), meta), ("s2".to_owned(), meta)]];

        let make_cache = |sim_str: &str| {
            let mut fs = ShardFieldStats::new(100, 1_000);
            fs.similarity = crate::bm25::FieldSimilarity::from_segment_string(sim_str);
            fs.term_total_freq = 20;
            let mut cache = HashMap::new();
            cache.insert((field.to_owned(), b"s1".to_vec()), (fs, 10));
            cache.insert((field.to_owned(), b"s2".to_vec()), (fs, 10));
            (fs, cache)
        };

        // Boolean similarity scores each matching shingle with `boost`.
        let (_, bool_cache) = make_cache("boolean");
        let (bool_total, bool_scorers, bool_lut, _, _) = compute_phrase_scoring(
            field,
            &slots,
            &resolved,
            false,
            0,
            &seg,
            fid,
            &sec,
            &bool_cache,
            Bm25Params::default(),
        );
        let bool_scorers = bool_scorers.expect("bool scorers");
        assert_eq!(bool_total, 2.0);
        assert_eq!(bool_scorers[0].score(2.5, 1.0, &bool_lut, 10), 2.5);
        assert_eq!(bool_scorers[0].score(2.5, 5.0, &bool_lut, 200), 2.5);

        // LegacyBM25 scales BM25 score by `1 + k1`.
        let (_, bm25_cache) = make_cache("BM25:k1=1.2,b=0.75");
        let (_, legacy_cache) = make_cache("LegacyBM25:k1=1.2,b=0.75");
        let (_, bm25_scorers, bm25_lut, _, _) = compute_phrase_scoring(
            field,
            &slots,
            &resolved,
            false,
            0,
            &seg,
            fid,
            &sec,
            &bm25_cache,
            Bm25Params::default(),
        );
        let (_, legacy_scorers, legacy_lut, _, _) = compute_phrase_scoring(
            field,
            &slots,
            &resolved,
            false,
            0,
            &seg,
            fid,
            &sec,
            &legacy_cache,
            Bm25Params::default(),
        );
        let s_bm25 = bm25_scorers.expect("bm25")[0].score(1.0, 2.0, &bm25_lut, 20);
        let s_legacy = legacy_scorers.expect("legacy")[0].score(1.0, 2.0, &legacy_lut, 20);
        assert!(
            (s_legacy - s_bm25 * 2.2).abs() < 1e-5,
            "legacy={s_legacy} vs bm25*2.2={}",
            s_bm25 * 2.2
        );

        // Non-BM25 model similarity (LM Jelinek-Mercer) uses `PhraseModel`.
        let (lm_fs, lm_cache) = make_cache("LMJM:l=0.3");
        let (_, lm_scorers, lm_lut, _, _) = compute_phrase_scoring(
            field,
            &slots,
            &resolved,
            false,
            0,
            &seg,
            fid,
            &sec,
            &lm_cache,
            Bm25Params::default(),
        );
        let expected_pm = PhraseModel::new(
            lm_fs.similarity.model().expect("model"),
            &lm_fs,
            &[(10, 20)],
        );
        assert_eq!(
            lm_scorers.expect("lm")[0].score(1.5, 2.0, &lm_lut, 20),
            expected_pm.score(1.5, 2.0, 20),
        );
    }

    #[test]
    fn legacy_qpoz_segment_answers_match_phrase_via_mapped_sidecar() {
        use quorix_index::norms_positions::maybe_compress_positions_zstd;

        let dir = std::env::temp_dir().join(format!("quorix-phrase-qpoz-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let ulid = SegmentUlid::from_bytes([0x44; 16]);
        let mut qseg = QsegWriter::new(ulid, 2).expect("qseg");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![FieldInfoEntry {
                field_id: 1,
                name: "body".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: None,
            }],
        })
        .expect("field infos");
        let mut td_writer = TermDictSectionWriter::new();
        let mut postings_writer = PostingsSectionWriter::new();
        let mut positions_writer = PositionsSectionWriter::new();
        let mut norms_writer = NormsWriter::new(2).expect("norms");
        norms_writer
            .add_field(
                FieldId::new(1),
                vec![
                    quorix_index::encode_doc_length_norm(std::iter::repeat_n(1, 256), true),
                    quorix_index::encode_doc_length_norm(std::iter::repeat_n(1, 256), true),
                ],
            )
            .expect("add norms");
        let mut fw = td_writer.begin_field(1, 2).expect("begin field");
        // Emit enough repetitive positions for `maybe_compress_positions_zstd` (Zstd-1) to wrap them in QPOZ.
        let hello_doc0: Vec<PositionOccurrence> = (0..1024)
            .map(|i| PositionOccurrence::position_only(i * 4))
            .collect();
        let hello_doc1: Vec<PositionOccurrence> = (0..1024)
            .map(|i| PositionOccurrence::position_only(i * 4 + 2))
            .collect();
        let world_doc0: Vec<PositionOccurrence> = (0..1024)
            .map(|i| PositionOccurrence::position_only(i * 4 + 1))
            .collect();
        let world_doc1: Vec<PositionOccurrence> = (0..1024)
            .map(|i| PositionOccurrence::position_only(i * 4))
            .collect();
        for (term, d0, d1) in [
            (
                b"hello".as_slice(),
                hello_doc0.as_slice(),
                hello_doc1.as_slice(),
            ),
            (
                b"world".as_slice(),
                world_doc0.as_slice(),
                world_doc1.as_slice(),
            ),
        ] {
            let pm = postings_writer
                .write_term(
                    &[PostingInput::new(0, 1024, 0), PostingInput::new(1, 1024, 0)],
                    true,
                )
                .expect("postings");
            let posm = positions_writer
                .write_term(IndexOptions::Positions, [(0u32, d0), (1u32, d1)])
                .expect("positions");
            let meta = TermMeta::from(&pm)
                .with_positions_meta(&posm)
                .expect("meta");
            fw.add_term(term, meta).expect("add term");
        }
        fw.finish().expect("finish field");
        let (td_bytes, _) = td_writer.finish().expect("td");
        let qpoz = maybe_compress_positions_zstd(positions_writer.finish().expect("pos"));
        assert_eq!(&qpoz[..4], b"QPOZ");
        qseg.add_section(SectionKind::TermDictFst, td_bytes)
            .expect("add td");
        qseg.add_section(SectionKind::Postings, postings_writer.finish())
            .expect("add postings");
        qseg.add_section(SectionKind::PositionsOffsets, qpoz)
            .expect("add qpoz");
        norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
        qseg.set_field_stats(vec![FieldBm25Stats {
            field_id: 1,
            doc_count: 2,
            sum_total_term_freq: 4096,
            sum_doc_freq: 4,
        }]);

        let qseg_path = dir.join(format!("seg_{ulid}.qseg"));
        let mut f = std::fs::File::create(&qseg_path).expect("create");
        qseg.write_to_writer(&mut f).expect("write");
        f.sync_all().expect("sync");
        drop(f);

        let sidecar = dir.join(format!("seg_{ulid}.qseg.qpos"));
        let query = MatchPhraseQuery::new("body", "hello world");
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();

        let reader = Arc::new(QsegReader::open_path_mmap(&qseg_path).expect("open"));
        let seg = QsegSegmentReader::from_qseg(reader, None, None).expect("seg");
        let (hits, _) = run_phrase_windows(&query, &seg, &sec, &analyzers, 2, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 0);
        assert!(sidecar.exists());
        drop(seg);

        // Corrupt the sidecar and confirm reopening answers identically after rebuilding it.
        std::fs::write(&sidecar, b"truncated").expect("corrupt sidecar");
        let reader2 = Arc::new(QsegReader::open_path_mmap(&qseg_path).expect("reopen"));
        let seg2 = QsegSegmentReader::from_qseg(reader2, None, None).expect("seg2");
        let (hits2, _) = run_phrase_windows(&query, &seg2, &sec, &analyzers, 2, None);
        assert_eq!(hits2.len(), 1);
        assert_eq!(hits2[0].0, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exact_pair_freq_matches_naive_across_skew_duplicates_and_boundaries() {
        let naive = |p0: &[u32], p1: &[u32], delta: i64| -> u32 {
            let (mut i, mut j, mut freq) = (0_usize, 0_usize, 0_u32);
            while i < p0.len() && j < p1.len() {
                let target = i64::from(p0[i]) + delta;
                let cur = i64::from(p1[j]);
                if cur < target {
                    j += 1;
                } else if cur > target {
                    i += 1;
                } else {
                    freq += 1;
                    i += 1;
                    j += 1;
                }
            }
            freq
        };

        let cases: Vec<(Vec<u32>, Vec<u32>, i64)> = vec![
            (vec![], vec![1, 2], 1),
            (vec![1], vec![2], 1),
            (vec![1], vec![3], 1),
            // Duplicate positions (document-side synonyms) inside balanced 4x4 boxes.
            (
                vec![0, 0, 1, 2, 2, 2, 5, 6, 7, 7, 8, 9],
                vec![1, 1, 1, 3, 3, 6, 7, 8, 8, 8, 9, 10],
                1,
            ),
            // Skewed p0 << p1 and p1 << p0 triggering galloping with duplicates.
            (
                vec![10, 10, 50, 120, 300],
                (0..200).map(|i| i * 2).collect(),
                0,
            ),
            (
                (0..200).map(|i| i * 2).collect(),
                vec![1, 1, 11, 51, 301],
                1,
            ),
            // Negative delta and u32::MAX overflow guard.
            (vec![5, 10, 15, 20, 25], vec![3, 8, 13, 18, 23], -2),
            (
                vec![u32::MAX - 2, u32::MAX - 1, u32::MAX],
                vec![u32::MAX - 1, u32::MAX],
                1,
            ),
            (
                vec![0, 1, 2, 3, 4, 5, 6, 7],
                vec![0, 1, 2, 3, 4, 5, 6, 7],
                0,
            ),
            (
                vec![0, 2, 4, 6, 8, 10, 12, 14],
                vec![1, 3, 5, 7, 9, 11, 13, 15],
                2,
            ),
        ];

        for (p0, p1, delta) in cases {
            assert_eq!(
                exact_pair_freq(&p0, &p1, delta),
                naive(&p0, &p1, delta),
                "delta={delta} p0={p0:?} p1={p1:?}"
            );
        }
    }

    #[test]
    fn sloppy_phrase_overlap_prefix_repeat_group_matches_opensearch() {
        // Exact cases from OpenSearch 3.10.1 `match_phrase_prefix` "şirket ş" on d1..d7:
        // slot 0 = ["şirket"], slot 1 = ["şirket", "şablon"] (same repeat group id 0).
        let cases = [
            ("d1_single", &[0][..], &[0][..], &[][..]),
            ("d2_gap2", &[0][..], &[0, 3][..], &[2, 3][..]),
            ("d3_adj", &[0][..], &[0, 1][..], &[0, 1, 2, 3][..]),
            ("d4_rev", &[1][..], &[0, 1][..], &[2, 3][..]),
            ("d5_gap3", &[0][..], &[0, 4][..], &[3][..]),
            ("d6_gap1", &[0][..], &[0, 2][..], &[1, 2, 3][..]),
            ("d7_dup", &[0, 1][..], &[0, 1][..], &[0, 1, 2, 3][..]),
        ];
        for (name, p0, p1, matching_slops) in cases {
            for slop in 0..=3 {
                let freq = sloppy_phrase_freq(&[0, 1], &[0, 0], &[p0.to_vec(), p1.to_vec()], slop);
                let expected = matching_slops.contains(&slop);
                assert_eq!(freq > 0.0, expected, "{name} slop={slop} freq={freq}");
            }
        }
    }
}
