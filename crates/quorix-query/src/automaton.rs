//! Bounded finite-automaton engine for `wildcard`, `regexp`, and `fuzzy` queries.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks) with zero external
//! regex/automaton dependencies.
//!
//! Features:
//! - Byte-level Thompson NFA with disjoint byte-interval subset construction.
//! - Hard `max_determinized_states` enforcement (default `10_000`) returning
//!   [`QuorixError::TooComplexToDeterminize`] immediately on pathological patterns.
//! - Leading-literal prefix extraction for fast `ScopedTermDict::prefix_iter` / `seek_ceil`
//!   skipping.
//! - Lucene `RegExp` syntax: alternation (`|`), concatenation, quantifiers (`?`, `*`, `+`,
//!   `{n}`, `{n,}`, `{n,m}`), character classes (`[a-z]`, `[^a-z]`), wildcard `.`, escapes `\`,
//!   numeric intervals (`<1-100>`), complement (`~`), intersection (`&`), and any-string (`@`).
//! - Parametric Levenshtein / Damerau-Levenshtein (transpositions) matching with `AUTO:low,high`
//!   fuzziness resolution and `prefix_length` / `max_expansions` bounds.
//! - OpenSearch 3.10.1 multi-term `rewrite` modes.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use quorix_common::{
    BreakerKind, CancellationToken, CircuitBreakerRegistry, MemoryReservation, QuorixError,
    QuorixResult,
};
use quorix_index::{ScopedTermDict, TermMeta, extract_wildcard_trigrams};

/// Default clause cap matching OpenSearch 3.10.1 `indices.query.bool.max_clause_count`.
pub(crate) const DEFAULT_MAX_CLAUSES: usize = 1_024;

/// Returns the OpenSearch 3.10.1 `too_many_clauses` error (`400`) for boolean multi-term rewrites.
pub(crate) fn too_many_clauses_error(max_clauses: usize) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "too_many_clauses".to_owned(),
        reason: format!("maxClauseCount is set to {max_clauses}"),
        caused_by: None,
    }
}

/// Incrementally reserves bytes against [`BreakerKind::Request`] and releases them on drop.
pub(crate) struct RequestBytesGuard<'a> {
    breakers: Option<&'a CircuitBreakerRegistry>,
    reservation: Option<MemoryReservation>,
}

impl<'a> RequestBytesGuard<'a> {
    pub(crate) const fn new(breakers: Option<&'a CircuitBreakerRegistry>) -> Self {
        Self {
            breakers,
            reservation: None,
        }
    }

    pub(crate) fn grow(&mut self, bytes: u64) -> QuorixResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        if let Some(res) = self.reservation.as_mut() {
            res.grow(bytes)?;
        } else if let Some(reg) = self.breakers {
            self.reservation = Some(reg.reserve(BreakerKind::Request, bytes)?);
        }
        Ok(())
    }

    pub(crate) fn shrink(&mut self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if let Some(res) = self.reservation.as_mut() {
            res.shrink(bytes);
        }
    }

    pub(crate) const fn breakers(&self) -> Option<&'a CircuitBreakerRegistry> {
        self.breakers
    }

    pub(crate) fn into_reservation(self) -> Option<MemoryReservation> {
        self.reservation
    }
}

struct HeapEntry<T> {
    boost: f32,
    term: Vec<u8>,
    bytes: u64,
    value: T,
}

impl<T> HeapEntry<T> {
    /// Returns `true` when `(boost, term)` outranks `self` (higher boost, or earlier term).
    fn is_beaten_by(&self, boost: f32, term: &[u8]) -> bool {
        match boost.total_cmp(&self.boost) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => term < self.term.as_slice(),
        }
    }
}

impl<T> PartialEq for HeapEntry<T> {
    fn eq(&self, other: &Self) -> bool {
        self.boost.total_cmp(&other.boost) == Ordering::Equal && self.term == other.term
    }
}

impl<T> Eq for HeapEntry<T> {}

impl<T> Ord for HeapEntry<T> {
    // Max-heap holds the WORST retained entry on top so eviction drops lowest boost / largest term.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .boost
            .total_cmp(&self.boost)
            .then_with(|| self.term.cmp(&other.term))
    }
}

impl<T> PartialOrd for HeapEntry<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Bounded top-`N` heap keeping the best terms by `(boost DESC, term ASC)` while accounting
/// retained memory against [`BreakerKind::Request`] on every insertion/eviction.
pub(crate) struct TopTermsHeap<'a, T> {
    limit: usize,
    heap: BinaryHeap<HeapEntry<T>>,
    guard: RequestBytesGuard<'a>,
}

impl<'a, T> TopTermsHeap<'a, T> {
    pub(crate) fn new(limit: usize, breakers: Option<&'a CircuitBreakerRegistry>) -> Self {
        Self {
            limit,
            heap: BinaryHeap::with_capacity(limit.min(1_024)),
            guard: RequestBytesGuard::new(breakers),
        }
    }

    pub(crate) fn push(
        &mut self,
        boost: f32,
        term: &[u8],
        build: impl FnOnce() -> QuorixResult<T>,
    ) -> QuorixResult<()> {
        if self.limit == 0 {
            return Ok(());
        }
        if self.heap.len() >= self.limit
            && self
                .heap
                .peek()
                .is_some_and(|worst| !worst.is_beaten_by(boost, term))
        {
            return Ok(());
        }
        let item_bytes = (std::mem::size_of::<HeapEntry<T>>().saturating_add(term.len())) as u64;
        if self.heap.len() < self.limit {
            self.guard.grow(item_bytes)?;
            let value = build()?;
            self.heap.push(HeapEntry {
                boost,
                term: term.to_vec(),
                bytes: item_bytes,
                value,
            });
            return Ok(());
        }
        // Reserve any extra bytes BEFORE allocating the replacement term or building `value`.
        let evicted_bytes = self.heap.peek().expect("non-empty heap").bytes;
        if item_bytes > evicted_bytes {
            self.guard.grow(item_bytes - evicted_bytes)?;
        }
        let value = match build() {
            Ok(v) => v,
            Err(err) => {
                if item_bytes > evicted_bytes {
                    self.guard.shrink(item_bytes - evicted_bytes);
                }
                return Err(err);
            }
        };
        let _evicted = self.heap.pop().expect("non-empty heap");
        if evicted_bytes > item_bytes {
            self.guard.shrink(evicted_bytes - item_bytes);
        }
        self.heap.push(HeapEntry {
            boost,
            term: term.to_vec(),
            bytes: item_bytes,
            value,
        });
        Ok(())
    }

    pub(crate) fn into_sorted_entries(self) -> (Vec<(Vec<u8>, T)>, Option<MemoryReservation>) {
        let mut entries: Vec<HeapEntry<T>> = self.heap.into_vec();
        entries.sort_by(|a, b| {
            b.boost
                .total_cmp(&a.boost)
                .then_with(|| a.term.cmp(&b.term))
        });
        (
            entries.into_iter().map(|e| (e.term, e.value)).collect(),
            self.guard.into_reservation(),
        )
    }

    pub(crate) fn into_sorted_vec(self) -> (Vec<T>, Option<MemoryReservation>) {
        let (entries, res) = self.into_sorted_entries();
        (entries.into_iter().map(|(_, v)| v).collect(), res)
    }
}

/// How many dictionary entries are visited between cooperative cancel/deadline checks so long
/// walks abort promptly without calling `Instant::now` on every term.
pub(crate) const DICT_CANCEL_CHECK_INTERVAL: usize = 4_096;

#[cfg(test)]
thread_local! {
    static TEST_DICT_WALKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_DICT_TERMS_VISITED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_DICT_CANCEL_AT: std::cell::RefCell<Option<(usize, CancellationToken)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn reset_test_dict_walks() {
    TEST_DICT_WALKS.with(|c| c.set(0));
    TEST_DICT_TERMS_VISITED.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn test_dict_walks() -> u64 {
    TEST_DICT_WALKS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn test_dict_terms_visited() -> usize {
    TEST_DICT_TERMS_VISITED.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn set_test_dict_cancel_at(at: Option<(usize, CancellationToken)>) {
    TEST_DICT_CANCEL_AT.with(|slot| *slot.borrow_mut() = at);
}

#[cfg(test)]
#[inline]
pub(crate) fn note_test_dict_walk() {
    TEST_DICT_WALKS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
#[inline]
pub(crate) fn note_test_dict_term(visited: usize) {
    TEST_DICT_TERMS_VISITED.with(|c| c.set(c.get() + 1));
    TEST_DICT_CANCEL_AT.with(|slot| {
        if let Some((target, tok)) = slot.borrow().as_ref()
            && visited == *target
        {
            tok.cancel();
        }
    });
}

/// Default `max_determinized_states` matching Lucene / OpenSearch 3.10.1 (`10_000`).
pub const DEFAULT_MAX_DETERMINIZED_STATES: usize = 10_000;

/// Hard upper bound on determinized DFA states regardless of the request setting.
pub const HARD_MAX_DETERMINIZED_STATES: usize = 50_000;

/// Hard upper bound on NFA states before determinization.
const HARD_MAX_NFA_STATES: usize = 20_000;

/// Hard upper bound on NFA epsilon and byte-range transitions before determinization.
const HARD_MAX_NFA_EDGES: usize = 100_000;

/// Hard upper bound on total byte-range transitions across a DFA being constructed.
const HARD_MAX_DFA_TRANS: usize = 250_000;

/// Hard upper bound on total NFA state-set entries stored during subset construction.
const HARD_MAX_SET_ENTRIES: usize = 4_000_000;

/// Hard upper bound on determinization/compilation work steps for one pattern.
const HARD_MAX_WORK_STEPS: usize = 1_000_000;

/// Maximum nesting depth for groups and complements in Lucene `RegExp` patterns.
const MAX_REGEXP_DEPTH: usize = 500;

#[inline]
fn effective_max_states(requested: usize) -> usize {
    requested.min(HARD_MAX_DETERMINIZED_STATES)
}

/// Default `max_expansions` for `fuzzy` queries matching OpenSearch 3.10.1 (`50`).
pub const DEFAULT_FUZZY_MAX_EXPANSIONS: usize = 50;

/// Default `AUTO` fuzziness low threshold (`AUTO:3,6`).
pub const DEFAULT_FUZZY_AUTO_LOW: usize = 3;

/// Default `AUTO` fuzziness high threshold (`AUTO:3,6`).
pub const DEFAULT_FUZZY_AUTO_HIGH: usize = 6;

/// OpenSearch 3.10.1 multi-term query `rewrite` mode for `wildcard`, `regexp`, and `fuzzy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RewriteMode {
    /// Constant score equal to `boost` for every matching document (default).
    #[default]
    ConstantScore,
    /// Boolean disjunction scored with constant score equal to `boost`.
    ConstantScoreBoolean,
    /// Boolean disjunction summing BM25 scores of every matching term.
    ScoringBoolean,
    /// Top `N` matching terms by document frequency, summing BM25 scores.
    TopTerms(usize),
    /// Top `N` matching terms scored using `boost * term_boost`.
    TopTermsBoost(usize),
    /// Top `N` matching terms scored with blended document frequencies (`max(df)`).
    TopTermsBlendedFreqs(usize),
}

impl RewriteMode {
    /// Parses an OpenSearch `rewrite` parameter string.
    #[must_use]
    pub fn parse(spec: &str) -> Option<Self> {
        match spec {
            "constant_score" | "constant_score_blended" => Some(Self::ConstantScore),
            "constant_score_boolean" => Some(Self::ConstantScoreBoolean),
            "scoring_boolean" => Some(Self::ScoringBoolean),
            _ => {
                // The size starts at the first digit and the name is what precedes it.
                let digit = spec.find(|c: char| c.is_ascii_digit())?;
                let (name, size) = spec.split_at(digit);
                let size = size.parse::<usize>().ok().filter(|&n| n > 0)?;
                match name {
                    "top_terms_" => Some(Self::TopTerms(size)),
                    "top_terms_boost_" => Some(Self::TopTermsBoost(size)),
                    "top_terms_blended_freqs_" => Some(Self::TopTermsBlendedFreqs(size)),
                    _ => None,
                }
            }
        }
    }
}

/// Bitmask of enabled Lucene `RegExp` syntax extensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegexpFlags(u32);

impl RegexpFlags {
    /// No extended operators enabled.
    pub const NONE: Self = Self(0);
    /// Enables `~` complement operator.
    pub const COMPLEMENT: Self = Self(1 << 0);
    /// Enables `&` intersection operator.
    pub const INTERSECTION: Self = Self(1 << 1);
    /// Enables `<min-max>` numeric interval operator.
    pub const INTERVAL: Self = Self(1 << 2);
    /// Enables `@` any-string operator.
    pub const ANYSTRING: Self = Self(1 << 3);
    /// Enables all Lucene `RegExp` operators (OpenSearch default).
    pub const ALL: Self =
        Self(Self::COMPLEMENT.0 | Self::INTERSECTION.0 | Self::INTERVAL.0 | Self::ANYSTRING.0);

    /// Returns `true` if `flag` is enabled.
    #[inline]
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns the raw bitmask value.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Parses a pipe-separated OpenSearch `flags` string (e.g. `"ALL"`, `"INTERSECTION|INTERVAL"`).
    #[must_use]
    pub fn parse(spec: &str) -> Option<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Some(Self::NONE);
        }
        let mut bits = 0_u32;
        for part in trimmed.split('|') {
            match part.trim().to_ascii_uppercase().as_str() {
                "NONE" => {}
                "ALL" => bits |= Self::ALL.0,
                "COMPLEMENT" => bits |= Self::COMPLEMENT.0,
                "INTERSECTION" => bits |= Self::INTERSECTION.0,
                "INTERVAL" => bits |= Self::INTERVAL.0,
                "ANYSTRING" => bits |= Self::ANYSTRING.0,
                _ => return None,
            }
        }
        Some(Self(bits))
    }
}

impl Default for RegexpFlags {
    fn default() -> Self {
        Self::ALL
    }
}

/// Fuzziness setting for `fuzzy` queries matching OpenSearch 3.10.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fuzziness {
    /// Automatic edit distance based on term length in Unicode scalar values.
    ///
    /// - `len < low` => `0`
    /// - `low <= len < high` => `1`
    /// - `len >= high` => `2`
    Auto {
        /// Lower length threshold (default `3`).
        low: usize,
        /// Upper length threshold (default `6`).
        high: usize,
    },
    /// Fixed maximum edit distance (`0`, `1`, or `2`).
    EditDistance(usize),
}

impl Default for Fuzziness {
    fn default() -> Self {
        Self::Auto {
            low: DEFAULT_FUZZY_AUTO_LOW,
            high: DEFAULT_FUZZY_AUTO_HIGH,
        }
    }
}

impl Fuzziness {
    /// Parses a string fuzziness value (`"AUTO"`, `"AUTO:low,high"`, `"0"`, `"1"`, `"2"`).
    #[must_use]
    pub fn parse(spec: &str) -> Option<Self> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("AUTO") {
            return Some(Self::default());
        }
        if let Some(rest) = trimmed
            .strip_prefix("AUTO:")
            .or_else(|| trimmed.strip_prefix("auto:"))
        {
            let (low_s, high_s) = rest.split_once(',')?;
            let low = low_s.trim().parse::<usize>().ok()?;
            let high = high_s.trim().parse::<usize>().ok()?;
            if low > high {
                return None;
            }
            return Some(Self::Auto { low, high });
        }
        if let Ok(d) = trimmed.parse::<usize>() {
            return Some(Self::EditDistance(d.min(2)));
        }
        // Like OpenSearch, a fractional value is cut to a whole distance and larger ones
        // are capped at 2.
        let f = trimmed.parse::<f32>().ok()?;
        (f >= 0.0 && f.is_finite()).then(|| Self::EditDistance((f as usize).min(2)))
    }

    /// Resolves the maximum allowed edit distance for a query term of length `char_len`.
    #[must_use]
    pub const fn resolve_max_edits(self, char_len: usize) -> usize {
        match self {
            Self::EditDistance(d) => {
                if d > 2 {
                    2
                } else {
                    d
                }
            }
            Self::Auto { low, high } => {
                if char_len < low {
                    0
                } else if char_len < high {
                    1
                } else {
                    2
                }
            }
        }
    }
}

/// Byte-range transition `[lo, hi] -> target` (inclusive).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ByteRangeTrans {
    /// Inclusive lower byte bound.
    pub lo: u8,
    /// Inclusive upper byte bound.
    pub hi: u8,
    /// Destination state index.
    pub target: u32,
}

/// Single state inside a compiled deterministic finite automaton ([`Dfa`]).
#[derive(Debug, Clone, Default)]
pub struct DfaState {
    /// Whether this state accepts the input string.
    pub accept: bool,
    /// Non-overlapping, ascending-sorted byte-range transitions.
    pub trans: Vec<ByteRangeTrans>,
}

impl DfaState {
    #[inline]
    fn step(&self, byte: u8) -> Option<u32> {
        let idx = self
            .trans
            .binary_search_by(|t| {
                if byte < t.lo {
                    std::cmp::Ordering::Greater
                } else if byte > t.hi {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .ok()?;
        Some(self.trans[idx].target)
    }

    /// Smallest outgoing byte `>= min_byte`, or `None` if no transition covers `[min_byte, 255]`.
    #[inline]
    fn next_byte_ge(&self, min_byte: u8) -> Option<(u8, u32)> {
        for t in &self.trans {
            if t.hi >= min_byte {
                return Some((t.lo.max(min_byte), t.target));
            }
        }
        None
    }
}

/// Compiled bounded deterministic finite automaton over UTF-8 byte sequences.
#[derive(Debug, Clone)]
pub struct Dfa {
    /// Automaton states; `start` indexes into this slice.
    pub states: Vec<DfaState>,
    /// Start state index.
    pub start: u32,
}

impl Dfa {
    /// Constructs a DFA accepting no strings (empty language).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            states: vec![DfaState::default()],
            start: 0,
        }
    }

    /// Constructs a DFA accepting only the empty string `""`.
    #[must_use]
    pub fn empty_string() -> Self {
        Self {
            states: vec![DfaState {
                accept: true,
                trans: Vec::new(),
            }],
            start: 0,
        }
    }

    /// Constructs a DFA accepting all byte strings (`.*`).
    #[must_use]
    pub fn any_string() -> Self {
        Self {
            states: vec![DfaState {
                accept: true,
                trans: vec![ByteRangeTrans {
                    lo: 0x00,
                    hi: 0xFF,
                    target: 0,
                }],
            }],
            start: 0,
        }
    }

    /// Returns `true` if `input` is accepted by this DFA (anchored full-term match).
    #[must_use]
    pub fn matches(&self, input: &[u8]) -> bool {
        let mut state = self.start;
        for &b in input {
            let Some(next) = self.states[state as usize].step(b) else {
                return false;
            };
            state = next;
        }
        self.states[state as usize].accept
    }

    /// Extracts the longest guaranteed literal byte prefix shared by every accepted string.
    ///
    /// Used to drive `ScopedTermDict::prefix_iter` / `seek_ceil` prefix skipping.
    #[must_use]
    pub fn leading_literal_prefix(&self) -> Vec<u8> {
        let mut prefix = Vec::new();
        let mut visited = vec![false; self.states.len()];
        let mut state = self.start as usize;
        loop {
            if visited[state] {
                break;
            }
            visited[state] = true;
            let st = &self.states[state];
            if st.accept || st.trans.len() != 1 {
                break;
            }
            let t = st.trans[0];
            if t.lo != t.hi {
                break;
            }
            prefix.push(t.lo);
            state = t.target as usize;
        }
        prefix
    }

    /// Returns the number of states in this DFA.
    #[inline]
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Returns the next matching byte-string lexicographically `>= probe`, or `None` if no
    /// accepted string is `>= probe`.
    ///
    /// This mirrors Lucene `CompiledAutomaton.getTermsEnum` / `nextSeekTerm` skipping so large
    /// gaps in a [`ScopedTermDict`] are jumped over with `seek_ceil`.
    #[must_use]
    pub fn next_accepted_ge(&self, probe: &[u8]) -> Option<Vec<u8>> {
        // Track state stack along `probe` up to the first mismatch or end.
        let mut path: Vec<u32> = Vec::with_capacity(probe.len() + 1);
        let mut cur = self.start;
        path.push(cur);
        for &b in probe {
            if let Some(next) = self.states[cur as usize].step(b) {
                cur = next;
                path.push(cur);
            } else {
                break;
            }
        }

        // Exact match on probe.
        if path.len() == probe.len() + 1 && self.states[cur as usize].accept {
            return Some(probe.to_vec());
        }

        // Try extending directly from the end of `probe` with the smallest accepting suffix.
        if path.len() == probe.len() + 1
            && let Some(suffix) = self.min_suffix_from(cur)
        {
            let mut out = Vec::with_capacity(probe.len() + suffix.len());
            out.extend_from_slice(probe);
            out.extend_from_slice(&suffix);
            return Some(out);
        }

        // Backtrack along `path`, bumping the transition byte strictly above `probe[depth]`.
        let max_depth = (path.len() - 1).min(probe.len());
        let mut depth = max_depth;
        loop {
            let st_id = path[depth];
            let min_byte = if depth < probe.len() {
                match probe[depth].checked_add(1) {
                    Some(b) => b,
                    None => {
                        if depth == 0 {
                            return None;
                        }
                        depth -= 1;
                        continue;
                    }
                }
            } else {
                0
            };

            let st = &self.states[st_id as usize];
            if let Some((b, target)) = st.next_byte_ge(min_byte) {
                if let Some(suffix) = self.min_suffix_from(target) {
                    let mut out = Vec::with_capacity(depth + 1 + suffix.len());
                    out.extend_from_slice(&probe[..depth]);
                    out.push(b);
                    out.extend_from_slice(&suffix);
                    return Some(out);
                }
                // Try higher byte values from the same state if this target is a dead end.
                let mut try_byte = b.checked_add(1);
                while let Some(nb) = try_byte {
                    let Some((found_b, ntarget)) = st.next_byte_ge(nb) else {
                        break;
                    };
                    if let Some(suffix) = self.min_suffix_from(ntarget) {
                        let mut out = Vec::with_capacity(depth + 1 + suffix.len());
                        out.extend_from_slice(&probe[..depth]);
                        out.push(found_b);
                        out.extend_from_slice(&suffix);
                        return Some(out);
                    }
                    try_byte = found_b.checked_add(1);
                }
            }

            if depth == 0 {
                return None;
            }
            depth -= 1;
        }
    }

    /// Computes the lexicographically smallest byte suffix from `start` to an accept state.
    fn min_suffix_from(&self, start: u32) -> Option<Vec<u8>> {
        if self.states[start as usize].accept {
            return Some(Vec::new());
        }
        // BFS checking lowest bytes first guarantees reaching an accepting state if any exists;
        // DFS with visited tracking finds a valid suffix quickly (non-empty minimum).
        let n = self.states.len();
        let mut parent: Vec<Option<(u32, u8)>> = vec![None; n];
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        visited[start as usize] = true;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            for t in &self.states[u as usize].trans {
                let v = t.target;
                if visited[v as usize] {
                    continue;
                }
                visited[v as usize] = true;
                parent[v as usize] = Some((u, t.lo));
                if self.states[v as usize].accept {
                    let mut suffix = Vec::new();
                    let mut cur = v;
                    while let Some((p, byte)) = parent[cur as usize] {
                        suffix.push(byte);
                        cur = p;
                    }
                    suffix.reverse();
                    return Some(suffix);
                }
                queue.push_back(v);
            }
        }
        None
    }

    /// Intersects this DFA with a [`ScopedTermDict`] using leading-literal prefix iteration and
    /// `seek_ceil` skipping.
    pub fn intersect_term_dict(
        &self,
        dict: &ScopedTermDict<'_>,
        max_expansions: Option<usize>,
    ) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
        self.intersect_term_dict_with_cancel(dict, max_expansions, None)
    }

    /// Like [`Self::intersect_term_dict`], checking `cancel` every
    /// [`DICT_CANCEL_CHECK_INTERVAL`] visited terms.
    pub fn intersect_term_dict_with_cancel(
        &self,
        dict: &ScopedTermDict<'_>,
        max_expansions: Option<usize>,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<Vec<(Vec<u8>, TermMeta)>> {
        let mut out = Vec::new();
        self.intersect_term_dict_stream_with_cancel(dict, max_expansions, cancel, |term, meta| {
            out.push((term.to_vec(), meta));
            Ok(true)
        })?;
        Ok(out)
    }

    /// Streams matching `(term, meta)` pairs from `dict` without retaining a term list in memory,
    /// checking `cancel` every [`DICT_CANCEL_CHECK_INTERVAL`] scanned terms.
    ///
    /// Returns early when `on_match` returns `Ok(false)` or `max_expansions` matches are emitted.
    pub fn intersect_term_dict_stream_with_cancel(
        &self,
        dict: &ScopedTermDict<'_>,
        max_expansions: Option<usize>,
        cancel: Option<&CancellationToken>,
        mut on_match: impl FnMut(&[u8], TermMeta) -> QuorixResult<bool>,
    ) -> QuorixResult<()> {
        if max_expansions == Some(0) {
            return Ok(());
        }
        if let Some(tok) = cancel {
            tok.check()?;
        }
        #[cfg(test)]
        note_test_dict_walk();
        let prefix = self.leading_literal_prefix();

        // Check if this DFA accepts only a single exact literal string (`^foo$`).
        if self.is_single_literal(&prefix) {
            if let Some(meta) = dict.seek_exact(&prefix)? {
                let _ = on_match(&prefix, meta)?;
            }
            return Ok(());
        }

        // Fast path: prefix_iter scans only the contiguous range sharing `prefix`.
        // For sparse DFAs with bounded alphabet branches, alternate `seek_ceil`.
        let mut iter = if prefix.is_empty() {
            dict.iter_all()
        } else {
            dict.prefix_iter(&prefix)
        };
        let mut visited = 0_usize;
        let mut emitted = 0_usize;
        while let Some((term, meta)) = iter.next_ref()? {
            visited += 1;
            #[cfg(test)]
            note_test_dict_term(visited);
            if let Some(tok) = cancel
                && visited.is_multiple_of(DICT_CANCEL_CHECK_INTERVAL)
            {
                tok.check()?;
            }
            if self.matches(term) {
                emitted += 1;
                if !on_match(term, meta)? {
                    break;
                }
                if let Some(limit) = max_expansions
                    && emitted >= limit
                {
                    break;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn is_single_literal(&self, prefix: &[u8]) -> bool {
        let mut cur = self.start;
        for &b in prefix {
            let st = &self.states[cur as usize];
            if st.accept || st.trans.len() != 1 || st.trans[0].lo != b || st.trans[0].hi != b {
                return false;
            }
            cur = st.trans[0].target;
        }
        let end = &self.states[cur as usize];
        end.accept && end.trans.is_empty()
    }

    /// Returns a completed DFA with a dead sink state for missing byte transitions, and flips
    /// accept flags (language complement).
    fn complement(mut self, max_states: usize) -> QuorixResult<Self> {
        let max_states = effective_max_states(max_states);
        let mut total_trans: usize = self.states.iter().map(|s| s.trans.len()).sum();
        let mut dead_state: Option<u32> = None;
        let orig_len = self.states.len();
        for i in 0..orig_len {
            let mut cursor = 0_u16;
            let mut gaps: Vec<(u8, u8)> = Vec::new();
            for t in &self.states[i].trans {
                if u16::from(t.lo) > cursor {
                    gaps.push((cursor as u8, t.lo - 1));
                }
                cursor = u16::from(t.hi) + 1;
            }
            if cursor <= 255 {
                gaps.push((cursor as u8, 255));
            }
            if !gaps.is_empty() {
                let dead = ensure_dead_state(&mut self.states, &mut dead_state, max_states)?;
                total_trans = total_trans.saturating_add(gaps.len());
                if total_trans > HARD_MAX_DFA_TRANS {
                    return Err(too_complex(format!(
                        "Complementing automaton would exceed transition limit ({HARD_MAX_DFA_TRANS})"
                    )));
                }
                for (lo, hi) in gaps {
                    self.states[i].trans.push(ByteRangeTrans {
                        lo,
                        hi,
                        target: dead,
                    });
                }
                self.states[i].trans.sort_unstable();
            }
        }
        for st in &mut self.states {
            st.accept = !st.accept;
        }
        Ok(self)
    }

    /// Computes the language intersection of `self` and `other`, enforcing `max_states`.
    fn intersect(&self, other: &Self, max_states: usize, work: &mut usize) -> QuorixResult<Self> {
        let max_states = effective_max_states(max_states);
        let mut state_map: HashMap<(u32, u32), u32> = HashMap::new();
        let mut queue: VecDeque<(u32, u32, u32)> = VecDeque::new();
        let mut states: Vec<DfaState> = Vec::new();

        state_map.insert((self.start, other.start), 0);
        states.push(DfaState {
            accept: self.states[self.start as usize].accept
                && other.states[other.start as usize].accept,
            trans: Vec::new(),
        });
        queue.push_back((self.start, other.start, 0));

        let step_budget = max_states
            .saturating_mul(32)
            .clamp(1024, HARD_MAX_WORK_STEPS);
        let mut steps = 0_usize;
        let mut total_trans = 0_usize;

        while let Some((a_id, b_id, out_id)) = queue.pop_front() {
            let a_trans = &self.states[a_id as usize].trans;
            let b_trans = &other.states[b_id as usize].trans;
            let mut ia = 0_usize;
            let mut ib = 0_usize;
            let mut out_trans = Vec::new();

            while ia < a_trans.len() && ib < b_trans.len() {
                steps = steps.saturating_add(1);
                *work = work.saturating_add(1);
                if steps > step_budget || *work > HARD_MAX_WORK_STEPS {
                    return Err(too_complex(format!(
                        "Determinizing intersection automaton would require more than {step_budget} effort"
                    )));
                }
                let ta = a_trans[ia];
                let tb = b_trans[ib];
                let lo = ta.lo.max(tb.lo);
                let hi = ta.hi.min(tb.hi);
                if lo <= hi {
                    let pair = (ta.target, tb.target);
                    let target_id = if let Some(&existing) = state_map.get(&pair) {
                        existing
                    } else {
                        if states.len() >= max_states {
                            return Err(too_complex(format!(
                                "Determinizing intersection automaton would exceed max_determinized_states ({max_states})"
                            )));
                        }
                        let new_id = states.len() as u32;
                        state_map.insert(pair, new_id);
                        states.push(DfaState {
                            accept: self.states[pair.0 as usize].accept
                                && other.states[pair.1 as usize].accept,
                            trans: Vec::new(),
                        });
                        queue.push_back((pair.0, pair.1, new_id));
                        new_id
                    };
                    out_trans.push(ByteRangeTrans {
                        lo,
                        hi,
                        target: target_id,
                    });
                }
                if ta.hi < tb.hi {
                    ia += 1;
                } else {
                    ib += 1;
                }
            }
            let coalesced = coalesce_transitions(out_trans);
            total_trans = total_trans.saturating_add(coalesced.len());
            if total_trans > HARD_MAX_DFA_TRANS {
                return Err(too_complex(format!(
                    "Determinizing intersection automaton would exceed transition limit ({HARD_MAX_DFA_TRANS})"
                )));
            }
            states[out_id as usize].trans = coalesced;
        }

        Ok(Self { states, start: 0 })
    }
}

fn ensure_dead_state(
    states: &mut Vec<DfaState>,
    dead_state: &mut Option<u32>,
    max_states: usize,
) -> QuorixResult<u32> {
    if let Some(id) = *dead_state {
        return Ok(id);
    }
    if states.len() >= max_states {
        return Err(too_complex(format!(
            "Complementing automaton would exceed max_determinized_states ({max_states})"
        )));
    }
    let id = states.len() as u32;
    states.push(DfaState {
        accept: false,
        trans: vec![ByteRangeTrans {
            lo: 0x00,
            hi: 0xFF,
            target: id,
        }],
    });
    *dead_state = Some(id);
    Ok(id)
}

#[inline]
fn too_complex(reason: impl Into<String>) -> QuorixError {
    QuorixError::TooComplexToDeterminize {
        reason: reason.into(),
    }
}

fn coalesce_transitions(mut trans: Vec<ByteRangeTrans>) -> Vec<ByteRangeTrans> {
    if trans.len() <= 1 {
        return trans;
    }
    trans.sort_unstable();
    let mut merged: Vec<ByteRangeTrans> = Vec::with_capacity(trans.len());
    for t in trans {
        if let Some(last) = merged.last_mut()
            && last.target == t.target
            && u16::from(last.hi) + 1 >= u16::from(t.lo)
        {
            last.hi = last.hi.max(t.hi);
            continue;
        }
        merged.push(t);
    }
    merged
}

// ============================================================================
// Thompson NFA & Subset-Construction Determinization
// ============================================================================

#[derive(Debug, Clone, Default)]
struct NfaState {
    eps: Vec<u32>,
    trans: Vec<ByteRangeTrans>,
}

#[derive(Debug, Clone)]
struct Nfa {
    states: Vec<NfaState>,
    max_states: usize,
    edge_count: usize,
}

#[derive(Debug, Clone, Copy)]
struct Frag {
    start: u32,
    accept: u32,
}

impl Nfa {
    fn new(max_states: usize) -> Self {
        Self {
            states: Vec::new(),
            max_states: effective_max_states(max_states),
            edge_count: 0,
        }
    }

    fn state_limit(&self) -> usize {
        self.max_states
            .saturating_mul(4)
            .clamp(4096, HARD_MAX_NFA_STATES)
    }

    fn edge_limit(&self) -> usize {
        self.max_states
            .saturating_mul(10)
            .clamp(16_384, HARD_MAX_NFA_EDGES)
    }

    fn push_state(&mut self) -> QuorixResult<u32> {
        // Hard-cap NFA states independently of the requested `max_determinized_states` so
        // nested quantifiers fail before consuming unbounded memory.
        let nfa_limit = self.state_limit();
        if self.states.len() >= nfa_limit {
            return Err(too_complex(format!(
                "Determinizing automaton would require more than {nfa_limit} NFA states (max_determinized_states: {})",
                self.max_states
            )));
        }
        let id = self.states.len() as u32;
        self.states.push(NfaState::default());
        Ok(id)
    }

    fn count_edge(&mut self) -> QuorixResult<()> {
        let edge_limit = self.edge_limit();
        if self.edge_count >= edge_limit {
            return Err(too_complex(format!(
                "Determinizing automaton would require more than {edge_limit} NFA transitions (max_determinized_states: {})",
                self.max_states
            )));
        }
        self.edge_count += 1;
        Ok(())
    }

    fn add_eps(&mut self, from: u32, to: u32) -> QuorixResult<()> {
        self.count_edge()?;
        self.states[from as usize].eps.push(to);
        Ok(())
    }

    fn add_range(&mut self, from: u32, lo: u8, hi: u8, to: u32) -> QuorixResult<()> {
        self.count_edge()?;
        self.states[from as usize]
            .trans
            .push(ByteRangeTrans { lo, hi, target: to });
        Ok(())
    }

    fn empty_string(&mut self) -> QuorixResult<Frag> {
        let s = self.push_state()?;
        Ok(Frag {
            start: s,
            accept: s,
        })
    }

    fn bytes_literal(&mut self, bytes: &[u8]) -> QuorixResult<Frag> {
        if bytes.is_empty() {
            return self.empty_string();
        }
        let start = self.push_state()?;
        let mut cur = start;
        for &b in bytes {
            let next = self.push_state()?;
            self.add_range(cur, b, b, next)?;
            cur = next;
        }
        Ok(Frag { start, accept: cur })
    }

    fn concat(&mut self, a: Frag, b: Frag) -> QuorixResult<Frag> {
        self.add_eps(a.accept, b.start)?;
        Ok(Frag {
            start: a.start,
            accept: b.accept,
        })
    }

    fn union(&mut self, a: Frag, b: Frag) -> QuorixResult<Frag> {
        let start = self.push_state()?;
        let accept = self.push_state()?;
        self.add_eps(start, a.start)?;
        self.add_eps(start, b.start)?;
        self.add_eps(a.accept, accept)?;
        self.add_eps(b.accept, accept)?;
        Ok(Frag { start, accept })
    }

    fn optional(&mut self, a: Frag) -> QuorixResult<Frag> {
        let start = self.push_state()?;
        let accept = self.push_state()?;
        self.add_eps(start, a.start)?;
        self.add_eps(start, accept)?;
        self.add_eps(a.accept, accept)?;
        Ok(Frag { start, accept })
    }

    fn star(&mut self, a: Frag) -> QuorixResult<Frag> {
        let start = self.push_state()?;
        let accept = self.push_state()?;
        self.add_eps(start, a.start)?;
        self.add_eps(start, accept)?;
        self.add_eps(a.accept, a.start)?;
        self.add_eps(a.accept, accept)?;
        Ok(Frag { start, accept })
    }

    fn plus(&mut self, a: Frag) -> QuorixResult<Frag> {
        let start = self.push_state()?;
        let accept = self.push_state()?;
        self.add_eps(start, a.start)?;
        self.add_eps(a.accept, a.start)?;
        self.add_eps(a.accept, accept)?;
        Ok(Frag { start, accept })
    }

    fn any_byte_star(&mut self) -> QuorixResult<Frag> {
        let s = self.push_state()?;
        self.add_range(s, 0x00, 0xFF, s)?;
        Ok(Frag {
            start: s,
            accept: s,
        })
    }

    /// Clones a sub-fragment reachable from `frag.start` to `frag.accept` for `{n,m}` expansion.
    fn clone_frag(&mut self, frag: Frag) -> QuorixResult<Frag> {
        let mut map: HashMap<u32, u32> = HashMap::new();
        let mut queue = VecDeque::new();
        let new_start = self.push_state()?;
        map.insert(frag.start, new_start);
        queue.push_back(frag.start);

        while let Some(old) = queue.pop_front() {
            let eps = self.states[old as usize].eps.clone();
            let trans = self.states[old as usize].trans.clone();
            let mapped_from = map[&old];
            for to in eps {
                let mapped_to = if let Some(&id) = map.get(&to) {
                    id
                } else {
                    let id = self.push_state()?;
                    map.insert(to, id);
                    queue.push_back(to);
                    id
                };
                self.add_eps(mapped_from, mapped_to)?;
            }
            for t in trans {
                let mapped_to = if let Some(&id) = map.get(&t.target) {
                    id
                } else {
                    let id = self.push_state()?;
                    map.insert(t.target, id);
                    queue.push_back(t.target);
                    id
                };
                self.add_range(mapped_from, t.lo, t.hi, mapped_to)?;
            }
        }

        let new_accept = if let Some(&id) = map.get(&frag.accept) {
            id
        } else {
            self.push_state()?
        };
        Ok(Frag {
            start: new_start,
            accept: new_accept,
        })
    }

    fn char_variants_ascii(&mut self, c: char, case_insensitive: bool) -> QuorixResult<Frag> {
        let mut buf = [0_u8; 4];
        if !case_insensitive || !c.is_ascii_alphabetic() {
            return self.bytes_literal(c.encode_utf8(&mut buf).as_bytes());
        }
        // OpenSearch `AutomatonQueries.toCaseInsensitiveChar` folds only ASCII letters.
        let orig = self.bytes_literal(&[c as u8])?;
        let alt = if c.is_ascii_lowercase() {
            c.to_ascii_uppercase()
        } else {
            c.to_ascii_lowercase()
        };
        let alt_frag = self.bytes_literal(&[alt as u8])?;
        self.union(orig, alt_frag)
    }

    fn char_variants(&mut self, c: char, case_insensitive: bool) -> QuorixResult<Frag> {
        let mut buf = [0_u8; 4];
        if !case_insensitive {
            return self.bytes_literal(c.encode_utf8(&mut buf).as_bytes());
        }
        let mut variants: Vec<char> = Vec::with_capacity(4);
        let mut push = |ch: char| {
            if !variants.contains(&ch) {
                variants.push(ch);
            }
        };
        push(c);
        // Match Lucene 10.6.0 `CaseExpansion.expand`: simple single-codepoint upper/lower
        // mappings plus its special casing table.
        let mut up = c.to_uppercase();
        if let Some(u) = up.next()
            && up.next().is_none()
        {
            push(u);
        }
        if c == '\u{0130}' {
            // Java `Character.toLowerCase(0x0130)` yields `'i'` (simple mapping).
            push('i');
        } else {
            let mut lo = c.to_lowercase();
            if let Some(l) = lo.next()
                && lo.next().is_none()
            {
                push(l);
            }
        }
        for &extra in lucene_case_expansion_extras(c) {
            push(extra);
        }
        let mut acc = self.bytes_literal(variants[0].encode_utf8(&mut buf).as_bytes())?;
        for &v in &variants[1..] {
            let f = self.bytes_literal(v.encode_utf8(&mut buf).as_bytes())?;
            acc = self.union(acc, f)?;
        }
        Ok(acc)
    }

    /// Matches any single valid UTF-8 scalar value (1 to 4 bytes).
    fn any_utf8_char(&mut self) -> QuorixResult<Frag> {
        let start = self.push_state()?;
        let accept = self.push_state()?;
        // 1-byte ASCII: 0x00..=0x7F
        self.add_range(start, 0x00, 0x7F, accept)?;
        // 2-byte: 0xC2..=0xDF, 0x80..=0xBF
        let s2 = self.push_state()?;
        self.add_range(start, 0xC2, 0xDF, s2)?;
        self.add_range(s2, 0x80, 0xBF, accept)?;
        // 3-byte: 0xE0..=0xEF, 0x80..=0xBF, 0x80..=0xBF
        let s3a = self.push_state()?;
        let s3b = self.push_state()?;
        self.add_range(start, 0xE0, 0xEF, s3a)?;
        self.add_range(s3a, 0x80, 0xBF, s3b)?;
        self.add_range(s3b, 0x80, 0xBF, accept)?;
        // 4-byte: 0xF0..=0xF4, 0x80..=0xBF, 0x80..=0xBF, 0x80..=0xBF
        let s4a = self.push_state()?;
        let s4b = self.push_state()?;
        let s4c = self.push_state()?;
        self.add_range(start, 0xF0, 0xF4, s4a)?;
        self.add_range(s4a, 0x80, 0xBF, s4b)?;
        self.add_range(s4b, 0x80, 0xBF, s4c)?;
        self.add_range(s4c, 0x80, 0xBF, accept)?;
        Ok(Frag { start, accept })
    }

    fn embed_dfa(&mut self, dfa: &Dfa) -> QuorixResult<Frag> {
        let accept = self.push_state()?;
        let mut map = Vec::with_capacity(dfa.states.len());
        for _ in 0..dfa.states.len() {
            map.push(self.push_state()?);
        }
        for (idx, st) in dfa.states.iter().enumerate() {
            let from = map[idx];
            if st.accept {
                self.add_eps(from, accept)?;
            }
            for t in &st.trans {
                self.add_range(from, t.lo, t.hi, map[t.target as usize])?;
            }
        }
        Ok(Frag {
            start: map[dfa.start as usize],
            accept,
        })
    }

    fn epsilon_closure_stamped(
        &self,
        seeds: &[u32],
        accept: u32,
        seen_stamp: &mut [u32],
        cur_stamp: &mut u32,
        stack: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) {
        *cur_stamp = cur_stamp.wrapping_add(1);
        if *cur_stamp == 0 {
            seen_stamp.fill(0);
            *cur_stamp = 1;
        }
        let stamp = *cur_stamp;
        stack.clear();
        out.clear();
        for &s in seeds {
            if seen_stamp[s as usize] != stamp {
                seen_stamp[s as usize] = stamp;
                stack.push(s);
            }
        }
        while let Some(u) = stack.pop() {
            let st = &self.states[u as usize];
            if u == accept || !st.trans.is_empty() {
                out.push(u);
            }
            for &v in &st.eps {
                if seen_stamp[v as usize] != stamp {
                    seen_stamp[v as usize] = stamp;
                    stack.push(v);
                }
            }
        }
        out.sort_unstable();
    }

    fn determinize(&self, frag: Frag, work: &mut usize) -> QuorixResult<Dfa> {
        let max_states = self.max_states;
        if max_states == 0 {
            return Err(too_complex("max_determinized_states must be > 0"));
        }

        let mut seen_stamp = vec![0_u32; self.states.len()];
        let mut cur_stamp = 0_u32;
        let mut eps_stack: Vec<u32> = Vec::with_capacity(64);
        let mut start_set: Vec<u32> = Vec::with_capacity(64);
        self.epsilon_closure_stamped(
            &[frag.start],
            frag.accept,
            &mut seen_stamp,
            &mut cur_stamp,
            &mut eps_stack,
            &mut start_set,
        );
        let start_accept = start_set.binary_search(&frag.accept).is_ok();
        let mut total_set_entries = start_set.len();
        if total_set_entries > HARD_MAX_SET_ENTRIES {
            return Err(too_complex(format!(
                "Determinizing automaton would exceed memory limit ({HARD_MAX_SET_ENTRIES} subset entries)"
            )));
        }

        let mut set_to_id: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut id_to_set: Vec<Vec<u32>> = Vec::new();
        let mut dfa_states: Vec<DfaState> = Vec::new();

        set_to_id.insert(start_set.clone(), 0);
        id_to_set.push(start_set);
        dfa_states.push(DfaState {
            accept: start_accept,
            trans: Vec::new(),
        });

        let mut head = 0_usize;
        let mut endpoints: Vec<u16> = Vec::new();
        let mut active_trans: Vec<ByteRangeTrans> = Vec::new();
        let mut next_seeds: Vec<u32> = Vec::new();
        let mut closure: Vec<u32> = Vec::new();
        let step_budget = max_states
            .saturating_mul(64)
            .clamp(4096, HARD_MAX_WORK_STEPS);
        let mut steps = 0_usize;
        let mut total_dfa_trans = 0_usize;

        while head < id_to_set.len() {
            steps = steps.saturating_add(1);
            *work = work.saturating_add(1);
            if steps > step_budget || *work > HARD_MAX_WORK_STEPS {
                return Err(too_complex(format!(
                    "Determinizing automaton would require more than {step_budget} effort for max_determinized_states ({max_states})"
                )));
            }

            endpoints.clear();
            active_trans.clear();
            for &s in &id_to_set[head] {
                for &t in &self.states[s as usize].trans {
                    active_trans.push(t);
                    endpoints.push(u16::from(t.lo));
                    endpoints.push(u16::from(t.hi) + 1);
                }
            }
            if active_trans.is_empty() {
                head += 1;
                continue;
            }
            endpoints.sort_unstable();
            endpoints.dedup();

            let mut out_trans: Vec<ByteRangeTrans> = Vec::new();
            for win in endpoints.windows(2) {
                *work = work.saturating_add(1);
                if *work > HARD_MAX_WORK_STEPS {
                    return Err(too_complex(format!(
                        "Determinizing automaton would require more than {HARD_MAX_WORK_STEPS} effort"
                    )));
                }
                let lo = win[0];
                let hi_excl = win[1];
                if lo >= hi_excl || lo > 255 {
                    continue;
                }
                let hi = (hi_excl - 1).min(255) as u8;
                let lo_u8 = lo as u8;
                next_seeds.clear();
                for t in &active_trans {
                    if t.lo <= lo_u8 && t.hi >= hi {
                        next_seeds.push(t.target);
                    }
                }
                if next_seeds.is_empty() {
                    continue;
                }
                self.epsilon_closure_stamped(
                    &next_seeds,
                    frag.accept,
                    &mut seen_stamp,
                    &mut cur_stamp,
                    &mut eps_stack,
                    &mut closure,
                );
                let target_id = if let Some(&existing) = set_to_id.get(&closure) {
                    existing
                } else {
                    if dfa_states.len() >= max_states {
                        return Err(too_complex(format!(
                            "Determinizing automaton would exceed max_determinized_states ({max_states})"
                        )));
                    }
                    total_set_entries = total_set_entries.saturating_add(closure.len());
                    if total_set_entries > HARD_MAX_SET_ENTRIES {
                        return Err(too_complex(format!(
                            "Determinizing automaton would exceed memory limit ({HARD_MAX_SET_ENTRIES} subset entries)"
                        )));
                    }
                    let new_id = dfa_states.len() as u32;
                    let accept = closure.binary_search(&frag.accept).is_ok();
                    set_to_id.insert(closure.clone(), new_id);
                    id_to_set.push(closure.clone());
                    dfa_states.push(DfaState {
                        accept,
                        trans: Vec::new(),
                    });
                    new_id
                };
                out_trans.push(ByteRangeTrans {
                    lo: lo_u8,
                    hi,
                    target: target_id,
                });
            }
            let coalesced = coalesce_transitions(out_trans);
            total_dfa_trans = total_dfa_trans.saturating_add(coalesced.len());
            if total_dfa_trans > HARD_MAX_DFA_TRANS {
                return Err(too_complex(format!(
                    "Determinizing automaton would exceed transition limit ({HARD_MAX_DFA_TRANS})"
                )));
            }
            dfa_states[head].trans = coalesced;
            head += 1;
        }

        Ok(Dfa {
            states: dfa_states,
            start: 0,
        })
    }
}

// ============================================================================
// Wildcard Compiler
// ============================================================================

/// Compiles an OpenSearch `wildcard` pattern (`*`, `?`, `\`) into a bounded [`Dfa`].
pub fn compile_wildcard(
    pattern: &str,
    case_insensitive: bool,
    max_determinized_states: usize,
) -> QuorixResult<Dfa> {
    let mut nfa = Nfa::new(max_determinized_states);
    let mut cur = nfa.empty_string()?;
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        let part = match c {
            '*' => {
                // Collapse consecutive `*` to avoid redundant NFA states.
                while chars.peek() == Some(&'*') {
                    let _ = chars.next();
                }
                nfa.any_byte_star()?
            }
            '?' => nfa.any_utf8_char()?,
            '\\' => {
                // Escaped literals are case-sensitive in OpenSearch `AutomatonQueries`.
                if let Some(escaped) = chars.next() {
                    nfa.char_variants_ascii(escaped, false)?
                } else {
                    nfa.char_variants_ascii('\\', false)?
                }
            }
            other => nfa.char_variants_ascii(other, case_insensitive)?,
        };
        cur = nfa.concat(cur, part)?;
    }
    let mut work = 0_usize;
    nfa.determinize(cur, &mut work)
}

/// Extracts deduplicated literal character 3-grams from a wildcard pattern for `wildcard` field
/// type acceleration (`quorix_index::extract_wildcard_trigrams`).
///
/// Unescaped `*` and `?` split literal runs; escaped characters (`\*`, `\?`, `\\`) stay literal.
#[must_use]
pub fn extract_wildcard_pattern_trigrams(pattern: &str, case_insensitive: bool) -> Vec<String> {
    if case_insensitive {
        // Case-insensitive search cannot safely filter by case-sensitive stored trigrams.
        return Vec::new();
    }
    let mut literal = String::new();
    let mut grams = Vec::new();
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        match c {
            '*' | '?' => {
                if literal.chars().count() >= 3 {
                    for g in extract_wildcard_trigrams(&literal) {
                        if !grams.contains(&g) {
                            grams.push(g);
                        }
                    }
                }
                literal.clear();
            }
            '\\' => {
                if let Some(esc) = chars.next() {
                    literal.push(esc);
                } else {
                    literal.push('\\');
                }
            }
            other => literal.push(other),
        }
    }
    if literal.chars().count() >= 3 {
        for g in extract_wildcard_trigrams(&literal) {
            if !grams.contains(&g) {
                grams.push(g);
            }
        }
    }
    grams
}

// ============================================================================
// Lucene RegExp Compiler
// ============================================================================

/// Compiles a Lucene `RegExp` pattern into a bounded [`Dfa`].
///
/// Always performs anchored full-term matching (matching OpenSearch 3.10.1 `regexp` query).
pub fn compile_regexp(
    pattern: &str,
    flags: RegexpFlags,
    case_insensitive: bool,
    max_determinized_states: usize,
) -> QuorixResult<Dfa> {
    let mut parser = RegexpParser {
        input: pattern.chars().collect(),
        pos: 0,
        flags,
        case_insensitive,
        max_states: effective_max_states(max_determinized_states),
        depth: 0,
        work: 0,
    };
    let dfa = parser.parse_union()?;
    if parser.pos < parser.input.len() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "invalid regexp pattern [{pattern}]: unexpected character '{}' at position {}",
                parser.input[parser.pos], parser.pos
            ),
        });
    }
    Ok(dfa)
}

struct RegexpParser {
    input: Vec<char>,
    pos: usize,
    flags: RegexpFlags,
    case_insensitive: bool,
    max_states: usize,
    depth: usize,
    work: usize,
}

impl RegexpParser {
    #[inline]
    fn peek(&self) -> Option<char> {
        self.input.get(self.pos).copied()
    }

    #[inline]
    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn with_depth<T>(&mut self, f: impl FnOnce(&mut Self) -> QuorixResult<T>) -> QuorixResult<T> {
        if self.depth >= MAX_REGEXP_DEPTH {
            return Err(too_complex(format!(
                "regexp nesting depth exceeded maximum ({MAX_REGEXP_DEPTH})"
            )));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn parse_union(&mut self) -> QuorixResult<Dfa> {
        let mut left = self.parse_intersection()?;
        while self.peek() == Some('|') {
            self.bump();
            let right = self.parse_intersection()?;
            let mut nfa = Nfa::new(self.max_states);
            let f_left = nfa.embed_dfa(&left)?;
            let f_right = nfa.embed_dfa(&right)?;
            let combined = nfa.union(f_left, f_right)?;
            left = nfa.determinize(combined, &mut self.work)?;
        }
        Ok(left)
    }

    fn parse_intersection(&mut self) -> QuorixResult<Dfa> {
        let mut left = self.parse_concat()?;
        while self.flags.contains(RegexpFlags::INTERSECTION) && self.peek() == Some('&') {
            self.bump();
            let right = self.parse_concat()?;
            left = left.intersect(&right, self.max_states, &mut self.work)?;
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> QuorixResult<Dfa> {
        let mut acc: Option<Dfa> = None;
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' || (c == '&' && self.flags.contains(RegexpFlags::INTERSECTION))
            {
                break;
            }
            let part = self.parse_repeat()?;
            acc = Some(match acc {
                None => part,
                Some(prev) => {
                    let mut nfa = Nfa::new(self.max_states);
                    let f_prev = nfa.embed_dfa(&prev)?;
                    let f_part = nfa.embed_dfa(&part)?;
                    let combined = nfa.concat(f_prev, f_part)?;
                    nfa.determinize(combined, &mut self.work)?
                }
            });
        }
        Ok(acc.unwrap_or_else(Dfa::empty_string))
    }

    fn parse_repeat(&mut self) -> QuorixResult<Dfa> {
        let mut base = self.parse_complement()?;
        loop {
            match self.peek() {
                Some('?') => {
                    self.bump();
                    let mut nfa = Nfa::new(self.max_states);
                    let f = nfa.embed_dfa(&base)?;
                    let opt = nfa.optional(f)?;
                    base = nfa.determinize(opt, &mut self.work)?;
                }
                Some('*') => {
                    self.bump();
                    let mut nfa = Nfa::new(self.max_states);
                    let f = nfa.embed_dfa(&base)?;
                    let st = nfa.star(f)?;
                    base = nfa.determinize(st, &mut self.work)?;
                }
                Some('+') => {
                    self.bump();
                    let mut nfa = Nfa::new(self.max_states);
                    let f = nfa.embed_dfa(&base)?;
                    let pl = nfa.plus(f)?;
                    base = nfa.determinize(pl, &mut self.work)?;
                }
                Some('{') => {
                    let save = self.pos;
                    if let Some((min_rep, max_rep)) = self.try_parse_brace_quantifier()? {
                        base = apply_quantifier(
                            &base,
                            min_rep,
                            max_rep,
                            self.max_states,
                            &mut self.work,
                        )?;
                    } else {
                        self.pos = save;
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(base)
    }

    fn try_parse_brace_quantifier(&mut self) -> QuorixResult<Option<(usize, Option<usize>)>> {
        if self.bump() != Some('{') {
            return Ok(None);
        }
        let min = match self.read_usize_digits() {
            Some(v) => v,
            None => return Ok(None),
        };
        match self.peek() {
            Some('}') => {
                self.bump();
                Ok(Some((min, Some(min))))
            }
            Some(',') => {
                self.bump();
                if self.peek() == Some('}') {
                    self.bump();
                    return Ok(Some((min, None)));
                }
                let max = match self.read_usize_digits() {
                    Some(v) => v,
                    None => return Ok(None),
                };
                if self.bump() != Some('}') {
                    return Ok(None);
                }
                if max < min {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("invalid regexp quantifier {{{min},{max}}}: max < min"),
                    });
                }
                Ok(Some((min, Some(max))))
            }
            _ => Ok(None),
        }
    }

    fn read_usize_digits(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut val = 0_usize;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                let d = (c as u8 - b'0') as usize;
                val = val.saturating_mul(10).saturating_add(d);
                self.bump();
            } else {
                break;
            }
        }
        (self.pos > start).then_some(val)
    }

    fn parse_complement(&mut self) -> QuorixResult<Dfa> {
        let mut count = 0_usize;
        while self.flags.contains(RegexpFlags::COMPLEMENT) && self.peek() == Some('~') {
            self.bump();
            count += 1;
        }
        let mut dfa = self.parse_atom()?;
        if count > 0 {
            // Double complement cancels over the same alphabet; apply at most two steps so long
            // `~~~` chains stay iterative without exceeding recursion depth.
            let steps = if count % 2 == 1 { 1 } else { 2 };
            for _ in 0..steps {
                dfa = dfa.complement(self.max_states)?;
            }
        }
        Ok(dfa)
    }

    fn parse_atom(&mut self) -> QuorixResult<Dfa> {
        let Some(c) = self.bump() else {
            return Err(QuorixError::IllegalArgument {
                reason: "unexpected end of regexp pattern".to_owned(),
            });
        };
        match c {
            '(' => {
                if self.peek() == Some(')') {
                    self.bump();
                    return Ok(Dfa::empty_string());
                }
                let inner = self.with_depth(Self::parse_union)?;
                if self.bump() != Some(')') {
                    return Err(QuorixError::IllegalArgument {
                        reason: "unclosed '(' in regexp pattern".to_owned(),
                    });
                }
                Ok(inner)
            }
            '[' => self.parse_char_class(),
            '.' => {
                let mut nfa = Nfa::new(self.max_states);
                let f = nfa.any_utf8_char()?;
                nfa.determinize(f, &mut self.work)
            }
            '@' if self.flags.contains(RegexpFlags::ANYSTRING) => Ok(Dfa::any_string()),
            '<' if self.flags.contains(RegexpFlags::INTERVAL) => self.parse_interval(),
            '\\' => {
                let escaped = self.bump().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "trailing '\\' in regexp pattern".to_owned(),
                })?;
                if let Some((ranges, negated)) = predefined_class(escaped) {
                    return self.class_dfa(&ranges, negated);
                }
                if escaped.is_ascii_alphabetic() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("invalid character class \\{escaped}"),
                    });
                }
                let mut nfa = Nfa::new(self.max_states);
                let f = nfa.char_variants(escaped, self.case_insensitive)?;
                nfa.determinize(f, &mut self.work)
            }
            '"' => self.parse_quoted_literal(),
            other => {
                let mut nfa = Nfa::new(self.max_states);
                let f = nfa.char_variants(other, self.case_insensitive)?;
                nfa.determinize(f, &mut self.work)
            }
        }
    }

    fn parse_quoted_literal(&mut self) -> QuorixResult<Dfa> {
        let mut nfa = Nfa::new(self.max_states);
        let mut cur = nfa.empty_string()?;
        while let Some(c) = self.bump() {
            if c == '"' {
                return nfa.determinize(cur, &mut self.work);
            }
            let part = nfa.char_variants(c, self.case_insensitive)?;
            cur = nfa.concat(cur, part)?;
        }
        Err(QuorixError::IllegalArgument {
            reason: "unclosed '\"' in regexp pattern".to_owned(),
        })
    }

    fn parse_char_class(&mut self) -> QuorixResult<Dfa> {
        let negated = if self.peek() == Some('^') {
            self.bump();
            true
        } else {
            false
        };

        let mut ranges: Vec<(char, char)> = Vec::new();
        let mut closed = false;
        while let Some(c) = self.bump() {
            if c == ']' && !ranges.is_empty() {
                closed = true;
                break;
            }
            if c == ']' && negated && ranges.is_empty() {
                // `[^]]` treats first `]` as literal.
                ranges.push((']', ']'));
                continue;
            }
            let start_c = if c == '\\' {
                let escaped = self.bump().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "trailing '\\' in regexp character class".to_owned(),
                })?;
                if let Some((class, negated)) = predefined_class(escaped) {
                    // Only the ASCII part of a negated class fits a bracket expression.
                    if negated {
                        ranges.extend(ascii_complement(&class));
                    } else {
                        ranges.extend(class);
                    }
                    continue;
                }
                if escaped.is_ascii_alphabetic() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("invalid character class \\{escaped}"),
                    });
                }
                escaped
            } else {
                c
            };
            if self.peek() == Some('-') {
                let save = self.pos;
                self.bump();
                if let Some(end_raw) = self.peek()
                    && end_raw != ']'
                {
                    self.bump();
                    let end_c = if end_raw == '\\' {
                        self.bump().ok_or_else(|| QuorixError::IllegalArgument {
                            reason: "trailing '\\' in regexp character class".to_owned(),
                        })?
                    } else {
                        end_raw
                    };
                    if start_c > end_c {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "invalid character range [{start_c}-{end_c}] in regexp"
                            ),
                        });
                    }
                    ranges.push((start_c, end_c));
                    continue;
                }
                self.pos = save;
            }
            ranges.push((start_c, start_c));
        }

        if !closed {
            return Err(QuorixError::IllegalArgument {
                reason: "unclosed '[' in regexp pattern".to_owned(),
            });
        }

        self.class_dfa(&ranges, negated)
    }

    fn class_dfa(&mut self, ranges: &[(char, char)], negated: bool) -> QuorixResult<Dfa> {
        let mut nfa = Nfa::new(self.max_states);
        if negated {
            // Match any single UTF-8 char NOT in `ranges`.
            let pos = build_char_class_nfa(&mut nfa, ranges, self.case_insensitive)?;
            let pos_dfa = nfa.determinize(pos, &mut self.work)?;
            let any_char = {
                let mut n2 = Nfa::new(self.max_states);
                let f = n2.any_utf8_char()?;
                n2.determinize(f, &mut self.work)?
            };
            let comp = pos_dfa.complement(self.max_states)?;
            return any_char.intersect(&comp, self.max_states, &mut self.work);
        }

        let frag = build_char_class_nfa(&mut nfa, ranges, self.case_insensitive)?;
        nfa.determinize(frag, &mut self.work)
    }

    fn parse_interval(&mut self) -> QuorixResult<Dfa> {
        let mut lo_s = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                lo_s.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if self.bump() != Some('-') {
            return Err(QuorixError::IllegalArgument {
                reason: "expected '-' inside regexp numeric interval <min-max>".to_owned(),
            });
        }
        let mut hi_s = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                hi_s.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if self.bump() != Some('>') || lo_s.is_empty() || hi_s.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "malformed regexp numeric interval <min-max>".to_owned(),
            });
        }
        let lo = lo_s
            .parse::<u64>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("invalid interval lower bound [{lo_s}]"),
            })?;
        let hi = hi_s
            .parse::<u64>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("invalid interval upper bound [{hi_s}]"),
            })?;
        if lo > hi {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid regexp interval <{lo}-{hi}>: lower > upper"),
            });
        }
        // Preserve zero-padding width when both bounds have the same length with leading zeros.
        let fixed_width = if (lo_s.starts_with('0') && lo_s.len() > 1)
            || (hi_s.starts_with('0') && hi_s.len() > 1)
        {
            Some(lo_s.len().max(hi_s.len()))
        } else {
            None
        };
        compile_numeric_interval(lo, hi, fixed_width, self.max_states, &mut self.work)
    }
}

/// `\d \s \w` and their negations, as Lucene reads them; the flag says the class is negated.
fn predefined_class(c: char) -> Option<(Vec<(char, char)>, bool)> {
    let digits = vec![('0', '9')];
    let space = vec![('\t', '\n'), ('\r', '\r'), (' ', ' ')];
    let word = vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')];
    match c {
        'd' => Some((digits, false)),
        'D' => Some((digits, true)),
        's' => Some((space, false)),
        'S' => Some((space, true)),
        'w' => Some((word, false)),
        'W' => Some((word, true)),
        _ => None,
    }
}

fn ascii_complement(ranges: &[(char, char)]) -> Vec<(char, char)> {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut out = Vec::new();
    let mut next = 0u8;
    for (lo, hi) in sorted {
        if (lo as u8) > next {
            out.push((next as char, (lo as u8 - 1) as char));
        }
        next = (hi as u8).saturating_add(1);
    }
    if next <= 0x7f {
        out.push((next as char, '\u{7f}'));
    }
    out
}

fn build_char_class_nfa(
    nfa: &mut Nfa,
    ranges: &[(char, char)],
    case_insensitive: bool,
) -> QuorixResult<Frag> {
    let mut acc: Option<Frag> = None;
    let start = nfa.push_state()?;
    let accept = nfa.push_state()?;

    for &(lo, hi) in ranges {
        // Lucene `RegExp` expands single characters in `[...]` under `ASCII_CASE_INSENSITIVE`,
        // leaving multi-char ranges unchanged.
        if lo == hi {
            let f = nfa.char_variants(lo, case_insensitive)?;
            acc = Some(match acc {
                None => f,
                Some(prev) => nfa.union(prev, f)?,
            });
            continue;
        }
        if lo.is_ascii() && hi.is_ascii() {
            nfa.add_range(start, lo as u8, hi as u8, accept)?;
            continue;
        }
        // Non-ASCII range: cap enumeration to protect against huge pathological ranges.
        let span = (hi as u32).saturating_sub(lo as u32);
        if span > 1024 {
            return Err(too_complex(format!(
                "Unicode character class range too large ({span} codepoints)"
            )));
        }
        for cp in (lo as u32)..=(hi as u32) {
            if let Some(ch) = char::from_u32(cp) {
                let f = nfa.char_variants(ch, false)?;
                acc = Some(match acc {
                    None => f,
                    Some(prev) => nfa.union(prev, f)?,
                });
            }
        }
    }

    let ascii_frag = Frag { start, accept };
    match acc {
        None => Ok(ascii_frag),
        Some(unicode_frag) => nfa.union(ascii_frag, unicode_frag),
    }
}

/// Special casing variants from Lucene 10.6.0 `org.apache.lucene.util.automaton.CaseExpansion`.
fn lucene_case_expansion_extras(c: char) -> &'static [char] {
    match c {
        'K' | 'k' => &['\u{212A}'],
        'S' | 's' => &['\u{017F}'],
        '\u{00B5}' => &['\u{03BC}'],
        '\u{00C5}' | '\u{00E5}' => &['\u{212B}'],
        '\u{00DF}' => &['\u{1E9E}'],
        '\u{017F}' => &['s'],
        '\u{01C4}' | '\u{01C6}' => &['\u{01C5}'],
        '\u{01C7}' | '\u{01C9}' => &['\u{01C8}'],
        '\u{01CA}' | '\u{01CC}' => &['\u{01CB}'],
        '\u{01F1}' | '\u{01F3}' => &['\u{01F2}'],
        '\u{0345}' => &['\u{03B9}', '\u{1FBE}'],
        '\u{0390}' => &['\u{1FD3}'],
        '\u{0392}' | '\u{03B2}' => &['\u{03D0}'],
        '\u{0395}' | '\u{03B5}' => &['\u{03F5}'],
        '\u{0398}' | '\u{03B8}' => &['\u{03D1}', '\u{03F4}'],
        '\u{0399}' | '\u{03B9}' => &['\u{0345}', '\u{1FBE}'],
        '\u{039A}' | '\u{03BA}' => &['\u{03F0}'],
        '\u{039C}' | '\u{03BC}' => &['\u{00B5}'],
        '\u{03A0}' | '\u{03C0}' => &['\u{03D6}'],
        '\u{03A1}' | '\u{03C1}' => &['\u{03F1}'],
        '\u{03A3}' | '\u{03C3}' => &['\u{03C2}'],
        '\u{03A6}' | '\u{03C6}' => &['\u{03D5}'],
        '\u{03A9}' | '\u{03C9}' => &['\u{2126}'],
        '\u{03B0}' => &['\u{1FE3}'],
        '\u{03C2}' => &['\u{03C3}'],
        '\u{03D0}' => &['\u{03B2}'],
        '\u{03D1}' => &['\u{03B8}', '\u{03F4}'],
        '\u{03D5}' => &['\u{03C6}'],
        '\u{03D6}' => &['\u{03C0}'],
        '\u{03F0}' => &['\u{03BA}'],
        '\u{03F1}' => &['\u{03C1}'],
        '\u{03F4}' => &['\u{0398}', '\u{03D1}'],
        '\u{03F5}' => &['\u{03B5}'],
        '\u{0412}' | '\u{0432}' => &['\u{1C80}'],
        '\u{0414}' | '\u{0434}' => &['\u{1C81}'],
        '\u{041E}' | '\u{043E}' => &['\u{1C82}'],
        '\u{0421}' | '\u{0441}' => &['\u{1C83}'],
        '\u{0422}' | '\u{0442}' => &['\u{1C84}', '\u{1C85}'],
        '\u{042A}' | '\u{044A}' => &['\u{1C86}'],
        '\u{0462}' | '\u{0463}' => &['\u{1C87}'],
        '\u{1C80}' => &['\u{0432}'],
        '\u{1C81}' => &['\u{0434}'],
        '\u{1C82}' => &['\u{043E}'],
        '\u{1C83}' => &['\u{0441}'],
        '\u{1C84}' => &['\u{0442}', '\u{1C85}'],
        '\u{1C85}' => &['\u{0442}', '\u{1C84}'],
        '\u{1C86}' => &['\u{044A}'],
        '\u{1C87}' => &['\u{0463}'],
        '\u{1C88}' => &['\u{A64B}'],
        '\u{A64A}' | '\u{A64B}' => &['\u{1C88}'],
        '\u{1E60}' | '\u{1E61}' => &['\u{1E9B}'],
        '\u{1E9B}' => &['\u{1E61}'],
        '\u{1FBE}' => &['\u{0345}', '\u{03B9}'],
        '\u{1FD3}' => &['\u{0390}'],
        '\u{1FE3}' => &['\u{03B0}'],
        '\u{2126}' => &['\u{03A9}'],
        '\u{212A}' => &['K'],
        '\u{212B}' => &['\u{00C5}'],
        '\u{FB05}' => &['\u{FB06}'],
        '\u{FB06}' => &['\u{FB05}'],
        _ => &[],
    }
}

fn apply_quantifier(
    base: &Dfa,
    min_rep: usize,
    max_rep: Option<usize>,
    max_states: usize,
    work: &mut usize,
) -> QuorixResult<Dfa> {
    let max_states = effective_max_states(max_states);
    if min_rep > max_states || max_rep.is_some_and(|m| m > max_states) {
        return Err(too_complex(format!(
            "Quantifier bound exceeds max_determinized_states ({max_states})"
        )));
    }
    let mut nfa = Nfa::new(max_states);
    let reps = max_rep.unwrap_or(min_rep.saturating_add(1));
    let base_edges: usize = base.states.iter().map(|s| s.trans.len()).sum();
    let est_states = base.states.len().saturating_mul(reps);
    let est_edges = base_edges.saturating_mul(reps);
    let nfa_limit = nfa.state_limit();
    let edge_limit = nfa.edge_limit();
    if est_states >= nfa_limit || est_edges >= edge_limit {
        return Err(too_complex(format!(
            "Determinizing automaton would require more than {nfa_limit} NFA states (max_determinized_states: {max_states})"
        )));
    }
    let proto = nfa.embed_dfa(base)?;
    let mut cur = nfa.empty_string()?;

    for _ in 0..min_rep {
        let copy = nfa.clone_frag(proto)?;
        cur = nfa.concat(cur, copy)?;
    }

    match max_rep {
        None => {
            let copy = nfa.clone_frag(proto)?;
            let tail = nfa.star(copy)?;
            cur = nfa.concat(cur, tail)?;
        }
        Some(max) => {
            for _ in min_rep..max {
                let copy = nfa.clone_frag(proto)?;
                let opt = nfa.optional(copy)?;
                cur = nfa.concat(cur, opt)?;
            }
        }
    }

    nfa.determinize(cur, work)
}

/// Compiles an integer interval `<lo-hi>` into a compact bounded [`Dfa`].
fn compile_numeric_interval(
    lo: u64,
    hi: u64,
    fixed_width: Option<usize>,
    max_states: usize,
    work: &mut usize,
) -> QuorixResult<Dfa> {
    let mut ranges: Vec<(String, String)> = Vec::new();
    let max_len = hi.to_string().len();
    let min_len = fixed_width.unwrap_or_else(|| lo.to_string().len());

    for len in min_len..=max_len {
        let pow_lo = if len <= 1 {
            0
        } else {
            10_u64.saturating_pow((len - 1) as u32)
        };
        let pow_hi = 10_u64.saturating_pow(len as u32).saturating_sub(1);
        let seg_lo = lo.max(if fixed_width.is_some() { 0 } else { pow_lo });
        let seg_hi = hi.min(pow_hi);
        if seg_lo > seg_hi {
            continue;
        }
        let lo_s = format!("{seg_lo:0len$}");
        let hi_s = format!("{seg_hi:0len$}");
        decompose_same_length_interval(&lo_s, &hi_s, &mut ranges);
    }

    if ranges.is_empty() {
        return Ok(Dfa::empty());
    }

    let mut nfa = Nfa::new(max_states);
    let mut acc: Option<Frag> = None;
    for (a, b) in ranges {
        let start = nfa.push_state()?;
        let mut cur = start;
        for (ba, bb) in a.bytes().zip(b.bytes()) {
            let next = nfa.push_state()?;
            nfa.add_range(cur, ba, bb, next)?;
            cur = next;
        }
        let frag = Frag { start, accept: cur };
        acc = Some(match acc {
            None => frag,
            Some(prev) => nfa.union(prev, frag)?,
        });
    }
    nfa.determinize(acc.expect("ranges non-empty"), work)
}

fn decompose_same_length_interval(lo: &str, hi: &str, out: &mut Vec<(String, String)>) {
    debug_assert_eq!(lo.len(), hi.len());
    let lo_b = lo.as_bytes();
    let hi_b = hi.as_bytes();
    if lo_b == hi_b {
        out.push((lo.to_owned(), hi.to_owned()));
        return;
    }

    let mut prefix_len = 0_usize;
    while prefix_len < lo_b.len() && lo_b[prefix_len] == hi_b[prefix_len] {
        prefix_len += 1;
    }

    let n = lo_b.len();
    let lo_digit = lo_b[prefix_len];
    let hi_digit = hi_b[prefix_len];

    // All remaining positions are unrestricted 0..9 if both sides hit extremes.
    if lo_b[prefix_len + 1..].iter().all(|&b| b == b'0')
        && hi_b[prefix_len + 1..].iter().all(|&b| b == b'9')
    {
        out.push((lo.to_owned(), hi.to_owned()));
        return;
    }

    let prefix = &lo[..prefix_len];
    let rem = n - prefix_len - 1;

    // Lower tail: lo .. (lo_digit)999...
    let lo_tail_hi = format!("{prefix}{}{}", lo_digit as char, "9".repeat(rem));
    decompose_same_length_interval(lo, &lo_tail_hi, out);

    // Middle full range: (lo_digit+1)000... .. (hi_digit-1)999...
    if lo_digit + 1 < hi_digit {
        let mid_lo = format!("{prefix}{}{}", (lo_digit + 1) as char, "0".repeat(rem));
        let mid_hi = format!("{prefix}{}{}", (hi_digit - 1) as char, "9".repeat(rem));
        out.push((mid_lo, mid_hi));
    }

    // Upper tail: (hi_digit)000... .. hi
    let hi_tail_lo = format!("{prefix}{}{}", hi_digit as char, "0".repeat(rem));
    decompose_same_length_interval(&hi_tail_lo, hi, out);
}

// ============================================================================
// Fuzzy (Levenshtein / Damerau-Levenshtein) Term-Dictionary Intersection
// ============================================================================

/// Computes the Levenshtein (or Optimal String Alignment Damerau-Levenshtein when
/// `transpositions == true`) edit distance between `a` and `b`, returning `None` if the distance
/// exceeds `max_edits`.
#[must_use]
pub fn bounded_edit_distance(
    a: &[char],
    b: &[char],
    max_edits: usize,
    transpositions: bool,
) -> Option<usize> {
    let m = a.len();
    let n = b.len();
    if m.abs_diff(n) > max_edits {
        return None;
    }
    if max_edits == 0 {
        return (a == b).then_some(0);
    }
    if m == 0 {
        return (n <= max_edits).then_some(n);
    }
    if n == 0 {
        return (m <= max_edits).then_some(m);
    }

    let inf = max_edits + 1;
    let width = n + 1;
    let mut prev2 = vec![inf; width];
    let mut prev = vec![inf; width];
    let mut curr = vec![inf; width];

    for (j, slot) in prev.iter_mut().enumerate().take(width) {
        *slot = j.min(inf);
    }

    for i in 1..=m {
        curr.fill(inf);
        let j_lo = i.saturating_sub(max_edits).max(1);
        let j_hi = (i + max_edits).min(n);
        if j_lo == 1 {
            curr[0] = i.min(inf);
        }
        let mut row_min = curr[0];
        let ai = a[i - 1];

        for j in j_lo..=j_hi {
            let bj = b[j - 1];
            let cost = usize::from(ai != bj);
            let del = prev[j].saturating_add(1);
            let ins = curr[j - 1].saturating_add(1);
            let sub = prev[j - 1].saturating_add(cost);
            let mut best = del.min(ins).min(sub);

            if transpositions && i > 1 && j > 1 && ai == b[j - 2] && a[i - 2] == bj {
                best = best.min(prev2[j - 2].saturating_add(1));
            }

            curr[j] = best.min(inf);
            if curr[j] < row_min {
                row_min = curr[j];
            }
        }

        if row_min > max_edits {
            return None;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut curr);
    }

    let dist = prev[n];
    (dist <= max_edits).then_some(dist)
}

/// What [`FuzzyWalk::step`] says about one dictionary term.
pub(crate) enum FuzzyStep {
    /// The term is within the allowed distance.
    Match { distance: usize, term_chars: usize },
    /// The term is not, and no term before this one is: the dictionary is read on from here.
    Seek(Vec<u8>),
    /// Neither this term nor any after it can match.
    End,
    /// The term is not a match.
    Miss,
}

/// The edit distance table between a query and a text that grows and shrinks one character at a
/// time, cut to the cells that can still hold `max_edits` or less: the cell of `i` characters of
/// the text and `j` of the query can only when `i` and `j` differ by `max_edits` at most. A row
/// has `2 * max_edits + 1` bytes, so what is held and what a character costs do not grow with the
/// other text.
pub struct EditBand {
    query: Vec<char>,
    max_edits: usize,
    transpositions: bool,
    chars: Vec<char>,
    /// One row for the empty text and one for each of `chars`. Cell `j - i + max_edits` of row
    /// `i` belongs to the first `j` characters of the query.
    cells: Vec<u8>,
}

impl EditBand {
    /// `max_edits` is at most 2 for every fuzzy query and suggester.
    #[must_use]
    pub fn new(query: Vec<char>, max_edits: usize, transpositions: bool) -> Self {
        let max_edits = max_edits.min(usize::from(u8::MAX / 2));
        let mut band = Self {
            query,
            max_edits,
            transpositions,
            chars: Vec::new(),
            cells: Vec::new(),
        };
        let beyond = band.beyond_reach();
        band.cells.resize(band.width(), beyond);
        for j in 0..=max_edits.min(band.query.len()) {
            band.cells[j + max_edits] = j as u8;
        }
        band
    }

    /// The most bytes that the table of such a query can come to hold, whatever texts it reads.
    #[must_use]
    pub fn most_bytes(query_chars: usize, max_edits: usize) -> u64 {
        let rows = query_chars as u64 + max_edits as u64 + 2;
        let row = 2 * max_edits as u64 + 1 + std::mem::size_of::<char>() as u64;
        // A vector may hold twice what is in it.
        2 * rows * row + (query_chars * std::mem::size_of::<char>()) as u64
    }

    /// The bytes held now.
    #[must_use]
    pub fn held_bytes(&self) -> usize {
        self.cells.capacity()
            + (self.chars.capacity() + self.query.capacity()) * std::mem::size_of::<char>()
    }

    /// The characters of the text.
    #[must_use]
    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    /// Keeps the first `len` characters of the text.
    pub fn truncate(&mut self, len: usize) {
        if len < self.chars.len() {
            self.chars.truncate(len);
            self.cells.truncate((len + 1) * self.width());
        }
    }

    /// Adds a character to the text. `false` when no text that starts like this one is within
    /// reach: no later row holds less than the smallest number of this one. A swap reads an older
    /// row, but an entry there that could still count would have left one within reach in this
    /// row.
    pub fn push(&mut self, c: char) -> bool {
        let (k, width, beyond) = (self.max_edits, self.width(), self.beyond_reach());
        let i = self.chars.len() + 1;
        let row = self.cells.len();
        self.cells.resize(row + width, beyond);
        let mut alive = false;
        // `j` runs from `i - k` to `i + k`, within the query.
        for at in k.saturating_sub(i)..width.min((self.query.len() + k + 1).saturating_sub(i)) {
            let j = i + at - k;
            let best = if j == 0 {
                i as u8
            } else {
                let above = row - width;
                let mut best =
                    self.cells[above + at].saturating_add(u8::from(c != self.query[j - 1]));
                if at + 1 < width {
                    best = best.min(self.cells[above + at + 1].saturating_add(1));
                }
                if at > 0 {
                    best = best.min(self.cells[row + at - 1].saturating_add(1));
                }
                if self.transpositions
                    && i > 1
                    && j > 1
                    && c == self.query[j - 2]
                    && self.chars[i - 2] == self.query[j - 1]
                {
                    best = best.min(self.cells[above - width + at].saturating_add(1));
                }
                best.min(beyond)
            };
            self.cells[row + at] = best;
            alive |= usize::from(best) <= k;
        }
        self.chars.push(c);
        alive
    }

    /// The distance between the query and the text, if it is within reach.
    #[must_use]
    pub fn distance(&self) -> Option<usize> {
        let (i, n) = (self.chars.len(), self.query.len());
        if i.abs_diff(n) > self.max_edits {
            return None;
        }
        let cell = self.cells[i * self.width() + n + self.max_edits - i];
        (usize::from(cell) <= self.max_edits).then_some(usize::from(cell))
    }

    /// The cells of the last row that are within reach: characters of the query and edits.
    fn last_row(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (i, k) = (self.chars.len(), self.max_edits);
        self.cells[i * self.width()..]
            .iter()
            .enumerate()
            .filter(move |&(_, &edits)| usize::from(edits) <= k)
            .map(move |(at, &edits)| (i + at - k, usize::from(edits)))
    }

    fn width(&self) -> usize {
        2 * self.max_edits + 1
    }

    fn beyond_reach(&self) -> u8 {
        self.max_edits as u8 + 1
    }
}

/// A Levenshtein automaton over characters, fed with the terms of a sorted dictionary. It keeps
/// the [`EditBand`] of the last term, so a term costs only what it does not share with the one
/// before, and it says how far the dictionary can be skipped when no term with the prefix just
/// read can match.
pub(crate) struct FuzzyWalk {
    prefix_chars: usize,
    /// The query behind the prefix against the characters of the last term behind it.
    pub(crate) band: EditBand,
}

impl FuzzyWalk {
    /// `query` is the whole query term; the first `prefix_chars` of it, which every term walked
    /// shares, count towards no distance.
    pub(crate) fn new(
        query: &[char],
        prefix_chars: usize,
        max_edits: usize,
        transpositions: bool,
    ) -> Self {
        let prefix_chars = prefix_chars.min(query.len());
        Self {
            prefix_chars,
            band: EditBand::new(query[prefix_chars..].to_vec(), max_edits, transpositions),
        }
    }

    pub(crate) fn step(&mut self, term: &[u8]) -> FuzzyStep {
        let Ok(text) = std::str::from_utf8(term) else {
            return FuzzyStep::Miss;
        };
        let mut rest = text.chars();
        let mut start = 0;
        for c in rest.by_ref().take(self.prefix_chars) {
            start += c.len_utf8();
        }
        let shared = self
            .band
            .chars()
            .iter()
            .zip(rest.clone())
            .take_while(|(a, b)| **a == *b)
            .count();
        self.band.truncate(shared);
        let mut end = start;
        let mut term_chars = self.prefix_chars;
        for (k, c) in rest.enumerate() {
            end += c.len_utf8();
            term_chars += 1;
            if k < shared {
                continue;
            }
            if !self.band.push(c) {
                return self.beyond(&term[..end], c);
            }
        }
        match self.band.distance() {
            Some(distance) => FuzzyStep::Match {
                distance,
                term_chars,
            },
            None => FuzzyStep::Miss,
        }
    }

    /// Where to read on after the dead prefix `dead`, whose last character is `last`. With no
    /// edit left in the row before, only a few characters keep a term alive, and the walk jumps
    /// to the next of them.
    fn beyond(&mut self, dead: &[u8], last: char) -> FuzzyStep {
        self.band.truncate(self.band.chars().len() - 1);
        let parent = &dead[..dead.len() - last.len_utf8()];
        let max_edits = self.band.max_edits;
        if self.band.last_row().all(|(_, edits)| edits >= max_edits) {
            let next = self
                .band
                .last_row()
                .filter_map(|(j, _)| self.band.query.get(j).copied())
                .filter(|&c| c > last)
                .min();
            if let Some(next) = next {
                let mut target = parent.to_vec();
                target.extend_from_slice(next.encode_utf8(&mut [0; 4]).as_bytes());
                return FuzzyStep::Seek(target);
            }
            return after_prefix(parent);
        }
        after_prefix(dead)
    }
}

/// The smallest byte string after every term that starts with `prefix`. A byte of UTF-8 is never
/// `0xFF`, so the last one can always be raised.
fn after_prefix(prefix: &[u8]) -> FuzzyStep {
    let mut target = prefix.to_vec();
    match target.last_mut() {
        Some(last) => {
            *last += 1;
            FuzzyStep::Seek(target)
        }
        None => FuzzyStep::End,
    }
}

/// Computes OpenSearch's fuzzy term boost factor for an edit distance match:
/// `1.0 - edit_distance / min(query_len, term_len)`.
#[inline]
#[must_use]
pub fn fuzzy_term_boost(edit_distance: usize, query_len: usize, term_len: usize) -> f32 {
    let denom = query_len.min(term_len);
    if denom == 0 {
        return 1.0;
    }
    let ratio = edit_distance as f32 / denom as f32;
    (1.0 - ratio).max(0.0)
}

/// Matched term candidate produced by fuzzy term-dictionary expansion.
#[derive(Debug, Clone)]
pub struct FuzzyExpandedTerm {
    /// Matched UTF-8 term bytes.
    pub term: Vec<u8>,
    /// Inverted-index term metadata.
    pub meta: TermMeta,
    /// Edit distance from the query term (`0..=2`).
    pub edit_distance: usize,
    /// OpenSearch fuzzy boost factor (`1.0 - dist / min(qlen, tlen)`).
    pub term_boost: f32,
}

/// Intersects a fuzzy query against a [`ScopedTermDict`] honoring `prefix_length`, `fuzziness`,
/// `transpositions`, and `max_expansions`.
pub fn expand_fuzzy_terms(
    dict: &ScopedTermDict<'_>,
    value: &str,
    fuzziness: Fuzziness,
    prefix_length: usize,
    max_expansions: usize,
    transpositions: bool,
) -> QuorixResult<Vec<FuzzyExpandedTerm>> {
    expand_fuzzy_terms_with_cancel(
        dict,
        value,
        fuzziness,
        prefix_length,
        max_expansions,
        transpositions,
        None,
    )
}

/// Like [`expand_fuzzy_terms`], checking `cancel` every [`DICT_CANCEL_CHECK_INTERVAL`] scanned
/// terms.
pub fn expand_fuzzy_terms_with_cancel(
    dict: &ScopedTermDict<'_>,
    value: &str,
    fuzziness: Fuzziness,
    prefix_length: usize,
    max_expansions: usize,
    transpositions: bool,
    cancel: Option<&CancellationToken>,
) -> QuorixResult<Vec<FuzzyExpandedTerm>> {
    Ok(expand_fuzzy_terms_with_cancel_and_breakers(
        dict,
        value,
        fuzziness,
        prefix_length,
        max_expansions,
        transpositions,
        cancel,
        None,
    )?
    .0)
}

/// Like [`expand_fuzzy_terms_with_cancel`], bounding retained terms with a [`TopTermsHeap`] and
/// charging [`BreakerKind::Request`] while scanning.
#[allow(clippy::too_many_arguments)]
pub fn expand_fuzzy_terms_with_cancel_and_breakers(
    dict: &ScopedTermDict<'_>,
    value: &str,
    fuzziness: Fuzziness,
    prefix_length: usize,
    max_expansions: usize,
    transpositions: bool,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<(Vec<FuzzyExpandedTerm>, Option<MemoryReservation>)> {
    if let Some(tok) = cancel {
        tok.check()?;
    }
    #[cfg(test)]
    note_test_dict_walk();
    let query_chars: Vec<char> = value.chars().collect();
    let max_edits = fuzziness.resolve_max_edits(query_chars.len());
    if max_edits == 0 {
        let mut out = Vec::new();
        let mut guard = RequestBytesGuard::new(breakers);
        if let Some(meta) = dict.seek_exact(value.as_bytes())? {
            let bytes = (std::mem::size_of::<FuzzyExpandedTerm>() + value.len()) as u64;
            guard.grow(bytes)?;
            out.push(FuzzyExpandedTerm {
                term: value.as_bytes().to_vec(),
                meta,
                edit_distance: 0,
                term_boost: 1.0,
            });
        }
        return Ok((out, guard.into_reservation()));
    }

    let eff_prefix_len = prefix_length.min(query_chars.len());
    let prefix_str: String = query_chars[..eff_prefix_len].iter().collect();

    let mut iter = if prefix_str.is_empty() {
        dict.iter_all()
    } else {
        dict.prefix_iter(prefix_str.as_bytes())
    };

    let q_len = query_chars.len();
    let mut walk_bytes = RequestBytesGuard::new(breakers);
    walk_bytes.grow(EditBand::most_bytes(q_len - eff_prefix_len, max_edits))?;
    let mut walk = FuzzyWalk::new(&query_chars, eff_prefix_len, max_edits, transpositions);
    let mut visited = 0_usize;

    if max_expansions < usize::MAX {
        // Store only metadata in the heap value so each term's bytes are kept and reserved once.
        let mut heap: TopTermsHeap<'_, (TermMeta, usize, f32)> =
            TopTermsHeap::new(max_expansions, breakers);
        while let Some((term_bytes, meta)) = iter.next_ref()? {
            visited += 1;
            #[cfg(test)]
            note_test_dict_term(visited);
            if let Some(tok) = cancel
                && visited.is_multiple_of(DICT_CANCEL_CHECK_INTERVAL)
            {
                tok.check()?;
            }
            let (dist, term_chars) = match walk.step(term_bytes) {
                FuzzyStep::Match {
                    distance,
                    term_chars,
                } => (distance, term_chars),
                FuzzyStep::Seek(target) => {
                    iter.seek(&target)?;
                    continue;
                }
                FuzzyStep::End => break,
                FuzzyStep::Miss => continue,
            };
            let term_boost = fuzzy_term_boost(dist, q_len, term_chars);
            heap.push(term_boost, term_bytes, || Ok((meta, dist, term_boost)))?;
        }
        let (entries, reservation) = heap.into_sorted_entries();
        let out = entries
            .into_iter()
            .map(
                |(term, (meta, edit_distance, term_boost))| FuzzyExpandedTerm {
                    term,
                    meta,
                    edit_distance,
                    term_boost,
                },
            )
            .collect();
        return Ok((out, reservation));
    }

    let mut best: Vec<FuzzyExpandedTerm> = Vec::new();
    let mut guard = RequestBytesGuard::new(breakers);
    while let Some((term_bytes, meta)) = iter.next_ref()? {
        visited += 1;
        #[cfg(test)]
        note_test_dict_term(visited);
        if let Some(tok) = cancel
            && visited.is_multiple_of(DICT_CANCEL_CHECK_INTERVAL)
        {
            tok.check()?;
        }
        let (dist, term_chars) = match walk.step(term_bytes) {
            FuzzyStep::Match {
                distance,
                term_chars,
            } => (distance, term_chars),
            FuzzyStep::Seek(target) => {
                iter.seek(&target)?;
                continue;
            }
            FuzzyStep::End => break,
            FuzzyStep::Miss => continue,
        };
        let bytes = (std::mem::size_of::<FuzzyExpandedTerm>() + term_bytes.len()) as u64;
        guard.grow(bytes)?;
        best.push(FuzzyExpandedTerm {
            term: term_bytes.to_vec(),
            meta,
            edit_distance: dist,
            term_boost: fuzzy_term_boost(dist, q_len, term_chars),
        });
    }
    rank_expanded_terms(&mut best, max_expansions, |t| (t.term_boost, &t.term));
    Ok((best, guard.into_reservation()))
}

/// Sorts terms by boost, then by term, and keeps the first `size`: the terms Lucene chooses for
/// its `top_terms` rewrites.
pub(crate) fn rank_expanded_terms<T>(
    terms: &mut Vec<T>,
    size: usize,
    key: impl Fn(&T) -> (f32, &Vec<u8>),
) {
    terms.sort_by(|a, b| {
        let ((boost_a, term_a), (boost_b, term_b)) = (key(a), key(b));
        boost_b.total_cmp(&boost_a).then_with(|| term_a.cmp(term_b))
    });
    terms.truncate(size);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_names_are_exact() {
        assert_eq!(
            RewriteMode::parse("constant_score_blended"),
            Some(RewriteMode::ConstantScore)
        );
        assert_eq!(
            RewriteMode::parse("top_terms_blended_freqs_7"),
            Some(RewriteMode::TopTermsBlendedFreqs(7))
        );
        for bad in [
            "constant_score_filter",
            " constant_score",
            "CONSTANT_SCORE",
            "top_terms_",
            "top_terms_+5",
            "top_terms_5x",
            "top_terms_0",
            "top_terms_-1",
        ] {
            assert_eq!(RewriteMode::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn wildcard_matches_and_escapes() {
        let dfa = compile_wildcard("foo*bar?baz", false, DEFAULT_MAX_DETERMINIZED_STATES).unwrap();
        assert_eq!(dfa.leading_literal_prefix(), b"foo");
        assert!(dfa.matches(b"foobarxbaz"));
        assert!(dfa.matches(b"foo12345bar_baz"));
        assert!(!dfa.matches(b"foobarbaz"));
        assert!(!dfa.matches(b"FOObarxbaz"));

        let escaped =
            compile_wildcard(r"a\*b\?c\\d", false, DEFAULT_MAX_DETERMINIZED_STATES).unwrap();
        assert_eq!(escaped.leading_literal_prefix(), b"a*b?c\\d");
        assert!(escaped.matches(b"a*b?c\\d"));
        assert!(!escaped.matches(b"axbyczd"));

        let ci = compile_wildcard("HeLLo*", true, DEFAULT_MAX_DETERMINIZED_STATES).unwrap();
        assert!(ci.matches(b"hello world"));
        assert!(ci.matches(b"HELLO"));
        assert!(!ci.matches(b"hi"));
    }

    #[test]
    fn regexp_operators_and_intervals() {
        let dfa = compile_regexp(
            "foo(bar|baz)+",
            RegexpFlags::ALL,
            false,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .unwrap();
        assert_eq!(dfa.leading_literal_prefix(), b"fooba");
        assert!(dfa.matches(b"foobar"));
        assert!(dfa.matches(b"foobazbar"));
        assert!(!dfa.matches(b"foo"));

        let interval = compile_regexp(
            "item-<1-100>",
            RegexpFlags::ALL,
            false,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .unwrap();
        assert!(interval.matches(b"item-1"));
        assert!(interval.matches(b"item-42"));
        assert!(interval.matches(b"item-100"));
        assert!(!interval.matches(b"item-0"));
        assert!(!interval.matches(b"item-101"));

        let inter = compile_regexp(
            "[a-z]+&.*foo.*",
            RegexpFlags::ALL,
            false,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .unwrap();
        assert!(inter.matches(b"barfoobaz"));
        assert!(!inter.matches(b"barbaz"));
        assert!(!inter.matches(b"123foo"));

        let comp = compile_regexp(
            "~(foo|bar)",
            RegexpFlags::ALL,
            false,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .unwrap();
        assert!(!comp.matches(b"foo"));
        assert!(!comp.matches(b"bar"));
        assert!(comp.matches(b"baz"));
        assert!(comp.matches(b""));
    }

    #[test]
    fn regexp_pathological_returns_too_complex() {
        let max_states = if cfg!(miri) { 64 } else { 10_000 };
        let err = compile_regexp(".*a.{20}", RegexpFlags::ALL, false, max_states).unwrap_err();
        assert!(matches!(err, QuorixError::TooComplexToDeterminize { .. }));
    }

    #[test]
    fn fuzzy_distance_and_auto() {
        assert_eq!(Fuzziness::default().resolve_max_edits(2), 0);
        assert_eq!(Fuzziness::default().resolve_max_edits(3), 1);
        assert_eq!(Fuzziness::default().resolve_max_edits(5), 1);
        assert_eq!(Fuzziness::default().resolve_max_edits(6), 2);
        assert_eq!(
            Fuzziness::parse("AUTO:2,5"),
            Some(Fuzziness::Auto { low: 2, high: 5 })
        );

        let a: Vec<char> = "ab".chars().collect();
        let b: Vec<char> = "ba".chars().collect();
        assert_eq!(bounded_edit_distance(&a, &b, 1, true), Some(1));
        assert_eq!(bounded_edit_distance(&a, &b, 1, false), None);
        assert_eq!(bounded_edit_distance(&a, &b, 2, false), Some(2));
    }

    #[test]
    fn rewrite_mode_parsing() {
        assert_eq!(
            RewriteMode::parse("constant_score"),
            Some(RewriteMode::ConstantScore)
        );
        assert_eq!(
            RewriteMode::parse("constant_score_boolean"),
            Some(RewriteMode::ConstantScoreBoolean)
        );
        assert_eq!(
            RewriteMode::parse("scoring_boolean"),
            Some(RewriteMode::ScoringBoolean)
        );
        assert_eq!(
            RewriteMode::parse("top_terms_10"),
            Some(RewriteMode::TopTerms(10))
        );
        assert_eq!(
            RewriteMode::parse("top_terms_boost_25"),
            Some(RewriteMode::TopTermsBoost(25))
        );
        assert_eq!(
            RewriteMode::parse("top_terms_blended_freqs_50"),
            Some(RewriteMode::TopTermsBlendedFreqs(50))
        );
        assert_eq!(RewriteMode::parse("top_terms_0"), None);
    }

    #[test]
    fn wildcard_ascii_folding_and_regexp_case_expansion() {
        let wc = compile_wildcard("*\u{0130}sland*", true, DEFAULT_MAX_DETERMINIZED_STATES)
            .expect("wildcard");
        assert!(wc.matches("\u{0130}SLAND".as_bytes()));
        assert!(!wc.matches("island".as_bytes()));

        let esc = compile_wildcard(r"\a*", true, DEFAULT_MAX_DETERMINIZED_STATES).expect("escaped");
        assert!(esc.matches(b"abc"));
        assert!(!esc.matches(b"Abc"));

        let re = compile_regexp(
            ".*\u{0130}sland.*",
            RegexpFlags::ALL,
            true,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .expect("regexp");
        assert!(re.matches("\u{0130}sland".as_bytes()));
        assert!(re.matches("island".as_bytes()));
        assert!(re.matches("\u{0130}SLAND".as_bytes()));

        let re_lower = compile_regexp(
            ".*island.*",
            RegexpFlags::ALL,
            true,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .expect("regexp lower");
        assert!(re_lower.matches(b"island"));
        assert!(!re_lower.matches("\u{0130}sland".as_bytes()));

        let re_sigma = compile_regexp(
            ".*\u{03A3}.*",
            RegexpFlags::ALL,
            true,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .expect("regexp sigma");
        assert!(re_sigma.matches("\u{03C2}".as_bytes()));
        assert!(re_sigma.matches("\u{03C3}".as_bytes()));

        let re_class = compile_regexp(
            "[k]",
            RegexpFlags::ALL,
            true,
            DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .expect("regexp class");
        assert!(re_class.matches("\u{212A}".as_bytes()));
    }
}
