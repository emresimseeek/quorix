//! Query term extraction and dual-path UTF-16 offset resolution (`POSITIONS_OFFSETS` fast path
//! with automatic `quorix-analysis` re-analysis fallback).

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};
use quorix_common::{QuorixResult, SecurityContext};
use quorix_index::{PositionOccurrence, SegmentReader};

use crate::automaton::{Dfa, Fuzziness, bounded_edit_distance, compile_regexp, compile_wildcard};
use crate::dsl::{FuzzyOptions, FuzzyQuery, IntervalRule, MultiMatchType, Query, SpanQuery};
use crate::multi_field::parse_field_boost_spec;

use super::utf16::Utf16Cursor;

/// Resolved match occurrence inside a field's source text.
#[derive(Debug, Clone, PartialEq)]
pub struct HighlightSpan {
    /// Inclusive start offset in UTF-16 code units.
    pub start_utf16: u32,
    /// Exclusive end offset in UTF-16 code units.
    pub end_utf16: u32,
    /// Inclusive start offset in UTF-8 bytes (guaranteed valid char boundary).
    pub start_byte: usize,
    /// Exclusive end offset in UTF-8 bytes (guaranteed valid char boundary).
    pub end_byte: usize,
    /// Stable distinct-term index (used by FVH for tag cycling and BM25 scoring).
    pub term_id: usize,
    /// Canonical matched term string.
    pub term: String,
    /// Constant term weight (`1.0`); unified sentence/word scoring computes within-document weights.
    pub weight: f32,
}

/// A clause of the query the way the `fvh` highlighter reads it, in the order of the query.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum FlatQuery {
    /// One term.
    Term(String),
    /// A pattern clause, by its term id.
    Pattern(usize),
    /// Terms in position order, each place with its alternatives, and a prefix at the last place.
    Phrase {
        places: Vec<Vec<String>>,
        slop: u32,
        prefix: Option<String>,
    },
}

/// Extracted matching rules for highlighting a single field.
#[derive(Debug)]
pub struct ExtractedQueryTerms {
    /// Terms, patterns and phrases with their boosts, for the `fvh` highlighter.
    flat: Vec<(FlatQuery, f32)>,
    /// Boost of the clauses around the one that is read.
    boost: f32,
    /// Above zero inside a clause the `fvh` highlighter does not read.
    unread: u32,
    /// Exact term strings -> assigned stable `term_id`.
    exact_terms: BTreeMap<String, usize>,
    /// Case-insensitive/raw prefix specs `(prefix, term_id)`.
    prefixes: Vec<(String, usize)>,
    /// Compiled wildcard DFAs `(dfa, term_id)`.
    wildcards: Vec<(Dfa, usize)>,
    /// Compiled regexp DFAs `(dfa, term_id)`.
    regexps: Vec<(Dfa, usize)>,
    /// Fuzzy specs.
    fuzzies: Vec<FuzzySpec>,
    /// Ordered phrase sequences `(tokens, slop, term_ids)`.
    phrases: Vec<PhraseSpec>,
    /// Terms some clause matches at any position (not only inside a phrase).
    free_terms: BTreeSet<String>,
    /// Span proximity hints for `span_near`.
    next_term_id: usize,
}

impl Default for ExtractedQueryTerms {
    fn default() -> Self {
        Self {
            flat: Vec::new(),
            boost: 1.0,
            unread: 0,
            exact_terms: BTreeMap::new(),
            prefixes: Vec::new(),
            wildcards: Vec::new(),
            regexps: Vec::new(),
            fuzzies: Vec::new(),
            phrases: Vec::new(),
            free_terms: BTreeSet::new(),
            next_term_id: 0,
        }
    }
}

#[derive(Debug)]
struct FuzzySpec {
    target: String,
    max_edits: usize,
    prefix_length: usize,
    transpositions: bool,
    term_id: usize,
}

#[derive(Debug)]
pub(super) struct PhraseSpec {
    pub(super) tokens: Vec<String>,
    pub(super) slop: u32,
    /// Position of each token relative to the first one.
    pub(super) rel_pos: Vec<i64>,
}

impl ExtractedQueryTerms {
    fn push_flat(&mut self, query: FlatQuery) {
        if self.unread == 0 {
            self.flat.push((query, self.boost));
        }
    }

    /// Runs `read` for a clause the `fvh` highlighter does not read.
    fn without_flat(&mut self, read: impl FnOnce(&mut Self)) {
        self.unread += 1;
        read(self);
        self.unread -= 1;
    }

    /// Clauses in the order of the query, with their boosts.
    pub(super) fn flat_queries(&self) -> &[(FlatQuery, f32)] {
        &self.flat
    }

    fn push_prefix(&mut self, prefix: String) {
        let id = self.alloc_id();
        self.prefixes.push((prefix, id));
        self.push_flat(FlatQuery::Pattern(id));
    }

    fn push_wildcard(&mut self, dfa: Dfa) {
        let id = self.alloc_id();
        self.wildcards.push((dfa, id));
        self.push_flat(FlatQuery::Pattern(id));
    }

    /// Weight of `term` for the pattern clause `id`: `1`, or less for a term with edits.
    pub(super) fn pattern_similarity(&self, id: usize, term: &str) -> Option<f32> {
        let bytes = term.as_bytes();
        if let Some(fuzzy) = self.fuzzies.iter().find(|f| f.term_id == id) {
            let edits = (0..=fuzzy.max_edits).find(|&edits| {
                fuzzy_matches(
                    &fuzzy.target,
                    term,
                    edits,
                    fuzzy.prefix_length,
                    fuzzy.transpositions,
                )
            })?;
            let shorter = fuzzy.target.chars().count().min(term.chars().count());
            return Some(1.0 - edits as f32 / shorter.max(1) as f32);
        }
        let matches = self
            .prefixes
            .iter()
            .any(|(prefix, i)| *i == id && term.starts_with(prefix.as_str()))
            || self
                .wildcards
                .iter()
                .chain(&self.regexps)
                .any(|(dfa, i)| *i == id && dfa.matches(bytes));
        matches.then_some(1.0)
    }

    /// Adds an analyzed term of a text query, which matches exactly or with fuzziness.
    fn push_term(&mut self, term: String, fuzzy: Option<&FuzzyOptions>) {
        match fuzzy {
            Some(options) => self.push_fuzzy(&options.term("", &term)),
            None => {
                self.intern_exact(term);
            }
        }
    }

    fn push_fuzzy(&mut self, q: &FuzzyQuery) {
        let term_id = self.alloc_id();
        self.fuzzies.push(FuzzySpec {
            target: q.value.clone(),
            max_edits: resolve_max_edits(q.fuzziness, &q.value),
            prefix_length: q.prefix_length,
            transpositions: q.transpositions,
            term_id,
        });
        self.push_flat(FlatQuery::Pattern(term_id));
    }

    /// Returns `true` if no highlightable terms or patterns were extracted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exact_terms.is_empty()
            && self.prefixes.is_empty()
            && self.wildcards.is_empty()
            && self.regexps.is_empty()
            && self.fuzzies.is_empty()
            && self.phrases.is_empty()
    }

    /// Adds an analyzed phrase: one token is a plain term, more are matched in position.
    fn push_phrase(&mut self, toks: Vec<(String, u32, u32, u32)>, slop: u32) {
        if toks.len() == 1 {
            self.intern_exact(toks[0].0.clone());
        } else if !toks.is_empty() {
            self.push_flat(FlatQuery::Phrase {
                places: places_of(&toks),
                slop,
                prefix: None,
            });
            let first_pos = i64::from(toks[0].1);
            let mut tokens = Vec::with_capacity(toks.len());
            let mut rel_pos = Vec::with_capacity(toks.len());
            for (t, pos, _, _) in toks {
                let _ = self.intern_phrase_term(t.clone());
                tokens.push(t);
                rel_pos.push(i64::from(pos) - first_pos);
            }
            self.phrases.push(PhraseSpec {
                tokens,
                slop,
                rel_pos,
            });
        }
    }

    /// Adds the positive clauses of a `query_string` or `simple_query_string` text: quoted
    /// phrases, wildcard words and plain words; operators and negated clauses add nothing.
    fn push_query_string(
        &mut self,
        text: &str,
        registry: &AnalyzerRegistry,
        analyzer: &str,
        field_ok: &dyn Fn(&str) -> bool,
        fielded: bool,
    ) {
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        let mut negate_next = false;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() || matches!(c, '(' | ')') {
                i += 1;
                continue;
            }
            let mut negated = std::mem::take(&mut negate_next);
            let mut j = i;
            while j < chars.len() && matches!(chars[j], '+' | '-' | '!') {
                negated |= chars[j] != '+';
                j += 1;
            }
            let mut field_target = true;
            if fielded {
                // `name:` before a clause names the field it searches.
                let mut k = j;
                while k < chars.len()
                    && !chars[k].is_whitespace()
                    && !matches!(chars[k], ':' | '"' | '(')
                {
                    k += 1;
                }
                if k < chars.len() && chars[k] == ':' && k > j {
                    let name: String = chars[j..k].iter().collect();
                    field_target = field_ok(&name);
                    j = k + 1;
                }
            }
            if j < chars.len() && chars[j] == '"' {
                let start = j + 1;
                let mut end = start;
                while end < chars.len() && chars[end] != '"' {
                    end += 1;
                }
                let phrase: String = chars[start..end.min(chars.len())].iter().collect();
                i = (end + 1).min(chars.len());
                let mut slop = 0_u32;
                if i < chars.len() && chars[i] == '~' {
                    let mut k = i + 1;
                    while k < chars.len() && chars[k].is_ascii_digit() {
                        k += 1;
                    }
                    slop = chars[i + 1..k]
                        .iter()
                        .collect::<String>()
                        .parse()
                        .unwrap_or(0);
                    i = k;
                }
                if !negated && field_target {
                    self.push_phrase(analyze_to_tokens(registry, analyzer, &phrase), slop);
                }
                continue;
            }
            let start = j;
            while j < chars.len()
                && !chars[j].is_whitespace()
                && !matches!(chars[j], '(' | ')' | '"')
            {
                j += 1;
            }
            i = j.max(i + 1);
            let word: String = chars[start..j].iter().collect();
            let word = word.split(['^', '~']).next().unwrap_or_default();
            if word.is_empty() {
                continue;
            }
            match word {
                "NOT" | "!" => negate_next = true,
                "AND" | "OR" | "&&" | "||" | "|" => {}
                _ if negated || !field_target => {}
                _ if word.contains(['*', '?']) => {
                    let pattern = match registry.get(analyzer) {
                        Some(an) if an.has_multi_term_aware_filter() => {
                            crate::text_normalize::normalize_pattern_with(word, false, |chunk| {
                                an.normalize_term(chunk)
                            })
                        }
                        _ => std::borrow::Cow::Owned(word.to_lowercase()),
                    };
                    if let Ok(dfa) = compile_wildcard(&pattern, false, 10_000) {
                        self.push_wildcard(dfa);
                    }
                }
                _ => {
                    for (tok, _, _, _) in analyze_to_tokens(registry, analyzer, word) {
                        self.intern_exact(tok);
                    }
                }
            }
        }
    }

    /// Adds the tokens of a phrase prefix: all but the last are plain terms, the last a prefix.
    fn push_phrase_prefix(&mut self, mut toks: Vec<(String, u32, u32, u32)>, slop: u32) {
        let Some((prefix, _, _, _)) = toks.pop() else {
            return;
        };
        self.push_flat(FlatQuery::Phrase {
            places: places_of(&toks),
            slop,
            prefix: Some(prefix.clone()),
        });
        self.without_flat(|terms| {
            for (term, _, _, _) in toks {
                terms.intern_exact(term);
            }
            terms.push_prefix(prefix);
        });
    }

    /// Adds the tokens of a boolean prefix. The last token is a prefix, except on a shingle
    /// sub-field, where it stays an exact shingle, and on the root field of a
    /// `search_as_you_type` mapping, where the prefix belongs to its `_index_prefix` sub-field.
    fn push_bool_prefix(
        &mut self,
        toks: Vec<(String, u32, u32, u32)>,
        field_analyzer: &str,
        fuzzy: Option<&FuzzyOptions>,
    ) {
        let kind = analyzer_kind(field_analyzer);
        let count = toks.len();
        for (i, (t, _, _, _)) in toks.into_iter().enumerate() {
            if i + 1 < count || matches!(kind, AnalyzerKind::Shingle(..)) {
                self.push_term(t, fuzzy);
            } else if matches!(kind, AnalyzerKind::Plain(_)) {
                self.push_prefix(t);
            }
        }
    }

    /// Turns the phrases into plain terms: a query on a field the highlighter cannot see
    /// positions of marks every occurrence of the words.
    pub(super) fn flatten_phrases(&mut self) {
        for phrase in std::mem::take(&mut self.phrases) {
            for token in phrase.tokens {
                self.free_terms.insert(token);
            }
        }
    }

    fn intern_exact(&mut self, term: String) -> usize {
        self.push_flat(FlatQuery::Term(term.clone()));
        self.free_terms.insert(term.clone());
        self.intern_phrase_term(term)
    }

    /// Interns a term of a multi-token phrase: it matches only inside a phrase match.
    fn intern_phrase_term(&mut self, term: String) -> usize {
        if let Some(&id) = self.exact_terms.get(&term) {
            return id;
        }
        let id = self.next_term_id;
        self.next_term_id += 1;
        self.exact_terms.insert(term, id);
        id
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_term_id;
        self.next_term_id += 1;
        id
    }

    fn matches_term(&self, term: &str) -> Option<usize> {
        if let Some(&id) = self.exact_terms.get(term) {
            return Some(id);
        }
        self.matches_pattern(term)
    }

    /// `true` when a clause other than a multi-token phrase matches `term` at any position.
    pub(super) fn matches_free_term(&self, term: &str) -> bool {
        self.free_terms.contains(term) || self.matches_pattern(term).is_some()
    }

    /// Returns `(term_id, is_exact)` when a non-phrase clause matches `term`.
    pub(super) fn match_free_term(&self, term: &str) -> Option<(usize, bool)> {
        if self.free_terms.contains(term)
            && let Some(&id) = self.exact_terms.get(term)
        {
            return Some((id, true));
        }
        self.matches_pattern(term).map(|id| (id, false))
    }

    /// Returns the assigned `term_id` for an exact term (including phrase-only terms).
    pub(super) fn match_exact_id(&self, term: &str) -> Option<usize> {
        self.exact_terms.get(term).copied()
    }

    /// Multi-token phrases of the query.
    pub(super) fn phrase_specs(&self) -> &[PhraseSpec] {
        &self.phrases
    }

    fn matches_pattern(&self, term: &str) -> Option<usize> {
        for (prefix, id) in &self.prefixes {
            if term.starts_with(prefix.as_str()) {
                return Some(*id);
            }
        }
        for (dfa, id) in &self.wildcards {
            if dfa.matches(term.as_bytes()) {
                return Some(*id);
            }
        }
        for (dfa, id) in &self.regexps {
            if dfa.matches(term.as_bytes()) {
                return Some(*id);
            }
        }
        for fz in &self.fuzzies {
            if fuzzy_matches(
                &fz.target,
                term,
                fz.max_edits,
                fz.prefix_length,
                fz.transpositions,
            ) {
                return Some(fz.term_id);
            }
        }
        None
    }
}

/// Terms of a phrase by position.
fn places_of(toks: &[(String, u32, u32, u32)]) -> Vec<Vec<String>> {
    toks.chunk_by(|a, b| a.1 == b.1)
        .map(|place| place.iter().map(|t| t.0.clone()).collect())
        .collect()
}

fn fuzzy_matches(
    target: &str,
    candidate: &str,
    max_edits: usize,
    prefix_length: usize,
    transpositions: bool,
) -> bool {
    let target_chars: Vec<char> = target.chars().collect();
    let cand_chars: Vec<char> = candidate.chars().collect();
    if prefix_length > 0
        && (target_chars.len() < prefix_length
            || cand_chars.len() < prefix_length
            || target_chars[..prefix_length] != cand_chars[..prefix_length])
    {
        return false;
    }
    bounded_edit_distance(&target_chars, &cand_chars, max_edits, transpositions).is_some()
}

fn field_matches(clause_field: &str, target_field: &str, require_field_match: bool) -> bool {
    if !require_field_match {
        return true;
    }
    if clause_field == target_field {
        return true;
    }
    parse_field_boost_spec(clause_field).is_ok_and(|p| {
        p.pattern == target_field
            || (p.pattern.contains(['*', '?'])
                && quorix_common::wildcard_match(&p.pattern, target_field))
    })
}

/// Prefix of the name of an analyzer that stands for the root field of a `search_as_you_type`
/// mapping: its prefix queries run on the `_index_prefix` sub-field, so nothing of them
/// belongs to the root field.
const SAYT_ROOT_PREFIX: &str = "\u{1}sayt:";
/// Prefix of the name of the analyzer of a `_<n>gram` sub-field: the shingles of `n` words of
/// the analyzer that follows.
const SHINGLE_PREFIX: &str = "\u{1}shingle:";

/// The name of the analyzer of a `search_as_you_type` root field built on `base`.
#[must_use]
pub fn sayt_root_analyzer(base: &str) -> String {
    format!("{SAYT_ROOT_PREFIX}{base}")
}

/// The name of the analyzer of the `_<size>gram` sub-field of a `search_as_you_type` field.
#[must_use]
pub fn shingle_analyzer(size: usize, base: &str) -> String {
    format!("{SHINGLE_PREFIX}{size}:{base}")
}

pub(super) enum AnalyzerKind<'a> {
    Plain(&'a str),
    SaytRoot(&'a str),
    Shingle(usize, &'a str),
}

pub(super) fn analyzer_kind(name: &str) -> AnalyzerKind<'_> {
    if let Some(rest) = name.strip_prefix(SAYT_ROOT_PREFIX) {
        return AnalyzerKind::SaytRoot(rest);
    }
    if let Some(rest) = name.strip_prefix(SHINGLE_PREFIX)
        && let Some((size, base)) = rest.split_once(':')
        && let Ok(size) = size.parse::<usize>()
    {
        return AnalyzerKind::Shingle(size.max(1), base);
    }
    AnalyzerKind::Plain(name)
}

pub(super) fn analyze_to_tokens(
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> Vec<(String, u32, u32, u32)> {
    match analyzer_kind(analyzer_name) {
        AnalyzerKind::Plain(name) | AnalyzerKind::SaytRoot(name) => {
            analyze_plain(registry, name, text)
        }
        AnalyzerKind::Shingle(size, base) => {
            let tokens = analyze_plain(registry, base, text);
            if tokens.len() < size {
                return Vec::new();
            }
            tokens
                .windows(size)
                .map(|w| {
                    let joined = w.iter().map(|t| t.0.as_str()).collect::<Vec<_>>().join(" ");
                    (joined, w[0].1, w[0].2, w[size - 1].3)
                })
                .collect()
        }
    }
}

fn analyze_plain(
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> Vec<(String, u32, u32, u32)> {
    let analyzer = registry
        .get(analyzer_name)
        .or_else(|| registry.get("standard"));
    let Some(analyzer) = analyzer else {
        return Vec::new();
    };
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut out = Vec::new();
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut pos = 0_u32;
    while let Some(tok) = stream.next_token() {
        pos = pos.saturating_add(tok.pos_inc);
        out.push((tok.text.to_owned(), pos, tok.start_utf16, tok.end_utf16));
    }
    out
}

/// Extracts all highlightable terms and patterns targeting `field` from `query`.
#[must_use]
pub fn extract_query_terms(
    query: &Query,
    field: &str,
    require_field_match: bool,
    registry: &AnalyzerRegistry,
    default_analyzer: &str,
) -> ExtractedQueryTerms {
    let mut out = ExtractedQueryTerms::default();
    extract_query_recursive(
        query,
        field,
        require_field_match,
        registry,
        default_analyzer,
        &mut out,
    );
    out
}

fn extract_query_recursive(
    query: &Query,
    field: &str,
    require_field_match: bool,
    registry: &AnalyzerRegistry,
    default_analyzer: &str,
    out: &mut ExtractedQueryTerms,
) {
    let around = out.boost;
    out.boost *= boost_of(query);
    extract_clause(
        query,
        field,
        require_field_match,
        registry,
        default_analyzer,
        out,
    );
    out.boost = around;
}

/// Boost of a clause; one that has none counts as `1`.
fn boost_of(query: &Query) -> f32 {
    match query {
        Query::Term(q) => q.boost,
        Query::Terms(q) => q.boost,
        Query::TermsSet(q) => q.boost,
        Query::Match(q) => q.boost,
        Query::MultiMatch(q) => q.boost,
        Query::CommonTerms(q) => q.boost,
        Query::MatchPhrase(q) => q.boost,
        Query::MatchPhrasePrefix(q) => q.boost,
        Query::MatchBoolPrefix(q) => q.boost,
        Query::Prefix(q) => q.boost,
        Query::Wildcard(q) => q.boost,
        Query::Regexp(q) => q.boost,
        Query::Fuzzy(q) => q.boost,
        Query::QueryString(q) => q.boost,
        Query::SimpleQueryString(q) => q.boost,
        Query::Bool(q) => q.boost,
        Query::ConstantScore(q) => q.boost,
        Query::Boosting(q) => q.boost,
        Query::DisMax(q) => q.boost,
        Query::FunctionScore(q) => q.boost,
        Query::Nested(q) => q.boost,
        _ => 1.0,
    }
}

fn extract_clause(
    query: &Query,
    field: &str,
    require_field_match: bool,
    registry: &AnalyzerRegistry,
    default_analyzer: &str,
    out: &mut ExtractedQueryTerms,
) {
    match query {
        Query::MatchAll(_)
        | Query::MatchNone(_)
        | Query::Ids(_)
        | Query::Slice(_)
        | Query::Exists(_)
        | Query::Range(_)
        | Query::GeoBoundingBox(_)
        | Query::GeoDistance(_)
        | Query::GeoPolygon(_)
        | Query::GeoGrid(_)
        | Query::GeoShape(_)
        | Query::XyShape(_)
        | Query::Script(_)
        // The features of a model rank; they do not mark text.
        | Query::Sltr(_) => {}
        Query::Term(q) => {
            if field_matches(&q.field, field, require_field_match) {
                out.intern_exact(q.value.as_term_string().into_owned());
            }
        }
        Query::Terms(q) => {
            if field_matches(&q.field, field, require_field_match) {
                for v in &q.values {
                    out.intern_exact(v.as_term_string().into_owned());
                }
            }
        }
        Query::TermsSet(q) => {
            if field_matches(&q.field, field, require_field_match) {
                for v in &q.terms {
                    out.intern_exact(v.clone());
                }
            }
        }
        Query::Match(q) => {
            if field_matches(&q.field, field, require_field_match) {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                for (tok, _, _, _) in analyze_to_tokens(registry, analyzer, &q.query) {
                    out.push_term(tok, q.fuzzy.as_ref());
                }
            }
        }
        Query::MultiMatch(q) => {
            let matches_any = !require_field_match
                || q.fields
                    .iter()
                    .any(|f| field_matches(f, field, require_field_match));
            if matches_any {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                let toks = analyze_to_tokens(registry, analyzer, &q.query);
                match q.query_type {
                    MultiMatchType::Phrase => out.push_phrase(toks, q.slop),
                    MultiMatchType::BoolPrefix => {
                        out.push_bool_prefix(toks, default_analyzer, q.fuzzy.as_ref());
                    }
                    MultiMatchType::PhrasePrefix => out.push_phrase_prefix(toks, q.slop),
                    _ => {
                        for (tok, _, _, _) in toks {
                            out.push_term(tok, q.fuzzy.as_ref());
                        }
                    }
                }
            }
        }
        Query::CombinedFields(q) => {
            let matches_any = !require_field_match
                || q.fields
                    .iter()
                    .any(|f| field_matches(f, field, require_field_match));
            if matches_any {
                out.without_flat(|out| {
                    for (tok, _, _, _) in analyze_to_tokens(registry, default_analyzer, &q.query) {
                        out.intern_exact(tok);
                    }
                });
            }
        }
        Query::CommonTerms(q) => {
            if field_matches(&q.field, field, require_field_match) {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                for (tok, _, _, _) in analyze_to_tokens(registry, analyzer, &q.query) {
                    out.intern_exact(tok);
                }
            }
        }
        Query::MatchPhrase(q) => {
            if field_matches(&q.field, field, require_field_match) {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                let toks = analyze_to_tokens(registry, analyzer, &q.query);
                out.push_phrase(toks, q.slop);
            }
        }
        Query::MatchPhrasePrefix(q) => {
            if field_matches(&q.field, field, require_field_match) {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                out.push_phrase_prefix(analyze_to_tokens(registry, analyzer, &q.query), q.slop);
            }
        }
        Query::MatchBoolPrefix(q) => {
            if field_matches(&q.field, field, require_field_match) {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                let toks = analyze_to_tokens(registry, analyzer, &q.query);
                out.push_bool_prefix(toks, default_analyzer, q.fuzzy.as_ref());
            }
        }
        Query::Prefix(q) => {
            if field_matches(&q.field, field, require_field_match)
                && !matches!(analyzer_kind(default_analyzer), AnalyzerKind::SaytRoot(_))
            {
                out.push_prefix(q.value.clone());
            }
        }
        Query::Wildcard(q) => {
            if field_matches(&q.field, field, require_field_match)
                && let Ok(dfa) =
                    compile_wildcard(&q.value, q.case_insensitive, q.max_determinized_states)
            {
                out.push_wildcard(dfa);
            }
        }
        Query::Regexp(q) => {
            if field_matches(&q.field, field, require_field_match)
                && let Ok(dfa) = compile_regexp(
                    &q.value,
                    q.flags,
                    q.case_insensitive,
                    q.max_determinized_states,
                )
            {
                let id = out.alloc_id();
                out.regexps.push((dfa, id));
                out.push_flat(FlatQuery::Pattern(id));
            }
        }
        Query::Fuzzy(q) => {
            if field_matches(&q.field, field, require_field_match) {
                out.push_fuzzy(q);
            }
        }
        Query::QueryString(q) => {
            let matches_any = !require_field_match
                // Without any field the query searches all of them.
                || (q.default_field.is_none() && q.fields.is_empty())
                || q.default_field
                    .as_deref()
                    .is_some_and(|f| field_matches(f, field, require_field_match))
                || q.fields
                    .iter()
                    .any(|f| field_matches(f, field, require_field_match));
            if matches_any {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                let is_target = |name: &str| field_matches(name, field, require_field_match);
                out.push_query_string(&q.query, registry, analyzer, &is_target, true);
            }
        }
        Query::SimpleQueryString(q) => {
            let matches_any = !require_field_match
                || q.fields.is_empty()
                || q.fields
                    .iter()
                    .any(|f| field_matches(f, field, require_field_match));
            if matches_any {
                let analyzer = q.analyzer.as_deref().unwrap_or(default_analyzer);
                out.push_query_string(&q.query, registry, analyzer, &|_| true, false);
            }
        }
        Query::Bool(b) => {
            for sub in b.must.iter().chain(&b.should).chain(&b.filter) {
                extract_query_recursive(
                    sub,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            }
        }
        Query::ConstantScore(cs) => {
            extract_query_recursive(
                &cs.filter,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        Query::Boosting(b) => {
            extract_query_recursive(
                &b.positive,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        Query::DisMax(dm) => {
            for sub in &dm.queries {
                extract_query_recursive(
                    sub,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            }
        }
        Query::FunctionScore(fs) => {
            extract_query_recursive(
                &fs.query,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        Query::ScriptScore(ss) => {
            out.without_flat(|out| {
                extract_query_recursive(
                    &ss.query,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            });
        }
        Query::Pinned(p) => {
            extract_query_recursive(
                &p.organic,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        Query::Nested(q) => {
            extract_query_recursive(
                &q.query,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        Query::HasChild(q) => {
            extract_query_recursive(
                &q.query,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        Query::HasParent(q) => {
            extract_query_recursive(
                &q.query,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        Query::Hybrid(q) => {
            for sub in &q.queries {
                extract_query_recursive(
                    sub,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            }
        }
        Query::MoreLikeThis(_)
        | Query::DistanceFeature(_)
        | Query::RankFeature(_)
        | Query::RankFeatures(_)
        | Query::NeuralSparse(_)
        | Query::ParentId(_)
        | Query::Knn(_)
        | Query::KnnResolved(_)
        | Query::TermsLookup(_)
        | Query::Neural(_) => {}
        Query::Span(span) => {
            let read = |out: &mut ExtractedQueryTerms| {
                extract_span_recursive(
                    span,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            };
            if is_span_of_a_term(span) {
                read(out);
            } else {
                out.without_flat(read);
            }
        }
        Query::Intervals(iq) => {
            out.without_flat(|out| {
                extract_interval_recursive(
                    &iq.rule,
                    &iq.field,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            });
        }
    }
}

/// Whether a span query is one term, which `fvh` reads; it skips every other span query.
fn is_span_of_a_term(span: &SpanQuery) -> bool {
    match span {
        SpanQuery::Term(_) => true,
        SpanQuery::Near(q) => matches!(q.clauses.as_slice(), [only] if is_span_of_a_term(only)),
        _ => false,
    }
}

fn extract_span_recursive(
    span: &SpanQuery,
    field: &str,
    require_field_match: bool,
    registry: &AnalyzerRegistry,
    default_analyzer: &str,
    out: &mut ExtractedQueryTerms,
) {
    match span {
        SpanQuery::Term(q) => {
            if field_matches(&q.field, field, require_field_match) {
                out.intern_exact(q.value.clone());
            }
        }
        SpanQuery::Near(q) => {
            for clause in &q.clauses {
                extract_span_recursive(
                    clause,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            }
        }
        SpanQuery::Or(q) => {
            for clause in &q.clauses {
                extract_span_recursive(
                    clause,
                    field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            }
        }
        SpanQuery::Not(q) => {
            extract_span_recursive(
                &q.include,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        SpanQuery::First(q) => {
            extract_span_recursive(
                &q.inner,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        SpanQuery::Multi(q) => {
            extract_query_recursive(
                &q.inner,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        SpanQuery::Containing(q) => {
            extract_span_recursive(
                &q.big,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
            extract_span_recursive(
                &q.little,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        SpanQuery::Within(q) => {
            extract_span_recursive(
                &q.little,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
        SpanQuery::FieldMasking(q) => {
            extract_span_recursive(
                &q.inner,
                field,
                require_field_match,
                registry,
                default_analyzer,
                out,
            );
        }
    }
}

fn extract_interval_recursive(
    rule: &IntervalRule,
    parent_field: &str,
    target_field: &str,
    require_field_match: bool,
    registry: &AnalyzerRegistry,
    default_analyzer: &str,
    out: &mut ExtractedQueryTerms,
) {
    match rule {
        IntervalRule::Match(r) => {
            let f = r.use_field.as_deref().unwrap_or(parent_field);
            if field_matches(f, target_field, require_field_match) {
                let analyzer = r.analyzer.as_deref().unwrap_or(default_analyzer);
                for (tok, _, _, _) in analyze_to_tokens(registry, analyzer, &r.query) {
                    out.intern_exact(tok);
                }
            }
        }
        IntervalRule::Prefix(r) => {
            let f = r.use_field.as_deref().unwrap_or(parent_field);
            if field_matches(f, target_field, require_field_match) {
                let id = out.alloc_id();
                out.prefixes.push((r.prefix.clone(), id));
            }
        }
        IntervalRule::Wildcard(r) => {
            let f = r.use_field.as_deref().unwrap_or(parent_field);
            if field_matches(f, target_field, require_field_match)
                && let Ok(dfa) = compile_wildcard(&r.pattern, false, 10_000)
            {
                let id = out.alloc_id();
                out.wildcards.push((dfa, id));
            }
        }
        IntervalRule::Fuzzy(r) => {
            let f = r.use_field.as_deref().unwrap_or(parent_field);
            if field_matches(f, target_field, require_field_match) {
                let max_edits = resolve_max_edits(r.fuzziness, &r.term);
                let id = out.alloc_id();
                out.fuzzies.push(FuzzySpec {
                    target: r.term.clone(),
                    max_edits,
                    prefix_length: r.prefix_length,
                    transpositions: r.transpositions,
                    term_id: id,
                });
            }
        }
        IntervalRule::Regexp(r) => {
            let f = r.use_field.as_deref().unwrap_or(parent_field);
            if field_matches(f, target_field, require_field_match)
                && let Ok(dfa) = crate::automaton::compile_regexp(
                    &r.pattern,
                    r.flags,
                    r.case_insensitive,
                    10_000,
                )
            {
                let id = out.alloc_id();
                out.wildcards.push((dfa, id));
            }
        }
        IntervalRule::AllOf(r) => {
            for child in &r.intervals {
                extract_interval_recursive(
                    child,
                    parent_field,
                    target_field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            }
        }
        IntervalRule::AnyOf(r) => {
            for child in &r.intervals {
                extract_interval_recursive(
                    child,
                    parent_field,
                    target_field,
                    require_field_match,
                    registry,
                    default_analyzer,
                    out,
                );
            }
        }
    }
}

fn resolve_max_edits(fuzziness: Fuzziness, term: &str) -> usize {
    match fuzziness {
        Fuzziness::EditDistance(d) => d,
        Fuzziness::Auto { low, high } => {
            let len = term.chars().count();
            if len < low {
                0
            } else if len < high {
                1
            } else {
                2
            }
        }
    }
}

/// Attempts the fast path reading UTF-16 offsets from Section 3 (`POSITIONS_OFFSETS`).
///
/// Returns `Ok(Some(spans))` if the field is indexed with `IndexOptions::Offsets` and Section 3
/// is accessible, or `Ok(None)` when the caller should fall back to on-the-fly re-analysis.
pub fn extract_spans_from_positions_offsets(
    seg: &dyn SegmentReader,
    doc_id: u32,
    field: &str,
    text: &str,
    extracted: &ExtractedQueryTerms,
    sec: &SecurityContext,
) -> QuorixResult<Option<Vec<HighlightSpan>>> {
    let Some(fid) = seg.field_id_by_name(field, sec) else {
        return Ok(None);
    };
    let Some(info) = seg.field_info(fid, sec) else {
        return Ok(None);
    };
    if !info.has_offsets {
        return Ok(None);
    }
    let Some(pos_view) = seg.try_positions_offsets(fid, sec)? else {
        return Ok(None);
    };
    let Some(dict) = seg.term_dict(fid, sec) else {
        return Ok(None);
    };

    let has_mtq = !extracted.prefixes.is_empty()
        || !extracted.wildcards.is_empty()
        || !extracted.regexps.is_empty()
        || !extracted.fuzzies.is_empty();
    let mut raw: Vec<(u32, u32, usize, String)> = Vec::new();
    let mut occs: Vec<PositionOccurrence> = Vec::new();
    let mut seen_terms: HashSet<String> = HashSet::new();

    // 1. Direct seeks for exact terms (O(log N) / FST fast path).
    for (term, &term_id) in &extracted.exact_terms {
        let Some(meta) = dict.seek_exact(term.as_bytes())? else {
            continue;
        };
        let mut reader = pos_view.open_term(&meta)?;
        if reader.read_doc_occurrences(doc_id, &mut occs)? {
            for occ in &occs {
                if let (Some(s_u16), Some(e_u16)) = (occ.start_utf16, occ.end_utf16)
                    && e_u16 > s_u16
                {
                    raw.push((s_u16, e_u16, term_id, term.clone()));
                }
            }
        }
        if has_mtq {
            seen_terms.insert(term.clone());
        }
    }

    // 2. Scan prefixes / wildcards / regexps / fuzzies if present.
    if has_mtq {
        let mut iter = dict.iter_all();
        while let Some((term_bytes, meta)) = iter.next_ref()? {
            let Ok(term_str) = std::str::from_utf8(term_bytes) else {
                continue;
            };
            if seen_terms.contains(term_str) {
                continue;
            }
            let Some(term_id) = extracted.matches_term(term_str) else {
                continue;
            };
            let mut reader = pos_view.open_term(&meta)?;
            if reader.read_doc_occurrences(doc_id, &mut occs)? {
                for occ in &occs {
                    if let (Some(s_u16), Some(e_u16)) = (occ.start_utf16, occ.end_utf16)
                        && e_u16 > s_u16
                    {
                        raw.push((s_u16, e_u16, term_id, term_str.to_owned()));
                    }
                }
            }
        }
    }

    raw.sort_by_key(|&(s_u16, e_u16, term_id, _)| (s_u16, e_u16, term_id));
    let mut cursor = Utf16Cursor::new(text);
    let mut spans = Vec::with_capacity(raw.len());
    for (s_u16, e_u16, term_id, term) in raw {
        if let Some((s_b, e_b)) = cursor.span_to_byte_range(s_u16, e_u16) {
            spans.push(HighlightSpan {
                start_utf16: s_u16,
                end_utf16: e_u16,
                start_byte: s_b,
                end_byte: e_b,
                term_id,
                term,
                weight: 1.0,
            });
        }
    }
    spans.sort_by_key(|s| (s.start_byte, s.end_byte, s.term_id));
    Ok(Some(spans))
}

/// Fallback path: streams `text` through `AnalyzerRegistry`, allocates only for matching tokens,
/// and converts UTF-16 match spans to UTF-8 byte ranges in one forward pass.
#[must_use]
pub fn extract_spans_by_reanalysis(
    text: &str,
    extracted: &ExtractedQueryTerms,
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
) -> Vec<HighlightSpan> {
    extract_spans_multi(text, &[extracted], registry, analyzer_name, None)
}

/// Analyzes `text` once for all query term sets sharing `analyzer_name`, verifies phrase clauses
/// in the same pass, and stops early at `max_offset` when set.
pub(super) fn extract_spans_multi(
    text: &str,
    queries: &[&ExtractedQueryTerms],
    registry: &AnalyzerRegistry,
    analyzer_name: &str,
    max_offset: Option<usize>,
) -> Vec<HighlightSpan> {
    if queries.is_empty() {
        return Vec::new();
    }
    let any_phrases = queries.iter().any(|q| !q.phrase_specs().is_empty());
    let phrase_terms: HashSet<&str> = if any_phrases {
        queries
            .iter()
            .flat_map(|q| q.phrase_specs().iter())
            .flat_map(|p| p.tokens.iter().map(String::as_str))
            .collect()
    } else {
        HashSet::new()
    };

    let mut raw: Vec<(u32, u32, usize, String, i64, usize)> = Vec::new();
    let mut phrase_tokens: Vec<super::plain::PhraseTok> = Vec::new();
    match analyzer_kind(analyzer_name) {
        AnalyzerKind::Plain(name) | AnalyzerKind::SaytRoot(name) => {
            let Some(analyzer) = registry.get(name).or_else(|| registry.get("standard")) else {
                return Vec::new();
            };
            let buf_cap = if analyzer.char_filter_count() > 0 || analyzer.has_stream_filter() {
                text.len()
            } else {
                64
            };
            let mut scratch = AnalysisScratch::with_capacity(
                buf_cap,
                16,
                analyzer.char_filter_count(),
                analyzer.token_filter_count(),
            );
            let mut stream = analyzer.pipeline(text, &mut scratch);
            let mut prev_pos = 0_i64;
            while let Some(tok) = stream.next_token() {
                if let Some(limit) = max_offset
                    && tok.start_utf16 as usize > limit
                {
                    break;
                }
                let abs_pos = prev_pos + i64::from(tok.pos_inc);
                prev_pos = abs_pos;
                let pos = abs_pos - 1;
                if tok.end_utf16 > tok.start_utf16 {
                    if any_phrases && phrase_terms.contains(tok.text) {
                        phrase_tokens.push(super::plain::PhraseTok {
                            term: tok.text.to_owned(),
                            pos,
                            start_u16: tok.start_utf16 as usize,
                        });
                    }
                    for (q_idx, q) in queries.iter().enumerate() {
                        if let Some(term_id) = q.matches_term(tok.text) {
                            raw.push((
                                tok.start_utf16,
                                tok.end_utf16,
                                term_id,
                                tok.text.to_owned(),
                                pos,
                                q_idx,
                            ));
                        }
                    }
                }
            }
        }
        AnalyzerKind::Shingle(size, base) => {
            let Some(analyzer) = registry.get(base).or_else(|| registry.get("standard")) else {
                return Vec::new();
            };
            let buf_cap = if analyzer.char_filter_count() > 0 || analyzer.has_stream_filter() {
                text.len()
            } else {
                64
            };
            let mut scratch = AnalysisScratch::with_capacity(
                buf_cap,
                16,
                analyzer.char_filter_count(),
                analyzer.token_filter_count(),
            );
            let mut stream = analyzer.pipeline(text, &mut scratch);
            let mut window: VecDeque<(String, u32, u32, i64)> = VecDeque::with_capacity(size);
            let mut joined = String::new();
            let mut prev_pos = 0_i64;
            while let Some(tok) = stream.next_token() {
                if let Some(limit) = max_offset
                    && tok.start_utf16 as usize > limit
                    && window.front().is_none_or(|w| w.1 as usize > limit)
                {
                    break;
                }
                let abs_pos = prev_pos + i64::from(tok.pos_inc);
                prev_pos = abs_pos;
                let pos = abs_pos - 1;
                if any_phrases && tok.end_utf16 > tok.start_utf16 && phrase_terms.contains(tok.text)
                {
                    phrase_tokens.push(super::plain::PhraseTok {
                        term: tok.text.to_owned(),
                        pos,
                        start_u16: tok.start_utf16 as usize,
                    });
                }
                if window.len() == size {
                    window.pop_front();
                }
                window.push_back((tok.text.to_owned(), tok.start_utf16, tok.end_utf16, pos));
                if window.len() == size {
                    let start_u16 = window[0].1;
                    let end_u16 = window[size - 1].2;
                    let start_pos = window[0].3;
                    if end_u16 > start_u16 && max_offset.is_none_or(|l| start_u16 as usize <= l) {
                        joined.clear();
                        for (idx, (t, _, _, _)) in window.iter().enumerate() {
                            if idx > 0 {
                                joined.push(' ');
                            }
                            joined.push_str(t);
                        }
                        for (q_idx, q) in queries.iter().enumerate() {
                            if let Some(term_id) = q.matches_term(&joined) {
                                raw.push((
                                    start_u16,
                                    end_u16,
                                    term_id,
                                    joined.clone(),
                                    start_pos,
                                    q_idx,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    if raw.is_empty() {
        return Vec::new();
    }
    if any_phrases {
        type PhraseRanges = std::collections::HashMap<String, Vec<(i64, i64)>>;
        let ranges_per_query: Vec<Option<PhraseRanges>> = queries
            .iter()
            .map(|q| {
                (!q.phrase_specs().is_empty())
                    .then(|| super::plain::phrase_ranges_from_positions(q, &phrase_tokens))
            })
            .collect();
        raw.retain(|(_, _, _, term, pos, q_idx)| {
            let q = queries[*q_idx];
            if q.phrase_specs().is_empty() || q.matches_free_term(term) {
                return true;
            }
            ranges_per_query[*q_idx]
                .as_ref()
                .and_then(|map| map.get(term.as_str()))
                .is_some_and(|spans| spans.iter().any(|&(a, b)| a <= *pos && *pos <= b))
        });
        if raw.is_empty() {
            return Vec::new();
        }
    }
    raw.sort_by_key(|&(s_u16, e_u16, term_id, _, _, _)| (s_u16, e_u16, term_id));
    let mut cursor = Utf16Cursor::new(text);
    let mut spans = Vec::with_capacity(raw.len());
    for (start_u16, end_u16, term_id, term, _, _) in raw {
        if let Some((start_byte, end_byte)) = cursor.span_to_byte_range(start_u16, end_u16) {
            spans.push(HighlightSpan {
                start_utf16: start_u16,
                end_utf16: end_u16,
                start_byte,
                end_byte,
                term_id,
                term,
                weight: 1.0,
            });
        }
    }
    spans.sort_by_key(|s| (s.start_byte, s.end_byte, s.term_id));
    spans
}

#[cfg(test)]
mod tr_highlight_tests {
    use std::sync::Arc;

    use quorix_analysis::{Analyzer, AnalyzerRegistry, IcuLowercaseFilter, StandardTokenizer};

    use super::*;
    use crate::dsl::parse_query_dsl;

    #[test]
    fn query_string_wildcard_highlight_uses_turkish_analyzer() {
        let mut reg = AnalyzerRegistry::with_builtins();
        let tr = Analyzer::builder(StandardTokenizer::new())
            .token_filter(IcuLowercaseFilter::turkish())
            .build();
        reg.register_analyzer("tr_custom", Arc::new(tr));
        let q = parse_query_dsl(r#"{"query_string":{"default_field":"f","query":"İST*"}}"#)
            .expect("parse");
        let extracted = extract_query_terms(&q, "f", true, &reg, "tr_custom");
        assert!(extracted.matches_free_term("istanbul"));
        assert!(!extracted.matches_free_term("i\u{0307}stanbul"));
    }
}
