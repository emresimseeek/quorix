//! Evaluation of `intervals` queries on a segment.
//!
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext`, so tombstones
//! (`.del`), DLS and FLS are enforced fail-closed at the storage boundary.
//!
//! The rules of a query become the sources of [`crate::interval_source`], which follow Lucene. A
//! first pass finds the documents that have the needed terms, a second one reads their positions.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use hashbrown::HashMap as FastHashMap;
use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream};
use quorix_common::{
    CancellationToken, CircuitBreakerRegistry, FieldId, MemoryReservation, QuorixError,
    QuorixResult, SecurityContext,
};
use quorix_index::{PositionOccurrence, ScopedPositionsReader, SegmentReader, TermMeta};

use crate::automaton::{
    DEFAULT_FUZZY_MAX_EXPANSIONS, DEFAULT_MAX_DETERMINIZED_STATES, RequestBytesGuard,
    compile_regexp, compile_wildcard, expand_fuzzy_terms_with_cancel,
    expand_fuzzy_terms_with_cancel_and_breakers,
};
use crate::batch::{ScoreBuffer, SelectionMask};
use crate::dsl::{
    IntervalFilter, IntervalFuzzyRule, IntervalMatchRule, IntervalPrefixRule, IntervalRegexpRule,
    IntervalRule, IntervalWildcardRule, IntervalsQuery,
};
use crate::exec::QueryExecutionStats;
use crate::interval_source::{
    self as source, DocSource, Relation, Source, SourceRef, frequency, min_extent, walk,
};
use crate::phrase::{analyze_phrase_tokens, expand_prefix_terms_with_cancel};
use crate::script_exec::{CompiledSearchScript, ScriptParam, ScriptValue};
use quorix_painless::ScriptContext;

/// Default Lucene 10 saturating interval scoring parameter.
pub const DEFAULT_INTERVAL_K1: f32 = 1.0;

/// Default expansion cap for `prefix` / `wildcard` / `regexp` interval leaves matching
/// OpenSearch 3.10.1 (`128`).
const DEFAULT_INTERVAL_MAX_EXPANSIONS: usize = 128;

#[cfg(test)]
static TEST_INTERVAL_SCRIPT_COMPILES: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn reset_test_interval_script_compiles() {
    TEST_INTERVAL_SCRIPT_COMPILES.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn test_interval_script_compiles() -> usize {
    TEST_INTERVAL_SCRIPT_COMPILES.load(Ordering::Relaxed)
}

fn interval_too_many_terms(pattern: &str, limit: usize) -> QuorixError {
    QuorixError::IllegalState {
        reason: format!("Automaton [{pattern}] expanded to too many terms (limit {limit})"),
    }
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

/// Upper bound on `unordered_no_overlap` clauses: every clause doubles the number of sources.
const MAX_NO_OVERLAP_CHILDREN: usize = 8;

/// Upper bound on the ways through a token graph, as for the clauses of a query.
const MAX_GRAPH_PATHS: usize = 1_024;

/// The terms behind one leaf of the source tree.
struct Leaf {
    field: Option<FieldId>,
    metas: Vec<TermMeta>,
}

/// Script of an interval `script` filter, compiled once per window.
struct ScriptFilter {
    script: RefCell<CompiledSearchScript>,
    error: RefCell<Option<QuorixError>>,
}

impl ScriptFilter {
    fn accepts(&self, start: i32, end: i32, gaps: i32) -> bool {
        if self.error.borrow().is_some() {
            return false;
        }
        let interval = ScriptParam::Object(BTreeMap::from([
            ("start".to_owned(), ScriptParam::Int(i64::from(start))),
            ("end".to_owned(), ScriptParam::Int(i64::from(end))),
            ("gaps".to_owned(), ScriptParam::Int(i64::from(gaps))),
        ]));
        let verdict = self
            .script
            .borrow_mut()
            .eval_with_params(&[("interval".to_owned(), interval)], None);
        let error = match verdict {
            Ok(ScriptValue::Bool(keep)) => return keep,
            Ok(_) => QuorixError::IllegalArgument {
                reason: "interval filter script must return a boolean".to_owned(),
            },
            Err(error) => error,
        };
        *self.error.borrow_mut() = Some(error);
        false
    }
}

/// How the clauses of a `match` or `all_of` rule follow each other.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Ordered,
    Unordered,
    UnorderedNoOverlap,
}

impl Mode {
    fn new(ordered: bool, no_overlap: bool) -> Self {
        match (ordered, no_overlap) {
            (true, _) => Self::Ordered,
            (false, true) => Self::UnorderedNoOverlap,
            (false, false) => Self::Unordered,
        }
    }
}

/// `IntervalBuilder.combineSources` of OpenSearch.
fn combine(mut sources: Vec<SourceRef>, max_gaps: i32, mode: Mode) -> QuorixResult<SourceRef> {
    if sources.len() < 2 {
        return Ok(sources.pop().unwrap_or_else(|| Rc::new(Source::Nothing)));
    }
    if max_gaps == 0 && mode == Mode::Ordered {
        return source::phrase(sources);
    }
    let limit = |inner: SourceRef| {
        if max_gaps == -1 {
            Ok(inner)
        } else {
            source::max_gaps(max_gaps, &inner)
        }
    };
    let inner = match mode {
        Mode::Ordered => source::ordered(sources),
        Mode::Unordered => source::unordered(sources),
        Mode::UnorderedNoOverlap => {
            if sources.len() > MAX_NO_OVERLAP_CHILDREN {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "unordered_no_overlap supports at most {MAX_NO_OVERLAP_CHILDREN} clauses"
                    ),
                });
            }
            let mut rest = sources.into_iter();
            let mut inner = rest.next().unwrap_or_else(|| Rc::new(Source::Nothing));
            for (at, next) in rest.enumerate() {
                if at > 0 {
                    inner = limit(inner)?;
                }
                inner = source::unordered_no_overlap(inner, next);
            }
            inner
        }
    };
    limit(inner)
}

/// One token of an analyzed text as an edge between two positions.
struct Edge {
    from: u32,
    to: u32,
    term: String,
}

/// The tokens of `text` with their positions, counted from the start of the text.
fn analyze_edges(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<Vec<Edge>> {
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
    let mut edges = Vec::new();
    let mut position = -1_i64;
    while let Some(token) = stream.next_token() {
        position += i64::from(token.pos_inc);
        let from = u32::try_from(position.max(0)).unwrap_or(u32::MAX);
        edges.push(Edge {
            from,
            to: from.saturating_add(token.pos_len.max(1)),
            term: token.text.to_owned(),
        });
    }
    Ok(edges)
}

/// Pre-expanded term metadata for interval `prefix` / `wildcard` / `regexp` / `fuzzy` rules in
/// one segment, keyed by rule pointer address.
pub(crate) type PreexpandedIntervalTerms = FastHashMap<usize, Vec<TermMeta>>;

/// Expands all `prefix`, `wildcard`, `regexp`, and `fuzzy` rules of `q` once for `segment` so
/// window evaluation never re-walks the term dictionary per 1024-doc batch.
///
/// Memory for the retained [`TermMeta`] lists is reserved incrementally against
/// [`quorix_common::BreakerKind::Request`] and returned with the map so it is released on drop.
pub(crate) fn preexpand_interval_rules(
    q: &IntervalsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<(PreexpandedIntervalTerms, Option<MemoryReservation>)> {
    let mut out = PreexpandedIntervalTerms::new();
    let mut guard = RequestBytesGuard::new(breakers);
    let visit = |rule: &IntervalRule,
                 out: &mut PreexpandedIntervalTerms,
                 guard: &mut RequestBytesGuard<'_>|
     -> QuorixResult<()> {
        #[allow(clippy::too_many_arguments)]
        fn walk_rule(
            rule: &IntervalRule,
            default_field: &str,
            segment: &dyn SegmentReader,
            sec: &SecurityContext,
            analyzers: &AnalyzerRegistry,
            cancel: Option<&CancellationToken>,
            out: &mut PreexpandedIntervalTerms,
            guard: &mut RequestBytesGuard<'_>,
        ) -> QuorixResult<()> {
            match rule {
                IntervalRule::Match(r) => {
                    if let Some(f) = r.filter.as_deref().and_then(IntervalFilter::rule) {
                        walk_rule(
                            f,
                            default_field,
                            segment,
                            sec,
                            analyzers,
                            cancel,
                            out,
                            guard,
                        )?;
                    }
                }
                IntervalRule::AllOf(r) => {
                    for child in &r.intervals {
                        walk_rule(
                            child,
                            default_field,
                            segment,
                            sec,
                            analyzers,
                            cancel,
                            out,
                            guard,
                        )?;
                    }
                    if let Some(f) = r.filter.as_deref().and_then(IntervalFilter::rule) {
                        walk_rule(
                            f,
                            default_field,
                            segment,
                            sec,
                            analyzers,
                            cancel,
                            out,
                            guard,
                        )?;
                    }
                }
                IntervalRule::AnyOf(r) => {
                    for child in &r.intervals {
                        walk_rule(
                            child,
                            default_field,
                            segment,
                            sec,
                            analyzers,
                            cancel,
                            out,
                            guard,
                        )?;
                    }
                    if let Some(f) = r.filter.as_deref().and_then(IntervalFilter::rule) {
                        walk_rule(
                            f,
                            default_field,
                            segment,
                            sec,
                            analyzers,
                            cancel,
                            out,
                            guard,
                        )?;
                    }
                }
                IntervalRule::Prefix(r) => {
                    let field = r.use_field.as_deref().unwrap_or(default_field);
                    if let Some(id) = segment.field_id_by_name(field, sec)
                        && let Some(dict) = segment.term_dict(id, sec)
                    {
                        let prefix = single_term(&r.prefix, r.analyzer.as_deref(), analyzers)?;
                        let cap = DEFAULT_INTERVAL_MAX_EXPANSIONS;
                        let terms = expand_prefix_terms_with_cancel(
                            &dict,
                            prefix.as_bytes(),
                            cap + 1,
                            cancel,
                        )?;
                        if terms.len() > cap {
                            return Err(interval_too_many_terms(&format!("{prefix}*"), cap));
                        }
                        guard.grow((terms.len() * std::mem::size_of::<TermMeta>()) as u64)?;
                        out.insert(
                            std::ptr::from_ref(r).addr(),
                            terms.into_iter().map(|(_, m)| m).collect(),
                        );
                    }
                }
                IntervalRule::Wildcard(r) => {
                    let field = r.use_field.as_deref().unwrap_or(default_field);
                    if let Some(id) = segment.field_id_by_name(field, sec)
                        && let Some(dict) = segment.term_dict(id, sec)
                    {
                        let dfa =
                            compile_wildcard(&r.pattern, false, DEFAULT_MAX_DETERMINIZED_STATES)?;
                        let cap = DEFAULT_INTERVAL_MAX_EXPANSIONS;
                        let mut metas = Vec::new();
                        dfa.intersect_term_dict_stream_with_cancel(
                            &dict,
                            Some(cap + 1),
                            cancel,
                            |_, m| {
                                if metas.len() >= cap {
                                    return Err(interval_too_many_terms(&r.pattern, cap));
                                }
                                guard.grow(std::mem::size_of::<TermMeta>() as u64)?;
                                metas.push(m);
                                Ok(true)
                            },
                        )?;
                        out.insert(std::ptr::from_ref(r).addr(), metas);
                    }
                }
                IntervalRule::Regexp(r) => {
                    let field = r.use_field.as_deref().unwrap_or(default_field);
                    if let Some(id) = segment.field_id_by_name(field, sec)
                        && let Some(dict) = segment.term_dict(id, sec)
                    {
                        let dfa = compile_regexp(
                            &r.pattern,
                            r.flags,
                            r.case_insensitive,
                            DEFAULT_MAX_DETERMINIZED_STATES,
                        )?;
                        let cap = r.max_expansions.unwrap_or(DEFAULT_INTERVAL_MAX_EXPANSIONS);
                        let mut metas = Vec::new();
                        dfa.intersect_term_dict_stream_with_cancel(
                            &dict,
                            Some(cap + 1),
                            cancel,
                            |_, m| {
                                if metas.len() >= cap {
                                    return Err(interval_too_many_terms(&r.pattern, cap));
                                }
                                guard.grow(std::mem::size_of::<TermMeta>() as u64)?;
                                metas.push(m);
                                Ok(true)
                            },
                        )?;
                        out.insert(std::ptr::from_ref(r).addr(), metas);
                    }
                }
                IntervalRule::Fuzzy(r) => {
                    let field = r.use_field.as_deref().unwrap_or(default_field);
                    if let Some(id) = segment.field_id_by_name(field, sec)
                        && let Some(dict) = segment.term_dict(id, sec)
                    {
                        let term = single_term(&r.term, r.analyzer.as_deref(), analyzers)?;
                        let (terms, fuzzy_res) = expand_fuzzy_terms_with_cancel_and_breakers(
                            &dict,
                            &term,
                            r.fuzziness,
                            r.prefix_length,
                            DEFAULT_FUZZY_MAX_EXPANSIONS,
                            r.transpositions,
                            cancel,
                            guard.breakers(),
                        )?;
                        drop(fuzzy_res);
                        guard.grow((terms.len() * std::mem::size_of::<TermMeta>()) as u64)?;
                        out.insert(
                            std::ptr::from_ref(r).addr(),
                            terms.into_iter().map(|t| t.meta).collect(),
                        );
                    }
                }
            }
            Ok(())
        }
        walk_rule(rule, &q.field, segment, sec, analyzers, cancel, out, guard)
    };
    require_positions(&q.field, segment, sec)?;
    visit(&q.rule, &mut out, &mut guard)?;
    Ok((out, guard.into_reservation()))
}

/// Builds the source tree of a query for one segment.
struct Binder<'a> {
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    analyzers: &'a AnalyzerRegistry,
    default_field: &'a str,
    leaves: Vec<Leaf>,
    /// Number of the leaf for a field, a kind of rule and its text: equal clauses are one leaf.
    known: HashMap<(String, String), usize>,
    scripts: Vec<(Option<usize>, Rc<ScriptFilter>)>,
    script_cache: Option<&'a mut FastHashMap<usize, CompiledSearchScript>>,
    preexpanded: Option<&'a PreexpandedIntervalTerms>,
    cancel: Option<&'a CancellationToken>,
}

impl Binder<'_> {
    fn leaf(
        &mut self,
        field: &str,
        key: String,
        find: impl FnOnce(&Self, FieldId) -> QuorixResult<Vec<TermMeta>>,
    ) -> QuorixResult<SourceRef> {
        let key = (field.to_owned(), key);
        if let Some(leaf) = self.known.get(&key) {
            return Ok(Rc::new(Source::Leaf(*leaf)));
        }
        let id = self.segment.field_id_by_name(field, self.sec);
        let metas = match id {
            Some(id) => find(self, id)?,
            None => Vec::new(),
        };
        let leaf = self.leaves.len();
        self.leaves.push(Leaf { field: id, metas });
        self.known.insert(key, leaf);
        Ok(Rc::new(Source::Leaf(leaf)))
    }

    fn term(&mut self, field: &str, term: &str) -> QuorixResult<SourceRef> {
        self.leaf(field, format!("term {term}"), |this, id| {
            let Some(dict) = this.segment.term_dict(id, this.sec) else {
                return Ok(Vec::new());
            };
            Ok(dict.seek_exact(term.as_bytes())?.into_iter().collect())
        })
    }

    fn rule(&mut self, rule: &IntervalRule) -> QuorixResult<SourceRef> {
        match rule {
            IntervalRule::Match(r) => self.match_rule(r),
            IntervalRule::Prefix(r) => self.prefix(r),
            IntervalRule::Wildcard(r) => self.wildcard(r),
            IntervalRule::Fuzzy(r) => self.fuzzy(r),
            IntervalRule::Regexp(r) => self.regexp(r),
            IntervalRule::AllOf(r) => {
                let clauses = self.rules(&r.intervals)?;
                let combined = combine(clauses, r.max_gaps, Mode::new(r.ordered, r.no_overlap))?;
                self.filter(combined, r.filter.as_deref())
            }
            IntervalRule::AnyOf(r) => {
                let clauses = self.rules(&r.intervals)?;
                self.filter(source::or(clauses), r.filter.as_deref())
            }
        }
    }

    fn rules(&mut self, rules: &[IntervalRule]) -> QuorixResult<Vec<SourceRef>> {
        rules.iter().map(|r| self.rule(r)).collect()
    }

    /// The field of a leaf rule, checked when the rule names its own.
    fn field<'f>(&self, use_field: Option<&'f str>) -> QuorixResult<&'f str>
    where
        Self: 'f,
    {
        match use_field {
            Some(field) => {
                require_positions(field, self.segment, self.sec)?;
                Ok(field)
            }
            None => Ok(self.default_field),
        }
    }

    fn match_rule(&mut self, r: &IntervalMatchRule) -> QuorixResult<SourceRef> {
        let field = self.field(r.use_field.as_deref())?.to_owned();
        let analyzer =
            resolve_analyzer_owned(r.analyzer.as_deref(), &field, self.segment, self.sec);
        let edges = analyze_edges(self.analyzers, &analyzer, &r.query)?;
        let matched = if let [only] = edges.as_slice() {
            self.term(&field, &only.term)?
        } else {
            let clauses = self.clauses(&field, &edges)?;
            combine(clauses, r.max_gaps, Mode::new(r.ordered, r.no_overlap))?
        };
        self.filter(matched, r.filter.as_deref())
    }

    /// One clause per position; words that stand for the same place become alternatives, and a
    /// hole that a removed word leaves is added to the next clause.
    fn clauses(&mut self, field: &str, edges: &[Edge]) -> QuorixResult<Vec<SourceRef>> {
        let mut clauses = Vec::new();
        let mut at = 0;
        let mut position = 0;
        while let Some(first) = edges.get(at) {
            let start = first.from;
            let mut end = first.to;
            let mut next = at + 1;
            while let Some(edge) = edges.get(next)
                && (edge.from < end)
            {
                end = end.max(edge.to);
                next += 1;
            }
            let block = &edges[at..next];
            let clause = if let [only] = block {
                self.term(field, &only.term)?
            } else {
                let mut paths = Vec::new();
                self.paths(field, block, start, end, &mut Vec::new(), &mut paths)?;
                source::or(paths)
            };
            clauses.push(widen(clause, start - position.min(start)));
            position = end;
            at = next;
        }
        Ok(clauses)
    }

    /// Collects every way through `block` from `from` to `end` as a phrase.
    fn paths(
        &mut self,
        field: &str,
        block: &[Edge],
        from: u32,
        end: u32,
        path: &mut Vec<SourceRef>,
        out: &mut Vec<SourceRef>,
    ) -> QuorixResult<()> {
        // The next position with a token; positions without one are holes.
        let next = block.iter().map(|e| e.from).filter(|p| *p >= from).min();
        let Some(next) = next.filter(|_| from < end) else {
            if out.len() >= MAX_GRAPH_PATHS {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("maxClauseCount is set to {MAX_GRAPH_PATHS}"),
                    },
                ));
            }
            out.push(source::phrase(path.clone())?);
            return Ok(());
        };
        for edge in block.iter().filter(|e| e.from == next) {
            let term = self.term(field, &edge.term)?;
            path.push(widen(term, next - from));
            self.paths(field, block, edge.to, end, path, out)?;
            path.pop();
        }
        Ok(())
    }

    fn prefix(&mut self, r: &IntervalPrefixRule) -> QuorixResult<SourceRef> {
        let field = self.field(r.use_field.as_deref())?.to_owned();
        let addr = std::ptr::from_ref(r).addr();
        let pre = self.preexpanded.and_then(|m| m.get(&addr)).cloned();
        let prefix = single_term(&r.prefix, r.analyzer.as_deref(), self.analyzers)?;
        self.leaf(&field, format!("prefix {prefix}"), |this, id| {
            if let Some(metas) = pre {
                return Ok(metas);
            }
            let Some(dict) = this.segment.term_dict(id, this.sec) else {
                return Ok(Vec::new());
            };
            let terms = expand_prefix_terms_with_cancel(
                &dict,
                prefix.as_bytes(),
                DEFAULT_INTERVAL_MAX_EXPANSIONS,
                this.cancel,
            )?;
            Ok(terms.into_iter().map(|(_, meta)| meta).collect())
        })
    }

    fn wildcard(&mut self, r: &IntervalWildcardRule) -> QuorixResult<SourceRef> {
        let field = self.field(r.use_field.as_deref())?.to_owned();
        let addr = std::ptr::from_ref(r).addr();
        let pre = self.preexpanded.and_then(|m| m.get(&addr)).cloned();
        self.leaf(&field, format!("wildcard {}", r.pattern), |this, id| {
            if let Some(metas) = pre {
                return Ok(metas);
            }
            let Some(dict) = this.segment.term_dict(id, this.sec) else {
                return Ok(Vec::new());
            };
            let dfa = compile_wildcard(&r.pattern, false, DEFAULT_MAX_DETERMINIZED_STATES)?;
            let terms = dfa.intersect_term_dict_with_cancel(
                &dict,
                Some(DEFAULT_INTERVAL_MAX_EXPANSIONS),
                this.cancel,
            )?;
            Ok(terms.into_iter().map(|(_, meta)| meta).collect())
        })
    }

    fn regexp(&mut self, r: &IntervalRegexpRule) -> QuorixResult<SourceRef> {
        let field = r.use_field.as_deref().unwrap_or(self.default_field);
        let addr = std::ptr::from_ref(r).addr();
        let pre = self.preexpanded.and_then(|m| m.get(&addr)).cloned();
        let key = format!(
            "regexp {:?} {} {:?} {}",
            r.flags, r.case_insensitive, r.max_expansions, r.pattern
        );
        self.leaf(field, key, |this, id| {
            if let Some(metas) = pre {
                return Ok(metas);
            }
            let Some(dict) = this.segment.term_dict(id, this.sec) else {
                return Ok(Vec::new());
            };
            let dfa = compile_regexp(
                &r.pattern,
                r.flags,
                r.case_insensitive,
                DEFAULT_MAX_DETERMINIZED_STATES,
            )?;
            let cap = r.max_expansions.unwrap_or(DEFAULT_INTERVAL_MAX_EXPANSIONS);
            let terms = dfa.intersect_term_dict_with_cancel(&dict, Some(cap), this.cancel)?;
            Ok(terms.into_iter().map(|(_, meta)| meta).collect())
        })
    }

    fn fuzzy(&mut self, r: &IntervalFuzzyRule) -> QuorixResult<SourceRef> {
        let field = self.field(r.use_field.as_deref())?.to_owned();
        let addr = std::ptr::from_ref(r).addr();
        let pre = self.preexpanded.and_then(|m| m.get(&addr)).cloned();
        let term = single_term(&r.term, r.analyzer.as_deref(), self.analyzers)?;
        let key = format!(
            "fuzzy {:?} {} {} {term}",
            r.fuzziness, r.prefix_length, r.transpositions
        );
        self.leaf(&field, key, |this, id| {
            if let Some(metas) = pre {
                return Ok(metas);
            }
            let Some(dict) = this.segment.term_dict(id, this.sec) else {
                return Ok(Vec::new());
            };
            let terms = expand_fuzzy_terms_with_cancel(
                &dict,
                &term,
                r.fuzziness,
                r.prefix_length,
                DEFAULT_FUZZY_MAX_EXPANSIONS,
                r.transpositions,
                this.cancel,
            )?;
            Ok(terms.into_iter().map(|t| t.meta).collect())
        })
    }

    fn filter(
        &mut self,
        input: SourceRef,
        filter: Option<&IntervalFilter>,
    ) -> QuorixResult<SourceRef> {
        let Some(filter) = filter else {
            return Ok(input);
        };
        if let IntervalFilter::Script(spec) = filter {
            let addr = std::ptr::from_ref(spec).addr();
            let script = if let Some(cached) = self
                .script_cache
                .as_deref_mut()
                .and_then(|c| c.remove(&addr))
            {
                cached
            } else {
                #[cfg(test)]
                TEST_INTERVAL_SCRIPT_COMPILES.fetch_add(1, Ordering::Relaxed);
                let mut wrapped = spec.clone();
                wrapped.source = format!("def interval = params.interval; {}", spec.source);
                CompiledSearchScript::compile(&wrapped, ScriptContext::Filter)?
            };
            let cache_key = self.script_cache.is_some().then_some(addr);
            self.scripts.push((
                cache_key,
                Rc::new(ScriptFilter {
                    script: RefCell::new(script),
                    error: RefCell::new(None),
                }),
            ));
            return Ok(Rc::new(Source::Script(input, self.scripts.len() - 1)));
        }
        let Some(rule) = filter.rule() else {
            return Ok(input);
        };
        let reference = self.rule(rule)?;
        let relation = match filter {
            IntervalFilter::After(_) => return source::after(input, reference),
            IntervalFilter::Before(_) => return source::before(input, reference),
            IntervalFilter::ContainedBy(_) => Relation::ContainedBy,
            IntervalFilter::Containing(_) => Relation::Containing,
            IntervalFilter::NotContainedBy(_) => Relation::NotContainedBy,
            IntervalFilter::NotContaining(_) => Relation::NotContaining,
            IntervalFilter::Overlapping(_) => Relation::Overlapping,
            IntervalFilter::NotOverlapping(_) => Relation::NotOverlapping,
            IntervalFilter::Script(_) => return Ok(input),
        };
        source::related(relation, input, reference)
    }
}

/// `IntervalBuilder.extend`: a clause that also covers the hole before it.
fn widen(clause: SourceRef, hole: u32) -> SourceRef {
    if hole == 0 {
        clause
    } else {
        source::extend(clause, i32::try_from(hole).unwrap_or(i32::MAX), 0)
    }
}

/// The text of a `prefix` or `fuzzy` rule after its own analyzer, if it names one.
fn single_term(
    text: &str,
    analyzer: Option<&str>,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<String> {
    if let Some(name) = analyzer
        && let Some(first) = analyze_phrase_tokens(analyzers, name, text)?
            .into_iter()
            .next()
    {
        return Ok(first.term);
    }
    Ok(text.to_owned())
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

/// The documents of a window that have the terms of each leaf.
struct WindowMasks<'a> {
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    leaves: &'a [Leaf],
    base_doc: u32,
    active: &'a SelectionMask,
    known: Vec<Option<SelectionMask>>,
}

impl WindowMasks<'_> {
    fn leaf(
        &mut self,
        leaf: usize,
        stats: &mut QueryExecutionStats,
    ) -> QuorixResult<SelectionMask> {
        if let Some(mask) = self.known[leaf] {
            return Ok(mask);
        }
        let mut out = SelectionMask::new_empty();
        let Leaf { field, metas } = &self.leaves[leaf];
        if let Some(postings) = field.and_then(|f| self.segment.postings(f, self.sec)) {
            for meta in metas {
                let mut cursor = postings.open_cursor_from_term_meta(meta)?;
                self.active.for_each_active(|rel| {
                    let doc = self.base_doc + u32::from(rel);
                    if cursor.advance(doc) == doc {
                        out.set(rel as usize);
                        stats.visited_postings = stats.visited_postings.saturating_add(1);
                    }
                });
            }
        }
        self.known[leaf] = Some(out);
        Ok(out)
    }

    /// Documents that can match: every document that does is among them.
    fn of(
        &mut self,
        source: &Source,
        stats: &mut QueryExecutionStats,
    ) -> QuorixResult<SelectionMask> {
        match source {
            Source::Nothing => Ok(SelectionMask::new_empty()),
            Source::Leaf(leaf) => self.leaf(*leaf, stats),
            Source::Or(subs) => {
                let mut mask = SelectionMask::new_empty();
                for sub in subs {
                    mask.or_assign(&self.of(sub, stats)?);
                }
                Ok(mask)
            }
            Source::Ordered(subs) | Source::Unordered(subs) | Source::Block(subs) => {
                let mut mask = *self.active;
                for sub in subs {
                    if mask.is_empty() {
                        break;
                    }
                    mask.and_assign(&self.of(sub, stats)?);
                }
                Ok(mask)
            }
            Source::Repeat(inner, _)
            | Source::MaxGaps(inner, _)
            | Source::Extend(inner, ..)
            | Source::Offset(inner, _)
            | Source::Script(inner, _) => self.of(inner, stats),
            Source::Related(relation, inner, reference) => {
                let mut mask = self.of(inner, stats)?;
                if relation.needs_reference() && !mask.is_empty() {
                    mask.and_assign(&self.of(reference, stats)?);
                }
                Ok(mask)
            }
        }
    }
}

/// Positions of the leaves in the current document.
struct DocPositions<'a> {
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    leaves: &'a [Leaf],
    scripts: &'a [(Option<usize>, Rc<ScriptFilter>)],
    doc_id: u32,
    /// One reader per term of a leaf, opened when the leaf is needed for the first time.
    readers: Vec<Option<Vec<ScopedPositionsReader<'a>>>>,
    known: Vec<Option<Rc<[i32]>>>,
    buffer: Vec<PositionOccurrence>,
}

impl DocSource for DocPositions<'_> {
    fn positions(&mut self, leaf: usize) -> QuorixResult<Rc<[i32]>> {
        if let Some(positions) = &self.known[leaf] {
            return Ok(Rc::clone(positions));
        }
        let readers = match &mut self.readers[leaf] {
            Some(readers) => readers,
            slot => {
                let Leaf { field, metas } = &self.leaves[leaf];
                let view = match field {
                    Some(f) => self.segment.try_positions_offsets(*f, self.sec)?,
                    None => None,
                };
                let readers = match view {
                    Some(view) => metas
                        .iter()
                        .map(|meta| view.open_term(meta))
                        .collect::<Result<Vec<_>, _>>()?,
                    None => Vec::new(),
                };
                slot.insert(readers)
            }
        };
        let mut positions = Vec::new();
        for reader in readers {
            if reader.read_doc_occurrences(self.doc_id, &mut self.buffer)? {
                positions.extend(
                    self.buffer
                        .iter()
                        .map(|o| i32::try_from(o.position).unwrap_or(i32::MAX - 1)),
                );
            }
        }
        positions.sort_unstable();
        positions.dedup();
        let positions: Rc<[i32]> = positions.into();
        self.known[leaf] = Some(Rc::clone(&positions));
        Ok(positions)
    }

    fn accepts(&self, script: usize) -> Box<dyn FnMut(i32, i32, i32) -> bool> {
        let filter = Rc::clone(&self.scripts[script].1);
        Box::new(move |start, end, gaps| filter.accepts(start, end, gaps))
    }
}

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
    preexpanded: Option<&PreexpandedIntervalTerms>,
    script_cache: Option<&mut FastHashMap<usize, CompiledSearchScript>>,
    cancel: Option<&CancellationToken>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let mut matched = SelectionMask::new_empty();
    for_each_match_with(
        q,
        segment,
        sec,
        analyzers,
        preexpanded,
        script_cache,
        cancel,
        base_doc,
        active_mask,
        stats,
        |rel, freq| {
            matched.set(rel);
            if needs_score {
                out_scores.0[rel] += score_interval_freq(freq, q.boost, DEFAULT_INTERVAL_K1);
            }
        },
    )?;
    out_mask.or_assign(&matched);
    Ok(())
}

/// Calls `on_match` with every matching document of a window and its interval frequency.
#[allow(clippy::too_many_arguments)]
pub(crate) fn for_each_match(
    q: &IntervalsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    base_doc: u32,
    active_mask: &SelectionMask,
    stats: &mut QueryExecutionStats,
    on_match: impl FnMut(usize, f32),
) -> QuorixResult<()> {
    for_each_match_with(
        q,
        segment,
        sec,
        analyzers,
        None,
        None,
        None,
        base_doc,
        active_mask,
        stats,
        on_match,
    )
}

#[allow(clippy::too_many_arguments)]
fn for_each_match_with(
    q: &IntervalsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    preexpanded: Option<&PreexpandedIntervalTerms>,
    mut script_cache: Option<&mut FastHashMap<usize, CompiledSearchScript>>,
    cancel: Option<&CancellationToken>,
    base_doc: u32,
    active_mask: &SelectionMask,
    stats: &mut QueryExecutionStats,
    mut on_match: impl FnMut(usize, f32),
) -> QuorixResult<()> {
    if active_mask.is_empty() {
        return Ok(());
    }
    require_positions(&q.field, segment, sec)?;
    let mut binder = Binder {
        segment,
        sec,
        analyzers,
        default_field: &q.field,
        leaves: Vec::new(),
        known: HashMap::new(),
        scripts: Vec::new(),
        script_cache: script_cache.as_deref_mut(),
        preexpanded,
        cancel,
    };
    let root = binder.rule(&q.rule)?;
    let Binder {
        leaves, scripts, ..
    } = binder;

    let candidates = WindowMasks {
        segment,
        sec,
        leaves: &leaves,
        base_doc,
        active: active_mask,
        known: vec![None; leaves.len()],
    }
    .of(&root, stats)?;
    if candidates.is_empty() {
        if let Some(cache) = script_cache {
            for (addr, rc) in scripts {
                if let Some(addr) = addr
                    && let Ok(sf) = Rc::try_unwrap(rc)
                {
                    cache.insert(addr, sf.script.into_inner());
                }
            }
        }
        return Ok(());
    }

    // Positions are read only for the documents that are left.
    let mut doc = DocPositions {
        segment,
        sec,
        leaves: &leaves,
        scripts: &scripts,
        doc_id: 0,
        readers: leaves.iter().map(|_| None).collect(),
        known: vec![None; leaves.len()],
        buffer: Vec::new(),
    };
    let shortest = min_extent(&root);
    let mut failed: Option<QuorixError> = None;
    candidates.for_each_active(|rel| {
        if failed.is_some() {
            return;
        }
        stats.positions_decoded_docs = stats.positions_decoded_docs.saturating_add(1);
        doc.doc_id = base_doc + u32::from(rel);
        doc.known.fill(None);
        let freq = match walk(&root, &mut doc) {
            Ok(walker) => walker.and_then(|mut w| frequency(&mut *w, shortest)),
            Err(error) => {
                failed = Some(error);
                return;
            }
        };
        if let Some(freq) = freq {
            on_match(rel as usize, freq);
        }
    });
    drop(doc);
    let failed = failed.or_else(|| {
        scripts
            .iter()
            .find_map(|(_, s)| s.error.borrow_mut().take())
    });
    if let Some(cache) = script_cache {
        for (addr, rc) in scripts {
            if let Some(addr) = addr
                && let Ok(sf) = Rc::try_unwrap(rc)
            {
                cache.insert(addr, sf.script.into_inner());
            }
        }
    }
    if let Some(error) = failed {
        return Err(error);
    }
    Ok(())
}
