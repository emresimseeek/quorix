//! Rewrites of text and multi-term queries that need the terms of all segments of a shard.
//!
//! `fuzzy`, `prefix`, `wildcard` and `regexp` queries with a scoring rewrite mode choose their
//! terms and document frequencies over the whole shard, so they become `term` queries before the
//! segments are searched.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    CancellationToken, CircuitBreakerRegistry, QuorixError, QuorixResult, SecurityContext,
};
use quorix_index::{ScopedTermDict, ScopedTermDictIter, SegmentReader};

use crate::automaton::{
    DICT_CANCEL_CHECK_INTERVAL, Dfa, RequestBytesGuard, RewriteMode, TopTermsHeap,
    bounded_edit_distance, compile_regexp, compile_wildcard, fuzzy_term_boost,
    too_many_clauses_error,
};
use crate::dsl::{
    BoolQuery, ConstantScoreQuery, MatchBoolPrefixQuery, MatchOperator, MatchQuery,
    MinimumShouldMatch, PrefixQuery, Query, TermQuery, TermValue, ZeroTermsQuery,
};
use crate::exec::{
    ShardStatsView, current_bool_max_clause_count, rejects_term_pattern_queries,
    term_pattern_type_error,
};
use crate::phrase::{PhraseToken, analyze_phrase_text, resolve_field_analyzer};
use crate::typed_lower::{field_type_of, is_keyword_like, keyword_reading, normalized_text};

#[cfg(test)]
static TEST_SHARD_REWRITE_MAX_RETAINED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn reset_test_shard_rewrite_max_retained() {
    TEST_SHARD_REWRITE_MAX_RETAINED.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn test_shard_rewrite_max_retained() -> usize {
    TEST_SHARD_REWRITE_MAX_RETAINED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
fn note_retained(count: usize) {
    TEST_SHARD_REWRITE_MAX_RETAINED.fetch_max(count, std::sync::atomic::Ordering::Relaxed);
}

struct ShardTerm {
    text: String,
    doc_freq: u64,
    boost: f32,
}

/// Replaces a multi-term query with a scoring rewrite mode by the terms it matches.
///
/// The terms come from `segments`, their frequencies from `shard_stats`.
pub(crate) fn rewrite_to_terms(
    query: Query,
    segments: &[&dyn SegmentReader],
    shard_stats: &mut ShardStatsView<'_>,
    sec: &SecurityContext,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<Query> {
    let (field, rewrite, boost) = match &query {
        Query::Prefix(q) => (&q.field, q.rewrite, q.boost),
        Query::Wildcard(q) => (&q.field, q.rewrite, q.boost),
        Query::Regexp(q) => (&q.field, q.rewrite, q.boost),
        Query::Fuzzy(q) => (&q.field, q.rewrite, q.boost),
        _ => return Ok(query),
    };
    let max_clauses = current_bool_max_clause_count();
    let size = match rewrite {
        RewriteMode::ConstantScore => return Ok(query),
        RewriteMode::ConstantScoreBoolean | RewriteMode::ScoringBoolean => None,
        RewriteMode::TopTerms(n)
        | RewriteMode::TopTermsBoost(n)
        | RewriteMode::TopTermsBlendedFreqs(n) => Some(n.min(max_clauses)),
    };
    // Other field types answer these queries on their own or reject them.
    let has_plain_terms = field_type_of(field, segments, sec).is_some_and(|kind| {
        !rejects_term_pattern_queries(&kind)
            && !matches!(
                kind.as_str(),
                "wildcard" | "flat_object" | "constant_keyword"
            )
    });
    if !has_plain_terms {
        return Ok(query);
    }

    let mut terms = matching_terms(
        &query,
        field,
        size,
        max_clauses,
        segments,
        sec,
        cancel,
        breakers,
    )?;
    if size.is_none() && terms.len() > max_clauses {
        return Err(too_many_clauses_error(max_clauses));
    }
    if rewrite == RewriteMode::ConstantScoreBoolean {
        // Reuse the already-expanded terms instead of walking every segment dictionary a second
        // time during execution.
        let mut should: Vec<Query> = terms
            .into_iter()
            .map(|term| {
                Query::Term(TermQuery {
                    field: field.clone(),
                    value: TermValue::String(term.text),
                    doc_freq: None,
                    boost: 1.0,
                })
            })
            .collect();
        let inner = match should.len() {
            0 => return Ok(Query::match_none()),
            1 => should.remove(0),
            _ => Query::Bool(BoolQuery {
                should,
                ..BoolQuery::default()
            }),
        };
        return Ok(Query::ConstantScore(ConstantScoreQuery {
            filter: Box::new(inner),
            boost,
        }));
    }
    for term in &mut terms {
        if let Some(df) = shard_stats.shared_doc_freq_for(field, &term.text, segments)? {
            term.doc_freq = df;
        }
    }

    let blended = terms.iter().map(|term| term.doc_freq).max().unwrap_or(0);
    let mut should: Vec<Query> = terms
        .into_iter()
        .map(|term| {
            let boost = boost * term.boost;
            let doc_freq = match rewrite {
                RewriteMode::TopTermsBoost(_) => None,
                RewriteMode::TopTermsBlendedFreqs(_) => Some(blended),
                _ => Some(term.doc_freq),
            };
            let leaf = TermQuery {
                field: field.clone(),
                value: TermValue::String(term.text),
                doc_freq,
                boost: if doc_freq.is_some() { boost } else { 1.0 },
            };
            if doc_freq.is_some() {
                Query::Term(leaf)
            } else {
                Query::ConstantScore(ConstantScoreQuery {
                    filter: Box::new(Query::Term(leaf)),
                    boost,
                })
            }
        })
        .collect();
    Ok(match should.len() {
        0 => Query::match_none(),
        1 => should.remove(0),
        _ => Query::Bool(BoolQuery {
            should,
            ..BoolQuery::default()
        }),
    })
}

/// Documents of `segments` that hold `term` in `field`.
pub(crate) fn shared_doc_freq(
    field: &str,
    term: &str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<u64> {
    let mut total = 0_u64;
    for segment in segments {
        let Some(dict) = segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.term_dict(fid, sec))
        else {
            continue;
        };
        if let Some(meta) = dict.seek_exact(term.as_bytes())? {
            total = total.saturating_add(u64::from(meta.doc_freq));
        }
    }
    Ok(total)
}

enum TermMatcher<'a> {
    All,
    Dfa(&'a Dfa),
    Fuzzy {
        query_chars: Vec<char>,
        eff_prefix_len: usize,
        max_edits: usize,
        transpositions: bool,
        cand_chars: Vec<char>,
    },
}

impl TermMatcher<'_> {
    /// Returns `Some(boost)` when `term` matches.
    fn match_term(&mut self, term: &[u8]) -> Option<f32> {
        match self {
            Self::All => Some(1.0),
            Self::Dfa(dfa) => dfa.matches(term).then_some(1.0),
            Self::Fuzzy {
                query_chars,
                eff_prefix_len,
                max_edits,
                transpositions,
                cand_chars,
            } => {
                let s = std::str::from_utf8(term).ok()?;
                cand_chars.clear();
                cand_chars.extend(s.chars());
                if cand_chars.len() < *eff_prefix_len {
                    return None;
                }
                let dist = bounded_edit_distance(
                    &query_chars[*eff_prefix_len..],
                    &cand_chars[*eff_prefix_len..],
                    *max_edits,
                    *transpositions,
                )?;
                Some(fuzzy_term_boost(dist, query_chars.len(), cand_chars.len()))
            }
        }
    }
}

struct CursorHead {
    term: Vec<u8>,
    seg_idx: usize,
    doc_freq: u32,
    boost: f32,
}

impl PartialEq for CursorHead {
    fn eq(&self, other: &Self) -> bool {
        self.term == other.term && self.seg_idx == other.seg_idx
    }
}

impl Eq for CursorHead {}

impl PartialOrd for CursorHead {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CursorHead {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.term
            .cmp(&other.term)
            .then_with(|| self.seg_idx.cmp(&other.seg_idx))
    }
}

enum SegCursor<'a> {
    Iter(Box<ScopedTermDictIter<'a>>),
    Done,
}

fn next_matching<'a>(
    cursor: &mut SegCursor<'a>,
    matcher: &mut TermMatcher<'_>,
    visited: &mut usize,
    cancel: Option<&CancellationToken>,
    merge_guard: &mut RequestBytesGuard<'_>,
) -> QuorixResult<Option<(Vec<u8>, u32, f32)>> {
    let SegCursor::Iter(iter) = cursor else {
        return Ok(None);
    };
    while let Some((term, meta)) = iter.next_ref_with_cancel(cancel)? {
        *visited += 1;
        if let Some(tok) = cancel
            && (*visited).is_multiple_of(DICT_CANCEL_CHECK_INTERVAL)
        {
            tok.check()?;
        }
        if let Some(boost) = matcher.match_term(term) {
            let bytes = (std::mem::size_of::<CursorHead>() + term.len()) as u64;
            merge_guard.grow(bytes)?;
            return Ok(Some((term.to_vec(), meta.doc_freq, boost)));
        }
    }
    *cursor = SegCursor::Done;
    Ok(None)
}

/// Terms of the shard that `query` matches, produced by a k-way merge across the sorted segment
/// dictionaries so each unique term has its complete shard `doc_freq` before competing.
///
/// Keeps at most `segments.len()` cursor heads plus either `size` entries in a bounded
/// [`TopTermsHeap`] (for `top_terms_*`) or `max_clauses` entries (failing immediately when the
/// `(max_clauses + 1)`-th unique term is reached for boolean rewrites).
#[allow(clippy::too_many_arguments)]
fn matching_terms(
    query: &Query,
    field: &str,
    size: Option<usize>,
    max_clauses: usize,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<Vec<ShardTerm>> {
    if let Some(tok) = cancel {
        tok.check()?;
    }
    if size == Some(0) {
        return Ok(Vec::new());
    }
    let dfa = match query {
        Query::Wildcard(q) => Some(compile_wildcard(
            &q.value,
            q.case_insensitive,
            q.max_determinized_states,
        )?),
        Query::Regexp(q) => {
            let norm = normalized_text(field, &q.value, segments, sec);
            Some(compile_regexp(
                norm.as_ref(),
                q.flags,
                q.case_insensitive,
                q.max_determinized_states,
            )?)
        }
        _ => None,
    };

    let mut is_fuzzy = false;
    let (prefix_bytes, exact_only, mut matcher) = match query {
        Query::Prefix(q) => (q.value.as_bytes().to_vec(), false, TermMatcher::All),
        Query::Fuzzy(q) => {
            let norm = normalized_text(field, &q.value, segments, sec);
            let query_chars: Vec<char> = norm.chars().collect();
            let max_edits = q.fuzziness.resolve_max_edits(query_chars.len());
            if max_edits == 0 {
                (norm.into_owned().into_bytes(), true, TermMatcher::All)
            } else {
                is_fuzzy = true;
                let eff_prefix_len = q.prefix_length.min(query_chars.len());
                let prefix: String = query_chars[..eff_prefix_len].iter().collect();
                let q_len = query_chars.len();
                (
                    prefix.into_bytes(),
                    false,
                    TermMatcher::Fuzzy {
                        query_chars,
                        eff_prefix_len,
                        max_edits,
                        transpositions: q.transpositions,
                        cand_chars: Vec::with_capacity(q_len + max_edits + 2),
                    },
                )
            }
        }
        _ => {
            let dfa_ref = dfa.as_ref().expect("dfa compiled for wildcard/regexp");
            let prefix = dfa_ref.leading_literal_prefix();
            let exact = dfa_ref.is_single_literal(&prefix);
            (prefix, exact, TermMatcher::Dfa(dfa_ref))
        }
    };

    if exact_only {
        let mut total_df = 0_u64;
        let mut found = false;
        for segment in segments {
            let Some(dict) = segment
                .field_id_by_name(field, sec)
                .and_then(|fid| segment.term_dict(fid, sec))
            else {
                continue;
            };
            if let Some(meta) = dict.seek_exact(&prefix_bytes)? {
                total_df = total_df.saturating_add(u64::from(meta.doc_freq));
                found = true;
            }
        }
        return if found && let Ok(text) = String::from_utf8(prefix_bytes) {
            Ok(vec![ShardTerm {
                text,
                doc_freq: total_df,
                boost: 1.0,
            }])
        } else {
            Ok(Vec::new())
        };
    }

    let dicts: Vec<Option<ScopedTermDict<'_>>> = segments
        .iter()
        .map(|segment| {
            segment
                .field_id_by_name(field, sec)
                .and_then(|fid| segment.term_dict(fid, sec))
        })
        .collect();
    let mut cursors: Vec<SegCursor<'_>> = dicts
        .iter()
        .map(|opt| match opt {
            Some(dict) => {
                let iter = if prefix_bytes.is_empty() {
                    dict.iter_all()
                } else {
                    dict.prefix_iter(&prefix_bytes)
                };
                SegCursor::Iter(Box::new(iter))
            }
            None => SegCursor::Done,
        })
        .collect();

    let mut visited = 0_usize;
    let mut merge_guard = RequestBytesGuard::new(breakers);
    let mut min_heap: BinaryHeap<Reverse<CursorHead>> = BinaryHeap::new();
    for (seg_idx, cursor) in cursors.iter_mut().enumerate() {
        if let Some((term, doc_freq, boost)) =
            next_matching(cursor, &mut matcher, &mut visited, cancel, &mut merge_guard)?
        {
            min_heap.push(Reverse(CursorHead {
                term,
                seg_idx,
                doc_freq,
                boost,
            }));
        }
    }

    // For `fuzzy` with `top_terms_*`, boost depends on edit distance + term length rather than
    // lexicographical order, so merged unique terms compete inside a bounded `TopTermsHeap`.
    // For uniform-boost queries (`prefix`, `wildcard`, `regexp`), the sorted merge yields the
    // exact global top `size` terms directly.
    let mut fuzzy_heap = (is_fuzzy && size.is_some())
        .then(|| TopTermsHeap::<(u64, f32)>::new(size.unwrap_or(0), breakers));
    let mut out_terms: Vec<(Vec<u8>, u64, f32)> = Vec::new();
    let mut out_guard = RequestBytesGuard::new(breakers);

    while let Some(Reverse(first)) = min_heap.pop() {
        let mut head_bytes = (std::mem::size_of::<CursorHead>() + first.term.len()) as u64;
        let term = first.term;
        let boost = first.boost;
        let mut total_df = u64::from(first.doc_freq);
        if let Some((next_term, next_df, next_boost)) = next_matching(
            &mut cursors[first.seg_idx],
            &mut matcher,
            &mut visited,
            cancel,
            &mut merge_guard,
        )? {
            min_heap.push(Reverse(CursorHead {
                term: next_term,
                seg_idx: first.seg_idx,
                doc_freq: next_df,
                boost: next_boost,
            }));
        }
        merge_guard.shrink(head_bytes);

        // Merge duplicate occurrences of `term` from other segments.
        while let Some(Reverse(peeked)) = min_heap.peek() {
            if peeked.term != term {
                break;
            }
            let Reverse(dup) = min_heap.pop().expect("peeked element");
            head_bytes = (std::mem::size_of::<CursorHead>() + dup.term.len()) as u64;
            total_df = total_df.saturating_add(u64::from(dup.doc_freq));
            if let Some((next_term, next_df, next_boost)) = next_matching(
                &mut cursors[dup.seg_idx],
                &mut matcher,
                &mut visited,
                cancel,
                &mut merge_guard,
            )? {
                min_heap.push(Reverse(CursorHead {
                    term: next_term,
                    seg_idx: dup.seg_idx,
                    doc_freq: next_df,
                    boost: next_boost,
                }));
            }
            merge_guard.shrink(head_bytes);
        }

        if let Some(heap) = fuzzy_heap.as_mut() {
            heap.push(boost, &term, || Ok((total_df, boost)))?;
            #[cfg(test)]
            note_retained(min_heap.len().saturating_add(size.unwrap_or(0)));
        } else if let Some(limit) = size {
            let entry_bytes = (std::mem::size_of::<(Vec<u8>, u64, f32)>() + term.len()) as u64;
            out_guard.grow(entry_bytes)?;
            out_terms.push((term, total_df, boost));
            #[cfg(test)]
            note_retained(min_heap.len().saturating_add(out_terms.len()));
            if out_terms.len() >= limit {
                break;
            }
        } else {
            if out_terms.len() >= max_clauses {
                return Err(too_many_clauses_error(max_clauses));
            }
            let entry_bytes = (std::mem::size_of::<(Vec<u8>, u64, f32)>() + term.len()) as u64;
            out_guard.grow(entry_bytes)?;
            out_terms.push((term, total_df, boost));
            #[cfg(test)]
            note_retained(min_heap.len().saturating_add(out_terms.len()));
        }
    }

    if let Some(heap) = fuzzy_heap {
        let (entries, _res) = heap.into_sorted_entries();
        return Ok(entries
            .into_iter()
            .filter_map(|(term, (doc_freq, boost))| {
                Some(ShardTerm {
                    text: String::from_utf8(term).ok()?,
                    doc_freq,
                    boost,
                })
            })
            .collect());
    }

    Ok(out_terms
        .into_iter()
        .filter_map(|(term, doc_freq, boost)| {
            Some(ShardTerm {
                text: String::from_utf8(term).ok()?,
                doc_freq,
                boost,
            })
        })
        .collect())
}

/// Builds the clauses of a `match` query with fuzziness.
pub(crate) fn expand_fuzzy_match(
    q: &MatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Query> {
    let Some(fuzzy) = &q.fuzzy else {
        return Ok(Query::Match(q.clone()));
    };
    let Some(kind) = field_type_of(&q.field, segments, sec) else {
        return Ok(Query::match_none());
    };
    if rejects_term_pattern_queries(&kind) || kind == "wildcard" {
        return if q.lenient {
            Ok(Query::match_none())
        } else {
            Err(QuorixError::query_creation_failed(term_pattern_type_error(
                "fuzzy", &q.field, &kind,
            )))
        };
    }
    let tokens = if is_keyword_like(&kind) && keyword_reading(q.analyzer.as_ref()) {
        vec![PhraseToken {
            term: normalized_text(&q.field, &q.query, segments, sec).into_owned(),
            rel_pos: 0,
        }]
    } else {
        let analyzer = resolve_field_analyzer(q.analyzer.as_deref(), &q.field, segments, sec);
        analyze_phrase_text(analyzers, &analyzer, &q.query)?.0
    };
    if tokens.is_empty() {
        return Ok(match q.zero_terms_query {
            ZeroTermsQuery::All => Query::MatchAll(crate::dsl::MatchAllQuery { boost: q.boost }),
            ZeroTermsQuery::None => Query::match_none(),
        });
    }
    let clauses = position_clauses(&q.field, tokens, |term| {
        Query::Fuzzy(fuzzy.term(&q.field, &term))
    });
    Ok(combine_clauses(
        clauses,
        q.operator,
        q.minimum_should_match.as_ref(),
        q.boost,
    ))
}

/// Builds the clauses of a `match_bool_prefix` query: the last term is a prefix, unless
/// characters that belong to no term follow it.
pub(crate) fn expand_match_bool_prefix(
    q: &MatchBoolPrefixQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Query> {
    let analyzer = resolve_field_analyzer(q.analyzer.as_deref(), &q.field, segments, sec);
    let (mut tokens, ends_with_term) = analyze_phrase_text(analyzers, &analyzer, &q.query)?;
    let Some(last) = tokens.last() else {
        return Ok(Query::match_none());
    };
    let alone = tokens.iter().filter(|t| t.rel_pos == last.rel_pos).count() == 1;
    let prefix = (ends_with_term && alone)
        .then(|| tokens.pop())
        .flatten()
        .map(|token| {
            Query::Prefix(PrefixQuery {
                field: q.field.clone(),
                value: token.term,
                rewrite: RewriteMode::ConstantScore,
                boost: 1.0,
            })
        });
    let mut clauses = position_clauses(&q.field, tokens, |term| match &q.fuzzy {
        Some(fuzzy) => Query::Fuzzy(fuzzy.term(&q.field, &term)),
        None => {
            let mut leaf = plain_term(&q.field, term);
            if let Query::Term(t) = &mut leaf {
                // The `boost` of the mapping applies to the term clauses, not to the prefix.
                t.boost = q.mapping_boost;
            }
            leaf
        }
    });
    clauses.extend(prefix);
    Ok(combine_clauses(
        clauses,
        q.operator,
        q.minimum_should_match.as_ref(),
        q.boost,
    ))
}

fn plain_term(field: &str, term: String) -> Query {
    Query::Term(TermQuery {
        field: field.to_owned(),
        value: TermValue::String(term),
        doc_freq: None,
        boost: 1.0,
    })
}

/// One clause per position. Terms that share a position are synonyms and are matched exactly.
fn position_clauses(
    field: &str,
    tokens: Vec<PhraseToken>,
    single: impl Fn(String) -> Query,
) -> Vec<Query> {
    let mut positions: Vec<(u32, Vec<String>)> = Vec::new();
    for token in tokens {
        match positions.last_mut() {
            Some((position, terms)) if *position == token.rel_pos => terms.push(token.term),
            _ => positions.push((token.rel_pos, vec![token.term])),
        }
    }
    positions
        .into_iter()
        .map(|(_, mut terms)| {
            if terms.len() == 1 {
                return single(terms.remove(0));
            }
            Query::Bool(BoolQuery {
                should: terms
                    .into_iter()
                    .map(|term| plain_term(field, term))
                    .collect(),
                ..BoolQuery::default()
            })
        })
        .collect()
}

/// Joins clauses with the operator. `minimum_should_match` does not apply to a single clause.
fn combine_clauses(
    mut clauses: Vec<Query>,
    operator: MatchOperator,
    minimum_should_match: Option<&MinimumShouldMatch>,
    boost: f32,
) -> Query {
    if clauses.len() == 1 {
        return clauses.remove(0).with_boost_multiplied(boost);
    }
    let mut out = BoolQuery {
        minimum_should_match: minimum_should_match.cloned(),
        boost,
        ..BoolQuery::default()
    };
    match operator {
        MatchOperator::And => out.must = clauses,
        MatchOperator::Or => out.should = clauses,
    }
    Query::Bool(out)
}
