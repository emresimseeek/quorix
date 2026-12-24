//! Rewrites of text and multi-term queries that need the terms of all segments of a shard.
//!
//! `fuzzy`, `prefix`, `wildcard` and `regexp` queries with a scoring rewrite mode choose their
//! terms and document frequencies over the whole shard, so they become `term` queries before the
//! segments are searched.

use std::collections::BTreeMap;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ScopedTermDict, SegmentReader};

use crate::automaton::{
    RewriteMode, compile_regexp, compile_wildcard, expand_fuzzy_terms, rank_expanded_terms,
};
use crate::dsl::{
    BoolQuery, ConstantScoreQuery, MatchBoolPrefixQuery, MatchOperator, MatchQuery,
    MinimumShouldMatch, PrefixQuery, Query, TermQuery, TermValue, ZeroTermsQuery,
};
use crate::exec::{rejects_term_pattern_queries, term_pattern_type_error};
use crate::phrase::{PhraseToken, analyze_phrase_text, resolve_field_analyzer};
use crate::typed_lower::{field_type_of, is_keyword_like, keyword_reading, normalized_text};

/// Most clauses a query may be rewritten to.
const MAX_CLAUSES: usize = 1_024;

struct ShardTerm {
    text: String,
    doc_freq: u64,
    boost: f32,
}

/// Replaces a multi-term query with a scoring rewrite mode by the terms it matches.
///
/// The terms come from `segments`, their frequencies from `stats_segments`, which holds the
/// segments of all indices of a search when their statistics are shared.
pub(crate) fn rewrite_to_terms(
    query: Query,
    segments: &[&dyn SegmentReader],
    stats_segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Query> {
    let (field, rewrite, boost) = match &query {
        Query::Prefix(q) => (&q.field, q.rewrite, q.boost),
        Query::Wildcard(q) => (&q.field, q.rewrite, q.boost),
        Query::Regexp(q) => (&q.field, q.rewrite, q.boost),
        Query::Fuzzy(q) => (&q.field, q.rewrite, q.boost),
        _ => return Ok(query),
    };
    let size = match rewrite {
        RewriteMode::ConstantScore => return Ok(query),
        RewriteMode::ConstantScoreBoolean | RewriteMode::ScoringBoolean => None,
        RewriteMode::TopTerms(n)
        | RewriteMode::TopTermsBoost(n)
        | RewriteMode::TopTermsBlendedFreqs(n) => Some(n.min(MAX_CLAUSES)),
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

    let mut terms = matching_terms(&query, field, size, segments, sec)?;
    if stats_segments.len() != segments.len() {
        for term in &mut terms {
            term.doc_freq = shared_doc_freq(field, &term.text, stats_segments, sec)?;
        }
    }
    if size.is_none() && terms.len() > MAX_CLAUSES {
        return Err(QuorixError::IllegalArgument {
            reason: format!("too_many_clauses: maxClauseCount is set to {MAX_CLAUSES}"),
        });
    }
    if rewrite == RewriteMode::ConstantScoreBoolean {
        return Ok(query);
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
fn shared_doc_freq(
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

/// Terms of the shard that `query` matches: the best `size` ones, or up to one more than
/// [`MAX_CLAUSES`].
fn matching_terms(
    query: &Query,
    field: &str,
    size: Option<usize>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Vec<ShardTerm>> {
    // Terms of equal boost are taken in term order, so the first ones of every segment suffice.
    let limit = size.unwrap_or(MAX_CLAUSES + 1);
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
    let mut found: BTreeMap<Vec<u8>, (u64, f32)> = BTreeMap::new();
    let mut add = |term: Vec<u8>, doc_freq: u32, boost: f32| {
        found.entry(term).or_insert((0, boost)).0 += u64::from(doc_freq);
    };
    for segment in segments {
        let dict: ScopedTermDict<'_> = match segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.term_dict(fid, sec))
        {
            Some(dict) => dict,
            None => continue,
        };
        match query {
            Query::Fuzzy(q) => {
                let norm = normalized_text(field, &q.value, segments, sec);
                for item in expand_fuzzy_terms(
                    &dict,
                    norm.as_ref(),
                    q.fuzziness,
                    q.prefix_length,
                    usize::MAX,
                    q.transpositions,
                )? {
                    add(item.term, item.meta.doc_freq, item.term_boost);
                }
            }
            Query::Prefix(q) => {
                let mut iter = dict.prefix_iter(q.value.as_bytes());
                let mut taken = 0;
                while taken < limit
                    && let Some((term, meta)) = iter.next_ref()?
                {
                    add(term.to_vec(), meta.doc_freq, 1.0);
                    taken += 1;
                }
            }
            _ => {
                if let Some(dfa) = &dfa {
                    for (term, meta) in dfa.intersect_term_dict(&dict, Some(limit))? {
                        add(term, meta.doc_freq, 1.0);
                    }
                }
            }
        }
    }
    let mut terms: Vec<(Vec<u8>, u64, f32)> = found
        .into_iter()
        .map(|(term, (doc_freq, boost))| (term, doc_freq, boost))
        .collect();
    if let Some(size) = size {
        rank_expanded_terms(&mut terms, size, |term| (term.2, &term.0));
    }
    Ok(terms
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
