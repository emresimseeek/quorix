//! Query values on `scaled_float` fields.
//!
//! A `scaled_float` column stores `round(value * scaling_factor)` as a long, so every query type
//! that compares values against it must encode its literal into that long domain first. This
//! module is the single encoding used by the HTTP-level rewrite of `term`/`terms`/`range`/`match`
//! and by the lowering of `query_string`, `simple_query_string` and `multi_match`.

use quorix_common::{QuorixResult, SecurityContext};
use quorix_index::{SegmentReader, encode_scaled_float};

use crate::dsl::{
    BoolQuery, BoostingQuery, ConstantScoreQuery, DisMaxQuery, FunctionScoreQuery, MatchNoneQuery,
    Query, RangeBound, RangeValue, TermQuery, TermValue, TermsQuery,
};
use crate::float_lit::parse_java_f64;
use crate::typed_lower::text_fits_field;

/// Encodes a `term`/`terms` literal into the stored long domain of a `scaled_float` field.
///
/// A literal that does not encode (non-finite) is returned unchanged.
pub fn encode_term_value(val: &TermValue, scaling_factor: f64) -> QuorixResult<TermValue> {
    let numeric = match val {
        TermValue::Float(v) => *v,
        TermValue::Int(v) => *v as f64,
        TermValue::Uint(v) => *v as f64,
        TermValue::String(s) => parse_java_f64(s)?,
        TermValue::Bool(b) => {
            return Err(quorix_common::QuorixError::query_creation_failed(
                quorix_common::QuorixError::IllegalArgument {
                    reason: format!("For input string: \"{b}\""),
                },
            ));
        }
    };
    Ok(encode_scaled_float(numeric, scaling_factor).map_or_else(|| val.clone(), TermValue::Int))
}

/// Encodes one bound of a `range` into the stored long domain of a `scaled_float` field. The
/// bound's inclusiveness is kept: the literal rounds to the nearest stored value like a `term`
/// literal does.
pub fn encode_range_bound(bound: &RangeBound, scaling_factor: f64) -> QuorixResult<RangeBound> {
    let conv = |v: &RangeValue| -> QuorixResult<RangeValue> {
        let numeric = match v {
            RangeValue::Float(f) => *f,
            RangeValue::Int(i) => *i as f64,
            RangeValue::Uint(u) => *u as f64,
            RangeValue::Keyword(s) => parse_java_f64(s)?,
            RangeValue::DateMillis(_) => return Ok(v.clone()),
        };
        Ok(encode_scaled_float(numeric, scaling_factor).map_or_else(|| v.clone(), RangeValue::Int))
    };
    Ok(match bound {
        RangeBound::Included(v) => RangeBound::Included(conv(v)?),
        RangeBound::Excluded(v) => RangeBound::Excluded(conv(v)?),
        RangeBound::Unbounded => RangeBound::Unbounded,
    })
}

/// Rewrites the numeric leaves of an already lowered `query_string` / `simple_query_string` /
/// `multi_match` tree whose field is a `scaled_float` in `segments` into stored-long queries:
/// `term`, `terms` and `range` literals are encoded, and a single-token `match` or
/// `match_phrase` becomes a `term` on the encoded long.
///
/// With `lenient`, a literal that does not parse as a number drops its clause (`match_none`)
/// instead of failing the request.
pub fn encode_scaled_leaves(
    query: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    lenient: bool,
) -> QuorixResult<Query> {
    Ok(rewrite(&query, segments, sec, lenient)?.unwrap_or(query))
}

/// Maps an encoding failure to `match_none` when `lenient`, else propagates it.
fn lenient_leaf(leaf: QuorixResult<Option<Query>>, lenient: bool) -> QuorixResult<Option<Query>> {
    match leaf {
        Err(_) if lenient => Ok(Some(Query::MatchNone(MatchNoneQuery))),
        other => other,
    }
}

fn factor(field: &str, segments: &[&dyn SegmentReader], sec: &SecurityContext) -> Option<f64> {
    segments.iter().find_map(|segment| {
        let fid = segment.field_id_by_name(field, sec)?;
        segment.scaling_factor(fid, sec)
    })
}

/// Turns the single-token text of a `match` or `match_phrase` on a `scaled_float` field into the
/// `term` query on its encoded long; `None` when the text holds several tokens or none.
pub fn single_token_term(
    field: &str,
    text: &str,
    boost: f32,
    sf: f64,
) -> QuorixResult<Option<Query>> {
    let text = text.trim();
    if text.is_empty() || text.chars().any(char::is_whitespace) {
        return Ok(None);
    }
    let value = encode_term_value(&TermValue::String(text.to_owned()), sf)?;
    Ok(Some(Query::Term(TermQuery {
        doc_freq: None,
        field: field.to_owned(),
        value,
        boost,
    })))
}

fn rewrite_all(
    queries: &[Query],
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    lenient: bool,
) -> QuorixResult<Option<Vec<Query>>> {
    let mut changed = false;
    let mut out = Vec::with_capacity(queries.len());
    for q in queries {
        match rewrite(q, segments, sec, lenient)? {
            Some(new) => {
                changed = true;
                out.push(new);
            }
            None => out.push(q.clone()),
        }
    }
    Ok(changed.then_some(out))
}

fn rewrite_boxed(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    lenient: bool,
) -> QuorixResult<Option<Box<Query>>> {
    Ok(rewrite(query, segments, sec, lenient)?.map(Box::new))
}

fn rewrite(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    lenient: bool,
) -> QuorixResult<Option<Query>> {
    Ok(match query {
        Query::Term(q) => match factor(&q.field, segments, sec) {
            Some(sf) => lenient_leaf(
                encode_term_value(&q.value, sf)
                    .map(|value| Some(Query::Term(TermQuery { value, ..q.clone() }))),
                lenient,
            )?,
            None => None,
        },
        Query::Terms(q) => match factor(&q.field, segments, sec) {
            Some(sf) => lenient_leaf(
                q.values
                    .iter()
                    .map(|v| encode_term_value(v, sf))
                    .collect::<QuorixResult<_>>()
                    .map(|values| {
                        Some(Query::Terms(TermsQuery {
                            values,
                            ..q.clone()
                        }))
                    }),
                lenient,
            )?,
            None => None,
        },
        Query::Range(q) => match factor(&q.field, segments, sec) {
            Some(sf) => lenient_leaf(
                encode_range_bound(&q.lower, sf)
                    .and_then(|lower| Ok((lower, encode_range_bound(&q.upper, sf)?)))
                    .map(|(lower, upper)| {
                        let mut out = q.clone();
                        out.lower = lower;
                        out.upper = upper;
                        Some(Query::Range(out))
                    }),
                lenient,
            )?,
            None => None,
        },
        Query::Match(q) if q.fuzzy.is_none() => match factor(&q.field, segments, sec) {
            Some(sf) => lenient_leaf(single_token_term(&q.field, &q.query, q.boost, sf), lenient)?,
            None => None,
        },
        Query::MatchPhrase(q) => match factor(&q.field, segments, sec) {
            Some(sf) => lenient_leaf(single_token_term(&q.field, &q.query, q.boost, sf), lenient)?,
            None => (lenient && !text_fits_field(&q.field, &q.query, segments, sec))
                .then_some(Query::MatchNone(MatchNoneQuery)),
        },
        Query::Bool(q) => {
            let must = rewrite_all(&q.must, segments, sec, lenient)?;
            let filter = rewrite_all(&q.filter, segments, sec, lenient)?;
            let should = rewrite_all(&q.should, segments, sec, lenient)?;
            let must_not = rewrite_all(&q.must_not, segments, sec, lenient)?;
            if must.is_none() && filter.is_none() && should.is_none() && must_not.is_none() {
                None
            } else {
                Some(Query::Bool(BoolQuery {
                    must: must.unwrap_or_else(|| q.must.clone()),
                    filter: filter.unwrap_or_else(|| q.filter.clone()),
                    should: should.unwrap_or_else(|| q.should.clone()),
                    must_not: must_not.unwrap_or_else(|| q.must_not.clone()),
                    ..q.clone()
                }))
            }
        }
        Query::DisMax(q) => rewrite_all(&q.queries, segments, sec, lenient)?.map(|queries| {
            Query::DisMax(DisMaxQuery {
                queries,
                ..q.clone()
            })
        }),
        Query::ConstantScore(q) => {
            rewrite_boxed(&q.filter, segments, sec, lenient)?.map(|filter| {
                Query::ConstantScore(ConstantScoreQuery {
                    filter,
                    ..q.clone()
                })
            })
        }
        Query::Boosting(q) => {
            let positive = rewrite_boxed(&q.positive, segments, sec, lenient)?;
            let negative = rewrite_boxed(&q.negative, segments, sec, lenient)?;
            if positive.is_none() && negative.is_none() {
                None
            } else {
                Some(Query::Boosting(BoostingQuery {
                    positive: positive.unwrap_or_else(|| q.positive.clone()),
                    negative: negative.unwrap_or_else(|| q.negative.clone()),
                    ..q.clone()
                }))
            }
        }
        Query::FunctionScore(q) => rewrite_boxed(&q.query, segments, sec, lenient)?.map(|inner| {
            Query::FunctionScore(FunctionScoreQuery {
                query: inner,
                ..q.clone()
            })
        }),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(v: &TermValue) -> i64 {
        match v {
            TermValue::Int(i) => *i,
            other => panic!("expected an encoded long, got {other:?}"),
        }
    }

    #[test]
    fn literals_round_to_the_nearest_stored_long() {
        for (text, stored) in [
            ("1.23", 123),
            ("1.235", 124),
            ("1.24", 124),
            ("1.2349", 123),
            ("-0.005", 0),
            ("100", 10_000),
            ("10", 1_000),
        ] {
            let got = encode_term_value(&TermValue::String(text.to_owned()), 100.0).unwrap();
            assert_eq!(int(&got), stored, "{text}");
            let got = encode_term_value(&TermValue::Float(text.parse().unwrap()), 100.0).unwrap();
            assert_eq!(int(&got), stored, "{text}");
        }
    }

    #[test]
    fn range_bounds_keep_their_inclusiveness() {
        let lower =
            encode_range_bound(&RangeBound::Included(RangeValue::Float(1.2349)), 100.0).unwrap();
        assert_eq!(lower, RangeBound::Included(RangeValue::Int(123)));
        let upper = encode_range_bound(
            &RangeBound::Excluded(RangeValue::Keyword("1.24".into())),
            100.0,
        )
        .unwrap();
        assert_eq!(upper, RangeBound::Excluded(RangeValue::Int(124)));
    }

    #[test]
    fn single_token_text_becomes_a_term_on_the_stored_long() {
        let q = single_token_term("sf", " 1.2349 ", 2.0, 100.0)
            .unwrap()
            .unwrap();
        assert_eq!(
            q,
            Query::Term(TermQuery {
                doc_freq: None,
                field: "sf".to_owned(),
                value: TermValue::Int(123),
                boost: 2.0,
            })
        );
        assert!(
            single_token_term("sf", "1.2 3", 1.0, 100.0)
                .unwrap()
                .is_none()
        );
        assert!(single_token_term("sf", "  ", 1.0, 100.0).unwrap().is_none());
    }

    #[test]
    fn lenient_turns_an_unparseable_literal_into_match_none() {
        let bad = || single_token_term("sf", "fox", 1.0, 100.0);
        assert!(bad().is_err());
        assert_eq!(
            lenient_leaf(bad(), true).unwrap(),
            Some(Query::MatchNone(MatchNoneQuery))
        );
        assert!(lenient_leaf(bad(), false).is_err());
    }
}
