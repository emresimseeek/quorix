//! Lucene-style boost folding and boolean rewrite of a lowered plan.
//!
//! Lucene hands the boost of every `BoostQuery` down to the weights of the clauses below it, so
//! the clause scores already carry it when they are summed. Moving the boost of a compound
//! node into its clauses here makes the engine round exactly like that, and nothing is added to
//! the per-document loops.

use crate::dsl::{BoolQuery, BoostMode, MatchQuery, Query, TermQuery, TermValue};

/// Distinct tokens of a plain `or` match with how often each occurs, when the match is the
/// disjunction of its term queries.
pub(crate) type Expand<'a> = &'a dyn Fn(&MatchQuery) -> Option<Vec<(String, u32)>>;

/// Whether every scoring leaf below `q` takes a boost into its own weight.
fn absorbs(q: &Query) -> bool {
    match q {
        Query::MatchAll(_)
        | Query::Term(_)
        | Query::Terms(_)
        | Query::Ids(_)
        | Query::Exists(_)
        | Query::Prefix(_)
        | Query::Range(_)
        | Query::Match(_)
        | Query::MatchPhrase(_)
        | Query::ConstantScore(_) => true,
        Query::Bool(b) => b.must.iter().chain(&b.should).all(absorbs),
        Query::DisMax(d) => d.queries.iter().all(absorbs),
        Query::Boosting(b) => absorbs(&b.positive),
        Query::FunctionScore(f) => f.boost_mode != BoostMode::Replace && absorbs(&f.query),
        _ => false,
    }
}

/// Folds the boosts of the scoring tree below `q` into its leaves.
#[must_use]
pub(crate) fn fold_boosts(mut q: Query, expand: Expand<'_>) -> Query {
    normalize(&mut q, expand);
    q
}

fn normalize(q: &mut Query, expand: Expand<'_>) {
    if absorbs(q) {
        fold(q, 1.0, expand);
        return;
    }
    match q {
        Query::Bool(b) => {
            for c in b.must.iter_mut().chain(&mut b.should) {
                normalize(c, expand);
            }
        }
        Query::DisMax(d) => d.queries.iter_mut().for_each(|c| normalize(c, expand)),
        Query::Boosting(b) => normalize(&mut b.positive, expand),
        Query::FunctionScore(f) => normalize(&mut f.query, expand),
        _ => {}
    }
}

/// Multiplies `acc`, the product of the boosts above, into the leaves of `q` (which absorbs).
fn fold(q: &mut Query, acc: f32, expand: Expand<'_>) {
    match q {
        Query::Bool(b) => {
            let inner = b.boost * acc;
            b.boost = 1.0;
            for c in &mut b.must {
                fold(c, inner, expand);
            }
            if b.minimum_should_match.is_none() {
                let mut out = Vec::with_capacity(b.should.len());
                gather_should(std::mem::take(&mut b.should), inner, expand, &mut out);
                b.should = out;
            } else {
                for c in &mut b.should {
                    fold(c, inner, expand);
                }
            }
        }
        Query::DisMax(d) => {
            let inner = d.boost * acc;
            d.boost = 1.0;
            for c in &mut d.queries {
                fold(c, inner, expand);
            }
        }
        Query::Boosting(b) => {
            let inner = b.boost * acc;
            b.boost = 1.0;
            fold(&mut b.positive, inner, expand);
        }
        Query::FunctionScore(f) => {
            let inner = f.boost * acc;
            f.boost = 1.0;
            fold(&mut f.query, inner, expand);
        }
        leaf => {
            if acc != 1.0 {
                *leaf = std::mem::replace(leaf, Query::match_none()).with_boost_multiplied(acc);
            }
        }
    }
}

/// `true` for an unboosted bool made of `should` clauses only that matches on one of them.
fn is_pure_disjunction(b: &BoolQuery) -> bool {
    b.boost == 1.0
        && b.minimum_should_match.is_none()
        && b.must.is_empty()
        && b.filter.is_empty()
        && b.must_not.is_empty()
        && !b.should.is_empty()
}

/// Lucene's `BooleanQuery.rewrite` lifts the clauses of an unboosted pure disjunction that is a
/// `should` clause into the outer bool, and a `match` is such a disjunction of its terms, so all
/// of them are scored and summed together (a boosted one stays a clause of its own). `acc` is the boost handed down to the clauses.
fn gather_should(clauses: Vec<Query>, acc: f32, expand: Expand<'_>, out: &mut Vec<Query>) {
    for mut c in clauses {
        match c {
            Query::Bool(inner) if is_pure_disjunction(&inner) => {
                gather_should(inner.should, acc, expand, out);
            }
            Query::Match(ref m) if m.boost == 1.0 => match expand(m) {
                Some(tokens) => {
                    for (tok, mult) in tokens {
                        out.push(Query::Term(TermQuery {
                            field: m.field.clone(),
                            value: TermValue::String(tok),
                            doc_freq: None,
                            boost: if mult == 1 { acc } else { mult as f32 * acc },
                        }));
                    }
                }
                None => {
                    fold(&mut c, acc, expand);
                    out.push(c);
                }
            },
            _ => {
                fold(&mut c, acc, expand);
                out.push(c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::BoolQuery;

    fn term(value: &str, boost: f32) -> Query {
        Query::Term(TermQuery {
            field: "t".to_owned(),
            value: TermValue::String(value.to_owned()),
            doc_freq: None,
            boost,
        })
    }

    fn no_expand(_: &MatchQuery) -> Option<Vec<(String, u32)>> {
        None
    }

    #[test]
    fn bool_boost_moves_into_the_clauses_as_one_float_product() {
        let q = Query::Bool(BoolQuery {
            should: vec![term("a", 2.3), term("b", 1.0)],
            boost: 1.7,
            ..BoolQuery::default()
        });
        let Query::Bool(b) = fold_boosts(q, &no_expand) else {
            panic!("bool expected");
        };
        assert_eq!(b.boost, 1.0);
        assert_eq!(b.should[0].boost(), 2.3_f32 * 1.7_f32);
        assert_eq!(b.should[1].boost(), 1.7);
    }

    #[test]
    fn unboosted_nested_disjunction_joins_the_outer_one_and_a_match_becomes_its_terms() {
        let inner = Query::Bool(BoolQuery {
            should: vec![term("a", 1.0), term("b", 1.0)],
            ..BoolQuery::default()
        });
        let boosted_inner = Query::Bool(BoolQuery {
            should: vec![term("c", 1.0)],
            boost: 2.0,
            ..BoolQuery::default()
        });
        let m = Query::Match(MatchQuery {
            field: "t".to_owned(),
            query: "d d e".to_owned(),
            operator: crate::dsl::MatchOperator::Or,
            minimum_should_match: None,
            analyzer: None,
            zero_terms_query: crate::dsl::ZeroTermsQuery::None,
            fuzzy: None,
            lenient: false,
            boost: 1.0,
        });
        let q = Query::Bool(BoolQuery {
            should: vec![inner, boosted_inner, m],
            ..BoolQuery::default()
        });
        let expand = |_: &MatchQuery| Some(vec![("d".to_owned(), 2), ("e".to_owned(), 1)]);
        let Query::Bool(b) = fold_boosts(q, &expand) else {
            panic!("bool expected");
        };
        let boosts: Vec<f32> = b.should.iter().map(Query::boost).collect();
        assert_eq!(b.should.len(), 5);
        // The boosted bool stays a clause of its own and passes its boost to its term.
        assert_eq!(boosts, vec![1.0, 1.0, 1.0, 2.0, 1.0]);
        let Query::Bool(kept) = &b.should[2] else {
            panic!("bool expected");
        };
        assert_eq!(kept.should[0].boost(), 2.0);
    }

    #[test]
    fn a_clause_that_cannot_take_a_boost_keeps_the_boost_of_its_bool() {
        let q = Query::Bool(BoolQuery {
            should: vec![Query::Wildcard(crate::dsl::WildcardQuery::new("t", "a*"))],
            boost: 1.7,
            ..BoolQuery::default()
        });
        assert_eq!(fold_boosts(q, &no_expand).boost(), 1.7);
    }
}
