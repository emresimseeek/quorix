//! Lucene-style boost folding and boolean rewrite of a lowered plan.
//!
//! Lucene hands the boost of every `BoostQuery` down to the weights of the clauses below it, so
//! the clause scores already carry it when they are summed. Moving the boost of a compound
//! node into its clauses here makes the engine round exactly like that, and nothing is added to
//! the per-document loops.

use crate::dsl::{
    BoolQuery, BoostMode, MatchQuery, MinimumShouldMatch, MsmSimple, Query, TermQuery, TermValue,
};

/// Distinct tokens of a plain `or` match with how often each occurs, when the match is the
/// disjunction of its term queries.
pub(crate) type Expand<'a> = &'a dyn Fn(&MatchQuery) -> Option<Vec<(String, u32)>>;

/// Folds the boosts of the scoring tree below `q` into its leaves.
#[must_use]
pub(crate) fn fold_boosts(mut q: Query, expand: Expand<'_>) -> Query {
    fold(&mut q, 1.0, expand);
    q
}

/// Lucene replaces a bool with one clause, and a `dis_max` with one disjunct, by that clause and
/// merges the boosts of the nested boost queries from the outside in, one level per rewrite.
fn collapse_single(q: &mut Query) {
    let (child, boost) = match q {
        Query::Bool(b)
            if b.must.len() + b.should.len() == 1
                && b.filter.is_empty()
                && b.must_not.is_empty()
                && (b.should.is_empty() || msm_at_most_one(b.minimum_should_match.as_ref())) =>
        {
            let c = b.must.pop().or_else(|| b.should.pop());
            (c, b.boost)
        }
        Query::DisMax(d) if d.queries.len() == 1 => (d.queries.pop(), d.boost),
        _ => return,
    };
    let Some(child) = child else { return };
    *q = if boost == 1.0 {
        child
    } else {
        child.with_boost_multiplied(boost)
    };
    collapse_single(q);
}

/// Multiplies `acc`, the product of the boosts above, into the leaves of `q`.
fn fold(q: &mut Query, acc: f32, expand: Expand<'_>) {
    collapse_single(q);
    // Lucene rewrites a `dis_max` with a tie breaker of one to the disjunction of its clauses.
    if let Query::DisMax(d) = q
        && d.tie_breaker == 1.0
        && d.queries.len() >= 2
    {
        *q = Query::Bool(BoolQuery {
            should: std::mem::take(&mut d.queries),
            boost: d.boost,
            ..BoolQuery::default()
        });
    }
    match q {
        Query::Bool(b) => {
            let inner = b.boost * acc;
            b.boost = 1.0;
            let mut must = Vec::with_capacity(b.must.len());
            let (mut filter, mut must_not) = (Vec::new(), Vec::new());
            inline_required(
                std::mem::take(&mut b.must),
                &mut must,
                &mut filter,
                &mut must_not,
            );
            b.filter.append(&mut filter);
            b.must_not.append(&mut must_not);
            merge_match_all(&mut must);
            let mut must = merge_equal_terms(must);
            for c in &mut must {
                fold(c, inner, expand);
            }
            b.must = must;
            let mut should = if msm_at_most_one(b.minimum_should_match.as_ref()) {
                let mut out = Vec::with_capacity(b.should.len());
                b.should.iter_mut().for_each(collapse_single);
                let merged = merge_equal_matches(std::mem::take(&mut b.should), expand);
                gather_should(merged, expand, &mut out);
                merge_match_all(&mut out);
                merge_equal_terms(out)
            } else {
                std::mem::take(&mut b.should)
            };
            for c in &mut should {
                fold(c, inner, expand);
            }
            b.should = should;
        }
        Query::DisMax(d) => {
            let inner = d.boost * acc;
            d.boost = 1.0;
            for c in &mut d.queries {
                fold(c, inner, expand);
            }
        }
        // Lucene applies the boost of a boosting query to the product of both scores, in double.
        Query::Boosting(b) => {
            b.boost *= acc;
            fold(&mut b.positive, 1.0, expand);
        }
        // The replace mode drops the score of the query and with it every boost handed down.
        Query::FunctionScore(f) if f.boost_mode == BoostMode::Replace => {
            f.boost = 1.0;
            fold(&mut f.query, 1.0, expand);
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

/// `true` when the rule asks for at most one `should` clause, like Lucene's `<= 1`.
fn msm_at_most_one(m: Option<&MinimumShouldMatch>) -> bool {
    matches!(
        m,
        None | Some(MinimumShouldMatch::Simple(MsmSimple::Integer(0 | 1)))
    )
}

/// `true` for an unboosted bool made of `should` clauses only that matches on one of them.
fn is_pure_disjunction(b: &BoolQuery) -> bool {
    b.boost == 1.0
        && msm_at_most_one(b.minimum_should_match.as_ref())
        && b.must.is_empty()
        && b.filter.is_empty()
        && b.must_not.is_empty()
        && !b.should.is_empty()
}

/// Lucene inlines the clauses of an unboosted bool that is a `must` clause and has no `should`
/// clauses into the outer bool, so all required scores are summed together.
fn inline_required(
    clauses: Vec<Query>,
    must: &mut Vec<Query>,
    filter: &mut Vec<Query>,
    must_not: &mut Vec<Query>,
) {
    for mut c in clauses {
        collapse_single(&mut c);
        match c {
            Query::Bool(i) if i.boost == 1.0 && i.should.is_empty() && !i.must.is_empty() => {
                inline_required(i.must, must, filter, must_not);
                filter.extend(i.filter);
                must_not.extend(i.must_not);
            }
            other => must.push(other),
        }
    }
}

/// Lucene's `BooleanQuery.rewrite` lifts the clauses of an unboosted pure disjunction that is a
/// `should` clause into the outer bool, and a `match` is such a disjunction of its terms, so all
/// of them are scored and summed together (a boosted one stays a clause of its own).
fn gather_should(clauses: Vec<Query>, expand: Expand<'_>, out: &mut Vec<Query>) {
    for mut c in clauses {
        collapse_single(&mut c);
        match c {
            Query::Bool(inner) if is_pure_disjunction(&inner) => {
                gather_should(inner.should, expand, out);
            }
            Query::Match(ref m) => match expand(m) {
                Some(tokens) if tokens.len() == 1 => {
                    let (tok, mult) = tokens.into_iter().next().unwrap_or_default();
                    out.push(match_term(m, tok, m.boost * mult as f32));
                }
                Some(tokens) if m.boost == 1.0 => {
                    out.extend(
                        tokens
                            .into_iter()
                            .map(|(tok, mult)| match_term(m, tok, mult as f32)),
                    );
                }
                _ => out.push(c),
            },
            _ => out.push(c),
        }
    }
}

fn match_term(m: &MatchQuery, token: String, boost: f32) -> Query {
    Query::Term(TermQuery {
        field: m.field.clone(),
        value: TermValue::String(token),
        doc_freq: None,
        boost,
    })
}

/// Field and sorted distinct tokens of a `match` that is a disjunction of terms.
type MatchKey = (String, Vec<(String, u32)>);

/// Merges `match` clauses that are the same disjunction of terms into the first of them with
/// the boosts added in double, as the deduplication of `BooleanQuery.rewrite` does before any
/// disjunction is inlined.
fn merge_equal_matches(clauses: Vec<Query>, expand: Expand<'_>) -> Vec<Query> {
    let mut keys: Vec<Option<MatchKey>> = Vec::with_capacity(clauses.len());
    for c in &clauses {
        keys.push(match c {
            Query::Match(m) => expand(m).filter(|t| t.len() > 1).map(|mut t| {
                t.sort();
                (m.field.clone(), t)
            }),
            _ => None,
        });
    }
    let mut sums: Vec<f64> = clauses.iter().map(|c| f64::from(c.boost())).collect();
    let mut keep = vec![true; clauses.len()];
    let mut merged = false;
    for i in 0..clauses.len() {
        if keys[i].is_none() || !keep[i] {
            continue;
        }
        for j in i + 1..clauses.len() {
            if keep[j] && keys[j] == keys[i] {
                keep[j] = false;
                sums[i] += sums[j];
                merged = true;
            }
        }
    }
    if !merged {
        return clauses;
    }
    clauses
        .into_iter()
        .enumerate()
        .filter(|(i, _)| keep[*i])
        .map(|(i, c)| match c {
            Query::Match(mut m) if keys[i].is_some() => {
                m.boost = sums[i] as f32;
                Query::Match(m)
            }
            other => other,
        })
        .collect()
}

/// Merges the `match_all` clauses of a disjunction into the first of them with the boosts added
/// in double.
fn merge_match_all(clauses: &mut Vec<Query>) {
    let mut first: Option<usize> = None;
    let mut sum = 0.0_f64;
    let mut i = 0;
    while i < clauses.len() {
        if let Query::MatchAll(m) = &clauses[i] {
            sum += f64::from(m.boost);
            if first.is_some() {
                clauses.remove(i);
                continue;
            }
            first = Some(i);
        }
        i += 1;
    }
    if let Some(f) = first
        && let Query::MatchAll(m) = &mut clauses[f]
    {
        m.boost = sum as f32;
    }
}

/// Merges equal term clauses into the first of them, adding their boosts in double like the
/// deduplication of `BooleanQuery.rewrite`.
fn merge_equal_terms(clauses: Vec<Query>) -> Vec<Query> {
    let mut out: Vec<Query> = Vec::with_capacity(clauses.len());
    let mut sums: Vec<(usize, f64)> = Vec::new();
    for c in clauses {
        if let Query::Term(t) = &c
            && t.doc_freq.is_none()
        {
            let same = out.iter().position(|o| {
                matches!(o, Query::Term(u) if u.doc_freq.is_none()
                    && u.field == t.field && u.value.canonical_eq(&t.value))
            });
            if let Some(i) = same {
                match sums.iter_mut().find(|s| s.0 == i) {
                    Some(s) => s.1 += f64::from(t.boost),
                    None => {
                        let first = out[i].boost();
                        sums.push((i, f64::from(first) + f64::from(t.boost)));
                    }
                }
                continue;
            }
        }
        out.push(c);
    }
    for (i, sum) in sums {
        if let Query::Term(t) = &mut out[i] {
            t.boost = sum as f32;
        }
    }
    out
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
            should: vec![term("c", 1.0), term("f", 1.0)],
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
            auto_generate_synonyms_phrase_query: true,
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
    fn equal_terms_of_a_bool_are_merged_with_summed_boosts() {
        let q = Query::Bool(BoolQuery {
            should: vec![
                term("a", 1.0),
                term("b", 1.0),
                term("a", 1.5),
                term("a", 1.0),
            ],
            boost: 2.0,
            ..BoolQuery::default()
        });
        let Query::Bool(b) = fold_boosts(q, &no_expand) else {
            panic!("bool expected");
        };
        let boosts: Vec<f32> = b.should.iter().map(Query::boost).collect();
        assert_eq!(boosts, vec![3.5_f32 * 2.0, 2.0]);
    }

    #[test]
    fn a_boosting_query_keeps_its_boost_for_the_product_of_both_scores() {
        let q = Query::Boosting(crate::dsl::BoostingQuery {
            positive: Box::new(term("a", 1.0)),
            negative: Box::new(term("b", 1.0)),
            negative_boost: 0.5,
            boost: 1.5,
        });
        let outer = Query::Bool(BoolQuery {
            should: vec![q, term("c", 1.0)],
            boost: 2.0,
            ..BoolQuery::default()
        });
        let Query::Bool(b) = fold_boosts(outer, &no_expand) else {
            panic!("bool expected");
        };
        let Query::Boosting(inner) = &b.should[0] else {
            panic!("boosting expected");
        };
        assert_eq!(inner.boost, 3.0);
        assert_eq!(inner.positive.boost(), 1.0);
    }

    #[test]
    fn single_clause_bools_merge_their_boosts_from_the_outside_in() {
        let inner = Query::Bool(BoolQuery {
            must: vec![term("a", 1.7)],
            boost: 3.0,
            ..BoolQuery::default()
        });
        let outer = Query::Bool(BoolQuery {
            must: vec![inner],
            boost: 2.3,
            ..BoolQuery::default()
        });
        let folded = fold_boosts(outer, &no_expand);
        assert!(matches!(folded, Query::Term(_)));
        assert_eq!(folded.boost(), (2.3_f32 * 3.0_f32) * 1.7_f32);
    }

    #[test]
    fn a_dis_max_with_a_tie_breaker_of_one_becomes_a_disjunction() {
        let q = Query::DisMax(crate::dsl::DisMaxQuery {
            queries: vec![term("a", 1.0), term("a", 1.0), term("b", 1.0)],
            tie_breaker: 1.0,
            boost: 2.0,
        });
        let Query::Bool(b) = fold_boosts(q, &no_expand) else {
            panic!("bool expected");
        };
        let boosts: Vec<f32> = b.should.iter().map(Query::boost).collect();
        assert_eq!(boosts, vec![4.0, 2.0]);
    }
}
