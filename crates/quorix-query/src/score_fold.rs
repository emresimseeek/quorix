//! Lucene-style boost folding and boolean rewrite of a lowered plan.
//!
//! Lucene hands the boost of every `BoostQuery` down to the weights of the clauses below it, so
//! the clause scores already carry it when they are summed. Moving the boost of a compound
//! node into its clauses here makes the engine round exactly like that, and nothing is added to
//! the per-document loops.

use crate::dsl::{BoostMode, Query};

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
pub(crate) fn fold_boosts(mut q: Query) -> Query {
    normalize(&mut q);
    q
}

fn normalize(q: &mut Query) {
    if absorbs(q) {
        fold(q, 1.0);
        return;
    }
    match q {
        Query::Bool(b) => {
            for c in b.must.iter_mut().chain(&mut b.should) {
                normalize(c);
            }
        }
        Query::DisMax(d) => d.queries.iter_mut().for_each(normalize),
        Query::Boosting(b) => normalize(&mut b.positive),
        Query::FunctionScore(f) => normalize(&mut f.query),
        _ => {}
    }
}

/// Multiplies `acc`, the product of the boosts above, into the leaves of `q` (which absorbs).
fn fold(q: &mut Query, acc: f32) {
    match q {
        Query::Bool(b) => {
            let inner = b.boost * acc;
            b.boost = 1.0;
            inline_disjunctions(b);
            for c in b.must.iter_mut().chain(&mut b.should) {
                fold(c, inner);
            }
        }
        Query::DisMax(d) => {
            let inner = d.boost * acc;
            d.boost = 1.0;
            for c in &mut d.queries {
                fold(c, inner);
            }
        }
        Query::Boosting(b) => {
            let inner = b.boost * acc;
            b.boost = 1.0;
            fold(&mut b.positive, inner);
        }
        Query::FunctionScore(f) => {
            let inner = f.boost * acc;
            f.boost = 1.0;
            fold(&mut f.query, inner);
        }
        leaf => {
            if acc != 1.0 {
                *leaf = std::mem::replace(leaf, Query::match_none()).with_boost_multiplied(acc);
            }
        }
    }
}

/// `true` for a bool made of `should` clauses only that matches on one of them.
fn is_pure_disjunction(q: &Query) -> bool {
    matches!(q, Query::Bool(b)
        if b.boost == 1.0
            && b.minimum_should_match.is_none()
            && b.must.is_empty()
            && b.filter.is_empty()
            && b.must_not.is_empty()
            && !b.should.is_empty())
}

/// Lucene's `BooleanQuery.rewrite` lifts the clauses of an unboosted pure disjunction that is a
/// `should` clause into the outer disjunction.
fn inline_disjunctions(b: &mut crate::dsl::BoolQuery) {
    if b.minimum_should_match.is_some() || !b.must.is_empty() {
        return;
    }
    if !b.should.iter().any(is_pure_disjunction) {
        return;
    }
    let mut out = Vec::with_capacity(b.should.len());
    for c in std::mem::take(&mut b.should) {
        if is_pure_disjunction(&c)
            && let Query::Bool(inner) = c
        {
            out.extend(inner.should);
        } else {
            out.push(c);
        }
    }
    b.should = out;
}
