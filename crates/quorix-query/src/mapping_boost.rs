//! The `boost` mapping parameter of a field, applied to the term clauses that `query_string`,
//! `simple_query_string` and `multi_match` make for it. Phrase, prefix, wildcard and fuzzy
//! clauses are not boosted by the mapping, as in OpenSearch.

use crate::dsl::Query;

fn boost_of(boosts: &[(String, f32)], field: &str) -> Option<f32> {
    boosts
        .iter()
        .find(|(name, _)| name == field)
        .map(|(_, boost)| *boost)
}

/// Multiplies the boost of every `term` and plain `match` clause of `query` on a field of
/// `boosts`.
#[must_use]
pub fn apply_mapping_boosts(mut query: Query, boosts: &[(String, f32)]) -> Query {
    if boosts.is_empty() {
        return query;
    }
    apply(&mut query, boosts);
    query
}

fn apply(query: &mut Query, boosts: &[(String, f32)]) {
    match query {
        Query::Term(q) => {
            if let Some(b) = boost_of(boosts, &q.field) {
                q.boost *= b;
            }
        }
        Query::Match(q) if q.fuzzy.is_none() => {
            if let Some(b) = boost_of(boosts, &q.field) {
                q.boost *= b;
            }
        }
        Query::Bool(q) => {
            for c in q
                .must
                .iter_mut()
                .chain(&mut q.filter)
                .chain(&mut q.should)
                .chain(&mut q.must_not)
            {
                apply(c, boosts);
            }
        }
        Query::DisMax(q) => q.queries.iter_mut().for_each(|c| apply(c, boosts)),
        Query::ConstantScore(q) => apply(&mut q.filter, boosts),
        Query::Boosting(q) => {
            apply(&mut q.positive, boosts);
            apply(&mut q.negative, boosts);
        }
        _ => {}
    }
}

/// Folds the mapping boosts into `^boost` field specs for the modes that blend the fields.
#[must_use]
pub fn boost_of_field(boosts: &[(String, f32)], field: &str) -> f32 {
    boost_of(boosts, field).unwrap_or(1.0)
}
