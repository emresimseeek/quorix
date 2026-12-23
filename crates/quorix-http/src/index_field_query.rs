//! `term` and `terms` queries on the `_index` field. Every index runs the query on its own, so
//! the clause is decided by the name of the index: it matches everything or nothing.

#![deny(unsafe_code)]

use quorix_query::{MatchAllQuery, MatchNoneQuery, Query, TermValue};

const INDEX_FIELD: &str = "_index";

fn names_index(value: &TermValue, index: &str) -> bool {
    matches!(value, TermValue::String(name) if name == index)
}

/// Replaces the `_index` clauses of `query` for the index named `index`. Descends into the
/// clauses of `bool` and `constant_score` queries.
pub(crate) fn resolve(query: &mut Query, index: &str) {
    match query {
        Query::Term(q) if q.field == INDEX_FIELD => {
            *query = if names_index(&q.value, index) {
                Query::MatchAll(MatchAllQuery { boost: q.boost })
            } else {
                Query::MatchNone(MatchNoneQuery)
            };
        }
        Query::Terms(q) if q.field == INDEX_FIELD => {
            *query = if q.values.iter().any(|v| names_index(v, index)) {
                Query::MatchAll(MatchAllQuery { boost: q.boost })
            } else {
                Query::MatchNone(MatchNoneQuery)
            };
        }
        Query::Bool(q) => {
            for clause in q
                .must
                .iter_mut()
                .chain(&mut q.filter)
                .chain(&mut q.should)
                .chain(&mut q.must_not)
            {
                resolve(clause, index);
            }
        }
        Query::ConstantScore(q) => resolve(&mut q.filter, index),
        _ => {}
    }
}

/// Whether `query` holds a clause on `_index` that [`resolve`] reaches.
pub(crate) fn mentions(query: &Query) -> bool {
    match query {
        Query::Term(q) => q.field == INDEX_FIELD,
        Query::Terms(q) => q.field == INDEX_FIELD,
        Query::Bool(q) => q
            .must
            .iter()
            .chain(&q.filter)
            .chain(&q.should)
            .chain(&q.must_not)
            .any(mentions),
        Query::ConstantScore(q) => mentions(&q.filter),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_query::{BoolQuery, TermQuery};

    fn term(index: &str) -> Query {
        Query::Term(TermQuery {
            field: INDEX_FIELD.to_owned(),
            value: TermValue::String(index.to_owned()),
            doc_freq: None,
            boost: 1.0,
        })
    }

    #[test]
    fn index_clause_depends_on_the_index() {
        let make = || {
            Query::Bool(BoolQuery {
                filter: vec![term("a")],
                ..BoolQuery::default()
            })
        };
        let mut for_a = make();
        resolve(&mut for_a, "a");
        let Query::Bool(bool_a) = for_a else { panic!() };
        assert!(matches!(bool_a.filter[0], Query::MatchAll(_)));
        let mut for_b = make();
        assert!(mentions(&for_b));
        resolve(&mut for_b, "b");
        let Query::Bool(bool_b) = for_b else { panic!() };
        assert!(matches!(bool_b.filter[0], Query::MatchNone(_)));
    }
}
