//! `has_child` and `has_parent` inside a filter that runs one segment at a time (the `filter`
//! aggregations): the relatives of a document sit in any segment of the index, so the matches
//! are found over all segments first and each segment then reads its share.

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::bm25::Bm25Params;
use crate::dsl::Query;

/// `true` when `query` holds a `has_child` or `has_parent` query.
#[must_use]
pub fn contains_join(query: &Query) -> bool {
    match query {
        Query::HasChild(_) | Query::HasParent(_) => true,
        Query::Bool(b) => [&b.must, &b.filter, &b.should, &b.must_not]
            .into_iter()
            .any(|v| v.iter().any(contains_join)),
        Query::ConstantScore(q) => contains_join(&q.filter),
        Query::Boosting(q) => contains_join(&q.positive) || contains_join(&q.negative),
        Query::DisMax(q) => q.queries.iter().any(contains_join),
        Query::FunctionScore(q) => {
            contains_join(&q.query)
                || q.functions
                    .iter()
                    .any(|f| f.filter.as_ref().is_some_and(contains_join))
        }
        Query::Nested(q) => contains_join(&q.query),
        _ => false,
    }
}

/// `query` with the matches of its joining queries found over `segments`.
pub fn resolve_joins(
    query: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
) -> QuorixResult<Query> {
    if !contains_join(&query) {
        return Ok(query);
    }
    let go = |q: Query| resolve_joins(q, segments, sec, analyzers, bm25);
    Ok(match query {
        Query::HasChild(mut q) => {
            *q.query = go(*q.query)?;
            crate::joining::resolve_has_child(&mut q, segments, sec, analyzers, bm25)?;
            Query::HasChild(q)
        }
        Query::HasParent(mut q) => {
            *q.query = go(*q.query)?;
            crate::joining::resolve_has_parent(&mut q, segments, sec, analyzers, bm25)?;
            Query::HasParent(q)
        }
        Query::Bool(mut b) => {
            for list in [&mut b.must, &mut b.filter, &mut b.should, &mut b.must_not] {
                *list = std::mem::take(list)
                    .into_iter()
                    .map(go)
                    .collect::<QuorixResult<_>>()?;
            }
            Query::Bool(b)
        }
        Query::ConstantScore(mut q) => {
            *q.filter = go(*q.filter)?;
            Query::ConstantScore(q)
        }
        Query::Boosting(mut q) => {
            *q.positive = go(*q.positive)?;
            *q.negative = go(*q.negative)?;
            Query::Boosting(q)
        }
        Query::DisMax(mut q) => {
            q.queries = q.queries.into_iter().map(go).collect::<QuorixResult<_>>()?;
            Query::DisMax(q)
        }
        Query::FunctionScore(mut q) => {
            *q.query = go(*q.query)?;
            for func in &mut q.functions {
                if let Some(filter) = func.filter.take() {
                    func.filter = Some(go(filter)?);
                }
            }
            Query::FunctionScore(q)
        }
        Query::Nested(mut q) => {
            *q.query = go(*q.query)?;
            Query::Nested(q)
        }
        other => other,
    })
}
