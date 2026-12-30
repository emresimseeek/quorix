//! `has_child` and `has_parent` inside a filter that runs one segment at a time (the `filter`
//! aggregations): the relatives of a document sit in any segment of the index, so the matches
//! are found over all segments first and each segment then reads its share.

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::bm25::Bm25Params;
use crate::dsl::Query;

/// `true` when `pred` matches any node in `query` (including inside `bool`, `nested`,
/// `has_child`, `has_parent`, `hybrid`, `script_score`, and `pinned`).
fn any_query_match(query: &Query, pred: &impl Fn(&Query) -> bool) -> bool {
    if pred(query) {
        return true;
    }
    match query {
        Query::Bool(b) => [&b.must, &b.filter, &b.should, &b.must_not]
            .into_iter()
            .any(|v| v.iter().any(|sub| any_query_match(sub, pred))),
        Query::ConstantScore(q) => any_query_match(&q.filter, pred),
        Query::Boosting(q) => {
            any_query_match(&q.positive, pred) || any_query_match(&q.negative, pred)
        }
        Query::DisMax(q) => q.queries.iter().any(|sub| any_query_match(sub, pred)),
        Query::FunctionScore(q) => {
            any_query_match(&q.query, pred)
                || q.functions
                    .iter()
                    .any(|f| f.filter.as_ref().is_some_and(|s| any_query_match(s, pred)))
        }
        Query::Nested(q) => any_query_match(&q.query, pred),
        Query::HasChild(q) => any_query_match(&q.query, pred),
        Query::HasParent(q) => any_query_match(&q.query, pred),
        Query::Pinned(q) => any_query_match(&q.organic, pred),
        Query::ScriptScore(q) => any_query_match(&q.query, pred),
        Query::Hybrid(q) => {
            q.queries.iter().any(|sub| any_query_match(sub, pred))
                || q.filter
                    .as_deref()
                    .is_some_and(|f| any_query_match(f, pred))
        }
        _ => false,
    }
}

/// `true` when `query` holds a `has_child` or `has_parent` query.
#[must_use]
pub fn contains_join(query: &Query) -> bool {
    any_query_match(query, &|q| {
        matches!(q, Query::HasChild(_) | Query::HasParent(_))
    })
}

/// `true` when `query` holds an unresolved `knn` query anywhere in its executable tree.
#[must_use]
pub fn contains_knn(query: &Query) -> bool {
    any_query_match(query, &|q| matches!(q, Query::Knn(_)))
}

/// `true` when `query` holds either an unresolved `knn` or a shard-rewritten `KnnResolved`
/// clause (neither is safe to cache per segment in `filter_cache`).
#[must_use]
pub fn contains_knn_or_resolved(query: &Query) -> bool {
    any_query_match(query, &|q| {
        matches!(q, Query::Knn(_) | Query::KnnResolved(_))
    })
}

/// `true` when `query` holds a join (`has_child` / `has_parent`) or k-NN (`knn` / `KnnResolved`)
/// clause anywhere in its executable tree.
#[must_use]
pub fn contains_join_or_knn_any(query: &Query) -> bool {
    any_query_match(query, &|q| {
        matches!(
            q,
            Query::HasChild(_) | Query::HasParent(_) | Query::Knn(_) | Query::KnnResolved(_)
        )
    })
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
