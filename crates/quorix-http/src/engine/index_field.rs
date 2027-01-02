//! Queries on the metadata field `_index`: OpenSearch answers them per index, by resolving the
//! value as an index expression (names, aliases, wildcards, date math) and asking whether the
//! index being searched is among the result. Here that becomes `match_all` or `match_none` for
//! the index before it is searched. The document references of `more_like_this` are resolved in
//! the same pass, against the index being searched unless the item names another.

use super::*;
use quorix_query::{
    MatchAllQuery, MatchNoneQuery, MltDocRef, MoreLikeThisLike, MoreLikeThisQuery, Query, TermValue,
};

const FIELD: &str = "_index";

/// Decides whether an index expression names the index being searched.
type Matcher<'a> = &'a dyn Fn(&str, bool) -> QuorixResult<bool>;
/// Lowers a `query_string` or `simple_query_string` that names `_index`.
type Lowerer<'a> = &'a dyn Fn(&Query) -> Option<Query>;
/// Looks up the document an item of a `more_like_this` query refers to.
type Fetcher<'a> = &'a dyn Fn(&MltDocRef) -> QuorixResult<MoreLikeThisLike>;

/// OpenSearch `query_string` drops unsupported pattern/fuzzy clauses on `_id` and `_index`
/// leniently instead of failing the query; do so before `lowered` escapes `QueryString`.
fn sanitize_qs_metadata(query: Query) -> Query {
    match query {
        Query::Prefix(ref q) if q.field == "_id" => Query::MatchNone(MatchNoneQuery),
        Query::Wildcard(ref q) if q.field == "_id" => Query::MatchNone(MatchNoneQuery),
        Query::Regexp(ref q) if matches!(q.field.as_str(), "_id" | "_index") => {
            Query::MatchNone(MatchNoneQuery)
        }
        Query::Fuzzy(ref q) if matches!(q.field.as_str(), "_id" | "_index") => {
            Query::MatchNone(MatchNoneQuery)
        }
        Query::Bool(mut b) => {
            b.must = b.must.into_iter().map(sanitize_qs_metadata).collect();
            b.filter = b.filter.into_iter().map(sanitize_qs_metadata).collect();
            b.should = b.should.into_iter().map(sanitize_qs_metadata).collect();
            b.must_not = b.must_not.into_iter().map(sanitize_qs_metadata).collect();
            Query::Bool(b)
        }
        Query::DisMax(mut d) => {
            d.queries = d.queries.into_iter().map(sanitize_qs_metadata).collect();
            Query::DisMax(d)
        }
        Query::ConstantScore(mut c) => {
            *c.filter = sanitize_qs_metadata(*c.filter);
            Query::ConstantScore(c)
        }
        Query::Boosting(mut b) => {
            *b.positive = sanitize_qs_metadata(*b.positive);
            *b.negative = sanitize_qs_metadata(*b.negative);
            Query::Boosting(b)
        }
        Query::Nested(mut n) => {
            *n.query = sanitize_qs_metadata(*n.query);
            Query::Nested(n)
        }
        other => other,
    }
}

fn constant(hit: bool, boost: f32) -> Query {
    if hit {
        Query::MatchAll(MatchAllQuery { boost })
    } else {
        Query::MatchNone(MatchNoneQuery)
    }
}

fn names_field(fields: &[String]) -> bool {
    fields
        .iter()
        .any(|f| f.split_once('^').map_or(f.as_str(), |(name, _)| name) == FIELD)
}

struct Rewriter<'a> {
    matches: Matcher<'a>,
    lower: Lowerer<'a>,
    fetch: Fetcher<'a>,
    /// Whether the search spans several indices, where a bare `_id` names a document of the
    /// index being searched only.
    several_indices: bool,
}

impl Rewriter<'_> {
    fn many(&self, queries: &[Query]) -> QuorixResult<Option<Vec<Query>>> {
        let mut out: Option<Vec<Query>> = None;
        for (i, q) in queries.iter().enumerate() {
            if let Some(new) = self.query(q)? {
                out.get_or_insert_with(|| queries[..i].to_vec()).push(new);
            } else if let Some(out) = out.as_mut() {
                out.push(q.clone());
            }
        }
        Ok(out)
    }

    fn boxed(&self, query: &Query) -> QuorixResult<Option<Box<Query>>> {
        Ok(self.query(query)?.map(Box::new))
    }

    /// The rewritten query, or `None` when nothing in it names `_index`.
    fn query(&self, query: &Query) -> QuorixResult<Option<Query>> {
        Ok(match query {
            Query::Term(q) if q.field == FIELD => {
                let hit = (self.matches)(&q.value.as_term_string(), false)?;
                Some(constant(hit, q.boost))
            }
            Query::Terms(q) if q.field == FIELD => {
                let mut hit = false;
                for value in &q.values {
                    if (self.matches)(&TermValue::as_term_string(value), false)? {
                        hit = true;
                        break;
                    }
                }
                Some(constant(hit, q.boost))
            }
            Query::Prefix(q) if q.field == FIELD => {
                let hit = (self.matches)(&format!("{}*", q.value), false)?;
                Some(constant(hit, q.boost))
            }
            Query::Wildcard(q) if q.field == FIELD => {
                let hit = (self.matches)(&q.value, q.case_insensitive)?;
                Some(constant(hit, q.boost))
            }
            Query::Match(q) if q.field == FIELD => {
                Some(constant((self.matches)(&q.query, false)?, q.boost))
            }
            Query::MatchPhrase(q) if q.field == FIELD => {
                Some(constant((self.matches)(&q.query, false)?, q.boost))
            }
            Query::Exists(q) if q.field == FIELD => Some(constant(true, q.boost)),
            Query::QueryString(q)
                if q.query.contains(FIELD)
                    || names_field(&q.fields)
                    || q.default_field.as_deref().is_some_and(|f| f == FIELD) =>
            {
                self.lowered(query)?
            }
            Query::SimpleQueryString(q) if names_field(&q.fields) => self.lowered(query)?,
            Query::MultiMatch(q) if names_field(&q.fields) => self.lowered(query)?,
            Query::MoreLikeThis(q) => self.more_like_this(q)?,
            Query::Bool(q) => {
                let must = self.many(&q.must)?;
                let filter = self.many(&q.filter)?;
                let should = self.many(&q.should)?;
                let must_not = self.many(&q.must_not)?;
                if must.is_none() && filter.is_none() && should.is_none() && must_not.is_none() {
                    None
                } else {
                    let mut out = q.clone();
                    out.must = must.unwrap_or_else(|| q.must.clone());
                    out.filter = filter.unwrap_or_else(|| q.filter.clone());
                    out.should = should.unwrap_or_else(|| q.should.clone());
                    out.must_not = must_not.unwrap_or_else(|| q.must_not.clone());
                    Some(Query::Bool(out))
                }
            }
            Query::ConstantScore(q) => self.boxed(&q.filter)?.map(|filter| {
                let mut out = q.clone();
                out.filter = filter;
                Query::ConstantScore(out)
            }),
            Query::Boosting(q) => {
                let positive = self.boxed(&q.positive)?;
                let negative = self.boxed(&q.negative)?;
                if positive.is_none() && negative.is_none() {
                    None
                } else {
                    let mut out = q.clone();
                    out.positive = positive.unwrap_or_else(|| q.positive.clone());
                    out.negative = negative.unwrap_or_else(|| q.negative.clone());
                    Some(Query::Boosting(out))
                }
            }
            Query::DisMax(q) => self.many(&q.queries)?.map(|queries| {
                let mut out = q.clone();
                out.queries = queries;
                Query::DisMax(out)
            }),
            Query::FunctionScore(q) => {
                let inner = self.boxed(&q.query)?;
                let mut functions = q.functions.clone();
                let mut changed = inner.is_some();
                for function in &mut functions {
                    if let Some(filter) = &function.filter
                        && let Some(new) = self.query(filter)?
                    {
                        function.filter = Some(new);
                        changed = true;
                    }
                }
                changed.then(|| {
                    let mut out = q.clone();
                    if let Some(inner) = inner {
                        out.query = inner;
                    }
                    out.functions = functions;
                    Query::FunctionScore(out)
                })
            }
            Query::ScriptScore(q) => self.boxed(&q.query)?.map(|inner| {
                let mut out = q.clone();
                out.query = inner;
                Query::ScriptScore(out)
            }),
            Query::Sltr(q) => {
                let mut changed = false;
                let mapped = q.try_map_queries(|inner| {
                    if let Some(next) = self.query(inner)? {
                        changed = true;
                        Ok(next)
                    } else {
                        Ok(inner.clone())
                    }
                })?;
                changed.then_some(Query::Sltr(mapped))
            }
            Query::Pinned(q) => self.boxed(&q.organic)?.map(|inner| {
                let mut out = q.clone();
                out.organic = inner;
                Query::Pinned(out)
            }),
            Query::Nested(q) => self.boxed(&q.query)?.map(|inner| {
                let mut out = q.clone();
                out.query = inner;
                Query::Nested(out)
            }),
            Query::HasChild(q) => self.boxed(&q.query)?.map(|inner| {
                let mut out = q.clone();
                out.query = inner;
                Query::HasChild(out)
            }),
            Query::HasParent(q) => self.boxed(&q.query)?.map(|inner| {
                let mut out = q.clone();
                out.query = inner;
                Query::HasParent(out)
            }),
            Query::Knn(q) => match q.filter.as_deref() {
                Some(filter) => self.boxed(filter)?.map(|inner| {
                    let mut out = q.clone();
                    out.filter = Some(inner);
                    Query::Knn(out)
                }),
                None => None,
            },
            Query::Neural(q) => match q.filter.as_deref() {
                Some(filter) => self.boxed(filter)?.map(|inner| {
                    let mut out = q.clone();
                    out.filter = Some(inner);
                    Query::Neural(out)
                }),
                None => None,
            },
            Query::Hybrid(q) => {
                let queries = self.many(&q.queries)?;
                let filter = match q.filter.as_deref() {
                    Some(filter) => self.boxed(filter)?,
                    None => None,
                };
                if queries.is_none() && filter.is_none() {
                    None
                } else {
                    let mut out = q.clone();
                    if let Some(queries) = queries {
                        out.queries = queries;
                    }
                    if filter.is_some() {
                        out.filter = filter;
                    }
                    Some(Query::Hybrid(out))
                }
            }
            _ => None,
        })
    }

    fn more_like_this(&self, q: &MoreLikeThisQuery) -> QuorixResult<Option<Query>> {
        let needs_lookup = |item: &MoreLikeThisLike| {
            matches!(item, MoreLikeThisLike::Doc(doc)
                if doc.index.is_some() || doc.version.is_some() || self.several_indices)
        };
        if !q.like.iter().chain(&q.unlike).any(needs_lookup) {
            return Ok(None);
        }
        let resolve = |items: &[MoreLikeThisLike]| -> QuorixResult<Vec<MoreLikeThisLike>> {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    MoreLikeThisLike::Doc(doc) if needs_lookup(item) => {
                        out.push((self.fetch)(doc)?);
                    }
                    other => out.push(other.clone()),
                }
            }
            Ok(out)
        };
        let mut out = q.clone();
        out.like = resolve(&q.like)?;
        out.unlike = resolve(&q.unlike)?;
        Ok(Some(Query::MoreLikeThis(out)))
    }

    /// The query string lowered to its clauses, and those rewritten.
    fn lowered(&self, query: &Query) -> QuorixResult<Option<Query>> {
        let Some(lowered) = (self.lower)(query) else {
            return Ok(None);
        };
        Ok(Some(self.query(&lowered)?.unwrap_or(lowered)))
    }
}

/// Rewrites the `_index` leaves of `query`; `None` when it has none.
pub(super) fn rewrite_index_leaves(
    query: &Query,
    matches: Matcher<'_>,
    lower: Lowerer<'_>,
    fetch: Fetcher<'_>,
    several_indices: bool,
) -> QuorixResult<Option<Query>> {
    Rewriter {
        matches,
        lower,
        fetch,
        several_indices,
    }
    .query(query)
}

impl SingleNodeEngine {
    /// Whether the index expression `pattern` names `index`, as `_index` queries ask it.
    /// The value is one expression: a comma does not separate names, and a remote cluster
    /// prefix never matches a local index.
    pub(crate) fn index_expression_matches(
        &self,
        pattern: &str,
        case_insensitive: bool,
        index: &str,
    ) -> QuorixResult<bool> {
        if pattern.contains([':', ',']) || pattern.starts_with('-') {
            return Ok(false);
        }
        let mut expression = pattern.to_owned();
        if case_insensitive {
            expression.make_ascii_lowercase();
        }
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX));
        let expression = crate::index_date_math::resolve_expression(&expression, now_ms)?;
        if expression == index {
            return Ok(true);
        }
        let state = self.store.current_state();
        let resolved = resolve_targets(
            &state,
            Some(&expression),
            TargetOptions {
                ignore_unavailable: true,
                allow_no_indices: true,
            },
        );
        Ok(resolved.is_ok_and(|r| r.indices.iter().any(|name| name == index)))
    }

    /// Reads the document a `more_like_this` item refers to, in the index the item names or
    /// else in `searched`. A missing index or document, or a different version, leaves the item
    /// without a source, as OpenSearch skips a term vector request that fails. Authorization
    /// failures are propagated.
    fn fetch_like_item(
        &self,
        doc: &MltDocRef,
        searched: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<MoreLikeThisLike> {
        let target = match doc.index.as_deref() {
            None => searched.to_owned(),
            Some(name) => {
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX));
                let Ok(expression) = crate::index_date_math::resolve_expression(name, now_ms)
                else {
                    return Ok(MoreLikeThisLike::Fetched {
                        id: doc.id.clone(),
                        source: None,
                    });
                };
                let state = self.store.current_state();
                let Ok(resolved) = resolve_targets(
                    &state,
                    Some(&expression),
                    TargetOptions {
                        ignore_unavailable: true,
                        allow_no_indices: true,
                    },
                ) else {
                    return Ok(MoreLikeThisLike::Fetched {
                        id: doc.id.clone(),
                        source: None,
                    });
                };
                match resolved.indices.as_slice() {
                    [only] => only.clone(),
                    _ => {
                        return Ok(MoreLikeThisLike::Fetched {
                            id: doc.id.clone(),
                            source: None,
                        });
                    }
                }
            }
        };
        let found = if target == searched {
            crate::engine::check_access_expression(
                self,
                sec,
                &target,
                &[crate::engine::ACCESS_SEARCH],
            )?;
            self.get_doc_with_security(&target, &doc.id, true, false, sec)?
        } else {
            self.get_doc_for_read(&target, &doc.id, true, false, sec)?
        };
        let source = (|| {
            let found = found?;
            if doc
                .version
                .is_some_and(|v| !u64::try_from(v).is_ok_and(|v| v == found.version))
            {
                return None;
            }
            // A reference whose routing leads to another shard does not find the document.
            let state = self.store.current_state();
            let meta = state.index_by_name(&found.index)?;
            if crate::routing_ops::misrouted(
                meta,
                &doc.id,
                found.routing.as_deref(),
                doc.routing.as_deref(),
            ) {
                return None;
            }
            Some(String::from_utf8_lossy(&found.source).into_owned())
        })();
        Ok(MoreLikeThisLike::Fetched {
            id: doc.id.clone(),
            source,
        })
    }

    /// Replaces the queries on `_index` in `query` by what they match in the index at `position`
    /// of `scope`.
    pub(crate) fn rewrite_index_field(
        &self,
        scope: &SearchScope,
        position: usize,
        query: &mut Query,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        let Some(index) = scope.indices.get(position) else {
            return Ok(());
        };
        let matches = |pattern: &str, ci: bool| self.index_expression_matches(pattern, ci, index);
        let analyzers = self.analyzers_for_targets(std::slice::from_ref(index));
        let range = scope.segment_range(position);
        let segments: Vec<&dyn SegmentReader> = scope.snapshot.segments[range]
            .iter()
            .map(|s| s.as_ref())
            .collect();
        let lower = |q: &Query| match q {
            Query::QueryString(qs) => {
                quorix_query::parse_query_string(qs, &segments, sec, &analyzers)
                    .ok()
                    .map(sanitize_qs_metadata)
            }
            Query::SimpleQueryString(qs) => {
                quorix_query::parse_simple_query_string(qs, &segments, sec, &analyzers).ok()
            }
            Query::MultiMatch(mm) => {
                quorix_query::multi_field::rewrite_multi_match(mm, &segments, sec)
                    .ok()
                    .flatten()
            }
            _ => None,
        };
        let fetch = |doc: &MltDocRef| self.fetch_like_item(doc, index, sec);
        let several = scope.indices.len() > 1;
        if let Some(new) = rewrite_index_leaves(query, &matches, &lower, &fetch, several)? {
            *query = new;
        }
        Ok(())
    }
}

impl SingleNodeEngine {
    /// The same for the queries of `filter` and `filters` aggregations. One tree serves all
    /// indices of a search, so only a search of a single index can resolve them.
    pub(crate) fn rewrite_index_field_in_aggs(
        &self,
        scope: &SearchScope,
        tree: &mut quorix_agg::AggTree,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        use quorix_agg::{AggKind, FiltersInput};
        if scope.indices.len() != 1 {
            return Ok(());
        }
        for spec in tree.aggs.values_mut() {
            match &mut spec.kind {
                AggKind::Filter(f) => self.rewrite_index_field(scope, 0, &mut f.filter, sec)?,
                AggKind::Filters(f) => match &mut f.filters {
                    FiltersInput::Keyed(map) => {
                        for q in map.values_mut() {
                            self.rewrite_index_field(scope, 0, q, sec)?;
                        }
                    }
                    FiltersInput::Anonymous(list) => {
                        for q in list.iter_mut() {
                            self.rewrite_index_field(scope, 0, q, sec)?;
                        }
                    }
                },
                _ => {}
            }
            self.rewrite_index_field_in_aggs(scope, &mut spec.sub_aggs, sec)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_query::{BoolQuery, TermQuery};

    fn term(field: &str, value: &str, boost: f32) -> Query {
        Query::Term(TermQuery {
            doc_freq: None,
            field: field.to_owned(),
            value: TermValue::String(value.to_owned()),
            boost,
        })
    }

    fn run(query: &Query) -> Option<Query> {
        let matches = |pattern: &str, _: bool| Ok(pattern == "a");
        rewrite_index_leaves(
            query,
            &matches,
            &|_| None,
            &|doc| Ok(MoreLikeThisLike::Doc(doc.clone())),
            false,
        )
        .unwrap()
    }

    #[test]
    fn leaves_become_constants_inside_a_bool() {
        let query = Query::Bool(BoolQuery {
            must: vec![term("_index", "a", 2.0), term("k", "x", 1.0)],
            filter: Vec::new(),
            should: Vec::new(),
            must_not: vec![term("_index", "b", 1.0)],
            minimum_should_match: None,
            boost: 1.0,
        });
        let Some(Query::Bool(out)) = run(&query) else {
            panic!("rewritten");
        };
        assert_eq!(out.must[0], Query::MatchAll(MatchAllQuery { boost: 2.0 }));
        assert_eq!(out.must[1], term("k", "x", 1.0));
        assert_eq!(out.must_not[0], Query::MatchNone(MatchNoneQuery));
        assert!(run(&term("k", "a", 1.0)).is_none());
    }
}
