//! Index level limits that apply to the parts of a search request (queries, inner hits and
//! aggregations), and the `index.query.default_field` fill-in.

use quorix_agg::{AggKind, AggTree, TermsFilter};
use quorix_common::{QuorixError, QuorixResult};
use quorix_query::Query;

/// The limits of the indices a request runs on.
pub(crate) struct Limits {
    pub terms_count: usize,
    pub regex_length: usize,
    pub inner_result_window: usize,
    pub adjacency_filters: usize,
}

impl Limits {
    /// The limits that hold on `indices`: the smallest of the ones they set.
    pub(crate) fn of(engine: &crate::engine::SingleNodeEngine, indices: &[String]) -> Self {
        use crate::index_settings as defaults;
        Self {
            terms_count: engine.index_limit(
                indices,
                "max_terms_count",
                defaults::DEFAULT_MAX_TERMS_COUNT,
            ),
            regex_length: engine.index_limit(
                indices,
                "max_regex_length",
                defaults::DEFAULT_MAX_REGEX_LENGTH,
            ),
            inner_result_window: engine.index_limit(
                indices,
                "max_inner_result_window",
                defaults::DEFAULT_MAX_INNER_RESULT_WINDOW,
            ),
            adjacency_filters: engine.index_limit(
                indices,
                "max_adjacency_matrix_filters",
                defaults::DEFAULT_MAX_ADJACENCY_MATRIX_FILTERS,
            ),
        }
    }
}

fn illegal(reason: String) -> QuorixError {
    QuorixError::IllegalArgument { reason }
}

/// Calls `f` for `query` and every query nested in it.
pub(crate) fn visit_mut(
    query: &mut Query,
    f: &mut dyn FnMut(&mut Query) -> QuorixResult<()>,
) -> QuorixResult<()> {
    f(query)?;
    match query {
        Query::Bool(b) => {
            for q in b
                .must
                .iter_mut()
                .chain(b.filter.iter_mut())
                .chain(b.should.iter_mut())
                .chain(b.must_not.iter_mut())
            {
                visit_mut(q, f)?;
            }
        }
        Query::ConstantScore(c) => visit_mut(&mut c.filter, f)?,
        Query::Boosting(b) => {
            visit_mut(&mut b.positive, f)?;
            visit_mut(&mut b.negative, f)?;
        }
        Query::DisMax(d) => {
            for q in &mut d.queries {
                visit_mut(q, f)?;
            }
        }
        Query::FunctionScore(fs) => {
            visit_mut(&mut fs.query, f)?;
            for function in &mut fs.functions {
                if let Some(filter) = function.filter.as_mut() {
                    visit_mut(filter, f)?;
                }
            }
        }
        Query::Nested(n) => visit_mut(&mut n.query, f)?,
        Query::HasChild(n) => visit_mut(&mut n.query, f)?,
        Query::HasParent(n) => visit_mut(&mut n.query, f)?,
        Query::ScriptScore(s) => visit_mut(&mut s.query, f)?,
        Query::Sltr(s) => s.visit_queries_mut(|inner| visit_mut(inner, f))?,
        Query::Pinned(p) => visit_mut(&mut p.organic, f)?,
        Query::Knn(k) => {
            if let Some(filter) = k.filter.as_mut() {
                visit_mut(filter, f)?;
            }
        }
        Query::Neural(n) => {
            if let Some(filter) = n.filter.as_mut() {
                visit_mut(filter, f)?;
            }
        }
        Query::Hybrid(h) => {
            for q in &mut h.queries {
                visit_mut(q, f)?;
            }
            if let Some(filter) = h.filter.as_mut() {
                visit_mut(filter, f)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Read-only twin of [`visit_mut`]: no copy of the request tree is needed for the checks.
fn visit(query: &Query, f: &mut dyn FnMut(&Query) -> QuorixResult<()>) -> QuorixResult<()> {
    f(query)?;
    match query {
        Query::Bool(b) => {
            for q in b
                .must
                .iter()
                .chain(b.filter.iter())
                .chain(b.should.iter())
                .chain(b.must_not.iter())
            {
                visit(q, f)?;
            }
        }
        Query::ConstantScore(c) => visit(&c.filter, f)?,
        Query::Boosting(b) => {
            visit(&b.positive, f)?;
            visit(&b.negative, f)?;
        }
        Query::DisMax(d) => {
            for q in &d.queries {
                visit(q, f)?;
            }
        }
        Query::FunctionScore(fs) => {
            visit(&fs.query, f)?;
            for function in &fs.functions {
                if let Some(filter) = function.filter.as_ref() {
                    visit(filter, f)?;
                }
            }
        }
        Query::Nested(n) => visit(&n.query, f)?,
        Query::HasChild(n) => visit(&n.query, f)?,
        Query::HasParent(n) => visit(&n.query, f)?,
        Query::ScriptScore(s) => visit(&s.query, f)?,
        Query::Sltr(s) => s.model.visit_queries(|inner| visit(inner, f))?,
        Query::Pinned(p) => visit(&p.organic, f)?,
        Query::Knn(k) => {
            if let Some(filter) = k.filter.as_deref() {
                visit(filter, f)?;
            }
        }
        Query::Neural(n) => {
            if let Some(filter) = n.filter.as_deref() {
                visit(filter, f)?;
            }
        }
        Query::Hybrid(h) => {
            for q in &h.queries {
                visit(q, f)?;
            }
            if let Some(filter) = h.filter.as_deref() {
                visit(filter, f)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn inner_hits_window(
    window: usize,
    name: &str,
    max: usize,
    what: &str,
    word: &str,
) -> QuorixResult<()> {
    if window > max {
        return Err(illegal(format!(
            "{what} result window is too large, the {word} [{name}]'s from + size must be less \
             than or equal to: [{max}] but was [{window}]. This limit can be set by changing the \
             [index.max_inner_result_window] index level setting."
        )));
    }
    Ok(())
}

/// Lengths (in UTF-16 units) of the `/regex/` terms of a `query_string` expression.
fn query_string_regex_lengths(text: &str) -> Vec<usize> {
    let mut lengths = Vec::new();
    let mut chars = text.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                chars.next();
            }
            '"' => quoted = !quoted,
            '/' if !quoted => {
                let mut len = 0;
                let mut closed = false;
                while let Some(r) = chars.next() {
                    match r {
                        '\\' => {
                            if let Some(escaped) = chars.next() {
                                len += 1 + escaped.len_utf16();
                            }
                        }
                        '/' => {
                            closed = true;
                            break;
                        }
                        other => len += other.len_utf16(),
                    }
                }
                if closed {
                    lengths.push(len);
                }
            }
            _ => {}
        }
    }
    lengths
}

/// Rejects queries that go over the terms count, the regex length or the inner result window.
pub(crate) fn check_query(query: &Query, limits: &Limits) -> QuorixResult<()> {
    visit(query, &mut |q| {
        match q {
            Query::Terms(t) if t.values.len() > limits.terms_count => {
                return Err(QuorixError::query_creation_failed(illegal(format!(
                    "The number of terms [{}] used in the Terms Query request has exceeded the \
                     allowed maximum of [{}]. This maximum can be set by changing the \
                     [index.max_terms_count] index level setting.",
                    t.values.len(),
                    limits.terms_count
                ))));
            }
            Query::Regexp(r) => {
                let len = r.value.encode_utf16().count();
                if len > limits.regex_length {
                    return Err(QuorixError::query_creation_failed(illegal(format!(
                        "The length of regex [{len}] used in the Regexp Query request has \
                         exceeded the allowed maximum of [{}]. This maximum can be set by \
                         changing the [index.max_regex_length] index level setting.",
                        limits.regex_length
                    ))));
                }
            }
            Query::QueryString(qs) => {
                for len in query_string_regex_lengths(&qs.query) {
                    if len > limits.regex_length {
                        return Err(illegal(format!(
                            "The length of regex [{len}] used in the [query_string] has \
                             exceeded the allowed maximum of [{}]. This maximum can be set by \
                             changing the [index.max_regex_length] index level setting.",
                            limits.regex_length
                        )));
                    }
                }
            }
            Query::Nested(n) => check_inner(n.inner_hits.as_ref(), limits)?,
            Query::HasChild(n) => check_inner(n.inner_hits.as_ref(), limits)?,
            Query::HasParent(n) => check_inner(n.inner_hits.as_ref(), limits)?,
            _ => {}
        }
        Ok(())
    })
}

const EXPENSIVE_QUERIES: &str = "search.allow_expensive_queries";

/// The failure of a query that is expensive, as OpenSearch raises it while it builds the query
/// on a shard.
fn expensive(what: &str) -> QuorixError {
    QuorixError::Generic {
        reason: format!(
            "[{what}] queries cannot be executed when '{EXPENSIVE_QUERIES}' is set to false."
        ),
    }
}

/// What a field is, as far as the expensive queries are concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FieldKind {
    /// A text field with the `min_chars` and `max_chars` of its `index_prefixes`.
    Text(Option<(usize, usize)>),
    Keyword,
    Wildcard,
    FlatObject,
    Other,
}

/// Rejects the queries that run only while `search.allow_expensive_queries` is true.
/// `kind` tells what a field is.
pub(crate) fn check_expensive(query: &Query, kind: &dyn Fn(&str) -> FieldKind) -> QuorixResult<()> {
    let prefix_error = || {
        Err(QuorixError::Generic {
            reason: prefix_reason(),
        })
    };
    visit(query, &mut |q| match q {
        Query::Wildcard(w) if kind(&w.field) == FieldKind::Wildcard => Ok(()),
        Query::Wildcard(_) => Err(expensive("wildcard")),
        Query::Regexp(r) if kind(&r.field) == FieldKind::Wildcard => Ok(()),
        Query::Regexp(_) => Err(expensive("regexp")),
        Query::Fuzzy(_) => Err(expensive("fuzzy")),
        Query::Match(m) if m.fuzzy.is_some() => Err(expensive("fuzzy")),
        Query::MultiMatch(m) if m.fuzzy.is_some() => Err(expensive("fuzzy")),
        Query::MultiMatch(m) if m.query_type == quorix_query::MultiMatchType::BoolPrefix => {
            prefix_error()
        }
        Query::MatchBoolPrefix(_) => prefix_error(),
        Query::Prefix(p) => match kind(&p.field) {
            FieldKind::Wildcard => Ok(()),
            FieldKind::Text(Some((min, max)))
                if (min..=max).contains(&p.value.encode_utf16().count()) =>
            {
                Ok(())
            }
            _ => prefix_error(),
        },
        Query::Range(r)
            if matches!(
                kind(&r.field),
                FieldKind::Text(_) | FieldKind::Keyword | FieldKind::FlatObject
            ) =>
        {
            Err(QuorixError::Generic {
                reason: format!(
                    "[range] queries on [text] or [keyword] fields cannot be executed when \
                     '{EXPENSIVE_QUERIES}' is set to false."
                ),
            })
        }
        Query::Script(_) => Err(expensive("script")),
        Query::ScriptScore(_) => Err(expensive("script score")),
        Query::Nested(_) | Query::HasChild(_) | Query::HasParent(_) | Query::ParentId(_) => {
            Err(expensive("joining"))
        }
        _ => Ok(()),
    })
}

/// The failure of a request that uses `derived` fields while expensive queries are refused.
pub(crate) fn expensive_derived() -> QuorixError {
    QuorixError::Generic {
        reason: format!(
            "[derived field] queries cannot be executed when '{EXPENSIVE_QUERIES}' is set to false."
        ),
    }
}

/// Tells every `query_string` of the query that its wildcard, prefix, regexp and fuzzy terms may
/// not run. They are only known once the string is parsed, which happens per shard.
pub(crate) fn forbid_expensive_query_strings(query: &mut Query) {
    let _ = visit_mut(query, &mut |q| {
        match q {
            Query::QueryString(qs) => qs.allow_expensive = false,
            Query::SimpleQueryString(qs) => qs.allow_expensive = false,
            _ => {}
        }
        Ok(())
    });
}

/// Rejects aggregations whose filters run only while `search.allow_expensive_queries` is true.
pub(crate) fn check_expensive_aggs(
    tree: &AggTree,
    kind: &dyn Fn(&str) -> FieldKind,
) -> QuorixResult<()> {
    let check = |filter: &Query| check_expensive(filter, kind);
    for spec in tree.aggs.values() {
        match &spec.kind {
            AggKind::Filter(f) => check(&f.filter)?,
            AggKind::AdjacencyMatrix(a) => a.filters.values().try_for_each(check)?,
            AggKind::Filters(f) => match &f.filters {
                quorix_agg::FiltersInput::Keyed(map) => map.values().try_for_each(check)?,
                quorix_agg::FiltersInput::Anonymous(list) => list.iter().try_for_each(check)?,
            },
            AggKind::SignificantTerms(s) => s.background_filter.iter().try_for_each(check)?,
            AggKind::SignificantText(s) => s.background_filter.iter().try_for_each(check)?,
            _ => {}
        }
        check_expensive_aggs(&spec.sub_aggs, kind)?;
    }
    Ok(())
}

/// Checks the filter of an aggregation. OpenSearch reports its failure as it is, not as the
/// failure of the search query.
fn check_filter(filter: &Query, limits: &Limits) -> QuorixResult<()> {
    check_query(filter, limits).map_err(|err| match err {
        QuorixError::QueryShard {
            cause: Some(cause), ..
        } => *cause,
        other => other,
    })
}

fn prefix_reason() -> String {
    format!(
        "[prefix] queries cannot be executed when '{EXPENSIVE_QUERIES}' is set to false. For \
         optimised prefix queries on text fields please enable [index_prefixes]."
    )
}

fn check_inner(spec: Option<&quorix_query::InnerHitsSpec>, limits: &Limits) -> QuorixResult<()> {
    if let Some(spec) = spec {
        // The limit message names the definition only when the request gave it a name.
        let name = spec.name.as_deref().unwrap_or("null");
        inner_hits_window(
            spec.from.saturating_add(spec.size),
            name,
            limits.inner_result_window,
            "Inner",
            "inner hit definition's",
        )?;
    }
    Ok(())
}

fn check_pattern(filter: Option<&TermsFilter>, limits: &Limits) -> QuorixResult<()> {
    if let Some(TermsFilter::Pattern(p)) = filter {
        let len = p.encode_utf16().count();
        if limits.regex_length > 0 && len > limits.regex_length {
            return Err(illegal(format!(
                "The length of regex [{len}] used in the request has exceeded the allowed \
                 maximum of [{}]. This maximum can be set by changing the \
                 [index.max_regex_length] index level setting.",
                limits.regex_length
            )));
        }
    }
    Ok(())
}

/// Rejects aggregations that go over the inner result window, the regex length or the number
/// of adjacency matrix filters.
pub(crate) fn check_aggs(tree: &AggTree, limits: &Limits) -> QuorixResult<()> {
    quorix_agg::check_date_formats(tree)?;
    check_agg_limits(tree, limits)
}

fn check_agg_limits(tree: &AggTree, limits: &Limits) -> QuorixResult<()> {
    for (name, spec) in &tree.aggs {
        match &spec.kind {
            AggKind::Metric(quorix_agg::MetricAggSpec::TopHits(t)) => inner_hits_window(
                t.from.saturating_add(t.size),
                name,
                limits.inner_result_window,
                "Top hits",
                "top hits aggregator",
            )?,
            AggKind::AdjacencyMatrix(a) => {
                if a.filters.len() > limits.adjacency_filters {
                    return Err(illegal(format!(
                        "Number of filters is too large, must be less than or equal to: [{}] \
                         but was [{}].This limit can be set by changing the \
                         [index.max_adjacency_matrix_filters] index level setting.",
                        limits.adjacency_filters,
                        a.filters.len()
                    )));
                }
                for filter in a.filters.values() {
                    check_filter(filter, limits)?;
                }
            }
            AggKind::Filter(f) => check_filter(&f.filter, limits)?,
            AggKind::Filters(f) => match &f.filters {
                quorix_agg::FiltersInput::Keyed(map) => {
                    for filter in map.values() {
                        check_filter(filter, limits)?;
                    }
                }
                quorix_agg::FiltersInput::Anonymous(list) => {
                    for filter in list {
                        check_filter(filter, limits)?;
                    }
                }
            },
            AggKind::Terms(t) => {
                check_pattern(t.include.as_ref(), limits)?;
                check_pattern(t.exclude.as_ref(), limits)?;
            }
            AggKind::RareTerms(t) => {
                check_pattern(t.include.as_ref(), limits)?;
                check_pattern(t.exclude.as_ref(), limits)?;
            }
            AggKind::SignificantTerms(t) => {
                check_pattern(t.include.as_ref(), limits)?;
                check_pattern(t.exclude.as_ref(), limits)?;
            }
            AggKind::SignificantText(t) => {
                check_pattern(t.include.as_ref(), limits)?;
                check_pattern(t.exclude.as_ref(), limits)?;
            }
            _ => {}
        }
        check_agg_limits(&spec.sub_aggs, limits)?;
    }
    Ok(())
}

/// Gives `query_string`, `simple_query_string` and `multi_match` queries without fields the
/// `index.query.default_field` fields of the index.
pub(crate) fn fill_default_fields(query: &mut Query, fields: &[String]) {
    let _ = visit_mut(query, &mut |q| {
        match q {
            Query::QueryString(qs) if qs.fields.is_empty() && qs.default_field.is_none() => {
                qs.fields = fields.to_vec();
            }
            Query::SimpleQueryString(qs) if qs.fields.is_empty() => qs.fields = fields.to_vec(),
            Query::MultiMatch(mm) if mm.fields.is_empty() => mm.fields = fields.to_vec(),
            _ => {}
        }
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> Limits {
        Limits {
            terms_count: 2,
            regex_length: 5,
            inner_result_window: 100,
            adjacency_filters: 100,
        }
    }

    #[test]
    fn regex_lengths_skip_quoted_and_escaped_slashes() {
        assert_eq!(query_string_regex_lengths("a /ab+c/ b"), vec![4]);
        assert!(query_string_regex_lengths("\"a/b\" and a\\/b").is_empty());
    }

    #[test]
    fn terms_over_the_limit_are_rejected_with_the_opensearch_message() {
        let q = Query::Terms(quorix_query::TermsQuery {
            field: "f".to_owned(),
            values: vec![quorix_query::TermValue::String("a".to_owned()); 3],
            boost: 1.0,
        });
        let err = check_query(&q, &limits()).unwrap_err().to_string();
        assert!(err.contains(
            "The number of terms [3] used in the Terms Query request has exceeded the allowed \
             maximum of [2]. This maximum can be set by changing the [index.max_terms_count] \
             index level setting."
        ));
    }

    #[test]
    fn filters_inside_function_score_are_checked() {
        let terms = Query::Terms(quorix_query::TermsQuery {
            field: "f".to_owned(),
            values: vec![quorix_query::TermValue::String("a".to_owned()); 3],
            boost: 1.0,
        });
        let query = Query::FunctionScore(quorix_query::FunctionScoreQuery {
            functions: vec![quorix_query::ScoreFunction {
                filter: Some(terms),
                ..Default::default()
            }],
            ..Default::default()
        });
        assert!(check_query(&query, &limits()).is_err());
    }
}
