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
        Query::FunctionScore(fs) => visit_mut(&mut fs.query, f)?,
        Query::Nested(n) => visit_mut(&mut n.query, f)?,
        Query::HasChild(n) => visit_mut(&mut n.query, f)?,
        Query::HasParent(n) => visit_mut(&mut n.query, f)?,
        Query::ScriptScore(s) => visit_mut(&mut s.query, f)?,
        Query::Pinned(p) => visit_mut(&mut p.organic, f)?,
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
    // The walker needs a mutable tree; the checks never change it.
    let mut copy = query.clone();
    visit_mut(&mut copy, &mut |q| {
        match q {
            Query::Terms(t) if t.values.len() > limits.terms_count => {
                return Err(illegal(format!(
                    "The number of terms [{}] used in the Terms Query request has exceeded the \
                     allowed maximum of [{}]. This maximum can be set by changing the \
                     [index.max_terms_count] index level setting.",
                    t.values.len(),
                    limits.terms_count
                )));
            }
            Query::Regexp(r) => {
                let len = r.value.encode_utf16().count();
                if len > limits.regex_length {
                    return Err(illegal(format!(
                        "The length of regex [{len}] used in the Regexp Query request has \
                         exceeded the allowed maximum of [{}]. This maximum can be set by \
                         changing the [index.max_regex_length] index level setting.",
                        limits.regex_length
                    )));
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
            Query::Nested(n) => check_inner(n.inner_hits.as_ref(), &n.path, limits)?,
            Query::HasChild(n) => check_inner(n.inner_hits.as_ref(), &n.type_name, limits)?,
            Query::HasParent(n) => check_inner(n.inner_hits.as_ref(), &n.parent_type, limits)?,
            _ => {}
        }
        Ok(())
    })
}

fn check_inner(
    spec: Option<&quorix_query::InnerHitsSpec>,
    default_name: &str,
    limits: &Limits,
) -> QuorixResult<()> {
    if let Some(spec) = spec {
        let name = spec.name.as_deref().unwrap_or(default_name);
        inner_hits_window(
            spec.from.saturating_add(spec.size),
            name,
            limits.inner_result_window,
            "Inner",
            "inner hit definition",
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
    for (name, spec) in &tree.aggs {
        match &spec.kind {
            AggKind::Metric(quorix_agg::MetricAggSpec::TopHits(t)) => inner_hits_window(
                t.from.saturating_add(t.size),
                name,
                limits.inner_result_window,
                "Top hits",
                "top hits aggregator",
            )?,
            AggKind::AdjacencyMatrix(a) if a.filters.len() > limits.adjacency_filters => {
                return Err(illegal(format!(
                    "Number of filters is too large, must be less than or equal to: [{}] but \
                     was [{}].This limit can be set by changing the \
                     [index.max_adjacency_matrix_filters] index level setting.",
                    limits.adjacency_filters,
                    a.filters.len()
                )));
            }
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
        check_aggs(&spec.sub_aggs, limits)?;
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
}
