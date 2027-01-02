//! Plan-time lowering of leaf queries whose meaning depends on the mapped field type.
//!
//! OpenSearch turns the text of `match`, `match_phrase`, `match_bool_prefix`, `term` and `terms`
//! into one field-type specific query when the query is built: non-text fields analyze the
//! literal as a single keyword and ask the field type for its term query, date fields answer a
//! literal with the range of instants it names, boolean ranges compare the two indexed terms.
//! This pass makes that decision once per query (never per document) and leaves the executor
//! with `term` / `range` leaves it already evaluates with bitsets, windows and filter caches.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::net::IpAddr;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::automaton::RewriteMode;
use crate::dsl::{
    BoolQuery, ConstantScoreQuery, MatchBoolPrefixQuery, MatchPhraseQuery, MatchQuery, PrefixQuery,
    Query, RangeBound, RangeQuery, RangeRelation, RangeValue, TermQuery, TermValue, TermsQuery,
};

const NS_PER_MS: i128 = 1_000_000;
const MS_PER_DAY: i64 = 86_400_000;

/// Field type name of `field` in the first segment that maps it.
pub(crate) fn field_type_of(
    field: &str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Option<String> {
    segments.iter().find_map(|segment| {
        let fid = segment.field_id_by_name(field, sec)?;
        segment
            .field_info(fid, sec)
            .map(|info| info.field_type.clone())
    })
}

/// Explicit mapped `format` of the date field `field` in the first segment that maps it. Query
/// literals on that field are read with this format instead of the default date format.
fn date_format_of(
    field: &str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Option<String> {
    segments.iter().find_map(|segment| {
        let fid = segment.field_id_by_name(field, sec)?;
        segment.field_info(fid, sec)?;
        segment.date_format(fid, sec)
    })
}

/// Glob match with `*` (any run), `?` (one character) and `\\` escapes, over whole strings.
pub(crate) fn glob_matches(pattern: &str, text: &str, case_insensitive: bool) -> bool {
    fn fold(c: char, ci: bool) -> char {
        if ci { c.to_ascii_lowercase() } else { c }
    }
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut p, mut t) = (0_usize, 0_usize);
    let mut star: Option<(usize, usize)> = None;
    while t < txt.len() {
        let step = match pat.get(p) {
            Some('*') => {
                star = Some((p, t));
                p += 1;
                continue;
            }
            Some('?') => Some(1),
            Some('\\') if p + 1 < pat.len() => {
                (fold(pat[p + 1], case_insensitive) == fold(txt[t], case_insensitive)).then_some(2)
            }
            Some(c) => (fold(*c, case_insensitive) == fold(txt[t], case_insensitive)).then_some(1),
            None => None,
        };
        if let Some(width) = step {
            p += width;
            t += 1;
        } else if let Some((sp, st)) = star {
            p = sp + 1;
            t = st + 1;
            star = Some((sp, st + 1));
        } else {
            return false;
        }
    }
    while pat.get(p) == Some(&'*') {
        p += 1;
    }
    p == pat.len()
}

/// Field a `constant_keyword` answer can be given for, when `query` is a leaf over one field.
#[must_use]
pub fn constant_keyword_leaf_field(query: &Query) -> Option<&str> {
    Some(match query {
        Query::Term(q) => &q.field,
        Query::Terms(q) => &q.field,
        Query::Match(q) => &q.field,
        Query::MatchPhrase(q) => &q.field,
        Query::Prefix(q) => &q.field,
        Query::Wildcard(q) => &q.field,
        Query::Regexp(q) => &q.field,
        Query::Fuzzy(q) => &q.field,
        Query::Range(q) => &q.field,
        Query::Exists(q) => &q.field,
        _ => return None,
    })
}

/// Answers a leaf query on a `constant_keyword` field that holds `value`: every document carries
/// the value, so the query matches all documents or none, with the query boost as the score.
#[must_use]
pub fn constant_keyword_answer(query: &Query, value: &str) -> Option<Query> {
    let (hit, boost) = match query {
        Query::Term(q) => (q.value.as_term_string() == value, q.boost),
        Query::Terms(q) => (
            q.values.iter().any(|v| v.as_term_string() == value),
            q.boost,
        ),
        Query::Match(q) => (q.query == value, q.boost),
        Query::MatchPhrase(q) => (q.query == value, q.boost),
        Query::Prefix(q) => (value.starts_with(q.value.as_str()), q.boost),
        Query::Wildcard(q) => (glob_matches(&q.value, value, q.case_insensitive), q.boost),
        Query::Exists(q) => (true, q.boost),
        Query::Regexp(q) => {
            let dfa = crate::automaton::compile_regexp(
                &q.value,
                q.flags,
                q.case_insensitive,
                q.max_determinized_states,
            )
            .ok()?;
            (dfa.matches(value.as_bytes()), q.boost)
        }
        Query::Range(q) => {
            let above = match &q.lower {
                RangeBound::Unbounded => true,
                RangeBound::Included(v) => value >= v.as_keyword_string().as_ref(),
                RangeBound::Excluded(v) => value > v.as_keyword_string().as_ref(),
            };
            let below = match &q.upper {
                RangeBound::Unbounded => true,
                RangeBound::Included(v) => value <= v.as_keyword_string().as_ref(),
                RangeBound::Excluded(v) => value < v.as_keyword_string().as_ref(),
            };
            (above && below, q.boost)
        }
        _ => return None,
    };
    Some(if hit {
        Query::match_all().with_boost_multiplied(boost)
    } else {
        Query::match_none()
    })
}

/// Normalizer filter list of the `keyword` field `field`, when it is mapped with a normalizer.
fn normalizer_of(
    field: &str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Option<String> {
    segments.iter().find_map(|segment| {
        let fid = segment.field_id_by_name(field, sec)?;
        segment.keyword_normalizer(fid, sec)
    })
}

/// Normalizes literal runs of a wildcard pattern with `filters`, leaving `*`, `?` and `\x`
/// escapes verbatim (mirrors OpenSearch `StringFieldType.normalizeWildcardPattern`).
pub(crate) fn normalize_wildcard_pattern<'a>(pattern: &'a str, filters: &str) -> Cow<'a, str> {
    if filters.is_empty() {
        return Cow::Borrowed(pattern);
    }
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len());
    let mut changed = false;
    let mut run_start = 0_usize;
    let mut i = 0_usize;
    let flush = |chunk: &str, out: &mut String, changed: &mut bool| {
        if !chunk.is_empty() {
            let norm = quorix_index::apply_normalizer_filters(filters, Cow::Borrowed(chunk));
            if matches!(norm, Cow::Owned(_)) {
                *changed = true;
            }
            out.push_str(&norm);
        }
    };
    while i < bytes.len() {
        match bytes[i] {
            b'*' | b'?' => {
                flush(&pattern[run_start..i], &mut out, &mut changed);
                out.push(bytes[i] as char);
                i += 1;
                run_start = i;
            }
            b'\\' => {
                flush(&pattern[run_start..i], &mut out, &mut changed);
                let end = if i + 1 < bytes.len() {
                    let ch = pattern[i + 1..].chars().next().map_or(0, char::len_utf8);
                    i + 1 + ch
                } else {
                    bytes.len()
                };
                out.push_str(&pattern[i..end]);
                i = end;
                run_start = i;
            }
            _ => i += 1,
        }
    }
    flush(&pattern[run_start..], &mut out, &mut changed);
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(pattern)
    }
}

/// Literal `text` read the way the normalizer of `field` indexes values, borrowed when the
/// field has no normalizer or the text is already normal.
pub(crate) fn normalized_text<'a>(
    field: &str,
    text: &'a str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Cow<'a, str> {
    match normalizer_of(field, segments, sec) {
        Some(filters) => quorix_index::apply_normalizer_filters(&filters, Cow::Borrowed(text)),
        None => Cow::Borrowed(text),
    }
}

/// Points the leaf at the mapped name of its field: a query string names fields as the user
/// wrote them, so an `alias` resolves to the field it stands for.
fn resolve_leaf_field(
    mut query: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Query {
    let field = match &mut query {
        Query::Term(q) => &mut q.field,
        Query::Terms(q) => &mut q.field,
        Query::Match(q) => &mut q.field,
        Query::MatchPhrase(q) => &mut q.field,
        Query::MatchBoolPrefix(q) => &mut q.field,
        Query::Range(q) => &mut q.field,
        _ => return query,
    };
    let mapped = segments.iter().find_map(|segment| {
        let fid = segment.field_id_by_name(field, sec)?;
        segment.field_info(fid, sec).map(|info| info.name.clone())
    });
    if let Some(name) = mapped
        && name != *field
    {
        *field = name;
    }
    query
}

/// Whether `text` is a value of the field. Fields that take any text accept everything.
pub(crate) fn text_fits_field(
    field: &str,
    text: &str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> bool {
    let Some(kind) = field_type_of(field, segments, sec) else {
        return true;
    };
    let text = text.trim();
    if is_date_type(&kind) {
        let format = mapped_format(field, &kind, segments, sec);
        return exact_leaf(field, &kind, text, format.as_deref(), 1.0).is_some();
    }
    text_fits_type(&kind, text)
}

/// Fails a text query whose text is no value of a numeric, boolean or ip field, as OpenSearch
/// does when it builds the query for that index.
fn reject_unfit_text(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<()> {
    reject_unfit_leaf(query, &|field| field_type_of(field, segments, sec))
}

/// Applies the check of text values to all clauses of `query` with the field types of a mapping.
/// An index without segments has no other place that reads the values.
pub fn reject_unfit_values(
    query: &Query,
    type_of: &dyn Fn(&str) -> Option<String>,
) -> QuorixResult<()> {
    let all = |queries: &[Query]| {
        queries
            .iter()
            .try_for_each(|clause| reject_unfit_values(clause, type_of))
    };
    match query {
        Query::Bool(q) => {
            all(&q.must)?;
            all(&q.filter)?;
            all(&q.should)?;
            all(&q.must_not)
        }
        Query::DisMax(q) => all(&q.queries),
        Query::ConstantScore(q) => reject_unfit_values(&q.filter, type_of),
        Query::Boosting(q) => {
            reject_unfit_values(&q.positive, type_of)?;
            reject_unfit_values(&q.negative, type_of)
        }
        Query::FunctionScore(q) => reject_unfit_values(&q.query, type_of),
        _ => reject_unfit_leaf(query, type_of),
    }
}

fn reject_unfit_leaf(query: &Query, type_of: &dyn Fn(&str) -> Option<String>) -> QuorixResult<()> {
    let (field, texts): (&str, Vec<&str>) = match query {
        Query::Term(q) => match &q.value {
            TermValue::String(text) => (&q.field, vec![text.as_str()]),
            _ => return Ok(()),
        },
        Query::Terms(q) => (
            &q.field,
            q.values
                .iter()
                .filter_map(|v| match v {
                    TermValue::String(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
        ),
        Query::Match(q) if !q.lenient && q.fuzzy.is_none() => (&q.field, vec![q.query.as_str()]),
        Query::MatchPhrase(q) => (&q.field, vec![q.query.as_str()]),
        _ => return Ok(()),
    };
    let Some(kind) = type_of(field) else {
        return Ok(());
    };
    let Some(unfit) = texts
        .iter()
        .map(|text| text.trim())
        .find(|text| !text_fits_type(&kind, text))
    else {
        return Ok(());
    };
    let reason = match kind.as_str() {
        "boolean" => format!("Can't parse boolean value [{unfit}], expected [true] or [false]"),
        "ip" => format!("'{unfit}' is not an IP string literal."),
        _ => format!("For input string: \"{unfit}\""),
    };
    Err(QuorixError::query_creation_failed(
        QuorixError::IllegalArgument { reason },
    ))
}

/// Whether trimmed `text` is a value of a numeric, boolean or ip type; other types take any text.
fn text_fits_type(kind: &str, text: &str) -> bool {
    match kind {
        "boolean" => matches!(text, "true" | "false" | ""),
        "ip" => {
            text.parse::<std::net::IpAddr>().is_ok()
                || quorix_index::IpRange::parse_cidr(text).is_ok()
        }
        _ => !is_numeric_type(kind) || text.parse::<f64>().is_ok(),
    }
}

fn is_date_type(field_type: &str) -> bool {
    matches!(field_type, "date" | "date_nanos")
}

fn is_numeric_type(field_type: &str) -> bool {
    matches!(
        field_type,
        "long"
            | "integer"
            | "short"
            | "byte"
            | "float"
            | "double"
            | "half_float"
            | "scaled_float"
            | "unsigned_long"
            | "token_count"
    )
}

/// Keyword-like types whose whole literal is the single term.
pub(crate) fn is_keyword_like(field_type: &str) -> bool {
    matches!(
        field_type,
        "keyword" | "constant_keyword" | "wildcard" | "flat_object"
    )
}

/// `true` when the analyzer override does not change the single-keyword reading of the literal.
pub(crate) fn keyword_reading(analyzer: Option<&String>) -> bool {
    analyzer.is_none_or(|a| a == "keyword")
}

fn term_leaf(field: &str, text: &str, boost: f32) -> Query {
    Query::Term(TermQuery {
        doc_freq: None,
        field: field.to_owned(),
        value: TermValue::String(text.to_owned()),
        boost,
    })
}

/// Range leaf over the instants a date literal names, in the unit of the field.
fn date_point_leaf(
    field: &str,
    text: &str,
    nanos: bool,
    format: Option<&str>,
    boost: f32,
) -> Option<Query> {
    let (lo, hi) = date_literal_bounds(text, nanos, format)?;
    Some(Query::Range(RangeQuery {
        relation: crate::dsl::RangeRelation::Intersects,
        field: field.to_owned(),
        lower: RangeBound::Included(date_value(lo, nanos)),
        upper: RangeBound::Included(date_value(hi, nanos)),
        boost,
    }))
}

fn date_value(point: i128, nanos: bool) -> RangeValue {
    if nanos {
        RangeValue::Int(i64::try_from(point).unwrap_or(if point < 0 { i64::MIN } else { i64::MAX }))
    } else {
        RangeValue::DateMillis(i64::try_from(point).unwrap_or(if point < 0 {
            i64::MIN
        } else {
            i64::MAX
        }))
    }
}

/// Inclusive `(lo, hi)` of a date literal (a date, a partial date, or date math) in the unit of
/// the field: epoch nanoseconds for `date_nanos`, epoch milliseconds for `date`. `format` is the
/// explicit mapped format of the field; without it the default date formats apply.
fn date_literal_bounds(text: &str, nanos: bool, format: Option<&str>) -> Option<(i128, i128)> {
    let text = text.trim();
    if text.contains("||") || text.starts_with("now") {
        let lo = crate::dsl::parser::eval_date_math_millis(text, format, false)?;
        let hi = crate::dsl::parser::eval_date_math_millis(text, format, true)?;
        return Some(if nanos {
            (
                i128::from(lo) * NS_PER_MS,
                i128::from(hi) * NS_PER_MS + (NS_PER_MS - 1),
            )
        } else {
            (i128::from(lo), i128::from(hi))
        });
    }
    if let Some(format) = format {
        return mapped_format_bounds(text, nanos, format);
    }
    let bounds = quorix_index::parse_date_literal_bounds(text).or_else(|| {
        // Dynamically detected `yyyy/MM/dd` fields carry no explicit format.
        let lo = quorix_index::parse_slash_date(text)?;
        let span = if text.len() == 10 { MS_PER_DAY } else { 1_000 };
        Some((
            i128::from(lo) * NS_PER_MS,
            i128::from(lo + span - 1) * NS_PER_MS + (NS_PER_MS - 1),
        ))
    })?;
    Some(if nanos {
        bounds
    } else {
        (
            bounds.0.div_euclid(NS_PER_MS),
            bounds.1.div_euclid(NS_PER_MS),
        )
    })
}

/// Bounds of `text` read with a mapped date `format`, in the unit of the field.
fn mapped_format_bounds(text: &str, nanos: bool, format: &str) -> Option<(i128, i128)> {
    let (lo, hi) = quorix_index::parse_date_format_bounds(text, format)?;
    Some(if nanos {
        (lo, hi)
    } else {
        (lo.div_euclid(NS_PER_MS), hi.div_euclid(NS_PER_MS))
    })
}

/// A date bound of a `range` query in the unit of the field, or `None` to keep it unchanged.
fn date_range_bound(
    bound: &RangeBound,
    is_upper: bool,
    nanos: bool,
    format: Option<&str>,
) -> Option<RangeBound> {
    let (value, inclusive) = match bound {
        RangeBound::Included(v) => (v, true),
        RangeBound::Excluded(v) => (v, false),
        RangeBound::Unbounded => return None,
    };
    let converted = match value {
        RangeValue::Keyword(text) => {
            // A bound that must not be reached rounds a partial date to the far edge of the
            // period it names: `gt` and `lte` round up, `gte` and `lt` round down.
            let (lo, hi) = date_literal_bounds(text, nanos, format)?;
            date_value(if is_upper == inclusive { hi } else { lo }, nanos)
        }
        // A bare number is read as text with the mapped format (`epoch_second`, `yyyyMMdd`, ...);
        // by default four digits are a year and anything else is epoch milliseconds.
        RangeValue::Int(n) => match date_literal_bounds(&n.to_string(), nanos, format) {
            Some((lo, hi)) => date_value(if is_upper == inclusive { hi } else { lo }, nanos),
            None if nanos => date_value(i128::from(*n) * NS_PER_MS, true),
            None => return None,
        },
        // Epoch text with a fraction, such as `"1700265599.5"`.
        RangeValue::Float(n) => {
            let (lo, hi) = date_literal_bounds(&n.to_string(), nanos, format)?;
            date_value(if is_upper == inclusive { hi } else { lo }, nanos)
        }
        RangeValue::DateMillis(ms) if nanos => date_value(i128::from(*ms) * NS_PER_MS, true),
        _ => return None,
    };
    Some(if inclusive {
        RangeBound::Included(converted)
    } else {
        RangeBound::Excluded(converted)
    })
}

/// Index of a boolean term in the indexed order (`false` before `true`).
fn bool_ordinal(value: &RangeValue) -> Option<u8> {
    match value {
        RangeValue::Keyword(text) => match text.as_str() {
            "false" => Some(0),
            "true" => Some(1),
            _ => None,
        },
        _ => None,
    }
}

fn lower_boolean_range(q: &RangeQuery) -> Option<Query> {
    let bound_ordinal = |bound: &RangeBound| -> Option<Option<(u8, bool)>> {
        match bound {
            RangeBound::Unbounded => Some(None),
            RangeBound::Included(v) => bool_ordinal(v).map(|o| Some((o, true))),
            RangeBound::Excluded(v) => bool_ordinal(v).map(|o| Some((o, false))),
        }
    };
    let lower = bound_ordinal(&q.lower)?;
    let upper = bound_ordinal(&q.upper)?;
    let mut should = Vec::new();
    for (ordinal, text) in [(0_u8, "false"), (1_u8, "true")] {
        let above_lower =
            lower.is_none_or(|(o, inclusive)| ordinal > o || (inclusive && ordinal == o));
        let below_upper =
            upper.is_none_or(|(o, inclusive)| ordinal < o || (inclusive && ordinal == o));
        if above_lower && below_upper {
            should.push(term_leaf(&q.field, text, 1.0));
        }
    }
    if should.is_empty() {
        return Some(Query::match_none());
    }
    Some(Query::ConstantScore(ConstantScoreQuery {
        filter: Box::new(Query::Bool(BoolQuery {
            should,
            ..BoolQuery::default()
        })),
        boost: q.boost,
    }))
}

/// The leaf `query` as the executor sees it over `segments`: dates read with the field format,
/// aliases resolved, a `constant_keyword` answered. Used to decide whether an index can match.
///
/// # Errors
/// When the leaf does not fit its field.
pub fn lower_leaf_for_pruning(
    query: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Query> {
    lower_typed_leaf(query, segments, sec)
}

/// Lowers one leaf query by the type of its field; any other query is returned unchanged.
pub(crate) fn lower_typed_leaf(
    query: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Query> {
    let query = resolve_leaf_field(query, segments, sec);
    if let Some(field) = constant_keyword_leaf_field(&query)
        && let Some(answer) = segments.iter().find_map(|segment| {
            segment
                .constant_keywords(sec)
                .into_iter()
                .find(|(name, _)| name == field)
                .and_then(|(_, value)| constant_keyword_answer(&query, &value))
        })
    {
        return Ok(answer);
    }
    if let Some(lowered) = lower_range_field_leaf(&query, segments, sec)? {
        return Ok(lowered);
    }
    reject_unfit_text(&query, segments, sec)?;
    if let Some(meta_answer) = lower_metadata_leaf(&query)? {
        return Ok(meta_answer);
    }
    match &query {
        Query::Prefix(q) => {
            if q.field.ends_with(quorix_index::INDEX_PREFIX_SUFFIX) {
                return Ok(term_leaf(&q.field, &q.value, q.boost));
            }
            if let Some(filters) = normalizer_of(&q.field, segments, sec)
                && let Cow::Owned(normal) =
                    quorix_index::apply_normalizer_filters(&filters, Cow::Borrowed(&q.value))
            {
                let mut out = q.clone();
                out.value = normal;
                return Ok(Query::Prefix(out));
            }
        }
        Query::Wildcard(q) => {
            if q.field.ends_with(quorix_index::INDEX_PREFIX_SUFFIX)
                && matches!(
                    q.rewrite,
                    RewriteMode::ScoringBoolean | RewriteMode::ConstantScoreBoolean
                )
            {
                let mut out = q.clone();
                out.rewrite = RewriteMode::ConstantScore;
                return Ok(Query::Wildcard(out));
            }
            // OpenSearch normalizes wildcard patterns on keyword fields even with `case_insensitive`.
            if let Some(filters) = normalizer_of(&q.field, segments, sec)
                && let Cow::Owned(normal) = normalize_wildcard_pattern(&q.value, &filters)
            {
                let mut out = q.clone();
                out.value = normal;
                return Ok(Query::Wildcard(out));
            }
        }
        Query::Term(q) => {
            let Some(field_type) = field_type_of(&q.field, segments, sec) else {
                return Ok(query);
            };
            if field_type == "completion" {
                return Ok(Query::MatchNone(crate::dsl::MatchNoneQuery));
            }
            if is_date_type(&field_type) {
                let format = date_format_of(&q.field, segments, sec);
                if let Some(text) = date_term_text(&q.value)
                    && let Some(leaf) = date_point_leaf(
                        &q.field,
                        &text,
                        field_type == "date_nanos",
                        format.as_deref(),
                        q.boost,
                    )
                {
                    return Ok(leaf);
                }
            }
            if field_type == "ip"
                && let TermValue::String(text) = &q.value
                && !text_fits_field(&q.field, text, segments, sec)
            {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("'{}' is not an IP string literal.", text.trim()),
                    },
                ));
            }
            if let TermValue::String(text) = &q.value
                && let Cow::Owned(normal) = normalized_text(&q.field, text, segments, sec)
            {
                return Ok(term_leaf(&q.field, &normal, q.boost));
            }
        }
        Query::Terms(q) => {
            let Some(field_type) = field_type_of(&q.field, segments, sec) else {
                return Ok(query);
            };
            if is_date_type(&field_type) {
                let format = date_format_of(&q.field, segments, sec);
                return Ok(
                    lower_date_terms(q, field_type == "date_nanos", format.as_deref())
                        .unwrap_or(query),
                );
            }
            if field_type == "boolean" && !q.values.is_empty() {
                let should = q
                    .values
                    .iter()
                    .map(|v| {
                        Query::Term(TermQuery {
                            doc_freq: None,
                            field: q.field.clone(),
                            value: v.clone(),
                            boost: 1.0,
                        })
                    })
                    .collect();
                return Ok(Query::Bool(BoolQuery {
                    should,
                    boost: q.boost,
                    ..BoolQuery::default()
                }));
            }
        }
        Query::Match(q) => return Ok(lower_match(q, &query, segments, sec)),
        Query::MatchPhrase(q) => return Ok(lower_match_phrase(q, &query, segments, sec)),
        Query::MatchBoolPrefix(q) => return Ok(lower_bool_prefix(q, &query, segments, sec)),
        Query::Range(q) => {
            let Some(field_type) = field_type_of(&q.field, segments, sec) else {
                return Ok(query);
            };
            if is_date_type(&field_type) {
                let nanos = field_type == "date_nanos";
                let format = date_format_of(&q.field, segments, sec);
                let lower = date_range_bound(&q.lower, false, nanos, format.as_deref());
                let upper = date_range_bound(&q.upper, true, nanos, format.as_deref());
                if lower.is_some() || upper.is_some() {
                    let mut out = q.clone();
                    out.lower = lower.unwrap_or_else(|| q.lower.clone());
                    out.upper = upper.unwrap_or_else(|| q.upper.clone());
                    return Ok(Query::Range(out));
                }
            } else if field_type == "boolean"
                && let Some(lowered) = lower_boolean_range(q)
            {
                return Ok(lowered);
            }
        }
        _ => {}
    }
    Ok(query)
}

/// Text of a `term` / `terms` value on a date field. Numbers are read as text with the format of
/// the field (`epoch_second`, `yyyyMMdd`, ...).
fn date_term_text(value: &TermValue) -> Option<String> {
    match value {
        TermValue::String(text) => Some(text.clone()),
        TermValue::Int(n) => Some(n.to_string()),
        TermValue::Uint(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Reads the date texts of a leaf on a date field; `None` when nothing changes.
pub(crate) fn lower_dates(query: &Query, nanos: bool, format: Option<&str>) -> Option<Query> {
    match query {
        Query::Term(q) => {
            date_point_leaf(&q.field, &date_term_text(&q.value)?, nanos, format, q.boost)
        }
        Query::Match(q) => date_point_leaf(&q.field, &q.query, nanos, format, q.boost),
        Query::MatchPhrase(q) => date_point_leaf(&q.field, &q.query, nanos, format, q.boost),
        Query::Terms(q) => lower_date_terms(q, nanos, format),
        Query::Range(q) => {
            let mut out = q.clone();
            if let Some(bound) = date_range_bound(&q.lower, false, nanos, format) {
                out.lower = bound;
            }
            if let Some(bound) = date_range_bound(&q.upper, true, nanos, format) {
                out.upper = bound;
            }
            Some(Query::Range(out))
        }
        _ => None,
    }
}

fn lower_date_terms(q: &TermsQuery, nanos: bool, format: Option<&str>) -> Option<Query> {
    let mut leaves = Vec::with_capacity(q.values.len());
    let mut changed = false;
    for value in &q.values {
        let leaf = match date_term_text(value) {
            Some(text) => {
                let leaf = date_point_leaf(&q.field, &text, nanos, format, 1.0)?;
                changed = true;
                leaf
            }
            None => Query::Term(TermQuery {
                doc_freq: None,
                field: q.field.clone(),
                value: value.clone(),
                boost: 1.0,
            }),
        };
        leaves.push(leaf);
    }
    if !changed {
        return None;
    }
    Some(Query::ConstantScore(ConstantScoreQuery {
        filter: Box::new(Query::Bool(BoolQuery {
            should: leaves,
            ..BoolQuery::default()
        })),
        boost: q.boost,
    }))
}

/// Mapped date format of `field` when it is a date field, `None` otherwise.
fn mapped_format(
    field: &str,
    field_type: &str,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Option<String> {
    if is_date_type(field_type) {
        date_format_of(field, segments, sec)
    } else {
        None
    }
}

/// The single-term reading of a literal on a non-text field: the term query of the field type.
fn exact_leaf(
    field: &str,
    field_type: &str,
    text: &str,
    format: Option<&str>,
    boost: f32,
) -> Option<Query> {
    if is_date_type(field_type) {
        return date_point_leaf(field, text, field_type == "date_nanos", format, boost);
    }
    let token = text.trim();
    if field_type == "ip" && token.contains('/') {
        return Some(term_leaf(field, token, boost));
    }
    None
}

/// Handles `_id`, `_index`, and `_routing` (mapped internally to `_quorix_routing`) query rules
/// matching OpenSearch 3.10.1's `IdFieldMapper`, `IndexFieldMapper`, and `RoutingFieldMapper`.
fn lower_metadata_leaf(query: &Query) -> QuorixResult<Option<Query>> {
    let phrase_prefix_err = |field: &str| {
        Err(QuorixError::query_creation_failed(
            QuorixError::QueryShard {
                reason: format!(
                    "Can only use phrase prefix queries on text fields - not on [{field}] which is of type [{field}]"
                ),
                cause: None,
            },
        ))
    };
    let pattern_err = |kind: &str, field: &str| {
        Err(QuorixError::query_creation_failed(
            crate::exec::term_pattern_type_error(kind, field, field),
        ))
    };
    match query {
        Query::Match(q) if q.field == "_id" => {
            if q.query.is_empty() {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: "Ids can't be empty".to_owned(),
                    },
                ));
            }
            Ok(Some(Query::Ids(crate::dsl::IdsQuery {
                values: vec![q.query.clone()],
                boost: q.boost,
            })))
        }
        Query::MatchPhrase(q) if q.field == "_id" => {
            if q.query.is_empty() {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: "Ids can't be empty".to_owned(),
                    },
                ));
            }
            Ok(Some(Query::Ids(crate::dsl::IdsQuery {
                values: vec![q.query.clone()],
                boost: q.boost,
            })))
        }
        Query::MatchPhrasePrefix(q) => match q.field.as_str() {
            "_id" => phrase_prefix_err("_id"),
            "_index" => phrase_prefix_err("_index"),
            "_routing" | "_quorix_routing" => phrase_prefix_err("_routing"),
            _ => Ok(None),
        },
        Query::MatchBoolPrefix(q)
            if matches!(
                q.field.as_str(),
                "_id" | "_index" | "_routing" | "_quorix_routing"
            ) =>
        {
            Ok(Some(Query::match_none()))
        }
        Query::Prefix(q) if q.field == "_id" => pattern_err("prefix", "_id"),
        Query::Wildcard(q) if q.field == "_id" => pattern_err("wildcard", "_id"),
        Query::Regexp(q) if q.field == "_id" => pattern_err("regexp", "_id"),
        Query::Regexp(q) if q.field == "_index" => pattern_err("regexp", "_index"),
        Query::Fuzzy(q) if q.field == "_id" => pattern_err("fuzzy", "_id"),
        Query::Fuzzy(q) if q.field == "_index" => pattern_err("fuzzy", "_index"),
        _ => Ok(None),
    }
}

fn lower_match(
    q: &MatchQuery,
    original: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Query {
    if !keyword_reading(q.analyzer.as_ref()) {
        return original.clone();
    }
    if q.field.ends_with(quorix_index::INDEX_PREFIX_SUFFIX) {
        return original.clone();
    }
    let Some(field_type) = field_type_of(&q.field, segments, sec) else {
        return original.clone();
    };
    if is_keyword_like(&field_type) {
        if let Cow::Owned(normal) = normalized_text(&q.field, &q.query, segments, sec) {
            let mut out = q.clone();
            out.query = normal;
            return Query::Match(out);
        }
        return original.clone();
    }
    let format = mapped_format(&q.field, &field_type, segments, sec);
    exact_leaf(&q.field, &field_type, &q.query, format.as_deref(), q.boost)
        .unwrap_or_else(|| original.clone())
}

fn lower_match_phrase(
    q: &MatchPhraseQuery,
    original: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Query {
    if !keyword_reading(q.analyzer.as_ref()) {
        return original.clone();
    }
    if q.field.ends_with(quorix_index::INDEX_PREFIX_SUFFIX) {
        return original.clone();
    }
    let Some(field_type) = field_type_of(&q.field, segments, sec) else {
        return original.clone();
    };
    if is_keyword_like(&field_type) {
        let text = normalized_text(&q.field, &q.query, segments, sec);
        return term_leaf(&q.field, &text, q.boost);
    }
    if matches!(field_type.as_str(), "boolean" | "ip") || is_numeric_type(&field_type) {
        let token = q.query.trim();
        if !token.is_empty() && !token.contains(char::is_whitespace) {
            let format = mapped_format(&q.field, &field_type, segments, sec);
            return exact_leaf(&q.field, &field_type, token, format.as_deref(), q.boost)
                .unwrap_or_else(|| term_leaf(&q.field, token, q.boost));
        }
        return original.clone();
    }
    let format = mapped_format(&q.field, &field_type, segments, sec);
    exact_leaf(&q.field, &field_type, &q.query, format.as_deref(), q.boost)
        .unwrap_or_else(|| original.clone())
}

fn lower_bool_prefix(
    q: &MatchBoolPrefixQuery,
    original: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Query {
    if !keyword_reading(q.analyzer.as_ref()) {
        return original.clone();
    }
    if q.field.ends_with(quorix_index::INDEX_PREFIX_SUFFIX) {
        return original.clone();
    }
    let Some(field_type) = field_type_of(&q.field, segments, sec) else {
        return original.clone();
    };
    if is_keyword_like(&field_type) {
        // The keyword analyzer makes the whole value one term, and that term is the prefix.
        let text = normalized_text(&q.field, &q.query, segments, sec);
        return Query::Prefix(PrefixQuery {
            rewrite: RewriteMode::ConstantScore,
            field: q.field.clone(),
            value: text.into_owned(),
            boost: q.boost,
        });
    }
    if matches!(field_type.as_str(), "boolean" | "ip")
        || is_numeric_type(&field_type)
        || is_date_type(&field_type)
    {
        let token = q.query.trim();
        if token.is_empty() {
            return original.clone();
        }
        let format = mapped_format(&q.field, &field_type, segments, sec);
        return exact_leaf(&q.field, &field_type, token, format.as_deref(), q.boost)
            .unwrap_or_else(|| term_leaf(&q.field, token, q.boost));
    }
    original.clone()
}

// ---------------------------------------------------------------------------------------------
// Range-typed fields (`integer_range`, `long_range`, `float_range`, `double_range`,
// `date_range`, `ip_range`)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeFieldKind {
    Integer,
    Float,
    Date,
    Ip,
}

fn range_field_kind(field_type: &str) -> Option<RangeFieldKind> {
    match field_type {
        "integer_range" | "long_range" => Some(RangeFieldKind::Integer),
        "float_range" | "double_range" => Some(RangeFieldKind::Float),
        "date_range" => Some(RangeFieldKind::Date),
        "ip_range" => Some(RangeFieldKind::Ip),
        _ => None,
    }
}

/// Order-preserving integer key of a double (consecutive keys are consecutive doubles).
fn float_key(v: f64) -> i128 {
    let bits = v.to_bits();
    i128::from(if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1 << 63)
    })
}

fn ip_key(addr: IpAddr) -> i128 {
    let key = u128::from_be_bytes(quorix_index::encode_ip_key(addr));
    (key ^ (1_u128 << 127)) as i128
}

/// Key of a stored bound text; dates take the earliest instant of a lower bound and the latest
/// of an upper bound.
fn stored_bound_key(kind: RangeFieldKind, text: &str, is_upper: bool) -> Option<i128> {
    match kind {
        RangeFieldKind::Integer => text.trim().parse::<i64>().ok().map(i128::from),
        RangeFieldKind::Float => text.trim().parse::<f64>().ok().map(float_key),
        RangeFieldKind::Date => {
            let (lo, hi) = date_literal_bounds(text, false, None)?;
            Some(if is_upper { hi } else { lo })
        }
        RangeFieldKind::Ip => text.trim().parse::<IpAddr>().ok().map(ip_key),
    }
}

/// Inclusive `(lo, hi)` keys of a stored `[lo,hi)` term; `*` is unbounded.
fn parse_stored_range(kind: RangeFieldKind, term: &str) -> Option<(i128, i128)> {
    let open = term.chars().next()?;
    let close = term.chars().last()?;
    if term.len() < 3 {
        return None;
    }
    let (lo, hi) = term[1..term.len() - 1].split_once(',')?;
    let lo = if lo == "*" {
        i128::MIN
    } else {
        stored_bound_key(kind, lo, false)? + i128::from(open == '(')
    };
    let hi = if hi == "*" {
        i128::MAX
    } else {
        stored_bound_key(kind, hi, true)? - i128::from(close == ')')
    };
    Some((lo, hi))
}

/// Key of a query literal; `round_up` picks the latest instant of a partial date.
fn query_bound_key(
    kind: RangeFieldKind,
    value: &RangeValue,
    round_up: bool,
    format: Option<&str>,
) -> Option<i128> {
    let text_key = |text: &str| -> Option<i128> {
        match kind {
            RangeFieldKind::Date => {
                let (lo, hi) = date_literal_bounds(text, false, format)?;
                Some(if round_up { hi } else { lo })
            }
            _ => stored_bound_key(kind, text, round_up),
        }
    };
    let number = |v: f64| -> Option<i128> {
        match kind {
            RangeFieldKind::Float => Some(float_key(v)),
            RangeFieldKind::Integer | RangeFieldKind::Date => {
                let rounded = if round_up { v.floor() } else { v.ceil() };
                (rounded.is_finite() && rounded.abs() < 1.0e38).then_some(rounded as i128)
            }
            RangeFieldKind::Ip => None,
        }
    };
    match value {
        RangeValue::Int(v) | RangeValue::DateMillis(v) if kind != RangeFieldKind::Float => {
            Some(i128::from(*v))
        }
        RangeValue::Int(v) => number(*v as f64),
        RangeValue::DateMillis(v) => Some(i128::from(*v)),
        RangeValue::Uint(v) => match kind {
            RangeFieldKind::Float => number(*v as f64),
            _ => Some(i128::from(*v)),
        },
        RangeValue::Float(v) => number(*v),
        RangeValue::Keyword(text) => text_key(text),
    }
}

fn relation_holds(relation: RangeRelation, stored: (i128, i128), query: (i128, i128)) -> bool {
    match relation {
        RangeRelation::Intersects => stored.0 <= query.1 && query.0 <= stored.1,
        RangeRelation::Contains => stored.0 <= query.0 && stored.1 >= query.1,
        RangeRelation::Within => stored.0 >= query.0 && stored.1 <= query.1,
    }
}

/// Stored `[lo,hi)` terms of `field` whose range relates to `query` as `relation` demands.
fn matching_range_terms(
    field: &str,
    kind: RangeFieldKind,
    relation: RangeRelation,
    query: (i128, i128),
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Vec<TermValue>> {
    let mut found = BTreeSet::new();
    for segment in segments {
        let Some(fid) = segment.field_id_by_name(field, sec) else {
            continue;
        };
        let Some(dict) = segment.term_dict(fid, sec) else {
            continue;
        };
        let mut iter = dict.iter_all();
        while let Some((bytes, _meta)) = iter.next_ref()? {
            if let Ok(text) = std::str::from_utf8(bytes)
                && let Some(stored) = parse_stored_range(kind, text)
                && relation_holds(relation, stored, query)
            {
                found.insert(text.to_owned());
            }
        }
    }
    Ok(found.into_iter().map(TermValue::String).collect())
}

fn range_field_answer(
    field: &str,
    kind: RangeFieldKind,
    relation: RangeRelation,
    query: (i128, i128),
    boost: f32,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Query> {
    if query.0 > query.1 {
        return Ok(Query::match_none());
    }
    let values = matching_range_terms(field, kind, relation, query, segments, sec)?;
    if values.is_empty() {
        return Ok(Query::match_none());
    }
    Ok(Query::ConstantScore(ConstantScoreQuery {
        filter: Box::new(Query::Terms(TermsQuery {
            field: field.to_owned(),
            values,
            boost: 1.0,
        })),
        boost,
    }))
}

fn point_literal(value: &TermValue) -> RangeValue {
    match value {
        TermValue::String(text) => RangeValue::Keyword(text.clone()),
        TermValue::Int(v) => RangeValue::Int(*v),
        TermValue::Uint(v) => RangeValue::Uint(*v),
        TermValue::Float(v) => RangeValue::Float(*v),
        TermValue::Bool(b) => RangeValue::Keyword(b.to_string()),
    }
}

/// Answers `term`, `match` and `range` leaves on a range-typed field: a point query asks for the
/// stored ranges that contain it, a `range` query relates the queried range to the stored ones.
fn lower_range_field_leaf(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Option<Query>> {
    let (field, boost) = match query {
        Query::Term(q) => (&q.field, q.boost),
        Query::Match(q) if keyword_reading(q.analyzer.as_ref()) => (&q.field, q.boost),
        Query::MatchPhrase(q) if keyword_reading(q.analyzer.as_ref()) => (&q.field, q.boost),
        Query::Range(q) => (&q.field, q.boost),
        _ => return Ok(None),
    };
    let Some(kind) = field_type_of(field, segments, sec)
        .as_deref()
        .and_then(range_field_kind)
    else {
        return Ok(None);
    };
    let format = (kind == RangeFieldKind::Date)
        .then(|| date_format_of(field, segments, sec))
        .flatten();
    let format = format.as_deref();
    let bounds = match query {
        Query::Term(q) => {
            let point = point_literal(&q.value);
            query_bound_key(kind, &point, false, format)
                .zip(query_bound_key(kind, &point, true, format))
        }
        Query::Match(MatchQuery { query: text, .. })
        | Query::MatchPhrase(MatchPhraseQuery { query: text, .. }) => {
            let point = RangeValue::Keyword(text.trim().to_owned());
            query_bound_key(kind, &point, false, format)
                .zip(query_bound_key(kind, &point, true, format))
        }
        Query::Range(q) => {
            let side = |bound: &RangeBound, is_upper: bool| -> Option<i128> {
                let (value, inclusive) = match bound {
                    RangeBound::Unbounded => {
                        return Some(if is_upper { i128::MAX } else { i128::MIN });
                    }
                    RangeBound::Included(v) => (v, true),
                    RangeBound::Excluded(v) => (v, false),
                };
                let key = query_bound_key(kind, value, is_upper == inclusive, format)?;
                Some(match (inclusive, is_upper) {
                    (true, _) => key,
                    (false, false) => key.saturating_add(1),
                    (false, true) => key.saturating_sub(1),
                })
            };
            side(&q.lower, false).zip(side(&q.upper, true))
        }
        _ => None,
    };
    let Some(bounds) = bounds else {
        return Ok(None);
    };
    let relation = match query {
        Query::Range(q) => q.relation,
        _ => RangeRelation::Contains,
    };
    range_field_answer(field, kind, relation, bounds, boost, segments, sec).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORMAT: &str = "epoch_second||yyyy/MM/dd";

    #[test]
    fn mapped_pattern_names_the_whole_day() {
        let (lo, hi) = date_literal_bounds("2023/11/14", false, Some(FORMAT)).unwrap();
        assert_eq!(lo, 1_699_920_000_000);
        assert_eq!(hi - lo, MS_PER_DAY as i128 - 1);
    }

    #[test]
    fn mapped_epoch_second_is_one_exact_instant() {
        let (lo, hi) = date_literal_bounds("1700086400", false, Some(FORMAT)).unwrap();
        assert_eq!((lo, hi), (1_700_086_400_000, 1_700_086_400_000));
        let (lo, hi) = date_literal_bounds("1700086400", true, Some(FORMAT)).unwrap();
        assert_eq!(lo, 1_700_086_400_000 * NS_PER_MS);
        assert_eq!(hi, lo + NS_PER_MS - 1);
    }

    #[test]
    fn unparseable_text_is_rejected_by_the_mapped_format() {
        assert!(date_literal_bounds("2023-11-14", false, Some(FORMAT)).is_none());
    }

    #[test]
    fn mapped_format_reads_numeric_range_bounds() {
        let bound = RangeBound::Included(RangeValue::Int(1_700_086_400));
        let lowered = date_range_bound(&bound, false, false, Some(FORMAT)).unwrap();
        assert_eq!(
            lowered,
            RangeBound::Included(RangeValue::DateMillis(1_700_086_400_000))
        );
    }

    #[test]
    fn exclusive_slash_bound_rounds_to_the_end_of_the_day() {
        let bound = RangeBound::Excluded(RangeValue::Keyword("2023/11/14".to_owned()));
        let lowered = date_range_bound(&bound, false, false, Some(FORMAT)).unwrap();
        assert_eq!(
            lowered,
            RangeBound::Excluded(RangeValue::DateMillis(1_699_920_000_000 + 86_399_999))
        );
    }

    fn field_entry(id: u32, name: &str, field_type: &str) -> quorix_index::FieldInfoEntry {
        quorix_index::FieldInfoEntry {
            field_id: id,
            name: name.to_owned(),
            field_type: field_type.to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: true,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }
    }

    fn reader() -> quorix_index::QsegSegmentReader {
        use std::collections::BTreeMap;
        use std::sync::Arc;
        let mut qseg =
            quorix_index::QsegWriter::new(quorix_common::SegmentUlid::from_bytes([7; 16]), 1)
                .expect("writer");
        qseg.add_field_infos(&quorix_index::FieldInfosProto {
            schema_version: 1,
            fields: vec![
                field_entry(0, "kn", "keyword"),
                field_entry(1, "n", "integer"),
            ],
        })
        .expect("field infos");
        let (bytes, _) = qseg.into_bytes().expect("bytes");
        let reader = Arc::new(quorix_index::QsegReader::open_bytes(bytes).expect("open"));
        let seg = quorix_index::QsegSegmentReader::from_qseg(reader, None, None).expect("seg");
        seg.set_field_aliases(&BTreeMap::from([("al".to_owned(), "n".to_owned())]));
        seg.set_keyword_normalizers(&BTreeMap::from([("kn".to_owned(), "lowercase".to_owned())]));
        seg
    }

    #[test]
    fn normalized_keyword_literals_are_lowered() {
        let seg = reader();
        let segments: Vec<&dyn SegmentReader> = vec![&seg];
        let sec = SecurityContext::unrestricted();
        let phrase = Query::MatchPhrase(MatchPhraseQuery {
            field: "kn".to_owned(),
            query: "FOO".to_owned(),
            slop: 0,
            analyzer: None,
            zero_terms_query: crate::dsl::ZeroTermsQuery::None,
            boost: 1.0,
        });
        let lowered = lower_typed_leaf(phrase, &segments, &sec).unwrap();
        assert_eq!(lowered, term_leaf("kn", "foo", 1.0));
        let prefix = Query::MatchBoolPrefix(MatchBoolPrefixQuery::new("kn", "FO"));
        let lowered = lower_typed_leaf(prefix, &segments, &sec).unwrap();
        assert!(matches!(lowered, Query::Prefix(p) if p.value == "fo"));
    }

    #[test]
    fn aliases_resolve_to_the_mapped_field() {
        let seg = reader();
        let segments: Vec<&dyn SegmentReader> = vec![&seg];
        let sec = SecurityContext::unrestricted();
        let phrase = Query::MatchPhrase(MatchPhraseQuery {
            field: "al".to_owned(),
            query: "5".to_owned(),
            slop: 0,
            analyzer: None,
            zero_terms_query: crate::dsl::ZeroTermsQuery::None,
            boost: 1.0,
        });
        let lowered = lower_typed_leaf(phrase, &segments, &sec).unwrap();
        assert_eq!(lowered, term_leaf("n", "5", 1.0));
    }

    #[test]
    fn exists_on_a_constant_keyword_matches_every_document() {
        use crate::dsl::ExistsQuery;
        let exists = Query::Exists(ExistsQuery {
            field: "ck".to_owned(),
            boost: 2.0,
            is_leaf: false,
        });
        let answer = constant_keyword_answer(&exists, "cc").unwrap();
        assert_eq!(answer, Query::match_all().with_boost_multiplied(2.0));
        let miss = Query::MatchPhrase(MatchPhraseQuery {
            field: "ck".to_owned(),
            query: "other".to_owned(),
            slop: 0,
            analyzer: None,
            zero_terms_query: crate::dsl::ZeroTermsQuery::None,
            boost: 1.0,
        });
        assert_eq!(
            constant_keyword_answer(&miss, "cc").unwrap(),
            Query::match_none()
        );
    }

    #[test]
    fn index_prefix_skips_keyword_lowering() {
        use std::sync::Arc;
        let mut qseg =
            quorix_index::QsegWriter::new(quorix_common::SegmentUlid::from_bytes([8; 16]), 1)
                .expect("writer");
        qseg.add_field_infos(&quorix_index::FieldInfosProto {
            schema_version: 1,
            fields: vec![field_entry(0, "sayt._index_prefix", "keyword")],
        })
        .expect("field infos");
        let (bytes, _) = qseg.into_bytes().expect("bytes");
        let reader = Arc::new(quorix_index::QsegReader::open_bytes(bytes).expect("open"));
        let seg = quorix_index::QsegSegmentReader::from_qseg(reader, None, None).expect("seg");
        let segments: Vec<&dyn SegmentReader> = vec![&seg];
        let sec = SecurityContext::unrestricted();

        let phrase = Query::MatchPhrase(MatchPhraseQuery::new("sayt._index_prefix", "I "));
        assert_eq!(
            lower_typed_leaf(phrase.clone(), &segments, &sec).unwrap(),
            phrase
        );

        let m = Query::Match(MatchQuery {
            field: "sayt._index_prefix".to_owned(),
            query: "I ".to_owned(),
            operator: crate::dsl::MatchOperator::Or,
            minimum_should_match: None,
            analyzer: None,
            zero_terms_query: crate::dsl::ZeroTermsQuery::None,
            fuzzy: None,
            lenient: false,
            boost: 1.0,
            auto_generate_synonyms_phrase_query: true,
        });
        assert_eq!(lower_typed_leaf(m.clone(), &segments, &sec).unwrap(), m);

        let mbp = Query::MatchBoolPrefix(MatchBoolPrefixQuery::new("sayt._index_prefix", "I "));
        assert_eq!(lower_typed_leaf(mbp.clone(), &segments, &sec).unwrap(), mbp);
    }
}
