//! Parameter names declared by the aggregation parsers of OpenSearch and the errors for the ones
//! a request names that no parser declares.

use quorix_common::{CausedBy, QuorixError};

/// Marker the HTTP layer maps to an `x_content_parse_exception`.
const X_CONTENT_PARSE_PREFIX: &str = "__x_content_parse: ";

/// Parameters every values-source aggregation declares.
pub(crate) const VALUES_SOURCE: &[&str] = &["field", "missing", "value_type", "valueType"];
pub(crate) const FORMAT: &[&str] = &["format"];
pub(crate) const SCRIPT: &[&str] = &["script"];
pub(crate) const TIME_ZONE: &[&str] = &["time_zone"];

/// Options of a field sort.
pub(crate) const FIELD_SORT: &[&str] = &[
    "order",
    "missing",
    "mode",
    "unmapped_type",
    "nested",
    "nested_path",
    "nested_filter",
    "numeric_type",
];

/// Names of every aggregation OpenSearch registers; candidates of an unknown aggregation type.
/// Names of all aggregation types recognized by the parser.
pub const AGGREGATION_TYPES: &[&str] = &[
    "adjacency_matrix",
    "auto_date_histogram",
    "avg",
    "avg_bucket",
    "bucket_script",
    "bucket_selector",
    "bucket_sort",
    "cardinality",
    "children",
    "composite",
    "cumulative_sum",
    "date_histogram",
    "date_range",
    "derivative",
    "diversified_sampler",
    "extended_stats",
    "extended_stats_bucket",
    "filter",
    "filters",
    "geo_bounds",
    "geo_centroid",
    "geo_distance",
    "geohash_grid",
    "geohex_grid",
    "geotile_grid",
    "global",
    "histogram",
    "ip_range",
    "matrix_stats",
    "max",
    "max_bucket",
    "median_absolute_deviation",
    "min",
    "min_bucket",
    "missing",
    "moving_avg",
    "moving_fn",
    "multi_terms",
    "multivalue_doc_count",
    "nested",
    "parent",
    "percentile_ranks",
    "percentiles",
    "percentiles_bucket",
    "range",
    "rare_terms",
    "reverse_nested",
    "sampler",
    "scripted_metric",
    "serial_diff",
    "significant_terms",
    "significant_text",
    "stats",
    "stats_bucket",
    "sum",
    "sum_bucket",
    "terms",
    "top_hits",
    "top_metrics",
    "value_count",
    "variable_width_histogram",
    "weighted_avg",
];

/// Names of the significance heuristics, which a significant aggregation takes as a parameter.
pub(crate) const HEURISTICS: &[&str] = &[
    "chi_square",
    "gnd",
    "jlh",
    "mutual_information",
    "percentage",
    "script_heuristic",
];

/// `1 - edit distance / longest length`, the similarity of two names.
fn similarity(a: &str, b: &str) -> f32 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() || b.is_empty() {
        return if a.len() == b.len() { 1.0 } else { 0.0 };
    }
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut current = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let substitution = previous[j] + usize::from(ca != cb);
            current.push(substitution.min(previous[j + 1] + 1).min(current[j] + 1));
        }
        previous = current;
    }
    1.0 - previous[b.len()] as f32 / a.len().max(b.len()) as f32
}

/// The ` did you mean ...?` suffix of an unknown name, empty when nothing is close enough.
pub(crate) fn suggest(unknown: &str, candidates: &[&str]) -> String {
    let mut scored: Vec<(f32, &str)> = Vec::new();
    for candidate in candidates {
        let score = similarity(unknown, candidate);
        if score > 0.5 && !scored.iter().any(|(_, seen)| seen == candidate) {
            scored.push((score, candidate));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    match scored.as_slice() {
        [] => String::new(),
        [(_, only)] => format!(" did you mean [{only}]?"),
        many => {
            let names: Vec<&str> = many.iter().map(|(_, name)| *name).collect();
            format!(" did you mean any of [{}]?", names.join(", "))
        }
    }
}

/// An object parser of OpenSearch met a field it does not declare.
pub(crate) fn unknown_field(parser: &str, field: &str, groups: &[&[&str]]) -> QuorixError {
    let candidates: Vec<&str> = groups
        .iter()
        .flat_map(|group| group.iter().copied())
        .collect();
    QuorixError::Parsing {
        reason: format!(
            "{X_CONTENT_PARSE_PREFIX}[{parser}] unknown field [{field}]{}",
            suggest(field, &candidates)
        ),
        line: None,
        col: None,
        // The significance parsers read their heuristics as named objects.
        caused_by: parser.starts_with("significant_").then(|| {
            Box::new(CausedBy::new(
                "named_object_not_found_exception",
                format!("unknown field [{field}]"),
            ))
        }),
    }
}

/// An object parser nested in a field of another one met a field it does not declare; the outer
/// parser wraps the failure.
pub(crate) fn nested_unknown_field(
    outer: &str,
    outer_field: &str,
    inner: &str,
    field: &str,
    groups: &[&[&str]],
) -> QuorixError {
    let candidates: Vec<&str> = groups
        .iter()
        .flat_map(|group| group.iter().copied())
        .collect();
    QuorixError::Parsing {
        reason: format!("{X_CONTENT_PARSE_PREFIX}[{outer}] failed to parse field [{outer_field}]"),
        line: None,
        col: None,
        caused_by: Some(Box::new(CausedBy::new(
            "x_content_parse_exception",
            format!(
                "[{inner}] unknown field [{field}]{}",
                suggest(field, &candidates)
            ),
        ))),
    }
}

/// A field consumer of an object parser threw `cause_type`; the parser wraps it.
pub(crate) fn failed_field(
    parser: &str,
    field: &str,
    cause_type: &str,
    cause_reason: String,
) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("{X_CONTENT_PARSE_PREFIX}[{parser}] failed to parse field [{field}]"),
        line: None,
        col: None,
        caused_by: Some(Box::new(CausedBy::new(cause_type, cause_reason))),
    }
}

/// An object parser failure whose whole text is known.
pub(crate) fn unknown_field_text(reason: &str) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("{X_CONTENT_PARSE_PREFIX}{reason}"),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// A hand written parser of OpenSearch met a key it does not accept.
pub(crate) fn unknown_key(token: &str, owner: &str, key: &str) -> QuorixError {
    parsing(format!("Unknown key for a {token} in [{owner}]: [{key}]."))
}

/// A parameter OpenSearch accepts that Quorix does not evaluate yet.
pub(crate) fn unsupported(parser: &str, parameter: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("[{parser}] parameter [{parameter}] is not supported"),
    }
}

/// A plain `parsing_exception` without a position.
pub(crate) fn parsing(reason: String) -> QuorixError {
    QuorixError::Parsing {
        reason,
        line: None,
        col: None,
        caused_by: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggests_the_closest_names() {
        assert_eq!(
            suggest("shard_siz", &["shard_size", "size", "order"]),
            " did you mean [shard_size]?"
        );
        assert_eq!(suggest("zzz", &["field", "size"]), "");
        assert_eq!(
            suggest("fild", &["field", "fields"]),
            " did you mean any of [field, fields]?"
        );
    }

    #[test]
    fn unknown_field_message_matches_the_object_parser() {
        let QuorixError::Parsing { reason, .. } =
            unknown_field("terms", "feild", &[VALUES_SOURCE, &["size"]])
        else {
            panic!("expected a parsing error");
        };
        assert_eq!(
            reason,
            "__x_content_parse: [terms] unknown field [feild] did you mean [field]?"
        );
    }
}
