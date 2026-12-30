//! Checks and conversions of the `include` / `exclude` lists of term-like aggregations that
//! depend on the type of the field.

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::ast::{AggKind, BucketKey, MetricAggSpec, TermsFilter, TermsResult, TopSortSpec};

/// Field types that are no strings: a regular expression cannot match their terms.
const NON_STRING_TYPES: &[&str] = &[
    "ip",
    "long",
    "integer",
    "short",
    "byte",
    "double",
    "float",
    "half_float",
    "scaled_float",
    "unsigned_long",
    "date",
    "date_nanos",
    "boolean",
];

/// Type name of `field` in the first segment that has it.
fn field_type_name(
    field: &str,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> Option<String> {
    segments.iter().find_map(|segment| {
        let id = segment.field_id_by_name(field, sec)?;
        segment
            .field_info(id, sec)
            .map(|info| info.field_type.clone())
    })
}

/// Rejects a regular expression `include` / `exclude` on a field that holds no strings.
pub(crate) fn reject_pattern_on_non_string(
    agg_name: &str,
    field: &str,
    include: Option<&TermsFilter>,
    exclude: Option<&TermsFilter>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let is_pattern = |f: Option<&TermsFilter>| matches!(f, Some(TermsFilter::Pattern(_)));
    if !is_pattern(include) && !is_pattern(exclude) {
        return Ok(());
    }
    let Some(type_name) = field_type_name(field, segments, sec) else {
        return Ok(());
    };
    if NON_STRING_TYPES.contains(&type_name.as_str()) {
        let hint = if type_name == "ip" {
            "values"
        } else {
            "numeric values"
        };
        let tail = if type_name == "ip" {
            ""
        } else {
            " used to filter numeric fields"
        };
        return Err(QuorixError::AggregationExecution {
            reason: format!(
                "Aggregation [{agg_name}] cannot support regular expression style include/exclude settings as they can only be applied to string fields. Use an array of {hint} for include/exclude clauses{tail}"
            ),
        });
    }
    Ok(())
}

/// A geo metric only reads `geo_point` (and, for bounds, `geo_shape`) fields.
pub(crate) fn require_geo_field(
    agg: &str,
    field: &str,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<()> {
    match field_type_name(field, segments, sec) {
        Some(t) if t != "geo_point" && t != "geo_shape" => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Field [{field}] of type [{t}] is not supported for aggregation [{agg}]"
            ),
        }),
        _ => Ok(()),
    }
}

/// Turns the date strings of a values list into the epoch milliseconds the keys of a `date`
/// column are compared by.
pub(crate) fn dates_to_millis(
    filter: Option<&TermsFilter>,
    format: Option<&str>,
) -> Option<TermsFilter> {
    let Some(TermsFilter::Values(values)) = filter else {
        return filter.cloned();
    };
    let converted = values
        .iter()
        .map(|value| {
            crate::histogram::parse_date_math_ms_with_format(
                value,
                &jiff::tz::TimeZone::UTC,
                0,
                format,
            )
            .map_or_else(|_| value.clone(), |ms| ms.to_string())
        })
        .collect();
    Some(TermsFilter::Values(converted))
}

/// Gives the keys that a `missing` value created on an unmapped field the form of the
/// `value_type` of the request.
pub(crate) fn apply_value_type(result: &mut TermsResult, value_type: Option<&str>) {
    let Some(value_type) = value_type else {
        return;
    };
    for bucket in &mut result.buckets {
        match (&bucket.key, value_type) {
            (BucketKey::Bool(v), "boolean") => {
                bucket.key_as_string = Some(v.to_string());
                bucket.key = BucketKey::Integer(i64::from(*v));
            }
            (BucketKey::String(text), "date") => {
                if let Ok(ms) = crate::histogram::parse_date_math_ms_with_format(
                    text,
                    &jiff::tz::TimeZone::UTC,
                    0,
                    None,
                ) {
                    bucket.key_as_string = Some(crate::histogram::format_epoch_millis(
                        ms,
                        &jiff::tz::TimeZone::UTC,
                    ));
                    bucket.key = BucketKey::Integer(ms);
                }
            }
            _ => {}
        }
    }
}

/// Field types whose values are strings: aggregations that read numbers or dates refuse them.
const STRING_TYPES: &[&str] = &[
    "keyword",
    "text",
    "match_only_text",
    "wildcard",
    "constant_keyword",
    "flat_object",
    "binary",
];

/// Refuses a numeric or date aggregation on a string field with the text of OpenSearch, before
/// any segment is read.
pub(crate) fn require_number_or_date_field(
    kind: &AggKind,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let (agg, field, ip) = match kind {
        AggKind::Histogram(spec) => ("histogram", spec.field.as_str(), false),
        AggKind::DateHistogram(spec) => ("date_histogram", spec.field.as_str(), false),
        AggKind::AutoDateHistogram(spec) => ("auto_date_histogram", spec.field.as_str(), false),
        AggKind::Range(spec) => ("range", spec.field.as_str(), false),
        AggKind::DateRange(spec) => ("date_range", spec.field.as_str(), false),
        AggKind::IpRange(spec) => ("ip_range", spec.field.as_str(), true),
        AggKind::Metric(MetricAggSpec::Percentiles(spec)) => {
            ("percentiles", spec.field.as_str(), false)
        }
        AggKind::Metric(MetricAggSpec::PercentileRanks(spec)) => {
            ("percentile_ranks", spec.field.as_str(), false)
        }
        AggKind::Metric(MetricAggSpec::MedianAbsoluteDeviation(spec)) => {
            ("median_absolute_deviation", spec.field.as_str(), false)
        }
        AggKind::Metric(MetricAggSpec::WeightedAvg(spec)) => {
            for term in [&spec.value, &spec.weight] {
                if let Some(t) = field_type_name(&term.field, segments, sec)
                    && STRING_TYPES.contains(&t.as_str())
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Expected numeric type on field [{}], but got [{t}]",
                            term.field
                        ),
                    });
                }
            }
            return Ok(());
        }
        _ => return Ok(()),
    };
    if field.is_empty() {
        return Ok(());
    }
    let Some(t) = field_type_name(field, segments, sec) else {
        return Ok(());
    };
    let refused = if ip {
        t != "ip"
    } else {
        STRING_TYPES.contains(&t.as_str())
    };
    if refused {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "Field [{field}] of type [{t}] is not supported for aggregation [{agg}]"
            ),
        });
    }
    Ok(())
}

/// Refuses an aggregation on a range field that has no range support, as the reference does.
/// `histogram`, `date_histogram`, `value_count`, `cardinality` and `missing` accept them.
pub(crate) fn reject_range_field_for(
    kind: &AggKind,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let (agg, field): (&str, &str) = match kind {
        AggKind::Range(spec) => ("range", spec.field.as_str()),
        AggKind::DateRange(spec) => ("date_range", spec.field.as_str()),
        AggKind::RareTerms(spec) => ("rare_terms", spec.field.as_str()),
        AggKind::SignificantTerms(spec) => ("significant_terms", spec.field.as_str()),
        AggKind::Metric(metric) => {
            let (name, field, scripted) = match metric {
                MetricAggSpec::Min(f) => ("min", f.field.as_str(), f.script.is_some()),
                MetricAggSpec::Max(f) => ("max", f.field.as_str(), f.script.is_some()),
                MetricAggSpec::Sum(f) => ("sum", f.field.as_str(), f.script.is_some()),
                MetricAggSpec::Avg(f) => ("avg", f.field.as_str(), f.script.is_some()),
                MetricAggSpec::Stats(f) => ("stats", f.field.as_str(), f.script.is_some()),
                MetricAggSpec::ExtendedStats(e) => (
                    "extended_stats",
                    e.field_spec.field.as_str(),
                    e.field_spec.script.is_some(),
                ),
                MetricAggSpec::Percentiles(p) => ("percentiles", p.field.as_str(), false),
                MetricAggSpec::PercentileRanks(p) => ("percentile_ranks", p.field.as_str(), false),
                _ => return Ok(()),
            };
            if scripted {
                return Ok(());
            }
            (name, field)
        }
        _ => return Ok(()),
    };
    if field.is_empty() {
        return Ok(());
    }
    crate::range_values::reject_range_field(segments, field, sec, agg)
}

/// A `top_hits` sort on a field that nothing maps fails like a sort of the search does.
pub(crate) fn require_sort_fields_mapped(
    kind: &AggKind,
    segments: &[Arc<dyn SegmentReader>],
) -> QuorixResult<()> {
    let unknown = |sort: &&TopSortSpec| {
        !sort.mapped && !segments.is_empty() && !is_mapped(&sort.field, segments)
    };
    match sort_fields(kind).find(unknown) {
        Some(sort) => Err(no_mapping_to_sort(&sort.field)),
        None => Ok(()),
    }
}

/// The fields that the sort of a `top_hits` reads.
pub(crate) fn sort_fields(kind: &AggKind) -> impl Iterator<Item = &TopSortSpec> {
    let sort = match kind {
        AggKind::Metric(MetricAggSpec::TopHits(top)) => top.sort.as_slice(),
        _ => &[],
    };
    sort.iter().filter(|sort| !sort.field.starts_with('_'))
}

/// Whether a segment maps the field `name`.
pub(crate) fn is_mapped(name: &str, segments: &[Arc<dyn SegmentReader>]) -> bool {
    // A field hidden by field-level security is not a missing mapping: it fails later.
    let sec = &SecurityContext::unrestricted();
    // A path below an object or `flat_object` is read through its parent.
    let root = name.split('.').next().unwrap_or(name);
    segments.iter().any(|segment| {
        segment.field_id_by_name(name, sec).is_some()
            || segment.field_id_by_name(root, sec).is_some()
    })
}

pub(crate) fn no_mapping_to_sort(name: &str) -> QuorixError {
    QuorixError::QueryShard {
        reason: format!("No mapping found for [{name}] in order to sort on"),
        cause: None,
    }
}
