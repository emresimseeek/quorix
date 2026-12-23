//! Checks and conversions of the `include` / `exclude` lists of term-like aggregations that
//! depend on the type of the field.

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::ast::{BucketKey, TermsFilter, TermsResult};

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
        return Err(QuorixError::AggregationExecution {
            reason: format!(
                "Aggregation [{agg_name}] cannot support regular expression style include/exclude settings as they can only be applied to string fields. Use an array of values for include/exclude clauses"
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
