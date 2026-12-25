//! Output `format` of bucket aggregations: `key_as_string` of terms and histogram buckets,
//! `from_as_string` / `to_as_string` of ranges and the string keys of `multi_terms`.
//!
//! The formatting runs after the buckets exist, so the aggregations themselves do not carry
//! the pattern. A numeric column takes a decimal pattern, a date column a date pattern, other
//! columns refuse a custom format like OpenSearch does.

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};

use crate::ast::{
    AggKind, AggResult, AggSpec, AggTree, BucketKey, HistogramResult, MetricResult,
    MultiTermsBucket, PercentilesResult, RangeResult, TermsBucket,
};
use crate::traits::DeclaredFields;

/// What the values of a field are rendered as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    Number,
    Date,
    Boolean,
    Other,
}

/// A field of the segments as far as formatting is concerned.
struct Column {
    style: Style,
    type_name: String,
    date_format: Option<String>,
}

/// Where the columns are looked up: in segments, or in what the parts of a result told.
struct Source<'a> {
    segments: &'a [Arc<dyn SegmentReader>],
    sec: &'a SecurityContext,
    known: Option<&'a DeclaredFields>,
}

const fn style_of(kind: ColumnKind) -> Style {
    match kind {
        ColumnKind::NumericI64 | ColumnKind::NumericU64 | ColumnKind::NumericF64 => Style::Number,
        ColumnKind::DateMillis => Style::Date,
        ColumnKind::Boolean => Style::Boolean,
        ColumnKind::SortedKeyword => Style::Other,
    }
}

fn resolve(field: &str, from: &Source<'_>) -> Option<Column> {
    if field.is_empty() {
        return None;
    }
    if let Some(known) = from.known {
        return known.get(field).map(|(kind, date_format)| Column {
            style: style_of(*kind),
            type_name: String::new(),
            date_format: date_format.clone(),
        });
    }
    let sec = from.sec;
    from.segments.iter().find_map(|segment| {
        let fid = segment.field_id_by_name(field, sec)?;
        let kind = segment.agg_doc_values(fid, sec)?.column_kind();
        Some(Column {
            style: style_of(kind),
            type_name: segment
                .field_info(fid, sec)
                .map_or_else(String::new, |info| info.field_type.clone()),
            date_format: segment.date_format(fid, sec),
        })
    })
}

/// Formats `value` with `pattern` for a column.
fn render(column: &Column, pattern: Option<&str>, value: f64) -> Option<String> {
    match column.style {
        Style::Number => crate::decimal_format::format_decimal(value, pattern?),
        Style::Date => {
            let format = pattern.or(column.date_format.as_deref());
            Some(crate::histogram::format_epoch_millis_with_format(
                value as i64,
                &jiff::tz::TimeZone::UTC,
                crate::histogram::first_date_format(format),
            ))
        }
        // Only percentiles come here: they show the text of a boolean without a format.
        Style::Boolean => Some(if value == 0.0 { "false" } else { "true" }.to_owned()),
        Style::Other => None,
    }
}

fn key_value(key: &BucketKey) -> Option<f64> {
    match key {
        BucketKey::Integer(v) => Some(*v as f64),
        BucketKey::Unsigned(v) => Some(*v as f64),
        BucketKey::Float(v) => Some(*v),
        _ => None,
    }
}

fn pattern_of(spec: &AggSpec, slot: u32) -> Option<&str> {
    spec.value_sources
        .iter()
        .find(|ext| ext.slot == slot)
        .and_then(|ext| ext.format.as_deref())
}

fn field_of(kind: &AggKind, slot: u32) -> String {
    crate::value_source::slot_field(kind, slot).unwrap_or_default()
}

fn no_custom_format(field: &str, column: &Column) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!(
            "Field [{field}] of type [{}] does not support custom formats",
            column.type_name
        ),
    }
}

/// Refuses a `format` on fields that cannot take one, for all levels of `tree`.
pub(crate) fn check_formats(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<()> {
    let from = Source {
        segments,
        sec,
        known: None,
    };
    for (_, spec) in tree.iter() {
        if matches!(
            spec.kind,
            AggKind::Terms(_)
                | AggKind::RareTerms(_)
                | AggKind::SignificantTerms(_)
                | AggKind::Histogram(_)
                | AggKind::Range(_)
        ) && pattern_of(spec, 0).is_some()
        {
            usable_column(&field_of(&spec.kind, 0), &from, true)?;
        }
        check_formats(&spec.sub_aggs, segments, sec)?;
    }
    Ok(())
}

/// Fills the formatted companions of the bucket aggregations in `results`. The columns are those
/// of `segments`, or the `known` ones when a result is made of parts.
pub(crate) fn apply_formats(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    known: Option<&DeclaredFields>,
    results: &mut BTreeMap<String, AggResult>,
) -> QuorixResult<()> {
    let from = &Source {
        segments,
        sec,
        known,
    };
    for (name, spec) in tree.iter() {
        let Some(result) = results.get_mut(name) else {
            continue;
        };
        match result {
            AggResult::Terms(terms) => {
                format_terms(&mut terms.buckets, spec, from)?;
            }
            AggResult::RareTerms(rare) => {
                format_terms(&mut rare.buckets, spec, from)?;
            }
            AggResult::SignificantTerms(sig) | AggResult::SignificantText(sig) => {
                let Some(pattern) = pattern_of(spec, 0) else {
                    continue;
                };
                let field = field_of(&spec.kind, 0);
                let Some(column) = usable_column(&field, from, true)? else {
                    continue;
                };
                for bucket in &mut sig.buckets {
                    if let Some(v) = key_value(&bucket.key) {
                        bucket.key_as_string = render(&column, Some(pattern), v);
                    }
                }
            }
            AggResult::Histogram(histogram) => format_histogram(histogram, spec, from)?,
            AggResult::Range(range) => format_range(range, spec, from)?,
            AggResult::Metric(MetricResult::Percentiles(percentiles)) => {
                let field = field_of(&spec.kind, 0);
                if let Some(column) = resolve(&field, from) {
                    format_percentiles(percentiles, &column, pattern_of(spec, 0));
                }
            }
            AggResult::MultiTerms(multi) => {
                format_multi_terms(&mut multi.buckets, spec, from);
            }
            _ => {}
        }
    }
    Ok(())
}

/// The column behind a formatted aggregation; a non-numeric one refuses the format.
fn usable_column(
    field: &str,
    from: &Source<'_>,
    refuse_other: bool,
) -> QuorixResult<Option<Column>> {
    let Some(column) = resolve(field, from) else {
        return Ok(None);
    };
    if matches!(column.style, Style::Boolean | Style::Other) {
        if refuse_other && from.known.is_none() && !field.starts_with('\u{1}') {
            return Err(no_custom_format(field, &column));
        }
        return Ok(None);
    }
    Ok(Some(column))
}

fn format_terms(
    buckets: &mut [TermsBucket],
    spec: &AggSpec,
    from: &Source<'_>,
) -> QuorixResult<()> {
    let Some(pattern) = pattern_of(spec, 0) else {
        return Ok(());
    };
    let field = field_of(&spec.kind, 0);
    let Some(column) = usable_column(&field, from, true)? else {
        return Ok(());
    };
    for bucket in buckets {
        if let Some(v) = key_value(&bucket.key) {
            bucket.key_as_string = render(&column, Some(pattern), v);
        }
    }
    Ok(())
}

fn format_histogram(
    result: &mut HistogramResult,
    spec: &AggSpec,
    from: &Source<'_>,
) -> QuorixResult<()> {
    let Some(pattern) = pattern_of(spec, 0) else {
        return Ok(());
    };
    let field = field_of(&spec.kind, 0);
    let Some(column) = usable_column(&field, from, true)? else {
        return Ok(());
    };
    match result {
        HistogramResult::Unkeyed { buckets } => {
            for bucket in buckets {
                bucket.key_as_string = render(&column, Some(pattern), bucket.key);
            }
        }
        HistogramResult::Keyed { buckets } => {
            let old = std::mem::take(buckets);
            for (key, mut bucket) in old {
                bucket.key_as_string = render(&column, Some(pattern), bucket.key);
                let key = bucket.key_as_string.clone().unwrap_or(key);
                buckets.insert(key, bucket);
            }
        }
    }
    Ok(())
}

fn format_range(result: &mut RangeResult, spec: &AggSpec, from: &Source<'_>) -> QuorixResult<()> {
    let Some(pattern) = pattern_of(spec, 0) else {
        return Ok(());
    };
    let field = field_of(&spec.kind, 0);
    let Some(column) = usable_column(&field, from, true)? else {
        return Ok(());
    };
    // A key the request did not name is built from the bounds; it follows the format.
    let new_key = |bucket: &mut crate::ast::RangeBucket, old: &str| -> String {
        bucket.from_as_string = bucket.from.and_then(|v| render(&column, Some(pattern), v));
        bucket.to_as_string = bucket.to.and_then(|v| render(&column, Some(pattern), v));
        if old == crate::range_agg::default_numeric_range_key(bucket.from, bucket.to) {
            format!(
                "{}-{}",
                bucket.from_as_string.as_deref().unwrap_or("*"),
                bucket.to_as_string.as_deref().unwrap_or("*")
            )
        } else {
            old.to_owned()
        }
    };
    match result {
        RangeResult::Unkeyed { buckets } => {
            for bucket in buckets {
                let old = bucket.key.clone().unwrap_or_default();
                let key = new_key(bucket, &old);
                if bucket.key.is_some() {
                    bucket.key = Some(key);
                }
            }
        }
        RangeResult::Keyed { buckets } => {
            let old = std::mem::take(buckets);
            for (key, mut bucket) in old {
                let key = new_key(&mut bucket, &key);
                buckets.insert(key, bucket);
            }
        }
    }
    Ok(())
}

/// A percentile value shows next to its formatted text when the field is a date or the
/// aggregation has a `format`.
fn format_percentiles(result: &mut PercentilesResult, column: &Column, pattern: Option<&str>) {
    match result {
        PercentilesResult::Keyed { values, as_strings } => {
            for (key, value) in values.iter() {
                if let Some(text) = value.and_then(|v| render(column, pattern, v)) {
                    as_strings.insert(key.clone(), text);
                }
            }
        }
        PercentilesResult::Unkeyed { values } => {
            for bucket in values {
                bucket.value_as_string = bucket.value.and_then(|v| render(column, pattern, v));
            }
        }
    }
}

/// `multi_terms` shows date terms as text, in the `format` of the term or of the field, and
/// numeric terms with a `format` as text too.
fn format_multi_terms(buckets: &mut [MultiTermsBucket], spec: &AggSpec, from: &Source<'_>) {
    let AggKind::MultiTerms(multi) = &spec.kind else {
        return;
    };
    let columns: Vec<Option<(Column, Option<&str>)>> = (0..multi.terms.len())
        .map(|slot| {
            let slot = u32::try_from(slot).unwrap_or(u32::MAX);
            let column = resolve(&field_of(&spec.kind, slot), from)?;
            let pattern = pattern_of(spec, slot);
            let wanted = match column.style {
                Style::Date => true,
                Style::Number => pattern.is_some(),
                Style::Boolean | Style::Other => false,
            };
            wanted.then_some((column, pattern))
        })
        .collect();
    if columns.iter().all(Option::is_none) {
        return;
    }
    for bucket in buckets {
        for (key, column) in bucket.key.iter_mut().zip(&columns) {
            let Some((column, pattern)) = column else {
                continue;
            };
            if let Some(text) = key_value(key).and_then(|v| render(column, *pattern, v)) {
                *key = BucketKey::String(text);
            }
        }
        bucket.key_as_string = bucket
            .key
            .iter()
            .map(|k| k.as_filter_string().into_owned())
            .collect::<Vec<_>>()
            .join("|");
    }
}
