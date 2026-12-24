//! Range fields (`integer_range`, `date_range`, ...) as the source of `histogram` and
//! `date_histogram`: a document counts once in every bucket one of its ranges overlaps.
//!
//! Range values are kept as keyword text such as `[1,12]` or `(2024-01-15,2024-03-10)`; the
//! bounds are made inclusive here the way the reference stores them.

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{NO_MORE_DOCS, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};

use crate::histogram::{effective_mask_1024, for_each_segment_f64, parse_date_math_ms};
use crate::traits::too_many_buckets_error;

/// Most buckets one range may span before the request is refused.
const MAX_BUCKETS_PER_RANGE: i128 = 65_536;

/// Most bucket entries one histogram pass over a segment may produce before the request is
/// refused; it bounds the work of many documents with wide ranges.
const MAX_ENTRIES_PER_PASS: u64 = 50_000_000;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RangeKind {
    Integer,
    Float,
    Date,
    Ip,
}

/// The kind of the range field, `None` when `field` is not a range field in `segment`.
pub(crate) fn range_kind(
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
) -> Option<RangeKind> {
    let fid = segment.field_id_by_name(field, sec)?;
    let info = segment.field_info(fid, sec)?;
    match info.field_type.as_str() {
        "integer_range" | "long_range" => Some(RangeKind::Integer),
        "float_range" | "double_range" => Some(RangeKind::Float),
        "date_range" => Some(RangeKind::Date),
        "ip_range" => Some(RangeKind::Ip),
        _ => None,
    }
}

/// Refuses `agg` on a range field, as the reference does for aggregations without range support.
pub(crate) fn reject_range_field(
    segments: &[std::sync::Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
    agg: &str,
) -> QuorixResult<()> {
    for segment in segments {
        if range_kind(segment.as_ref(), field, sec).is_some()
            && let Some(info) = segment
                .field_id_by_name(field, sec)
                .and_then(|fid| segment.field_info(fid, sec))
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Field [{field}] of type [{}] is not supported for aggregation [{agg}]",
                    info.field_type
                ),
            });
        }
    }
    Ok(())
}

/// `true` when any segment maps `field` as a `date` or `date_range` field.
pub(crate) fn is_date_field(
    segments: &[std::sync::Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> bool {
    segments.iter().any(|segment| {
        segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.field_info(fid, sec))
            .is_some_and(|info| matches!(info.field_type.as_str(), "date" | "date_range"))
    })
}

/// `true` when any segment maps `field` as a `boolean`.
pub(crate) fn is_boolean_field(
    segments: &[std::sync::Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> bool {
    segments.iter().any(|segment| {
        segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.field_info(fid, sec))
            .is_some_and(|info| info.field_type == "boolean")
    })
}

/// The documents of `segment` that hold at least one value of the range field `field`;
/// `None` when it is not a range field there.
pub(crate) fn docs_with_range_values(
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
) -> QuorixResult<Option<std::collections::HashSet<u32>>> {
    if range_kind(segment, field, sec).is_none() {
        return Ok(None);
    }
    let mut docs = std::collections::HashSet::new();
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(None);
    };
    if let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    {
        let mut iter = dict.iter_all();
        while let Some((_term, meta)) = iter.next_ref()? {
            let mut cursor =
                postings
                    .open_cursor_from_term_meta(&meta)
                    .map_err(|e| QuorixError::Internal {
                        reason: format!("failed to open range term cursor: {e}"),
                        caused_by: None,
                    })?;
            loop {
                let doc = cursor.next_doc();
                if doc == NO_MORE_DOCS {
                    break;
                }
                docs.insert(doc);
            }
        }
    }
    Ok(Some(docs))
}

/// Parses one stored range text into inclusive `(from, to)` bounds as numbers.
fn parse_range(text: &str, kind: RangeKind, float32: bool) -> Option<(f64, f64)> {
    let lower_inclusive = text.starts_with('[');
    let upper_inclusive = text.ends_with(']');
    let inner = text.get(1..text.len().checked_sub(1)?)?;
    let (lo, hi) = inner.split_once(',')?;
    let bound = |raw: &str| -> Option<Option<f64>> {
        if raw == "*" {
            return Some(None);
        }
        match kind {
            RangeKind::Integer => raw.parse::<i64>().ok().map(|v| Some(v as f64)),
            RangeKind::Float => raw.parse::<f64>().ok().map(Some),
            RangeKind::Date => parse_date_math_ms(raw, &jiff::tz::TimeZone::UTC, 0)
                .ok()
                .map(|v| Some(v as f64)),
            RangeKind::Ip => None,
        }
    };
    let from = bound(lo)?;
    let to = bound(hi)?;
    let step_up = |v: f64| match kind {
        RangeKind::Float if float32 => f64::from((v as f32).next_up()),
        RangeKind::Float => v.next_up(),
        _ => v + 1.0,
    };
    let step_down = |v: f64| match kind {
        RangeKind::Float if float32 => f64::from((v as f32).next_down()),
        RangeKind::Float => v.next_down(),
        _ => v - 1.0,
    };
    let from = match from {
        None => f64::NEG_INFINITY,
        Some(v) if lower_inclusive => v,
        Some(v) => step_up(v),
    };
    let to = match to {
        None => f64::INFINITY,
        Some(v) if upper_inclusive => v,
        Some(v) => step_down(v),
    };
    Some((from, to))
}

/// Calls `on_doc` with the ranges of every selected document of the segment.
pub(crate) fn for_each_range_doc(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    field: &str,
    kind: RangeKind,
    sec: &SecurityContext,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    on_doc: impl FnMut(u32, &mut Vec<(f64, f64)>) -> QuorixResult<()>,
) -> QuorixResult<()> {
    let float32 = segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.field_info(fid, sec))
        .is_some_and(|i| i.field_type == "float_range");
    let parse = |text: &str| parse_range(text, kind, float32);
    for_each_doc_terms(seg_idx, segment, field, sec, fill_mask, parse, on_doc)
}

/// Calls `on_doc` with the parsed terms of every selected document, sorted and each once.
fn for_each_doc_terms<T: PartialOrd + Clone>(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    parse: impl Fn(&str) -> Option<T>,
    mut on_doc: impl FnMut(u32, &mut Vec<T>) -> QuorixResult<()>,
) -> QuorixResult<()> {
    let max_doc = segment.effective_live_docs(sec).max_doc();
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(());
    };
    let live = segment.effective_live_docs(sec);
    let mut per_doc: std::collections::HashMap<u32, Vec<T>> = std::collections::HashMap::new();
    if let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    {
        let mut iter = dict.iter_all();
        while let Some((term, meta)) = iter.next_ref()? {
            let Ok(text) = std::str::from_utf8(term) else {
                continue;
            };
            let Some(range) = parse(text) else {
                continue;
            };
            let mut cursor =
                postings
                    .open_cursor_from_term_meta(&meta)
                    .map_err(|e| QuorixError::Internal {
                        reason: format!("failed to open range term cursor: {e}"),
                        caused_by: None,
                    })?;
            loop {
                let doc = cursor.next_doc();
                if doc == NO_MORE_DOCS {
                    break;
                }
                if live.is_live(doc) {
                    per_doc.entry(doc).or_default().push(range.clone());
                }
            }
        }
    }
    let mut mask = SelectionMask::new_empty();
    let mut ranges = Vec::new();
    let mut base_doc = 0_u32;
    while base_doc < max_doc {
        mask.clear_all();
        fill_mask(seg_idx, base_doc, &mut mask);
        let remaining = (max_doc - base_doc) as usize;
        if remaining < MICRO_BATCH_DOCS {
            mask.mask_tail(remaining);
        }
        if !mask.is_empty() {
            let (eff, active) = effective_mask_1024(segment, sec, base_doc, &mask);
            if active > 0 {
                for (wi, &bits) in eff.iter().enumerate() {
                    let mut w = bits;
                    let base = base_doc + ((wi as u32) << 6);
                    while w != 0 {
                        let doc = base + w.trailing_zeros();
                        w &= w - 1;
                        ranges.clear();
                        if let Some(found) = per_doc.get(&doc) {
                            ranges.extend_from_slice(found);
                        }
                        if !ranges.is_empty() {
                            ranges.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            // `[1,12)` and `[1,11]` are one range of a whole number field.
                            ranges.dedup();
                            on_doc(doc, &mut ranges)?;
                        }
                    }
                }
            }
        }
        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
            break;
        };
        base_doc = next;
    }
    Ok(())
}

fn range_value_source(spec: &crate::ast::MetricAggSpec) -> Option<(&str, Option<usize>)> {
    use crate::ast::MetricAggSpec;
    match spec {
        MetricAggSpec::ValueCount(f) if f.script.is_none() => Some((f.field.as_str(), None)),
        MetricAggSpec::Cardinality(c) if c.script.is_none() => {
            Some((c.field.as_str(), Some(c.precision_threshold)))
        }
        _ => None,
    }
}

/// Whether `spec` is a `value_count` or `cardinality` over a range field.
pub(crate) fn is_range_value_metric(
    spec: &crate::ast::MetricAggSpec,
    segments: &[std::sync::Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> bool {
    range_value_source(spec).is_some_and(|(field, _)| {
        segments
            .iter()
            .any(|s| range_kind(s.as_ref(), field, sec).is_some())
    })
}

/// `value_count` and `cardinality` on a range field: all ranges of a document are stored as one
/// value, so two documents have the same value when they hold the same ranges.
pub(crate) fn range_value_metric(
    spec: &crate::ast::MetricAggSpec,
    segments: &[std::sync::Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<crate::ast::MetricResult> {
    use crate::ast::MetricResult;
    let Some((field, threshold)) = range_value_source(spec) else {
        return Err(QuorixError::Internal {
            reason: "not a range value metric".to_owned(),
            caused_by: None,
        });
    };
    let mut count = 0_u64;
    let mut sketch = threshold.map(crate::cardinality::HllPlusPlus::new);
    let mut add = |key: &[u8]| {
        count = count.saturating_add(1);
        if let Some(sk) = sketch.as_mut() {
            sk.insert_bytes(key);
        }
    };
    for (seg_idx, segment) in segments.iter().enumerate() {
        let segment = segment.as_ref();
        match range_kind(segment, field, sec) {
            None => {}
            // Addresses do not fit a number: their stored text is compared.
            Some(RangeKind::Ip) => for_each_doc_terms(
                seg_idx,
                segment,
                field,
                sec,
                fill_mask,
                |text| Some(text.to_owned()),
                |_, ranges| {
                    add(ranges.join(";").as_bytes());
                    Ok(())
                },
            )?,
            Some(kind) => for_each_range_doc(
                seg_idx,
                segment,
                field,
                kind,
                sec,
                fill_mask,
                |_, ranges| {
                    let key: Vec<u8> = ranges
                        .iter()
                        .flat_map(|&(from, to)| [from.to_bits(), to.to_bits()])
                        .flat_map(u64::to_le_bytes)
                        .collect();
                    add(&key);
                    Ok(())
                },
            )?,
        }
    }
    Ok(match sketch.as_mut() {
        Some(sk) => MetricResult::Cardinality {
            value: sk.finalize_estimate(),
        },
        None => MetricResult::ValueCount { value: count },
    })
}

/// Values of `histogram` buckets for one segment: the plain numbers of a numeric field, or for
/// a range field one value inside every bucket a document's ranges overlap (each bucket once
/// per document).
#[allow(clippy::too_many_arguments)]
pub(crate) fn for_each_histogram_value(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
    missing: Option<f64>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    interval: f64,
    offset: f64,
    hard_bounds: Option<(f64, f64)>,
    mut on_value: impl FnMut(u32, f64),
) -> QuorixResult<()> {
    let Some(kind) = range_kind(segment, field, sec) else {
        return for_each_segment_f64(seg_idx, segment, field, sec, missing, fill_mask, on_value);
    };
    if kind == RangeKind::Ip {
        return Err(QuorixError::IllegalArgument {
            reason: "Expected numeric range type but found non-numeric range [ip_range]".to_owned(),
        });
    }
    if missing.is_some() {
        return Err(QuorixError::IllegalArgument {
            reason: "Can't apply missing values on a class org.opensearch.search.aggregations.support.ValuesSource$Range".to_owned(),
        });
    }
    let mut emitted = 0_u64;
    for_each_range_doc(
        seg_idx,
        segment,
        field,
        kind,
        sec,
        fill_mask,
        |doc, ranges| {
            let mut previous = f64::NEG_INFINITY;
            for &(from, to) in ranges.iter() {
                let mut start = ((from - offset) / interval).floor();
                let mut end = ((to - offset) / interval).floor();
                // Buckets outside `hard_bounds` never count, so open ends stop there.
                if let Some((lo, hi)) = hard_bounds {
                    start = start.max(((lo - offset) / interval).ceil());
                    end = end.min(((hi - offset) / interval).floor());
                    if start > end {
                        continue;
                    }
                }
                if !start.is_finite() || !end.is_finite() {
                    return Err(too_many_buckets_error(
                        MAX_BUCKETS_PER_RANGE as u64,
                        u64::MAX,
                    ));
                }
                let span = (end - start.max(previous)) as i128 + 1;
                if span > MAX_BUCKETS_PER_RANGE {
                    return Err(too_many_buckets_error(
                        MAX_BUCKETS_PER_RANGE as u64,
                        u64::try_from(span).unwrap_or(u64::MAX),
                    ));
                }
                emitted = emitted.saturating_add(span as u64);
                if emitted > MAX_ENTRIES_PER_PASS {
                    return Err(too_many_buckets_error(
                        MAX_BUCKETS_PER_RANGE as u64,
                        emitted,
                    ));
                }
                let mut key = start.max(previous);
                while key <= end {
                    if key != previous {
                        on_value(doc, key * interval + offset + interval / 2.0);
                    }
                    key += 1.0;
                }
                if end > previous {
                    previous = end;
                }
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{RangeKind, parse_range};

    #[test]
    fn integer_bounds_become_inclusive() {
        assert_eq!(
            parse_range("[1,12)", RangeKind::Integer, false),
            Some((1.0, 11.0))
        );
        assert_eq!(
            parse_range("(1,12]", RangeKind::Integer, false),
            Some((2.0, 12.0))
        );
    }

    #[test]
    fn open_ends_are_infinite() {
        let (from, to) = parse_range("[*,5]", RangeKind::Integer, false).unwrap();
        assert!(from.is_infinite() && from < 0.0);
        assert_eq!(to, 5.0);
    }

    #[test]
    fn float_exclusive_bound_moves_one_step() {
        let (from, _) = parse_range("(1.5,2.5]", RangeKind::Float, false).unwrap();
        assert!(from > 1.5 && from < 1.5000001);
    }
}
