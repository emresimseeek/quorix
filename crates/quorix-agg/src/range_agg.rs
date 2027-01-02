//! `range`, `date_range`, and `ip_range` bucket aggregations.
//!
//! - **`range`:** Half-open `[from, to)` numeric buckets with overlapping-range support and
//!   optional `keyed: true` object output.
//! - **`date_range`:** Half-open `[from, to)` date buckets supporting epoch millis, ISO-8601,
//!   and OpenSearch date-math (`now-1h/d`, `now-7d/d`, `2025-01-01||+1M/d`) with IANA timezone
//!   resolution via `jiff`.
//! - **`ip_range`:** IPv4 & IPv6 CIDR `mask` (inclusive) and `[from, to)` range buckets reusing
//!   [`quorix_index::encode_ip_key`] and [`quorix_index::encode_cidr_range`].

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::Arc;

use jiff::tz::TimeZone;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, IpRange, SegmentReader, encode_ip_key};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask};

use crate::ast::{
    AggTree, DateBound, DateRangeBucket, DateRangeResult, DateRangeSpec, IpRangeBucket,
    IpRangeResult, IpRangeSpec, RangeBucket, RangeResult, RangeSpec, format_percentile_key,
};
use crate::histogram::{
    DocBucketDedup, effective_date_format, effective_mask_1024, first_date_format,
    for_each_segment_f64, for_each_segment_i64, format_epoch_millis_with_format,
    parse_date_bound_ms_with_format, resolve_time_zone, run_sub_aggs_for_bucket,
};
use crate::traits::{AggContext, AggMemoryTracker};

fn parse_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

pub(crate) fn default_numeric_range_key(from: Option<f64>, to: Option<f64>) -> String {
    let f = from.map_or_else(|| "*".to_owned(), format_percentile_key);
    let t = to.map_or_else(|| "*".to_owned(), format_percentile_key);
    format!("{f}-{t}")
}

// ================================================================================================
// 1. Numeric `range` Aggregation
// ================================================================================================

/// Executes a numeric `range` bucket aggregation across `segments`.
#[allow(clippy::too_many_arguments)]
pub fn execute_range_agg(
    spec: &RangeSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<RangeResult> {
    let mut sorted_ranges = spec.ranges.clone();
    sorted_ranges.sort_by(|x, y| {
        let f = x
            .from
            .unwrap_or(f64::NEG_INFINITY)
            .total_cmp(&y.from.unwrap_or(f64::NEG_INFINITY));
        f.then(
            x.to.unwrap_or(f64::INFINITY)
                .total_cmp(&y.to.unwrap_or(f64::INFINITY)),
        )
    });
    let n = sorted_ranges.len();
    let has_sub_aggs = !sub_aggs.is_empty();
    tracker.reserve((n as u64).saturating_mul(core::mem::size_of::<u64>() as u64))?;

    let mut counts = vec![0_u64; n];
    let mut bucket_docs: Vec<Vec<Vec<u32>>> = if has_sub_aggs {
        (0..n).map(|_| vec![Vec::new(); segments.len()]).collect()
    } else {
        Vec::new()
    };

    // OpenSearch's filter-rewrite fast path (used only when there are no sub-aggregations)
    // matches integer fields against bounds converted to `long`, so fractional range bounds are
    // truncated for matching there (the reported `from` / `to` keep their written value). With
    // sub-aggregations the long value is compared as a double against the exact bound.
    let integer_field = !has_sub_aggs
        && segments.iter().find_map(|s| {
            let fid = s.field_id_by_name(&spec.field, sec)?;
            s.agg_doc_values(fid, sec).map(|dv| dv.column_kind())
        }) == Some(ColumnKind::NumericI64);
    let match_bounds: Vec<(Option<f64>, Option<f64>)> = sorted_ranges
        .iter()
        .map(|r| {
            if integer_field {
                (r.from.map(f64::trunc), r.to.map(f64::trunc))
            } else {
                (r.from, r.to)
            }
        })
        .collect();

    let mut dedup = DocBucketDedup::default();
    for (seg_idx, segment) in segments.iter().enumerate() {
        dedup.start_segment(segment.as_ref(), &spec.field, sec);
        for_each_segment_f64(
            seg_idx,
            segment.as_ref(),
            &spec.field,
            sec,
            spec.missing,
            fill_mask,
            |doc_id, v| {
                if !v.is_finite() {
                    return;
                }
                for (i, &(from, to)) in match_bounds.iter().enumerate() {
                    let ge_from = from.is_none_or(|f| v >= f);
                    let lt_to = to.is_none_or(|t| v < t);
                    if ge_from && lt_to && dedup.first_time(doc_id, i as i64) {
                        counts[i] += 1;
                        if has_sub_aggs {
                            bucket_docs[i][seg_idx].push(doc_id);
                        }
                    }
                }
            },
        )?;
    }

    let mut out = Vec::with_capacity(n);
    for (i, entry) in sorted_ranges.iter().enumerate() {
        let key_str = entry
            .key
            .clone()
            .unwrap_or_else(|| default_numeric_range_key(entry.from, entry.to));
        let sub_res = if has_sub_aggs {
            run_sub_aggs_for_bucket(sub_aggs, segments, &bucket_docs[i], sec, ctx)?
        } else {
            BTreeMap::new()
        };
        out.push((
            key_str.clone(),
            RangeBucket {
                key: if spec.keyed { None } else { Some(key_str) },
                from: entry.from,
                from_as_string: None,
                to: entry.to,
                to_as_string: None,
                doc_count: counts[i],
                sub_aggs: sub_res,
            },
        ));
    }

    if spec.keyed {
        let mut map = indexmap::IndexMap::new();
        for (k, b) in out {
            map.insert(k, b);
        }
        Ok(RangeResult::Keyed { buckets: map })
    } else {
        Ok(RangeResult::Unkeyed {
            buckets: out.into_iter().map(|(_, b)| b).collect(),
        })
    }
}

// ================================================================================================
// 2. `date_range` Aggregation (ISO-8601 + Epoch Millis + Date Math)
// ================================================================================================

struct CompiledDateRange {
    key: String,
    from: Option<i64>,
    from_as_string: Option<String>,
    to: Option<i64>,
    to_as_string: Option<String>,
}

/// Format a bound is read with when neither the aggregation nor the field names one.
const DEFAULT_BOUND_FORMAT: &str = "strict_date_optional_time||epoch_millis";

/// A `from` or `to` of a `date_range`. OpenSearch reads a number as the text of its whole part
/// with the format, so `2021` is a year unless the format says otherwise.
pub(crate) fn parse_range_bound_ms(
    bound: &DateBound,
    tz: &TimeZone,
    now_ms: i64,
    format: Option<&str>,
) -> QuorixResult<i64> {
    if let DateBound::EpochMillis(ms) = bound {
        let format = format
            .filter(|f| !f.trim().is_empty())
            .unwrap_or(DEFAULT_BOUND_FORMAT);
        return Ok(quorix_index::parse_date_with_format(&ms.to_string(), format).unwrap_or(*ms));
    }
    parse_date_bound_ms_with_format(bound, tz, now_ms, format)
}

/// Executes a `date_range` bucket aggregation across `segments`.
#[allow(clippy::too_many_arguments)]
pub fn execute_date_range_agg(
    spec: &DateRangeSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    now_ms: i64,
) -> QuorixResult<DateRangeResult> {
    let tz = resolve_time_zone(spec.time_zone.as_deref())?;
    let date_format = effective_date_format(spec.format.as_deref(), &spec.field, segments, sec);
    let fmt = date_format.as_deref();
    let missing_ms = spec
        .missing
        .as_ref()
        .map(|b| parse_date_bound_ms_with_format(b, &tz, now_ms, fmt))
        .transpose()?;

    let mut compiled = Vec::with_capacity(spec.ranges.len());
    for entry in &spec.ranges {
        let from = entry
            .from
            .as_ref()
            .map(|b| parse_range_bound_ms(b, &tz, now_ms, fmt))
            .transpose()?;
        let to = entry
            .to
            .as_ref()
            .map(|b| parse_range_bound_ms(b, &tz, now_ms, fmt))
            .transpose()?;
        let from_as_string =
            from.map(|ms| format_epoch_millis_with_format(ms, &tz, first_date_format(fmt)));
        let to_as_string =
            to.map(|ms| format_epoch_millis_with_format(ms, &tz, first_date_format(fmt)));
        let key = entry.key.clone().unwrap_or_else(|| {
            let f = from_as_string.as_deref().unwrap_or("*");
            let t = to_as_string.as_deref().unwrap_or("*");
            format!("{f}-{t}")
        });
        compiled.push(CompiledDateRange {
            key,
            from,
            from_as_string,
            to,
            to_as_string,
        });
    }
    compiled.sort_by_key(|r| (r.from.unwrap_or(i64::MIN), r.to.unwrap_or(i64::MAX)));

    let n = compiled.len();
    let has_sub_aggs = !sub_aggs.is_empty();
    tracker.reserve((n as u64).saturating_mul(core::mem::size_of::<u64>() as u64))?;

    let mut counts = vec![0_u64; n];
    let mut bucket_docs: Vec<Vec<Vec<u32>>> = if has_sub_aggs {
        (0..n).map(|_| vec![Vec::new(); segments.len()]).collect()
    } else {
        Vec::new()
    };
    // Without sub-aggregations OpenSearch answers from the index with bounds in milliseconds
    // against the nanoseconds of a `date_nanos` field.
    // The shortcut needs ranges that do not overlap and no `missing` value.
    let disjoint = compiled
        .windows(2)
        .all(|w| w[0].to.is_some_and(|t| t <= w[1].from.unwrap_or(i64::MIN)));
    let scale: i128 = if !has_sub_aggs
        && disjoint
        && missing_ms.is_none()
        && segments.iter().find_map(|s| {
            let fid = s.field_id_by_name(&spec.field, sec)?;
            s.field_info(fid, sec)
                .map(|info| info.field_type == "date_nanos")
        }) == Some(true)
    {
        1_000_000
    } else {
        1
    };

    let mut dedup = DocBucketDedup::default();
    for (seg_idx, segment) in segments.iter().enumerate() {
        dedup.start_segment(segment.as_ref(), &spec.field, sec);
        for_each_segment_i64(
            seg_idx,
            segment.as_ref(),
            &spec.field,
            sec,
            missing_ms,
            fill_mask,
            |doc_id, ts| {
                let ts = i128::from(ts) * scale;
                for (i, r) in compiled.iter().enumerate() {
                    let ge_from = r.from.is_none_or(|f| ts >= i128::from(f));
                    let lt_to = r.to.is_none_or(|t| ts < i128::from(t));
                    if ge_from && lt_to && dedup.first_time(doc_id, i as i64) {
                        counts[i] += 1;
                        if has_sub_aggs {
                            bucket_docs[i][seg_idx].push(doc_id);
                        }
                    }
                }
            },
        )?;
    }

    let mut out = Vec::with_capacity(n);
    for (i, r) in compiled.into_iter().enumerate() {
        let sub_res = if has_sub_aggs {
            run_sub_aggs_for_bucket(sub_aggs, segments, &bucket_docs[i], sec, ctx)?
        } else {
            BTreeMap::new()
        };
        out.push((
            r.key.clone(),
            DateRangeBucket {
                key: if spec.keyed { None } else { Some(r.key) },
                from: r.from,
                from_as_string: r.from_as_string,
                to: r.to,
                to_as_string: r.to_as_string,
                doc_count: counts[i],
                sub_aggs: sub_res,
            },
        ));
    }

    if spec.keyed {
        let mut map = indexmap::IndexMap::new();
        for (k, b) in out {
            map.insert(k, b);
        }
        Ok(DateRangeResult::Keyed { buckets: map })
    } else {
        Ok(DateRangeResult::Unkeyed {
            buckets: out.into_iter().map(|(_, b)| b).collect(),
        })
    }
}

// ================================================================================================
// 3. `ip_range` Aggregation (IPv4/IPv6 CIDR & `[from, to)` via `quorix_index::encode_ip_key`)
// ================================================================================================

enum CompiledIpMatcher {
    /// CIDR prefix match (inclusive `[min, max]`).
    Cidr(IpRange),
    /// Half-open `[from, to)` bound match using 16-byte IPv4-mapped IPv6 keys.
    HalfOpen {
        from: Option<u128>,
        to: Option<u128>,
    },
}

impl CompiledIpMatcher {
    #[inline]
    fn matches(&self, key: [u8; 16]) -> bool {
        match self {
            Self::Cidr(r) => r.contains_key(key),
            Self::HalfOpen { from, to } => {
                let k = u128::from_be_bytes(key);
                from.is_none_or(|f| k >= f) && to.is_none_or(|t| k < t)
            }
        }
    }
}

struct CompiledIpRange {
    key: String,
    from: Option<String>,
    to: Option<String>,
    sort_from: u128,
    sort_to: u128,
    matcher: CompiledIpMatcher,
}

/// Computes OpenSearch's exclusive CIDR upper bound string (`max + 1`),
/// clamping at the IPv4-mapped or IPv6 address-space ceiling to avoid overflow.
fn exclusive_cidr_to(max: [u8; 16]) -> (u128, String) {
    const IPV4_MAPPED_MAX: u128 = 0x0000_0000_0000_0000_0000_ffff_ffff_ffff;
    let max_u128 = u128::from_be_bytes(max);
    let to_u128 = if max_u128 == IPV4_MAPPED_MAX {
        max_u128
    } else {
        max_u128.checked_add(1).unwrap_or(max_u128)
    };
    (
        to_u128,
        quorix_index::decode_ip_key(to_u128.to_be_bytes()).to_string(),
    )
}

fn parse_ip_key(s: &str) -> QuorixResult<[u8; 16]> {
    let addr: IpAddr = s
        .trim()
        .parse()
        .map_err(|e| parse_err(format!("invalid IP address [{s}]: {e}")))?;
    Ok(encode_ip_key(addr))
}

/// Executes an `ip_range` bucket aggregation across `segments`, reusing
/// [`quorix_index::encode_ip_key`] and [`quorix_index::IpRange::parse_cidr`].
#[allow(clippy::too_many_arguments)]
pub fn execute_ip_range_agg(
    spec: &IpRangeSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<IpRangeResult> {
    let missing_key = spec.missing.as_deref().map(parse_ip_key).transpose()?;

    let mut compiled = Vec::with_capacity(spec.ranges.len());
    for entry in &spec.ranges {
        if let Some(ref mask) = entry.mask {
            let range = IpRange::parse_cidr(mask)
                .map_err(|e| parse_err(format!("invalid CIDR mask [{mask}]: {e}")))?;
            let key = entry.key.clone().unwrap_or_else(|| mask.clone());
            let (sort_to, to_str) = exclusive_cidr_to(range.max);
            compiled.push(CompiledIpRange {
                key,
                from: Some(quorix_index::decode_ip_key(range.min).to_string()),
                to: Some(to_str),
                sort_from: u128::from_be_bytes(range.min),
                sort_to,
                matcher: CompiledIpMatcher::Cidr(range),
            });
        } else {
            let from_u128 = entry
                .from
                .as_deref()
                .map(parse_ip_key)
                .transpose()?
                .map(u128::from_be_bytes);
            let to_u128 = entry
                .to
                .as_deref()
                .map(parse_ip_key)
                .transpose()?
                .map(u128::from_be_bytes);
            let key = entry.key.clone().unwrap_or_else(|| {
                let f = entry.from.as_deref().unwrap_or("*");
                let t = entry.to.as_deref().unwrap_or("*");
                format!("{f}-{t}")
            });
            compiled.push(CompiledIpRange {
                key,
                from: entry.from.clone(),
                to: entry.to.clone(),
                sort_from: from_u128.unwrap_or(0),
                sort_to: to_u128.unwrap_or(u128::MAX),
                matcher: CompiledIpMatcher::HalfOpen {
                    from: from_u128,
                    to: to_u128,
                },
            });
        }
    }

    let n = compiled.len();
    let has_sub_aggs = !sub_aggs.is_empty();
    tracker.reserve((n as u64).saturating_mul(core::mem::size_of::<u64>() as u64))?;

    let mut counts = vec![0_u64; n];
    let mut bucket_docs: Vec<Vec<Vec<u32>>> = if has_sub_aggs {
        (0..n).map(|_| vec![Vec::new(); segments.len()]).collect()
    } else {
        Vec::new()
    };

    let mut mask = SelectionMask::new_empty();
    let mut term_buf = Vec::with_capacity(48);
    let mut dedup = DocBucketDedup::default();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        if max_doc == 0 {
            continue;
        }
        let dv_opt = segment
            .field_id_by_name(&spec.field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec));

        let Some(dv) = dv_opt else {
            if let Some(mk) = missing_key {
                let mut base_doc = 0_u32;
                while base_doc < max_doc {
                    mask.clear_all();
                    fill_mask(seg_idx, base_doc, &mut mask);
                    let remaining = (max_doc - base_doc) as usize;
                    if remaining < MICRO_BATCH_DOCS {
                        mask.mask_tail(remaining);
                    }
                    if !mask.is_empty() {
                        let (eff_mask, active) =
                            effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                        if active > 0 {
                            for (wi, &w_bits) in eff_mask.iter().enumerate() {
                                let mut w = w_bits;
                                let base = base_doc + ((wi as u32) << 6);
                                while w != 0 {
                                    let bit = w.trailing_zeros();
                                    let doc_id = base + bit;
                                    for (i, r) in compiled.iter().enumerate() {
                                        if r.matcher.matches(mk) {
                                            counts[i] += 1;
                                            if has_sub_aggs {
                                                bucket_docs[i][seg_idx].push(doc_id);
                                            }
                                        }
                                    }
                                    w &= w - 1;
                                }
                            }
                        }
                    }
                    let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                        break;
                    };
                    base_doc = next;
                }
            }
            continue;
        };

        if dv.column_kind() != ColumnKind::SortedKeyword {
            return Err(parse_err(format!(
                "[ip_range] field [{}] expects SortedKeyword IP string column, found {:?}",
                spec.field,
                dv.column_kind()
            )));
        }

        dedup.start_segment(segment.as_ref(), &spec.field, sec);
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if !mask.is_empty() {
                let (eff_mask, active) =
                    effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                if active > 0 {
                    let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                    dv.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, ord| {
                        if missing_key.is_some() {
                            let rel = (doc_id - base_doc) as usize;
                            present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                        }
                        if dv.decode_ord_into(ord, &mut term_buf).unwrap_or(false)
                            && let Ok(s) = core::str::from_utf8(&term_buf)
                            && let Ok(addr) = s.trim().parse::<IpAddr>()
                        {
                            let key = encode_ip_key(addr);
                            for (i, r) in compiled.iter().enumerate() {
                                if r.matcher.matches(key) && dedup.first_time(doc_id, i as i64) {
                                    counts[i] += 1;
                                    if has_sub_aggs {
                                        bucket_docs[i][seg_idx].push(doc_id);
                                    }
                                }
                            }
                        }
                    })?;

                    if let Some(mk) = missing_key {
                        for wi in 0..MICRO_BATCH_WORDS {
                            let mut miss = eff_mask[wi] & !present_mask[wi];
                            let base = base_doc + ((wi as u32) << 6);
                            while miss != 0 {
                                let bit = miss.trailing_zeros();
                                let doc_id = base + bit;
                                for (i, r) in compiled.iter().enumerate() {
                                    if r.matcher.matches(mk) {
                                        counts[i] += 1;
                                        if has_sub_aggs {
                                            bucket_docs[i][seg_idx].push(doc_id);
                                        }
                                    }
                                }
                                miss &= miss - 1;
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
    }

    let mut out = Vec::with_capacity(n);
    for (i, r) in compiled.into_iter().enumerate() {
        let sub_res = if has_sub_aggs {
            run_sub_aggs_for_bucket(sub_aggs, segments, &bucket_docs[i], sec, ctx)?
        } else {
            BTreeMap::new()
        };
        out.push((
            r.sort_from,
            r.sort_to,
            r.key.clone(),
            IpRangeBucket {
                key: if spec.keyed { None } else { Some(r.key) },
                from: r.from,
                to: r.to,
                doc_count: counts[i],
                sub_aggs: sub_res,
            },
        ));
    }

    if spec.keyed {
        let mut map = indexmap::IndexMap::new();
        for (_, _, k, b) in out {
            map.insert(k, b);
        }
        Ok(IpRangeResult::Keyed { buckets: map })
    } else {
        out.sort_by_key(|(sort_from, sort_to, _, _)| (*sort_from, *sort_to));
        Ok(IpRangeResult::Unkeyed {
            buckets: out.into_iter().map(|(_, _, _, b)| b).collect(),
        })
    }
}
