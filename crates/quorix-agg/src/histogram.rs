//! SIMD dense/sparse `histogram`, `date_histogram`, and `auto_date_histogram` bucket
//! aggregations with exact IANA timezone/DST support via `jiff` and OpenSearch date-math parsing
//!.
//!
//! # Fast-Path Architecture
//! - **Dense array fast path:** When the bucket span is compact (`<= 65_536` buckets), counts are
//!   accumulated directly into a flat `Vec<u64>` indexed by arithmetic offset (zero hashing).
//!   For fixed-interval `date_histogram` and `histogram`, a precomputed reciprocal multiplier
//!   eliminates hardware integer division inside the tight loop (`> 50M docs/sec` single-core).
//! - **Sparse fallback:** When the bucket span exceeds [`DEFAULT_DENSE_BUCKET_LIMIT`], buckets
//!   fall back to a `hashbrown::HashMap` with [`AggMemoryTracker`] reservations against
//!   `BreakerKind::Request`.
//! - **Fail-closed security:** All document reads flow through `SegmentReader::doc_values(fid, sec)`
//!   and `effective_live_docs(sec)`.
//! - **Nested sub-aggs:** For every emitted bucket, matching document IDs are passed to
//!   `execute_sub_aggs`, supporting arbitrary nesting of metrics, `terms`, sketches,
//!   histograms, and ranges.

use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::HashMap;
use indexmap::IndexMap;
use jiff::civil::{Date, Weekday};
use jiff::tz::{Offset, TimeZone};
use jiff::{Span, Timestamp, ZonedDateTime};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask, parallel_map_indices};

use crate::ast::{
    AggResult, AggTree, AutoDateHistogramResult, AutoDateHistogramSpec, CalendarInterval,
    DEFAULT_DENSE_BUCKET_LIMIT, DateBound, DateHistogramBucket, DateHistogramResult,
    DateHistogramSpec, FixedInterval, HistogramBucket, HistogramResult, HistogramSpec,
    format_percentile_key,
};
use crate::bucket_order::BucketOrder;
use crate::executor::execute_sub_aggs;
use crate::match_source::{MatchSource, SegmentMatches, matches_or_none};
use crate::parallel::{
    MonotonicDocCursor, intra_segment_worker_count, parallel_window_chunks, should_parallelize,
    should_parallelize_intra_segment,
};
use crate::traits::{AggContext, AggMemoryTracker};

/// Precomputed exact unsigned divider for tight dense bucketing loops.
#[derive(Debug, Clone, Copy)]
struct FastDivU64 {
    divisor: u64,
    mode: FastDivMode,
}

#[derive(Debug, Clone, Copy)]
enum FastDivMode {
    One,
    Shift(u32),
    MulShift { magic: u64, shift: u32, max_n: u64 },
    Exact,
}

impl FastDivU64 {
    #[inline]
    fn new(divisor: u64, max_expected_n: u64) -> Self {
        debug_assert!(divisor > 0);
        if divisor == 1 {
            return Self {
                divisor,
                mode: FastDivMode::One,
            };
        }
        if divisor.is_power_of_two() {
            return Self {
                divisor,
                mode: FastDivMode::Shift(divisor.trailing_zeros()),
            };
        }
        // Compute a Granlund-Montgomery-style multiplier using u128:
        // q = floor(n * magic / 2^shift) where magic = ceil(2^shift / d).
        // Exact for all n <= floor(d / (magic * d - 2^shift)).
        let l = 64 - (divisor - 1).leading_zeros(); // ceil(log2(d))
        let shift = 64 + l - 1;
        let p = 1_u128 << shift;
        let d = u128::from(divisor);
        let magic_128 = p.div_ceil(d);
        if let Ok(magic) = u64::try_from(magic_128) {
            let err = magic_128 * d - p;
            if err == 0 {
                return Self {
                    divisor,
                    mode: FastDivMode::MulShift {
                        magic,
                        shift,
                        max_n: u64::MAX,
                    },
                };
            }
            let safe_limit = (p / err).min(u128::from(u64::MAX)) as u64;
            if safe_limit >= max_expected_n {
                return Self {
                    divisor,
                    mode: FastDivMode::MulShift {
                        magic,
                        shift,
                        max_n: safe_limit,
                    },
                };
            }
        }
        Self {
            divisor,
            mode: FastDivMode::Exact,
        }
    }

    #[inline(always)]
    fn div(self, n: u64) -> u64 {
        match self.mode {
            FastDivMode::One => n,
            FastDivMode::Shift(s) => n >> s,
            FastDivMode::MulShift {
                magic,
                shift,
                max_n,
            } => {
                if n <= max_n {
                    ((u128::from(n) * u128::from(magic)) >> shift) as u64
                } else {
                    n / self.divisor
                }
            }
            FastDivMode::Exact => n / self.divisor,
        }
    }
}

/// High-throughput dense fixed-interval bucketing kernel for `i64` epoch-millisecond timestamps.
///
/// Counts all timestamps `ts` within `[origin_ms, origin_ms + counts.len() * interval_ms)` into
/// `counts[((ts - origin_ms) / interval_ms) as usize]` using reciprocal multiplication and 4-way
/// unrolling. Returns the number of timestamps counted (excluding any out-of-range values).
pub fn dense_bucket_timestamps_i64(
    timestamps: &[i64],
    origin_ms: i64,
    interval_ms: i64,
    counts: &mut [u64],
) -> u64 {
    if timestamps.is_empty() || counts.is_empty() || interval_ms <= 0 {
        return 0;
    }
    let num_buckets = counts.len();
    let d = interval_ms as u64;
    let span_span = (num_buckets as u64).saturating_mul(d);
    let fast_div = FastDivU64::new(d, span_span.saturating_sub(1));
    let mut counted = 0_u64;

    let (chunks, remainder) = timestamps.as_chunks::<4>();
    for chunk in chunks {
        let d0 = (chunk[0].wrapping_sub(origin_ms)) as u64;
        let d1 = (chunk[1].wrapping_sub(origin_ms)) as u64;
        let d2 = (chunk[2].wrapping_sub(origin_ms)) as u64;
        let d3 = (chunk[3].wrapping_sub(origin_ms)) as u64;

        if d0 < span_span && d1 < span_span && d2 < span_span && d3 < span_span {
            let b0 = fast_div.div(d0) as usize;
            let b1 = fast_div.div(d1) as usize;
            let b2 = fast_div.div(d2) as usize;
            let b3 = fast_div.div(d3) as usize;
            counts[b0] += 1;
            counts[b1] += 1;
            counts[b2] += 1;
            counts[b3] += 1;
            counted += 4;
        } else {
            for delta in [d0, d1, d2, d3] {
                if delta < span_span {
                    let b = fast_div.div(delta) as usize;
                    counts[b] += 1;
                    counted += 1;
                }
            }
        }
    }

    for &ts in remainder {
        let delta = (ts.wrapping_sub(origin_ms)) as u64;
        if delta < span_span {
            let b = fast_div.div(delta) as usize;
            counts[b] += 1;
            counted += 1;
        }
    }

    counted
}

// ================================================================================================
// Time Zone, Formatting, Offset & Date Math Helpers (via `jiff`)
// ================================================================================================

fn parse_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Resolves an optional OpenSearch `time_zone` string (IANA name or fixed offset) to a
/// [`jiff::tz::TimeZone`].
pub fn resolve_time_zone(tz: Option<&str>) -> QuorixResult<TimeZone> {
    let Some(raw) = tz else {
        return Ok(TimeZone::UTC);
    };
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("utc") || s == "Z" {
        return Ok(TimeZone::UTC);
    }
    if let Some(tz) = quorix_index::java_zone_id(s) {
        return Ok(tz);
    }
    if s.starts_with('+') || s.starts_with('-') {
        return parse_fixed_offset_tz(s);
    }
    TimeZone::get(s).map_err(|e| parse_err(format!("invalid [time_zone] value [{s}]: {e}")))
}

fn parse_fixed_offset_tz(s: &str) -> QuorixResult<TimeZone> {
    let sign = if s.starts_with('-') { -1_i32 } else { 1_i32 };
    let rest = &s[1..];
    let (hours, minutes): (i32, i32) = if let Some((h_str, m_str)) = rest.split_once(':') {
        let h: i32 = h_str
            .parse()
            .map_err(|_| parse_err(format!("invalid UTC offset [{s}]")))?;
        let m: i32 = m_str
            .parse()
            .map_err(|_| parse_err(format!("invalid UTC offset [{s}]")))?;
        (h, m)
    } else if rest.len() == 4 {
        let h: i32 = rest[..2]
            .parse()
            .map_err(|_| parse_err(format!("invalid UTC offset [{s}]")))?;
        let m: i32 = rest[2..]
            .parse()
            .map_err(|_| parse_err(format!("invalid UTC offset [{s}]")))?;
        (h, m)
    } else if rest.len() <= 2 {
        let h: i32 = rest
            .parse()
            .map_err(|_| parse_err(format!("invalid UTC offset [{s}]")))?;
        (h, 0)
    } else {
        return Err(parse_err(format!("invalid UTC offset [{s}]")));
    };
    if hours > 18 || minutes >= 60 {
        return Err(parse_err(format!("UTC offset out of range [{s}]")));
    }
    let total_secs = sign * (hours * 3600 + minutes * 60);
    let offset = Offset::from_seconds(total_secs)
        .map_err(|e| parse_err(format!("invalid UTC offset [{s}]: {e}")))?;
    Ok(TimeZone::fixed(offset))
}

/// Formats an epoch millisecond timestamp in `tz` matching OpenSearch's default
/// `strict_date_optional_time` output (e.g. `"2025-03-09T02:00:00.000-05:00"` or
/// `"2025-03-09T07:00:00.000Z"`).
#[must_use]
pub fn format_epoch_millis(ms: i64, tz: &TimeZone) -> String {
    let Ok(ts) = Timestamp::from_millisecond(ms) else {
        return ms.to_string();
    };
    let zdt = ts.to_zoned_datetime(tz.clone());
    let dt = zdt.datetime();
    let frac_ms = (dt.subsec_nanosecond() / 1_000_000).unsigned_abs();
    let off = zdt.offset().seconds();
    if off == 0 {
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
            dt.year(),
            dt.month(),
            dt.day(),
            dt.hour(),
            dt.minute(),
            dt.second(),
            frac_ms
        )
    } else {
        let sign = if off < 0 { '-' } else { '+' };
        let abs = off.unsigned_abs();
        let h = abs / 3600;
        let m = (abs % 3600) / 60;
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}{sign}{h:02}:{m:02}",
            dt.year(),
            dt.month(),
            dt.day(),
            dt.hour(),
            dt.minute(),
            dt.second(),
            frac_ms
        )
    }
}

/// Formats an epoch millisecond timestamp in `tz` with an optional named OpenSearch format or Java
/// date pattern. Falls back to [`format_epoch_millis`] when `format` is `None`, empty, or an ISO
/// default format.
#[must_use]
pub fn format_epoch_millis_with_format(ms: i64, tz: &TimeZone, format: Option<&str>) -> String {
    format
        .and_then(|format| quorix_index::format_epoch_millis_in_zone(ms, tz, format))
        .unwrap_or_else(|| format_epoch_millis(ms, tz))
}

/// Parses a signed or unsigned fixed offset string (e.g. `"+6h"`, `"-30m"`, `"500ms"`).
pub fn parse_offset_ms(offset: Option<&str>) -> QuorixResult<i64> {
    let Some(raw) = offset else {
        return Ok(0);
    };
    let s = raw.trim();
    if s.is_empty() || s == "0" {
        return Ok(0);
    }
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        (-1_i64, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (1_i64, r)
    } else {
        (1_i64, s)
    };
    // "0ms", "0d": no interval, but a valid offset.
    let unit = rest.trim_start_matches('0');
    if unit.len() < rest.len() && ["", "ms", "s", "m", "h", "d"].contains(&unit) {
        return Ok(0);
    }
    let fi = FixedInterval::parse(rest)
        .ok_or_else(|| parse_err(format!("invalid [date_histogram.offset] value [{s}]")))?;
    sign.checked_mul(fi.millis)
        .ok_or_else(|| parse_err(format!("offset overflow [{s}]")))
}

/// Parses a [`DateBound`] (epoch millis, ISO-8601 string, or OpenSearch date-math expression)
/// into epoch milliseconds relative to `now_ms` in `tz`.
pub fn parse_date_bound_ms(bound: &DateBound, tz: &TimeZone, now_ms: i64) -> QuorixResult<i64> {
    parse_date_bound_ms_with_format(bound, tz, now_ms, None)
}

/// [`parse_date_bound_ms`] that first reads the date anchor with the aggregation or mapped
/// date `format` (`||`-separated alternatives), like OpenSearch does for bounds and `missing`.
pub fn parse_date_bound_ms_with_format(
    bound: &DateBound,
    tz: &TimeZone,
    now_ms: i64,
    format: Option<&str>,
) -> QuorixResult<i64> {
    match bound {
        DateBound::Unbounded => Ok(i64::MIN),
        DateBound::EpochMillis(ms) => Ok(format
            .filter(|f| !f.trim().is_empty())
            .and_then(|f| quorix_index::parse_date_with_format(&ms.to_string(), f))
            .unwrap_or(*ms)),
        DateBound::Expression(expr) => parse_date_math_ms_with_format(expr, tz, now_ms, format),
    }
}

/// Date format an aggregation over `field` renders and parses dates with: the aggregation's own
/// `format`, else the explicit `format` mapped on the field.
pub(crate) fn effective_date_format(
    spec_format: Option<&str>,
    field: &str,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> Option<String> {
    if let Some(f) = spec_format.map(str::trim).filter(|f| !f.is_empty()) {
        return Some(f.to_owned());
    }
    segments.iter().find_map(|s| {
        let fid = s.field_id_by_name(field, sec)?;
        s.date_format(fid, sec)
    })
}

/// First `||` alternative of a date format, the one used to render values.
pub(crate) fn first_date_format(format: Option<&str>) -> Option<&str> {
    format.map(|f| f.split("||").next().unwrap_or(f).trim())
}

/// Parses an ISO-8601 date/timestamp or OpenSearch date-math expression (e.g. `"now-1h/d"`,
/// `"now-7d/d"`, `"2025-01-01||+1M/d"`, `"2025-03-09T07:00:00Z"`).
pub fn parse_date_math_ms(expr: &str, tz: &TimeZone, now_ms: i64) -> QuorixResult<i64> {
    parse_date_math_ms_with_format(expr, tz, now_ms, None)
}

/// [`parse_date_math_ms`] whose date anchor is read with `format` first (see
/// [`parse_date_bound_ms_with_format`]) and falls back to ISO-8601 when it does not match.
pub fn parse_date_math_ms_with_format(
    expr: &str,
    tz: &TimeZone,
    now_ms: i64,
    format: Option<&str>,
) -> QuorixResult<i64> {
    let s = expr.trim();
    if s.is_empty() {
        return Err(parse_err("empty date expression"));
    }

    let (anchor_str, ops_str) = if let Some((a, b)) = s.split_once("||") {
        (a.trim(), b.trim())
    } else if let Some(rest) = s.strip_prefix("now") {
        ("now", rest.trim())
    } else {
        (s, "")
    };

    let mut ms = if anchor_str == "now" {
        now_ms
    } else if let Some(ms) = format
        .filter(|f| !f.trim().is_empty())
        .and_then(|f| quorix_index::parse_date_with_format(anchor_str, f).map(|ms| (ms, f)))
        .map(|(ms, f)| local_to_zone(ms, anchor_str, f, tz))
    {
        ms
    } else {
        parse_iso_to_epoch_ms(anchor_str, tz).map_err(|_| {
            let shown = format
                .filter(|f| !f.trim().is_empty())
                .unwrap_or("strict_date_optional_time||epoch_millis");
            QuorixError::date_parse_failed(
                anchor_str,
                shown,
                &quorix_index::date_text_failure(anchor_str, shown),
            )
        })?
    };

    if ops_str.is_empty() {
        return Ok(ms);
    }

    let bytes = ops_str.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        match bytes[i] {
            b'/' => {
                i += 1;
                if i >= bytes.len() {
                    return Err(parse_err(format!("trailing `/` in date math [{s}]")));
                }
                let unit = bytes[i] as char;
                i += 1;
                ms = round_down_unit_ms(ms, unit, tz, s)?;
            }
            b'+' | b'-' => {
                let sign = if bytes[i] == b'-' { -1_i64 } else { 1_i64 };
                i += 1;
                let num_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let amount: i64 = if i == num_start {
                    1
                } else {
                    ops_str[num_start..i]
                        .parse()
                        .map_err(|_| parse_err(format!("invalid number in date math [{s}]")))?
                };
                if i >= bytes.len() {
                    return Err(parse_err(format!("missing unit in date math [{s}]")));
                }
                let unit = bytes[i] as char;
                i += 1;
                ms = add_unit_ms(ms, sign.saturating_mul(amount), unit, tz, s)?;
            }
            _ => {
                return Err(parse_err(format!(
                    "unexpected token in date math expression [{s}] at offset {i}"
                )));
            }
        }
    }

    Ok(ms)
}

/// Reads a date parsed with a custom `format` as wall-clock time of `tz` when neither the text nor
/// the format names a zone or an epoch.
fn local_to_zone(ms: i64, text: &str, format: &str, tz: &TimeZone) -> i64 {
    let epoch = format.split("||").any(|f| f.trim().starts_with("epoch_"));
    if epoch || has_zone_suffix(text) {
        return ms;
    }
    let Ok(ts) = Timestamp::from_millisecond(ms) else {
        return ms;
    };
    ts.to_zoned_datetime(TimeZone::UTC)
        .datetime()
        .to_zoned_datetime(tz.clone())
        .map_or(ms, |z| z.timestamp().as_millisecond())
}

/// `true` when a date text with a time part ends in `Z` or a numeric UTC offset.
fn has_zone_suffix(text: &str) -> bool {
    let t = text.trim();
    if !t.contains(':') {
        return false;
    }
    if t.ends_with('Z') {
        return true;
    }
    let b = t.as_bytes();
    let tail = |n: usize| b.len() > n && matches!(b[b.len() - n - 1], b'+' | b'-');
    let digits = |n: usize| b[b.len() - n..].iter().all(u8::is_ascii_digit);
    (tail(4) && digits(4))
        || (tail(5)
            && b[b.len() - 3] == b':'
            && digits(2)
            && b[b.len() - 5..b.len() - 3].iter().all(u8::is_ascii_digit))
}

fn parse_iso_to_epoch_ms(s: &str, tz: &TimeZone) -> QuorixResult<i64> {
    // Four digits are a year: `strict_date_optional_time` is tried before `epoch_millis`.
    if s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit()) {
        return parse_iso_to_epoch_ms(&format!("{s}-01-01"), tz);
    }
    if let Ok(ms) = s.parse::<i64>() {
        return Ok(ms);
    }
    if let Ok(ts) = s.parse::<Timestamp>() {
        return Ok(ts.as_millisecond());
    }
    if let Ok(zdt) = s.parse::<ZonedDateTime>() {
        return Ok(zdt.timestamp().as_millisecond());
    }
    if let Ok(dt) = s.parse::<jiff::civil::DateTime>() {
        let zdt = tz
            .to_ambiguous_zoned_datetime(dt)
            .compatible()
            .map_err(|e| parse_err(format!("invalid timestamp [{s}]: {e}")))?;
        return Ok(zdt.timestamp().as_millisecond());
    }
    if let Ok(d) = s.parse::<Date>() {
        let dt = d.at(0, 0, 0, 0);
        let zdt = tz
            .to_ambiguous_zoned_datetime(dt)
            .compatible()
            .map_err(|e| parse_err(format!("invalid date [{s}]: {e}")))?;
        return Ok(zdt.timestamp().as_millisecond());
    }
    Err(parse_err(format!(
        "invalid date or date-math expression [{s}]"
    )))
}

fn round_down_unit_ms(ms: i64, unit: char, tz: &TimeZone, orig: &str) -> QuorixResult<i64> {
    let interval = match unit {
        's' => CalendarInterval::Second,
        'm' => CalendarInterval::Minute,
        'h' | 'H' => CalendarInterval::Hour,
        'd' => CalendarInterval::Day,
        'w' => CalendarInterval::Week,
        'M' => CalendarInterval::Month,
        'q' => CalendarInterval::Quarter,
        'y' => CalendarInterval::Year,
        _ => {
            return Err(parse_err(format!(
                "unsupported rounding unit `{unit}` in date math [{orig}]"
            )));
        }
    };
    floor_calendar_ms(ms, interval, tz)
}

fn add_unit_ms(ms: i64, amount: i64, unit: char, tz: &TimeZone, orig: &str) -> QuorixResult<i64> {
    let ts = Timestamp::from_millisecond(ms)
        .map_err(|e| parse_err(format!("timestamp out of range in [{orig}]: {e}")))?;
    let zdt = ts.to_zoned_datetime(tz.clone());
    let span = match unit {
        's' => Span::new().seconds(amount),
        'm' => Span::new().minutes(amount),
        'h' | 'H' => Span::new().hours(amount),
        'd' => Span::new().days(amount),
        'w' => Span::new().weeks(amount),
        'M' => Span::new().months(amount),
        'q' => Span::new().months(amount.saturating_mul(3)),
        'y' => Span::new().years(amount),
        _ => {
            return Err(parse_err(format!(
                "unsupported unit `{unit}` in date math [{orig}]"
            )));
        }
    };
    let next = zdt
        .checked_add(span)
        .map_err(|e| parse_err(format!("date math overflow in [{orig}]: {e}")))?;
    Ok(next.timestamp().as_millisecond())
}

const UTC_MS_PER_DAY: i64 = 86_400_000;
const UTC_CALENDAR_BASE_YEAR: i64 = 1900;
const UTC_CALENDAR_YEARS: usize = 300;

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 -> `(year, month, day)`.
#[inline]
const fn utc_civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// Inverse of [`utc_civil_from_days`]: `(year, month, day)` -> days since 1970-01-01.
#[inline]
const fn utc_days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m as i64 - 3 } else { m as i64 + 9 };
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[inline]
fn utc_calendar_floor_opt(ms: i64, interval: CalendarInterval) -> Option<i64> {
    if !(-8_000_000_000_000_000_i64..=8_000_000_000_000_000_i64).contains(&ms) {
        return None;
    }
    let out = match interval {
        CalendarInterval::Second => ms.div_euclid(1_000) * 1_000,
        CalendarInterval::Minute => ms.div_euclid(60_000) * 60_000,
        CalendarInterval::Hour => ms.div_euclid(3_600_000) * 3_600_000,
        CalendarInterval::Day => ms.div_euclid(UTC_MS_PER_DAY) * UTC_MS_PER_DAY,
        CalendarInterval::Week => {
            let day = ms.div_euclid(UTC_MS_PER_DAY);
            let monday = day - (day + 3).rem_euclid(7);
            monday * UTC_MS_PER_DAY
        }
        CalendarInterval::Month => {
            let day = ms.div_euclid(UTC_MS_PER_DAY);
            let (y, m, _) = utc_civil_from_days(day);
            utc_days_from_civil(y, m, 1) * UTC_MS_PER_DAY
        }
        CalendarInterval::Quarter => {
            let day = ms.div_euclid(UTC_MS_PER_DAY);
            let (y, m, _) = utc_civil_from_days(day);
            let qm = ((m - 1) / 3) * 3 + 1;
            utc_days_from_civil(y, qm, 1) * UTC_MS_PER_DAY
        }
        CalendarInterval::Year => {
            let day = ms.div_euclid(UTC_MS_PER_DAY);
            let (y, _, _) = utc_civil_from_days(day);
            utc_days_from_civil(y, 1, 1) * UTC_MS_PER_DAY
        }
    };
    Some(out)
}

#[inline]
fn utc_calendar_next_opt(bucket_ms: i64, interval: CalendarInterval) -> Option<i64> {
    if !(-8_000_000_000_000_000_i64..=8_000_000_000_000_000_i64).contains(&bucket_ms) {
        return None;
    }
    let out = match interval {
        CalendarInterval::Second => bucket_ms.checked_add(1_000)?,
        CalendarInterval::Minute => bucket_ms.checked_add(60_000)?,
        CalendarInterval::Hour => bucket_ms.checked_add(3_600_000)?,
        CalendarInterval::Day => bucket_ms.checked_add(UTC_MS_PER_DAY)?,
        CalendarInterval::Week => bucket_ms.checked_add(7 * UTC_MS_PER_DAY)?,
        CalendarInterval::Month => {
            let day = bucket_ms.div_euclid(UTC_MS_PER_DAY);
            let (y, m, _) = utc_civil_from_days(day);
            let (ny, nm) = if m == 12 { (y + 1, 1) } else { (y, m + 1) };
            utc_days_from_civil(ny, nm, 1) * UTC_MS_PER_DAY
        }
        CalendarInterval::Quarter => {
            let day = bucket_ms.div_euclid(UTC_MS_PER_DAY);
            let (y, m, _) = utc_civil_from_days(day);
            let q = (m - 1) / 3;
            let (ny, nm) = if q == 3 {
                (y + 1, 1)
            } else {
                (y, (q + 1) * 3 + 1)
            };
            utc_days_from_civil(ny, nm, 1) * UTC_MS_PER_DAY
        }
        CalendarInterval::Year => {
            let day = bucket_ms.div_euclid(UTC_MS_PER_DAY);
            let (y, _, _) = utc_civil_from_days(day);
            utc_days_from_civil(y + 1, 1, 1) * UTC_MS_PER_DAY
        }
    };
    Some(out)
}

const UTC_CALENDAR_MONTHS: usize = UTC_CALENDAR_YEARS * 12;

const fn build_utc_month_starts() -> [i64; UTC_CALENDAR_MONTHS + 1] {
    let mut table = [0_i64; UTC_CALENDAR_MONTHS + 1];
    let mut idx = 0_usize;
    while idx <= UTC_CALENDAR_MONTHS {
        let year = UTC_CALENDAR_BASE_YEAR + (idx / 12) as i64;
        let month = (idx % 12) as u32 + 1;
        table[idx] = utc_days_from_civil(year, month, 1) * UTC_MS_PER_DAY;
        idx += 1;
    }
    table
}

/// Precomputed month-start timestamps (epoch ms, UTC) for `UTC_CALENDAR_BASE_YEAR..+UTC_CALENDAR_YEARS`.
static UTC_MONTH_STARTS_MS: [i64; UTC_CALENDAR_MONTHS + 1] = build_utc_month_starts();

/// Granule width of [`UTC_MONTH_LUT`] as a power of two: `2^31` ms is about 24.9 days, shorter than
/// the shortest month (28 days), so a granule holds at most one month boundary.
const UTC_MONTH_LUT_SHIFT: u32 = 31;

/// Span of the month table in ms (`UTC_MONTH_STARTS_MS[last] - UTC_MONTH_STARTS_MS[0]`).
const UTC_MONTH_SPAN_MS: u64 = {
    let starts = build_utc_month_starts();
    (starts[UTC_CALENDAR_MONTHS] - starts[0]) as u64
};

const UTC_MONTH_LUT_LEN: usize = (UTC_MONTH_SPAN_MS >> UTC_MONTH_LUT_SHIFT) as usize + 1;

/// For every `2^31` ms granule of the month table, the index of the month containing the
/// granule's first millisecond.
static UTC_MONTH_LUT: [u16; UTC_MONTH_LUT_LEN] = {
    let starts = build_utc_month_starts();
    let mut lut = [0_u16; UTC_MONTH_LUT_LEN];
    let mut month = 0_usize;
    let mut granule = 0_usize;
    while granule < UTC_MONTH_LUT_LEN {
        let granule_start = starts[0] + ((granule as i64) << UTC_MONTH_LUT_SHIFT);
        while month + 1 < UTC_CALENDAR_MONTHS && starts[month + 1] <= granule_start {
            month += 1;
        }
        lut[granule] = month as u16;
        granule += 1;
    }
    lut
};

/// Month index of `shifted_ms` from the `UTC_MONTH_LUT` granule table plus one branch-free
/// correction against the next month boundary; `None` outside the table's year range.
#[inline]
fn utc_month_index_fast(shifted_ms: i64) -> Option<usize> {
    let rel = shifted_ms.wrapping_sub(UTC_MONTH_STARTS_MS[0]) as u64;
    if rel >= UTC_MONTH_SPAN_MS {
        return None;
    }
    let base = usize::from(UTC_MONTH_LUT[(rel >> UTC_MONTH_LUT_SHIFT) as usize]);
    Some(base + usize::from(shifted_ms >= UTC_MONTH_STARTS_MS[base + 1]))
}

#[inline]
fn utc_calendar_bucket_index(shifted_ms: i64, interval: CalendarInterval) -> Option<usize> {
    let month_idx = utc_month_index_fast(shifted_ms)?;
    match interval {
        CalendarInterval::Month => Some(month_idx),
        CalendarInterval::Quarter => Some(month_idx / 3),
        CalendarInterval::Year => Some(month_idx / 12),
        _ => None,
    }
}

#[inline]
fn utc_calendar_key_from_index(
    idx: usize,
    interval: CalendarInterval,
    offset_ms: i64,
) -> Option<i64> {
    let (year_offset, month) = match interval {
        CalendarInterval::Month => (idx / 12, (idx % 12) as u32 + 1),
        CalendarInterval::Quarter => (idx / 4, ((idx % 4) as u32) * 3 + 1),
        CalendarInterval::Year => (idx, 1),
        _ => return None,
    };
    let year = UTC_CALENDAR_BASE_YEAR + i64::try_from(year_offset).ok()?;
    let day = utc_days_from_civil(year, month, 1);
    day.checked_mul(UTC_MS_PER_DAY)?.checked_add(offset_ms)
}

/// Rounds `ms` down to the start of the containing calendar bucket in `tz` (DST-safe via `jiff`).
pub fn floor_calendar_ms(ms: i64, interval: CalendarInterval, tz: &TimeZone) -> QuorixResult<i64> {
    if tz == &TimeZone::UTC
        && let Some(floored) = utc_calendar_floor_opt(ms, interval)
    {
        return Ok(floored);
    }
    let ts = Timestamp::from_millisecond(ms)
        .map_err(|e| parse_err(format!("timestamp out of range: {e}")))?;
    let zdt = ts.to_zoned_datetime(tz.clone());
    let d = zdt.date();
    let t = zdt.time();
    // Sub-day calendar floors keep the instant's own UTC offset so DST fallbacks do not collapse
    // two distinct hours into the earlier offset via `.compatible()`.
    match interval {
        CalendarInterval::Second => {
            return Ok(ms - i64::from(zdt.subsec_nanosecond() / 1_000_000));
        }
        CalendarInterval::Minute => {
            return Ok(ms
                - i64::from(t.second()) * 1_000
                - i64::from(zdt.subsec_nanosecond() / 1_000_000));
        }
        CalendarInterval::Hour => {
            return Ok(ms
                - i64::from(t.minute()) * 60_000
                - i64::from(t.second()) * 1_000
                - i64::from(zdt.subsec_nanosecond() / 1_000_000));
        }
        _ => {}
    }
    let floored_dt = match interval {
        CalendarInterval::Second | CalendarInterval::Minute | CalendarInterval::Hour => {
            unreachable!("handled above")
        }
        CalendarInterval::Day => d.at(0, 0, 0, 0),
        CalendarInterval::Week => {
            let days_from_monday = match d.weekday() {
                Weekday::Monday => 0,
                Weekday::Tuesday => 1,
                Weekday::Wednesday => 2,
                Weekday::Thursday => 3,
                Weekday::Friday => 4,
                Weekday::Saturday => 5,
                Weekday::Sunday => 6,
            };
            let mon = d
                .checked_sub(Span::new().days(days_from_monday))
                .map_err(|e| parse_err(format!("week floor overflow: {e}")))?;
            mon.at(0, 0, 0, 0)
        }
        CalendarInterval::Month => Date::constant(d.year(), d.month(), 1).at(0, 0, 0, 0),
        CalendarInterval::Quarter => {
            let q_month = ((d.month() - 1) / 3) * 3 + 1;
            Date::constant(d.year(), q_month, 1).at(0, 0, 0, 0)
        }
        CalendarInterval::Year => Date::constant(d.year(), 1, 1).at(0, 0, 0, 0),
    };
    let floored_zdt = tz
        .to_ambiguous_zoned_datetime(floored_dt)
        .compatible()
        .map_err(|e| parse_err(format!("timezone rounding error: {e}")))?;
    Ok(floored_zdt.timestamp().as_millisecond())
}

/// Advances a calendar bucket start `bucket_ms` by exactly one `interval` in `tz` (DST-safe).
pub fn next_calendar_ms(
    bucket_ms: i64,
    interval: CalendarInterval,
    tz: &TimeZone,
) -> QuorixResult<i64> {
    if tz == &TimeZone::UTC
        && let Some(next) = utc_calendar_next_opt(bucket_ms, interval)
    {
        return Ok(next);
    }
    let ts = Timestamp::from_millisecond(bucket_ms)
        .map_err(|e| parse_err(format!("timestamp out of range: {e}")))?;
    let zdt = ts.to_zoned_datetime(tz.clone());
    let next = match interval {
        CalendarInterval::Second => zdt.checked_add(Span::new().seconds(1)),
        CalendarInterval::Minute => zdt.checked_add(Span::new().minutes(1)),
        CalendarInterval::Hour => zdt.checked_add(Span::new().hours(1)),
        CalendarInterval::Day => zdt.date().tomorrow().and_then(|d| {
            tz.to_ambiguous_zoned_datetime(d.at(0, 0, 0, 0))
                .compatible()
        }),
        CalendarInterval::Week => zdt.checked_add(Span::new().days(7)).and_then(|z| {
            tz.to_ambiguous_zoned_datetime(z.date().at(0, 0, 0, 0))
                .compatible()
        }),
        CalendarInterval::Month => zdt.checked_add(Span::new().months(1)).and_then(|z| {
            let d = Date::constant(z.year(), z.month(), 1);
            tz.to_ambiguous_zoned_datetime(d.at(0, 0, 0, 0))
                .compatible()
        }),
        CalendarInterval::Quarter => zdt.checked_add(Span::new().months(3)).and_then(|z| {
            let q_month = ((z.month() - 1) / 3) * 3 + 1;
            let d = Date::constant(z.year(), q_month, 1);
            tz.to_ambiguous_zoned_datetime(d.at(0, 0, 0, 0))
                .compatible()
        }),
        CalendarInterval::Year => {
            let d = Date::constant(zdt.year() + 1, 1, 1);
            tz.to_ambiguous_zoned_datetime(d.at(0, 0, 0, 0))
                .compatible()
        }
    }
    .map_err(|e| parse_err(format!("calendar step overflow: {e}")))?;
    Ok(next.timestamp().as_millisecond())
}

// ================================================================================================
// Shared Doc-Value Batch Helpers
// ================================================================================================

#[inline]
pub(crate) fn effective_mask_1024(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    caller_mask: &SelectionMask,
) -> ([u64; MICRO_BATCH_WORDS], u32) {
    let live = segment.effective_live_docs(sec);
    let mut eff = [0_u64; MICRO_BATCH_WORDS];
    if live.fill_selection_mask_1024(base_doc, &mut eff) == 0 {
        return ([0_u64; MICRO_BATCH_WORDS], 0);
    }
    let mut active = 0_u32;
    for (dst, &src) in eff.iter_mut().zip(caller_mask.as_words().iter()) {
        *dst &= src;
        active += dst.count_ones();
    }
    (eff, active)
}

/// Visits every numeric (`f64`) value for active docs in `segment`, invoking `on_value(doc_id, v)`.
/// Handles `NumericF64`, `NumericI64`, `DateMillis`, `NumericU64`, and optional `missing`.
pub(crate) fn for_each_segment_f64(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
    missing: Option<f64>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    mut on_value: impl FnMut(u32, f64),
) -> QuorixResult<()> {
    let max_doc = segment.effective_live_docs(sec).max_doc();
    if max_doc == 0 {
        return Ok(());
    }
    let dv_opt = segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.agg_doc_values(fid, sec));
    let mut mask = SelectionMask::new_empty();

    let Some(dv) = dv_opt else {
        if let Some(m) = missing {
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, &mask);
                    if active > 0 {
                        for (wi, &w_bits) in eff_mask.iter().enumerate() {
                            let mut w = w_bits;
                            let base = base_doc + ((wi as u32) << 6);
                            while w != 0 {
                                let bit = w.trailing_zeros();
                                on_value(base + bit, m);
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
        return Ok(());
    };

    visit_dv_f64(
        seg_idx,
        segment,
        &dv,
        sec,
        missing,
        fill_mask,
        &mut on_value,
    )
}

fn visit_dv_f64(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    dv: &ScopedDocValues<'_>,
    sec: &SecurityContext,
    missing: Option<f64>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    on_value: &mut dyn FnMut(u32, f64),
) -> QuorixResult<()> {
    let max_doc = segment.effective_live_docs(sec).max_doc();
    let kind = dv.column_kind();
    let mut mask = SelectionMask::new_empty();
    let mut base_doc = 0_u32;

    while base_doc < max_doc {
        mask.clear_all();
        fill_mask(seg_idx, base_doc, &mut mask);
        let remaining = (max_doc - base_doc) as usize;
        if remaining < MICRO_BATCH_DOCS {
            mask.mask_tail(remaining);
        }
        if !mask.is_empty() {
            let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, &mask);
            if active > 0 {
                let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                match kind {
                    ColumnKind::NumericF64 => {
                        dv.for_each_batch_1024_f64(base_doc, &eff_mask, |doc_id, vals| {
                            if missing.is_some() {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                            for &v in vals {
                                on_value(doc_id, v);
                            }
                        })?;
                    }
                    ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                        dv.for_each_batch_1024_i64(base_doc, &eff_mask, |doc_id, vals| {
                            if missing.is_some() {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                            for &v in vals {
                                on_value(doc_id, v as f64);
                            }
                        })?;
                    }
                    ColumnKind::NumericU64 => {
                        dv.for_each_batch_1024_u64(base_doc, &eff_mask, |doc_id, vals| {
                            if missing.is_some() {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                            for &v in vals {
                                on_value(doc_id, v as f64);
                            }
                        })?;
                    }
                    ColumnKind::Boolean => {
                        dv.for_each_batch_1024_bool(base_doc, &eff_mask, |doc_id, vals| {
                            if missing.is_some() {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                            for &v in vals {
                                on_value(doc_id, f64::from(u8::from(v)));
                            }
                        })?;
                    }
                    _ => {
                        return Err(parse_err(format!(
                            "field column kind {kind:?} is not numeric"
                        )));
                    }
                }
                if let Some(m) = missing {
                    for wi in 0..MICRO_BATCH_WORDS {
                        let mut miss = eff_mask[wi] & !present_mask[wi];
                        let base = base_doc + ((wi as u32) << 6);
                        while miss != 0 {
                            let bit = miss.trailing_zeros();
                            on_value(base + bit, m);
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
    Ok(())
}

/// Visits every epoch-millisecond (`i64`) value for active docs in `segment`.
pub(crate) fn for_each_segment_i64(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
    missing: Option<i64>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    mut on_value: impl FnMut(u32, i64),
) -> QuorixResult<()> {
    let max_doc = segment.effective_live_docs(sec).max_doc();
    if max_doc == 0 {
        return Ok(());
    }
    let dv_opt = segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.agg_doc_values(fid, sec));
    let mut mask = SelectionMask::new_empty();

    let Some(dv) = dv_opt else {
        if let Some(m) = missing {
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, &mask);
                    if active > 0 {
                        for (wi, &w_bits) in eff_mask.iter().enumerate() {
                            let mut w = w_bits;
                            let base = base_doc + ((wi as u32) << 6);
                            while w != 0 {
                                let bit = w.trailing_zeros();
                                on_value(base + bit, m);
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
        return Ok(());
    };

    let kind = dv.column_kind();
    let mut base_doc = 0_u32;
    while base_doc < max_doc {
        mask.clear_all();
        fill_mask(seg_idx, base_doc, &mut mask);
        let remaining = (max_doc - base_doc) as usize;
        if remaining < MICRO_BATCH_DOCS {
            mask.mask_tail(remaining);
        }
        if !mask.is_empty() {
            let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, &mask);
            if active > 0 {
                let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                match kind {
                    ColumnKind::DateMillis | ColumnKind::NumericI64 => {
                        dv.for_each_batch_1024_i64(base_doc, &eff_mask, |doc_id, vals| {
                            if missing.is_some() {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                            for &v in vals {
                                on_value(doc_id, v);
                            }
                        })?;
                    }
                    ColumnKind::NumericU64 => {
                        dv.for_each_batch_1024_u64(base_doc, &eff_mask, |doc_id, vals| {
                            if missing.is_some() {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                            for &v in vals {
                                on_value(doc_id, v as i64);
                            }
                        })?;
                    }
                    ColumnKind::NumericF64 => {
                        dv.for_each_batch_1024_f64(base_doc, &eff_mask, |doc_id, vals| {
                            if missing.is_some() {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                            for &v in vals {
                                on_value(doc_id, v as i64);
                            }
                        })?;
                    }
                    _ => {
                        return Err(parse_err(format!(
                            "field column kind {kind:?} is not date/numeric"
                        )));
                    }
                }
                if let Some(m) = missing {
                    for wi in 0..MICRO_BATCH_WORDS {
                        let mut miss = eff_mask[wi] & !present_mask[wi];
                        let base = base_doc + ((wi as u32) << 6);
                        while miss != 0 {
                            let bit = miss.trailing_zeros();
                            on_value(base + bit, m);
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
    Ok(())
}

/// Executes nested `sub_aggs` for a single bucket's per-segment sorted doc-ID lists.
pub(crate) fn run_sub_aggs_for_bucket(
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    seg_docs: &[Vec<u32>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
) -> QuorixResult<BTreeMap<String, AggResult>> {
    if sub_aggs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut cursors: Vec<MonotonicDocCursor<'_>> = seg_docs
        .iter()
        .map(|docs| MonotonicDocCursor::new(docs))
        .collect();
    execute_sub_aggs(sub_aggs, segments, sec, ctx, |seg_idx, base_doc, mask| {
        if let Some(cursor) = cursors.get_mut(seg_idx) {
            cursor.fill_window(base_doc, mask);
        }
    })
}

/// Checks if a field exists and is readable under FLS (returns `Ok(())` if missing/unmapped).
pub(crate) fn check_field_fls(
    segments: &[Arc<dyn SegmentReader>],
    field: &str,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    for segment in segments {
        if segment.field_id_by_name(field, sec).is_some() {
            return Ok(());
        }
    }
    Ok(())
}

/// Tells whether a document already counted for a bucket, so that several values of one
/// document in the same bucket count it once. It does nothing for a column with one value per
/// document.
#[derive(Default)]
pub(crate) struct DocBucketDedup {
    multi_valued: bool,
    doc: Option<u32>,
    highest: i64,
    seen: Vec<i64>,
}

impl DocBucketDedup {
    pub(crate) fn start_segment(
        &mut self,
        segment: &dyn SegmentReader,
        field: &str,
        sec: &SecurityContext,
    ) {
        self.multi_valued = segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec))
            .is_some_and(|dv| dv.is_multi_valued());
        self.doc = None;
    }

    #[inline]
    pub(crate) fn first_time(&mut self, doc: u32, bucket: i64) -> bool {
        !self.multi_valued || self.record(doc, bucket)
    }

    fn record(&mut self, doc: u32, bucket: i64) -> bool {
        if self.doc != Some(doc) {
            self.doc = Some(doc);
            self.seen.clear();
        } else if bucket <= self.highest && self.seen.contains(&bucket) {
            return false;
        }
        // Ascending values need no search.
        if self.seen.is_empty() || bucket > self.highest {
            self.highest = bucket;
        }
        self.seen.push(bucket);
        true
    }
}

// ================================================================================================
// 1. Numeric `histogram` Execution
// ================================================================================================

/// How the buckets of a `date_histogram` are cut when the zone decides where they start.
#[derive(Clone, Copy)]
pub(crate) enum Step {
    Calendar(CalendarInterval),
    Fixed(i64),
}

impl Step {
    pub(crate) fn floor(self, ms: i64, tz: &TimeZone) -> QuorixResult<i64> {
        match self {
            Self::Calendar(cal) => floor_calendar_ms(ms, cal, tz),
            Self::Fixed(interval) => crate::fixed_local::floor_fixed_local_ms(ms, interval, tz),
        }
    }

    pub(crate) fn next(self, ms: i64, tz: &TimeZone) -> QuorixResult<i64> {
        match self {
            Self::Calendar(cal) => next_calendar_ms(ms, cal, tz),
            Self::Fixed(interval) => crate::fixed_local::next_fixed_local_ms(ms, interval, tz),
        }
    }
}

/// The key of the bucket after the one at `key`.
pub(crate) fn next_date_histogram_key(spec: &DateHistogramSpec, key: i64) -> QuorixResult<i64> {
    let tz = resolve_time_zone(spec.time_zone.as_deref())?;
    let offset_ms = parse_offset_ms(spec.offset.as_deref())?;
    let step = spec
        .fixed_interval
        .map(|f| Step::Fixed(f.millis))
        .or(spec.calendar_interval.map(Step::Calendar))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "Invalid interval specified, must be non-null and non-empty".to_owned(),
        })?;
    Ok(step
        .next(key.wrapping_sub(offset_ms), &tz)?
        .saturating_add(offset_ms))
}

/// `key_as_string` of a bucket key of `spec`.
pub(crate) fn date_histogram_key_string(
    spec: &DateHistogramSpec,
    key: i64,
) -> QuorixResult<String> {
    let tz = resolve_time_zone(spec.time_zone.as_deref())?;
    Ok(format_epoch_millis_with_format(
        key,
        &tz,
        first_date_format(spec.format.as_deref()),
    ))
}

/// The keys of the empty buckets that a `date_histogram` with `min_doc_count` 0 shows, when `seen`
/// are its first and last bucket with documents.
pub(crate) fn date_keys_to_fill(
    spec: &DateHistogramSpec,
    seen: Option<(i64, i64)>,
    ctx: &AggContext<'_>,
) -> QuorixResult<Vec<i64>> {
    let now_ms = quorix_query::moment::now_millis();
    let tz = resolve_time_zone(spec.time_zone.as_deref())?;
    let offset_ms = parse_offset_ms(spec.offset.as_deref())?;
    let step = spec
        .fixed_interval
        .map(|f| Step::Fixed(f.millis))
        .or(spec.calendar_interval.map(Step::Calendar))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "Invalid interval specified, must be non-null and non-empty".to_owned(),
        })?;
    let (mut first, mut last) = seen.unzip();
    if let Some(bounds) = &spec.extended_bounds {
        let key_of = |bound: &DateBound| -> QuorixResult<i64> {
            let ms = parse_date_bound_ms_with_format(bound, &tz, now_ms, spec.format.as_deref())?;
            Ok(step.floor(ms, &tz)?.saturating_add(offset_ms))
        };
        if !matches!(bounds.min, DateBound::Unbounded) {
            let key = key_of(&bounds.min)?;
            first = Some(first.map_or(key, |own| own.min(key)));
        }
        if !matches!(bounds.max, DateBound::Unbounded) {
            let key = key_of(&bounds.max)?;
            last = Some(last.map_or(key, |own| own.max(key)));
        }
    }
    let (Some(mut key), Some(last)) = (first, last) else {
        return Ok(Vec::new());
    };
    let limit = ctx.max_buckets();
    let mut keys = Vec::new();
    while key <= last {
        if keys.len() as u64 >= limit {
            return Err(crate::traits::too_many_buckets_error(
                limit,
                limit.saturating_add(1),
            ));
        }
        keys.push(key);
        let next = step
            .next(key.wrapping_sub(offset_ms), &tz)?
            .saturating_add(offset_ms);
        if next <= key {
            break;
        }
        key = next;
    }
    Ok(keys)
}

/// The number of the numeric `histogram` bucket with `key`, which is a key and no value.
pub(crate) fn bucket_number(spec: &HistogramSpec, key: f64) -> i64 {
    ((key - spec.offset) / spec.interval).round() as i64
}

/// The key of a numeric `histogram` bucket.
pub(crate) fn bucket_key(spec: &HistogramSpec, number: i64) -> f64 {
    numeric_bucket_key(number, spec.interval, spec.offset)
}

/// The numbers of the buckets that a `histogram` with `min_doc_count` 0 shows, when `seen` are
/// its first and last bucket with documents.
pub(crate) fn numbers_to_fill(
    spec: &HistogramSpec,
    seen: Option<(i64, i64)>,
    ctx: &AggContext<'_>,
) -> QuorixResult<std::ops::RangeInclusive<i64>> {
    let (mut first, mut last) = seen.unzip();
    if let Some(bounds) = &spec.extended_bounds {
        let number = |value: f64| numeric_bucket_index(value, spec.interval, spec.offset);
        if bounds.min.is_finite() {
            let own = number(bounds.min);
            first = Some(first.map_or(own, |n| n.min(own)));
        }
        if bounds.max.is_finite() {
            let own = number(bounds.max);
            last = Some(last.map_or(own, |n| n.max(own)));
        }
    }
    let (Some(first), Some(last)) = (first, last) else {
        #[allow(clippy::reversed_empty_ranges)]
        return Ok(1..=0);
    };
    check_empty_bucket_span(0, i128::from(last) - i128::from(first) + 1, ctx)?;
    Ok(first..=last)
}

/// Fails when zero-filling a range of `span` buckets would pass `search.max_buckets`.
pub(crate) fn check_empty_bucket_span(
    min_doc_count: u64,
    span: i128,
    ctx: &AggContext<'_>,
) -> QuorixResult<()> {
    let limit = ctx.max_buckets();
    if min_doc_count == 0 && span > i128::from(limit) {
        return Err(crate::traits::too_many_buckets_error(
            limit,
            limit.saturating_add(1),
        ));
    }
    Ok(())
}

/// `hard_bounds` hold on the key of the bucket (the lower edge), and the maximum is exclusive.
pub(crate) fn outside_hard_bounds(
    spec: &HistogramSpec,
    bucket: i64,
    interval: f64,
    offset: f64,
) -> bool {
    spec.hard_bounds.as_ref().is_some_and(|hb| {
        let key = bucket as f64 * interval + offset;
        key < hb.min || key > hb.max
    })
}

#[inline]
pub(crate) fn numeric_bucket_index(value: f64, interval: f64, offset: f64) -> i64 {
    ((value - offset) / interval).floor() as i64
}

#[inline]
pub(crate) fn numeric_bucket_key(bucket_idx: i64, interval: f64, offset: f64) -> f64 {
    (bucket_idx as f64) * interval + offset
}

/// Executes a numeric `histogram` aggregation across `segments` with dense-array fast path and
/// sparse `hashbrown` fallback.
#[allow(clippy::too_many_arguments)]
pub fn execute_histogram_agg(
    spec: &HistogramSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<HistogramResult> {
    if spec.interval <= 0.0 || !spec.interval.is_finite() {
        return Err(parse_err("[histogram.interval] must be > 0 and finite"));
    }
    let order = BucketOrder::new(&spec.order, sub_aggs)?;
    check_field_fls(segments, &spec.field, sec)?;

    let interval = spec.interval;
    let offset = spec.offset;
    let has_sub_aggs = !sub_aggs.is_empty();
    let date_keys = crate::range_values::is_date_field(segments, &spec.field, sec);
    let bool_keys = crate::range_values::is_boolean_field(segments, &spec.field, sec);

    let mut min_idx: Option<i64> = None;
    let mut max_idx: Option<i64> = None;

    // Pass 1: discover bucket bounds so we can choose dense Vec<u64> vs sparse HashMap.
    for (seg_idx, segment) in segments.iter().enumerate() {
        crate::range_values::for_each_histogram_value(
            seg_idx,
            segment.as_ref(),
            &spec.field,
            sec,
            spec.missing,
            fill_mask,
            interval,
            offset,
            spec.hard_bounds.as_ref().map(|hb| (hb.min, hb.max)),
            |_doc_id, v| {
                if !v.is_finite() {
                    return;
                }
                let b = numeric_bucket_index(v, interval, offset);
                if outside_hard_bounds(spec, b, interval, offset) {
                    return;
                }
                min_idx = Some(min_idx.map_or(b, |m| m.min(b)));
                max_idx = Some(max_idx.map_or(b, |m| m.max(b)));
            },
        )?;
    }

    if let Some(ref eb) = spec.extended_bounds {
        if eb.min.is_finite() {
            let eb_min = numeric_bucket_index(eb.min, interval, offset);
            min_idx = Some(min_idx.map_or(eb_min, |m| m.min(eb_min)));
        }
        if eb.max.is_finite() {
            let eb_max = numeric_bucket_index(eb.max, interval, offset);
            max_idx = Some(max_idx.map_or(eb_max, |m| m.max(eb_max)));
        }
    }

    let (Some(lo_idx), Some(hi_idx)) = (min_idx, max_idx) else {
        return Ok(if spec.keyed {
            HistogramResult::Keyed {
                buckets: IndexMap::new(),
            }
        } else {
            HistogramResult::Unkeyed {
                buckets: Vec::new(),
            }
        });
    };

    if lo_idx > hi_idx {
        return Ok(if spec.keyed {
            HistogramResult::Keyed {
                buckets: IndexMap::new(),
            }
        } else {
            HistogramResult::Unkeyed {
                buckets: Vec::new(),
            }
        });
    }

    let span_i128 = i128::from(hi_idx) - i128::from(lo_idx) + 1;
    check_empty_bucket_span(spec.min_doc_count, span_i128, &ctx)?;
    let use_dense = span_i128 > 0 && span_i128 <= DEFAULT_DENSE_BUCKET_LIMIT as i128;

    let mut raw_buckets: Vec<(i64, u64)> = Vec::new();
    let mut bucket_docs: HashMap<i64, Vec<Vec<u32>>> = HashMap::new();
    let mut dedup = DocBucketDedup::default();

    if use_dense {
        let span = span_i128 as usize;
        let bytes = (span as u64).saturating_mul(core::mem::size_of::<u64>() as u64);
        tracker.reserve(bytes)?;
        let mut counts = vec![0_u64; span];

        for (seg_idx, segment) in segments.iter().enumerate() {
            dedup.start_segment(segment.as_ref(), &spec.field, sec);
            crate::range_values::for_each_histogram_value(
                seg_idx,
                segment.as_ref(),
                &spec.field,
                sec,
                spec.missing,
                fill_mask,
                interval,
                offset,
                spec.hard_bounds.as_ref().map(|hb| (hb.min, hb.max)),
                |doc_id, v| {
                    if !v.is_finite() {
                        return;
                    }
                    let b = numeric_bucket_index(v, interval, offset);
                    if outside_hard_bounds(spec, b, interval, offset) {
                        return;
                    }
                    if b >= lo_idx && b <= hi_idx {
                        if !dedup.first_time(doc_id, b) {
                            return;
                        }
                        counts[(b - lo_idx) as usize] += 1;
                        if has_sub_aggs {
                            let entry = bucket_docs
                                .entry(b)
                                .or_insert_with(|| vec![Vec::new(); segments.len()]);
                            entry[seg_idx].push(doc_id);
                        }
                    }
                },
            )?;
        }

        raw_buckets.reserve(span);
        for (i, &cnt) in counts.iter().enumerate() {
            if cnt >= spec.min_doc_count {
                raw_buckets.push((lo_idx + i as i64, cnt));
            }
        }
    } else {
        let mut map: HashMap<i64, u64> = HashMap::new();
        let mut reserved = 0_usize;
        let entry_bytes = (core::mem::size_of::<i64>() + core::mem::size_of::<u64>() + 8) as u64;

        for (seg_idx, segment) in segments.iter().enumerate() {
            dedup.start_segment(segment.as_ref(), &spec.field, sec);
            crate::range_values::for_each_histogram_value(
                seg_idx,
                segment.as_ref(),
                &spec.field,
                sec,
                spec.missing,
                fill_mask,
                interval,
                offset,
                spec.hard_bounds.as_ref().map(|hb| (hb.min, hb.max)),
                |doc_id, v| {
                    if !v.is_finite() {
                        return;
                    }
                    let b = numeric_bucket_index(v, interval, offset);
                    if outside_hard_bounds(spec, b, interval, offset) {
                        return;
                    }
                    if !dedup.first_time(doc_id, b) {
                        return;
                    }
                    *map.entry(b).or_insert(0) += 1;
                    if has_sub_aggs {
                        let entry = bucket_docs
                            .entry(b)
                            .or_insert_with(|| vec![Vec::new(); segments.len()]);
                        entry[seg_idx].push(doc_id);
                    }
                },
            )?;
            if map.len() > reserved {
                let delta = (map.len() - reserved) as u64;
                tracker.reserve(delta.saturating_mul(entry_bytes))?;
                reserved = map.len();
            }
        }

        for (b, cnt) in map {
            if cnt >= spec.min_doc_count {
                raw_buckets.push((b, cnt));
            }
        }
        raw_buckets.sort_by_key(|&(b, _)| b);
    }

    let mut out_buckets = Vec::with_capacity(raw_buckets.len());
    for (b, doc_count) in raw_buckets {
        let key = numeric_bucket_key(b, interval, offset);
        let sub_res = if has_sub_aggs {
            if let Some(seg_docs) = bucket_docs.get(&b) {
                run_sub_aggs_for_bucket(sub_aggs, segments, seg_docs, sec, ctx)?
            } else {
                let empty = vec![Vec::new(); segments.len()];
                run_sub_aggs_for_bucket(sub_aggs, segments, &empty, sec, ctx)?
            }
        } else {
            BTreeMap::new()
        };
        out_buckets.push(HistogramBucket {
            key,
            key_as_string: if bool_keys {
                Some((key != 0.0).to_string())
            } else {
                date_keys.then(|| format_epoch_millis(key as i64, &TimeZone::UTC))
            },
            doc_count,
            sub_aggs: sub_res,
        });
    }
    order.sort(&mut out_buckets);
    Ok(histogram_result(out_buckets, spec.keyed))
}

/// The buckets of a `histogram` in their order, as a list or by key.
pub(crate) fn histogram_result(out_buckets: Vec<HistogramBucket>, keyed: bool) -> HistogramResult {
    if keyed {
        let mut keyed_map = IndexMap::new();
        for bucket in out_buckets {
            let map_key = bucket
                .key_as_string
                .clone()
                .unwrap_or_else(|| format_percentile_key(bucket.key));
            keyed_map.insert(map_key, bucket);
        }
        HistogramResult::Keyed { buckets: keyed_map }
    } else {
        HistogramResult::Unkeyed {
            buckets: out_buckets,
        }
    }
}

// ================================================================================================
// 2. `date_histogram` Execution (Fixed + Calendar + DST/TZ)
// ================================================================================================

/// Executes a `date_histogram` aggregation across `segments` with dense-array fast path,
/// reciprocal-multiply fixed-interval bucketing, and exact IANA timezone/DST calendar stepping.
#[allow(clippy::too_many_arguments)]
pub fn execute_date_histogram_agg(
    spec: &DateHistogramSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    now_ms: i64,
) -> QuorixResult<DateHistogramResult> {
    execute_date_histogram_agg_matched(
        spec, sub_aggs, segments, sec, ctx, tracker, fill_mask, now_ms, None,
    )
}

/// Prepared state for fusing a UTC fixed-interval `date_histogram` over a single-valued
/// `i64`/`DateMillis` column into a shared sibling pass.
pub(crate) struct FusedFixedUtcHistoPlan<'a> {
    pub(crate) name: String,
    pub(crate) spec: &'a DateHistogramSpec,
    pub(crate) interval_ms: i64,
    pub(crate) offset_ms: i64,
    pub(crate) tz: TimeZone,
    pub(crate) date_format: Option<String>,
    pub(crate) hard_bounds_ms: Option<(i64, i64)>,
    pub(crate) ext_bounds_ms: Option<(i64, i64)>,
    pub(crate) order: BucketOrder,
}

impl<'a> FusedFixedUtcHistoPlan<'a> {
    pub(crate) fn try_new(
        name: &str,
        spec: &'a DateHistogramSpec,
        sub_aggs: &AggTree,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
        now_ms: i64,
    ) -> QuorixResult<Option<Self>> {
        if !sub_aggs.is_empty() || spec.missing.is_some() {
            return Ok(None);
        }
        let Some(fixed) = spec.fixed_interval else {
            return Ok(None);
        };
        let tz = resolve_time_zone(spec.time_zone.as_deref())?;
        if tz != TimeZone::UTC {
            return Ok(None);
        }
        let is_range = segments
            .iter()
            .any(|s| crate::range_values::range_kind(s.as_ref(), &spec.field, sec).is_some());
        if is_range {
            return Ok(None);
        }
        let all_fast_dv = segments.iter().all(|segment| {
            segment
                .field_id_by_name(&spec.field, sec)
                .and_then(|fid| segment.agg_doc_values(fid, sec))
                .is_none_or(|dv| {
                    !dv.is_multi_valued()
                        && matches!(
                            dv.column_kind(),
                            ColumnKind::DateMillis | ColumnKind::NumericI64
                        )
                })
        });
        if !all_fast_dv {
            return Ok(None);
        }
        let order = BucketOrder::new(&spec.order, sub_aggs)?;
        let offset_ms = parse_offset_ms(spec.offset.as_deref())?;
        let date_format = effective_date_format(spec.format.as_deref(), &spec.field, segments, sec);
        let fmt = date_format.as_deref();
        let hard_bounds_ms = spec
            .hard_bounds
            .as_ref()
            .map(|hb| {
                Ok::<_, QuorixError>((
                    parse_date_bound_ms_with_format(&hb.min, &tz, now_ms, fmt)?,
                    if matches!(hb.max, DateBound::Unbounded) {
                        i64::MAX
                    } else {
                        parse_date_bound_ms_with_format(&hb.max, &tz, now_ms, fmt)?
                    },
                ))
            })
            .transpose()?;
        let ext_bounds_ms = spec
            .extended_bounds
            .as_ref()
            .map(|eb| {
                Ok::<_, QuorixError>((
                    parse_date_bound_ms_with_format(&eb.min, &tz, now_ms, fmt)?,
                    if matches!(eb.max, DateBound::Unbounded) {
                        i64::MAX
                    } else {
                        parse_date_bound_ms_with_format(&eb.max, &tz, now_ms, fmt)?
                    },
                ))
            })
            .transpose()?;
        let hard_bounds_ms = match hard_bounds_ms {
            Some((lo, hi)) => {
                let step = Step::Fixed(fixed.millis);
                if let Some((emin, emax)) = ext_bounds_ms {
                    let outside = (emax != i64::MAX
                        && hi != i64::MAX
                        && step.floor(emax, &tz)? > step.floor(hi, &tz)?)
                        || (emin != i64::MIN
                            && lo != i64::MIN
                            && step.floor(emin, &tz)? < step.floor(lo, &tz)?);
                    if outside {
                        return Ok(None);
                    }
                }
                let first_key_from = |x: i64| -> QuorixResult<i64> {
                    let key = step
                        .floor(x.wrapping_sub(offset_ms), &tz)?
                        .saturating_add(offset_ms);
                    if key >= x {
                        Ok(key)
                    } else {
                        Ok(step
                            .next(key.wrapping_sub(offset_ms), &tz)?
                            .saturating_add(offset_ms))
                    }
                };
                let lo = if lo == i64::MIN {
                    lo
                } else {
                    first_key_from(step.floor(lo, &tz)?)?
                };
                let hi = if hi == i64::MAX {
                    hi
                } else {
                    first_key_from(step.floor(hi, &tz)?)?.saturating_sub(1)
                };
                Some((lo, hi))
            }
            None => None,
        };
        check_field_fls(segments, &spec.field, sec)?;
        Ok(Some(Self {
            name: name.to_owned(),
            spec,
            interval_ms: fixed.millis,
            offset_ms,
            tz,
            date_format,
            hard_bounds_ms,
            ext_bounds_ms,
            order,
        }))
    }

    pub(crate) fn finalize(
        &self,
        merged: HashMap<i64, u64>,
        min_b: Option<i64>,
        max_b: Option<i64>,
        ctx: AggContext<'_>,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<DateHistogramResult> {
        finalize_fixed_utc_buckets(
            self.spec,
            &self.order,
            &self.tz,
            self.date_format.as_deref(),
            self.interval_ms,
            self.offset_ms,
            self.ext_bounds_ms,
            merged,
            min_b,
            max_b,
            ctx,
            tracker,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_fixed_utc_buckets(
    spec: &DateHistogramSpec,
    order: &BucketOrder,
    tz: &TimeZone,
    fmt: Option<&str>,
    interval_ms: i64,
    offset_ms: i64,
    ext_bounds_ms: Option<(i64, i64)>,
    merged: HashMap<i64, u64>,
    mut min_b: Option<i64>,
    mut max_b: Option<i64>,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<DateHistogramResult> {
    if let Some((emin, emax)) = ext_bounds_ms {
        if emin != i64::MIN {
            let eb_min = emin.div_euclid(interval_ms);
            min_b = Some(min_b.map_or(eb_min, |m| m.min(eb_min)));
        }
        if emax != i64::MAX {
            let eb_max = emax.div_euclid(interval_ms);
            max_b = Some(max_b.map_or(eb_max, |m| m.max(eb_max)));
        }
    }
    let (Some(lo_b), Some(hi_b)) = (min_b, max_b) else {
        return Ok(empty_date_histogram_result(spec.keyed));
    };
    if lo_b > hi_b {
        return Ok(empty_date_histogram_result(spec.keyed));
    }
    let span_i128 = i128::from(hi_b) - i128::from(lo_b) + 1;
    check_empty_bucket_span(spec.min_doc_count, span_i128, &ctx)?;
    let mut raw_buckets: Vec<(i64, u64)> = Vec::new();
    let use_dense = span_i128 > 0 && span_i128 <= DEFAULT_DENSE_BUCKET_LIMIT as i128;
    if use_dense {
        let span = span_i128 as usize;
        let entry_bytes = (core::mem::size_of::<i64>() + core::mem::size_of::<u64>()) as u64;
        tracker.reserve((span as u64).saturating_mul(entry_bytes))?;
        raw_buckets.reserve(span);
        for i in 0..span {
            let b = lo_b.saturating_add(i as i64);
            let cnt = merged.get(&b).copied().unwrap_or(0);
            if cnt >= spec.min_doc_count {
                let key_ms = b.saturating_mul(interval_ms).saturating_add(offset_ms);
                raw_buckets.push((key_ms, cnt));
            }
        }
    } else {
        let entry_bytes = (core::mem::size_of::<i64>() + core::mem::size_of::<u64>() + 8) as u64;
        tracker.reserve((merged.len() as u64).saturating_mul(entry_bytes))?;
        for (b, cnt) in merged {
            if cnt >= spec.min_doc_count {
                let key_ms = b.saturating_mul(interval_ms).saturating_add(offset_ms);
                raw_buckets.push((key_ms, cnt));
            }
        }
        raw_buckets.sort_by_key(|&(k, _)| k);
    }
    let mut out_buckets = Vec::with_capacity(raw_buckets.len());
    for (key_ms, doc_count) in raw_buckets {
        let key_as_string = format_epoch_millis_with_format(key_ms, tz, first_date_format(fmt));
        out_buckets.push(DateHistogramBucket {
            key_as_string,
            key: key_ms,
            doc_count,
            sub_aggs: BTreeMap::new(),
        });
    }
    order.sort(&mut out_buckets);
    Ok(date_histogram_result(out_buckets, spec.keyed))
}

/// Per-worker accumulator for [`FusedFixedUtcHistoPlan`].
#[derive(Default)]
pub(crate) struct FusedFixedUtcHistoAcc {
    runs: FixedBucketRuns,
}

impl FusedFixedUtcHistoAcc {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn try_segment_all_sorted(
        &mut self,
        dv: &quorix_index::ScopedDocValues<'_>,
        plan: &FusedFixedUtcHistoPlan<'_>,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<bool> {
        let mut pending_err: Option<QuorixError> = None;
        let mut crossing = Vec::new();
        let used_sorted = dv.for_each_sorted_fixed_bucket_runs_i64(
            plan.interval_ms,
            plan.offset_ms,
            plan.hard_bounds_ms,
            |b, n| {
                if pending_err.is_none()
                    && let Err(err) = self.runs.add(b, n, tracker)
                {
                    pending_err = Some(err);
                }
            },
            |base_doc| crossing.push(base_doc),
        )?;
        if let Some(err) = pending_err {
            return Err(err);
        }
        if !used_sorted {
            return Ok(false);
        }
        let all_ones = [u64::MAX; MICRO_BATCH_WORDS];
        let mut presence = [0_u64; MICRO_BATCH_WORDS];
        let mut raw = [0_i64; MICRO_BATCH_DOCS];
        for base_doc in crossing {
            self.accumulate_window_shared(
                dv,
                base_doc,
                &all_ones,
                plan,
                None,
                &mut presence,
                &mut raw,
                tracker,
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accumulate_window_shared(
        &mut self,
        dv: &quorix_index::ScopedDocValues<'_>,
        base_doc: u32,
        caller_words: &[u64; MICRO_BATCH_WORDS],
        plan: &FusedFixedUtcHistoPlan<'_>,
        shared_decoded: Option<&mut ([u64; MICRO_BATCH_WORDS], [i64; MICRO_BATCH_DOCS], bool)>,
        scratch_presence: &mut [u64; MICRO_BATCH_WORDS],
        scratch_raw: &mut [i64; MICRO_BATCH_DOCS],
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        let already_decoded = matches!(shared_decoded, Some((_, _, true)));
        if !already_decoded
            && let Some(((b0, n0), (b1, n1))) = dv.count_one_or_two_buckets_window_i64(
                base_doc,
                caller_words,
                plan.interval_ms,
                plan.offset_ms,
                plan.hard_bounds_ms,
            )?
        {
            if n0 > 0 {
                self.runs.add(b0, u64::from(n0), tracker)?;
            }
            if n1 > 0 {
                self.runs.add(b1, u64::from(n1), tracker)?;
            }
            return Ok(());
        }
        let (presence, raw): (&[u64; MICRO_BATCH_WORDS], &[i64; MICRO_BATCH_DOCS]) =
            match shared_decoded {
                Some((p, r, ready)) => {
                    if !*ready {
                        let _ = dv.extract_batch_1024_i64(base_doc, caller_words, p, r)?;
                        *ready = true;
                    }
                    (&*p, &*r)
                }
                None => {
                    let _ = dv.extract_batch_1024_i64(
                        base_doc,
                        caller_words,
                        scratch_presence,
                        scratch_raw,
                    )?;
                    (&*scratch_presence, &*scratch_raw)
                }
            };
        let (hmin, hmax) = plan.hard_bounds_ms.unwrap_or((i64::MIN, i64::MAX));
        for (wi, &bits) in presence.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let base = wi << 6;
            if bits == u64::MAX && plan.hard_bounds_ms.is_none() {
                for &ts in &raw[base..base + 64] {
                    self.runs.add(
                        ts.wrapping_sub(plan.offset_ms).div_euclid(plan.interval_ms),
                        1,
                        tracker,
                    )?;
                }
            } else {
                let mut w = bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let ts = raw[base + bit];
                    if ts < hmin || ts > hmax {
                        continue;
                    }
                    self.runs.add(
                        ts.wrapping_sub(plan.offset_ms).div_euclid(plan.interval_ms),
                        1,
                        tracker,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(
        self,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<FixedBucketScan> {
        self.runs.finish(tracker)
    }
}

/// [`execute_date_histogram_agg`] that reads matches straight from `matches` (when given) in its
/// parallel paths instead of materialising per-window masks from `fill_mask`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_date_histogram_agg_matched(
    spec: &DateHistogramSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    now_ms: i64,
    matches: Option<&MatchSource>,
) -> QuorixResult<DateHistogramResult> {
    let order = BucketOrder::new(&spec.order, sub_aggs)?;
    let tz = resolve_time_zone(spec.time_zone.as_deref())?;
    let offset_ms = parse_offset_ms(spec.offset.as_deref())?;
    let date_format = effective_date_format(spec.format.as_deref(), &spec.field, segments, sec);
    let fmt = date_format.as_deref();
    let missing_ms = spec
        .missing
        .as_ref()
        .map(|b| parse_date_bound_ms_with_format(b, &tz, now_ms, fmt))
        .transpose()?;
    let hard_bounds_ms = spec
        .hard_bounds
        .as_ref()
        .map(|hb| {
            Ok::<_, QuorixError>((
                parse_date_bound_ms_with_format(&hb.min, &tz, now_ms, fmt)?,
                if matches!(hb.max, DateBound::Unbounded) {
                    i64::MAX
                } else {
                    parse_date_bound_ms_with_format(&hb.max, &tz, now_ms, fmt)?
                },
            ))
        })
        .transpose()?;
    let ext_bounds_ms = spec
        .extended_bounds
        .as_ref()
        .map(|eb| {
            Ok::<_, QuorixError>((
                parse_date_bound_ms_with_format(&eb.min, &tz, now_ms, fmt)?,
                if matches!(eb.max, DateBound::Unbounded) {
                    i64::MAX
                } else {
                    parse_date_bound_ms_with_format(&eb.max, &tz, now_ms, fmt)?
                },
            ))
        })
        .transpose()?;

    // `hard_bounds` hold on the key of a bucket and the maximum is exclusive: as bounds of the
    // values this is the first bucket start at or after each rounded bound.
    let hard_bounds_ms = match (
        hard_bounds_ms,
        spec.fixed_interval
            .map(|f| Step::Fixed(f.millis))
            .or(spec.calendar_interval.map(Step::Calendar)),
    ) {
        (Some((lo, hi)), Some(step)) => {
            if let Some((emin, emax)) = ext_bounds_ms {
                let round = |x: i64| step.floor(x, &tz);
                let outside = (emax != i64::MAX && hi != i64::MAX && round(emax)? > round(hi)?)
                    || (emin != i64::MIN && lo != i64::MIN && round(emin)? < round(lo)?);
                if outside {
                    let text = |bound: &DateBound| match bound {
                        DateBound::Expression(e) => e.clone(),
                        DateBound::EpochMillis(ms) => ms.to_string(),
                        DateBound::Unbounded => "null".to_owned(),
                    };
                    let both = |b: &Option<crate::ast::Bounds<DateBound>>| {
                        b.as_ref().map_or_else(String::new, |b| {
                            format!("{}--{}", text(&b.min), text(&b.max))
                        })
                    };
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Extended bounds have to be inside hard bounds, hard bounds: [{}], extended bounds: [{}]",
                            both(&spec.hard_bounds),
                            both(&spec.extended_bounds)
                        ),
                    });
                }
            }
            let first_key_from = |x: i64| -> QuorixResult<i64> {
                let key = step
                    .floor(x.wrapping_sub(offset_ms), &tz)?
                    .saturating_add(offset_ms);
                if key >= x {
                    Ok(key)
                } else {
                    Ok(step
                        .next(key.wrapping_sub(offset_ms), &tz)?
                        .saturating_add(offset_ms))
                }
            };
            // The bounds are rounded without the offset first.
            let lo = if lo == i64::MIN {
                lo
            } else {
                first_key_from(step.floor(lo, &tz)?)?
            };
            let hi = if hi == i64::MAX {
                hi
            } else {
                first_key_from(step.floor(hi, &tz)?)?.saturating_sub(1)
            };
            Some((lo, hi))
        }
        (bounds, _) => bounds,
    };

    check_field_fls(segments, &spec.field, sec)?;

    let has_sub_aggs = !sub_aggs.is_empty();
    let mut raw_buckets: Vec<(i64, u64)> = Vec::new();
    let mut bucket_docs: HashMap<i64, Vec<Vec<u32>>> = HashMap::new();

    // A fixed interval in a zone other than UTC is cut on the local clock of the zone.
    let is_range = segments
        .iter()
        .any(|s| crate::range_values::range_kind(s.as_ref(), &spec.field, sec).is_some());
    let local_step = spec
        .fixed_interval
        .filter(|_| tz != TimeZone::UTC || is_range)
        .map(|fixed| Step::Fixed(fixed.millis));
    if let Some(fixed) = spec.fixed_interval.filter(|_| local_step.is_none()) {
        let interval_ms = fixed.millis;
        let mut min_b: Option<i64> = None;
        let mut max_b: Option<i64> = None;

        let all_fast_dv = !has_sub_aggs
            && missing_ms.is_none()
            && segments.iter().all(|segment| {
                segment
                    .field_id_by_name(&spec.field, sec)
                    .and_then(|fid| segment.agg_doc_values(fid, sec))
                    .is_none_or(|dv| {
                        !dv.is_multi_valued()
                            && matches!(
                                dv.column_kind(),
                                ColumnKind::DateMillis | ColumnKind::NumericI64
                            )
                    })
            });

        if all_fast_dv {
            let scan_fast_range = |segment: &Arc<dyn SegmentReader>,
                                   seg_matches: &SegmentMatches,
                                   range: std::ops::Range<usize>,
                                   local_tracker: &mut AggMemoryTracker<'_>|
             -> QuorixResult<FixedBucketScan> {
                if seg_matches.is_empty() {
                    return Ok(FixedBucketScan {
                        map: HashMap::new(),
                        min_bucket: None,
                        max_bucket: None,
                    });
                }
                let max_doc = segment.effective_live_docs(sec).max_doc();
                let Some(dv) = segment
                    .field_id_by_name(&spec.field, sec)
                    .and_then(|fid| segment.agg_doc_values(fid, sec))
                else {
                    return Ok(FixedBucketScan {
                        map: HashMap::new(),
                        min_bucket: None,
                        max_bucket: None,
                    });
                };
                let mut cursor = seg_matches.cursor();
                let mut window_mask = SelectionMask::new_empty();
                let mut runs = FixedBucketRuns::default();
                let mut presence = [0_u64; MICRO_BATCH_WORDS];
                let mut raw = [0_i64; MICRO_BATCH_DOCS];
                let (hmin, hmax) = hard_bounds_ms.unwrap_or((i64::MIN, i64::MAX));
                let total_windows = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
                let scan_window = |base_doc: u32,
                                   caller_words: &[u64; MICRO_BATCH_WORDS],
                                   runs: &mut FixedBucketRuns,
                                   presence: &mut [u64; MICRO_BATCH_WORDS],
                                   raw: &mut [i64; MICRO_BATCH_DOCS],
                                   tracker: &mut AggMemoryTracker<'_>|
                 -> QuorixResult<()> {
                    // A window whose stored value range lies in one or two adjacent buckets avoids
                    // reconstructing `i64` timestamps and per-document division.
                    if let Some(((b0, n0), (b1, n1))) = dv.count_one_or_two_buckets_window_i64(
                        base_doc,
                        caller_words,
                        interval_ms,
                        offset_ms,
                        hard_bounds_ms,
                    )? {
                        if n0 > 0 {
                            runs.add(b0, u64::from(n0), tracker)?;
                        }
                        if n1 > 0 {
                            runs.add(b1, u64::from(n1), tracker)?;
                        }
                        return Ok(());
                    }
                    let _ = dv.extract_batch_1024_i64(base_doc, caller_words, presence, raw)?;
                    for (wi, &bits) in presence.iter().enumerate() {
                        if bits == 0 {
                            continue;
                        }
                        let base = wi << 6;
                        if bits == u64::MAX && hard_bounds_ms.is_none() {
                            for &ts in &raw[base..base + 64] {
                                runs.add(
                                    ts.wrapping_sub(offset_ms).div_euclid(interval_ms),
                                    1,
                                    tracker,
                                )?;
                            }
                        } else {
                            let mut w = bits;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let ts = raw[base + bit];
                                if ts < hmin || ts > hmax {
                                    continue;
                                }
                                runs.add(
                                    ts.wrapping_sub(offset_ms).div_euclid(interval_ms),
                                    1,
                                    tracker,
                                )?;
                            }
                        }
                    }
                    Ok(())
                };
                if seg_matches.is_all()
                    && dv.is_all_live()
                    && range.start == 0
                    && range.end >= total_windows
                {
                    let all_ones = [u64::MAX; MICRO_BATCH_WORDS];
                    let mut pending_err: Option<QuorixError> = None;
                    let mut crossing_windows: Vec<u32> = Vec::new();
                    let used_sorted = dv.for_each_sorted_fixed_bucket_runs_i64(
                        interval_ms,
                        offset_ms,
                        hard_bounds_ms,
                        |b, n| {
                            if pending_err.is_none()
                                && let Err(err) = runs.add(b, n, local_tracker)
                            {
                                pending_err = Some(err);
                            }
                        },
                        |base_doc| crossing_windows.push(base_doc),
                    )?;
                    if let Some(err) = pending_err {
                        return Err(err);
                    }
                    if used_sorted {
                        for base_doc in crossing_windows {
                            scan_window(
                                base_doc,
                                &all_ones,
                                &mut runs,
                                &mut presence,
                                &mut raw,
                                local_tracker,
                            )?;
                        }
                        return runs.finish(local_tracker);
                    }
                }
                let all_ones = [u64::MAX; MICRO_BATCH_WORDS];
                for win_idx in range {
                    let base_doc = (win_idx as u32) * MICRO_BATCH_DOCS as u32;
                    if base_doc >= max_doc {
                        break;
                    }
                    let win_state = cursor.fill_or_all(base_doc, max_doc, &mut window_mask);
                    let caller_words = match win_state {
                        crate::match_source::WindowMatch::Empty => continue,
                        crate::match_source::WindowMatch::All => &all_ones,
                        crate::match_source::WindowMatch::Mask => window_mask.as_words(),
                    };
                    scan_window(
                        base_doc,
                        caller_words,
                        &mut runs,
                        &mut presence,
                        &mut raw,
                        local_tracker,
                    )?;
                }
                runs.finish(local_tracker)
            };

            let owned_source;
            let source: &MatchSource = match matches {
                Some(m) => m,
                None => {
                    owned_source = MatchSource::from_fill_mask(segments, sec, fill_mask);
                    &owned_source
                }
            };
            let mut merged: HashMap<i64, u64> = HashMap::new();
            let mut merge_part =
                |local_map: HashMap<i64, u64>, local_min: Option<i64>, local_max: Option<i64>| {
                    if let Some(m) = local_min {
                        min_b = Some(min_b.map_or(m, |cur| cur.min(m)));
                    }
                    if let Some(m) = local_max {
                        max_b = Some(max_b.map_or(m, |cur| cur.max(m)));
                    }
                    for (b, cnt) in local_map {
                        let slot = merged.entry(b).or_insert(0);
                        *slot = slot.saturating_add(cnt);
                    }
                };
            if should_parallelize(segments, sec) {
                let results = parallel_map_indices(segments.len(), |seg_idx| {
                    let segment = &segments[seg_idx];
                    let max_doc = segment.effective_live_docs(sec).max_doc();
                    let windows = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
                    let mut local_tracker = AggMemoryTracker::new(ctx.breaker());
                    scan_fast_range(
                        segment,
                        &matches_or_none(source, seg_idx),
                        0..windows,
                        &mut local_tracker,
                    )
                });
                for result in results {
                    let scan = result?;
                    merge_part(scan.map, scan.min_bucket, scan.max_bucket);
                }
            } else if should_parallelize_intra_segment(segments, sec) {
                let seg_matches = matches_or_none(source, 0);
                let segment = &segments[0];
                let max_doc = segment.effective_live_docs(sec).max_doc();
                let window_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
                let workers = intra_segment_worker_count(max_doc);
                let results = parallel_window_chunks(window_count, workers, |_chunk_idx, range| {
                    let mut local_tracker = AggMemoryTracker::new(ctx.breaker());
                    scan_fast_range(segment, &seg_matches, range, &mut local_tracker)
                });
                for result in results {
                    let scan = result?;
                    merge_part(scan.map, scan.min_bucket, scan.max_bucket);
                }
            } else {
                for (seg_idx, segment) in segments.iter().enumerate() {
                    let max_doc = segment.effective_live_docs(sec).max_doc();
                    let windows = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
                    let scan = scan_fast_range(
                        segment,
                        &matches_or_none(source, seg_idx),
                        0..windows,
                        tracker,
                    )?;
                    merge_part(scan.map, scan.min_bucket, scan.max_bucket);
                }
            }
            if let Some((emin, emax)) = ext_bounds_ms {
                if emin != i64::MIN {
                    let eb_min = emin.div_euclid(interval_ms);
                    min_b = Some(min_b.map_or(eb_min, |m| m.min(eb_min)));
                }
                if emax != i64::MAX {
                    let eb_max = emax.div_euclid(interval_ms);
                    max_b = Some(max_b.map_or(eb_max, |m| m.max(eb_max)));
                }
            }
            let (Some(lo_b), Some(hi_b)) = (min_b, max_b) else {
                return Ok(empty_date_histogram_result(spec.keyed));
            };
            if lo_b > hi_b {
                return Ok(empty_date_histogram_result(spec.keyed));
            }
            let span_i128 = i128::from(hi_b) - i128::from(lo_b) + 1;
            check_empty_bucket_span(spec.min_doc_count, span_i128, &ctx)?;
            let use_dense = span_i128 > 0 && span_i128 <= DEFAULT_DENSE_BUCKET_LIMIT as i128;
            if use_dense {
                let span = span_i128 as usize;
                let entry_bytes =
                    (core::mem::size_of::<i64>() + core::mem::size_of::<u64>()) as u64;
                tracker.reserve((span as u64).saturating_mul(entry_bytes))?;
                raw_buckets.reserve(span);
                for i in 0..span {
                    let b = lo_b.saturating_add(i as i64);
                    let cnt = merged.get(&b).copied().unwrap_or(0);
                    if cnt >= spec.min_doc_count {
                        let key_ms = b.saturating_mul(interval_ms).saturating_add(offset_ms);
                        raw_buckets.push((key_ms, cnt));
                    }
                }
            } else {
                let entry_bytes =
                    (core::mem::size_of::<i64>() + core::mem::size_of::<u64>() + 8) as u64;
                tracker.reserve((merged.len() as u64).saturating_mul(entry_bytes))?;
                for (b, cnt) in merged {
                    if cnt >= spec.min_doc_count {
                        let key_ms = b.saturating_mul(interval_ms).saturating_add(offset_ms);
                        raw_buckets.push((key_ms, cnt));
                    }
                }
                raw_buckets.sort_by_key(|&(k, _)| k);
            }
        } else {
            for (seg_idx, segment) in segments.iter().enumerate() {
                for_each_segment_i64(
                    seg_idx,
                    segment.as_ref(),
                    &spec.field,
                    sec,
                    missing_ms,
                    fill_mask,
                    |_doc_id, ts| {
                        if let Some((hmin, hmax)) = hard_bounds_ms
                            && (ts < hmin || ts > hmax)
                        {
                            return;
                        }
                        let b = (ts.wrapping_sub(offset_ms)).div_euclid(interval_ms);
                        min_b = Some(min_b.map_or(b, |m| m.min(b)));
                        max_b = Some(max_b.map_or(b, |m| m.max(b)));
                    },
                )?;
            }

            if let Some((emin, emax)) = ext_bounds_ms {
                if emin != i64::MIN {
                    let eb_min = emin.div_euclid(interval_ms);
                    min_b = Some(min_b.map_or(eb_min, |m| m.min(eb_min)));
                }
                if emax != i64::MAX {
                    let eb_max = emax.div_euclid(interval_ms);
                    max_b = Some(max_b.map_or(eb_max, |m| m.max(eb_max)));
                }
            }

            let (Some(lo_b), Some(hi_b)) = (min_b, max_b) else {
                return Ok(empty_date_histogram_result(spec.keyed));
            };
            if lo_b > hi_b {
                return Ok(empty_date_histogram_result(spec.keyed));
            }

            let span_i128 = i128::from(hi_b) - i128::from(lo_b) + 1;
            check_empty_bucket_span(spec.min_doc_count, span_i128, &ctx)?;
            let use_dense = span_i128 > 0 && span_i128 <= DEFAULT_DENSE_BUCKET_LIMIT as i128;

            if use_dense {
                let span = span_i128 as usize;
                let bytes = (span as u64).saturating_mul(core::mem::size_of::<u64>() as u64);
                tracker.reserve(bytes)?;
                let mut counts = vec![0_u64; span];
                let origin_ms = lo_b.saturating_mul(interval_ms).saturating_add(offset_ms);
                let d = interval_ms as u64;
                let fast_div = FastDivU64::new(d, (span as u64).saturating_mul(d));
                let span_u64 = (span as u64).saturating_mul(d);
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
                            if let Some((hmin, hmax)) = hard_bounds_ms
                                && (ts < hmin || ts > hmax)
                            {
                                return;
                            }
                            let delta = (ts.wrapping_sub(origin_ms)) as u64;
                            if delta < span_u64 {
                                let idx = fast_div.div(delta) as usize;
                                if !dedup.first_time(doc_id, idx as i64) {
                                    return;
                                }
                                counts[idx] += 1;
                                if has_sub_aggs {
                                    let key_ms =
                                        origin_ms.saturating_add((idx as i64) * interval_ms);
                                    let entry = bucket_docs
                                        .entry(key_ms)
                                        .or_insert_with(|| vec![Vec::new(); segments.len()]);
                                    entry[seg_idx].push(doc_id);
                                }
                            }
                        },
                    )?;
                }

                raw_buckets.reserve(span);
                for (i, &cnt) in counts.iter().enumerate() {
                    if cnt >= spec.min_doc_count {
                        let key_ms = origin_ms.saturating_add((i as i64) * interval_ms);
                        raw_buckets.push((key_ms, cnt));
                    }
                }
            } else {
                let mut map: HashMap<i64, u64> = HashMap::new();
                let mut reserved = 0_usize;
                let entry_bytes =
                    (core::mem::size_of::<i64>() + core::mem::size_of::<u64>() + 8) as u64;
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
                            if let Some((hmin, hmax)) = hard_bounds_ms
                                && (ts < hmin || ts > hmax)
                            {
                                return;
                            }
                            let b = (ts.wrapping_sub(offset_ms)).div_euclid(interval_ms);
                            let key_ms = b.saturating_mul(interval_ms).saturating_add(offset_ms);
                            if !dedup.first_time(doc_id, b) {
                                return;
                            }
                            *map.entry(key_ms).or_insert(0) += 1;
                            if has_sub_aggs {
                                let entry = bucket_docs
                                    .entry(key_ms)
                                    .or_insert_with(|| vec![Vec::new(); segments.len()]);
                                entry[seg_idx].push(doc_id);
                            }
                        },
                    )?;
                    if map.len() > reserved {
                        let delta = (map.len() - reserved) as u64;
                        tracker.reserve(delta.saturating_mul(entry_bytes))?;
                        reserved = map.len();
                    }
                }

                for (key_ms, cnt) in map {
                    if cnt >= spec.min_doc_count {
                        raw_buckets.push((key_ms, cnt));
                    }
                }
                raw_buckets.sort_by_key(|&(k, _)| k);
            }
        }
    } else if let Some(step) = local_step.or(spec.calendar_interval.map(Step::Calendar)) {
        if tz == TimeZone::UTC
            && !has_sub_aggs
            && !is_range
            && let Step::Calendar(cal) = step
            && matches!(
                cal,
                CalendarInterval::Month | CalendarInterval::Quarter | CalendarInterval::Year
            )
        {
            raw_buckets = execute_utc_calendar_dense_buckets(
                spec,
                cal,
                offset_ms,
                missing_ms,
                hard_bounds_ms,
                ext_bounds_ms,
                segments,
                sec,
                fill_mask,
                matches,
                tracker,
                ctx.max_buckets(),
            )?;
        } else {
            let mut map: HashMap<i64, u64> = HashMap::new();
            let mut reserved = 0_usize;
            let entry_bytes =
                (core::mem::size_of::<i64>() + core::mem::size_of::<u64>() + 8) as u64;
            let mut min_key: Option<i64> = None;
            let mut max_key: Option<i64> = None;
            let mut err_slot: Option<QuorixError> = None;

            // Range fields hold the bounds on the bucket key, which includes the last bucket.
            let range_slack = i64::from(is_range);
            let mut dedup = DocBucketDedup::default();
            for (seg_idx, segment) in segments.iter().enumerate() {
                dedup.start_segment(segment.as_ref(), &spec.field, sec);
                let mut on_ts = |doc_id: u32, ts: i64| {
                    if err_slot.is_some() {
                        return;
                    }
                    if let Some((hmin, hmax)) = hard_bounds_ms
                        && (ts < hmin || ts > hmax.saturating_add(range_slack))
                    {
                        return;
                    }
                    let shifted = ts.wrapping_sub(offset_ms);
                    match step.floor(shifted, &tz) {
                        Ok(floored) => {
                            let key_ms = floored.saturating_add(offset_ms);
                            if !is_range && !dedup.first_time(doc_id, key_ms) {
                                return;
                            }
                            *map.entry(key_ms).or_insert(0) += 1;
                            min_key = Some(min_key.map_or(key_ms, |m| m.min(key_ms)));
                            max_key = Some(max_key.map_or(key_ms, |m| m.max(key_ms)));
                            if has_sub_aggs {
                                let entry = bucket_docs
                                    .entry(key_ms)
                                    .or_insert_with(|| vec![Vec::new(); segments.len()]);
                                entry[seg_idx].push(doc_id);
                            }
                        }
                        Err(e) => err_slot = Some(e),
                    }
                };
                if let Some(kind) =
                    crate::range_values::range_kind(segment.as_ref(), &spec.field, sec)
                {
                    if kind != crate::range_values::RangeKind::Date {
                        return Err(QuorixError::IllegalArgument {
                            reason:
                                "Expected numeric range type but found non-numeric range [ip_range]"
                                    .to_owned(),
                        });
                    }
                    if missing_ms.is_some() {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Can't apply missing values on a class org.opensearch.search.aggregations.support.ValuesSource$Range".to_owned(),
                        });
                    }
                    // A document counts once in every bucket one of its ranges overlaps.
                    let limit = ctx.max_buckets();
                    let mut total_steps = 0_u64;
                    crate::range_values::for_each_range_doc(
                        seg_idx,
                        segment.as_ref(),
                        &spec.field,
                        kind,
                        sec,
                        fill_mask,
                        |doc_id, ranges| {
                            let mut last_key = i64::MIN;
                            for &(from, to) in ranges.iter() {
                                // Open ends and everything outside `hard_bounds` never count.
                                let (mut from, mut to) = (from, to);
                                if let Some((hmin, hmax)) = hard_bounds_ms {
                                    from = from.max(hmin as f64);
                                    to = to.min(hmax.saturating_add(1) as f64);
                                    if from > to {
                                        continue;
                                    }
                                }
                                if !from.is_finite() || !to.is_finite() {
                                    return Err(crate::traits::too_many_buckets_error(
                                        limit,
                                        limit.saturating_add(1),
                                    ));
                                }
                                let first = step
                                    .floor((from as i64).wrapping_sub(offset_ms), &tz)?
                                    .saturating_add(offset_ms);
                                let last = step
                                    .floor((to as i64).wrapping_sub(offset_ms), &tz)?
                                    .saturating_add(offset_ms);
                                let mut key = first;
                                let mut visited = 0_u64;
                                while key <= last {
                                    visited += 1;
                                    total_steps += 1;
                                    if visited > limit || total_steps > 50_000_000 {
                                        return Err(crate::traits::too_many_buckets_error(
                                            limit, visited,
                                        ));
                                    }
                                    if key > last_key {
                                        on_ts(doc_id, key);
                                        last_key = key;
                                    }
                                    let next = step
                                        .next(key.wrapping_sub(offset_ms), &tz)?
                                        .saturating_add(offset_ms);
                                    if next <= key {
                                        break;
                                    }
                                    key = next;
                                }
                            }
                            Ok(())
                        },
                    )?;
                } else {
                    for_each_segment_i64(
                        seg_idx,
                        segment.as_ref(),
                        &spec.field,
                        sec,
                        missing_ms,
                        fill_mask,
                        &mut on_ts,
                    )?;
                }
                if let Some(e) = err_slot {
                    return Err(e);
                }
                if map.len() > reserved {
                    let delta = (map.len() - reserved) as u64;
                    tracker.reserve(delta.saturating_mul(entry_bytes))?;
                    reserved = map.len();
                }
            }

            if let Some((emin, emax)) = ext_bounds_ms {
                if emin != i64::MIN {
                    let kmin = step.floor(emin, &tz)?.saturating_add(offset_ms);
                    min_key = Some(min_key.map_or(kmin, |m| m.min(kmin)));
                }
                if emax != i64::MAX {
                    let kmax = step.floor(emax, &tz)?.saturating_add(offset_ms);
                    max_key = Some(max_key.map_or(kmax, |m| m.max(kmax)));
                }
            }

            if let (Some(lo_k), Some(hi_k)) = (min_key, max_key) {
                if spec.min_doc_count == 0 && lo_k <= hi_k {
                    // Zero-fill every calendar bucket in [lo_k, hi_k] with DST-safe stepping.
                    let mut cur = lo_k;
                    let mut generated = 0_u64;
                    let limit = ctx.max_buckets();
                    while cur <= hi_k {
                        if generated >= limit {
                            return Err(crate::traits::too_many_buckets_error(
                                limit,
                                limit.saturating_add(1),
                            ));
                        }
                        let cnt = map.get(&cur).copied().unwrap_or(0);
                        raw_buckets.push((cur, cnt));
                        generated += 1;
                        let next = step
                            .next(cur.wrapping_sub(offset_ms), &tz)?
                            .saturating_add(offset_ms);
                        if next <= cur {
                            break;
                        }
                        cur = next;
                    }
                } else {
                    for (k, cnt) in map {
                        if cnt >= spec.min_doc_count {
                            raw_buckets.push((k, cnt));
                        }
                    }
                    raw_buckets.sort_by_key(|&(k, _)| k);
                }
            }
        }
    } else {
        return Err(QuorixError::IllegalArgument {
            reason: "Invalid interval specified, must be non-null and non-empty".to_owned(),
        });
    }

    let mut out_buckets = Vec::with_capacity(raw_buckets.len());
    for (key_ms, doc_count) in raw_buckets {
        let key_as_string = format_epoch_millis_with_format(key_ms, &tz, first_date_format(fmt));
        let sub_res = if has_sub_aggs {
            if let Some(seg_docs) = bucket_docs.get(&key_ms) {
                run_sub_aggs_for_bucket(sub_aggs, segments, seg_docs, sec, ctx)?
            } else {
                let empty = vec![Vec::new(); segments.len()];
                run_sub_aggs_for_bucket(sub_aggs, segments, &empty, sec, ctx)?
            }
        } else {
            BTreeMap::new()
        };
        out_buckets.push(DateHistogramBucket {
            key_as_string,
            key: key_ms,
            doc_count,
            sub_aggs: sub_res,
        });
    }
    order.sort(&mut out_buckets);
    Ok(date_histogram_result(out_buckets, spec.keyed))
}

/// The buckets of a `date_histogram` in their order, as a list or by key.
pub(crate) fn date_histogram_result(
    out_buckets: Vec<DateHistogramBucket>,
    keyed: bool,
) -> DateHistogramResult {
    if keyed {
        let mut keyed_map = IndexMap::new();
        for bucket in out_buckets {
            keyed_map.insert(bucket.key_as_string.clone(), bucket);
        }
        DateHistogramResult::Keyed { buckets: keyed_map }
    } else {
        DateHistogramResult::Unkeyed {
            buckets: out_buckets,
        }
    }
}

pub(crate) struct FixedBucketScan {
    pub(crate) map: HashMap<i64, u64>,
    pub(crate) min_bucket: Option<i64>,
    pub(crate) max_bucket: Option<i64>,
}

/// Per-bucket counts of fixed-interval bucket keys; consecutive documents of one bucket are
/// folded into a run so the map is touched once per run.
#[derive(Default)]
struct FixedBucketRuns {
    map: HashMap<i64, u64>,
    reserved_keys: usize,
    last_bucket: i64,
    last_count: u64,
    min_bucket: Option<i64>,
    max_bucket: Option<i64>,
}

impl FixedBucketRuns {
    const ENTRY_BYTES: u64 = (core::mem::size_of::<i64>() + core::mem::size_of::<u64>() + 8) as u64;

    #[inline]
    fn add(&mut self, bucket: i64, n: u64, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        if self.last_count > 0 && bucket == self.last_bucket {
            self.last_count = self.last_count.saturating_add(n);
            return Ok(());
        }
        self.flush(tracker)?;
        self.last_bucket = bucket;
        self.last_count = n;
        self.min_bucket = Some(self.min_bucket.map_or(bucket, |m| m.min(bucket)));
        self.max_bucket = Some(self.max_bucket.map_or(bucket, |m| m.max(bucket)));
        Ok(())
    }

    fn flush(&mut self, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        if self.last_count > 0 {
            let slot = self.map.entry(self.last_bucket).or_insert(0);
            *slot = slot.saturating_add(self.last_count);
            self.last_count = 0;
            if self.map.len() > self.reserved_keys {
                let growth = (self.map.len() - self.reserved_keys) as u64;
                tracker.reserve(growth.saturating_mul(Self::ENTRY_BYTES))?;
                self.reserved_keys = self.map.len();
            }
        }
        Ok(())
    }

    fn finish(mut self, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<FixedBucketScan> {
        self.flush(tracker)?;
        Ok(FixedBucketScan {
            map: self.map,
            min_bucket: self.min_bucket,
            max_bucket: self.max_bucket,
        })
    }
}

struct CalendarSegmentScan {
    counts: Vec<u64>,
    fallback: HashMap<i64, u64>,
    min_dense_idx: Option<usize>,
    max_dense_idx: Option<usize>,
    min_fallback: Option<i64>,
    max_fallback: Option<i64>,
}

/// Values outside the month table, counted per floored bucket start.
struct CalendarFallback {
    map: HashMap<i64, u64>,
    min_key: Option<i64>,
    max_key: Option<i64>,
}

impl CalendarFallback {
    #[cold]
    fn add(&mut self, shifted: i64, cal: CalendarInterval, offset_ms: i64) -> QuorixResult<()> {
        let floored = floor_calendar_ms(shifted, cal, &TimeZone::UTC)?;
        let key_ms = floored.saturating_add(offset_ms);
        *self.map.entry(key_ms).or_insert(0) += 1;
        self.min_key = Some(self.min_key.map_or(key_ms, |m| m.min(key_ms)));
        self.max_key = Some(self.max_key.map_or(key_ms, |m| m.max(key_ms)));
        Ok(())
    }
}

/// Per-segment UTC month/quarter/year counter shared by the sequential and parallel scans.
///
/// Counts live only per bucket index; the smallest and largest occupied buckets are read from
/// the counts once the scan ends instead of being tracked per document.
struct UtcCalendarCounter {
    cal: CalendarInterval,
    offset_ms: i64,
    hard_bounds_ms: Option<(i64, i64)>,
    counts: Vec<u64>,
    fallback: CalendarFallback,
}

impl UtcCalendarCounter {
    fn new(
        cal: CalendarInterval,
        offset_ms: i64,
        hard_bounds_ms: Option<(i64, i64)>,
        bucket_count: usize,
    ) -> Self {
        Self {
            cal,
            offset_ms,
            hard_bounds_ms,
            counts: vec![0_u64; bucket_count],
            fallback: CalendarFallback {
                map: HashMap::new(),
                min_key: None,
                max_key: None,
            },
        }
    }

    /// Bucket index of `ts` when it passes `hard_bounds` and lies inside the month table.
    #[inline]
    fn bucket_of(&self, ts: i64) -> Option<usize> {
        if let Some((hmin, hmax)) = self.hard_bounds_ms
            && (ts < hmin || ts > hmax)
        {
            return None;
        }
        utc_calendar_bucket_index(ts.wrapping_sub(self.offset_ms), self.cal)
    }

    /// Tells the buckets of one document apart, also outside the month table. `None` for a
    /// value that is not counted.
    fn dedup_key(&self, ts: i64) -> Option<i64> {
        if let Some((hmin, hmax)) = self.hard_bounds_ms
            && (ts < hmin || ts > hmax)
        {
            return None;
        }
        let shifted = ts.wrapping_sub(self.offset_ms);
        match utc_calendar_bucket_index(shifted, self.cal) {
            Some(idx) => i64::try_from(idx).ok(),
            // Starts of buckets outside the table are far larger than any index.
            None => floor_calendar_ms(shifted, self.cal, &TimeZone::UTC).ok(),
        }
    }

    /// Counts one value (any source), falling back to calendar arithmetic outside the table.
    #[inline]
    fn add_value(&mut self, ts: i64) -> QuorixResult<()> {
        if let Some((hmin, hmax)) = self.hard_bounds_ms
            && (ts < hmin || ts > hmax)
        {
            return Ok(());
        }
        let shifted = ts.wrapping_sub(self.offset_ms);
        if let Some(idx) = utc_calendar_bucket_index(shifted, self.cal) {
            self.counts[idx] += 1;
            Ok(())
        } else {
            self.fallback.add(shifted, self.cal, self.offset_ms)
        }
    }

    /// Counts every value whose bit is set in `presence`.
    fn add_window(
        &mut self,
        presence: &[u64; MICRO_BATCH_WORDS],
        raw: &[i64; MICRO_BATCH_DOCS],
    ) -> QuorixResult<()> {
        match self.cal {
            CalendarInterval::Month => self.add_window_div::<1>(presence, raw),
            CalendarInterval::Quarter => self.add_window_div::<3>(presence, raw),
            _ => self.add_window_div::<12>(presence, raw),
        }
    }

    /// `DIV` maps a month index to the bucket index (`1` month, `3` quarter, `12` year).
    fn add_window_div<const DIV: usize>(
        &mut self,
        presence: &[u64; MICRO_BATCH_WORDS],
        raw: &[i64; MICRO_BATCH_DOCS],
    ) -> QuorixResult<()> {
        let (hmin, hmax) = self.hard_bounds_ms.unwrap_or((i64::MIN, i64::MAX));
        let offset_ms = self.offset_ms;
        let cal = self.cal;
        let counts = &mut self.counts[..];
        let fallback = &mut self.fallback;
        let mut count_one = |ts: i64| -> QuorixResult<()> {
            if ts < hmin || ts > hmax {
                return Ok(());
            }
            let shifted = ts.wrapping_sub(offset_ms);
            if let Some(month) = utc_month_index_fast(shifted) {
                counts[month / DIV] += 1;
                Ok(())
            } else {
                fallback.add(shifted, cal, offset_ms)
            }
        };
        for (wi, &bits) in presence.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let base = wi << 6;
            if bits == u64::MAX {
                for &ts in &raw[base..base + 64] {
                    count_one(ts)?;
                }
            } else {
                let mut w = bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    count_one(raw[base + bit])?;
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> CalendarSegmentScan {
        CalendarSegmentScan {
            min_dense_idx: self.counts.iter().position(|&c| c > 0),
            max_dense_idx: self.counts.iter().rposition(|&c| c > 0),
            counts: self.counts,
            fallback: self.fallback.map,
            min_fallback: self.fallback.min_key,
            max_fallback: self.fallback.max_key,
        }
    }
}

/// Scans windows `win_range` of one segment into month/quarter/year counts.
///
/// `fill` writes the matches of the 1024-doc window at the given base doc into the mask; it is
/// called for windows inside `win_range` only (and, on the generic path, for any window the
/// caller's `fill` chooses to answer).
#[allow(clippy::too_many_arguments)]
fn scan_utc_calendar_dense_segment(
    field: &str,
    cal: CalendarInterval,
    offset_ms: i64,
    missing_ms: Option<i64>,
    hard_bounds_ms: Option<(i64, i64)>,
    seg_idx: usize,
    segment: &Arc<dyn SegmentReader>,
    sec: &SecurityContext,
    fill: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    win_range: std::ops::Range<usize>,
    bucket_count: usize,
) -> QuorixResult<CalendarSegmentScan> {
    let mut counter = UtcCalendarCounter::new(cal, offset_ms, hard_bounds_ms, bucket_count);
    let max_doc = segment.effective_live_docs(sec).max_doc();
    if max_doc == 0 || win_range.is_empty() {
        return Ok(counter.finish());
    }
    let fast_dv = if missing_ms.is_none() {
        segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec))
            .filter(|dv| {
                !dv.is_multi_valued()
                    && matches!(
                        dv.column_kind(),
                        ColumnKind::DateMillis | ColumnKind::NumericI64
                    )
            })
    } else {
        None
    };
    if let Some(dv) = fast_dv {
        let mut presence = [0_u64; MICRO_BATCH_WORDS];
        let mut raw = [0_i64; MICRO_BATCH_DOCS];
        let mut mask = SelectionMask::new_empty();
        for win_idx in win_range {
            let Some(base_doc) = u32::try_from(win_idx)
                .ok()
                .and_then(|w| w.checked_mul(MICRO_BATCH_DOCS as u32))
            else {
                break;
            };
            if base_doc >= max_doc {
                break;
            }
            mask.clear_all();
            fill(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if mask.is_empty() {
                continue;
            }
            // A window whose stored value range lies in one bucket is counted from the mask
            // alone.
            if let Some((bucket, n)) =
                dv.count_uniform_window_i64(base_doc, mask.as_words(), |ts| counter.bucket_of(ts))?
            {
                counter.counts[bucket] += u64::from(n);
                continue;
            }
            let _ =
                dv.extract_batch_1024_i64(base_doc, mask.as_words(), &mut presence, &mut raw)?;
            counter.add_window(&presence, &raw)?;
        }
    } else {
        let mut err_slot: Option<QuorixError> = None;
        let mut dedup = DocBucketDedup::default();
        dedup.start_segment(segment.as_ref(), field, sec);
        for_each_segment_i64(
            seg_idx,
            segment.as_ref(),
            field,
            sec,
            missing_ms,
            fill,
            |doc_id, ts| {
                if dedup.multi_valued
                    && let Some(b) = counter.dedup_key(ts)
                    && !dedup.first_time(doc_id, b)
                {
                    return;
                }
                if err_slot.is_none()
                    && let Err(e) = counter.add_value(ts)
                {
                    err_slot = Some(e);
                }
            },
        )?;
        if let Some(e) = err_slot {
            return Err(e);
        }
    }
    Ok(counter.finish())
}

/// Segment-merge accumulator for [`CalendarSegmentScan`] results.
struct CalendarMerge {
    counts: Vec<u64>,
    fallback: HashMap<i64, u64>,
    min_dense_idx: Option<usize>,
    max_dense_idx: Option<usize>,
    min_fallback: Option<i64>,
    max_fallback: Option<i64>,
}

impl CalendarMerge {
    fn new(bucket_count: usize) -> Self {
        Self {
            counts: vec![0_u64; bucket_count],
            fallback: HashMap::new(),
            min_dense_idx: None,
            max_dense_idx: None,
            min_fallback: None,
            max_fallback: None,
        }
    }

    fn absorb(&mut self, scan: CalendarSegmentScan) {
        if let (Some(lo), Some(hi)) = (scan.min_dense_idx, scan.max_dense_idx) {
            for (dst, &src) in self.counts[lo..=hi].iter_mut().zip(&scan.counts[lo..=hi]) {
                *dst = dst.saturating_add(src);
            }
            self.min_dense_idx = Some(self.min_dense_idx.map_or(lo, |m| m.min(lo)));
            self.max_dense_idx = Some(self.max_dense_idx.map_or(hi, |m| m.max(hi)));
        }
        for (key_ms, cnt) in scan.fallback {
            let slot = self.fallback.entry(key_ms).or_insert(0);
            *slot = slot.saturating_add(cnt);
        }
        if let Some(key_ms) = scan.min_fallback {
            self.min_fallback = Some(self.min_fallback.map_or(key_ms, |m| m.min(key_ms)));
        }
        if let Some(key_ms) = scan.max_fallback {
            self.max_fallback = Some(self.max_fallback.map_or(key_ms, |m| m.max(key_ms)));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_utc_calendar_dense_buckets(
    spec: &DateHistogramSpec,
    cal: CalendarInterval,
    offset_ms: i64,
    missing_ms: Option<i64>,
    hard_bounds_ms: Option<(i64, i64)>,
    ext_bounds_ms: Option<(i64, i64)>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    matches: Option<&MatchSource>,
    tracker: &mut AggMemoryTracker<'_>,
    max_buckets: u64,
) -> QuorixResult<Vec<(i64, u64)>> {
    let bucket_count = match cal {
        CalendarInterval::Month => UTC_CALENDAR_YEARS * 12,
        CalendarInterval::Quarter => UTC_CALENDAR_YEARS * 4,
        CalendarInterval::Year => UTC_CALENDAR_YEARS,
        _ => unreachable!("fast UTC calendar path only for month/quarter/year"),
    };
    tracker.reserve((bucket_count * core::mem::size_of::<u64>()) as u64)?;
    let mut merged = CalendarMerge::new(bucket_count);
    let mut reserved_map = 0_usize;
    let entry_bytes = (core::mem::size_of::<i64>() + core::mem::size_of::<u64>() + 8) as u64;
    let tz = &TimeZone::UTC;

    // Scans `win_range` of one segment, reading matches from `seg_matches`.
    let scan_matches = |seg_idx: usize,
                        segment: &Arc<dyn SegmentReader>,
                        seg_matches: &SegmentMatches,
                        win_range: std::ops::Range<usize>| {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        let mut cursor = seg_matches.cursor();
        let range = win_range.clone();
        let mut fill = |_seg: usize, base_doc: u32, mask: &mut SelectionMask| {
            if range.contains(&((base_doc as usize) / MICRO_BATCH_DOCS)) {
                cursor.fill(base_doc, max_doc, mask);
            }
        };
        scan_utc_calendar_dense_segment(
            &spec.field,
            cal,
            offset_ms,
            missing_ms,
            hard_bounds_ms,
            seg_idx,
            segment,
            sec,
            &mut fill,
            win_range,
            bucket_count,
        )
    };

    if should_parallelize(segments, sec) || should_parallelize_intra_segment(segments, sec) {
        let owned_source;
        let source: &MatchSource = match matches {
            Some(m) => m,
            None => {
                owned_source = MatchSource::from_fill_mask(segments, sec, fill_mask);
                &owned_source
            }
        };
        let results = if should_parallelize(segments, sec) {
            parallel_map_indices(segments.len(), |seg_idx| {
                let segment = &segments[seg_idx];
                let windows = (segment.effective_live_docs(sec).max_doc() as usize)
                    .div_ceil(MICRO_BATCH_DOCS);
                scan_matches(
                    seg_idx,
                    segment,
                    &matches_or_none(source, seg_idx),
                    0..windows,
                )
            })
        } else {
            let segment = &segments[0];
            let seg_matches = matches_or_none(source, 0);
            let max_doc = segment.effective_live_docs(sec).max_doc();
            let workers = intra_segment_worker_count(max_doc);
            parallel_window_chunks(
                (max_doc as usize).div_ceil(MICRO_BATCH_DOCS),
                workers,
                |_chunk_idx, range| scan_matches(0, segment, &seg_matches, range),
            )
        };
        for result in results {
            merged.absorb(result?);
        }
        if merged.fallback.len() > reserved_map {
            let delta = (merged.fallback.len() - reserved_map) as u64;
            tracker.reserve(delta.saturating_mul(entry_bytes))?;
        }
    } else {
        for (seg_idx, segment) in segments.iter().enumerate() {
            let windows =
                (segment.effective_live_docs(sec).max_doc() as usize).div_ceil(MICRO_BATCH_DOCS);
            merged.absorb(scan_utc_calendar_dense_segment(
                &spec.field,
                cal,
                offset_ms,
                missing_ms,
                hard_bounds_ms,
                seg_idx,
                segment,
                sec,
                &mut *fill_mask,
                0..windows,
                bucket_count,
            )?);
            if merged.fallback.len() > reserved_map {
                let delta = (merged.fallback.len() - reserved_map) as u64;
                tracker.reserve(delta.saturating_mul(entry_bytes))?;
                reserved_map = merged.fallback.len();
            }
        }
    }
    let CalendarMerge {
        counts,
        fallback,
        min_dense_idx,
        max_dense_idx,
        min_fallback,
        max_fallback,
    } = merged;

    let mut min_key = min_fallback;
    let mut max_key = max_fallback;
    if let Some(idx) = min_dense_idx {
        let key = utc_calendar_key_from_index(idx, cal, offset_ms)
            .ok_or_else(|| parse_err("[date_histogram] UTC calendar bucket index overflow"))?;
        min_key = Some(min_key.map_or(key, |m| m.min(key)));
    }
    if let Some(idx) = max_dense_idx {
        let key = utc_calendar_key_from_index(idx, cal, offset_ms)
            .ok_or_else(|| parse_err("[date_histogram] UTC calendar bucket index overflow"))?;
        max_key = Some(max_key.map_or(key, |m| m.max(key)));
    }
    if let Some((emin, emax)) = ext_bounds_ms {
        if emin != i64::MIN {
            let kmin = floor_calendar_ms(emin, cal, tz)?.saturating_add(offset_ms);
            min_key = Some(min_key.map_or(kmin, |m| m.min(kmin)));
        }
        if emax != i64::MAX {
            let kmax = floor_calendar_ms(emax, cal, tz)?.saturating_add(offset_ms);
            max_key = Some(max_key.map_or(kmax, |m| m.max(kmax)));
        }
    }

    let count_for_key = |key_ms: i64| -> u64 {
        let shifted = key_ms.wrapping_sub(offset_ms);
        if let Some(idx) = utc_calendar_bucket_index(shifted, cal) {
            counts[idx]
        } else {
            fallback.get(&key_ms).copied().unwrap_or(0)
        }
    };

    let mut raw_buckets = Vec::new();
    if let (Some(lo_k), Some(hi_k)) = (min_key, max_key) {
        if spec.min_doc_count == 0 && lo_k <= hi_k {
            let mut cur = lo_k;
            let mut generated = 0_u64;
            while cur <= hi_k {
                if generated >= max_buckets {
                    return Err(crate::traits::too_many_buckets_error(
                        max_buckets,
                        max_buckets.saturating_add(1),
                    ));
                }
                raw_buckets.push((cur, count_for_key(cur)));
                generated += 1;
                let next = next_calendar_ms(cur.wrapping_sub(offset_ms), cal, tz)?
                    .saturating_add(offset_ms);
                if next <= cur {
                    break;
                }
                cur = next;
            }
        } else {
            for (idx, &cnt) in counts.iter().enumerate() {
                if cnt > 0
                    && cnt >= spec.min_doc_count
                    && let Some(key_ms) = utc_calendar_key_from_index(idx, cal, offset_ms)
                {
                    raw_buckets.push((key_ms, cnt));
                }
            }
            for (&key_ms, &cnt) in &fallback {
                if cnt >= spec.min_doc_count {
                    raw_buckets.push((key_ms, cnt));
                }
            }
            raw_buckets.sort_by_key(|&(k, _)| k);
        }
    }
    Ok(raw_buckets)
}

pub(crate) fn empty_date_histogram_result(keyed: bool) -> DateHistogramResult {
    if keyed {
        DateHistogramResult::Keyed {
            buckets: IndexMap::new(),
        }
    } else {
        DateHistogramResult::Unkeyed {
            buckets: Vec::new(),
        }
    }
}

// ================================================================================================
// 3. `auto_date_histogram` Execution
// ================================================================================================

/// Rounding units of `auto_date_histogram`: suffix, rough length in ms, inner intervals, unit.
const AUTO_UNITS: [(&str, i64, &[i64], CalendarInterval); 6] = [
    ("s", 1_000, &[1, 5, 10, 30], CalendarInterval::Second),
    ("m", 60_000, &[1, 5, 10, 30], CalendarInterval::Minute),
    ("h", 3_600_000, &[1, 3, 12], CalendarInterval::Hour),
    ("d", 86_400_000, &[1, 7], CalendarInterval::Day),
    ("M", 2_592_000_000, &[1, 3], CalendarInterval::Month),
    (
        "y",
        31_536_000_000,
        &[1, 5, 10, 20, 50, 100],
        CalendarInterval::Year,
    ),
];

/// The unit whose buckets an `auto_date_histogram` over `lo..=hi` is made of.
pub(crate) fn auto_unit(
    spec: &AutoDateHistogramSpec,
    lo: i64,
    hi: i64,
    tz: &TimeZone,
) -> QuorixResult<usize> {
    let target = i64::try_from(spec.buckets.max(1)).unwrap_or(i64::MAX);
    let span = hi.saturating_sub(lo);
    let mut idx = match spec.minimum_interval {
        None | Some(CalendarInterval::Second) => 0,
        Some(CalendarInterval::Minute) => 1,
        Some(CalendarInterval::Hour) => 2,
        Some(CalendarInterval::Day | CalendarInterval::Week) => 3,
        Some(CalendarInterval::Month | CalendarInterval::Quarter) => 4,
        Some(CalendarInterval::Year) => 5,
    };
    // The coarsest inner interval of a unit must keep both the covered time and the number of
    // buckets within the target before that unit is used.
    let max_inner = |i: usize| *AUTO_UNITS[i].2.last().unwrap_or(&1);
    while idx < AUTO_UNITS.len() - 1 {
        let cap = target.saturating_mul(max_inner(idx));
        let rough_ok = span <= cap.saturating_mul(AUTO_UNITS[idx].1);
        let cal = AUTO_UNITS[idx].3;
        let mut steps = 0_i64;
        if rough_ok {
            let mut cur = floor_calendar_ms(lo, cal, tz)?;
            let last = floor_calendar_ms(hi, cal, tz)?;
            while cur < last && steps <= cap {
                steps += 1;
                cur = next_calendar_ms(cur, cal, tz)?;
            }
        }
        if rough_ok && steps <= cap {
            break;
        }
        idx += 1;
    }
    Ok(idx)
}

/// The first bucket keys of an `auto_date_histogram` over the times `lo..=hi`, and how many
/// buckets of the unit each one holds. Without `fold` it is always one.
pub(crate) fn auto_starts(
    spec: &AutoDateHistogramSpec,
    idx: usize,
    (lo, hi): (i64, i64),
    tz: &TimeZone,
    limit: u64,
    fold: bool,
) -> QuorixResult<(Vec<i64>, usize)> {
    let (_, _, inner, cal) = AUTO_UNITS[idx];
    let target = i64::try_from(spec.buckets.max(1)).unwrap_or(i64::MAX);

    let mut keys = Vec::new();
    let mut cur = floor_calendar_ms(lo, cal, tz)?;
    let last = floor_calendar_ms(hi, cal, tz)?;
    loop {
        if keys.len() as u64 >= limit {
            return Err(crate::traits::too_many_buckets_error(
                limit,
                limit.saturating_add(1),
            ));
        }
        keys.push(cur);
        if cur >= last {
            break;
        }
        let next = next_calendar_ms(cur, cal, tz)?;
        if next <= cur {
            break;
        }
        cur = next;
    }
    // Consecutive buckets are folded together, counted from the first one.
    let mut merge = 1_usize;
    if fold && keys.len() as i64 > target {
        for &candidate in inner {
            let groups = keys.len().div_ceil(candidate as usize);
            if groups as i64 <= target {
                merge = candidate as usize;
                break;
            }
        }
    }
    Ok((keys.into_iter().step_by(merge).collect(), merge))
}

/// The bucket of `unit` that `key` belongs to.
pub(crate) fn auto_floor(unit: usize, key: i64, tz: &TimeZone) -> QuorixResult<i64> {
    floor_calendar_ms(key, AUTO_UNITS[unit].3, tz)
}

pub(crate) fn auto_interval(unit: usize, merge: usize) -> String {
    format!("{merge}{}", AUTO_UNITS[unit].0)
}

/// Executes an `auto_date_histogram` aggregation, picking the finest interval that keeps the
/// bucket count within `spec.buckets` (respecting `spec.minimum_interval`).
#[allow(clippy::too_many_arguments)]
pub fn execute_auto_date_histogram_agg(
    spec: &AutoDateHistogramSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    now_ms: i64,
) -> QuorixResult<AutoDateHistogramResult> {
    auto_date_histogram_with_times(
        spec, sub_aggs, segments, sec, ctx, tracker, fill_mask, now_ms,
    )
    .map(|(result, _)| result)
}

/// The result of an `auto_date_histogram` with the first and the last time it has seen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_date_histogram_with_times(
    spec: &AutoDateHistogramSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    now_ms: i64,
) -> QuorixResult<(AutoDateHistogramResult, Option<(i64, i64)>)> {
    let tz = resolve_time_zone(spec.time_zone.as_deref())?;
    let missing_ms = spec
        .missing
        .as_ref()
        .map(|b| parse_date_bound_ms(b, &tz, now_ms))
        .transpose()?;
    check_field_fls(segments, &spec.field, sec)?;
    crate::range_values::reject_range_field(segments, &spec.field, sec, "auto_date_histogram")?;

    let mut min_ms: Option<i64> = None;
    let mut max_ms: Option<i64> = None;
    for (seg_idx, segment) in segments.iter().enumerate() {
        for_each_segment_i64(
            seg_idx,
            segment.as_ref(),
            &spec.field,
            sec,
            missing_ms,
            fill_mask,
            |_doc_id, ts| {
                min_ms = Some(min_ms.map_or(ts, |m| m.min(ts)));
                max_ms = Some(max_ms.map_or(ts, |m| m.max(ts)));
            },
        )?;
    }

    let Some((lo, hi)) = min_ms.zip(max_ms) else {
        let label = match spec.minimum_interval {
            Some(CalendarInterval::Quarter) => "3M",
            Some(cal) => cal.as_short_string(),
            None => "1s",
        };
        let result = AutoDateHistogramResult {
            buckets: Vec::new(),
            interval: label.to_owned(),
        };
        return Ok((result, None));
    };

    let unit = auto_unit(spec, lo, hi, &tz)?;
    // Parts of a result are merged by the plain unit, before buckets are folded.
    let fold = ctx.partial().is_none();
    let (starts, merge) = auto_starts(spec, unit, (lo, hi), &tz, ctx.max_buckets(), fold)?;
    tracker.reserve((starts.len() as u64).saturating_mul(16))?;

    let has_sub_aggs = !sub_aggs.is_empty();
    let mut counts = vec![0_u64; starts.len()];
    let mut bucket_docs: Vec<Vec<Vec<u32>>> = if has_sub_aggs {
        (0..starts.len())
            .map(|_| vec![Vec::new(); segments.len()])
            .collect()
    } else {
        Vec::new()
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
                let g = starts.partition_point(|&s| s <= ts).saturating_sub(1);
                if !dedup.first_time(doc_id, g as i64) {
                    return;
                }
                counts[g] += 1;
                if has_sub_aggs {
                    bucket_docs[g][seg_idx].push(doc_id);
                }
            },
        )?;
    }

    let fmt_owned = effective_date_format(spec.format.as_deref(), &spec.field, segments, sec);
    let fmt = fmt_owned.as_deref();
    let mut buckets = Vec::with_capacity(starts.len());
    for (g, &key_ms) in starts.iter().enumerate() {
        if counts[g] == 0 && ctx.partial().is_some() {
            continue;
        }
        let sub_res = if has_sub_aggs {
            run_sub_aggs_for_bucket(sub_aggs, segments, &bucket_docs[g], sec, ctx)?
        } else {
            BTreeMap::new()
        };
        buckets.push(DateHistogramBucket {
            key_as_string: format_epoch_millis_with_format(key_ms, &tz, first_date_format(fmt)),
            key: key_ms,
            doc_count: counts[g],
            sub_aggs: sub_res,
        });
    }
    let result = AutoDateHistogramResult {
        buckets,
        interval: auto_interval(unit, merge),
    };
    Ok((result, Some((lo, hi))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_date_formats_render_like_opensearch() {
        let tz = TimeZone::UTC;
        let ms = 1_700_000_123_456;
        let render = |f: &str| format_epoch_millis_with_format(ms, &tz, Some(f));
        assert_eq!(render("strict_date_time"), "2023-11-14T22:15:23.456Z");
        assert_eq!(render("date_time"), "2023-11-14T22:15:23.456Z");
        assert_eq!(render("date_time_no_millis"), "2023-11-14T22:15:23Z");
        assert_eq!(
            render("strict_date_optional_time_nanos"),
            "2023-11-14T22:15:23.456Z"
        );
        assert_eq!(render("strict_year_month"), "2023-11");
        assert_eq!(render("week_date"), "2023-W46-2");
        // Unknown names fall back to the default ISO form, never to pattern letters.
        assert_eq!(render("no_such_format"), "2023-11-14T22:15:23.456Z");
        // Real Java patterns still work.
        assert_eq!(render("yyyy-MM-dd"), "2023-11-14");
    }

    #[test]
    fn utc_month_lut_matches_floor_at_every_boundary() {
        let first = UTC_MONTH_STARTS_MS[0];
        let last = UTC_MONTH_STARTS_MS[UTC_CALENDAR_MONTHS];
        for month in 0..UTC_CALENDAR_MONTHS {
            let start = UTC_MONTH_STARTS_MS[month];
            let next = UTC_MONTH_STARTS_MS[month + 1];
            assert_eq!(utc_month_index_fast(start), Some(month));
            assert_eq!(utc_month_index_fast(start + 1), Some(month));
            assert_eq!(utc_month_index_fast(next - 1), Some(month));
            assert_eq!(
                utc_month_index_fast(start + (next - start) / 2),
                Some(month)
            );
        }
        assert_eq!(utc_month_index_fast(first - 1), None);
        assert_eq!(utc_month_index_fast(last), None);
        assert_eq!(
            utc_month_index_fast(last - 1),
            Some(UTC_CALENDAR_MONTHS - 1)
        );
        assert_eq!(utc_month_index_fast(i64::MIN), None);
        assert_eq!(utc_month_index_fast(i64::MAX), None);
    }

    #[test]
    fn utc_month_lut_agrees_with_calendar_floor_on_a_dense_sweep() {
        let first = UTC_MONTH_STARTS_MS[0];
        let last = UTC_MONTH_STARTS_MS[UTC_CALENDAR_MONTHS];
        let mut ts = first;
        while ts < last {
            let idx = utc_month_index_fast(ts).expect("inside the table");
            let floored = utc_calendar_floor_opt(ts, CalendarInterval::Month).expect("floor");
            assert_eq!(UTC_MONTH_STARTS_MS[idx], floored, "ts={ts}");
            ts += 7 * UTC_MS_PER_DAY + 3_600_001;
        }
    }

    #[test]
    fn utc_calendar_bucket_index_maps_months_to_quarters_and_years() {
        let ts = utc_days_from_civil(2021, 11, 30) * UTC_MS_PER_DAY + 86_399_999;
        let month = usize::try_from((2021 - UTC_CALENDAR_BASE_YEAR) * 12 + 10).unwrap();
        assert_eq!(
            utc_calendar_bucket_index(ts, CalendarInterval::Month),
            Some(month)
        );
        assert_eq!(
            utc_calendar_bucket_index(ts, CalendarInterval::Quarter),
            Some(month / 3)
        );
        assert_eq!(
            utc_calendar_bucket_index(ts, CalendarInterval::Year),
            Some(month / 12)
        );
        assert_eq!(utc_calendar_bucket_index(ts, CalendarInterval::Day), None);
    }

    #[test]
    fn fixed_bucket_runs_fold_consecutive_buckets_and_track_range() {
        let mut runs = FixedBucketRuns::default();
        let mut tracker = AggMemoryTracker::new(None);
        runs.add(5, 1, &mut tracker).expect("add");
        runs.add(5, 1, &mut tracker).expect("add");
        runs.add(5, 1022, &mut tracker).expect("add");
        runs.add(-3, 1, &mut tracker).expect("add");
        runs.add(5, 2, &mut tracker).expect("add");
        runs.add(9, 7, &mut tracker).expect("add");
        let scan = runs.finish(&mut tracker).expect("finish");
        assert_eq!(scan.min_bucket, Some(-3));
        assert_eq!(scan.max_bucket, Some(9));
        assert_eq!(scan.map.get(&5), Some(&1026));
        assert_eq!(scan.map.get(&-3), Some(&1));
        assert_eq!(scan.map.get(&9), Some(&7));
        assert_eq!(scan.map.len(), 3);

        let empty = FixedBucketRuns::default()
            .finish(&mut tracker)
            .expect("empty finish");
        assert!(empty.map.is_empty());
        assert_eq!((empty.min_bucket, empty.max_bucket), (None, None));
    }

    #[test]
    fn fast_div_exact_for_common_intervals() {
        for d in [
            1_u64, 2, 10, 60, 1_000, 60_000, 300_000, 3_600_000, 86_400_000,
        ] {
            let max_n = d.saturating_mul(65_536);
            let fd = FastDivU64::new(d, max_n);
            for mult in [0_u64, 1, 2, 17, 1000, 65_535] {
                let n = mult * d;
                assert_eq!(fd.div(n), n / d);
                if d > 1 {
                    assert_eq!(fd.div(n + d - 1), n.div_ceil(d));
                }
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn dst_spring_forward_and_fall_back_new_york() {
        let ny = resolve_time_zone(Some("America/New_York")).unwrap();
        // Spring forward: 2025-03-09T06:59:59Z is 01:59:59-05:00 (EST).
        // Next second 07:00:00Z is 03:00:00-04:00 (EDT) — 02:00 does not exist!
        let before_spring = parse_date_math_ms("2025-03-09T06:59:59Z", &ny, 0).unwrap();
        let after_spring = parse_date_math_ms("2025-03-09T07:00:00Z", &ny, 0).unwrap();
        let day_start = floor_calendar_ms(before_spring, CalendarInterval::Day, &ny).unwrap();
        let next_day = next_calendar_ms(day_start, CalendarInterval::Day, &ny).unwrap();
        // Spring-forward day in America/New_York has 23 hours!
        assert_eq!(next_day - day_start, 23 * 3_600_000);
        assert!(after_spring > before_spring);

        // Fall back: 2025-11-02 has 25 hours in America/New_York.
        let fall_start = parse_date_math_ms("2025-11-02T04:00:00Z", &ny, 0).unwrap(); // 00:00 EDT
        let fall_next = next_calendar_ms(fall_start, CalendarInterval::Day, &ny).unwrap();
        assert_eq!(fall_next - fall_start, 25 * 3_600_000);

        // Europe/Istanbul is permanently UTC+03:00 (no DST).
        let ist = resolve_time_zone(Some("Europe/Istanbul")).unwrap();
        let ist_day = floor_calendar_ms(
            parse_date_math_ms("2025-03-09T00:00:00Z", &ist, 0).unwrap(),
            CalendarInterval::Day,
            &ist,
        )
        .unwrap();
        assert_eq!(
            format_epoch_millis(ist_day, &ist),
            "2025-03-09T00:00:00.000+03:00"
        );
    }

    #[test]
    fn date_math_expressions() {
        let now = parse_date_math_ms("2025-06-15T14:35:20Z", &TimeZone::UTC, 0).unwrap();
        assert_eq!(
            format_epoch_millis(
                parse_date_math_ms("now-1h/d", &TimeZone::UTC, now).unwrap(),
                &TimeZone::UTC
            ),
            "2025-06-15T00:00:00.000Z"
        );
        assert_eq!(
            format_epoch_millis(
                parse_date_math_ms("now-7d/d", &TimeZone::UTC, now).unwrap(),
                &TimeZone::UTC
            ),
            "2025-06-08T00:00:00.000Z"
        );
        assert_eq!(
            format_epoch_millis(
                parse_date_math_ms("2025-01-01||+1M/d", &TimeZone::UTC, now).unwrap(),
                &TimeZone::UTC
            ),
            "2025-02-01T00:00:00.000Z"
        );
    }
}
