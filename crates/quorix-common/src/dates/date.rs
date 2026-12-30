//! Strict, zero-dependency, Miri-safe ISO-8601 and OpenSearch default `dynamic_date_formats`
//! parser converting timestamps to Unix epoch milliseconds (`i64`).
//!
//! Supports OpenSearch 3.10.1 default dynamic date formats:
//! - `strict_date_optional_time`: `YYYY-MM-DD`, `YYYY-MM-DD[T| ]HH:MM[:SS[.fff...]][Z|±HH:MM|±HHMM|±HH]`
//! - `yyyy/MM/dd` and `yyyy/MM/dd HH:mm:ss` (with optional fractional seconds and timezone)
//! - Explicit-field `epoch_millis` integers when mapped explicitly as `FieldType::Date`

#![deny(unsafe_code)]

const MS_PER_SECOND: i64 = 1_000;
const MS_PER_MINUTE: i64 = 60 * MS_PER_SECOND;
const MS_PER_HOUR: i64 = 60 * MS_PER_MINUTE;
const MS_PER_DAY: i64 = 24 * MS_PER_HOUR;

/// Returns `true` if Gregorian `year` is a leap year.
#[inline]
#[must_use]
pub const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Returns the number of calendar days in `(year, month)` for `month` in `1..=12`.
#[inline]
#[must_use]
pub const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Computes signed days since Unix epoch (`1970-01-01 == 0`) using Howard Hinnant's
/// civil-from/to-days algorithm.
#[inline]
#[must_use]
pub const fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = month as i64;
    let d = day as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Converts days since Unix epoch (1970-01-01) to Gregorian `(year, month, day)`.
///
/// Howard Hinnant's branchless civil date algorithm (inverse of [`days_from_civil`]).
#[must_use]
pub const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// Parses an OpenSearch `strict_date_optional_time` timestamp into Unix epoch milliseconds.
///
/// Accepted forms:
/// - `YYYY-MM-DD`
/// - `YYYY-MM-DDTHH:MM` / `YYYY-MM-DD HH:MM`
/// - `YYYY-MM-DDTHH:MM:SS` / `YYYY-MM-DD HH:MM:SS`
/// - Optional fractional seconds `.f+` (1..=9 ASCII digits, truncated to milliseconds)
/// - Optional timezone suffix (`Z`, `±HH:MM`, `±HHMM`) when a time component is present
#[must_use]
pub fn parse_strict_date_optional_time(input: &str) -> Option<i64> {
    parse_date_with_sep(input.as_bytes(), b'-', true, false)
        .or_else(|| parse_strict_iso_date(input))
}

/// Parses OpenSearch default slash-formatted dynamic dates (`yyyy/MM/dd` and
/// `yyyy/MM/dd HH:mm:ss` with optional fractional seconds and optional timezone).
#[must_use]
pub fn parse_slash_date(input: &str) -> Option<i64> {
    parse_date_with_sep(input.as_bytes(), b'/', false, true)
}

/// Checks whether `input` matches OpenSearch 3.10.1 default `date_detection: true` formats
/// and returns its exact Unix epoch milliseconds when valid.
///
/// Strictly rejects non-date strings, invalid calendar dates (e.g. `2023-02-29`, `2024-13-01`),
/// mixed separators, trailing garbage, and raw numeric strings like `"12345"`.
#[must_use]
pub fn is_default_dynamic_date(input: &str) -> Option<i64> {
    let bytes = input.as_bytes();
    if bytes.len() < 7 {
        return None;
    }
    if bytes[0] == b'-'
        && bytes.len() >= 8
        && bytes[1..5].iter().all(u8::is_ascii_digit)
        && bytes[5] == b'-'
    {
        return parse_strict_iso_date(input);
    }
    if !bytes[0].is_ascii_digit()
        || !bytes[1].is_ascii_digit()
        || !bytes[2].is_ascii_digit()
        || !bytes[3].is_ascii_digit()
    {
        return None;
    }
    match bytes[4] {
        // `strict_date_optional_time` needs a `T` between the date and the time.
        b'-' if bytes.get(10) == Some(&b' ') => None,
        b'-' => parse_strict_iso_date(input),
        b'/' if bytes.len() >= 10 => parse_slash_date(input),
        _ => None,
    }
}

/// Parses a string value for a field explicitly mapped as `FieldType::Date`.
///
/// Accepts OpenSearch default `strict_date_optional_time||epoch_millis` forms:
/// `YYYY`, `YYYY-MM`, `YYYY-MM-DD`, optional `T` time (`HH`, `HH:MM`, `HH:MM:SS`, fractional
/// seconds, timezone), and strict signed `epoch_millis` integer strings.
///
/// Space-separated timestamps are rejected unless an explicit custom mapping format is set.
#[must_use]
pub fn parse_explicit_date_str(input: &str) -> Option<i64> {
    if let Some(ms) = parse_strict_iso_date(input) {
        return Some(ms);
    }
    if input.starts_with('+') {
        return None;
    }
    input.parse::<i64>().ok()
}

/// Parses strict ISO-8601/OpenSearch `strict_date_optional_time` forms, including partial
/// year/year-month dates and hour-only times, with `'T'` required as the date/time separator.
#[must_use]
pub fn parse_strict_iso_date(input: &str) -> Option<i64> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    // Optional negative year prefix (`-0001-...`). Epoch millis strings are handled separately.
    let (neg, start) = if bytes[0] == b'-'
        && bytes.len() >= 5
        && bytes[1..5].iter().all(u8::is_ascii_digit)
        && (bytes.len() == 5 || bytes[5] == b'-')
    {
        (true, 1usize)
    } else {
        (false, 0usize)
    };
    if start + 4 > bytes.len() {
        return None;
    }
    let mut year = i64::from(parse_fixed_digits(bytes, start, 4)?);
    if neg {
        year = -year;
    }
    let mut pos = start + 4;
    let mut month = 1u32;
    let mut day = 1u32;
    if pos == bytes.len() {
        return days_from_civil(year, month, day).checked_mul(MS_PER_DAY);
    }
    if bytes[pos] != b'-' {
        return None;
    }
    pos += 1;
    if pos + 2 > bytes.len() {
        return None;
    }
    month = parse_fixed_digits(bytes, pos, 2)?;
    if !(1..=12).contains(&month) {
        return None;
    }
    pos += 2;
    if pos == bytes.len() {
        return days_from_civil(year, month, day).checked_mul(MS_PER_DAY);
    }
    if bytes[pos] != b'-' {
        return None;
    }
    pos += 1;
    if pos + 2 > bytes.len() {
        return None;
    }
    day = parse_fixed_digits(bytes, pos, 2)?;
    if day < 1 || day > days_in_month(year, month) {
        return None;
    }
    pos += 2;
    let base_days = days_from_civil(year, month, day);
    if pos == bytes.len() {
        return base_days.checked_mul(MS_PER_DAY);
    }
    // Strict date_optional_time requires 'T' (space is rejected); a trailing 'T' is valid.
    if bytes[pos] != b'T' {
        return None;
    }
    pos += 1;
    if pos == bytes.len() {
        return base_days.checked_mul(MS_PER_DAY);
    }
    let (time_ms, mut pos) = parse_time_part_flexible(bytes, pos)?;
    let mut tz_offset_ms = 0i64;
    if pos < bytes.len() {
        let (tz, next) = parse_timezone(bytes, pos)?;
        tz_offset_ms = tz;
        pos = next;
    }
    if pos != bytes.len() {
        return None;
    }
    base_days
        .checked_mul(MS_PER_DAY)?
        .checked_add(time_ms)?
        .checked_sub(tz_offset_ms)
}

fn parse_time_part_flexible(bytes: &[u8], start: usize) -> Option<(i64, usize)> {
    if start + 2 > bytes.len() {
        return None;
    }
    let hour = parse_fixed_digits(bytes, start, 2)?;
    if hour > 23 {
        return None;
    }
    let mut pos = start + 2;
    let mut minute = 0u32;
    let mut second = 0u32;
    let mut millis = 0u32;
    if pos < bytes.len() && bytes[pos] == b':' {
        if pos + 3 > bytes.len() {
            return None;
        }
        minute = parse_fixed_digits(bytes, pos + 1, 2)?;
        if minute > 59 {
            return None;
        }
        pos += 3;
        if pos < bytes.len() && bytes[pos] == b':' {
            if pos + 3 > bytes.len() {
                return None;
            }
            second = parse_fixed_digits(bytes, pos + 1, 2)?;
            if second > 59 {
                return None;
            }
            pos += 3;
            if pos < bytes.len() && (bytes[pos] == b'.' || bytes[pos] == b',') {
                pos += 1;
                let frac_start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let frac_len = pos - frac_start;
                if frac_len == 0 || frac_len > 9 {
                    return None;
                }
                let d0 = u32::from(bytes[frac_start] - b'0');
                let d1 = if frac_len >= 2 {
                    u32::from(bytes[frac_start + 1] - b'0')
                } else {
                    0
                };
                let d2 = if frac_len >= 3 {
                    u32::from(bytes[frac_start + 2] - b'0')
                } else {
                    0
                };
                millis = d0 * 100 + d1 * 10 + d2;
            }
        }
    }
    let time_ms = i64::from(hour) * MS_PER_HOUR
        + i64::from(minute) * MS_PER_MINUTE
        + i64::from(second) * MS_PER_SECOND
        + i64::from(millis);
    Some((time_ms, pos))
}

/// Parses a date string using an explicit OpenSearch date `format` string
/// (`||`-separated alternatives supported).
#[must_use]
pub fn parse_date_with_format(input: &str, format: &str) -> Option<i64> {
    let format = super::date_format_check::canonical_date_format(format);
    for fmt in format.split("||") {
        let fmt = fmt.trim();
        if let Some(ms) = parse_single_date_format(input, fmt) {
            return Some(ms);
        }
    }
    None
}

/// Formats epoch milliseconds in UTC with the first alternative of a mapped date `format` list.
/// Returns `None` for ISO formats, which callers render themselves.
#[must_use]
pub fn format_epoch_millis_with_format(ms: i64, format: &str) -> Option<String> {
    super::date_pattern::format_epoch_millis_at_offset(ms, 0, format)
}

/// Returns `true` when the explicit format list includes `epoch_second`.
#[must_use]
pub fn format_has_epoch_second(format: &str) -> bool {
    super::date_format_check::canonical_date_format(format)
        .split("||")
        .any(|f| f.trim().eq_ignore_ascii_case("epoch_second"))
}

/// Returns `true` when the explicit format list includes `epoch_millis`.
#[must_use]
pub fn format_has_epoch_millis(format: &str) -> bool {
    super::date_format_check::canonical_date_format(format)
        .split("||")
        .any(|f| f.trim().eq_ignore_ascii_case("epoch_millis"))
}

/// Checks whether `input` matches any format listed in `dynamic_date_formats` (each entry may
/// also contain `||`-separated alternatives) and returns its Unix epoch milliseconds.
#[must_use]
pub fn parse_dynamic_date_with_formats(input: &str, formats: &[String]) -> Option<i64> {
    for raw_fmt in formats {
        let raw_fmt = super::date_format_check::canonical_date_format(raw_fmt);
        for fmt in raw_fmt.split("||") {
            let fmt = fmt.trim();
            if let Some(ms) = parse_single_date_format(input, fmt) {
                return Some(ms);
            }
        }
    }
    None
}

fn parse_single_date_format(input: &str, fmt: &str) -> Option<i64> {
    match fmt {
        "strict_date_optional_time" => parse_strict_iso_date(input),
        "date_optional_time" => parse_strict_iso_date(input).or_else(|| {
            super::date_pattern::parse_date_format_bounds(input, fmt)
                .and_then(|(lo, _)| i64::try_from(lo.div_euclid(1_000_000)).ok())
        }),
        "strict_date_optional_time_nanos" => parse_strict_iso_date(input),
        "strict_date" => {
            if input.len() != 10 {
                return None;
            }
            parse_explicit_iso_calendar_only(input)
        }
        "yyyy/MM/dd HH:mm:ss Z" | "yyyy/MM/dd Z" | "yyyy/MM/dd" | "yyyy/MM/dd HH:mm:ss" => {
            if fmt == "yyyy/MM/dd" && input.len() != 10 {
                return None;
            }
            if fmt == "yyyy/MM/dd HH:mm:ss" && input.len() != 19 {
                return None;
            }
            if fmt == "yyyy/MM/dd" && input.as_bytes().get(10).is_some() {
                return None;
            }
            parse_slash_date(input)
        }
        "epoch_millis" => {
            if input.is_empty() || input.starts_with('+') {
                return None;
            }
            // A fraction goes through the shared reader.
            input.parse::<i64>().ok().or_else(|| {
                super::date_pattern::parse_date_format_bounds(input, fmt)
                    .and_then(|(lo, _)| i64::try_from(lo.div_euclid(1_000_000)).ok())
            })
        }
        "yyyy-MM-dd" => {
            let bytes = input.as_bytes();
            if bytes.len() != 10 {
                return None;
            }
            parse_date_with_sep(bytes, b'-', false, false)
        }
        "yyyy-MM-dd HH:mm:ss" => {
            let bytes = input.as_bytes();
            if bytes.len() != 19 || bytes[10] != b' ' {
                return None;
            }
            parse_date_with_sep(bytes, b'-', false, false)
        }
        "MM/dd/yyyy" => parse_dmy_or_mdy_date(input.as_bytes(), b'/', false),
        "dd/MM/yyyy" => parse_dmy_or_mdy_date(input.as_bytes(), b'/', true),
        "dd-MM-yyyy" => parse_dmy_or_mdy_date(input.as_bytes(), b'-', true),
        "yyyyMMdd" => {
            let bytes = input.as_bytes();
            if bytes.len() != 8 {
                return None;
            }
            let year = i64::from(parse_fixed_digits(bytes, 0, 4)?);
            let month = parse_fixed_digits(bytes, 4, 2)?;
            let day = parse_fixed_digits(bytes, 6, 2)?;
            if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
                return None;
            }
            days_from_civil(year, month, day).checked_mul(MS_PER_DAY)
        }
        _ => super::date_pattern::parse_date_format_bounds(input, fmt)
            .and_then(|(lo, _)| i64::try_from(lo.div_euclid(1_000_000)).ok()),
    }
}

fn parse_dmy_or_mdy_date(bytes: &[u8], sep: u8, day_first: bool) -> Option<i64> {
    if bytes.len() != 10 || bytes[2] != sep || bytes[5] != sep {
        return None;
    }
    let first = parse_fixed_digits(bytes, 0, 2)?;
    let second = parse_fixed_digits(bytes, 3, 2)?;
    let year = i64::from(parse_fixed_digits(bytes, 6, 4)?);
    let (day, month) = if day_first {
        (first, second)
    } else {
        (second, first)
    };
    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return None;
    }
    days_from_civil(year, month, day).checked_mul(MS_PER_DAY)
}

/// Parses a JSON integer slice as `epoch_millis` for an explicitly mapped `FieldType::Date` field.
#[must_use]
pub fn parse_explicit_date_epoch_millis(raw_num: &str) -> Option<i64> {
    raw_num.parse::<i64>().ok()
}

fn parse_explicit_iso_calendar_only(input: &str) -> Option<i64> {
    let bytes = input.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year = i64::from(parse_fixed_digits(bytes, 0, 4)?);
    let month = parse_fixed_digits(bytes, 5, 2)?;
    let day = parse_fixed_digits(bytes, 8, 2)?;
    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return None;
    }
    days_from_civil(year, month, day).checked_mul(MS_PER_DAY)
}

fn parse_date_with_sep(
    bytes: &[u8],
    date_sep: u8,
    allow_t_sep: bool,
    allow_space_before_tz_without_time: bool,
) -> Option<i64> {
    if bytes.len() < 10 {
        return None;
    }
    let year = i64::from(parse_fixed_digits(bytes, 0, 4)?);
    if bytes[4] != date_sep {
        return None;
    }
    let month = parse_fixed_digits(bytes, 5, 2)?;
    if bytes[7] != date_sep {
        return None;
    }
    let day = parse_fixed_digits(bytes, 8, 2)?;

    if !(1..=12).contains(&month) {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day < 1 || day > max_day {
        return None;
    }

    let base_days = days_from_civil(year, month, day);
    let mut pos = 10usize;
    let mut time_ms = 0i64;
    let mut tz_offset_ms = 0i64;

    if pos < bytes.len() {
        let sep = bytes[pos];
        let is_time_sep = sep == b' ' || (allow_t_sep && sep == b'T');
        if !is_time_sep {
            return None;
        }
        pos += 1;

        if allow_space_before_tz_without_time
            && pos < bytes.len()
            && matches!(bytes[pos], b'Z' | b'+' | b'-')
        {
            let (tz, next) = parse_timezone(bytes, pos)?;
            tz_offset_ms = tz;
            pos = next;
        } else {
            let (parsed_time_ms, after_time) = parse_time_part(bytes, pos)?;
            time_ms = parsed_time_ms;
            pos = after_time;

            if pos < bytes.len() {
                if !allow_t_sep && bytes[pos] == b' ' {
                    pos += 1;
                }
                let (tz, next) = parse_timezone(bytes, pos)?;
                tz_offset_ms = tz;
                pos = next;
            }
        }
    }

    if pos != bytes.len() {
        return None;
    }

    base_days
        .checked_mul(MS_PER_DAY)?
        .checked_add(time_ms)?
        .checked_sub(tz_offset_ms)
}

fn parse_time_part(bytes: &[u8], start: usize) -> Option<(i64, usize)> {
    // Minimum HH:MM is 5 bytes.
    if start + 5 > bytes.len() {
        return None;
    }
    let hour = parse_fixed_digits(bytes, start, 2)?;
    if bytes[start + 2] != b':' {
        return None;
    }
    let minute = parse_fixed_digits(bytes, start + 3, 2)?;
    if hour > 23 || minute > 59 {
        return None;
    }

    let mut pos = start + 5;
    let mut second = 0u32;
    let mut millis = 0u32;

    if pos < bytes.len() && bytes[pos] == b':' {
        if pos + 3 > bytes.len() {
            return None;
        }
        second = parse_fixed_digits(bytes, pos + 1, 2)?;
        if second > 59 {
            return None;
        }
        pos += 3;

        if pos < bytes.len() && bytes[pos] == b'.' {
            pos += 1;
            let frac_start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let frac_len = pos - frac_start;
            if frac_len == 0 || frac_len > 9 {
                return None;
            }
            let d0 = u32::from(bytes[frac_start] - b'0');
            let d1 = if frac_len >= 2 {
                u32::from(bytes[frac_start + 1] - b'0')
            } else {
                0
            };
            let d2 = if frac_len >= 3 {
                u32::from(bytes[frac_start + 2] - b'0')
            } else {
                0
            };
            millis = d0 * 100 + d1 * 10 + d2;
        }
    }

    let time_ms = i64::from(hour) * MS_PER_HOUR
        + i64::from(minute) * MS_PER_MINUTE
        + i64::from(second) * MS_PER_SECOND
        + i64::from(millis);
    Some((time_ms, pos))
}

pub(super) fn parse_timezone(bytes: &[u8], start: usize) -> Option<(i64, usize)> {
    let first = *bytes.get(start)?;
    if first == b'Z' {
        return Some((0, start + 1));
    }
    let sign = match first {
        b'+' => 1i64,
        b'-' => -1i64,
        _ => return None,
    };

    let pos = start + 1;
    let (tz_hour, tz_min, next) = if pos + 5 <= bytes.len() && bytes[pos + 2] == b':' {
        (
            parse_fixed_digits(bytes, pos, 2)?,
            parse_fixed_digits(bytes, pos + 3, 2)?,
            pos + 5,
        )
    } else if pos + 4 <= bytes.len() {
        (
            parse_fixed_digits(bytes, pos, 2)?,
            parse_fixed_digits(bytes, pos + 2, 2)?,
            pos + 4,
        )
    } else if pos + 2 <= bytes.len() {
        (parse_fixed_digits(bytes, pos, 2)?, 0, pos + 2)
    } else {
        return None;
    };

    if tz_hour > 18 || tz_min > 59 || (tz_hour == 18 && tz_min != 0) {
        return None;
    }

    let offset_ms = sign * (i64::from(tz_hour) * MS_PER_HOUR + i64::from(tz_min) * MS_PER_MINUTE);
    Some((offset_ms, next))
}

#[inline]
/// Inclusive epoch-nanosecond bounds of a query-side date literal.
///
/// A missing month or day is always the first one and only the time of day is open: `2021`,
/// `2021-01` and `2021-01-01` all cover 1 January, `2021-02-02T01` covers that hour, and so on
/// (a literal without a fraction covers its whole second). An explicit fraction is exact. Accepts
/// `strict_date_optional_time` (`T` separator, `Z` / `+HH:MM` / `+HHMM` / `+HH` zone) and
/// `epoch_millis` integers (any digit run that is not a four-digit year, optionally negative).
#[must_use]
pub fn parse_date_literal_bounds(input: &str) -> Option<(i128, i128)> {
    const NS_PER_MS: i128 = 1_000_000;
    let text = input;
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let digits_only = |b: &[u8]| !b.is_empty() && b.iter().all(u8::is_ascii_digit);
    let signed_digits = bytes[0] == b'-' && digits_only(&bytes[1..]);
    if (digits_only(bytes) && bytes.len() != 4) || (signed_digits && bytes.len() != 5) {
        let ms: i64 = text.parse().ok()?;
        let ns = i128::from(ms) * NS_PER_MS;
        return Some((ns, ns));
    }
    let (year, mut pos) = read_year(bytes)?;
    let mut month = 1u32;
    let mut day = None;
    let mut hour = (0u32, 23u32);
    let mut minute = (0u32, 59u32);
    let mut second = (0u32, 59u32);
    let mut nanos = (0u32, 999_999_999u32);
    let mut offset_ms = 0i64;
    if pos < bytes.len() && bytes[pos] == b'-' {
        let m = parse_fixed_digits(bytes, pos + 1, 2)?;
        if !(1..=12).contains(&m) {
            return None;
        }
        month = m;
        pos += 3;
        if pos < bytes.len() && bytes[pos] == b'-' {
            let d = parse_fixed_digits(bytes, pos + 1, 2)?;
            if d < 1 || d > days_in_month(year, m) {
                return None;
            }
            day = Some(d);
            pos += 3;
        }
    }
    if day.is_some() && pos < bytes.len() && bytes[pos] == b'T' {
        pos += 1;
        if pos < bytes.len() {
            let h = parse_fixed_digits(bytes, pos, 2)?;
            if h > 23 {
                return None;
            }
            hour = (h, h);
            pos += 2;
            if pos < bytes.len() && bytes[pos] == b':' {
                let mi = parse_fixed_digits(bytes, pos + 1, 2)?;
                if mi > 59 {
                    return None;
                }
                minute = (mi, mi);
                pos += 3;
                if pos < bytes.len() && bytes[pos] == b':' {
                    let sec = parse_fixed_digits(bytes, pos + 1, 2)?;
                    if sec > 59 {
                        return None;
                    }
                    second = (sec, sec);
                    pos += 3;
                    if pos < bytes.len() && (bytes[pos] == b'.' || bytes[pos] == b',') {
                        let start = pos + 1;
                        let mut end = start;
                        while end < bytes.len() && bytes[end].is_ascii_digit() {
                            end += 1;
                        }
                        if end == start || end - start > 9 {
                            return None;
                        }
                        let mut frac = 0u32;
                        for &b in &bytes[start..end] {
                            frac = frac * 10 + u32::from(b - b'0');
                        }
                        for _ in end - start..9 {
                            frac *= 10;
                        }
                        nanos = (frac, frac);
                        pos = end;
                    }
                }
            }
        }
    }
    if pos < bytes.len() {
        day?;
        let (tz, next) = parse_timezone(bytes, pos)?;
        offset_ms = tz;
        pos = next;
    }
    if pos != bytes.len() {
        return None;
    }
    let days = days_from_civil(year, month, day.unwrap_or(1));
    let bound = |h: u32, mi: u32, sec: u32, ns: u32| -> Option<i128> {
        let secs = days
            .checked_mul(86_400)?
            .checked_add(i64::from(h) * 3_600 + i64::from(mi) * 60 + i64::from(sec))?;
        Some(i128::from(secs) * 1_000_000_000 + i128::from(ns) - i128::from(offset_ms) * NS_PER_MS)
    };
    let lo = bound(hour.0, minute.0, second.0, nanos.0)?;
    let hi = bound(hour.1, minute.1, second.1, nanos.1)?;
    Some((lo, hi))
}

/// Reads the year of an ISO literal: four digits, or an expanded year of 5 to 10 digits with a
/// sign (`+002024`, `-0001`). Returns the year and the position after it.
fn read_year(bytes: &[u8]) -> Option<(i64, usize)> {
    let signed = matches!(bytes.first(), Some(b'+' | b'-'));
    if !signed {
        return Some((i64::from(parse_fixed_digits(bytes, 0, 4)?), 4));
    }
    let digits = bytes[1..].iter().take_while(|b| b.is_ascii_digit()).count();
    let allowed = if bytes[0] == b'+' { 5..=10 } else { 4..=10 };
    if !allowed.contains(&digits) || bytes.len() == 1 + digits && bytes[0] == b'-' {
        return None;
    }
    let mut year = 0i64;
    for &b in &bytes[1..=digits] {
        year = year * 10 + i64::from(b - b'0');
    }
    Some((if bytes[0] == b'-' { -year } else { year }, 1 + digits))
}

fn parse_fixed_digits(bytes: &[u8], start: usize, count: usize) -> Option<u32> {
    let slice = bytes.get(start..start + count)?;
    let mut val = 0u32;
    for &b in slice {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val * 10 + u32::from(b - b'0');
    }
    Some(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_literals_cover_the_period_they_spell_out() {
        let ns = |ms: i128| ms * 1_000_000;
        let day = 86_400_000_i128;
        // 2021-02-02 is 18_660 days after the epoch.
        let d = 18_660 * day;
        assert_eq!(
            parse_date_literal_bounds("2021-02-02"),
            Some((ns(d), ns(d + day) - 1))
        );
        assert_eq!(
            parse_date_literal_bounds("2021-02-02T01:30:00Z"),
            Some((ns(d + 5_400_000), ns(d + 5_400_000) + 999_999_999))
        );
        assert_eq!(
            parse_date_literal_bounds("2021-02-02T01:30:00.000000004Z"),
            Some((ns(d + 5_400_000) + 4, ns(d + 5_400_000) + 4))
        );
        let (feb_lo, feb_hi) = parse_date_literal_bounds("2021-02").expect("month");
        assert_eq!(feb_lo, ns(d - day));
        assert_eq!(feb_hi, ns(d) - 1);
        let (year_lo, year_hi) = parse_date_literal_bounds("2021").expect("year");
        assert_eq!(year_hi - year_lo, ns(day) - 1);
        assert_eq!(
            parse_date_literal_bounds("1612224000000"),
            Some((ns(1_612_224_000_000), ns(1_612_224_000_000)))
        );
        assert_eq!(
            parse_date_literal_bounds("2021-02-02T01:30:00+01:00").map(|(lo, _)| lo),
            Some(ns(d + 5_400_000 - 3_600_000))
        );
        assert_eq!(parse_date_literal_bounds("2021-13"), None);
        assert_eq!(parse_date_literal_bounds("2021-02-30"), None);
        assert_eq!(parse_date_literal_bounds("quick"), None);
        for blank in ["2021-02-03 ", " 2021-02-03", " 1612347060000"] {
            assert_eq!(parse_date_literal_bounds(blank), None, "{blank}");
        }
    }

    #[test]
    fn parses_iso8601_dates_times_fractions_and_timezones() {
        assert_eq!(is_default_dynamic_date("1970-01-01"), Some(0));
        assert_eq!(
            is_default_dynamic_date("1969-12-31T23:59:59.999Z"),
            Some(-1)
        );
        assert_eq!(
            is_default_dynamic_date("2024-02-29"),
            Some(1_709_164_800_000)
        );
        assert_eq!(
            is_default_dynamic_date("2000-02-29T00:00:00Z"),
            Some(951_782_400_000)
        );
        assert_eq!(
            is_default_dynamic_date("2024-01-01T12:30Z"),
            Some(1_704_112_200_000)
        );
        assert_eq!(is_default_dynamic_date("2024-01-01 12:30:45Z"), None);
        assert_eq!(is_default_dynamic_date("2018-01-06 16:56:14.295748"), None);
        assert_eq!(
            is_default_dynamic_date("1970-01-01T00:00:01.5Z"),
            Some(1_500)
        );
        assert_eq!(
            is_default_dynamic_date("1970-01-01T00:00:01.05Z"),
            Some(1_050)
        );
        assert_eq!(
            is_default_dynamic_date("1970-01-01T00:00:01.123456789Z"),
            Some(1_123)
        );
        assert_eq!(
            is_default_dynamic_date("1970-01-01T03:00:00+03:00"),
            Some(0)
        );
        assert_eq!(
            is_default_dynamic_date("1970-01-01T00:00:00-0500"),
            Some(5 * MS_PER_HOUR)
        );
        assert_eq!(
            is_default_dynamic_date("1970-01-01T05:30:00+05:30"),
            Some(0)
        );
        assert_eq!(
            is_default_dynamic_date("1970-01-01T18:00:00+18:00"),
            Some(0)
        );
        assert_eq!(
            is_default_dynamic_date("1970-01-01T00:00:00-18:00"),
            Some(18 * MS_PER_HOUR)
        );
    }

    #[test]
    fn parses_slash_dates_and_explicit_epoch_millis() {
        assert_eq!(is_default_dynamic_date("1970/01/01"), Some(0));
        assert_eq!(is_default_dynamic_date("1970/01/01 Z"), Some(0));
        assert_eq!(is_default_dynamic_date("1970/01/01 00:00:10"), Some(10_000));
        assert_eq!(
            is_default_dynamic_date("1970/01/01 03:00:00 +03:00"),
            Some(0)
        );
        assert_eq!(
            is_default_dynamic_date("1970/01/01 00:00:01.250Z"),
            Some(1_250)
        );

        // Raw numeric strings are never detected dynamically, only when explicitly mapped as date.
        assert_eq!(is_default_dynamic_date("1700000000000"), None);
        assert_eq!(
            parse_explicit_date_str("1700000000000"),
            Some(1_700_000_000_000)
        );
        // Default date format tries strict_date_optional_time (ISO year -1000) before epoch_millis.
        assert_eq!(parse_explicit_date_str("-1000"), Some(-93_724_128_000_000));
        assert_eq!(parse_explicit_date_str("+1000"), None);
        assert_eq!(
            parse_explicit_date_epoch_millis("1700000000000"),
            Some(1_700_000_000_000)
        );
        assert_eq!(parse_explicit_date_epoch_millis("12.34"), None);
    }

    #[test]
    fn parses_short_hh_timezone_offsets() {
        let base = parse_strict_date_optional_time("2025-01-01T00:00:01Z").unwrap();
        assert_eq!(
            parse_strict_date_optional_time("2025-01-01 00:00:01+00"),
            Some(base)
        );
        assert_eq!(
            parse_strict_date_optional_time("2025-01-01T00:00:01+00"),
            Some(base)
        );
        assert_eq!(
            parse_strict_date_optional_time("2025-01-01 00:00:01-05"),
            Some(base + 5 * MS_PER_HOUR)
        );
        assert_eq!(
            parse_strict_date_optional_time("2025-01-01T00:00:01+03"),
            Some(base - 3 * MS_PER_HOUR)
        );
        assert_eq!(
            parse_strict_date_optional_time("2025-01-01 00:00:01+19"),
            None
        );
        assert_eq!(
            parse_strict_date_optional_time("2025-01-01 00:00:01+9"),
            None
        );
    }

    #[test]
    fn rejects_invalid_and_non_date_strings() {
        for bad in [
            "",
            "12345",
            "hello",
            "2024-13-01",
            "2024-00-01",
            "2024-04-31",
            "2023-02-29",
            "1900-02-29",
            "2024-01-01abc",
            "2024-1-1",
            "2024-01/02",
            "2024/01-02",
            "2024-01-01T24:00:00Z",
            "2024-01-01T12:60:00Z",
            "2024-01-01T12:00:60Z",
            "2024-01-01T12:00:00.",
            "2024-01-01T12:00:00.1234567890Z",
            "2024-01-01T12:00:00+25:00",
            "2024-01-01T12:00:00+18:30",
            "2024-01-01T12:00:00z",
            "2024-01-01Z",
            "2024-01-01 ",
            " 2024-01-01",
            "2024-01-01T12:00.5Z",
            "2024/01/01T00:00:00Z",
        ] {
            assert_eq!(
                is_default_dynamic_date(bad),
                None,
                "expected reject: {bad:?}"
            );
        }
    }
}
