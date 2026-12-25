//! Reader and printer for mapped and requested date formats: named OpenSearch formats and Java date
//! patterns.

use core::fmt::Write as _;

use jiff::Timestamp;
use jiff::tz::TimeZone;

use super::date::{
    civil_from_days, days_from_civil, days_in_month, is_leap_year, parse_date_literal_bounds,
    parse_timezone,
};
use super::date_format_check::canonical_date_format;

const NS_PER_MS: i128 = 1_000_000;
const NS_PER_SECOND: i128 = 1_000_000_000;
/// Internal pattern letter for a fraction of one to nine digits.
const FRACTION: char = '\u{1}';
/// Internal pattern letter for a fraction of one to three digits.
const MILLIS: char = '\u{2}';
/// Month and weekday names of the root locale, which has no longer forms.
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const WEEKDAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
/// Names of the English locale, which scripts use.
const FULL_MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const FULL_WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// Inclusive epoch-nanosecond bounds of `input` read with the first matching alternative of
/// `format` (`||`-separated).
///
/// The bounds differ only by the time-of-day fields the format does not contain: a missing month
/// or day is the first one, a missing hour, minute, second or fraction covers its whole range.
/// Returns `None` when no alternative reads the whole text or when a format is not supported.
#[must_use]
pub fn parse_date_format_bounds(input: &str, format: &str) -> Option<(i128, i128)> {
    let format = canonical_date_format(format);
    format
        .split("||")
        .find_map(|alternative| single_format_bounds(input, alternative.trim()))
}

/// Formats that are read by name and not by pattern letters.
const SPECIAL_FORMATS: [&str; 7] = [
    "epoch_millis",
    "epoch_second",
    "strict_date_optional_time",
    "date_optional_time",
    "strict_date_optional_time_nanos",
    "iso8601",
    "rfc3339_lenient",
];

/// Letters a Java date pattern knows.
const JAVA_PATTERN_LETTERS: &str = "GuyDMLdQqYwWEecFaBhKkHmsSAnNVvzOXxZp";

/// The first letter that makes `format` an invalid date format, when it is neither a named format
/// nor a Java pattern.
#[must_use]
pub fn unknown_date_pattern_letter(format: &str) -> Option<char> {
    let format = canonical_date_format(format);
    format.split("||").find_map(|alternative| {
        let alternative = alternative.trim();
        let name = alternative.strip_prefix("strict_").unwrap_or(alternative);
        if SPECIAL_FORMATS.contains(&alternative) || named_pattern(name, false).is_some() {
            return None;
        }
        let mut quoted = false;
        alternative.chars().find(|&ch| {
            if ch == '\'' {
                quoted = !quoted;
                return false;
            }
            !quoted && ch.is_ascii_alphabetic() && !JAVA_PATTERN_LETTERS.contains(ch)
        })
    })
}

/// Whether every alternative of `format` has a reader here, so that a text it does not read is
/// really not a date of that format.
#[must_use]
pub fn is_readable_date_format(format: &str) -> bool {
    let format = canonical_date_format(format);
    format.split("||").all(|alternative| {
        let alternative = alternative.trim();
        if SPECIAL_FORMATS.contains(&alternative) {
            return true;
        }
        let (strict, base) = match alternative.strip_prefix("strict_") {
            Some(rest) => (true, rest),
            None => (false, alternative),
        };
        let named = named_pattern(base, strict);
        if strict && named.is_none() {
            return false;
        }
        let pattern: Vec<char> = named.as_deref().unwrap_or(alternative).chars().collect();
        let style = Style {
            named: named.is_some(),
            lenient: false,
        };
        compile(&pattern, &mut 0, style, false).is_some()
    })
}

fn single_format_bounds(input: &str, format: &str) -> Option<(i128, i128)> {
    match format {
        "epoch_millis" => epoch_bounds(input, 6),
        "epoch_second" => epoch_bounds(input, 9),
        "date_optional_time" => iso_literal_bounds(input).or_else(|| {
            lenient_optional_time_text(input).and_then(|text| iso_literal_bounds(&text))
        }),
        "strict_date_optional_time"
        | "strict_date_optional_time_nanos"
        | "iso8601"
        | "rfc3339_lenient" => iso_literal_bounds(input),
        _ => pattern_bounds(input, format),
    }
}

fn iso_literal_bounds(input: &str) -> Option<(i128, i128)> {
    let digits_only = input.bytes().all(|b| b.is_ascii_digit());
    if (digits_only && input.len() != 4)
        || (input.starts_with('-')
            && !input
                .as_bytes()
                .get(5)
                .is_some_and(|b| matches!(b, b'-' | b'T')))
    {
        None
    } else {
        parse_date_literal_bounds(input)
    }
}

/// `date_optional_time` reads years of one to five digits and months, days, hours, minutes and
/// seconds of one or two digits. This writes the text out in full, the way the strict reader
/// takes it.
fn lenient_optional_time_text(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let digits = |from: usize, max: usize| {
        bytes[from..]
            .iter()
            .take(max)
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let mut out = String::with_capacity(input.len() + 8);
    let mut pos = usize::from(bytes.first() == Some(&b'-'));
    out.push_str(&input[..pos]);
    let year = digits(pos, 5);
    if year == 0 {
        return None;
    }
    if year == 5 && pos == 0 {
        out.push('+');
    }
    let _ = write!(out, "{:0>4}", &input[pos..pos + year]);
    pos += year;
    // Each field opens with its separator and has one or two digits.
    for separator in *b"--T::" {
        if bytes.get(pos) != Some(&separator) {
            break;
        }
        let width = digits(pos + 1, 2);
        if width == 0 {
            return None;
        }
        out.push(char::from(separator));
        let _ = write!(out, "{:0>2}", &input[pos + 1..pos + 1 + width]);
        pos += 1 + width;
    }
    out.push_str(&input[pos..]);
    Some(out)
}

/// Bounds of an epoch number whose unit has `digits` decimal digits below it in nanoseconds. The
/// fraction always counts forward, also after a negative number.
fn epoch_bounds(input: &str, digits: usize) -> Option<(i128, i128)> {
    if input.starts_with('+') {
        return None;
    }
    let (whole, fraction) = input.split_once('.').unwrap_or((input, "0"));
    if fraction.is_empty()
        || fraction.len() > digits
        || !fraction.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let lo = i128::from(whole.parse::<i64>().ok()?) * 10_i128.pow(u32::try_from(digits).ok()?)
        + format!("{fraction:0<digits$}").parse::<i128>().ok()?;
    Some((lo, lo.div_euclid(NS_PER_MS) * NS_PER_MS + NS_PER_MS - 1))
}

/// Prints epoch milliseconds, shifted by `offset_seconds` from UTC, with the first alternative of
/// `format`. Returns `None` for the ISO default formats and for unknown format names, which callers
/// print in the default ISO form.
#[must_use]
pub fn format_epoch_millis_at_offset(ms: i64, offset_seconds: i32, format: &str) -> Option<String> {
    format_epoch_nanos_at_offset(i128::from(ms) * NS_PER_MS, offset_seconds, format)
}

/// [`format_epoch_millis_at_offset`] for epoch nanoseconds.
#[must_use]
pub fn format_epoch_nanos_at_offset(ns: i128, offset_seconds: i32, format: &str) -> Option<String> {
    format_with_zone(ns, PrintZone::fixed(offset_seconds), format)
}

/// Prints epoch milliseconds in the time zone `tz`, whose offset follows daylight saving time and
/// whose name `VV` prints, with the first alternative of `format`. Returns `None` like
/// [`format_epoch_millis_at_offset`].
#[must_use]
pub fn format_epoch_millis_in_zone(ms: i64, tz: &TimeZone, format: &str) -> Option<String> {
    format_epoch_nanos_in_zone(i128::from(ms) * NS_PER_MS, tz, format)
}

/// [`format_epoch_millis_in_zone`] for epoch nanoseconds.
#[must_use]
pub fn format_epoch_nanos_in_zone(ns: i128, tz: &TimeZone, format: &str) -> Option<String> {
    let zone = match Timestamp::from_nanosecond(ns) {
        Ok(instant) => {
            let info = tz.to_offset_info(instant);
            PrintZone {
                offset_seconds: info.offset().seconds(),
                // Java's default zone is the offset `Z`, not the region `UTC`.
                id: tz
                    .iana_name()
                    .filter(|name| *name != "UTC")
                    .map(str::to_owned),
                dst: info.dst().is_dst(),
            }
        }
        Err(_) => PrintZone::fixed(0),
    };
    format_with_zone(ns, zone, format)
}

fn format_with_zone(ns: i128, zone: PrintZone, format: &str) -> Option<String> {
    let canonical = canonical_date_format(format);
    let format = canonical.split("||").next().unwrap_or(&canonical).trim();
    let is_name = format.contains('_')
        && format
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    let (strict, base) = match format.strip_prefix("strict_") {
        Some(rest) => (true, rest),
        None => (false, format),
    };
    // `basic_date` always prints the UTC day.
    let zone = if format == "basic_date" {
        PrintZone::fixed(0)
    } else {
        zone
    };
    let mut named = false;
    let pattern = match format {
        ""
        | "strict_date_optional_time"
        | "date_optional_time"
        | "strict_date_optional_time_nanos"
        | "iso8601" => return None,
        "epoch_millis" => return Some(epoch_text(ns, 6)),
        "epoch_second" => return Some(epoch_text(ns, 9)),
        _ => match named_pattern(base, strict) {
            Some(pattern) => {
                named = true;
                pattern
            }
            None if is_name => return None,
            None => format.to_owned(),
        },
    };
    let mut printer = Printer::new(ns, zone);
    printer.named = named;
    Some(printer.print(&pattern))
}

/// The zone an instant is printed in.
struct PrintZone {
    offset_seconds: i32,
    /// Region identifier or `UTC`; `None` for a plain offset.
    id: Option<String>,
    /// Whether daylight saving time is in effect.
    dst: bool,
}

impl PrintZone {
    fn fixed(offset_seconds: i32) -> Self {
        Self {
            offset_seconds,
            id: None,
            dst: false,
        }
    }
}

/// Epoch number in the unit that has `digits` decimal digits below it in nanoseconds, with the rest
/// as a fraction without trailing zeros. See [`epoch_bounds`] for negative numbers.
fn epoch_text(ns: i128, digits: usize) -> String {
    let unit = 10_i128.pow(u32::try_from(digits).unwrap_or_default());
    let (whole, fraction) = (ns.div_euclid(unit), ns.rem_euclid(unit));
    if fraction == 0 {
        return whole.to_string();
    }
    let fraction = format!("{fraction:0digits$}");
    format!("{whole}.{}", fraction.trim_end_matches('0'))
}

/// The parts of a date or a time that a script prints; what the value lacks is `None`.
#[derive(Debug, Clone, Default)]
pub struct PatternValue {
    /// Proleptic year.
    pub year: Option<i64>,
    /// Month from 1.
    pub month: Option<u32>,
    /// Day of the month.
    pub day: Option<u32>,
    /// ISO day of the week of a value without a date.
    pub weekday: Option<u32>,
    /// Nanoseconds since midnight.
    pub ns_of_day: Option<i64>,
    /// Nanoseconds of the second of a value without a time of day.
    pub ns_of_second: Option<i32>,
    /// Seconds east of UTC.
    pub offset_seconds: Option<i32>,
    /// Identifier of the zone, an offset in its text form included.
    pub zone_id: Option<String>,
    /// Short name of the zone at the instant, such as `CET`.
    pub zone_name: Option<String>,
}

/// Prints `value` with a Java pattern and English names, the way a script does. An optional
/// section with a field that the value lacks is left out.
///
/// # Errors
///
/// Returns the Java name of a field that the value lacks, or `ZoneId`.
pub fn print_date_pattern(value: &PatternValue, pattern: &str) -> Result<String, &'static str> {
    let (year, month, day) = (
        value.year.unwrap_or(1970),
        value.month.unwrap_or(1),
        value.day.unwrap_or(1),
    );
    let printer = Printer {
        days: match value.weekday {
            // 5 January 1970 was a Monday.
            Some(weekday) => i64::from(weekday) + 3,
            None => days_from_civil(year, month, day),
        },
        year,
        month,
        day,
        ns_of_day: value
            .ns_of_day
            .unwrap_or_else(|| value.ns_of_second.unwrap_or(0).into()),
        offset_seconds: value.offset_seconds.unwrap_or(0),
        zone: PrintZone {
            offset_seconds: value.offset_seconds.unwrap_or(0),
            id: None,
            dst: false,
        },
        named: false,
    };
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() + 8);
    printer.print_known(value, &chars, &mut 0, &mut out)?;
    Ok(out)
}

impl PatternValue {
    /// The Java field that `letter` needs and the value lacks.
    fn missing(&self, letter: char) -> Option<&'static str> {
        let date = self.year.is_some() && self.month.is_some() && self.day.is_some();
        let time = self.ns_of_day.is_some();
        let (known, field) = match letter {
            'y' => (self.year.is_some(), "YearOfEra"),
            'u' => (self.year.is_some(), "Year"),
            'G' => (self.year.is_some(), "Era"),
            'M' | 'L' => (self.month.is_some(), "MonthOfYear"),
            'Q' | 'q' => (self.month.is_some(), "QuarterOfYear"),
            'd' => (self.day.is_some(), "DayOfMonth"),
            'D' => (date, "DayOfYear"),
            'E' | 'e' | 'c' => (date || self.weekday.is_some(), "DayOfWeek"),
            'Y' => (date, "WeekBasedYear"),
            'w' => (date, "WeekOfWeekBasedYear"),
            'W' => (date, "WeekOfMonth"),
            'H' => (time, "HourOfDay"),
            'k' => (time, "ClockHourOfDay"),
            'K' => (time, "HourOfAmPm"),
            'h' => (time, "ClockHourOfAmPm"),
            'a' => (time, "AmPmOfDay"),
            'm' => (time, "MinuteOfHour"),
            's' => (time, "SecondOfMinute"),
            'S' | 'n' => (time || self.ns_of_second.is_some(), "NanoOfSecond"),
            'A' => (time, "MilliOfDay"),
            'N' => (time, "NanoOfDay"),
            'X' | 'x' | 'Z' | 'O' => (self.offset_seconds.is_some(), "OffsetSeconds"),
            'V' | 'z' | 'v' => (self.zone_id.is_some(), "ZoneId"),
            _ => (true, ""),
        };
        (!known).then_some(field)
    }
}

/// Calendar fields of one instant at one UTC offset.
struct Printer {
    days: i64,
    year: i64,
    month: u32,
    day: u32,
    ns_of_day: i64,
    offset_seconds: i32,
    zone: PrintZone,
    /// The pattern is the one of a named format, which counts proleptic years.
    named: bool,
}

impl Printer {
    fn new(ns: i128, zone: PrintZone) -> Self {
        let offset_seconds = zone.offset_seconds;
        const NS_PER_DAY: i128 = 86_400 * NS_PER_SECOND;
        let local = ns + i128::from(offset_seconds) * NS_PER_SECOND;
        let days = i64::try_from(local.div_euclid(NS_PER_DAY)).unwrap_or_default();
        let (year, month, day) = civil_from_days(days);
        Self {
            days,
            year,
            month,
            day,
            ns_of_day: i64::try_from(local.rem_euclid(NS_PER_DAY)).unwrap_or_default(),
            offset_seconds,
            zone,
            named: false,
        }
    }

    /// ISO day of week, Monday being 1.
    fn weekday(&self) -> i64 {
        (self.days + 3).rem_euclid(7) + 1
    }

    /// ISO week-based year and week number.
    fn week(&self) -> (i64, i64) {
        let thursday = self.days + 4 - self.weekday();
        let year = civil_from_days(thursday).0;
        (year, (thursday - days_from_civil(year, 1, 1)) / 7 + 1)
    }

    fn print(&self, pattern: &str) -> String {
        let mut out = String::with_capacity(pattern.len() + 8);
        let mut chars = pattern.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                '\'' => {
                    if chars.next_if_eq(&'\'').is_some() {
                        out.push('\'');
                        continue;
                    }
                    while let Some(quoted) = chars.next() {
                        if quoted == '\'' && chars.next_if_eq(&'\'').is_none() {
                            break;
                        }
                        out.push(quoted);
                    }
                }
                // Every field of an instant is known, so optional sections are always printed.
                '[' | ']' => {}
                FRACTION | MILLIS => self.print_field('S', 3, &mut out),
                _ if ch.is_ascii_alphabetic() => {
                    let mut count = 1;
                    while chars.next_if_eq(&ch).is_some() {
                        count += 1;
                    }
                    self.print_field(ch, count, &mut out);
                }
                _ => out.push(ch),
            }
        }
        out
    }

    /// Prints `pattern` from `at` on, up to the end of the optional section when it is in one.
    fn print_known(
        &self,
        value: &PatternValue,
        pattern: &[char],
        at: &mut usize,
        out: &mut String,
    ) -> Result<(), &'static str> {
        let mut lacks = None;
        while let Some(&ch) = pattern.get(*at) {
            *at += 1;
            match ch {
                '\'' if pattern.get(*at) == Some(&'\'') => {
                    *at += 1;
                    out.push('\'');
                }
                '\'' => {
                    while let Some(&quoted) = pattern.get(*at) {
                        *at += 1;
                        if quoted == '\'' {
                            if pattern.get(*at) != Some(&'\'') {
                                break;
                            }
                            *at += 1;
                        }
                        out.push(quoted);
                    }
                }
                '[' => {
                    let mut section = String::new();
                    if self.print_known(value, pattern, at, &mut section).is_ok() {
                        out.push_str(&section);
                    }
                }
                ']' => break,
                _ if ch.is_ascii_alphabetic() => {
                    let mut count = 1;
                    while pattern.get(*at) == Some(&ch) {
                        *at += 1;
                        count += 1;
                    }
                    if let Some(field) = value.missing(ch) {
                        lacks = lacks.or(Some(field));
                        continue;
                    }
                    self.print_english(value, ch, count, out);
                }
                _ => out.push(ch),
            }
        }
        lacks.map_or(Ok(()), Err)
    }

    /// [`Self::print_field`] with the names of the English locale.
    fn print_english(&self, value: &PatternValue, letter: char, count: usize, out: &mut String) {
        let full = |names: &[&'static str], index: i64| {
            usize::try_from(index - 1)
                .ok()
                .and_then(|at| names.get(at))
                .copied()
                .unwrap_or_default()
        };
        match (letter, count) {
            ('M' | 'L', 4) => out.push_str(full(&FULL_MONTHS, i64::from(self.month))),
            ('M' | 'L', 5) => {
                out.push_str(&full(&FULL_MONTHS, i64::from(self.month))[..1]);
            }
            ('E' | 'e' | 'c', 4) => out.push_str(full(&FULL_WEEKDAYS, self.weekday())),
            ('Q' | 'q', 4) => {
                let quarter = (self.month - 1) / 3 + 1;
                let ending = ["st", "nd", "rd", "th"][quarter as usize - 1];
                let _ = write!(out, "{quarter}{ending} quarter");
            }
            ('G', 1..=3) => out.push_str(if self.year > 0 { "AD" } else { "BC" }),
            ('G', 4) => out.push_str(if self.year > 0 {
                "Anno Domini"
            } else {
                "Before Christ"
            }),
            ('G', _) => out.push(if self.year > 0 { 'A' } else { 'B' }),
            // The first day of the week is a Sunday.
            ('e' | 'c', 1 | 2) => {
                let _ = write!(out, "{:0count$}", self.weekday() % 7 + 1);
            }
            ('W', _) => {
                let first = (self.weekday() - i64::from(self.day) + 1).rem_euclid(7);
                let week = (i64::from(self.day) - 1 + first) / 7 + 1;
                let _ = write!(out, "{week:0count$}");
            }
            // The week with the first of January is the first one.
            ('w' | 'Y', _) => {
                let saturday = self.days + 6 - self.weekday() % 7;
                let year = civil_from_days(saturday).0;
                if letter == 'w' {
                    let week = (saturday - days_from_civil(year, 1, 1)) / 7 + 1;
                    let _ = write!(out, "{week:0count$}");
                } else if count == 2 {
                    let _ = write!(out, "{:02}", year.rem_euclid(100));
                } else {
                    let _ = write!(out, "{year:0count$}");
                }
            }
            ('V', _) => out.push_str(value.zone_id.as_deref().unwrap_or_default()),
            ('z', _) => out.push_str(
                value
                    .zone_name
                    .as_deref()
                    .or(value.zone_id.as_deref())
                    .unwrap_or_default(),
            ),
            _ => self.print_field(letter, count, out),
        }
    }

    fn print_field(&self, letter: char, count: usize, out: &mut String) {
        let hour = self.ns_of_day / 3_600_000_000_000;
        let number = match letter {
            'y' | 'u' | 'Y' => {
                let year = if letter == 'Y' {
                    self.week().0
                } else if letter == 'y' && !self.named {
                    // The year of the era counts years before the year 1 upwards from 1.
                    if self.year >= 1 {
                        self.year
                    } else {
                        1 - self.year
                    }
                } else {
                    self.year
                };
                if count != 2 {
                    let digits = format!("{:0count$}", year.unsigned_abs());
                    if year < 0 {
                        out.push('-');
                    } else if count >= 4 && digits.len() > count {
                        out.push('+');
                    }
                    out.push_str(&digits);
                    return;
                }
                year.rem_euclid(100)
            }
            'M' | 'L' if matches!(count, 3 | 4) => {
                push_name(&MONTHS, i64::from(self.month), count, out);
                return;
            }
            'M' | 'L' if count == 5 => {
                let _ = write!(out, "{}", self.month);
                return;
            }
            'M' | 'L' => i64::from(self.month),
            'Q' | 'q' if count >= 3 => {
                let quarter = (self.month - 1) / 3 + 1;
                let prefixed = (letter == 'Q' && count <= 4) || (letter == 'q' && count == 4);
                if prefixed {
                    out.push('Q');
                }
                let _ = write!(out, "{quarter}");
                return;
            }
            'Q' | 'q' => i64::from(self.month - 1) / 3 + 1,
            'G' => {
                out.push_str(if self.year > 0 { "CE" } else { "BCE" });
                return;
            }
            'n' => self.ns_of_day % 1_000_000_000,
            'N' => self.ns_of_day,
            'A' => self.ns_of_day / 1_000_000,
            'd' => i64::from(self.day),
            'D' => self.days - days_from_civil(self.year, 1, 1) + 1,
            'w' => self.week().1,
            'E' => {
                push_name(&WEEKDAYS, self.weekday(), count, out);
                return;
            }
            'e' if count >= 3 => {
                push_name(&WEEKDAYS, self.weekday(), count, out);
                return;
            }
            'e' => self.weekday(),
            'H' => hour,
            'k' => (hour + 23) % 24 + 1,
            'h' => (hour + 11) % 12 + 1,
            'K' => hour % 12,
            'm' => self.ns_of_day / 60_000_000_000 % 60,
            's' => self.ns_of_day / 1_000_000_000 % 60,
            'S' => {
                let digits = format!("{:09}", self.ns_of_day % 1_000_000_000);
                out.push_str(&digits[..count.min(digits.len())]);
                return;
            }
            'a' => {
                out.push_str(if hour < 12 { "AM" } else { "PM" });
                return;
            }
            'X' | 'x' | 'Z' | 'z' | 'V' | 'O' => {
                self.print_offset(letter, count, out);
                return;
            }
            _ => {
                out.extend(core::iter::repeat_n(letter, count));
                return;
            }
        };
        let _ = write!(out, "{number:0count$}");
    }

    fn print_offset(&self, letter: char, count: usize, out: &mut String) {
        let utc = self.offset_seconds == 0;
        match (letter, count, self.zone.id.as_deref()) {
            ('V', _, Some(id)) => {
                out.push_str(id);
                return;
            }
            ('z', _, Some(id @ ("UTC" | "GMT" | "UT"))) if count != 4 => {
                out.push_str(id);
                return;
            }
            ('z', 1..=3, Some("Etc/UTC")) => {
                out.push_str("UTC");
                return;
            }
            ('z', 4, Some("UTC" | "GMT" | "UT")) => {
                out.push_str("GMT");
                return;
            }
            ('z', 4, Some(id)) if self.zone.id_has_city(id) => {
                let city = id.rsplit('/').next().unwrap_or(id).replace('_', " ");
                let _ = write!(out, "{city} (+{})", u8::from(self.zone.dst));
                return;
            }
            // Zones with a region identifier print the localized offset.
            ('z', _, Some(_)) => {
                self.print_offset('O', 4, out);
                return;
            }
            _ => {}
        }
        match (letter, count) {
            ('X' | 'z' | 'V', _) | ('Z', 5) if utc => {
                out.push('Z');
                return;
            }
            ('O', _) | ('Z', 4) => {
                out.push_str("GMT");
                if utc {
                    return;
                }
            }
            _ => {}
        }
        let sign = if self.offset_seconds < 0 { '-' } else { '+' };
        let minutes = self.offset_seconds.unsigned_abs() / 60;
        let (hours, minutes) = (minutes / 60, minutes % 60);
        let _ = match (letter, count) {
            ('X' | 'x', 1) if minutes == 0 => write!(out, "{sign}{hours:02}"),
            ('X' | 'x', 1 | 2 | 4) | ('Z', 1..=3) => write!(out, "{sign}{hours:02}{minutes:02}"),
            ('O', 1) if minutes == 0 => write!(out, "{sign}{hours}"),
            ('O', 1) => write!(out, "{sign}{hours}:{minutes:02}"),
            _ => write!(out, "{sign}{hours:02}:{minutes:02}"),
        };
    }
}

impl PrintZone {
    /// Whether the generic name of `id` is its city, as in `America/New_York`.
    fn id_has_city(&self, id: &str) -> bool {
        id.contains('/') && !id.starts_with("Etc/")
    }
}

/// Appends the one-based `index`th name with three letters, or one letter when `count` is 5. The
/// root locale OpenSearch prints with has no longer names.
fn push_name(names: &[&str], index: i64, count: usize, out: &mut String) {
    let name = usize::try_from(index - 1)
        .ok()
        .and_then(|i| names.get(i))
        .copied()
        .unwrap_or_default();
    let shown = match count {
        5 => name.get(..1).unwrap_or(name),
        _ => name.get(..3).unwrap_or(name),
    };
    out.push_str(shown);
}

/// Where [`read_date_pattern`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unread {
    /// The text at this index does not fit the pattern.
    At(usize),
    /// The pattern ended and text from this index on is left.
    Rest(usize),
}

/// Fields that a pattern read out of a text.
#[derive(Debug, Clone, Default)]
pub struct DateFields {
    /// Proleptic year.
    pub year: Option<i64>,
    /// Week-based year.
    pub week_year: Option<i64>,
    /// Month from 1.
    pub month: Option<u32>,
    /// Day of the month.
    pub day: Option<u32>,
    /// Day of the year.
    pub day_of_year: Option<u32>,
    /// Week of the week-based year.
    pub week: Option<u32>,
    /// ISO day of the week.
    pub weekday: Option<u32>,
    /// Hour of the day.
    pub hour: Option<u32>,
    /// Minute.
    pub minute: Option<u32>,
    /// Second.
    pub second: Option<u32>,
    /// Nanosecond of the second.
    pub nanos: Option<u32>,
    /// Seconds east of UTC, when the text has an offset.
    pub offset_seconds: Option<i32>,
    /// Region of the text, such as `Europe/Berlin`.
    pub region: Option<String>,
}

/// Reads `input` with a Java pattern and English names, the way a script does. The fields may be
/// out of their range: the caller names the wrong one.
///
/// # Errors
///
/// Returns where the text does not fit.
pub fn read_date_pattern(input: &str, pattern: &str) -> Result<DateFields, Unread> {
    let chars: Vec<char> = pattern.chars().collect();
    let style = Style {
        named: false,
        lenient: false,
    };
    let items = compile(&chars, &mut 0, style, false).ok_or(Unread::At(0))?;
    let mut fields = Fields {
        by_script: true,
        ..Fields::default()
    };
    let end =
        read_items(&items, input.as_bytes(), 0, &mut fields).ok_or(Unread::At(fields.failed_at))?;
    if end != input.len() {
        return Err(Unread::Rest(end));
    }
    let hour = match (fields.hour, fields.hour12) {
        (None, Some(hour)) => Some(hour % 12 + if fields.afternoon { 12 } else { 0 }),
        (hour, _) => hour,
    };
    Ok(DateFields {
        year: fields.year,
        week_year: fields.week_year,
        month: fields.month,
        day: fields.day,
        day_of_year: fields.day_of_year,
        week: fields.week,
        weekday: fields.weekday,
        hour,
        minute: fields.minute,
        second: fields.second,
        nanos: fields.nanos,
        offset_seconds: fields
            .zone_read
            .then(|| i32::try_from(fields.offset_ms / 1_000).unwrap_or(0)),
        region: fields
            .region
            .and_then(|zone| zone.iana_name().map(str::to_owned)),
    })
}

fn pattern_bounds(input: &str, format: &str) -> Option<(i128, i128)> {
    let items = compile_format(format)?;
    let mut fields = Fields::default();
    let end = read_items(&items, input.as_bytes(), 0, &mut fields)?;
    if end != input.len() {
        return None;
    }
    fields.bounds()
}

/// The items of one alternative of a format, named or written as a pattern.
fn compile_format(format: &str) -> Option<Vec<Item>> {
    let (strict, base) = match format.strip_prefix("strict_") {
        Some(rest) => (true, rest),
        None => (false, format),
    };
    let named = named_pattern(base, strict);
    if strict && named.is_none() {
        return None;
    }
    let lenient = named.is_some() && !strict && !base.starts_with("basic_");
    let pattern: Vec<char> = named.as_deref().unwrap_or(format).chars().collect();
    let style = Style {
        named: named.is_some(),
        lenient,
    };
    compile(&pattern, &mut 0, style, false)
}

/// Named formats that OpenSearch builds from several parsers: the epoch formats and the ones with
/// a date and a time, which accept the time with or without its optional parts.
fn has_several_parsers(format: &str) -> bool {
    let name = format.strip_prefix("strict_").unwrap_or(format);
    matches!(name, "epoch_second" | "epoch_millis" | "epoch_micros")
        || (!name.starts_with("date_optional_time")
            && (name.ends_with("time") || name.ends_with("time_no_millis"))
            && named_pattern(name, false).is_some())
}

/// Why `format` cannot read `input`, in the words of the Java formatter that OpenSearch asks.
#[must_use]
pub fn date_text_failure(input: &str, format: &str) -> String {
    let format = canonical_date_format(format);
    if format.contains("||") || has_several_parsers(format.trim()) {
        return "Failed to parse with all enclosed parsers".to_owned();
    }
    let mut fields = Fields::default();
    let end = compile_format(format.trim())
        .and_then(|items| read_items(&items, input.as_bytes(), 0, &mut fields));
    match end {
        Some(end) if end != input.len() => {
            format!("Text '{input}' could not be parsed, unparsed text found at index {end}")
        }
        _ => format!(
            "Text '{input}' could not be parsed at index {}",
            fields.failed_at
        ),
    }
}

/// Java pattern of a named format. `name` comes without its `strict_` prefix, which `strict` tells.
fn named_pattern(name: &str, strict: bool) -> Option<String> {
    let basic = name.starts_with("basic_");
    let basic_week = name.starts_with("basic_week_");
    if strict && basic && !basic_week {
        return None;
    }
    let (date, rest) = match name {
        "date" | "year_month_day" => ("yyyy-MM-dd", ""),
        "year_month" => ("yyyy-MM", ""),
        "year" => ("yyyy", ""),
        "weekyear" => ("YYYY", ""),
        "weekyear_week" => ("YYYY-'W'ww", ""),
        "weekyear_week_day" => ("YYYY-'W'ww-e", ""),
        "basic_time" | "basic_time_no_millis" | "time" | "time_no_millis" => {
            ("", name.trim_start_matches("basic_"))
        }
        "basic_t_time" | "basic_t_time_no_millis" | "t_time" | "t_time_no_millis" => (
            "'T'",
            name.trim_start_matches("basic_").trim_start_matches("t_"),
        ),
        _ => {
            let prefixes = [
                ("basic_ordinal_date", "yyyyDDD"),
                ("basic_week_date", "YYYY'W'wwe"),
                ("basic_date", "yyyyMMdd"),
                ("ordinal_date", "yyyy-DDD"),
                ("week_date", "YYYY-'W'ww-e"),
                ("date", "yyyy-MM-dd"),
            ];
            match prefixes.iter().find(|(prefix, _)| name.starts_with(prefix)) {
                Some((prefix, date)) => (*date, name[prefix.len()..].trim_start_matches('_')),
                None => ("", name),
            }
        }
    };
    let time = match rest {
        "" => "",
        "time" if basic_week => "HHmmss.FX",
        "time_no_millis" if basic_week && !strict => "HHmmssX",
        "time" if basic => "HHmmss.FXXX",
        "time_no_millis" if basic => "HHmmssXXX",
        "time" => "HH:mm:ss.FXXX",
        "time_no_millis" => "HH:mm:ssXXX",
        "hour" => "HH",
        "hour_minute" => "HH:mm",
        "hour_minute_second" => "HH:mm:ss",
        "hour_minute_second_millis" => "HH:mm:ss.M3",
        "hour_minute_second_fraction" => "HH:mm:ss.F",
        _ => return None,
    };
    let separator = if date.is_empty() || time.is_empty() || date == "'T'" {
        ""
    } else {
        "'T'"
    };
    let time = time
        .replace('F', &FRACTION.to_string())
        .replace("M3", &MILLIS.to_string());
    Some(format!("{date}{separator}{time}"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Year,
    /// Year of the era, written `y`: the year 0 does not exist and there is no sign.
    YearOfEra,
    ShortYear,
    WeekYear,
    Month,
    MonthName,
    Day,
    DayOfYear,
    Week,
    Weekday,
    WeekdayName,
    Hour,
    Hour12,
    Minute,
    Second,
    Fraction,
    HalfDay,
    /// Quarter of the year as a number; it does not set a date field.
    Quarter,
    /// Quarter of the year as text: `Q1` with the prefix, `1` without.
    QuarterText {
        prefixed: bool,
    },
    Zone(Zone),
}

/// Accepted text of a UTC offset.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Zone {
    /// `Z`, `+hh`, `+hhmm` or `+hh:mm`.
    Any,
    /// Zone identifier: `Z`, `+hh:mm`, `UTC`, `GMT` or `UT` with an optional `+hh:mm`, or a region
    /// such as `America/New_York`.
    Id,
    /// Localized offset: `GMT`, or `GMT+h`, `GMT+hh`, `GMT+h:mm` and `GMT+hh:mm` when `full` is not
    /// set; `GMT` or `GMT+hh:mm` when it is.
    Localized { full: bool },
    /// `+hh` or `+hhmm`.
    Short { z: bool },
    /// `+hhmm`.
    Basic { z: bool },
    /// `+hh:mm`.
    Extended { z: bool },
}

enum Item {
    Literal(char),
    Part { part: Part, min: usize, max: usize },
    Optional(Vec<Item>),
}

/// How the fields of a pattern are read.
#[derive(Clone, Copy)]
struct Style {
    /// Pattern of a named format, whose offset may be written in any form.
    named: bool,
    /// Two-digit fields may have one digit.
    lenient: bool,
}

fn compile(pattern: &[char], pos: &mut usize, style: Style, nested: bool) -> Option<Vec<Item>> {
    let mut items = Vec::new();
    while let Some(&ch) = pattern.get(*pos) {
        *pos += 1;
        match ch {
            '\'' => {
                if pattern.get(*pos) == Some(&'\'') {
                    *pos += 1;
                    items.push(Item::Literal('\''));
                    continue;
                }
                loop {
                    let quoted = *pattern.get(*pos)?;
                    *pos += 1;
                    if quoted == '\'' {
                        if pattern.get(*pos) != Some(&'\'') {
                            break;
                        }
                        *pos += 1;
                    }
                    items.push(Item::Literal(quoted));
                }
            }
            '[' => items.push(Item::Optional(compile(pattern, pos, style, true)?)),
            ']' if nested => return Some(items),
            FRACTION | MILLIS => items.push(Item::Part {
                part: Part::Fraction,
                min: 1,
                max: if ch == MILLIS { 3 } else { 9 },
            }),
            _ if ch.is_ascii_alphabetic() => {
                let mut count = 1;
                while pattern.get(*pos) == Some(&ch) {
                    *pos += 1;
                    count += 1;
                }
                items.push(compile_part(ch, count, style)?);
            }
            _ => items.push(Item::Literal(ch)),
        }
    }
    Some(items)
}

fn compile_part(letter: char, count: usize, style: Style) -> Option<Item> {
    let part = match (letter, count) {
        ('y' | 'u', 2) => Part::ShortYear,
        ('y', _) if !style.named => Part::YearOfEra,
        ('y' | 'u', _) => Part::Year,
        ('Y', _) => Part::WeekYear,
        ('M' | 'L', 1 | 2) => Part::Month,
        ('M' | 'L', 3 | 4) => Part::MonthName,
        ('d', 1 | 2) => Part::Day,
        ('D', 1..=3) => Part::DayOfYear,
        ('w', 1 | 2) => Part::Week,
        ('e', 1) => Part::Weekday,
        ('E', 1..=4) => Part::WeekdayName,
        ('H', 1 | 2) => Part::Hour,
        ('h', 1 | 2) => Part::Hour12,
        ('m', 1 | 2) => Part::Minute,
        ('s', 1 | 2) => Part::Second,
        ('S', 1..=9) => Part::Fraction,
        ('a', 1) => Part::HalfDay,
        ('Q' | 'q', 1 | 2) => Part::Quarter,
        ('Q', 3 | 4) | ('q', 4) => Part::QuarterText { prefixed: true },
        ('Q', 5) | ('q', 3 | 5) => Part::QuarterText { prefixed: false },
        ('X', _) if style.named => Part::Zone(Zone::Any),
        ('z' | 'V', _) => Part::Zone(Zone::Id),
        ('O', 1) => Part::Zone(Zone::Localized { full: false }),
        ('O', _) | ('Z', 4) => Part::Zone(Zone::Localized { full: true }),
        ('X' | 'x', 1) => Part::Zone(Zone::Short { z: letter == 'X' }),
        ('X' | 'x', 2 | 4) => Part::Zone(Zone::Basic { z: letter == 'X' }),
        ('X' | 'x', _) => Part::Zone(Zone::Extended { z: letter == 'X' }),
        ('Z', 5) => Part::Zone(Zone::Extended { z: true }),
        ('Z', _) => Part::Zone(Zone::Basic { z: false }),
        _ => return None,
    };
    let (min, max) = match (part, count) {
        (Part::Year | Part::YearOfEra | Part::WeekYear, 1) => (1, 9),
        (Part::DayOfYear, 1) => (1, 3),
        (Part::Fraction, _) | (Part::Weekday, _) | (Part::Quarter, _) => (count, count),
        (_, 1) => (1, 2),
        (Part::Month | Part::Day | Part::Week | Part::Hour | Part::Minute | Part::Second, 2)
            if style.lenient =>
        {
            (1, 2)
        }
        _ => (count, count),
    };
    Some(Item::Part { part, min, max })
}

#[derive(Clone, Default)]
struct Fields {
    year: Option<i64>,
    week_year: Option<i64>,
    month: Option<u32>,
    day: Option<u32>,
    day_of_year: Option<u32>,
    week: Option<u32>,
    weekday: Option<u32>,
    hour: Option<u32>,
    hour12: Option<u32>,
    afternoon: bool,
    minute: Option<u32>,
    second: Option<u32>,
    nanos: Option<u32>,
    offset_ms: i64,
    /// Region of the text; its offset depends on the local date and time.
    region: Option<TimeZone>,
    /// Furthest position at which a field could not be read.
    failed_at: usize,
    /// Whether the text had an offset.
    zone_read: bool,
    /// Whether a script reads: English names, and numbers out of range stay.
    by_script: bool,
}

fn read_items(items: &[Item], input: &[u8], mut pos: usize, fields: &mut Fields) -> Option<usize> {
    for item in items {
        pos = match item {
            Item::Literal(ch) => {
                let mut buf = [0_u8; 4];
                let literal = ch.encode_utf8(&mut buf).as_bytes();
                if !input
                    .get(pos..)
                    .is_some_and(|rest| rest.starts_with(literal))
                {
                    fields.failed_at = fields.failed_at.max(pos);
                    return None;
                }
                pos + literal.len()
            }
            Item::Optional(inner) => {
                let mut attempt = fields.clone();
                match read_items(inner, input, pos, &mut attempt) {
                    Some(end) => {
                        *fields = attempt;
                        end
                    }
                    None => pos,
                }
            }
            Item::Part { part, min, max } => {
                let Some(end) = read_part(*part, *min, *max, input, pos, fields) else {
                    fields.failed_at = fields.failed_at.max(pos);
                    return None;
                };
                end
            }
        };
    }
    Some(pos)
}

/// Index of the name in `names` the input continues with, and the position after it.
fn read_name(names: &[&str], input: &[u8], pos: usize) -> Option<(u32, usize)> {
    let rest = input.get(pos..)?;
    names.iter().zip(1_u32..).find_map(|(name, index)| {
        rest.starts_with(name.as_bytes())
            .then_some((index, pos + name.len()))
    })
}

/// A zone read from the input: its offset when it is fixed, or the region whose offset depends on
/// the local date and time.
enum ReadZone {
    Offset(i64),
    Region(TimeZone),
}

/// Zone the input continues with, and the position after it.
fn read_zone(zone: Zone, input: &[u8], pos: usize) -> Option<(ReadZone, usize)> {
    let rest = input.get(pos..)?;
    match zone {
        Zone::Id => read_zone_id(input, pos),
        Zone::Localized { full } => {
            let after = rest.strip_prefix(b"GMT")?;
            let start = pos + 3;
            if after.first().is_none_or(|b| !matches!(b, b'+' | b'-')) {
                return Some((ReadZone::Offset(0), start));
            }
            let sign = if after[0] == b'-' { -1 } else { 1 };
            let digits = |at: usize| -> Option<(i64, usize)> {
                let two = input
                    .get(at..at + 2)
                    .filter(|d| d.iter().all(u8::is_ascii_digit));
                if let Some(two) = two {
                    return Some((
                        i64::from(two[0] - b'0') * 10 + i64::from(two[1] - b'0'),
                        at + 2,
                    ));
                }
                if full {
                    return None;
                }
                let one = input.get(at).filter(|d| d.is_ascii_digit())?;
                Some((i64::from(one - b'0'), at + 1))
            };
            let (hours, mut end) = digits(start + 1)?;
            let mut minutes = 0;
            if input.get(end) == Some(&b':') {
                let m = input
                    .get(end + 1..end + 3)
                    .filter(|d| d.iter().all(u8::is_ascii_digit))?;
                minutes = i64::from(m[0] - b'0') * 10 + i64::from(m[1] - b'0');
                end += 3;
            } else if full {
                return None;
            }
            if hours > 18 || minutes > 59 || (hours == 18 && minutes != 0) {
                return None;
            }
            Some((
                ReadZone::Offset(sign * (hours * 3_600_000 + minutes * 60_000)),
                end,
            ))
        }
        _ => {
            let (offset_ms, end) = parse_timezone(input, pos)?;
            let accepted = match (zone, end - pos) {
                (Zone::Any | Zone::Id | Zone::Localized { .. }, _) => true,
                (Zone::Short { z } | Zone::Basic { z } | Zone::Extended { z }, 1) => z,
                (Zone::Short { .. }, len) => matches!(len, 3 | 5),
                (Zone::Basic { .. }, len) => len == 5,
                (Zone::Extended { .. }, len) => len == 6,
            };
            accepted.then_some((ReadZone::Offset(offset_ms), end))
        }
    }
}

/// `Z`, `+hh:mm`, `UTC`, `GMT` or `UT` with an optional `+hh:mm`, or a region identifier.
fn read_zone_id(input: &[u8], pos: usize) -> Option<(ReadZone, usize)> {
    let rest = input.get(pos..)?;
    let colon_offset = |at: usize| {
        parse_timezone(input, at).filter(|&(_, end)| end - at == 6 && input[at + 3] == b':')
    };
    if rest.first() == Some(&b'Z') {
        return Some((ReadZone::Offset(0), pos + 1));
    }
    if let Some((offset_ms, end)) = colon_offset(pos) {
        return Some((ReadZone::Offset(offset_ms), end));
    }
    for prefix in [&b"UTC"[..], b"GMT", b"UT"] {
        if rest.starts_with(prefix) {
            let after = pos + prefix.len();
            return Some(match colon_offset(after) {
                Some((offset_ms, end)) if matches!(input[after], b'+' | b'-') => {
                    (ReadZone::Offset(offset_ms), end)
                }
                _ => (ReadZone::Offset(0), after),
            });
        }
    }
    // A region identifier is the longest known one of the identifier characters that follow.
    let run = rest
        .iter()
        .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'_' | b'+' | b'-'))
        .count();
    (1..=run).rev().find_map(|len| {
        let name = core::str::from_utf8(&rest[..len]).ok()?;
        let tz = TimeZone::get(name).ok()?;
        (tz.iana_name() == Some(name)).then_some((ReadZone::Region(tz), pos + len))
    })
}

fn read_part(
    part: Part,
    min: usize,
    max: usize,
    input: &[u8],
    pos: usize,
    fields: &mut Fields,
) -> Option<usize> {
    match part {
        Part::MonthName => {
            let names = if fields.by_script && min == 4 {
                &FULL_MONTHS
            } else {
                &MONTHS
            };
            let (month, end) = read_name(names, input, pos)?;
            fields.month = Some(month);
            return Some(end);
        }
        Part::WeekdayName => {
            let names = if fields.by_script && min == 4 {
                &FULL_WEEKDAYS
            } else {
                &WEEKDAYS
            };
            let (weekday, end) = read_name(names, input, pos)?;
            if fields.by_script {
                fields.weekday = Some(weekday);
            }
            return Some(end);
        }
        Part::HalfDay => {
            let marker = input.get(pos..pos + 2)?;
            fields.afternoon = marker == b"PM";
            return (fields.afternoon || marker == b"AM").then_some(pos + 2);
        }
        Part::QuarterText { prefixed } => {
            let at = if prefixed {
                (input.get(pos) == Some(&b'Q')).then_some(pos + 1)?
            } else {
                pos
            };
            return matches!(input.get(at), Some(b'1'..=b'4')).then_some(at + 1);
        }
        Part::Zone(zone) => {
            let (read, end) = read_zone(zone, input, pos)?;
            match read {
                ReadZone::Offset(offset_ms) => {
                    fields.offset_ms = offset_ms;
                    fields.zone_read = true;
                    fields.region = None;
                }
                ReadZone::Region(tz) => fields.region = Some(tz),
            }
            return Some(end);
        }
        _ => {}
    }
    // The proleptic year may carry a minus sign.
    let negative = part == Part::Year && input.get(pos) == Some(&b'-');
    let start = pos + usize::from(negative);
    let mut end = start;
    let mut value = 0_u32;
    while end - start < max
        && let Some(digit) = input.get(end).filter(|b| b.is_ascii_digit())
    {
        value = value * 10 + u32::from(digit - b'0');
        end += 1;
    }
    if end - start < min {
        return None;
    }
    let loose = fields.by_script;
    let within = |limit: u32| (loose || value <= limit).then_some(Some(value));
    match part {
        Part::Year => {
            let year = i64::from(value);
            fields.year = Some(if negative { -year } else { year });
        }
        Part::YearOfEra => {
            if value == 0 {
                return None;
            }
            fields.year = Some(i64::from(value));
        }
        Part::ShortYear => fields.year = Some(2_000 + i64::from(value)),
        Part::WeekYear => fields.week_year = Some(i64::from(value)),
        Part::Month => fields.month = within(12)?,
        Part::Day => fields.day = within(31)?,
        Part::DayOfYear => fields.day_of_year = within(366)?,
        Part::Week => fields.week = within(53)?,
        Part::Weekday => fields.weekday = within(7)?,
        Part::Hour => fields.hour = within(23)?,
        Part::Hour12 => fields.hour12 = within(12)?,
        Part::Minute => fields.minute = within(59)?,
        Part::Second => fields.second = within(59)?,
        Part::Quarter => {
            if !(1..=4).contains(&value) {
                return None;
            }
        }
        Part::Fraction => {
            fields.nanos = Some(value * 10_u32.pow(u32::try_from(9 - (end - pos)).ok()?));
        }
        Part::MonthName
        | Part::WeekdayName
        | Part::HalfDay
        | Part::QuarterText { .. }
        | Part::Zone(_) => {
            return None;
        }
    }
    Some(end)
}

impl Fields {
    fn epoch_day(&self) -> Option<i64> {
        if let Some(year) = self.week_year {
            let (week, weekday) = (self.week.unwrap_or(1), self.weekday.unwrap_or(1));
            if week == 0 || weekday == 0 {
                return None;
            }
            // 4 January is always in the first ISO week; day 0 of the epoch was a Thursday.
            let january_4 = days_from_civil(year, 1, 4);
            let first_monday = january_4 - (january_4 + 3).rem_euclid(7);
            return Some(first_monday + i64::from(week - 1) * 7 + i64::from(weekday - 1));
        }
        let year = self.year.unwrap_or(1970);
        if let Some(day) = self.day_of_year {
            let length = if is_leap_year(year) { 366 } else { 365 };
            return (1..=length)
                .contains(&day)
                .then(|| days_from_civil(year, 1, 1) + i64::from(day - 1));
        }
        let (month, day) = (self.month.unwrap_or(1), self.day.unwrap_or(1));
        ((1..=12).contains(&month) && day >= 1 && day <= days_in_month(year, month))
            .then(|| days_from_civil(year, month, day))
    }

    fn bounds(&self) -> Option<(i128, i128)> {
        let hour = match (self.hour, self.hour12) {
            (None, Some(0)) => return None,
            (None, Some(hour)) => Some(hour % 12 + if self.afternoon { 12 } else { 0 }),
            (hour, _) => hour,
        };
        let day_ns = i128::from(self.epoch_day()?) * 86_400 * NS_PER_SECOND;
        let point = |hour_default: u32, minute_default: u32, nanos_default: u32| {
            let seconds = i128::from(hour.unwrap_or(hour_default)) * 3_600
                + i128::from(self.minute.unwrap_or(minute_default)) * 60
                + i128::from(self.second.unwrap_or(minute_default));
            let local =
                day_ns + seconds * NS_PER_SECOND + i128::from(self.nanos.unwrap_or(nanos_default));
            let offset_ms = match &self.region {
                Some(tz) => region_offset_ms(tz, local)?,
                None => self.offset_ms,
            };
            Some(local - i128::from(offset_ms) * NS_PER_MS)
        };
        Some((point(0, 0, 0)?, point(23, 59, 999_999_999)?))
    }
}

/// A time zone named by a `time_zone` parameter, read like Java's `ZoneId.of`: `Z`, an offset such
/// as `+03`, `+0330` or `+03:30:15`, `UTC`, `GMT` or `UT` alone or followed by an offset, or a
/// region identifier in its exact case.
#[derive(Debug, Clone)]
pub struct LocalZone(TimeZone);

impl LocalZone {
    /// Reads `id`; `None` when it names no zone.
    #[must_use]
    pub fn parse(id: &str) -> Option<Self> {
        java_zone_id(id).map(Self)
    }

    /// The instant, in epoch milliseconds, of the wall clock time `local_ms` (milliseconds since
    /// the epoch as if the zone were UTC). A time in a gap moves forward and a time that exists
    /// twice is the earlier one.
    #[must_use]
    pub fn local_to_utc_millis(&self, local_ms: i64) -> i64 {
        let local_ns = i128::from(local_ms) * NS_PER_MS;
        region_offset_ms(&self.0, local_ns).map_or(local_ms, |offset| local_ms - offset)
    }
}

/// The zone of a Java zone identifier, see [`LocalZone`].
#[must_use]
pub fn java_zone_id(id: &str) -> Option<TimeZone> {
    use jiff::tz::Offset;
    let offset_zone = |text: &str| -> Option<TimeZone> {
        let bytes = text.as_bytes();
        let sign: i32 = match bytes.first()? {
            b'+' => 1,
            b'-' => -1,
            _ => return None,
        };
        let digits = |range: core::ops::Range<usize>| -> Option<i32> {
            let part = text.get(range)?;
            (part.bytes().all(|b| b.is_ascii_digit())).then(|| part.parse().ok())?
        };
        let (h, m, sec) = match bytes.len() {
            2 => (digits(1..2)?, 0, 0),
            3 => (digits(1..3)?, 0, 0),
            5 => (digits(1..3)?, digits(3..5)?, 0),
            6 if bytes[3] == b':' => (digits(1..3)?, digits(4..6)?, 0),
            7 => (digits(1..3)?, digits(3..5)?, digits(5..7)?),
            9 if bytes[3] == b':' && bytes[6] == b':' => {
                (digits(1..3)?, digits(4..6)?, digits(7..9)?)
            }
            _ => return None,
        };
        if h > 18 || m > 59 || sec > 59 || h * 3600 + m * 60 + sec > 18 * 3600 {
            return None;
        }
        let offset = Offset::from_seconds(sign * (h * 3600 + m * 60 + sec)).ok()?;
        Some(TimeZone::fixed(offset))
    };
    if id == "Z" || id == "UTC" || id == "GMT" || id == "UT" {
        return Some(TimeZone::UTC);
    }
    if id.starts_with(['+', '-']) {
        return offset_zone(id);
    }
    for prefix in ["UTC", "GMT", "UT"] {
        if let Some(rest) = id.strip_prefix(prefix)
            && rest.starts_with(['+', '-'])
        {
            return offset_zone(rest);
        }
    }
    if matches!(id, "EST" | "MST" | "HST") {
        return None;
    }
    let tz = TimeZone::get(id).ok()?;
    (tz.iana_name() == Some(id)).then_some(tz)
}

/// Offset of `tz` at the local date and time of `local_ns` (nanoseconds since the epoch day 0 as
/// if the zone were UTC). A time that does not exist takes the offset before the gap, and a time
/// that exists twice the earlier one, like the Java date reader.
fn region_offset_ms(tz: &TimeZone, local_ns: i128) -> Option<i64> {
    let local_seconds = i64::try_from(local_ns.div_euclid(NS_PER_SECOND)).ok()?;
    let civil = TimeZone::UTC.to_datetime(Timestamp::from_second(local_seconds).ok()?);
    let instant = tz.to_ambiguous_timestamp(civil).compatible().ok()?;
    Some((local_seconds - instant.as_second()) * 1_000)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn millis(input: &str, format: &str) -> Option<(i64, i64)> {
        let (lo, hi) = parse_date_format_bounds(input, format)?;
        let ms = |ns: i128| i64::try_from(ns.div_euclid(NS_PER_MS)).unwrap();
        Some((ms(lo), ms(hi)))
    }

    /// Epoch milliseconds recorded from OpenSearch 3.10.1 for the same mapping and value.
    #[test]
    fn formats_read_the_same_instant_as_opensearch() {
        for (format, input, expected) in [
            ("basic_date", "20210203", 1_612_310_400_000),
            ("basic_date_time", "20210203T101112.123Z", 1_612_347_072_123),
            (
                "basic_date_time_no_millis",
                "20210203T101112+0300",
                1_612_336_272_000,
            ),
            ("basic_ordinal_date", "2021034", 1_612_310_400_000),
            ("basic_t_time", "T101112.123Z", 36_672_123),
            ("basic_week_date", "2021W053", 1_612_310_400_000),
            ("ordinal_date", "2021-034", 1_612_310_400_000),
            ("date", "2021-2-3", 1_612_310_400_000),
            ("strict_date", "2021-02-03", 1_612_310_400_000),
            ("date_hour", "2021-02-03T10", 1_612_346_400_000),
            (
                "date_hour_minute_second_millis",
                "2021-02-03T10:11:12.123",
                1_612_347_072_123,
            ),
            (
                "strict_date_time_no_millis",
                "2021-02-03T10:11:12+03:00",
                1_612_336_272_000,
            ),
            ("hour_minute", "10:11", 36_660_000),
            ("time", "10:11:12.123Z", 36_672_123),
            ("weekyear", "2021", 1_609_718_400_000),
            ("weekyear_week", "2021-W05", 1_612_137_600_000),
            ("week_date", "2021-W05-3", 1_612_310_400_000),
            (
                "dd/MMM/yyyy:HH:mm:ss Z",
                "03/Feb/2021:10:11:12 +0300",
                1_612_336_272_000,
            ),
            (
                "EEE, dd MMM yyyy HH:mm:ss zzz",
                "Wed, 03 Feb 2021 10:11:12 GMT",
                1_612_347_072_000,
            ),
            (
                "EEE MMM dd HH:mm:ss Z yyyy",
                "Wed Feb 03 10:11:12 +0000 2021",
                1_612_347_072_000,
            ),
            (
                "yyyy-MM-dd'T'HH:mm:ssXXX",
                "2021-02-03T10:11:12+03:00",
                1_612_336_272_000,
            ),
            (
                "yyyy-MM-dd'T'HH:mm:ss.SSSSSS",
                "2021-02-03T10:11:12.123456",
                1_612_347_072_123,
            ),
            ("yy-MM-dd", "21-02-03", 1_612_310_400_000),
            ("yyyy-MM-dd[ HH:mm]", "2021-02-03 10:11", 1_612_347_060_000),
            ("yyyy-MM-dd[ HH:mm]", "2021-02-03", 1_612_310_400_000),
            ("d.M.yyyy", "3.2.2021", 1_612_310_400_000),
            (
                "dd-MM-yyyy hh:mm a",
                "03-02-2021 10:11 PM",
                1_612_390_260_000,
            ),
            ("yyyyMMddHHmmssSSS", "20210203101112123", 1_612_347_072_123),
            ("yyyy-DDD", "2021-034", 1_612_310_400_000),
            ("epoch_second", "1612310400", 1_612_310_400_000),
            ("epoch_second", "1612310400.5", 1_612_310_400_500),
            ("epoch_second", "-1.25", -750),
            (
                "yyyy-MM-dd HH:mm Z",
                "2021-02-03 10:11 +0300",
                1_612_336_260_000,
            ),
            (
                "yyyy-MM-dd HH:mm z",
                "2021-02-03 10:11 GMT",
                1_612_347_060_000,
            ),
            ("date_time", "2021-02-03T10:11:12.123+03", 1_612_336_272_123),
            ("MMMM d, yyyy", "Feb 3, 2021", 1_612_310_400_000),
        ] {
            assert_eq!(
                millis(input, format).map(|b| b.0),
                Some(expected),
                "{format}"
            );
        }
    }

    /// Texts recorded from OpenSearch 3.10.1 (`max` aggregation and `docvalue_fields`).
    #[test]
    fn formats_print_like_opensearch() {
        let morning = 1_612_347_072_123;
        for (format, ms, expected) in [
            ("basic_date", morning, "20210203"),
            ("basic_date_time", morning, "20210203T101112.123Z"),
            ("basic_date_time_no_millis", morning, "20210203T101112Z"),
            ("basic_ordinal_date", morning, "2021034"),
            ("ordinal_date", morning, "2021-034"),
            ("strict_date", morning, "2021-02-03"),
            ("date_hour", morning, "2021-02-03T10"),
            (
                "date_hour_minute_second_millis",
                morning,
                "2021-02-03T10:11:12.123",
            ),
            (
                "strict_date_time_no_millis",
                morning,
                "2021-02-03T10:11:12Z",
            ),
            ("hour_minute", morning, "10:11"),
            ("year", morning, "2021"),
            ("weekyear_week", morning, "2021-W05"),
            ("basic_week_date", morning, "2021W053"),
            ("t_time", morning, "T10:11:12.123Z"),
            (
                "dd/MMM/yyyy:HH:mm:ss Z",
                morning,
                "03/Feb/2021:10:11:12 +0000",
            ),
            (
                "EEE, dd MMM yyyy HH:mm:ss zzz",
                morning,
                "Wed, 03 Feb 2021 10:11:12 Z",
            ),
            ("yyyy-MM-dd'T'HH:mm:ssXXX", morning, "2021-02-03T10:11:12Z"),
            ("yy-MM-dd", morning, "21-02-03"),
            ("yyyy-MM-dd[ HH:mm]", morning, "2021-02-03 10:11"),
            ("d.M.yyyy", morning, "3.2.2021"),
            (
                "dd-MM-yyyy hh:mm a",
                1_612_390_260_000,
                "03-02-2021 10:11 PM",
            ),
            ("MM/yyyy||epoch_millis", morning, "02/2021"),
            ("epoch_second", morning, "1612347072.123"),
            ("epoch_second", 1_612_347_072_000, "1612347072"),
            ("MMMM d, yyyy EEEE", morning, "Feb 3, 2021 Wed"),
            ("Q G A", morning, "1 CE 36672123"),
        ] {
            assert_eq!(
                format_epoch_millis_at_offset(ms, 0, format).as_deref(),
                Some(expected),
                "{format}"
            );
        }
        assert_eq!(
            format_epoch_millis_at_offset(morning, 10_800, "basic_date_time").as_deref(),
            Some("20210203T131112.123+03:00")
        );
        assert_eq!(
            format_epoch_millis_at_offset(morning, 10_800, "basic_week_date_time").as_deref(),
            Some("2021W053T131112.123+03")
        );
        assert_eq!(
            format_epoch_millis_at_offset(morning, 86_000, "basic_date").as_deref(),
            Some("20210203")
        );
        assert_eq!(
            format_epoch_nanos_at_offset(
                i128::from(morning) * NS_PER_MS + 456_789,
                0,
                "yyyy-MM-dd HH:mm:ss.SSSSSS"
            )
            .as_deref(),
            Some("2021-02-03 10:11:12.123456")
        );
        assert_eq!(
            format_epoch_millis_at_offset(morning, 0, "strict_date_optional_time"),
            None
        );
    }

    #[test]
    fn missing_time_fields_open_the_upper_bound() {
        let day = 86_400_000;
        let first = 1_612_137_600_000;
        for (format, input, lo, hi) in [
            ("yyyy-MM", "2021-02", first, first + day - 1),
            ("MM/yyyy", "02/2021", first, first + day - 1),
            (
                "yyyy-MM-dd HH",
                "2021-02-01 10",
                first + 36_000_000,
                first + 39_599_999,
            ),
            ("epoch_millis", "42", 42, 42),
            ("yyyy/MM/dd||yyyy/MM", "2021/02", first, first + day - 1),
        ] {
            assert_eq!(millis(input, format), Some((lo, hi)), "{format}");
        }
    }

    #[test]
    fn unreadable_text_and_unknown_formats_are_rejected() {
        for (format, input) in [
            ("yyyy-MM-dd", "2021-02-30"),
            ("yyyy-MM-dd", "2021-02-03T10"),
            ("strict_date", "2021-2-3"),
            ("yyyy-MM-dd", "2021-2-3"),
            ("basic_date", "2021-02-03"),
            ("no_such_format", "2021"),
            ("yyyy-'MM", "2021-02"),
            ("HH:mm", "24:00"),
            ("MMMM d, yyyy", "February 3, 2021"),
            ("MMM d, yyyy", "feb 3, 2021"),
            ("h a", "3 pm"),
            ("yyyy-MM-dd'T'HH:mmZ", "2021-02-03T10:11Z"),
            ("yyyy-MM-dd'T'HH:mmZ", "2021-02-03T10:11+03:00"),
            ("yyyy-MM-dd'T'HH:mmXXX", "2021-02-03T10:11+0300"),
            ("yyyy-MM-dd'T'HH:mmX", "2021-02-03T10:11+03:00"),
            ("strict_basic_date", "20210203"),
            (
                "date_hour_minute_second_millis",
                "2021-02-03T10:11:12.123456",
            ),
        ] {
            assert_eq!(millis(input, format), None, "{format} {input}");
        }
    }
}

#[cfg(test)]
mod zone_tests {
    use super::*;

    /// Start of the minute that `input` names; the formats here have no seconds, so the bounds
    /// cover that whole minute.
    fn millis(input: &str, format: &str) -> Option<i64> {
        let (lo, hi) = parse_date_format_bounds(input, format)?;
        assert_eq!(hi - lo, 60 * NS_PER_SECOND - 1, "{input} with {format}");
        i64::try_from(lo / NS_PER_MS).ok()
    }

    /// Instants of range bounds with a `time_zone` recorded from OpenSearch 3.10.1: the wall clock
    /// time as if UTC, and the instant it names in the zone.
    #[test]
    #[cfg_attr(miri, ignore = "needs the system time zone database")]
    fn time_zone_parameters_shift_wall_clock_times() {
        for (id, local, instant) in [
            ("America/New_York", 1_615_689_000_000, 1_615_707_000_000),
            ("America/New_York", 1_636_248_600_000, 1_636_263_000_000),
            ("America/New_York", 1_615_685_400_000, 1_615_703_400_000),
            ("Europe/Istanbul", 1_625_307_060_000, 1_625_296_260_000),
            ("GMT+3", 1_612_347_060_000, 1_612_336_260_000),
            ("UTC-5", 1_612_318_260_000, 1_612_336_260_000),
            ("Etc/GMT+5", 1_625_278_260_000, 1_625_296_260_000),
            ("Australia/Lord_Howe", 1_612_375_860_000, 1_612_336_260_000),
            ("+0300", 1_612_347_060_000, 1_612_336_260_000),
            ("+3", 1_612_347_060_000, 1_612_336_260_000),
        ] {
            let zone = LocalZone::parse(id).unwrap_or_else(|| panic!("{id}"));
            assert_eq!(zone.local_to_utc_millis(local), instant, "{id}");
        }
        for id in [
            "EST",
            "utc",
            "europe/paris",
            "GMT+19:00",
            "UTC+",
            "+03:0",
            "Nowhere/City",
        ] {
            assert!(LocalZone::parse(id).is_none(), "{id}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "needs the system time zone database")]
    fn region_zones_are_read_with_daylight_saving_time() {
        let z = "yyyy-MM-dd HH:mm z";
        for (input, expected) in [
            ("2021-02-03 10:11 America/New_York", 1_612_365_060_000),
            ("2021-07-03 10:11 America/New_York", 1_625_321_460_000),
            ("2021-02-03 10:11 Europe/Istanbul", 1_612_336_260_000),
            ("2021-02-03 10:11 Asia/Kolkata", 1_612_327_260_000),
            (
                "2021-07-03 10:11 America/Argentina/Buenos_Aires",
                1_625_317_860_000,
            ),
            // The hour that does not exist moves on, the one that exists twice is the earlier.
            ("2021-03-14 02:30 America/New_York", 1_615_707_000_000),
            ("2021-11-07 01:30 America/New_York", 1_636_263_000_000),
            ("2021-02-03 10:11 UTC", 1_612_347_060_000),
            ("2021-02-03 10:11 GMT", 1_612_347_060_000),
            ("2021-02-03 10:11 Z", 1_612_347_060_000),
            ("2021-02-03 10:11 +03:00", 1_612_336_260_000),
            ("2021-02-03 10:11 GMT+03:00", 1_612_336_260_000),
            ("2021-07-03 10:11 UTC+03:00", 1_625_296_260_000),
            ("2021-07-03 10:11 GMT-05:30", 1_625_326_860_000),
        ] {
            assert_eq!(millis(input, z), Some(expected), "{input}");
        }
        for input in [
            "2021-02-03 10:11 GMT+3",
            "2021-02-03 10:11 +0300",
            "2021-02-03 10:11 +03",
            "2021-02-03 10:11 utc",
            "2021-02-03 10:11 America/new_york",
            "2021-02-03 10:11 Europe/Nowhere",
            "2021-02-03 10:11 America/New_York ",
        ] {
            assert_eq!(millis(input, z), None, "{input}");
        }
        assert_eq!(
            millis("2021-07-03 10:11 America/New_York", "yyyy-MM-dd HH:mm VV"),
            Some(1_625_321_460_000)
        );
        assert_eq!(
            millis("2021-07-03 10:11 +0300", "yyyy-MM-dd HH:mm VV"),
            None
        );
    }

    #[test]
    fn localized_offsets_are_read() {
        let short = "yyyy-MM-dd HH:mm O";
        for (input, expected) in [
            ("2021-02-03 10:11 GMT+3", 1_612_336_260_000),
            ("2021-02-03 10:11 GMT+03:00", 1_612_336_260_000),
            ("2021-02-03 10:11 GMT+03:30", 1_612_334_460_000),
            ("2021-02-03 10:11 GMT+3:30", 1_612_334_460_000),
            ("2021-02-03 10:11 GMT+03", 1_612_336_260_000),
            ("2021-02-03 10:11 GMT-5", 1_612_365_060_000),
            ("2021-02-03 10:11 GMT", 1_612_347_060_000),
        ] {
            assert_eq!(millis(input, short), Some(expected), "{input}");
        }
        for input in [
            "2021-02-03 10:11 UTC+3",
            "2021-02-03 10:11 +03:00",
            "2021-02-03 10:11 GMT+19",
            "2021-02-03 10:11 gmt+3",
            "2021-02-03 10:11 GMT+0300",
        ] {
            assert_eq!(millis(input, short), None, "{input}");
        }
        for format in ["yyyy-MM-dd HH:mm OOOO", "yyyy-MM-dd HH:mm ZZZZ"] {
            assert_eq!(
                millis("2021-02-03 10:11 GMT+03:00", format),
                Some(1_612_336_260_000)
            );
            assert_eq!(
                millis("2021-02-03 10:11 GMT", format),
                Some(1_612_347_060_000)
            );
            assert_eq!(millis("2021-02-03 10:11 GMT+3", format), None);
            assert_eq!(millis("2021-02-03 10:11 GMT-5", format), None);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "needs the system time zone database")]
    fn region_zones_print_their_name_and_offset() {
        let winter = 1_612_347_072_123;
        let summer = 1_625_307_072_123;
        let new_york = TimeZone::get("America/New_York").unwrap();
        let lord_howe = TimeZone::get("Australia/Lord_Howe").unwrap();
        let istanbul = TimeZone::get("Europe/Istanbul").unwrap();
        let fixed = TimeZone::fixed(jiff::tz::offset(3));
        for (tz, ms, pattern, expected) in [
            (&new_york, winter, "VV", "America/New_York"),
            (&new_york, summer, "VV", "America/New_York"),
            (&new_york, winter, "z", "GMT-05:00"),
            (&new_york, summer, "z", "GMT-04:00"),
            (&new_york, winter, "zzzz", "New York (+0)"),
            (&new_york, summer, "zzzz", "New York (+1)"),
            (&new_york, winter, "O", "GMT-5"),
            (&new_york, summer, "OOOO", "GMT-04:00"),
            (&new_york, summer, "XXX", "-04:00"),
            (&new_york, summer, "Z", "-0400"),
            (&lord_howe, winter, "z", "GMT+11:00"),
            (&lord_howe, summer, "z", "GMT+10:30"),
            (
                &istanbul,
                winter,
                "VV zzzz",
                "Europe/Istanbul Istanbul (+0)",
            ),
            (&TimeZone::UTC, winter, "VV", "Z"),
            (&TimeZone::UTC, winter, "z", "Z"),
            (&TimeZone::UTC, winter, "zzzz", "Z"),
            (&TimeZone::UTC, winter, "O", "GMT"),
            (&fixed, winter, "VV", "+03:00"),
            (&fixed, winter, "z", "+03:00"),
            (&fixed, winter, "O", "GMT+3"),
        ] {
            let format = format!("yyyy-MM-dd HH:mm {pattern}");
            let printed = format_epoch_millis_in_zone(ms, tz, &format).unwrap();
            assert!(printed.ends_with(expected), "{pattern}: {printed}");
        }
        assert_eq!(
            format_epoch_millis_in_zone(summer, &new_york, "yyyy-MM-dd HH:mm VV").as_deref(),
            Some("2021-07-03 06:11 America/New_York")
        );
    }
}

#[cfg(test)]
mod format_name_tests {
    use super::*;

    const MARCH_2021: i64 = 1_615_075_200_000;

    #[test]
    fn leading_eight_and_camel_case_names_read_like_the_plain_format() {
        assert_eq!(
            parse_date_format_bounds("2021", "8yyyy"),
            parse_date_format_bounds("2021", "yyyy")
        );
        assert!(parse_date_format_bounds("2021-03-07", "dateOptionalTime").is_some());
        assert!(parse_date_format_bounds("2021-03-07", "strictDateOptionalTime").is_some());
        assert_eq!(
            format_epoch_millis_at_offset(MARCH_2021, 0, "8yyyy").as_deref(),
            Some("2021")
        );
        assert_eq!(
            format_epoch_millis_at_offset(MARCH_2021, 0, "basicDate").as_deref(),
            Some("20210307")
        );
    }

    #[test]
    fn lenient_optional_time_pads_short_parts() {
        assert!(parse_date_format_bounds("21-3-7", "date_optional_time").is_some());
        assert!(parse_date_format_bounds("21-3-7", "strict_date_optional_time").is_none());
    }

    #[test]
    fn year_of_era_refuses_year_zero_and_proleptic_year_allows_it() {
        assert!(parse_date_format_bounds("0000-01-01", "yyyy-MM-dd").is_none());
        assert!(parse_date_format_bounds("-0001-01-01", "uuuu-MM-dd").is_some());
    }

    #[test]
    fn several_parser_formats_fail_with_the_enclosed_parsers_text() {
        assert!(has_several_parsers("epoch_millis"));
        assert!(!has_several_parsers("yyyy"));
        assert!(date_text_failure("x", "epoch_millis").contains("all enclosed parsers"));
    }

    #[test]
    fn quarters_print_like_the_root_locale() {
        let print = |pattern: &str| {
            format_epoch_millis_at_offset(MARCH_2021, 0, pattern).unwrap_or_default()
        };
        assert_eq!(print("yyyyQ"), "20211");
        assert_eq!(print("yyyyQQ"), "202101");
        assert_eq!(print("yyyyQQQ"), "2021Q1");
        assert_eq!(print("yyyyQQQQ"), "2021Q1");
        assert_eq!(print("yyyyQQQQQ"), "20211");
        assert_eq!(print("yyyyqqq"), "20211");
        assert_eq!(print("yyyyqqqq"), "2021Q1");
    }

    #[test]
    fn quarter_text_is_read_and_a_bare_year_is_not() {
        assert!(parse_date_format_bounds("2021Q3", "yyyyqqqq").is_some());
        assert!(parse_date_format_bounds("2021", "yyyyqqqq").is_none());
        assert!(parse_date_format_bounds("2021Q5", "yyyyQQQ").is_none());
        assert!(is_readable_date_format("yyyyqqqq"));
    }

    #[test]
    fn an_optional_section_without_its_end_closes_at_the_end() {
        assert!(parse_date_format_bounds("2021-03-07", "yyyy-MM-dd[").is_some());
        assert!(parse_date_format_bounds("2021", "yyyy-MM-dd[").is_none());
        assert!(is_readable_date_format("yyyy-MM-dd["));
    }

    #[test]
    fn the_reason_of_a_refused_text_names_the_index() {
        assert_eq!(
            date_text_failure("x", "yyyy-MM-dd"),
            "Text 'x' could not be parsed at index 0"
        );
        assert_eq!(
            date_text_failure("2021-1-1", "yyyy-MM-dd"),
            "Text '2021-1-1' could not be parsed at index 5"
        );
        assert_eq!(
            date_text_failure("2021-03-07x", "yyyy-MM-dd"),
            "Text '2021-03-07x' could not be parsed, unparsed text found at index 10"
        );
        assert_eq!(
            date_text_failure("x", "strict_date_optional_time||epoch_millis"),
            "Failed to parse with all enclosed parsers"
        );
    }
}
