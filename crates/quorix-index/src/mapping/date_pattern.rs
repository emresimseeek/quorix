//! Reader and printer for mapped and requested date formats: named OpenSearch formats and Java date
//! patterns.

use core::fmt::Write as _;

use super::date::{
    days_from_civil, days_in_month, is_leap_year, parse_date_literal_bounds, parse_timezone,
};
use crate::star_tree::format::civil_from_days;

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

/// Inclusive epoch-nanosecond bounds of `input` read with the first matching alternative of
/// `format` (`||`-separated).
///
/// The bounds differ only by the time-of-day fields the format does not contain: a missing month
/// or day is the first one, a missing hour, minute, second or fraction covers its whole range.
/// Returns `None` when no alternative reads the whole text or when a format is not supported.
#[must_use]
pub fn parse_date_format_bounds(input: &str, format: &str) -> Option<(i128, i128)> {
    format
        .split("||")
        .find_map(|alternative| single_format_bounds(input.trim(), alternative.trim()))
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

/// Whether every alternative of `format` is one this reader understands.
#[must_use]
pub fn is_readable_date_format(format: &str) -> bool {
    format.split("||").all(|alternative| {
        let alternative = alternative.trim();
        if SPECIAL_FORMATS.contains(&alternative) {
            return true;
        }
        let (strict, base) = match alternative.strip_prefix("strict_") {
            Some(rest) => (true, rest),
            None => (false, alternative),
        };
        if named_pattern(base, strict).is_some() {
            return true;
        }
        if strict {
            return false;
        }
        let pattern: Vec<char> = alternative.chars().collect();
        let style = Style {
            named: false,
            lenient: false,
        };
        compile(&pattern, &mut 0, style, false).is_some()
    })
}

fn single_format_bounds(input: &str, format: &str) -> Option<(i128, i128)> {
    match format {
        "epoch_millis" => epoch_bounds(input, 6),
        "epoch_second" => epoch_bounds(input, 9),
        "strict_date_optional_time"
        | "date_optional_time"
        | "strict_date_optional_time_nanos"
        | "iso8601"
        | "rfc3339_lenient" => {
            let digits_only = input.bytes().all(|b| b.is_ascii_digit());
            if (digits_only && input.len() != 4) || input.starts_with('-') {
                None
            } else {
                parse_date_literal_bounds(input)
            }
        }
        _ => pattern_bounds(input, format),
    }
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
    let format = format.split("||").next().unwrap_or(format).trim();
    let is_name = format.contains('_')
        && format
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    let (strict, base) = match format.strip_prefix("strict_") {
        Some(rest) => (true, rest),
        None => (false, format),
    };
    // `basic_date` always prints the UTC day.
    let offset_seconds = if format == "basic_date" {
        0
    } else {
        offset_seconds
    };
    let pattern = match format {
        ""
        | "strict_date_optional_time"
        | "date_optional_time"
        | "strict_date_optional_time_nanos"
        | "iso8601" => return None,
        "epoch_millis" => return Some(epoch_text(ns, 6)),
        "epoch_second" => return Some(epoch_text(ns, 9)),
        _ => match named_pattern(base, strict) {
            Some(pattern) => pattern,
            None if is_name => return None,
            None => format.to_owned(),
        },
    };
    Some(Printer::new(ns, offset_seconds).print(&pattern))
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

/// Calendar fields of one instant at one UTC offset.
struct Printer {
    days: i64,
    year: i64,
    month: u32,
    day: u32,
    ns_of_day: i64,
    offset_seconds: i32,
}

impl Printer {
    fn new(ns: i128, offset_seconds: i32) -> Self {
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

    fn print_field(&self, letter: char, count: usize, out: &mut String) {
        let hour = self.ns_of_day / 3_600_000_000_000;
        let number = match letter {
            'y' | 'u' | 'Y' => {
                let year = if letter == 'Y' {
                    self.week().0
                } else {
                    self.year
                };
                if count != 2 {
                    if year < 0 {
                        out.push('-');
                    }
                    let _ = write!(out, "{:0count$}", year.unsigned_abs());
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

fn pattern_bounds(input: &str, format: &str) -> Option<(i128, i128)> {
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
    let items = compile(&pattern, &mut 0, style, false)?;
    let mut fields = Fields::default();
    let end = read_items(&items, input.as_bytes(), 0, &mut fields)?;
    if end != input.len() {
        return None;
    }
    fields.bounds()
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
    Zone(Zone),
}

/// Accepted text of a UTC offset.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Zone {
    /// `Z`, `+hh`, `+hhmm` or `+hh:mm`.
    Any,
    /// Like `Any`, and also `UTC` or `GMT`.
    Id,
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
    (!nested).then_some(items)
}

fn compile_part(letter: char, count: usize, style: Style) -> Option<Item> {
    let part = match (letter, count) {
        ('y' | 'u', 2) => Part::ShortYear,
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
        ('X', _) if style.named => Part::Zone(Zone::Any),
        ('z' | 'V' | 'O', _) | ('Z', 4) => Part::Zone(Zone::Id),
        ('X' | 'x', 1) => Part::Zone(Zone::Short { z: letter == 'X' }),
        ('X' | 'x', 2 | 4) => Part::Zone(Zone::Basic { z: letter == 'X' }),
        ('X' | 'x', _) => Part::Zone(Zone::Extended { z: letter == 'X' }),
        ('Z', 5) => Part::Zone(Zone::Extended { z: true }),
        ('Z', _) => Part::Zone(Zone::Basic { z: false }),
        _ => return None,
    };
    let (min, max) = match (part, count) {
        (Part::Year | Part::WeekYear, 1) => (1, 9),
        (Part::DayOfYear, 1) => (1, 3),
        (Part::Fraction, _) | (Part::Weekday, _) => (count, count),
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
}

fn read_items(items: &[Item], input: &[u8], mut pos: usize, fields: &mut Fields) -> Option<usize> {
    for item in items {
        pos = match item {
            Item::Literal(ch) => {
                let mut buf = [0_u8; 4];
                let literal = ch.encode_utf8(&mut buf).as_bytes();
                input.get(pos..)?.starts_with(literal).then_some(())?;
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
            Item::Part { part, min, max } => read_part(*part, *min, *max, input, pos, fields)?,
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

/// Offset in milliseconds the input continues with, and the position after it.
fn read_zone(zone: Zone, input: &[u8], pos: usize) -> Option<(i64, usize)> {
    let rest = input.get(pos..)?;
    if zone == Zone::Id && (rest.starts_with(b"UTC") || rest.starts_with(b"GMT")) {
        return Some((0, pos + 3));
    }
    let (offset_ms, end) = parse_timezone(input, pos)?;
    let accepted = match (zone, end - pos) {
        (Zone::Any | Zone::Id, _) => true,
        (Zone::Short { z } | Zone::Basic { z } | Zone::Extended { z }, 1) => z,
        (Zone::Short { .. }, len) => matches!(len, 3 | 5),
        (Zone::Basic { .. }, len) => len == 5,
        (Zone::Extended { .. }, len) => len == 6,
    };
    accepted.then_some((offset_ms, end))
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
            let (month, end) = read_name(&MONTHS, input, pos)?;
            fields.month = Some(month);
            return Some(end);
        }
        Part::WeekdayName => {
            return read_name(&WEEKDAYS, input, pos).map(|(_, end)| end);
        }
        Part::HalfDay => {
            let marker = input.get(pos..pos + 2)?;
            fields.afternoon = marker == b"PM";
            return (fields.afternoon || marker == b"AM").then_some(pos + 2);
        }
        Part::Zone(zone) => {
            let (offset_ms, end) = read_zone(zone, input, pos)?;
            fields.offset_ms = offset_ms;
            return Some(end);
        }
        _ => {}
    }
    let mut end = pos;
    let mut value = 0_u32;
    while end - pos < max
        && let Some(digit) = input.get(end).filter(|b| b.is_ascii_digit())
    {
        value = value * 10 + u32::from(digit - b'0');
        end += 1;
    }
    if end - pos < min {
        return None;
    }
    let within = |limit: u32| (value <= limit).then_some(Some(value));
    match part {
        Part::Year => fields.year = Some(i64::from(value)),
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
        Part::Fraction => {
            fields.nanos = Some(value * 10_u32.pow(u32::try_from(9 - (end - pos)).ok()?));
        }
        Part::MonthName | Part::WeekdayName | Part::HalfDay | Part::Zone(_) => {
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
            day_ns + seconds * NS_PER_SECOND + i128::from(self.nanos.unwrap_or(nanos_default))
                - i128::from(self.offset_ms) * NS_PER_MS
        };
        Some((point(0, 0, 0), point(23, 59, 999_999_999)))
    }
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
