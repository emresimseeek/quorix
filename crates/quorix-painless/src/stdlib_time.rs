//! `java.time`-style stdlib backed by [`jiff`].
//!
//! Covers `Instant`, `ZonedDateTime`, `LocalDate`, `LocalTime`,
//! `LocalDateTime`, `ZoneId`, `ZoneOffset`, `Duration`, `Period`,
//! `ChronoUnit`, and `DateTimeFormatter` with Java-style ISO-8601 and custom
//! pattern parsing/formatting, fixed offsets, IANA time zones, and DST-aware
//! arithmetic.

#![deny(unsafe_code)]

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

use jiff::civil::{Date, DateDifference, DateTime, DateTimeRound, Time, TimeRound, Weekday};
use jiff::fmt::strtime;
use jiff::tz::TimeZone;
use jiff::{RoundMode, SignedDuration, Span, Timestamp, Unit, ZonedDateTime as JiffZoned};

use crate::runtime_error::ScriptError;

fn illegal_argument(message: impl Into<String>) -> ScriptError {
    ScriptError::IllegalArgumentMessage(message.into())
}

fn parse_error(message: impl Into<String>) -> ScriptError {
    ScriptError::IllegalArgumentMessage(message.into())
}

/// Response text for a `ZonedDateTime` result: ISO local date-time with millisecond precision
/// (nanosecond precision when sub-millisecond digits exist) and the offset, like OpenSearch's
/// default date printer.
#[must_use]
pub fn zoned_to_xcontent_text(value: &ZonedDateTime) -> String {
    let civil = value.inner.datetime();
    let nano = civil.subsec_nanosecond();
    let fraction = if nano % 1_000_000 == 0 {
        format!("{:03}", nano / 1_000_000)
    } else {
        format!("{nano:09}")
    };
    format!(
        "{}T{:02}:{:02}:{:02}.{}{}",
        civil.date(),
        civil.hour(),
        civil.minute(),
        civil.second(),
        fraction,
        value.get_offset().id()
    )
}

/// Appends Java's `LocalTime.toString()` text: `HH:mm`, then `:ss` when seconds or nanos are
/// present, then a 3, 6 or 9 digit fraction depending on the finest non-zero unit.
fn push_java_time(out: &mut String, time: Time) {
    use std::fmt::Write as _;
    let _ = write!(out, "{:02}:{:02}", time.hour(), time.minute());
    let second = time.second();
    let nano = time.subsec_nanosecond();
    if second > 0 || nano > 0 {
        let _ = write!(out, ":{second:02}");
        push_java_fraction(out, nano);
    }
}

/// Appends the 3/6/9 digit fraction used by `java.time` text forms (nothing for zero nanos).
fn push_java_fraction(out: &mut String, nano: i32) {
    use std::fmt::Write as _;
    if nano <= 0 {
        return;
    }
    if nano % 1_000_000 == 0 {
        let _ = write!(out, ".{:03}", nano / 1_000_000);
    } else if nano % 1_000 == 0 {
        let _ = write!(out, ".{:06}", nano / 1_000);
    } else {
        let _ = write!(out, ".{nano:09}");
    }
}

fn java_date_time_text(value: DateTime) -> String {
    let mut out = value.date().to_string();
    out.push('T');
    push_java_time(&mut out, value.time());
    out
}

// ---------------------------------------------------------------------------
// ChronoUnit
// ---------------------------------------------------------------------------

/// Java `java.time.temporal.ChronoUnit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ChronoUnit {
    /// Nanoseconds.
    Nanos,
    /// Microseconds.
    Micros,
    /// Milliseconds.
    Millis,
    /// Seconds.
    Seconds,
    /// Minutes.
    Minutes,
    /// Hours.
    Hours,
    /// Half-days (12 hours).
    HalfDays,
    /// Days.
    Days,
    /// Weeks (7 days).
    Weeks,
    /// Calendar months.
    Months,
    /// Calendar years.
    Years,
    /// Decades (10 years).
    Decades,
    /// Centuries (100 years).
    Centuries,
    /// Millenniums (1000 years).
    Millenniums,
}

impl ChronoUnit {
    /// Returns the fixed nanosecond span for sub-month units, if invariant.
    #[must_use]
    pub const fn fixed_nanos(self) -> Option<i128> {
        Some(match self {
            Self::Nanos => 1,
            Self::Micros => 1_000,
            Self::Millis => 1_000_000,
            Self::Seconds => 1_000_000_000,
            Self::Minutes => 60 * 1_000_000_000,
            Self::Hours => 3_600 * 1_000_000_000,
            Self::HalfDays => 43_200 * 1_000_000_000,
            Self::Days => 86_400 * 1_000_000_000,
            Self::Weeks => 7 * 86_400 * 1_000_000_000,
            _ => return None,
        })
    }

    fn jiff_unit(self) -> Result<Unit, ScriptError> {
        Ok(match self {
            Self::Nanos => Unit::Nanosecond,
            Self::Micros => Unit::Microsecond,
            Self::Millis => Unit::Millisecond,
            Self::Seconds => Unit::Second,
            Self::Minutes => Unit::Minute,
            Self::Hours | Self::HalfDays => Unit::Hour,
            Self::Days => Unit::Day,
            Self::Weeks => Unit::Week,
            Self::Months => Unit::Month,
            Self::Years | Self::Decades | Self::Centuries | Self::Millenniums => Unit::Year,
        })
    }
}

// ---------------------------------------------------------------------------
// DayOfWeek / Month
// ---------------------------------------------------------------------------

/// Java `java.time.DayOfWeek`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DayOfWeek {
    /// Monday (value 1).
    Monday,
    /// Tuesday (value 2).
    Tuesday,
    /// Wednesday (value 3).
    Wednesday,
    /// Thursday (value 4).
    Thursday,
    /// Friday (value 5).
    Friday,
    /// Saturday (value 6).
    Saturday,
    /// Sunday (value 7).
    Sunday,
}

impl DayOfWeek {
    fn from_jiff(weekday: Weekday) -> Self {
        match weekday {
            Weekday::Monday => Self::Monday,
            Weekday::Tuesday => Self::Tuesday,
            Weekday::Wednesday => Self::Wednesday,
            Weekday::Thursday => Self::Thursday,
            Weekday::Friday => Self::Friday,
            Weekday::Saturday => Self::Saturday,
            Weekday::Sunday => Self::Sunday,
        }
    }

    /// Java `DayOfWeek.getValue()` (Monday = 1 .. Sunday = 7).
    #[must_use]
    pub const fn value(self) -> i32 {
        match self {
            Self::Monday => 1,
            Self::Tuesday => 2,
            Self::Wednesday => 3,
            Self::Thursday => 4,
            Self::Friday => 5,
            Self::Saturday => 6,
            Self::Sunday => 7,
        }
    }

    /// Returns the uppercase enum-style name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Monday => "MONDAY",
            Self::Tuesday => "TUESDAY",
            Self::Wednesday => "WEDNESDAY",
            Self::Thursday => "THURSDAY",
            Self::Friday => "FRIDAY",
            Self::Saturday => "SATURDAY",
            Self::Sunday => "SUNDAY",
        }
    }
}

impl fmt::Display for DayOfWeek {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Java `java.time.Month`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Month {
    /// January.
    January,
    /// February.
    February,
    /// March.
    March,
    /// April.
    April,
    /// May.
    May,
    /// June.
    June,
    /// July.
    July,
    /// August.
    August,
    /// September.
    September,
    /// October.
    October,
    /// November.
    November,
    /// December.
    December,
}

impl Month {
    fn from_number(month: i8) -> Result<Self, ScriptError> {
        Ok(match month {
            1 => Self::January,
            2 => Self::February,
            3 => Self::March,
            4 => Self::April,
            5 => Self::May,
            6 => Self::June,
            7 => Self::July,
            8 => Self::August,
            9 => Self::September,
            10 => Self::October,
            11 => Self::November,
            12 => Self::December,
            _ => {
                return Err(illegal_argument(format!(
                    "Invalid value for MonthOfYear: {month}"
                )));
            }
        })
    }

    /// Java `Month.getValue()` (1..=12).
    #[must_use]
    pub const fn value(self) -> i32 {
        match self {
            Self::January => 1,
            Self::February => 2,
            Self::March => 3,
            Self::April => 4,
            Self::May => 5,
            Self::June => 6,
            Self::July => 7,
            Self::August => 8,
            Self::September => 9,
            Self::October => 10,
            Self::November => 11,
            Self::December => 12,
        }
    }

    /// Returns the uppercase enum-style name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::January => "JANUARY",
            Self::February => "FEBRUARY",
            Self::March => "MARCH",
            Self::April => "APRIL",
            Self::May => "MAY",
            Self::June => "JUNE",
            Self::July => "JULY",
            Self::August => "AUGUST",
            Self::September => "SEPTEMBER",
            Self::October => "OCTOBER",
            Self::November => "NOVEMBER",
            Self::December => "DECEMBER",
        }
    }
}

impl fmt::Display for Month {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// ZoneOffset & ZoneId
// ---------------------------------------------------------------------------

/// Java `java.time.ZoneOffset` (fixed offset from UTC, second precision).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ZoneOffset {
    seconds: i32,
}

impl ZoneOffset {
    /// Java `ZoneOffset.UTC`.
    pub const UTC: ZoneOffset = ZoneOffset { seconds: 0 };

    /// Returns the UTC offset (`Z`).
    #[must_use]
    pub const fn utc() -> Self {
        Self::UTC
    }

    /// Creates an offset from total seconds in the range `-18:00..=+18:00`.
    pub fn of_total_seconds(seconds: i32) -> Result<Self, ScriptError> {
        if !(-18 * 3600..=18 * 3600).contains(&seconds) {
            return Err(illegal_argument(format!(
                "Zone offset not in valid range: -18:00 to +18:00 (seconds={seconds})"
            )));
        }
        Ok(Self { seconds })
    }

    /// Java `ZoneOffset.ofHours(int)`.
    pub fn of_hours(hours: i32) -> Result<Self, ScriptError> {
        if !(-18..=18).contains(&hours) {
            return Err(illegal_argument(format!(
                "Zone offset hours not in valid range: {hours}"
            )));
        }
        Self::of_total_seconds(hours * 3600)
    }

    /// Java `ZoneOffset.ofHoursMinutes(int, int)`.
    pub fn of_hours_minutes(hours: i32, minutes: i32) -> Result<Self, ScriptError> {
        if !(-18..=18).contains(&hours) || !(-59..=59).contains(&minutes) {
            return Err(illegal_argument("Zone offset out of range"));
        }
        if hours > 0 && minutes < 0 || hours < 0 && minutes > 0 {
            return Err(illegal_argument(
                "Zone offset hours and minutes signs differ",
            ));
        }
        Self::of_total_seconds(hours * 3600 + minutes * 60)
    }

    /// Parses `Z`, `+03:00`, `-05:00`, `+0300`, or `+03`.
    pub fn of(offset: &str) -> Result<Self, ScriptError> {
        Self::parse(offset)
    }

    /// Parses a fixed offset string.
    pub fn parse(offset: &str) -> Result<Self, ScriptError> {
        let seconds = parse_offset_seconds(offset)?;
        Self::of_total_seconds(seconds)
    }

    /// Returns total offset seconds.
    #[must_use]
    pub const fn get_total_seconds(self) -> i32 {
        self.seconds
    }

    /// Java `ZoneOffset.getId()` (e.g. `Z`, `+03:00`, `-05:00`).
    #[must_use]
    pub fn id(self) -> String {
        if self.seconds == 0 {
            return "Z".to_owned();
        }
        let sign = if self.seconds < 0 { '-' } else { '+' };
        let abs = self.seconds.unsigned_abs();
        let hours = abs / 3600;
        let minutes = (abs % 3600) / 60;
        let secs = abs % 60;
        if secs != 0 {
            format!("{sign}{hours:02}:{minutes:02}:{secs:02}")
        } else {
            format!("{sign}{hours:02}:{minutes:02}")
        }
    }

    fn to_jiff(self) -> Result<jiff::tz::Offset, ScriptError> {
        jiff::tz::Offset::from_seconds(self.seconds)
            .map_err(|_| illegal_argument("invalid zone offset"))
    }
}

impl fmt::Display for ZoneOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id())
    }
}

fn parse_offset_seconds(text: &str) -> Result<i32, ScriptError> {
    if text == "Z" {
        return Ok(0);
    }
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return Err(illegal_argument("empty zone offset"));
    }
    let sign = match bytes[0] {
        b'+' => 1,
        b'-' => -1,
        _ => return Err(illegal_argument(format!("Invalid zone offset: {text}"))),
    };
    let rest = &text[1..];
    let parts: Vec<&str> = rest.split(':').collect();
    let (hours, minutes, seconds) = match parts.as_slice() {
        [hh] => {
            if hh.len() == 4 && hh.bytes().all(|b| b.is_ascii_digit()) {
                (&hh[..2], &hh[2..], "0")
            } else if hh.len() == 2 || hh.len() == 1 {
                (*hh, "0", "0")
            } else {
                return Err(illegal_argument(format!("Invalid zone offset: {text}")));
            }
        }
        [hh, mm] => {
            if mm.len() != 2 {
                return Err(illegal_argument(format!("Invalid zone offset: {text}")));
            }
            (*hh, *mm, "0")
        }
        [hh, mm, ss] => {
            if mm.len() != 2 || ss.len() != 2 {
                return Err(illegal_argument(format!("Invalid zone offset: {text}")));
            }
            (*hh, *mm, *ss)
        }
        _ => return Err(illegal_argument(format!("Invalid zone offset: {text}"))),
    };
    let parse_component = |value: &str, max: u32| -> Result<i32, ScriptError> {
        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
            return Err(illegal_argument(format!("Invalid zone offset: {text}")));
        }
        let parsed = value
            .parse::<u32>()
            .map_err(|_| illegal_argument(format!("Invalid zone offset: {text}")))?;
        if parsed > max {
            return Err(illegal_argument(format!("Invalid zone offset: {text}")));
        }
        Ok(parsed as i32)
    };
    let hours = parse_component(hours, 18)?;
    let minutes = parse_component(minutes, 59)?;
    let seconds = parse_component(seconds, 59)?;
    if hours == 18 && (minutes != 0 || seconds != 0) {
        return Err(illegal_argument(format!("Invalid zone offset: {text}")));
    }
    Ok(sign * (hours * 3600 + minutes * 60 + seconds))
}

/// Java `java.time.ZoneId` covering `UTC`, fixed offsets, and IANA zones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZoneId {
    id: String,
    tz: TimeZone,
}

impl ZoneId {
    /// Java `ZoneId.of(String)`.
    pub fn of(id: &str) -> Result<Self, ScriptError> {
        if id.is_empty() {
            return Err(illegal_argument("Invalid ID for ZoneId: empty"));
        }
        if id == "Z" {
            return Ok(Self {
                id: "Z".to_owned(),
                tz: TimeZone::UTC,
            });
        }
        if id.starts_with('+') || id.starts_with('-') {
            let offset = ZoneOffset::parse(id)?;
            return Ok(Self {
                id: offset.id(),
                tz: TimeZone::fixed(offset.to_jiff()?),
            });
        }
        if id == "UTC" || id == "GMT" {
            return Ok(Self {
                id: id.to_owned(),
                tz: TimeZone::UTC,
            });
        }
        // An offset behind one of these names belongs to the name.
        for prefix in ["UTC", "GMT", "UT"] {
            if let Some(offset) = id.strip_prefix(prefix)
                && offset.starts_with(['+', '-'])
            {
                let offset = ZoneOffset::parse(offset)?;
                let shown = if offset.seconds == 0 {
                    String::new()
                } else {
                    offset.id()
                };
                return Ok(Self {
                    id: format!("{prefix}{shown}"),
                    tz: TimeZone::fixed(offset.to_jiff()?),
                });
            }
        }
        let tz = match TimeZone::get(id) {
            Ok(tz) => tz,
            Err(_) => fallback_time_zone(id)
                .ok_or_else(|| illegal_argument(format!("Unknown time-zone ID: {id}")))?,
        };
        Ok(Self {
            id: id.to_owned(),
            tz,
        })
    }

    /// Creates a zone from an already parsed [`ZoneOffset`].
    #[must_use]
    pub fn of_offset(offset: ZoneOffset) -> Self {
        Self {
            id: offset.id(),
            tz: TimeZone::fixed(
                jiff::tz::Offset::from_seconds(offset.seconds).unwrap_or(jiff::tz::Offset::UTC),
            ),
        }
    }

    /// Java `ZoneId.of("UTC")`.
    #[must_use]
    pub fn utc() -> Self {
        Self {
            id: "UTC".to_owned(),
            tz: TimeZone::UTC,
        }
    }

    /// Java `ZoneId.systemDefault()`.
    #[must_use]
    pub fn system_default() -> Self {
        let tz = TimeZone::system();
        let id = tz.iana_name().unwrap_or("UTC").to_owned();
        Self { id, tz }
    }

    /// Java `ZoneId.getId()`.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Java `ZoneId.getDisplayName()`.
    #[must_use]
    pub fn display_name(&self) -> &str {
        &self.id
    }

    /// Java `ZoneId.normalized()` (fixed offsets return their offset zone).
    #[must_use]
    pub fn normalized(&self) -> Self {
        if let Ok(offset) = self.tz.to_fixed_offset() {
            Self::of_offset(ZoneOffset {
                seconds: offset.seconds(),
            })
        } else {
            self.clone()
        }
    }

    /// Returns the fixed offset backing this zone, if any.
    #[must_use]
    pub fn fixed_offset(&self) -> Option<ZoneOffset> {
        self.tz.to_fixed_offset().ok().map(|offset| ZoneOffset {
            seconds: offset.seconds(),
        })
    }

    /// Returns the offset in effect in this zone at `instant`.
    pub fn offset_at(&self, instant: &Instant) -> Result<ZoneOffset, ScriptError> {
        Ok(ZoneOffset {
            seconds: self.tz.to_offset(instant.inner).seconds(),
        })
    }

    /// Offset of a local time given as epoch day and second of the day, and the seconds that the
    /// local time moves when it lies in a gap. A time that exists twice takes `preferred` when that
    /// is one of its offsets, else the earlier one.
    pub fn offset_of_local(
        &self,
        day: i64,
        second: i64,
        preferred: Option<i32>,
    ) -> Result<(i32, i32), ScriptError> {
        let (first, second, gap) = self.local_offsets(day, second)?;
        if gap {
            return Ok((second, second - first));
        }
        Ok((
            if preferred == Some(second) {
                second
            } else {
                first
            },
            0,
        ))
    }

    /// The earlier and the later offset of a local time.
    pub fn offsets_of_local(&self, day: i64, second: i64) -> Result<(i32, i32), ScriptError> {
        let (first, second, _) = self.local_offsets(day, second)?;
        Ok((first, second))
    }

    fn local_offsets(&self, day: i64, second: i64) -> Result<(i32, i32, bool), ScriptError> {
        use jiff::tz::AmbiguousOffset;
        let local = Timestamp::from_second(day * 86_400 + second)
            .map_err(|_| illegal_argument("date is out of the supported range"))?;
        let civil = TimeZone::UTC.to_datetime(local);
        Ok(match self.tz.to_ambiguous_timestamp(civil).offset() {
            AmbiguousOffset::Unambiguous { offset } => (offset.seconds(), offset.seconds(), false),
            AmbiguousOffset::Gap { before, after } => (before.seconds(), after.seconds(), true),
            AmbiguousOffset::Fold { before, after } => (before.seconds(), after.seconds(), false),
        })
    }

    /// Short name of the zone at an instant, such as `CET`; `None` when it only has an offset.
    #[must_use]
    pub fn short_name(&self, seconds: i64, nanos: i32) -> Option<String> {
        let instant = Timestamp::new(seconds, nanos).ok()?;
        let name = self.tz.to_offset_info(instant).abbreviation().to_owned();
        name.starts_with(|ch: char| ch.is_ascii_alphabetic())
            .then_some(name)
    }

    /// Whether daylight saving time is in effect at an epoch second.
    #[must_use]
    pub fn is_daylight(&self, seconds: i64) -> bool {
        Timestamp::from_second(seconds)
            .is_ok_and(|instant| self.tz.to_offset_info(instant).dst().is_dst())
    }

    /// Whether both zones have the same offsets, whatever their names are.
    #[must_use]
    pub fn same_rules(&self, other: &Self) -> bool {
        self.tz == other.tz
    }

    /// Returns all available IANA zone IDs.
    #[must_use]
    pub fn available_zone_ids() -> Vec<String> {
        let mut ids: Vec<String> = jiff::tz::db()
            .available()
            .map(|name| name.as_str().to_owned())
            .collect();
        for &(name, _) in FALLBACK_IANA_ZONES {
            ids.push(name.to_owned());
        }
        ids.sort();
        ids.dedup();
        ids
    }
}

/// Deterministic POSIX-TZ fallbacks used only when the host IANA zoneinfo
/// database is unavailable (for example under Miri's isolated filesystem).
const FALLBACK_IANA_ZONES: &[(&str, &str)] = &[
    ("America/New_York", "EST5EDT,M3.2.0,M11.1.0"),
    ("America/Chicago", "CST6CDT,M3.2.0,M11.1.0"),
    ("America/Denver", "MST7MDT,M3.2.0,M11.1.0"),
    ("America/Los_Angeles", "PST8PDT,M3.2.0,M11.1.0"),
    ("Europe/London", "GMT0BST,M3.5.0/1,M10.5.0"),
    ("Europe/Berlin", "CET-1CEST,M3.5.0/2,M10.5.0/3"),
    ("Europe/Paris", "CET-1CEST,M3.5.0/2,M10.5.0/3"),
    ("Europe/Istanbul", "<+03>-3"),
    ("Asia/Tokyo", "JST-9"),
    ("Asia/Shanghai", "CST-8"),
    ("Asia/Kolkata", "IST-5:30"),
    ("Australia/Sydney", "AEST-10AEDT,M10.1.0,M4.1.0/3"),
    ("UTC", "UTC0"),
];

fn fallback_time_zone(id: &str) -> Option<TimeZone> {
    if id == "UTC" || id == "Etc/UTC" {
        return Some(TimeZone::UTC);
    }
    FALLBACK_IANA_ZONES
        .iter()
        .find(|(name, _)| *name == id)
        .and_then(|(_, posix)| TimeZone::posix(posix).ok())
}

impl fmt::Display for ZoneId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id)
    }
}

// ---------------------------------------------------------------------------
// Instant
// ---------------------------------------------------------------------------

/// Java `java.time.Instant` backed by [`jiff::Timestamp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Instant {
    inner: Timestamp,
}

impl Instant {
    /// Java `Instant.EPOCH`.
    pub const EPOCH: Instant = Instant {
        inner: Timestamp::UNIX_EPOCH,
    };

    /// Creates an instant from a jiff timestamp.
    #[must_use]
    pub const fn from_timestamp(inner: Timestamp) -> Self {
        Self { inner }
    }

    /// Returns the wrapped jiff timestamp.
    #[must_use]
    pub const fn to_timestamp(self) -> Timestamp {
        self.inner
    }

    /// Java `Instant.now()`.
    #[must_use]
    pub fn now() -> Self {
        Self {
            inner: Timestamp::now(),
        }
    }

    /// Java `Instant.ofEpochMilli(long)`.
    pub fn of_epoch_millis(millis: i64) -> Result<Self, ScriptError> {
        Timestamp::from_millisecond(millis)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant exceeds supported range"))
    }

    /// Java `Instant.ofEpochSecond(long)`.
    pub fn of_epoch_second(seconds: i64) -> Result<Self, ScriptError> {
        Timestamp::from_second(seconds)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant exceeds supported range"))
    }

    /// Java `Instant.ofEpochSecond(long, long nanoAdjustment)`.
    pub fn of_epoch_second_nano(seconds: i64, nano_adjustment: i64) -> Result<Self, ScriptError> {
        let adjust_seconds = nano_adjustment.div_euclid(1_000_000_000);
        let nanos = nano_adjustment.rem_euclid(1_000_000_000);
        let total_seconds = seconds
            .checked_add(adjust_seconds)
            .ok_or_else(|| illegal_argument("instant exceeds supported range"))?;
        let nanos = i32::try_from(nanos).map_err(|_| ScriptError::IllegalState)?;
        Timestamp::new(total_seconds, nanos)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant exceeds supported range"))
    }

    /// Java `Instant.parse(CharSequence)` (ISO-8601 instant).
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let inner: Timestamp = text
            .parse()
            .map_err(|_| parse_error(format!("Text '{text}' could not be parsed as an Instant")))?;
        Ok(Self { inner })
    }

    /// Parses using an explicit Java pattern.
    pub fn parse_with_formatter(
        text: &str,
        formatter: &DateTimeFormatter,
    ) -> Result<Self, ScriptError> {
        formatter.parse_instant(text)
    }

    /// Parses using an explicit Java pattern string.
    pub fn parse_pattern(text: &str, pattern: &str) -> Result<Self, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.parse_instant(text)
    }

    /// Formats with a compiled [`DateTimeFormatter`].
    pub fn format_with(&self, formatter: &DateTimeFormatter) -> Result<String, ScriptError> {
        formatter.format_instant(self)
    }

    /// Formats with a Java pattern string.
    pub fn format(&self, pattern: &str) -> Result<String, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.format_instant(self)
    }

    /// Java `Instant.getEpochSecond()`.
    #[must_use]
    pub fn get_epoch_second(self) -> i64 {
        self.inner.as_second()
    }

    /// Java `Instant.getNano()`.
    #[must_use]
    pub fn get_nano(self) -> i32 {
        self.inner.subsec_nanosecond()
    }

    /// Java `Instant.toEpochMilli()`.
    #[must_use]
    pub fn to_epoch_milli(self) -> i64 {
        self.inner.as_millisecond()
    }

    /// Java `Instant.plusSeconds(long)`.
    pub fn plus_seconds(self, seconds: i64) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(SignedDuration::from_secs(seconds))
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.minusSeconds(long)`.
    pub fn minus_seconds(self, seconds: i64) -> Result<Self, ScriptError> {
        self.inner
            .checked_sub(SignedDuration::from_secs(seconds))
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.plusMillis(long)`.
    pub fn plus_millis(self, millis: i64) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(SignedDuration::from_millis(millis))
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.minusMillis(long)`.
    pub fn minus_millis(self, millis: i64) -> Result<Self, ScriptError> {
        self.inner
            .checked_sub(SignedDuration::from_millis(millis))
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.plusNanos(long)`.
    pub fn plus_nanos(self, nanos: i64) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(SignedDuration::from_nanos(nanos))
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.minusNanos(long)`.
    pub fn minus_nanos(self, nanos: i64) -> Result<Self, ScriptError> {
        self.inner
            .checked_sub(SignedDuration::from_nanos(nanos))
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.plus(Duration)`.
    pub fn plus(self, duration: &Duration) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(duration.inner)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.minus(Duration)`.
    pub fn minus(self, duration: &Duration) -> Result<Self, ScriptError> {
        let negated = duration
            .inner
            .checked_neg()
            .ok_or_else(|| illegal_argument("duration overflow"))?;
        self.inner
            .checked_add(negated)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("instant arithmetic overflow"))
    }

    /// Java `Instant.atZone(ZoneId)`.
    #[must_use]
    pub fn at_zone(self, zone: &ZoneId) -> ZonedDateTime {
        ZonedDateTime {
            inner: self.inner.to_zoned_datetime(zone.tz.clone()),
            zone_id: Some(Cow::Owned(zone.id.clone())),
        }
    }

    /// Java `Instant.isBefore(Instant)`.
    #[must_use]
    pub fn is_before(self, other: &Instant) -> bool {
        self.inner < other.inner
    }

    /// Java `Instant.isAfter(Instant)`.
    #[must_use]
    pub fn is_after(self, other: &Instant) -> bool {
        self.inner > other.inner
    }

    /// Equality by instant.
    #[must_use]
    pub fn is_equal(self, other: &Instant) -> bool {
        self.inner == other.inner
    }

    /// Java `Instant.compareTo(Instant)`.
    #[must_use]
    pub fn compare_to(self, other: &Instant) -> i32 {
        match self.inner.cmp(&other.inner) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    }

    /// Java `Instant.truncatedTo(ChronoUnit)`.
    pub fn truncated_to(self, unit: ChronoUnit) -> Result<Self, ScriptError> {
        let unit = unit.jiff_unit()?;
        let rounded = self
            .inner
            .round(
                jiff::TimestampRound::new()
                    .smallest(unit)
                    .mode(RoundMode::Floor),
            )
            .map_err(|err| illegal_argument(format!("Unable to truncate: {err}")))?;
        Ok(Self { inner: rounded })
    }

    /// Returns the signed whole units from `self` until `other`.
    pub fn until(self, other: &Instant, unit: ChronoUnit) -> Result<i64, ScriptError> {
        let delta_nanos = other.inner.as_nanosecond() - self.inner.as_nanosecond();
        let unit_nanos = unit
            .fixed_nanos()
            .ok_or_else(|| illegal_argument(format!("Unit is too large for Instant: {unit:?}")))?;
        i64::try_from(delta_nanos / unit_nanos)
            .map_err(|_| illegal_argument("difference exceeds long range"))
    }

    /// Alias for `end - start` in the given unit.
    pub fn between(start: &Instant, end: &Instant, unit: ChronoUnit) -> Result<i64, ScriptError> {
        start.until(end, unit)
    }
}

impl fmt::Display for Instant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Java ISO_INSTANT: seconds are always present, the fraction has 0, 3, 6 or 9 digits.
        let civil = self.inner.to_zoned_datetime(TimeZone::UTC).datetime();
        let mut out = civil.date().to_string();
        out.push('T');
        out.push_str(&format!(
            "{:02}:{:02}:{:02}",
            civil.hour(),
            civil.minute(),
            civil.second()
        ));
        push_java_fraction(&mut out, civil.subsec_nanosecond());
        out.push('Z');
        f.write_str(&out)
    }
}

// ---------------------------------------------------------------------------
// LocalTime / LocalDate / LocalDateTime
// ---------------------------------------------------------------------------

/// Java `java.time.LocalTime`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalTime {
    inner: Time,
}

impl LocalTime {
    /// Creates a local time from components.
    pub fn new(hour: i32, minute: i32, second: i32, nano: i32) -> Result<Self, ScriptError> {
        let hour = i8::try_from(hour).map_err(|_| illegal_argument("invalid hour"))?;
        let minute = i8::try_from(minute).map_err(|_| illegal_argument("invalid minute"))?;
        let second = i8::try_from(second).map_err(|_| illegal_argument("invalid second"))?;
        Time::new(hour, minute, second, nano)
            .map(|inner| Self { inner })
            .map_err(|err| illegal_argument(format!("Invalid LocalTime: {err}")))
    }

    /// Java `LocalTime.of(int, int)`.
    pub fn of(hour: i32, minute: i32) -> Result<Self, ScriptError> {
        Self::new(hour, minute, 0, 0)
    }

    /// Java `LocalTime.now()`.
    #[must_use]
    pub fn now() -> Self {
        Self {
            inner: Timestamp::now()
                .to_zoned_datetime(TimeZone::system())
                .time(),
        }
    }

    /// Java `LocalTime.parse(CharSequence)`.
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let inner: Time = text.parse().map_err(|_| {
            parse_error(format!("Text '{text}' could not be parsed as a LocalTime"))
        })?;
        Ok(Self { inner })
    }

    /// Java `LocalTime.getHour()`.
    #[must_use]
    pub fn get_hour(self) -> i32 {
        i32::from(self.inner.hour())
    }

    /// Java `LocalTime.getMinute()`.
    #[must_use]
    pub fn get_minute(self) -> i32 {
        i32::from(self.inner.minute())
    }

    /// Java `LocalTime.getSecond()`.
    #[must_use]
    pub fn get_second(self) -> i32 {
        i32::from(self.inner.second())
    }

    /// Java `LocalTime.getNano()`.
    #[must_use]
    pub fn get_nano(self) -> i32 {
        self.inner.subsec_nanosecond()
    }

    /// Java `LocalTime.isBefore(LocalTime)`.
    #[must_use]
    pub fn is_before(self, other: &LocalTime) -> bool {
        self.inner < other.inner
    }

    /// Java `LocalTime.isAfter(LocalTime)`.
    #[must_use]
    pub fn is_after(self, other: &LocalTime) -> bool {
        self.inner > other.inner
    }

    /// Java `LocalTime.compareTo(LocalTime)`.
    #[must_use]
    pub fn compare_to(self, other: &LocalTime) -> i32 {
        match self.inner.cmp(&other.inner) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    }

    /// Java `LocalTime.truncatedTo(ChronoUnit)`.
    pub fn truncated_to(self, unit: ChronoUnit) -> Result<Self, ScriptError> {
        let unit = unit.jiff_unit()?;
        let rounded = self
            .inner
            .round(TimeRound::new().smallest(unit).mode(RoundMode::Floor))
            .map_err(|err| illegal_argument(format!("Unable to truncate: {err}")))?;
        Ok(Self { inner: rounded })
    }
}

impl fmt::Display for LocalTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = String::new();
        push_java_time(&mut out, self.inner);
        f.write_str(&out)
    }
}

/// Java `java.time.LocalDate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalDate {
    inner: Date,
}

impl LocalDate {
    /// Creates a local date from components.
    pub fn new(year: i32, month: i32, day: i32) -> Result<Self, ScriptError> {
        let year = i16::try_from(year).map_err(|_| illegal_argument("invalid year"))?;
        let month = i8::try_from(month).map_err(|_| illegal_argument("invalid month"))?;
        let day = i8::try_from(day).map_err(|_| illegal_argument("invalid day"))?;
        Date::new(year, month, day)
            .map(|inner| Self { inner })
            .map_err(|err| illegal_argument(format!("Invalid LocalDate: {err}")))
    }

    /// Java `LocalDate.of(int, int, int)`.
    pub fn of(year: i32, month: i32, day: i32) -> Result<Self, ScriptError> {
        Self::new(year, month, day)
    }

    /// Creates a local date from a jiff civil date.
    #[must_use]
    pub const fn from_jiff(inner: Date) -> Self {
        Self { inner }
    }

    /// Returns the wrapped jiff civil date.
    #[must_use]
    pub const fn to_jiff(self) -> Date {
        self.inner
    }

    /// Java `LocalDate.now()`.
    #[must_use]
    pub fn now() -> Self {
        Self {
            inner: Timestamp::now()
                .to_zoned_datetime(TimeZone::system())
                .date(),
        }
    }

    /// Java `LocalDate.ofEpochDay(long)`.
    pub fn of_epoch_day(epoch_day: i64) -> Result<Self, ScriptError> {
        let z = epoch_day
            .checked_add(719_468)
            .ok_or_else(|| illegal_argument("invalid epoch day"))?;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = y + i64::from(month <= 2);
        let year = i32::try_from(year).map_err(|_| illegal_argument("invalid epoch day"))?;
        Self::new(year, month as i32, day as i32)
    }

    /// Java `LocalDate.toEpochDay()`.
    #[must_use]
    pub fn to_epoch_day(self) -> i64 {
        let y = i64::from(self.inner.year());
        let m = i64::from(self.inner.month());
        let d = i64::from(self.inner.day());
        let y_adj = if m <= 2 { y - 1 } else { y };
        let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
        let yoe = y_adj - era * 400;
        let mp = if m > 2 { m - 3 } else { m + 9 };
        let doy = (153 * mp + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    /// Java `LocalDate.parse(CharSequence)` (ISO-8601 local date).
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let inner: Date = text.parse().map_err(|_| {
            parse_error(format!("Text '{text}' could not be parsed as a LocalDate"))
        })?;
        Ok(Self { inner })
    }

    /// Parses using a compiled [`DateTimeFormatter`].
    pub fn parse_with_formatter(
        text: &str,
        formatter: &DateTimeFormatter,
    ) -> Result<Self, ScriptError> {
        formatter.parse_local_date(text)
    }

    /// Parses using a Java pattern string.
    pub fn parse_pattern(text: &str, pattern: &str) -> Result<Self, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.parse_local_date(text)
    }

    /// Formats with a compiled [`DateTimeFormatter`].
    pub fn format_with(&self, formatter: &DateTimeFormatter) -> Result<String, ScriptError> {
        formatter.format_local_date(self)
    }

    /// Formats with a Java pattern string.
    pub fn format(&self, pattern: &str) -> Result<String, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.format_local_date(self)
    }

    /// Java `LocalDate.getYear()`.
    #[must_use]
    pub fn get_year(self) -> i32 {
        i32::from(self.inner.year())
    }

    /// Java `LocalDate.getMonthValue()`.
    #[must_use]
    pub fn get_month_value(self) -> i32 {
        i32::from(self.inner.month())
    }

    /// Java `LocalDate.getMonth()`.
    pub fn get_month(self) -> Result<Month, ScriptError> {
        Month::from_number(self.inner.month())
    }

    /// Java `LocalDate.getDayOfMonth()`.
    #[must_use]
    pub fn get_day_of_month(self) -> i32 {
        i32::from(self.inner.day())
    }

    /// Java `LocalDate.getDayOfYear()`.
    #[must_use]
    pub fn get_day_of_year(self) -> i32 {
        i32::from(self.inner.day_of_year())
    }

    /// Java `LocalDate.getDayOfWeek()`.
    #[must_use]
    pub fn get_day_of_week(self) -> DayOfWeek {
        DayOfWeek::from_jiff(self.inner.weekday())
    }

    /// Java `LocalDate.isLeapYear()`.
    #[must_use]
    pub fn is_leap_year(self) -> bool {
        self.inner.in_leap_year()
    }

    fn add_span(self, span: Span) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(span)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("LocalDate arithmetic overflow"))
    }

    fn subtract_span(self, span: Span) -> Result<Self, ScriptError> {
        self.inner
            .checked_sub(span)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("LocalDate arithmetic overflow"))
    }

    /// Java `LocalDate.plusDays(long)`.
    pub fn plus_days(self, days: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_days(days)
            .map_err(|_| illegal_argument("day count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDate.minusDays(long)`.
    pub fn minus_days(self, days: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_days(days)
            .map_err(|_| illegal_argument("day count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDate.plusWeeks(long)`.
    pub fn plus_weeks(self, weeks: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_weeks(weeks)
            .map_err(|_| illegal_argument("week count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDate.minusWeeks(long)`.
    pub fn minus_weeks(self, weeks: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_weeks(weeks)
            .map_err(|_| illegal_argument("week count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDate.plusMonths(long)`.
    pub fn plus_months(self, months: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_months(months)
            .map_err(|_| illegal_argument("month count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDate.minusMonths(long)`.
    pub fn minus_months(self, months: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_months(months)
            .map_err(|_| illegal_argument("month count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDate.plusYears(long)`.
    pub fn plus_years(self, years: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_years(years)
            .map_err(|_| illegal_argument("year count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDate.minusYears(long)`.
    pub fn minus_years(self, years: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_years(years)
            .map_err(|_| illegal_argument("year count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDate.plus(TemporalAmount)` (accepts a [`Period`]).
    pub fn plus<A: TemporalAmount>(self, amount: A) -> Result<Self, ScriptError> {
        match amount.into_amount() {
            TemporalAmountKind::Duration(_) => Err(illegal_argument(
                "UnsupportedTemporalTypeException: Duration requires time zone",
            )),
            TemporalAmountKind::Period(period) => self.add_span(period.to_span()?),
        }
    }

    /// Java `LocalDate.minus(TemporalAmount)` (accepts a [`Period`]).
    pub fn minus<A: TemporalAmount>(self, amount: A) -> Result<Self, ScriptError> {
        match amount.into_amount() {
            TemporalAmountKind::Duration(_) => Err(illegal_argument(
                "UnsupportedTemporalTypeException: Duration requires time zone",
            )),
            TemporalAmountKind::Period(period) => self.subtract_span(period.to_span()?),
        }
    }

    /// Alias for [`LocalDate::plus`].
    pub fn plus_temporal<A: TemporalAmount>(self, amount: A) -> Result<Self, ScriptError> {
        self.plus(amount)
    }

    /// Alias for [`LocalDate::minus`].
    pub fn minus_temporal<A: TemporalAmount>(self, amount: A) -> Result<Self, ScriptError> {
        self.minus(amount)
    }

    /// Java `LocalDate.withYear(int)`.
    pub fn with_year(self, year: i32) -> Result<Self, ScriptError> {
        let year = i16::try_from(year).map_err(|_| illegal_argument("invalid year"))?;
        self.inner
            .with()
            .year(year)
            .build()
            .map(|inner| Self { inner })
            .map_err(|err| illegal_argument(format!("Invalid LocalDate: {err}")))
    }

    /// Java `LocalDate.withMonth(int)`.
    pub fn with_month(self, month: i32) -> Result<Self, ScriptError> {
        let month = i8::try_from(month).map_err(|_| illegal_argument("invalid month"))?;
        self.inner
            .with()
            .month(month)
            .build()
            .map(|inner| Self { inner })
            .map_err(|err| illegal_argument(format!("Invalid LocalDate: {err}")))
    }

    /// Java `LocalDate.withDayOfMonth(int)`.
    pub fn with_day_of_month(self, day: i32) -> Result<Self, ScriptError> {
        let day = i8::try_from(day).map_err(|_| illegal_argument("invalid day"))?;
        self.inner
            .with()
            .day(day)
            .build()
            .map(|inner| Self { inner })
            .map_err(|err| illegal_argument(format!("Invalid LocalDate: {err}")))
    }

    /// Java `LocalDate.atStartOfDay()`.
    #[must_use]
    pub fn at_start_of_day(self) -> LocalDateTime {
        LocalDateTime {
            inner: self.inner.at(0, 0, 0, 0),
        }
    }

    /// Java `LocalDate.atTime(int, int)`.
    pub fn at_time(self, hour: i32, minute: i32) -> Result<LocalDateTime, ScriptError> {
        let hour = i8::try_from(hour).map_err(|_| illegal_argument("invalid hour"))?;
        let minute = i8::try_from(minute).map_err(|_| illegal_argument("invalid minute"))?;
        Time::new(hour, minute, 0, 0)
            .map(|time| LocalDateTime {
                inner: self.inner.to_datetime(time),
            })
            .map_err(|err| illegal_argument(format!("Invalid time: {err}")))
    }

    /// Java `LocalDate.until(ChronoUnit)`.
    pub fn until(self, other: &LocalDate, unit: ChronoUnit) -> Result<i64, ScriptError> {
        let days = other
            .to_epoch_day()
            .checked_sub(self.to_epoch_day())
            .ok_or_else(|| illegal_argument("date difference overflow"))?;
        match unit {
            ChronoUnit::Months => {
                let months = (i64::from(other.inner.year()) * 12 + i64::from(other.inner.month()))
                    - (i64::from(self.inner.year()) * 12 + i64::from(self.inner.month()));
                let adjusted = self.plus_months(months)?;
                let months = if months > 0 && adjusted.inner > other.inner {
                    months - 1
                } else if months < 0 && adjusted.inner < other.inner {
                    months + 1
                } else {
                    months
                };
                Ok(months)
            }
            ChronoUnit::Years
            | ChronoUnit::Decades
            | ChronoUnit::Centuries
            | ChronoUnit::Millenniums => {
                let factor = match unit {
                    ChronoUnit::Years => 1,
                    ChronoUnit::Decades => 10,
                    ChronoUnit::Centuries => 100,
                    ChronoUnit::Millenniums => 1_000,
                    _ => 1,
                };
                let years = i64::from(other.inner.year()) - i64::from(self.inner.year());
                let adjusted = self.plus_years(years)?;
                let years = if years > 0 && adjusted.inner > other.inner {
                    years - 1
                } else if years < 0 && adjusted.inner < other.inner {
                    years + 1
                } else {
                    years
                };
                Ok(years / factor)
            }
            ChronoUnit::Weeks => Ok(days / 7),
            ChronoUnit::Days => Ok(days),
            ChronoUnit::Hours
            | ChronoUnit::Minutes
            | ChronoUnit::Seconds
            | ChronoUnit::Millis
            | ChronoUnit::Micros
            | ChronoUnit::Nanos
            | ChronoUnit::HalfDays => {
                let unit_nanos = unit
                    .fixed_nanos()
                    .ok_or_else(|| illegal_argument("unsupported unit"))?;
                let day_nanos = 86_400_i128 * 1_000_000_000;
                let total = i128::from(days) * day_nanos;
                i64::try_from(total / unit_nanos)
                    .map_err(|_| illegal_argument("date difference overflow"))
            }
        }
    }

    /// Java `LocalDate.isBefore(LocalDate)`.
    #[must_use]
    pub fn is_before(self, other: &LocalDate) -> bool {
        self.inner < other.inner
    }

    /// Java `LocalDate.isAfter(LocalDate)`.
    #[must_use]
    pub fn is_after(self, other: &LocalDate) -> bool {
        self.inner > other.inner
    }

    /// Equality by date.
    #[must_use]
    pub fn is_equal(self, other: &LocalDate) -> bool {
        self.inner == other.inner
    }

    /// Java `LocalDate.compareTo(LocalDate)`.
    #[must_use]
    pub fn compare_to(self, other: &LocalDate) -> i32 {
        match self.inner.cmp(&other.inner) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    }
}

impl fmt::Display for LocalDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

/// Java `java.time.LocalDateTime`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalDateTime {
    inner: DateTime,
}

impl LocalDateTime {
    /// Creates a local date-time from all components.
    pub fn new(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: i32,
        nano: i32,
    ) -> Result<Self, ScriptError> {
        let year = i16::try_from(year).map_err(|_| illegal_argument("invalid year"))?;
        let month = i8::try_from(month).map_err(|_| illegal_argument("invalid month"))?;
        let day = i8::try_from(day).map_err(|_| illegal_argument("invalid day"))?;
        let hour = i8::try_from(hour).map_err(|_| illegal_argument("invalid hour"))?;
        let minute = i8::try_from(minute).map_err(|_| illegal_argument("invalid minute"))?;
        let second = i8::try_from(second).map_err(|_| illegal_argument("invalid second"))?;
        DateTime::new(year, month, day, hour, minute, second, nano)
            .map(|inner| Self { inner })
            .map_err(|err| illegal_argument(format!("Invalid LocalDateTime: {err}")))
    }

    /// Java `LocalDateTime.of(int, int, int, int, int)`.
    pub fn of(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
    ) -> Result<Self, ScriptError> {
        Self::new(year, month, day, hour, minute, 0, 0)
    }

    /// Creates from a jiff civil date-time.
    #[must_use]
    pub const fn from_jiff(inner: DateTime) -> Self {
        Self { inner }
    }

    /// Returns the wrapped jiff civil date-time.
    #[must_use]
    pub const fn to_jiff(self) -> DateTime {
        self.inner
    }

    /// Java `LocalDateTime.now()`.
    #[must_use]
    pub fn now() -> Self {
        Self {
            inner: Timestamp::now()
                .to_zoned_datetime(TimeZone::system())
                .datetime(),
        }
    }

    /// Java `LocalDateTime.parse(CharSequence)`.
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let error = || {
            parse_error(format!(
                "Text '{text}' could not be parsed as a LocalDateTime"
            ))
        };
        // A date alone has no time.
        if !text.contains(['T', 't']) {
            return Err(error());
        }
        let inner: DateTime = text.parse().map_err(|_| error())?;
        Ok(Self { inner })
    }

    /// Parses using a compiled [`DateTimeFormatter`].
    pub fn parse_with_formatter(
        text: &str,
        formatter: &DateTimeFormatter,
    ) -> Result<Self, ScriptError> {
        formatter.parse_local_date_time(text)
    }

    /// Parses using a Java pattern string.
    pub fn parse_pattern(text: &str, pattern: &str) -> Result<Self, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.parse_local_date_time(text)
    }

    /// Formats with a compiled [`DateTimeFormatter`].
    pub fn format_with(&self, formatter: &DateTimeFormatter) -> Result<String, ScriptError> {
        formatter.format_local_date_time(self)
    }

    /// Formats with a Java pattern string.
    pub fn format(&self, pattern: &str) -> Result<String, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.format_local_date_time(self)
    }

    /// Java `LocalDateTime.getYear()`.
    #[must_use]
    pub fn get_year(self) -> i32 {
        i32::from(self.inner.year())
    }

    /// Java `LocalDateTime.getMonthValue()`.
    #[must_use]
    pub fn get_month_value(self) -> i32 {
        i32::from(self.inner.month())
    }

    /// Java `LocalDateTime.getDayOfMonth()`.
    #[must_use]
    pub fn get_day_of_month(self) -> i32 {
        i32::from(self.inner.day())
    }

    /// Java `LocalDateTime.getDayOfWeek()`.
    #[must_use]
    pub fn get_day_of_week(self) -> DayOfWeek {
        DayOfWeek::from_jiff(self.inner.weekday())
    }

    /// Java `LocalDateTime.getHour()`.
    #[must_use]
    pub fn get_hour(self) -> i32 {
        i32::from(self.inner.hour())
    }

    /// Java `LocalDateTime.getMinute()`.
    #[must_use]
    pub fn get_minute(self) -> i32 {
        i32::from(self.inner.minute())
    }

    /// Java `LocalDateTime.getSecond()`.
    #[must_use]
    pub fn get_second(self) -> i32 {
        i32::from(self.inner.second())
    }

    /// Java `LocalDateTime.getNano()`.
    #[must_use]
    pub fn get_nano(self) -> i32 {
        self.inner.subsec_nanosecond()
    }

    /// Java `LocalDateTime.toLocalDate()`.
    #[must_use]
    pub fn to_local_date(self) -> LocalDate {
        LocalDate {
            inner: self.inner.date(),
        }
    }

    /// Java `LocalDateTime.toLocalTime()`.
    #[must_use]
    pub fn to_local_time(self) -> LocalTime {
        LocalTime {
            inner: self.inner.time(),
        }
    }

    fn add_span(self, span: Span) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(span)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("LocalDateTime arithmetic overflow"))
    }

    fn subtract_span(self, span: Span) -> Result<Self, ScriptError> {
        self.inner
            .checked_sub(span)
            .map(|inner| Self { inner })
            .map_err(|_| illegal_argument("LocalDateTime arithmetic overflow"))
    }

    /// Java `LocalDateTime.plusDays(long)`.
    pub fn plus_days(self, days: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_days(days)
            .map_err(|_| illegal_argument("day count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDateTime.minusDays(long)`.
    pub fn minus_days(self, days: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_days(days)
            .map_err(|_| illegal_argument("day count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDateTime.plusHours(long)`.
    pub fn plus_hours(self, hours: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_hours(hours)
            .map_err(|_| illegal_argument("hour count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDateTime.minusHours(long)`.
    pub fn minus_hours(self, hours: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_hours(hours)
            .map_err(|_| illegal_argument("hour count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDateTime.plusMinutes(long)`.
    pub fn plus_minutes(self, minutes: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_minutes(minutes)
            .map_err(|_| illegal_argument("minute count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDateTime.minusMinutes(long)`.
    pub fn minus_minutes(self, minutes: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_minutes(minutes)
            .map_err(|_| illegal_argument("minute count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDateTime.plusSeconds(long)`.
    pub fn plus_seconds(self, seconds: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_seconds(seconds)
            .map_err(|_| illegal_argument("second count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDateTime.minusSeconds(long)`.
    pub fn minus_seconds(self, seconds: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_seconds(seconds)
            .map_err(|_| illegal_argument("second count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDateTime.plusNanos(long)`.
    pub fn plus_nanos(self, nanos: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_nanoseconds(nanos)
            .map_err(|_| illegal_argument("nanosecond count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDateTime.minusNanos(long)`.
    pub fn minus_nanos(self, nanos: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_nanoseconds(nanos)
            .map_err(|_| illegal_argument("nanosecond count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDateTime.plusMonths(long)`.
    pub fn plus_months(self, months: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_months(months)
            .map_err(|_| illegal_argument("month count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDateTime.minusMonths(long)`.
    pub fn minus_months(self, months: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_months(months)
            .map_err(|_| illegal_argument("month count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDateTime.plusYears(long)`.
    pub fn plus_years(self, years: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_years(years)
            .map_err(|_| illegal_argument("year count out of range"))?;
        self.add_span(span)
    }

    /// Java `LocalDateTime.minusYears(long)`.
    pub fn minus_years(self, years: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_years(years)
            .map_err(|_| illegal_argument("year count out of range"))?;
        self.subtract_span(span)
    }

    /// Java `LocalDateTime.plus(TemporalAmount)` (accepts [`Duration`] or [`Period`]).
    pub fn plus<A: TemporalAmount>(self, amount: A) -> Result<Self, ScriptError> {
        match amount.into_amount() {
            TemporalAmountKind::Duration(duration) => self
                .inner
                .checked_add(duration.inner)
                .map(|inner| Self { inner })
                .map_err(|_| illegal_argument("LocalDateTime arithmetic overflow")),
            TemporalAmountKind::Period(period) => self.add_span(period.to_span()?),
        }
    }

    /// Java `LocalDateTime.minus(TemporalAmount)` (accepts [`Duration`] or [`Period`]).
    pub fn minus<A: TemporalAmount>(self, amount: A) -> Result<Self, ScriptError> {
        match amount.into_amount() {
            TemporalAmountKind::Duration(duration) => {
                let negated = duration
                    .inner
                    .checked_neg()
                    .ok_or_else(|| illegal_argument("duration overflow"))?;
                self.inner
                    .checked_add(negated)
                    .map(|inner| Self { inner })
                    .map_err(|_| illegal_argument("LocalDateTime arithmetic overflow"))
            }
            TemporalAmountKind::Period(period) => self.subtract_span(period.to_span()?),
        }
    }

    /// Adds a `Period` (calendar amount).
    pub fn plus_period(self, period: &Period) -> Result<Self, ScriptError> {
        self.add_span(period.to_span()?)
    }

    /// Subtracts a `Period` (calendar amount).
    pub fn minus_period(self, period: &Period) -> Result<Self, ScriptError> {
        self.subtract_span(period.to_span()?)
    }

    fn epoch_nanos(self) -> i128 {
        let day = self.to_local_date().to_epoch_day();
        let time_nanos = i128::from(self.get_hour()) * 3_600_000_000_000
            + i128::from(self.get_minute()) * 60_000_000_000
            + i128::from(self.get_second()) * 1_000_000_000
            + i128::from(self.get_nano());
        i128::from(day) * 86_400_000_000_000 + time_nanos
    }

    /// Java `LocalDateTime.until(ChronoUnit)`.
    pub fn until(self, other: &LocalDateTime, unit: ChronoUnit) -> Result<i64, ScriptError> {
        match unit {
            ChronoUnit::Months => {
                let months = (i64::from(other.inner.year()) * 12 + i64::from(other.inner.month()))
                    - (i64::from(self.inner.year()) * 12 + i64::from(self.inner.month()));
                let adjusted = self.plus_months(months)?;
                let months = if months > 0 && adjusted.inner > other.inner {
                    months - 1
                } else if months < 0 && adjusted.inner < other.inner {
                    months + 1
                } else {
                    months
                };
                Ok(months)
            }
            ChronoUnit::Years
            | ChronoUnit::Decades
            | ChronoUnit::Centuries
            | ChronoUnit::Millenniums => {
                let factor = match unit {
                    ChronoUnit::Years => 1,
                    ChronoUnit::Decades => 10,
                    ChronoUnit::Centuries => 100,
                    ChronoUnit::Millenniums => 1_000,
                    _ => 1,
                };
                let years = i64::from(other.inner.year()) - i64::from(self.inner.year());
                let adjusted = self.plus_years(years)?;
                let years = if years > 0 && adjusted.inner > other.inner {
                    years - 1
                } else if years < 0 && adjusted.inner < other.inner {
                    years + 1
                } else {
                    years
                };
                Ok(years / factor)
            }
            _ => {
                let unit_nanos = unit
                    .fixed_nanos()
                    .ok_or_else(|| illegal_argument("unsupported unit"))?;
                let delta = other.epoch_nanos() - self.epoch_nanos();
                i64::try_from(delta / unit_nanos)
                    .map_err(|_| illegal_argument("date-time difference overflow"))
            }
        }
    }

    /// Java `LocalDateTime.isBefore(LocalDateTime)`.
    #[must_use]
    pub fn is_before(self, other: &LocalDateTime) -> bool {
        self.inner < other.inner
    }

    /// Java `LocalDateTime.isAfter(LocalDateTime)`.
    #[must_use]
    pub fn is_after(self, other: &LocalDateTime) -> bool {
        self.inner > other.inner
    }

    /// Equality by local date-time.
    #[must_use]
    pub fn is_equal(self, other: &LocalDateTime) -> bool {
        self.inner == other.inner
    }

    /// Java `LocalDateTime.compareTo(LocalDateTime)`.
    #[must_use]
    pub fn compare_to(self, other: &LocalDateTime) -> i32 {
        match self.inner.cmp(&other.inner) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    }

    /// Java `LocalDateTime.atZone(ZoneId)`.
    pub fn at_zone(self, zone: &ZoneId) -> Result<ZonedDateTime, ScriptError> {
        self.inner
            .to_zoned_datetime(zone.tz.clone())
            .map(|inner| ZonedDateTime {
                inner,
                zone_id: Some(Cow::Owned(zone.id.clone())),
            })
            .map_err(|err| illegal_argument(format!("Invalid zoned date-time: {err}")))
    }

    /// Java `LocalDateTime.truncatedTo(ChronoUnit)`.
    pub fn truncated_to(self, unit: ChronoUnit) -> Result<Self, ScriptError> {
        let unit = unit.jiff_unit()?;
        let rounded = self
            .inner
            .round(DateTimeRound::new().smallest(unit).mode(RoundMode::Floor))
            .map_err(|err| illegal_argument(format!("Unable to truncate: {err}")))?;
        Ok(Self { inner: rounded })
    }
}

impl fmt::Display for LocalDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&java_date_time_text(self.inner))
    }
}

// ---------------------------------------------------------------------------
// ZonedDateTime
// ---------------------------------------------------------------------------

/// Java `java.time.ZonedDateTime` backed by [`jiff::ZonedDateTime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZonedDateTime {
    inner: JiffZoned,
    /// Borrowed for the zone of `doc['date'].value`, which is made for every document.
    zone_id: Option<Cow<'static, str>>,
}

impl ZonedDateTime {
    /// Java `ZonedDateTime.now()`.
    #[must_use]
    pub fn now() -> Self {
        let inner = JiffZoned::now();
        let zone_id = inner
            .time_zone()
            .iana_name()
            .map(|name| Cow::Owned(name.to_owned()));
        Self { inner, zone_id }
    }

    fn with_inner(&self, inner: JiffZoned) -> Self {
        Self {
            inner,
            zone_id: self.zone_id.clone(),
        }
    }

    /// Creates a zoned date-time from civil components and a zone.
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: i32,
        nano: i32,
        zone: &ZoneId,
    ) -> Result<Self, ScriptError> {
        let local = LocalDateTime::new(year, month, day, hour, minute, second, nano)?;
        local.at_zone(zone)
    }

    /// Java `ZonedDateTime.of(LocalDateTime, ZoneId)`.
    pub fn of_local_time(local: LocalDateTime, zone: &ZoneId) -> Result<Self, ScriptError> {
        local.at_zone(zone)
    }

    /// Java `ZonedDateTime.ofInstant(Instant, ZoneId)`.
    #[must_use]
    pub fn of_instant(instant: Instant, zone: &ZoneId) -> Self {
        instant.at_zone(zone)
    }

    /// Builds the UTC-offset (`Z`) value that `doc['date'].value` yields from epoch milliseconds.
    pub fn of_epoch_millis_utc(millis: i64) -> Result<Self, ScriptError> {
        let stamp = Timestamp::from_millisecond(millis)
            .map_err(|_| illegal_argument("instant exceeds supported range"))?;
        Ok(Self {
            inner: stamp.to_zoned_datetime(TimeZone::UTC),
            zone_id: Some(Cow::Borrowed("Z")),
        })
    }

    /// Builds the UTC-offset (`Z`) value that `doc['date_nanos'].value` yields from epoch
    /// nanoseconds.
    pub fn of_epoch_nanos_utc(nanos: i64) -> Result<Self, ScriptError> {
        let stamp = Timestamp::from_nanosecond(i128::from(nanos))
            .map_err(|_| illegal_argument("instant exceeds supported range"))?;
        Ok(Self {
            inner: stamp.to_zoned_datetime(TimeZone::UTC),
            zone_id: Some(Cow::Borrowed("Z")),
        })
    }

    /// Creates from a jiff zoned date-time.
    #[must_use]
    pub fn from_jiff(inner: JiffZoned) -> Self {
        let zone_id = inner
            .time_zone()
            .iana_name()
            .map(|name| Cow::Owned(name.to_owned()));
        Self { inner, zone_id }
    }

    /// Returns the wrapped jiff zoned date-time.
    #[must_use]
    pub const fn to_jiff(&self) -> &JiffZoned {
        &self.inner
    }

    /// Java `ZonedDateTime.parse(CharSequence)`.
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        if let Ok(inner) = text.parse::<JiffZoned>() {
            let zone_id = inner
                .time_zone()
                .iana_name()
                .map(|name| Cow::Owned(name.to_owned()));
            return Ok(Self { inner, zone_id });
        }
        if let Some((prefix, zone_name)) = split_iana_suffix(text)
            && let Ok(zone) = ZoneId::of(zone_name)
        {
            let parsed = if let Ok(timestamp) = prefix.parse::<Timestamp>() {
                timestamp.to_zoned_datetime(zone.tz.clone())
            } else if let Ok(datetime) = prefix.parse::<DateTime>() {
                datetime
                    .to_zoned_datetime(zone.tz.clone())
                    .map_err(|_| parse_error(format!("Text '{text}' could not be parsed")))?
            } else {
                return Err(parse_error(format!(
                    "Text '{text}' could not be parsed as a ZonedDateTime"
                )));
            };
            return Ok(Self {
                inner: parsed,
                zone_id: Some(Cow::Owned(zone.id)),
            });
        }
        if let Ok(timestamp) = text.parse::<Timestamp>() {
            // The zone is the offset of the text.
            let offset = text
                .rfind(['+', '-'])
                .filter(|at| text[..*at].contains(['T', 't']))
                .and_then(|at| ZoneId::of(&text[at..]).ok());
            if let Some(zone) = offset {
                return Ok(Self {
                    inner: timestamp.to_zoned_datetime(zone.tz),
                    zone_id: Some(Cow::Owned(zone.id)),
                });
            }
            return Ok(Self {
                inner: timestamp.to_zoned_datetime(TimeZone::UTC),
                zone_id: Some(Cow::Borrowed("Z")),
            });
        }
        if let Ok(datetime) = text.parse::<DateTime>() {
            return datetime
                .to_zoned_datetime(TimeZone::UTC)
                .map(|inner| Self {
                    inner,
                    zone_id: Some(Cow::Borrowed("UTC")),
                })
                .map_err(|_| parse_error(format!("Text '{text}' could not be parsed")));
        }
        Err(parse_error(format!(
            "Text '{text}' could not be parsed as a ZonedDateTime"
        )))
    }

    /// Parses using a compiled [`DateTimeFormatter`].
    pub fn parse_with_formatter(
        text: &str,
        formatter: &DateTimeFormatter,
    ) -> Result<Self, ScriptError> {
        formatter.parse_zoned(text)
    }

    /// Parses using a Java pattern string.
    pub fn parse_pattern(text: &str, pattern: &str) -> Result<Self, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.parse_zoned(text)
    }

    /// Formats with a compiled [`DateTimeFormatter`].
    pub fn format_with(&self, formatter: &DateTimeFormatter) -> Result<String, ScriptError> {
        formatter.format_zoned(self)
    }

    /// Formats with a Java pattern string.
    pub fn format(&self, pattern: &str) -> Result<String, ScriptError> {
        DateTimeFormatter::of_pattern(pattern)?.format_zoned(self)
    }

    /// Java `ZonedDateTime.getYear()`.
    #[must_use]
    pub fn get_year(&self) -> i32 {
        i32::from(self.inner.year())
    }

    /// Java `ZonedDateTime.getMonthValue()`.
    #[must_use]
    pub fn get_month_value(&self) -> i32 {
        i32::from(self.inner.month())
    }

    /// Java `ZonedDateTime.getMonth()`.
    pub fn get_month(&self) -> Result<Month, ScriptError> {
        Month::from_number(self.inner.month())
    }

    /// Java `ZonedDateTime.getDayOfMonth()`.
    #[must_use]
    pub fn get_day_of_month(&self) -> i32 {
        i32::from(self.inner.day())
    }

    /// Java `ZonedDateTime.getDayOfYear()`.
    #[must_use]
    pub fn get_day_of_year(&self) -> i32 {
        i32::from(self.inner.day_of_year())
    }

    /// Java `ZonedDateTime.getDayOfWeek()`.
    #[must_use]
    pub fn get_day_of_week(&self) -> DayOfWeek {
        DayOfWeek::from_jiff(self.inner.weekday())
    }

    /// Java `ZonedDateTime.getHour()`.
    #[must_use]
    pub fn get_hour(&self) -> i32 {
        i32::from(self.inner.hour())
    }

    /// Java `ZonedDateTime.getMinute()`.
    #[must_use]
    pub fn get_minute(&self) -> i32 {
        i32::from(self.inner.minute())
    }

    /// Java `ZonedDateTime.getSecond()`.
    #[must_use]
    pub fn get_second(&self) -> i32 {
        i32::from(self.inner.second())
    }

    /// Java `ZonedDateTime.getNano()`.
    #[must_use]
    pub fn get_nano(&self) -> i32 {
        self.inner.subsec_nanosecond()
    }

    /// Java `ZonedDateTime.toInstant()`.
    #[must_use]
    pub fn to_instant(&self) -> Instant {
        Instant {
            inner: self.inner.timestamp(),
        }
    }

    /// Java `ZonedDateTime.toEpochSecond()`.
    #[must_use]
    pub fn to_epoch_second(&self) -> i64 {
        self.inner.timestamp().as_second()
    }

    /// Java `ZonedDateTime.toEpochMilli()`.
    #[must_use]
    pub fn to_epoch_milli(&self) -> i64 {
        self.inner.timestamp().as_millisecond()
    }

    /// Java `ZonedDateTime.toLocalDate()`.
    #[must_use]
    pub fn to_local_date(&self) -> LocalDate {
        LocalDate {
            inner: self.inner.date(),
        }
    }

    /// Java `ZonedDateTime.toLocalTime()`.
    #[must_use]
    pub fn to_local_time(&self) -> LocalTime {
        LocalTime {
            inner: self.inner.time(),
        }
    }

    /// Java `ZonedDateTime.toLocalDateTime()`.
    #[must_use]
    pub fn to_local_date_time(&self) -> LocalDateTime {
        LocalDateTime {
            inner: self.inner.datetime(),
        }
    }

    /// Java `ZonedDateTime.getZone()`.
    #[must_use]
    pub fn get_zone(&self) -> ZoneId {
        let tz = self.inner.time_zone().clone();
        if let Some(id) = &self.zone_id {
            return ZoneId {
                id: id.to_string(),
                tz,
            };
        }
        if let Some(name) = tz.iana_name() {
            return ZoneId {
                id: name.to_owned(),
                tz,
            };
        }
        let offset = self.get_offset();
        ZoneId {
            id: if offset.seconds == 0 && tz.is_unknown() {
                "UTC".to_owned()
            } else {
                offset.id()
            },
            tz,
        }
    }

    /// Java `ZonedDateTime.getOffset()`.
    #[must_use]
    pub fn get_offset(&self) -> ZoneOffset {
        ZoneOffset {
            seconds: self.inner.offset().seconds(),
        }
    }

    /// Java `ZonedDateTime.withZoneSameInstant(ZoneId)`.
    #[must_use]
    pub fn with_zone_same_instant(&self, zone: &ZoneId) -> Self {
        Self {
            inner: self.inner.with_time_zone(zone.tz.clone()),
            zone_id: Some(Cow::Owned(zone.id.clone())),
        }
    }

    fn checked_add_span(&self, span: Span) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(span)
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("ZonedDateTime arithmetic overflow: {err}")))
    }

    fn checked_sub_span(&self, span: Span) -> Result<Self, ScriptError> {
        self.inner
            .checked_sub(span)
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("ZonedDateTime arithmetic overflow: {err}")))
    }

    /// Java `ZonedDateTime.plusDays(long)` (calendar-aware across DST).
    pub fn plus_days(&self, days: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_days(days)
            .map_err(|_| illegal_argument("day count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusDays(long)`.
    pub fn minus_days(&self, days: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_days(days)
            .map_err(|_| illegal_argument("day count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plusWeeks(long)`.
    pub fn plus_weeks(&self, weeks: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_weeks(weeks)
            .map_err(|_| illegal_argument("week count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusWeeks(long)`.
    pub fn minus_weeks(&self, weeks: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_weeks(weeks)
            .map_err(|_| illegal_argument("week count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plusMonths(long)`.
    pub fn plus_months(&self, months: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_months(months)
            .map_err(|_| illegal_argument("month count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusMonths(long)`.
    pub fn minus_months(&self, months: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_months(months)
            .map_err(|_| illegal_argument("month count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plusYears(long)`.
    pub fn plus_years(&self, years: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_years(years)
            .map_err(|_| illegal_argument("year count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusYears(long)`.
    pub fn minus_years(&self, years: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_years(years)
            .map_err(|_| illegal_argument("year count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plusHours(long)`.
    pub fn plus_hours(&self, hours: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_hours(hours)
            .map_err(|_| illegal_argument("hour count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusHours(long)`.
    pub fn minus_hours(&self, hours: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_hours(hours)
            .map_err(|_| illegal_argument("hour count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plusMinutes(long)`.
    pub fn plus_minutes(&self, minutes: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_minutes(minutes)
            .map_err(|_| illegal_argument("minute count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusMinutes(long)`.
    pub fn minus_minutes(&self, minutes: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_minutes(minutes)
            .map_err(|_| illegal_argument("minute count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plusSeconds(long)`.
    pub fn plus_seconds(&self, seconds: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_seconds(seconds)
            .map_err(|_| illegal_argument("second count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusSeconds(long)`.
    pub fn minus_seconds(&self, seconds: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_seconds(seconds)
            .map_err(|_| illegal_argument("second count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plusNanos(long)`.
    pub fn plus_nanos(&self, nanos: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_nanoseconds(nanos)
            .map_err(|_| illegal_argument("nanosecond count out of range"))?;
        self.checked_add_span(span)
    }

    /// Java `ZonedDateTime.minusNanos(long)`.
    pub fn minus_nanos(&self, nanos: i64) -> Result<Self, ScriptError> {
        let span = Span::new()
            .try_nanoseconds(nanos)
            .map_err(|_| illegal_argument("nanosecond count out of range"))?;
        self.checked_sub_span(span)
    }

    /// Java `ZonedDateTime.plus(TemporalAmount)` (accepts [`Duration`] or [`Period`]).
    pub fn plus<A: TemporalAmount>(&self, amount: A) -> Result<Self, ScriptError> {
        match amount.into_amount() {
            TemporalAmountKind::Duration(duration) => self
                .inner
                .checked_add(duration.inner)
                .map(|inner| self.with_inner(inner))
                .map_err(|err| {
                    illegal_argument(format!("ZonedDateTime arithmetic overflow: {err}"))
                }),
            TemporalAmountKind::Period(period) => self.checked_add_span(period.to_span()?),
        }
    }

    /// Java `ZonedDateTime.minus(TemporalAmount)` (accepts [`Duration`] or [`Period`]).
    pub fn minus<A: TemporalAmount>(&self, amount: A) -> Result<Self, ScriptError> {
        match amount.into_amount() {
            TemporalAmountKind::Duration(duration) => {
                let negated = duration
                    .inner
                    .checked_neg()
                    .ok_or_else(|| illegal_argument("duration overflow"))?;
                self.inner
                    .checked_add(negated)
                    .map(|inner| self.with_inner(inner))
                    .map_err(|err| {
                        illegal_argument(format!("ZonedDateTime arithmetic overflow: {err}"))
                    })
            }
            TemporalAmountKind::Period(period) => self.checked_sub_span(period.to_span()?),
        }
    }

    /// Adds a `Period` (calendar amount).
    pub fn plus_period(&self, period: &Period) -> Result<Self, ScriptError> {
        self.checked_add_span(period.to_span()?)
    }

    /// Subtracts a `Period` (calendar amount).
    pub fn minus_period(&self, period: &Period) -> Result<Self, ScriptError> {
        self.checked_sub_span(period.to_span()?)
    }

    /// Alias for [`ZonedDateTime::plus`].
    pub fn plus_temporal<A: TemporalAmount>(&self, amount: A) -> Result<Self, ScriptError> {
        self.plus(amount)
    }

    /// Alias for [`ZonedDateTime::minus`].
    pub fn minus_temporal<A: TemporalAmount>(&self, amount: A) -> Result<Self, ScriptError> {
        self.minus(amount)
    }

    /// Java `ZonedDateTime.withYear(int)`.
    pub fn with_year(&self, year: i32) -> Result<Self, ScriptError> {
        let year = i16::try_from(year).map_err(|_| illegal_argument("invalid year"))?;
        self.inner
            .with()
            .year(year)
            .build()
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("Invalid ZonedDateTime: {err}")))
    }

    /// Java `ZonedDateTime.withMonth(int)`.
    pub fn with_month(&self, month: i32) -> Result<Self, ScriptError> {
        let month = i8::try_from(month).map_err(|_| illegal_argument("invalid month"))?;
        self.inner
            .with()
            .month(month)
            .build()
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("Invalid ZonedDateTime: {err}")))
    }

    /// Java `ZonedDateTime.withDayOfMonth(int)`.
    pub fn with_day_of_month(&self, day: i32) -> Result<Self, ScriptError> {
        let day = i8::try_from(day).map_err(|_| illegal_argument("invalid day"))?;
        self.inner
            .with()
            .day(day)
            .build()
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("Invalid ZonedDateTime: {err}")))
    }

    /// Java `ZonedDateTime.withHour(int)`.
    pub fn with_hour(&self, hour: i32) -> Result<Self, ScriptError> {
        let hour = i8::try_from(hour).map_err(|_| illegal_argument("invalid hour"))?;
        self.inner
            .with()
            .hour(hour)
            .build()
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("Invalid ZonedDateTime: {err}")))
    }

    /// Java `ZonedDateTime.withMinute(int)`.
    pub fn with_minute(&self, minute: i32) -> Result<Self, ScriptError> {
        let minute = i8::try_from(minute).map_err(|_| illegal_argument("invalid minute"))?;
        self.inner
            .with()
            .minute(minute)
            .build()
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("Invalid ZonedDateTime: {err}")))
    }

    /// Java `ZonedDateTime.withSecond(int)`.
    pub fn with_second(&self, second: i32) -> Result<Self, ScriptError> {
        let second = i8::try_from(second).map_err(|_| illegal_argument("invalid second"))?;
        self.inner
            .with()
            .second(second)
            .build()
            .map(|inner| self.with_inner(inner))
            .map_err(|err| illegal_argument(format!("Invalid ZonedDateTime: {err}")))
    }

    /// Java `ZonedDateTime.isBefore(ZonedDateTime)` (instant comparison).
    #[must_use]
    pub fn is_before(&self, other: &ZonedDateTime) -> bool {
        self.inner.timestamp() < other.inner.timestamp()
    }

    /// Java `ZonedDateTime.isAfter(ZonedDateTime)` (instant comparison).
    #[must_use]
    pub fn is_after(&self, other: &ZonedDateTime) -> bool {
        self.inner.timestamp() > other.inner.timestamp()
    }

    /// Java `ZonedDateTime.isEqual(ZonedDateTime)` (instant comparison).
    #[must_use]
    pub fn is_equal(&self, other: &ZonedDateTime) -> bool {
        self.inner.timestamp() == other.inner.timestamp()
    }

    /// Java `ZonedDateTime.compareTo(ZonedDateTime)`.
    #[must_use]
    pub fn compare_to(&self, other: &ZonedDateTime) -> i32 {
        self.inner
            .timestamp()
            .cmp(&other.inner.timestamp())
            .then_with(|| self.inner.datetime().cmp(&other.inner.datetime()))
            .then_with(|| self.get_zone().id().cmp(other.get_zone().id()))
            .to_i32()
    }

    /// Java `ZonedDateTime.until(ZonedDateTime, ChronoUnit)`.
    pub fn until(&self, other: &ZonedDateTime, unit: ChronoUnit) -> Result<i64, ScriptError> {
        match unit {
            ChronoUnit::Months
            | ChronoUnit::Years
            | ChronoUnit::Decades
            | ChronoUnit::Centuries
            | ChronoUnit::Millenniums => {
                let start = self.to_local_date_time();
                let end = other
                    .with_zone_same_instant(&self.get_zone())
                    .to_local_date_time();
                start.until(&end, unit)
            }
            ChronoUnit::Days | ChronoUnit::Weeks => {
                let start = self.to_local_date_time();
                let end = other
                    .with_zone_same_instant(&self.get_zone())
                    .to_local_date_time();
                start.until(&end, unit)
            }
            _ => {
                let start = self.to_instant();
                let end = other.to_instant();
                start.until(&end, unit)
            }
        }
    }

    /// Java `ZonedDateTime.truncatedTo(ChronoUnit)`.
    pub fn truncated_to(&self, unit: ChronoUnit) -> Result<Self, ScriptError> {
        let unit = unit.jiff_unit()?;
        let rounded = self
            .inner
            .round(
                jiff::ZonedDateTimeRound::new()
                    .smallest(unit)
                    .mode(RoundMode::Floor),
            )
            .map_err(|err| illegal_argument(format!("Unable to truncate: {err}")))?;
        Ok(self.with_inner(rounded))
    }
}

impl fmt::Display for ZonedDateTime {
    /// Java `ZonedDateTime.toString()`: local date-time, offset, and `[zone]` for region zones.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = java_date_time_text(self.inner.datetime());
        let offset = self.get_offset().id();
        out.push_str(&offset);
        let zone = self.get_zone();
        if zone.id() != offset && zone.id() != "Z" {
            out.push('[');
            out.push_str(zone.id());
            out.push(']');
        }
        f.write_str(&out)
    }
}

trait OrderingExt {
    fn to_i32(self) -> i32;
}

impl OrderingExt for Ordering {
    fn to_i32(self) -> i32 {
        match self {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Duration, Period, TemporalAmount
// ---------------------------------------------------------------------------

/// Java `java.time.Duration` (seconds + nanosecond precision, signed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Duration {
    inner: SignedDuration,
}

impl Duration {
    /// Java `Duration.ZERO`.
    pub const ZERO: Duration = Duration {
        inner: SignedDuration::ZERO,
    };

    fn from_total_nanos(total: i128) -> Result<Self, ScriptError> {
        let secs = total.div_euclid(1_000_000_000);
        let nanos = total.rem_euclid(1_000_000_000) as i32;
        let secs = i64::try_from(secs).map_err(|_| illegal_argument("duration overflow"))?;
        Ok(Self {
            inner: SignedDuration::new(secs, nanos),
        })
    }

    fn total_nanos(self) -> i128 {
        self.inner.as_nanos()
    }

    /// Java `Duration.ofSeconds(long)`.
    pub fn of_seconds(seconds: i64) -> Result<Self, ScriptError> {
        Ok(Self {
            inner: SignedDuration::from_secs(seconds),
        })
    }

    /// Java `Duration.ofSeconds(long, long nanoAdjustment)`.
    pub fn of_seconds_nanos(seconds: i64, nano_adjustment: i64) -> Result<Self, ScriptError> {
        let total = i128::from(seconds) * 1_000_000_000_i128 + i128::from(nano_adjustment);
        Self::from_total_nanos(total)
    }

    /// Java `Duration.ofMillis(long)`.
    pub fn of_millis(millis: i64) -> Result<Self, ScriptError> {
        Ok(Self {
            inner: SignedDuration::from_millis(millis),
        })
    }

    /// Java `Duration.ofNanos(long)`.
    pub fn of_nanos(nanos: i64) -> Result<Self, ScriptError> {
        Ok(Self {
            inner: SignedDuration::from_nanos(nanos),
        })
    }

    /// Java `Duration.ofMinutes(long)`.
    pub fn of_minutes(minutes: i64) -> Result<Self, ScriptError> {
        Ok(Self {
            inner: SignedDuration::from_mins(minutes),
        })
    }

    /// Java `Duration.ofHours(long)`.
    pub fn of_hours(hours: i64) -> Result<Self, ScriptError> {
        Ok(Self {
            inner: SignedDuration::from_hours(hours),
        })
    }

    /// Java `Duration.ofDays(long)` (24-hour days).
    pub fn of_days(days: i64) -> Result<Self, ScriptError> {
        let seconds = days
            .checked_mul(86_400)
            .ok_or_else(|| illegal_argument("duration overflow"))?;
        Ok(Self {
            inner: SignedDuration::from_secs(seconds),
        })
    }

    /// Java `Duration.parse(CharSequence)` (ISO-8601 `PnDTnHnMnS`).
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let total = parse_iso_duration_nanos(text)?;
        Self::from_total_nanos(total)
    }

    /// Java `Duration.between(Instant, Instant)`.
    pub fn between(start: Instant, end: Instant) -> Result<Self, ScriptError> {
        Self::from_total_nanos(end.inner.as_nanosecond() - start.inner.as_nanosecond())
    }

    /// Java `Duration.getSeconds()` (normalized floor seconds).
    pub fn get_seconds(self) -> i64 {
        i64::try_from(self.total_nanos().div_euclid(1_000_000_000)).unwrap_or(0)
    }

    /// Java `Duration.getNano()` (normalized `0..1_000_000_000`).
    pub fn get_nano(self) -> i32 {
        self.total_nanos().rem_euclid(1_000_000_000) as i32
    }

    /// Java `Duration.toMillis()`.
    pub fn to_millis(self) -> i64 {
        self.inner.as_millis().try_into().unwrap_or_else(|_| {
            if self.inner.as_millis() < 0 {
                i64::MIN
            } else {
                i64::MAX
            }
        })
    }

    /// Java `Duration.toNanos()`.
    pub fn to_nanos(self) -> i64 {
        self.total_nanos().try_into().unwrap_or_else(|_| {
            if self.total_nanos() < 0 {
                i64::MIN
            } else {
                i64::MAX
            }
        })
    }

    /// Java `Duration.toSeconds()`.
    pub fn to_seconds(self) -> i64 {
        self.get_seconds()
    }

    /// Java `Duration.toMinutes()`.
    pub fn to_minutes(self) -> i64 {
        let value = self.total_nanos() / (60_i128 * 1_000_000_000);
        i64::try_from(value).unwrap_or(0)
    }

    /// Java `Duration.toHours()`.
    pub fn to_hours(self) -> i64 {
        let value = self.total_nanos() / (3_600_i128 * 1_000_000_000);
        i64::try_from(value).unwrap_or(0)
    }

    /// Java `Duration.toDays()`.
    pub fn to_days(self) -> i64 {
        let value = self.total_nanos() / (86_400_i128 * 1_000_000_000);
        i64::try_from(value).unwrap_or(0)
    }

    /// Java `Duration.isZero()`.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.inner.is_zero()
    }

    /// Java `Duration.isNegative()`.
    #[must_use]
    pub fn is_negative(self) -> bool {
        self.inner.is_negative()
    }

    /// Java `Duration.plus(Duration)`.
    pub fn plus(self, other: &Duration) -> Result<Self, ScriptError> {
        self.inner
            .checked_add(other.inner)
            .map(|inner| Self { inner })
            .ok_or_else(|| illegal_argument("duration overflow"))
    }

    /// Java `Duration.minus(Duration)`.
    pub fn minus(self, other: &Duration) -> Result<Self, ScriptError> {
        self.inner
            .checked_sub(other.inner)
            .map(|inner| Self { inner })
            .ok_or_else(|| illegal_argument("duration overflow"))
    }

    /// Java `Duration.plusSeconds(long)`.
    pub fn plus_seconds(self, seconds: i64) -> Result<Self, ScriptError> {
        self.plus(&Self::of_seconds(seconds)?)
    }

    /// Java `Duration.minusSeconds(long)`.
    pub fn minus_seconds(self, seconds: i64) -> Result<Self, ScriptError> {
        self.minus(&Self::of_seconds(seconds)?)
    }

    /// Java `Duration.plusMillis(long)`.
    pub fn plus_millis(self, millis: i64) -> Result<Self, ScriptError> {
        self.plus(&Self::of_millis(millis)?)
    }

    /// Java `Duration.negated()`.
    pub fn negated(self) -> Result<Self, ScriptError> {
        self.inner
            .checked_neg()
            .map(|inner| Self { inner })
            .ok_or_else(|| illegal_argument("duration overflow"))
    }

    /// Java `Duration.compareTo(Duration)`.
    #[must_use]
    pub fn compare_to(self, other: &Duration) -> i32 {
        self.total_nanos().cmp(&other.total_nanos()).to_i32()
    }

    /// Java-style ISO-8601 rendering (`PT1H30M`).
    #[must_use]
    pub fn to_iso_string(self) -> String {
        let total = self.total_nanos();
        if total == 0 {
            return "PT0S".to_owned();
        }
        let (seconds, nanos) = (
            total / 1_000_000_000,
            (total % 1_000_000_000).unsigned_abs(),
        );
        let (hours, minutes, rest) = (seconds / 3_600, seconds % 3_600 / 60, seconds % 60);
        let mut out = "PT".to_owned();
        if hours != 0 {
            out.push_str(&format!("{hours}H"));
        }
        if minutes != 0 {
            out.push_str(&format!("{minutes}M"));
        }
        if rest != 0 || nanos != 0 {
            // Every part has the sign of the whole.
            if total < 0 {
                out.push('-');
            }
            out.push_str(&rest.unsigned_abs().to_string());
            if nanos != 0 {
                out.push('.');
                out.push_str(format!("{nanos:09}").trim_end_matches('0'));
            }
            out.push('S');
        }
        out
    }
}

impl fmt::Display for Duration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_iso_string())
    }
}

fn parse_iso_duration_nanos(text: &str) -> Result<i128, ScriptError> {
    let (sign, rest) = if let Some(rest) = text.strip_prefix('-') {
        (-1_i128, rest)
    } else if let Some(rest) = text.strip_prefix('+') {
        (1_i128, rest)
    } else {
        (1_i128, text)
    };
    let Some(mut rest) = rest.strip_prefix('P') else {
        return Err(parse_error(format!(
            "Text cannot be parsed to a Duration: {text}"
        )));
    };
    if rest.is_empty() {
        return Err(parse_error(format!(
            "Text cannot be parsed to a Duration: {text}"
        )));
    }
    let mut total_seconds: i128 = 0;
    let mut nanos: i128 = 0;
    let mut in_time = false;
    let mut saw_component = false;
    while !rest.is_empty() {
        if let Some(after_t) = rest.strip_prefix('T') {
            if in_time || after_t.is_empty() {
                return Err(parse_error(format!(
                    "Text cannot be parsed to a Duration: {text}"
                )));
            }
            in_time = true;
            rest = after_t;
            continue;
        }
        let digit_len = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digit_len == 0 {
            return Err(parse_error(format!(
                "Text cannot be parsed to a Duration: {text}"
            )));
        }
        let int_part = &rest[..digit_len];
        rest = &rest[digit_len..];
        let mut fraction_nanos = 0_i128;
        let mut has_fraction = false;
        if let Some(after_dot) = rest.strip_prefix('.') {
            let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
            if frac_len == 0 || frac_len > 9 {
                return Err(parse_error(format!(
                    "Text cannot be parsed to a Duration: {text}"
                )));
            }
            has_fraction = true;
            let frac = &after_dot[..frac_len];
            let mut value: i128 = frac
                .parse()
                .map_err(|_| parse_error("invalid duration fraction"))?;
            for _ in frac_len..9 {
                value *= 10;
            }
            fraction_nanos = value;
            rest = &after_dot[frac_len..];
        }
        let Some(unit) = rest.chars().next() else {
            return Err(parse_error(format!(
                "Text cannot be parsed to a Duration: {text}"
            )));
        };
        rest = &rest[unit.len_utf8()..];
        let int_value: i128 = int_part
            .parse()
            .map_err(|_| parse_error("invalid duration component"))?;
        saw_component = true;
        if !in_time {
            if unit != 'D' || has_fraction {
                return Err(parse_error(format!(
                    "Text cannot be parsed to a Duration: {text}"
                )));
            }
            total_seconds = total_seconds
                .checked_add(int_value * 86_400)
                .ok_or_else(|| illegal_argument("duration overflow"))?;
        } else {
            let mult = match unit {
                'H' => 3_600_i128,
                'M' => 60_i128,
                'S' => 1_i128,
                _ => {
                    return Err(parse_error(format!(
                        "Text cannot be parsed to a Duration: {text}"
                    )));
                }
            };
            if has_fraction && unit != 'S' {
                return Err(parse_error(format!(
                    "Text cannot be parsed to a Duration: {text}"
                )));
            }
            total_seconds = total_seconds
                .checked_add(int_value * mult)
                .ok_or_else(|| illegal_argument("duration overflow"))?;
            if has_fraction {
                nanos += fraction_nanos;
            }
        }
    }
    if !saw_component {
        return Err(parse_error(format!(
            "Text cannot be parsed to a Duration: {text}"
        )));
    }
    let total = total_seconds
        .checked_mul(1_000_000_000)
        .and_then(|v| v.checked_add(nanos))
        .ok_or_else(|| illegal_argument("duration overflow"))?;
    Ok(total * sign)
}

/// Java `java.time.Period` (years, months, days).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Period {
    years: i32,
    months: i32,
    days: i32,
}

impl Period {
    /// Java `Period.ZERO`.
    pub const ZERO: Period = Period {
        years: 0,
        months: 0,
        days: 0,
    };

    /// Java `Period.of(int years, int months, int days)`.
    #[must_use]
    pub const fn of(years: i32, months: i32, days: i32) -> Self {
        Self {
            years,
            months,
            days,
        }
    }

    /// Java `Period.ofYears(int)`.
    #[must_use]
    pub const fn of_years(years: i32) -> Self {
        Self::of(years, 0, 0)
    }

    /// Java `Period.ofMonths(int)`.
    #[must_use]
    pub const fn of_months(months: i32) -> Self {
        Self::of(0, months, 0)
    }

    /// Java `Period.ofDays(int)`.
    #[must_use]
    pub const fn of_days(days: i32) -> Self {
        Self::of(0, 0, days)
    }

    /// Java `Period.ofWeeks(int)`.
    pub fn of_weeks(weeks: i32) -> Result<Self, ScriptError> {
        let days = weeks
            .checked_mul(7)
            .ok_or_else(|| illegal_argument("period overflow"))?;
        Ok(Self::of_days(days))
    }

    /// Java `Period.parse(CharSequence)` (ISO-8601 `PnYnMnD` / `PnW`).
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let span: Span = text
            .parse()
            .map_err(|_| parse_error(format!("Text cannot be parsed to a Period: {text}")))?;
        if span.get_hours() != 0
            || span.get_minutes() != 0
            || span.get_seconds() != 0
            || span.get_milliseconds() != 0
            || span.get_microseconds() != 0
            || span.get_nanoseconds() != 0
        {
            return Err(parse_error(format!(
                "Text cannot be parsed to a Period: {text}"
            )));
        }
        let years = i32::from(span.get_years());
        let months = span.get_months();
        let days = span
            .get_days()
            .checked_add(
                span.get_weeks()
                    .checked_mul(7)
                    .ok_or_else(|| illegal_argument("period overflow"))?,
            )
            .ok_or_else(|| illegal_argument("period overflow"))?;
        Ok(Self {
            years,
            months,
            days,
        })
    }

    /// Java `Period.between(LocalDate, LocalDate)`.
    pub fn between(start: LocalDate, end: LocalDate) -> Result<Self, ScriptError> {
        let span = start
            .inner
            .until(DateDifference::new(end.inner).largest(Unit::Year))
            .map_err(|err| illegal_argument(format!("Invalid Period: {err}")))?;
        Ok(Self {
            years: i32::from(span.get_years()),
            months: span.get_months(),
            days: span.get_days(),
        })
    }

    /// Java `Period.getYears()`.
    #[must_use]
    pub const fn get_years(self) -> i32 {
        self.years
    }

    /// Java `Period.getMonths()`.
    #[must_use]
    pub const fn get_months(self) -> i32 {
        self.months
    }

    /// Java `Period.getDays()`.
    #[must_use]
    pub const fn get_days(self) -> i32 {
        self.days
    }

    /// Java `Period.isZero()`.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.years == 0 && self.months == 0 && self.days == 0
    }

    /// Java `Period.isNegative()`.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.years < 0 || self.months < 0 || self.days < 0
    }

    /// Converts this period into a jiff calendar [`Span`].
    pub fn to_span(self) -> Result<Span, ScriptError> {
        Span::new()
            .try_years(i64::from(self.years))
            .and_then(|span| span.try_months(i64::from(self.months)))
            .and_then(|span| span.try_days(i64::from(self.days)))
            .map_err(|_| illegal_argument("period out of range"))
    }

    /// Java `Period.plus(Period)`.
    pub fn plus(self, other: &Period) -> Result<Self, ScriptError> {
        Ok(Self {
            years: self
                .years
                .checked_add(other.years)
                .ok_or_else(|| illegal_argument("period overflow"))?,
            months: self
                .months
                .checked_add(other.months)
                .ok_or_else(|| illegal_argument("period overflow"))?,
            days: self
                .days
                .checked_add(other.days)
                .ok_or_else(|| illegal_argument("period overflow"))?,
        })
    }

    /// Java `Period.minus(Period)`.
    pub fn minus(self, other: &Period) -> Result<Self, ScriptError> {
        Ok(Self {
            years: self
                .years
                .checked_sub(other.years)
                .ok_or_else(|| illegal_argument("period overflow"))?,
            months: self
                .months
                .checked_sub(other.months)
                .ok_or_else(|| illegal_argument("period overflow"))?,
            days: self
                .days
                .checked_sub(other.days)
                .ok_or_else(|| illegal_argument("period overflow"))?,
        })
    }

    /// Java `Period.negated()`.
    pub fn negated(self) -> Result<Self, ScriptError> {
        Ok(Self {
            years: self
                .years
                .checked_neg()
                .ok_or_else(|| illegal_argument("period overflow"))?,
            months: self
                .months
                .checked_neg()
                .ok_or_else(|| illegal_argument("period overflow"))?,
            days: self
                .days
                .checked_neg()
                .ok_or_else(|| illegal_argument("period overflow"))?,
        })
    }

    /// Java `Period.multipliedBy(int)`.
    pub fn multiplied_by(self, scalar: i32) -> Result<Self, ScriptError> {
        Ok(Self {
            years: self
                .years
                .checked_mul(scalar)
                .ok_or_else(|| illegal_argument("period overflow"))?,
            months: self
                .months
                .checked_mul(scalar)
                .ok_or_else(|| illegal_argument("period overflow"))?,
            days: self
                .days
                .checked_mul(scalar)
                .ok_or_else(|| illegal_argument("period overflow"))?,
        })
    }
}

impl fmt::Display for Period {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = String::new();
        let negative = self.years < 0 || self.months < 0 || self.days < 0;
        if negative {
            out.push('-');
        }
        out.push('P');
        if self.years != 0 {
            out.push_str(&format!("{}Y", self.years.abs()));
        }
        if self.months != 0 {
            out.push_str(&format!("{}M", self.months.abs()));
        }
        if self.days != 0 {
            out.push_str(&format!("{}D", self.days.abs()));
        }
        if self.years == 0 && self.months == 0 && self.days == 0 {
            out.push_str("0D");
        }
        f.write_str(&out)
    }
}

/// Internal representation of a temporal amount.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub enum TemporalAmountKind {
    /// Exact elapsed duration.
    Duration(Duration),
    /// Calendar period.
    Period(Period),
}

/// Trait for values accepted by [`ZonedDateTime::plus_temporal`].
pub trait TemporalAmount {
    /// Converts this amount into its internal representation.
    fn into_amount(self) -> TemporalAmountKind;
}

impl TemporalAmount for Duration {
    fn into_amount(self) -> TemporalAmountKind {
        TemporalAmountKind::Duration(self)
    }
}

impl TemporalAmount for &Duration {
    fn into_amount(self) -> TemporalAmountKind {
        TemporalAmountKind::Duration(*self)
    }
}

impl TemporalAmount for Period {
    fn into_amount(self) -> TemporalAmountKind {
        TemporalAmountKind::Period(self)
    }
}

impl TemporalAmount for &Period {
    fn into_amount(self) -> TemporalAmountKind {
        TemporalAmountKind::Period(*self)
    }
}

// ---------------------------------------------------------------------------
// DateTimeFormatter (Java pattern -> jiff strtime pattern)
// ---------------------------------------------------------------------------

/// Java `java.time.format.DateTimeFormatter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DateTimeFormatter {
    pattern: String,
    alternatives: Vec<String>,
}

#[derive(Debug, Clone)]
enum PatternNode {
    Literal(String),
    Field { letter: char, count: usize },
    Optional(Vec<PatternNode>),
}

impl DateTimeFormatter {
    /// Compiles a Java date-time pattern.
    pub fn of_pattern(pattern: impl Into<String>) -> Result<Self, ScriptError> {
        let pattern = pattern.into();
        let nodes = parse_pattern_nodes(&pattern)?;
        let mut alternatives = Vec::new();
        expand_pattern(&nodes, &mut alternatives)?;
        if alternatives.is_empty() {
            alternatives.push(String::new());
        }
        alternatives.dedup();
        Ok(Self {
            pattern,
            alternatives,
        })
    }

    /// Returns the original Java pattern string.
    #[must_use]
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    fn pattern_has_unquoted_letter(&self, target: char) -> bool {
        let mut chars = self.pattern.chars().peekable();
        let mut quoted = false;
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                } else {
                    quoted = !quoted;
                }
            } else if !quoted && ch == target {
                return true;
            }
        }
        false
    }

    fn adjust_utc_offset_literal(&self, mut formatted: String, offset_zero: bool) -> String {
        if !offset_zero {
            return formatted;
        }
        let has_x = self.pattern_has_unquoted_letter('x') || self.pattern_has_unquoted_letter('X');
        if !has_x {
            return formatted;
        }
        for suffix in ["+00:00", "+0000", "+00"] {
            if formatted.ends_with(suffix) {
                let new_len = formatted.len() - suffix.len();
                formatted.truncate(new_len);
                formatted.push('Z');
                break;
            }
        }
        formatted
    }

    /// Formats a [`ZonedDateTime`].
    pub fn format_zoned(&self, value: &ZonedDateTime) -> Result<String, ScriptError> {
        let mut last_err = None;
        for alternative in &self.alternatives {
            match strtime::format(alternative, &value.inner) {
                Ok(formatted) => {
                    return Ok(self.adjust_utc_offset_literal(
                        formatted,
                        value.get_offset().get_total_seconds() == 0,
                    ));
                }
                Err(err) => last_err = Some(err),
            }
        }
        Err(illegal_argument(format!(
            "Failed to format ZonedDateTime with pattern '{}': {}",
            self.pattern,
            last_err.map_or_else(|| "no viable format".to_owned(), |e| e.to_string())
        )))
    }

    /// Formats an [`Instant`] in UTC.
    pub fn format_instant(&self, value: &Instant) -> Result<String, ScriptError> {
        let zoned = value.at_zone(&ZoneId::utc());
        self.format_zoned(&zoned)
    }

    /// Formats a [`LocalDate`].
    pub fn format_local_date(&self, value: &LocalDate) -> Result<String, ScriptError> {
        let mut last_err = None;
        for alternative in &self.alternatives {
            match strtime::format(alternative, value.inner) {
                Ok(formatted) => return Ok(formatted),
                Err(err) => last_err = Some(err),
            }
        }
        Err(illegal_argument(format!(
            "Failed to format LocalDate with pattern '{}': {}",
            self.pattern,
            last_err.map_or_else(|| "no viable format".to_owned(), |e| e.to_string())
        )))
    }

    /// Formats a [`LocalDateTime`].
    pub fn format_local_date_time(&self, value: &LocalDateTime) -> Result<String, ScriptError> {
        let mut last_err = None;
        for alternative in &self.alternatives {
            match strtime::format(alternative, value.inner) {
                Ok(formatted) => return Ok(formatted),
                Err(err) => last_err = Some(err),
            }
        }
        Err(illegal_argument(format!(
            "Failed to format LocalDateTime with pattern '{}': {}",
            self.pattern,
            last_err.map_or_else(|| "no viable format".to_owned(), |e| e.to_string())
        )))
    }

    fn parse_broken_down(&self, input: &str) -> Result<strtime::BrokenDownTime, ScriptError> {
        let mut last_err = None;
        for alternative in &self.alternatives {
            match strtime::parse(alternative, input) {
                Ok(parsed) => return Ok(parsed),
                Err(err) => {
                    // jiff's `%:z`/`%z` offset parser may reject Java's `Z`
                    // shorthand; retry with the equivalent explicit offset.
                    if let Some(normalized) = normalize_trailing_z(input, alternative)
                        && let Ok(parsed) = strtime::parse(alternative, &normalized)
                    {
                        return Ok(parsed);
                    }
                    last_err = Some(err);
                }
            }
        }
        Err(parse_error(format!(
            "Text '{input}' could not be parsed with pattern '{}': {}",
            self.pattern,
            last_err.map_or_else(|| "no viable parse".to_owned(), |e| e.to_string())
        )))
    }

    /// Parses a [`ZonedDateTime`] with this pattern.
    pub fn parse_zoned(&self, input: &str) -> Result<ZonedDateTime, ScriptError> {
        let parsed = self.parse_broken_down(input)?;
        match parsed.to_zoned_datetime() {
            Ok(inner) => {
                let zone_id = inner
                    .time_zone()
                    .iana_name()
                    .map(|name| Cow::Owned(name.to_owned()));
                Ok(ZonedDateTime { inner, zone_id })
            }
            Err(_) => {
                if let Some(name) = parsed.iana_time_zone() {
                    let zone = ZoneId::of(name)?;
                    let datetime = parsed.to_datetime().map_err(|err| {
                        parse_error(format!("Unable to parse ZonedDateTime: {err}"))
                    })?;
                    let timestamp = if let Some(offset) = parsed.offset() {
                        offset.to_timestamp(datetime)
                    } else {
                        zone.tz.to_timestamp(datetime)
                    }
                    .map_err(|err| parse_error(format!("Unable to parse ZonedDateTime: {err}")))?;
                    let inner = timestamp.to_zoned_datetime(zone.tz.clone());
                    return Ok(ZonedDateTime {
                        inner,
                        zone_id: Some(Cow::Owned(zone.id)),
                    });
                }
                let datetime = parsed
                    .to_datetime()
                    .map_err(|err| parse_error(format!("Unable to parse ZonedDateTime: {err}")))?;
                datetime
                    .to_zoned_datetime(TimeZone::UTC)
                    .map(|inner| ZonedDateTime {
                        inner,
                        zone_id: Some(Cow::Borrowed("UTC")),
                    })
                    .map_err(|err| parse_error(format!("Unable to parse ZonedDateTime: {err}")))
            }
        }
    }

    /// Parses an [`Instant`] with this pattern.
    pub fn parse_instant(&self, input: &str) -> Result<Instant, ScriptError> {
        Ok(self.parse_zoned(input)?.to_instant())
    }

    /// Parses a [`LocalDate`] with this pattern.
    pub fn parse_local_date(&self, input: &str) -> Result<LocalDate, ScriptError> {
        let parsed = self.parse_broken_down(input)?;
        let date = parsed
            .to_date()
            .map_err(|err| parse_error(format!("Unable to parse LocalDate: {err}")))?;
        Ok(LocalDate { inner: date })
    }

    /// Parses a [`LocalDateTime`] with this pattern.
    pub fn parse_local_date_time(&self, input: &str) -> Result<LocalDateTime, ScriptError> {
        let parsed = self.parse_broken_down(input)?;
        let datetime = parsed
            .to_datetime()
            .map_err(|err| parse_error(format!("Unable to parse LocalDateTime: {err}")))?;
        Ok(LocalDateTime { inner: datetime })
    }

    /// Parses a [`LocalTime`] with this pattern.
    pub fn parse_local_time(&self, input: &str) -> Result<LocalTime, ScriptError> {
        let parsed = self.parse_broken_down(input)?;
        let time = parsed
            .to_time()
            .map_err(|err| parse_error(format!("Unable to parse LocalTime: {err}")))?;
        Ok(LocalTime { inner: time })
    }
}

impl fmt::Display for DateTimeFormatter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.pattern)
    }
}

fn split_iana_suffix(text: &str) -> Option<(&str, &str)> {
    let open = text.rfind('[')?;
    let zone = text.strip_suffix(']')?;
    if open >= zone.len() {
        return None;
    }
    let zone_name = &zone[open + 1..];
    if zone_name.is_empty() || zone_name.contains(']') || zone_name.contains('[') {
        return None;
    }
    Some((&text[..open], zone_name))
}

fn normalize_trailing_z(input: &str, alternative: &str) -> Option<String> {
    let stripped = input.strip_suffix('Z')?;
    if alternative.ends_with("%:z") {
        Some(format!("{stripped}+00:00"))
    } else if alternative.ends_with("%z") {
        Some(format!("{stripped}+0000"))
    } else if alternative.ends_with("%:::z") {
        Some(format!("{stripped}+00"))
    } else {
        None
    }
}

fn parse_pattern_nodes(pattern: &str) -> Result<Vec<PatternNode>, ScriptError> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut index = 0usize;
    let nodes = parse_nodes_until(&chars, &mut index, None)?;
    if index != chars.len() {
        return Err(illegal_argument(format!(
            "Unterminated optional section in pattern '{pattern}'"
        )));
    }
    Ok(nodes)
}

fn parse_nodes_until(
    chars: &[char],
    index: &mut usize,
    terminator: Option<char>,
) -> Result<Vec<PatternNode>, ScriptError> {
    let mut nodes = Vec::new();
    let mut literal = String::new();
    let flush_literal = |literal: &mut String, nodes: &mut Vec<PatternNode>| {
        if !literal.is_empty() {
            nodes.push(PatternNode::Literal(std::mem::take(literal)));
        }
    };
    while *index < chars.len() {
        let ch = chars[*index];
        if Some(ch) == terminator {
            *index += 1;
            flush_literal(&mut literal, &mut nodes);
            return Ok(nodes);
        }
        match ch {
            ']' => {
                return Err(illegal_argument("Pattern contains an unmatched ']'"));
            }
            '[' => {
                flush_literal(&mut literal, &mut nodes);
                *index += 1;
                let children = parse_nodes_until(chars, index, Some(']'))?;
                nodes.push(PatternNode::Optional(children));
            }
            '\'' => {
                *index += 1;
                if *index < chars.len() && chars[*index] == '\'' {
                    literal.push('\'');
                    *index += 1;
                    continue;
                }
                let mut closed = false;
                while *index < chars.len() {
                    if chars[*index] == '\'' {
                        if chars.get(*index + 1) == Some(&'\'') {
                            literal.push('\'');
                            *index += 2;
                            continue;
                        }
                        *index += 1;
                        closed = true;
                        break;
                    }
                    literal.push(chars[*index]);
                    *index += 1;
                }
                if !closed {
                    return Err(illegal_argument("Pattern contains an unclosed quote"));
                }
            }
            c if c.is_ascii_alphabetic() => {
                flush_literal(&mut literal, &mut nodes);
                let mut count = 0usize;
                while *index < chars.len() && chars[*index] == c {
                    count += 1;
                    *index += 1;
                }
                nodes.push(PatternNode::Field { letter: c, count });
            }
            other => {
                literal.push(other);
                *index += 1;
            }
        }
    }
    if terminator.is_some() {
        return Err(illegal_argument(
            "Pattern contains an unclosed optional section",
        ));
    }
    flush_literal(&mut literal, &mut nodes);
    Ok(nodes)
}

fn field_to_jiff(letter: char, count: usize) -> Result<String, ScriptError> {
    let converted = match letter {
        'y' | 'u' => match count {
            1 => "%-Y".to_owned(),
            2 => "%y".to_owned(),
            _ => "%Y".to_owned(),
        },
        'M' => match count {
            1 => "%-m".to_owned(),
            2 => "%m".to_owned(),
            3 => "%b".to_owned(),
            _ => "%B".to_owned(),
        },
        'd' => {
            if count >= 2 {
                "%d".to_owned()
            } else {
                "%-d".to_owned()
            }
        }
        'D' => "%j".to_owned(),
        'H' => {
            if count >= 2 {
                "%H".to_owned()
            } else {
                "%-H".to_owned()
            }
        }
        'h' => {
            if count >= 2 {
                "%I".to_owned()
            } else {
                "%-I".to_owned()
            }
        }
        'm' => {
            if count >= 2 {
                "%M".to_owned()
            } else {
                "%-M".to_owned()
            }
        }
        's' => {
            if count >= 2 {
                "%S".to_owned()
            } else {
                "%-S".to_owned()
            }
        }
        'S' => {
            if count > 9 {
                return Err(illegal_argument(
                    "Fractional second pattern exceeds 9 digits",
                ));
            }
            format!("%{count}f")
        }
        'a' => "%p".to_owned(),
        'E' => {
            if count >= 4 {
                "%A".to_owned()
            } else {
                "%a".to_owned()
            }
        }
        'X' | 'x' => match count {
            1 => "%:::z".to_owned(),
            2 => "%z".to_owned(),
            _ => "%:z".to_owned(),
        },
        'Z' => {
            if count >= 4 {
                "%Z".to_owned()
            } else {
                "%z".to_owned()
            }
        }
        'z' => "%Z".to_owned(),
        'V' => "%Q".to_owned(),
        'w' => "%w".to_owned(),
        'G' => "%G".to_owned(),
        'n' => "\n".to_owned(),
        't' => "\t".to_owned(),
        other => {
            return Err(illegal_argument(format!("Unknown pattern letter: {other}")));
        }
    };
    Ok(converted)
}

fn escape_jiff_literal(literal: &str) -> String {
    literal.replace('%', "%%")
}

fn expand_pattern(nodes: &[PatternNode], out: &mut Vec<String>) -> Result<(), ScriptError> {
    let mut states = vec![String::new()];
    for node in nodes {
        match node {
            PatternNode::Literal(text) => {
                let escaped = escape_jiff_literal(text);
                for state in &mut states {
                    state.push_str(&escaped);
                }
            }
            PatternNode::Field { letter, count } => {
                let converted = field_to_jiff(*letter, *count)?;
                for state in &mut states {
                    state.push_str(&converted);
                }
            }
            PatternNode::Optional(children) => {
                let mut optional_variants = Vec::new();
                expand_pattern(children, &mut optional_variants)?;
                let mut next = Vec::with_capacity(states.len() * (optional_variants.len() + 1));
                for state in &states {
                    for variant in &optional_variants {
                        next.push(format!("{state}{variant}"));
                    }
                    next.push(state.clone());
                }
                states = next;
            }
        }
    }
    out.extend(states);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instant_and_duration_round_trip() {
        let instant = Instant::of_epoch_millis(1_700_000_000_000).expect("instant");
        assert_eq!(instant.get_epoch_second(), 1_700_000_000);
        assert_eq!(instant.get_nano(), 0);
        assert_eq!(instant.to_epoch_milli(), 1_700_000_000_000);
        assert_eq!(
            Instant::parse("2024-01-01T00:00:00Z")
                .expect("parse")
                .get_epoch_second(),
            1_704_067_200
        );
        let duration = Duration::parse("PT1H30M").expect("duration");
        assert_eq!(duration.get_seconds(), 5_400);
        assert_eq!(duration.to_iso_string(), "PT1H30M");
    }

    #[test]
    fn zoned_dst_arithmetic_and_custom_patterns() {
        let zone = ZoneId::of("America/New_York").expect("zone");
        let start = ZonedDateTime::of(2024, 3, 10, 1, 30, 0, 0, &zone).expect("start");
        let plus_hour = start.plus_hours(1).expect("plus hour");
        assert_eq!(plus_hour.get_hour(), 3);
        let next_day = start.plus_days(1).expect("plus day");
        assert_eq!(next_day.get_hour(), 1);
        let formatted = next_day
            .format("yyyy-MM-dd['T'HH:mm:ss[XXX]]")
            .expect("format");
        assert!(formatted.starts_with("2024-03-11T01:30:00"));
        let parsed = ZonedDateTime::parse_pattern("2024-06-15 12:30:45", "yyyy-MM-dd HH:mm:ss")
            .expect("parse");
        assert_eq!(parsed.get_zone().id(), "UTC");
    }

    #[test]
    fn local_date_theme_and_period_between() {
        let start = LocalDate::of(2024, 1, 15).expect("date");
        let end = LocalDate::of(2025, 3, 20).expect("date");
        assert_eq!(
            LocalDate::of_epoch_day(start.to_epoch_day()).expect("round"),
            start
        );
        let period = Period::between(start, end).expect("period");
        assert_eq!(
            (period.get_years(), period.get_months(), period.get_days()),
            (1, 2, 5)
        );
        assert_eq!(start.until(&end, ChronoUnit::Months).expect("months"), 14);
    }
}
